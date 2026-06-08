/**
 * CLI driver for full Tier-1.6 SBC (experimental-plan §2.6).
 *
 * Reads a JSON SBC config; per replicate, samples a topology +
 * branch lengths + sequence history from the prior, runs MCMC with
 * all moves enabled, ranks the truth in the chain's empirical
 * marginal for each scalar, dumps records to stdout (one JSON line
 * per rank record) and a per-scalar histogram summary to stderr.
 *
 * Designed to be sharded across instances: each shard runs a slice
 * `[shardIndex * R_shard, (shardIndex + 1) * R_shard)` of the global
 * R replicates.  Seeds depend on the global replicate index, so two
 * shards never overlap and any shard can be re-run deterministically.
 *
 * Output format:
 *   - stdout: one JSON object per rank record (`SBCRankRecord` +
 *     a few config-identifying fields), plus a final summary line
 *     marked `# summary {...}` for easy grep + parse.
 *   - stderr: per-scalar histogram + chi-squared p-value (for
 *     human-readable monitoring); not the authoritative aggregate
 *     (the aggregator is in `scripts/sbc/aggregate.py`).
 *
 * Usage:
 *   npx tsx ts/experiments/run-sbc.ts <config.json>
 *
 * The config schema is documented in `SBCRunConfig` below.
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseNewick, Tree, Node, BranchLengthMap } from '../tree';
import { NodeNameMap } from '../msa';
import { MCMCMoveWeights } from '../mcmc-runner';
import { GpuPolicy, validateGpuPolicy } from '../gpu-policy';
import { setForwardThresholds, getForwardThresholds } from '../forward-thresholds';
import {
    runSBC, fullSBCScalars, richScalars, defaultScalars,
    SBCConfig, SBCRankRecord, TruthSummary, ranksByScalar, histogramRanks, chiSquaredUniformity,
    TopologyChoice, recordKey,
} from './sbc';
import { LogTargetTerm, exponentialBranchLengthPrior } from '../priors';

/**
 * JSON schema consumed by this CLI.
 *
 * `topologyNewicks` is a list of Newick strings, one per topology
 * sampled in the prior.  Each must include the same set of leaf
 * names.  Internal-node names are ignored (we use `Math.max(allNodes)`
 * as the root, matching `isValidHistory`).
 */
interface SBCRunConfig {
    name: string;
    description?: string;

    // Model parameters
    lambda: number;
    mu: number;
    r: number;
    alphabet: 'DNA' | 'AA' | string[]; // string[] for custom alphabets
    /** Substitution model.  'jc' (default) = flat Jukes-Cantor matrix at
     *  `subRate`.  'lg' = the empirical LG amino-acid matrix + its equilibrium
     *  frequencies (from ts/__tests__/__data__/lg.json); requires `alphabet:
     *  'AA'` and ignores `subRate`.  Single site class either way (nClasses=1). */
    subModel?: 'jc' | 'lg';
    /** Off-diagonal substitution rate (Jukes-Cantor-style flat matrix).  Ignored
     *  when `subModel: 'lg'`. */
    subRate: number;

    // Topology prior: a list of Newick strings to draw uniformly from.
    topologyNewicks: string[];

    // Total branch length (preserved across the per-replicate simplex draw).
    totalBranchLength: number;

    // Replicate sharding
    R_total: number;       // total replicates across all shards
    R_shard: number;       // replicates per shard
    shardIndex: number;    // 0-based shard index
    seedBase: number;

    // MCMC
    numIterations: number;
    burnIn: number;
    thinning: number;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: number;
    /** Envelope band width.  Positive N = banded (±N around the guide).
     *  OMIT (or set <= 0) for a FULL envelope (K = Infinity) — JSON has no
     *  Infinity literal, so omission is the idiom.  V3 omits it (protein indels
     *  at r=0.9 must not be clipped). */
    bandWidth?: number;
    logScaleBound: number;

    // Scalars
    scalarSet?: 'default' | 'rich' | 'full'; // defaults to 'full'

    // Tree prior — additive term in the chain target and the source of
    // the SBC truth's branch-length draw.  Currently the only supported
    // kind is 'exponential'; future: 'yule', 'birthDeath', 'coalescent', ...
    treePrior?:
        | { kind: 'exponential'; rate: number }
        | { kind: 'none' };

    /**
     * Optional replica-exchange ladder.  When present, SBC uses
     * `runReplicaMCMC` for each replicate.  The cold (T=1) chain's
     * trace supplies the posterior samples.  Required for κ ≥ 0.95
     * fixtures where single-chain MCMC fails to bridge modes.
     *   - `temperatures`: number[] (model-wide T = T_sub = T_indel) OR
     *     {sub, indel} arrays (separable per-side tempering).
     *   - `swapInterval`: iters between swap attempts; should divide
     *     numIterations and thinning.
     */
    replicaLadder?: {
        temperatures: number[] | { sub: number[]; indel: number[] };
        swapInterval: number;
    };

    /** Internal-sequence-length cap as a multiple of the longest leaf
     *  sequence.  Required at high-κ × hot-T combinations to prevent
     *  alignment-length runaway (otherwise OOMs Node). */
    maxInternalSeqLenRatio?: number;

    /** Forward-DP memory budget (envelope-cell count).  Finite values force
     *  the linear-space Hirschberg recursion on alignment proposals whose
     *  envelope exceeds the budget; omit (→ Infinity) for the full-matrix
     *  path.  Used by the V1 linear-space integration check. */
    forwardMemoryBudget?: number;

    /** Program-wide GPU policy (`'neither' | 'felsenstein' | 'both'`).  Defaults
     *  to `'both'` (use the GPU for all engines).  Choose `'felsenstein'` (Forward
     *  on CPU; the lower-GPU-usage mode) or `'neither'` (all CPU) deliberately
     *  when running a many-parallel-chains swarm on one box.  Override per-run with
     *  `EVOLMOVES_GPU_POLICY=neither|felsenstein|both` or set this field. */
    gpuPolicy?: GpuPolicy;

    /** Override the SMIDE Forward's GPU length threshold (`gpuMinGeoMean`,
     *  √(Lx·Ly) ≥ cutoff) for this run.  Default (omitted) keeps the platform
     *  default (200).  Set 0 to push the Forward onto the GPU at every size (e.g.
     *  to benchmark Forward-on-GPU at sub-200 protein scales under `gpuPolicy:
     *  'both'`).  Also settable via `EVOLMOVES_FORWARD_GPU_MIN_GEOMEAN`. */
    forwardGpuMinGeoMean?: number;

    // Output
    histBins?: number; // defaults to 10
}

function makeTreePriorTerm(spec: SBCRunConfig['treePrior']): LogTargetTerm | null {
    if (!spec || spec.kind === 'none') return null;
    if (spec.kind === 'exponential') return exponentialBranchLengthPrior(spec.rate);
    throw new Error(`unknown treePrior kind: ${(spec as { kind: string }).kind}`);
}

function jcRateMatrix(alphabet: Alphabet, rate: number): DenseRateMatrix {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, rate);
    }
    Q.setNegativeDiagonal();
    return Q;
}

/** Empirical LG amino-acid rate matrix + equilibrium, from the canonical
 *  fixture (ts/__tests__/__data__/lg.json — the same one recovery.ts uses), a
 *  single dense matrix (nClasses=1).  Re-homed onto the caller's `alphabet`
 *  (must be the 20 AA in LG order, case-insensitive) so the matrix's mapping is
 *  consistent with the rest of the SBC pipeline. */
function lgRateMatrix(alphabet: Alphabet): DenseRateMatrix {
    // run-sbc.ts is ts/experiments/run-sbc.ts → ../__tests__/__data__/lg.json.
    const lgPath = path.join(
        path.dirname(fileURLToPath(import.meta.url)), '..', '__tests__', '__data__', 'lg.json');
    const lgJson = JSON.parse(fs.readFileSync(lgPath, 'utf-8'));
    const lgAlph: string[] = (lgJson.alphabet as string).split('');
    if (lgAlph.length !== alphabet.length
        || !lgAlph.every((s, i) => s.toUpperCase() === alphabet[i].toUpperCase())) {
        throw new Error(
            `subModel 'lg' requires alphabet matching the LG fixture order `
            + `("${lgJson.alphabet}"); got "${alphabet.join('')}"`);
    }
    const built = denseRateMatrixFromJSON(lgJson);
    const m = built.getMatrix().toArray() as number[][];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), built.getEqmProbs());
    for (let i = 0; i < alphabet.length; i++) for (let j = 0; j < alphabet.length; j++) {
        if (i !== j) Q.setRate(i, j, m[i][j]);
    }
    Q.setNegativeDiagonal();
    return Q;
}

function resolveAlphabet(spec: 'DNA' | 'AA' | string[]): Alphabet {
    if (Array.isArray(spec)) return spec;
    if (spec === 'DNA') return ['A', 'C', 'G', 'T'];
    if (spec === 'AA') return ['A','R','N','D','C','Q','E','G','H','I','L','K','M','F','P','S','T','W','Y','V'];
    throw new Error(`unknown alphabet spec: ${spec}`);
}

function parseTopology(newick: string): TopologyChoice {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    void branchLengths;  // discarded — each rep draws fresh bls from the simplex
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((name, idx) => {
        nameToNode.set(name, idx);
        nodeToName.set(idx, name);
    });
    // Root convention (matches isValidHistory): root = max node index.
    let rootNode = -1;
    for (const n of nameToNode.values()) if (n > rootNode) rootNode = n;
    return {
        tree,
        rootNode,
        nodeName: { nameToNode, nodeToName },
    };
}

/** Read EVOLMOVES_GPU_POLICY (neither|felsenstein|both) if set & valid. */
function envGpuPolicy(): GpuPolicy | undefined {
    const v = process.env.EVOLMOVES_GPU_POLICY;
    return v ? validateGpuPolicy(v as GpuPolicy) : undefined;
}

async function main() {
    const configPath = process.argv[2];
    if (!configPath) {
        console.error('Usage: run-sbc.ts <config.json>');
        process.exit(1);
    }
    const cfg: SBCRunConfig = JSON.parse(
        fs.readFileSync(path.resolve(configPath), 'utf-8'),
    );

    // Optional SMIDE Forward GPU length-threshold override (benchmark/tuning):
    // cfg.forwardGpuMinGeoMean, or EVOLMOVES_FORWARD_GPU_MIN_GEOMEAN.  Set 0 to
    // push the Forward onto the GPU at every size.  The runner no longer touches
    // gpuMinGeoMean, so this global persists for every chain.
    const fwdMinEnv = process.env.EVOLMOVES_FORWARD_GPU_MIN_GEOMEAN;
    const fwdMin = cfg.forwardGpuMinGeoMean
        ?? (fwdMinEnv !== undefined && fwdMinEnv !== '' ? Number(fwdMinEnv) : undefined);
    if (fwdMin !== undefined && Number.isFinite(fwdMin)) {
        setForwardThresholds({ gpuMinGeoMean: fwdMin });
    }

    const alphabet = resolveAlphabet(cfg.alphabet);
    const sub = cfg.subModel === 'lg'
        ? lgRateMatrix(alphabet)
        : jcRateMatrix(alphabet, cfg.subRate);
    const params: TKF92Params = { sub, indel: { lambda: cfg.lambda, mu: cfg.mu, r: cfg.r } };
    const topologies = cfg.topologyNewicks.map(parseTopology);
    if (topologies.length === 0) {
        throw new Error('topologyNewicks must contain at least one entry');
    }

    // Cross-check: all topologies share the same leaf set.  Each leaf
    // is a node of degree 1.  We compare by leaf-name set.
    const leafSets = topologies.map(t => {
        const set = new Set<string>();
        for (const [name, nodeId] of t.nodeName.nameToNode) {
            // Degree-1 = leaf
            let deg = 0;
            for (const bk of t.tree) {
                const i = bk >>> 26;
                const j = bk & ((1 << 26) - 1);
                if (i === nodeId || j === nodeId) deg++;
            }
            if (deg === 1) set.add(name);
        }
        return set;
    });
    const refLeaves = leafSets[0];
    for (let k = 1; k < leafSets.length; k++) {
        const other = leafSets[k];
        if (other.size !== refLeaves.size) {
            throw new Error(`topology ${k} has different leaf count`);
        }
        for (const name of refLeaves) {
            if (!other.has(name)) throw new Error(`topology ${k} missing leaf ${name}`);
        }
    }

    // The single-topology `tree`, `rootNode`, `nodeName`, and
    // `branchLength` fields of `SBCConfig` are ignored when
    // `topologies` is non-empty, but they are still required by the
    // type — fill in with topology[0].
    const t0 = topologies[0];
    // Per-rep simplex draw is over the chosen topology's branchKeys —
    // total constrained by `totalBranchLength`.  We build a dummy
    // fixed `branchLength` matching this total just so `runSBC` can
    // read `totalBranchLength` from it.  The map's KEYS are NOT used
    // (the per-rep code uses the chosen topology's keys).
    const dummyBl: BranchLengthMap = new Map();
    const t0BranchKeys = Array.from(t0.tree);
    if (t0BranchKeys.length > 0) {
        // Distribute totalBranchLength uniformly to satisfy the sum;
        // the actual per-rep draw replaces this.
        const each = cfg.totalBranchLength / t0BranchKeys.length;
        for (const bk of t0BranchKeys) dummyBl.set(bk, each);
    }

    const scalarSet = cfg.scalarSet ?? 'full';
    const scalars = scalarSet === 'full'
        ? fullSBCScalars(params)
        : scalarSet === 'rich'
            ? richScalars(params)
            : defaultScalars(params);

    // Shard slicing.  Global replicate r_global = shardIndex*R_shard + r_local.
    // Seeds depend on r_global so different shards never collide.
    const start = cfg.shardIndex * cfg.R_shard;
    const end = Math.min(start + cfg.R_shard, cfg.R_total);
    const R_this = Math.max(0, end - start);
    const seedBase = cfg.seedBase + 2 * start;

    const treePrior = makeTreePriorTerm(cfg.treePrior);
    const terms: LogTargetTerm[] = treePrior ? [treePrior] : [];

    // Resume support: if records.jsonl already exists alongside this
    // run (used when the harness was killed mid-shard), read previously
    // completed (replicate, scalar) tuples and skip them.  The MCMC seed
    // is deterministic per replicate, so a resumed run continues from
    // exactly where a kill left it.
    //
    // The output path is fixed to records.jsonl in the current working
    // directory of the process — matching how launch-sbc-shard.sh sets
    // up the EC2 instance.  Callers running locally should `cd` into a
    // per-shard scratch dir before invoking.
    const recordsPath = path.resolve(process.env.SBC_RECORDS_PATH ?? 'records.jsonl');
    const truthsPath = path.resolve(process.env.SBC_TRUTHS_PATH ?? 'truths.jsonl');
    const skipRecords = new Set<string>();
    let resumedCount = 0;
    if (fs.existsSync(recordsPath)) {
        for (const line of fs.readFileSync(recordsPath, 'utf8').split('\n')) {
            const trimmed = line.trim();
            if (!trimmed || trimmed.startsWith('#')) continue;
            try {
                const rec = JSON.parse(trimmed);
                if (typeof rec.globalReplicate === 'number' && typeof rec.scalarName === 'string') {
                    const localR = rec.globalReplicate - start;
                    if (localR >= 0 && localR < R_this) {
                        skipRecords.add(recordKey(localR, rec.scalarName));
                        resumedCount++;
                    }
                }
            } catch { /* skip malformed lines */ }
        }
    }

    const sbcConfig: SBCConfig = {
        R: R_this,
        numIterations: cfg.numIterations,
        burnIn: cfg.burnIn,
        thinning: cfg.thinning,
        tree: t0.tree,
        branchLength: dummyBl,
        nodeName: t0.nodeName,
        rootNode: t0.rootNode,
        params,
        moveWeights: cfg.moveWeights,
        subtreeExpansionProb: cfg.subtreeExpansionProb,
        // OMITTED (undefined) or <= 0 => FULL envelope (K = Infinity); JSON has
        // no Infinity literal, so omission is the idiom.  `undefined > 0` is
        // false, so this also covers omission.  V3 omits it so protein indels
        // (r=0.9) are never clipped by a band.
        bandWidth: (cfg.bandWidth ?? 0) > 0 ? cfg.bandWidth! : Infinity,
        logScaleBound: cfg.logScaleBound,
        seedBase,
        scalars,
        // When a tree prior term is present, it owns the bl draw; the
        // legacy simplex draw is bypassed (see sbc.ts).  Without a prior
        // term we fall back to the legacy simplex path for back-compat.
        sampleBranchLengthsPerReplicate: terms.length === 0,
        topologies,
        terms,
        replicaLadder: cfg.replicaLadder,
        maxInternalSeqLenRatio: cfg.maxInternalSeqLenRatio,
        forwardMemoryBudget: cfg.forwardMemoryBudget,
        // Default 'both' (GPU for all engines).  Opt DOWN to 'felsenstein'
        // (Forward on CPU) or 'neither' (all CPU) deliberately for a
        // many-parallel-chains swarm — via cfg.gpuPolicy or EVOLMOVES_GPU_POLICY.
        gpuPolicy: cfg.gpuPolicy ?? envGpuPolicy() ?? 'both',
        skipRecords,
    };

    console.error(`# SBC run: ${cfg.name}`);
    if (cfg.description) console.error(`# ${cfg.description}`);
    console.error(`# κ = λ/μ = ${(cfg.lambda / cfg.mu).toFixed(4)}, mean-len ≈ ${(cfg.lambda / (cfg.mu - cfg.lambda)).toFixed(1)}`);
    console.error(`# topologies = ${topologies.length}, totalBranchLength = ${cfg.totalBranchLength}`);
    console.error(`# treePrior = ${treePrior ? treePrior.name : 'none (improper)'}`);
    console.error(`# replicaLadder = ${cfg.replicaLadder ? JSON.stringify(cfg.replicaLadder) : 'none (single chain)'}`);
    console.error(`# gpuPolicy = ${sbcConfig.gpuPolicy} (default both; EVOLMOVES_GPU_POLICY/cfg overrides) | forward gpuMinGeoMean = ${getForwardThresholds().gpuMinGeoMean}`);
    console.error(`# moveWeights = ${JSON.stringify(cfg.moveWeights)}`);
    console.error(`# shard ${cfg.shardIndex} / replicates [${start}, ${end}) of ${cfg.R_total}`);
    console.error(`# numIter=${cfg.numIterations} burnIn=${cfg.burnIn} thin=${cfg.thinning}`);
    console.error(`# records.jsonl: ${recordsPath} (resuming ${resumedCount} records)`);
    console.error(`# truths.jsonl:  ${truthsPath} (per-replicate datasets + null logL retained by default)`);
    console.error('');

    // Streaming sink: open records.jsonl in append mode and fsync each
    // line as it is written.  No buffering at the harness layer — if
    // the process is killed at any point, every emitted record has
    // already hit disk.  Per-scalar in-memory ranks are also collected
    // for the end-of-shard histogram + chi² summary (small payload).
    const fd = fs.openSync(recordsPath, 'a');
    const allRanks = new Map<string, number[]>();
    const writeRecord = (rec: SBCRankRecord) => {
        const globalReplicate = start + rec.replicate;
        const normalisedRank = rec.posteriorSize > 0 ? rec.rank / rec.posteriorSize : null;
        const line = JSON.stringify({
            config: cfg.name,
            shard: cfg.shardIndex,
            globalReplicate,
            scalarName: rec.scalarName,
            truth: rec.truth,
            rank: rec.rank,
            posteriorSize: rec.posteriorSize,
            normalisedRank,
            topologyIndex: rec.topologyIndex,
        }) + '\n';
        fs.writeSync(fd, line);
        fs.fsyncSync(fd);
        if (normalisedRank !== null) {
            const arr = allRanks.get(rec.scalarName) ?? [];
            arr.push(normalisedRank);
            allRanks.set(rec.scalarName, arr);
        }
    };
    // Pre-load the resumed records into allRanks so the end-of-shard
    // histogram reflects the full shard, not just this resumption.
    if (fs.existsSync(recordsPath)) {
        for (const line of fs.readFileSync(recordsPath, 'utf8').split('\n')) {
            const trimmed = line.trim();
            if (!trimmed || trimmed.startsWith('#')) continue;
            try {
                const rec = JSON.parse(trimmed);
                if (typeof rec.normalisedRank === 'number' && typeof rec.scalarName === 'string') {
                    const arr = allRanks.get(rec.scalarName) ?? [];
                    arr.push(rec.normalisedRank);
                    allRanks.set(rec.scalarName, arr);
                }
            } catch { /* skip */ }
        }
    }

    // Truth-streaming sink: open truths.jsonl in append mode; fsync each
    // line so the truth dataset is on disk BEFORE the chain runs on it.
    // A kill anywhere after the truth is sampled preserves it for
    // post-hoc inspection and exact reproducibility from the recorded
    // truthSeed.
    const fdTruth = fs.openSync(truthsPath, 'a');
    const writeTruth = (t: TruthSummary) => {
        const globalReplicate = start + t.replicate;
        const line = JSON.stringify({
            config: cfg.name,
            shard: cfg.shardIndex,
            globalReplicate,
            truthSeed: t.truthSeed,
            mcmcSeed: t.mcmcSeed,
            topologyIndex: t.topologyIndex,
            history: t.history,
            truthLogL: t.truthLogL,
            nullLogL: t.nullLogL,
            signalGap: t.signalGap,
        }) + '\n';
        fs.writeSync(fdTruth, line);
        fs.fsyncSync(fdTruth);
        // Also surface signal estimate to stderr as a per-rep line so a
        // human watching the run can see saturation in real time.
        console.error(`# rep=${globalReplicate} truthSeed=${t.truthSeed} truthLogL=${t.truthLogL.toFixed(2)} nullLogL=${t.nullLogL.toFixed(2)} signalGap=${t.signalGap.toFixed(2)}`);
    };

    const tStart = Date.now();
    const summary = await runSBC(sbcConfig, writeRecord, writeTruth);
    fs.closeSync(fd);
    fs.closeSync(fdTruth);
    const elapsedS = (Date.now() - tStart) / 1000;

    // Per-scalar histogram + chi² to stderr.
    const K = cfg.histBins ?? 10;
    const ranks = allRanks;
    console.error('');
    console.error(`# elapsed = ${elapsedS.toFixed(1)} s for ${R_this} replicates`);
    for (const [scalarName, arr] of ranks) {
        const counts = histogramRanks(arr, K);
        const chi2 = chiSquaredUniformity(counts);
        const df = K - 1;
        const expected = arr.length / K;
        console.error(`# scalar=${scalarName} n=${arr.length} expected_per_bin=${expected.toFixed(2)} chi2(df=${df})=${chi2.toFixed(3)} bins=[${counts.join(',')}]`);
    }

    // Summary line (greppable from logs).
    console.log('# summary ' + JSON.stringify({
        config: cfg.name,
        shard: cfg.shardIndex,
        rangeStart: start,
        rangeEnd: end,
        R_total: cfg.R_total,
        elapsedS,
        nRecords: summary.recordsEmitted,
        nTruths: summary.truthsEmitted,
        nResumed: resumedCount,
        nChainErrors: summary.chainErrors,
    }));
}

main().catch(e => { console.error(e); process.exit(1); });
