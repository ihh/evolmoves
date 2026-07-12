/**
 * Tier 2.1 — synthetic recovery harness (truth-init flavour).
 *
 * Per replicate:
 *   1. Generate a random rooted bifurcating tree on `nLeaves` leaves.
 *   2. Draw branch lengths uniformly from the simplex with total
 *      `treeHeight` (sum-preserving, matching the manifold PGA/PG
 *      explore — see `experiments/sbc.ts`).
 *   3. Build TKF92 params (DNA alphabet only for now).
 *   4. `SimulateHistory(rng, ...)` to produce the truth history.
 *   5. Run MCMC starting from the truth history.
 *   6. Compute recovery metrics on post-burn-in thinned samples:
 *        - `pTruthTopology`: fraction of samples whose unrooted topology
 *           matches truth (RF distance = 0).
 *        - `pBranchLenCI`: fraction of truth branches whose length
 *           falls inside the chain's 95% credible interval.
 *        - `pAlignColumn`: fraction of truth MSA columns whose leaf
 *           bit-vector occurs in any post-burn-in MSA's column set
 *           (set-membership soft SP score).
 *
 * This is a "truth-init" harness: it tests stationarity (does the chain
 * stay near the truth?), not initial-condition recovery (could the chain
 * find the truth from a sensible NJ init?).  See §3.1 of
 * `doc/plans/experimental-plan.md`.
 */

import { Integer, Real, sampleUniformSimplex, logSumExp } from '../../mathutil';
import { Node, Tree, BranchKey, BranchLengthMap, makeBranchKey, parseBranch, GetTreeNodes, degree, treeToNewick } from '../../tree';
import { NodeNameMap, MSA, MSAColumn } from '../../msa';
import { History, BuildMSA, isValidHistory } from '../../history';
import { TKF92Params } from '../../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../../submat';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { MCMCMoveWeights } from '../../mcmc-runner';
import { GpuPolicy } from '../../gpu-policy';
import { SimulateHistory } from '../../simulator';
import { rHat } from '../../diagnostics';
import { makeTKFLogLikelihood, PruneGraftAlign } from '../../mcmc';
import { seededRNG } from '../../rng';
import { spawn } from 'child_process';
import * as os from 'os';
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

// @ts-ignore — tsconfig is module=commonjs but the runtime
// (`type: module` + tsx) actually evaluates this file as ESM, where
// `import.meta.url` is the canonical source of the file URL.  The cast
// at the host runtime succeeds; tsc's type-check sees the wrong module shape.
// (@ts-ignore not @ts-expect-error: under tsconfig.typecheck.json the module
// shape already matches, so the suppression would otherwise be flagged unused.)
const __dirname = path.dirname(fileURLToPath(import.meta.url));

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

/**
 * TKF92 params builder.  DNA with K80 (Kimura 2-parameter) substitution:
 * transitions (A↔G, C↔T) at rate `tsRate`, transversions (the other
 * four off-diagonal pairs) at rate `tvRate`.  Default `κ_TS/TV = 3` is
 * the standard biological-data heuristic and gives stronger topology
 * signal than JC69 at the same divergence — transversions saturate
 * later than transitions, so their pattern remains informative when
 * transitions have washed out.
 *
 * Equilibrium under K80 is uniform (1/4, 1/4, 1/4, 1/4).
 */
export function buildDnaTkfParams(
    lambda: Real, mu: Real, r: Real,
    tsRate: Real = 0.3, tvRate: Real = 0.1,
): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    // A=0, C=1, G=2, T=3.  Transitions: 0↔2, 1↔3.  All other pairs are
    // transversions.
    const isTransition = (i: Integer, j: Integer): boolean =>
        (i === 0 && j === 2) || (i === 2 && j === 0)
     || (i === 1 && j === 3) || (i === 3 && j === 1);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        if (i === j) continue;
        matrix.setRate(i, j, isTransition(i, j) ? tsRate : tvRate);
    }
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

const proteinAlphabet: Alphabet = 'arndcqeghilkmfpstwyv'.split('');

let _cachedLGMatrix: DenseRateMatrix | null = null;
function loadLGRateMatrix(): DenseRateMatrix {
    if (_cachedLGMatrix !== null) return _cachedLGMatrix;
    // Resolve lg.json relative to this source file (ts/experiments/benchmarks/recovery.ts)
    // → tests/__data__/lg.json is the canonical fixture used elsewhere.
    const lgPath = path.join(__dirname, '..', '..', '__tests__', '__data__', 'lg.json');
    const json = JSON.parse(fs.readFileSync(lgPath, 'utf-8'));
    _cachedLGMatrix = denseRateMatrixFromJSON(json);
    return _cachedLGMatrix;
}

/**
 * Build TKF92Params for a protein fixture using the LG substitution
 * matrix.  Equilibrium frequencies are LG's empirical amino-acid
 * frequencies (loaded from `ts/__tests__/__data__/lg.json`).
 *
 * Caches the loaded rate matrix at module scope to amortise the JSON
 * parse + matrix construction across `R` replicates within a single
 * harness invocation.
 */
export function buildProteinTkfParams(
    lambda: Real, mu: Real, r: Real,
): TKF92Params {
    return { sub: loadLGRateMatrix(), indel: { lambda, mu, r } };
}

/**
 * Generate a random rooted bifurcating tree on `nLeaves` leaves with
 * Yule-style coalescent topology (uniform over labelled topologies).
 *
 * Leaves are numbered 0..nLeaves-1; internal nodes are nLeaves..2*nLeaves-2.
 * The root is `2 * nLeaves - 2`.  Node names: leaves get "L0", "L1", ...;
 * internals get "I0", "I1", ..., "I_{root-nLeaves}".
 */
export function randomBifurcatingTree(
    rng: () => Real, nLeaves: Integer,
): { tree: Tree; nodeName: NodeNameMap; rootNode: Node } {
    if (nLeaves < 2) throw new Error(`nLeaves must be >= 2; got ${nLeaves}`);
    const tree: Tree = new Set();
    const active: Node[] = [];
    for (let i = 0; i < nLeaves; i++) active.push(i);
    let nextInternal = nLeaves;
    while (active.length > 1) {
        const i = Math.floor(rng() * active.length);
        const ni = active[i];
        active.splice(i, 1);
        const j = Math.floor(rng() * active.length);
        const nj = active[j];
        active.splice(j, 1);
        const parent = nextInternal++;
        tree.add(makeBranchKey(ni, parent));
        tree.add(makeBranchKey(nj, parent));
        active.push(parent);
    }
    const rootNode = active[0];
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    for (let i = 0; i < nLeaves; i++) {
        const name = `L${i}`;
        nameToNode.set(name, i);
        nodeToName.set(i, name);
    }
    for (let i = nLeaves; i < nextInternal; i++) {
        const name = `I${i - nLeaves}`;
        nameToNode.set(name, i);
        nodeToName.set(i, name);
    }
    return { tree, nodeName: { nameToNode, nodeToName }, rootNode };
}

export interface RecoveryConfig {
    name: string;
    description?: string;
    R: Integer;
    nLeaves: Integer;
    treeHeight: Real;
    lambda: Real;
    mu: Real;
    r: Real;
    numIterations: Integer;
    burnIn: Integer;
    thinning: Integer;
    moveWeights: MCMCMoveWeights;
    subtreeExpansionProb: Real;
    bandWidth: Integer;
    logScaleBound: Real;
    seedBase: Integer;
    /** Chains per replicate.  ≥2 enables R̂; default 1 if omitted. */
    numChains?: Integer;
    /**
     * If > 0, the last `numDisplacedChains` chains apply this many
     * random PGA moves (force-accepted on validity) to the truth
     * history before handing it to the chain.  Displaces the chain
     * start away from truth so that recovery is a genuine test of
     * "can the chain find truth from a wrong starting point" rather
     * than "does the chain stay at truth".  Random PGA changes
     * topology, branch lengths, and alignments simultaneously.
     */
    initPerturbationMoves?: Integer;
    /**
     * Number of chains (out of `numChains`) that use the displaced
     * init.  The first `numChains - numDisplacedChains` chains use
     * truth init; the last `numDisplacedChains` use the displaced
     * init.  R̂ over *all* chains is then a mixing test: if R̂ ≈ 1,
     * truth-init and displaced-init converged to the same posterior;
     * if R̂ ≫ 1, they're stuck in different basins.
     */
    numDisplacedChains?: Integer;
    /**
     * Replica-tempered MC³ ladder.  When set, each chain is run as a
     * `runReplicaMCMC` invocation with this temperature ladder, and the
     * cold-chain trace is taken as the chain's samples.  `temperatures[0]`
     * (or both `.sub[0]` and `.indel[0]` in the separable form) must
     * equal 1.  Cost per chain is linear in ladder length.
     *
     * Two forms (see LaTeX §"Tempered MCMC and replica exchange"):
     *   - Legacy `number[]`: applies the same temperature to both
     *     substitution and indel sides.
     *   - Separable `{ sub: number[]; indel: number[] }`: independent
     *     temperatures per side.  Holding `indel: [1, 1, ...]` and
     *     ramping `sub` only is the recommended setup for
     *     diverged-substitution targets with bounded ancestral-sequence
     *     length (avoids the model-wide-tempering indel-length runaway).
     */
    temperatures?: Real[] | { sub: Real[]; indel: Real[] };
    /** Iterations between swap attempts in replica MC³.  Should divide
     *  `numIterations`; ideally also `thinning`.  Required when
     *  `temperatures` is set. */
    swapInterval?: Integer;
    /** Replica MC³: adaptively re-space the interior temperatures to equalise
     *  adjacent-pair swap acceptance (serial rungs).  Forwarded to
     *  `runReplicaMCMC`. */
    adaptLadder?: boolean;
    /** Swap blocks between ladder adaptations (default per replica-mcmc). */
    ladderAdaptInterval?: Integer;
    /** Ladder adaptation gain κ₀. */
    ladderAdaptGain?: Real;
    /** 0a — floor on the decaying ladder-adaptation gain (>0 keeps the ladder
     *  tracking equilibrium swap rates instead of freezing).  Forwarded to
     *  `runReplicaMCMC`. */
    ladderAdaptGainFloor?: Real;
    /** Moderate indel tempering: dampen the model-wide indel ladder
     *  (`T_indel = 1 + (T−1)·fraction`) to avoid the hot-rung length runaway.
     *  Forwarded to `runReplicaMCMC`.  Default 1 (full model-wide). */
    indelTemperFraction?: Real;
    /** Per-rung auto-adjusting move-mix weights (ESJD diminishing adaptation).
     *  Forwarded to `runReplicaMCMC` (replica) — total-preserving move-mix is
     *  retuned per rung.  No effect on the single-chain path. */
    adaptMoveWeights?: boolean;
    /** Initial gain for move-weight adaptation. */
    moveWeightAdaptGain?: Real;
    /** Wall-clock cap per chain (seconds).  Forwarded to the runner; lets a
     *  comparison run every config to the SAME wall budget (replica costs N×
     *  per iter, so equal-wall — not equal-iters — is the fair axis). */
    maxWallClockSeconds?: number;
    /** Hard cap on internal sequence length, expressed as a multiplier
     *  of max leaf sequence length.  Mathematically a prior with hard
     *  support (zero mass outside the cap; uniform inside).  Forwarded
     *  to each chain's `runMCMC` / `runReplicaMCMC` config.
     *  See `MCMCConfig.maxInternalSeqLenRatio` and LaTeX §"Hard cap
     *  on internal sequence lengths". */
    maxInternalSeqLenRatio?: number;
    /** Hard cap on every individual branch length.  Same prior framing
     *  as `maxInternalSeqLenRatio`.  Forwarded to each chain's runner.
     *  See `MCMCConfig.maxBranchLength`. */
    maxBranchLength?: number;
    /** SlideNode-family tunables (\secref{slidenode}); forwarded to each chain's
     *  runner.  `slideReach` is the graph-distance cap of the local candidate set
     *  (∞ = gibbsSPR for the realign-marginal MTM); the rest are the slice
     *  hyperparameters.  See `MCMCConfig.slide*`/`slice*`. */
    slideReach?: number;
    slideDecay?: number;
    sliceWidth?: number;
    sliceSteps?: number;
    /** Substitution alphabet.  Defaults to 'dna' (K80 with `lambda`, `mu`,
     *  `r` for indels).  Setting 'protein' loads the LG matrix from
     *  `ts/__tests__/__data__/lg.json` and uses it with the same TKF92
     *  indel parameters. */
    alphabet?: 'dna' | 'protein';
    /** SMIDE Forward cell-count threshold above which the per-call CPU
     *  matrix is replaced by the linear-space (rolling-strip) recursion.
     *  Forwarded to each chain's `runMCMC`/`runReplicaMCMC` config.
     *  See `MCMCConfig.forwardMemoryBudget`.  `undefined` ⇒ no cap
     *  (full matrix). */
    forwardMemoryBudget?: number;
    /** GPU dispatch policy for the chain's DP engines (Forward, Felsenstein,
     *  triad-gap).  Forwarded to each chain's `runMCMC` /
     *  `runReplicaMCMC` config.  See `ts/gpu-policy.ts`:
     *  `'neither'` (all CPU), `'felsenstein'` (Felsenstein+gap-block on GPU,
     *  Forward on CPU — the SBC swarm choice), `'both'` (full GPU).
     *  `undefined` ⇒ library default `'both'`.  `EVOLMOVES_DISABLE_WGSL=1`
     *  in the env overrides to `'neither'` regardless. */
    gpuPolicy?: GpuPolicy;
}

/** Reachable nodes from `start` in `tree`, NOT using `excludedEdge`.  Duplicate
 *  of mcmc-runner's private `reachableFromExcludingEdge` — kept local to avoid
 *  refactoring that file just to expose this helper. */
function reachableSet(tree: Tree, start: Node, excludedEdge: BranchKey): Set<Node> {
    const visited = new Set<Node>([start]);
    const queue: Node[] = [start];
    while (queue.length > 0) {
        const u = queue.shift()!;
        for (const bk of tree) {
            if (bk === excludedEdge) continue;
            const [a, b] = parseBranch(bk);
            const v = a === u ? b : (b === u ? a : null);
            if (v !== null && !visited.has(v)) { visited.add(v); queue.push(v); }
        }
    }
    return visited;
}

/** Pick endpoints for one random PGA proposal on `h`, matching the runner's
 *  endpoint-picking logic in `tryPruneGraftMove`.  Returns null if no valid
 *  configuration exists from the random choices made. */
function pickPgaEndpoints(rng: () => Real, h: History): {
    i: Node; j: Node; x: Node; l: Node; n: Node; l_lm: Real; l_mx: Real;
} | null {
    const internal: Node[] = [];
    for (const node of GetTreeNodes(h.tree)) {
        if (degree(node, h.tree) >= 3) internal.push(node);
    }
    if (internal.length === 0) return null;
    const j = internal[Math.floor(rng() * internal.length)];
    const neighbors: Node[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j) neighbors.push(v);
        else if (v === j) neighbors.push(u);
    }
    if (neighbors.length < 3) return null;
    const x = neighbors[Math.floor(rng() * neighbors.length)];
    const reachableFromJSansX = reachableSet(h.tree, j, makeBranchKey(j, x));
    const candidates: BranchKey[] = [];
    for (const bk of h.tree) {
        const [u, v] = parseBranch(bk);
        if (u === j || v === j) continue;
        if (!reachableFromJSansX.has(u) || !reachableFromJSansX.has(v)) continue;
        candidates.push(bk);
    }
    if (candidates.length === 0) return null;
    const targetBranch = candidates[Math.floor(rng() * candidates.length)];
    const [tA, tB] = parseBranch(targetBranch);
    let i: Node | null = null;
    for (const nb of neighbors) {
        if (nb === x) continue;
        const reach = reachableSet(h.tree, nb, makeBranchKey(j, nb));
        if (reach.has(tA) || reach.has(tB)) { i = nb; break; }
    }
    if (i === null) return null;
    const reachableFromJ = reachableSet(h.tree, j, targetBranch);
    let l: Node, n: Node;
    if (reachableFromJ.has(tA)) { l = tA; n = tB; }
    else if (reachableFromJ.has(tB)) { l = tB; n = tA; }
    else return null;
    const l_ln = h.branchLength.get(targetBranch)!;
    const u_frac = rng();
    const l_lm = u_frac * l_ln;
    const l_jx = h.branchLength.get(makeBranchKey(j, x))!;
    const l_mx = l_jx;
    return { i, j, x, l, n, l_lm, l_mx };
}

/**
 * Apply `numMoves` random PGA moves to `start` (force-accepted on validity).
 * Used to displace the chain's initial history from truth for NJ-style
 * recovery experiments.  Up to 10 endpoint-pick retries per requested move
 * to handle proposals that fail validity / picker rejection.
 */
export async function displaceHistory(
    rng: () => Real, start: History, numMoves: Integer, params: TKF92Params, bandWidth: Integer,
): Promise<History> {
    let h = start;
    let made = 0;
    let attempts = 0;
    const maxAttempts = numMoves * 10;
    while (made < numMoves && attempts < maxAttempts) {
        attempts++;
        const ep = pickPgaEndpoints(rng, h);
        if (!ep) continue;
        const { i, j, x, l, n, l_lm, l_mx } = ep;
        // PruneGraftAlign is async and returns a tuple [h_prime, logHR] (async
        // rollup).  The pre-migration object-return form (prop.h_prime) silently
        // read undefined off an un-awaited Promise -> isValidHistory(undefined)
        // false -> every attempt skipped -> displaceHistory was a NO-OP (returned
        // truth unchanged).  Await + destructure.
        let h_prime: History, logHastingsRatio: Real;
        try {
            // `rng` is a plain `() => Real` (used only as a scalar source at runtime); PruneGraftAlign's
            // param is the branded ForkedRng, so cast (the brand is a compile-time tag, not a runtime shape).
            [h_prime, logHastingsRatio] = await PruneGraftAlign(rng as unknown as Parameters<typeof PruneGraftAlign>[0], i, j, x, l, n, h, l_lm, l_mx, bandWidth, params);
        } catch {
            continue;
        }
        if (!isValidHistory(h_prime)) continue;
        if (!Number.isFinite(logHastingsRatio)) continue;
        h = h_prime;
        made++;
    }
    return h;
}

export interface RecoveryReplicate {
    replicate: Integer;
    truthNewick: string;
    truthLogLikelihood: Real;
    truthMeanSeqLen: Real;
    nChains: Integer;
    nDisplacedChains: Integer;
    nPostBurnInSamplesPerChain: Integer;
    pTruthTopology: Real;          // pooled across all chains
    pTruthTopologyTruthInit: Real; // pooled across truth-init chains
    pTruthTopologyDisplaced: Real; // pooled across displaced-init chains; NaN if none
    pBranchLenCI: Real;
    pAlignColumn: Real;
    rHatLogLikelihood: Real;       // NaN if numChains < 2
    rHatTruthTopoIndicator: Real;
    essLogLikelihood: Real;        // mean across chains
    /** Recovery-FREE topology exploration (mean over displaced chains; falls back
     *  to all chains if none displaced).  `topoChangeRate` = fraction of
     *  consecutive samples whose topology differs; `meanRFstep` = mean RF distance
     *  per sample step.  Unlike pTopoDisp these do NOT floor when recovery is rare. */
    topoChangeRate: Real;
    meanRFstep: Real;
    elapsedMs: Real;
    /** Replica-only: per-pair swap acceptance averaged across the replicate's
     *  chains.  Empty array on single-chain runs. */
    swapStatsAvg: { pair: number; T_sub_lo: number; T_sub_hi: number; meanRate: number; totalProposed: number }[];
    /** Replica-only: per-rung length stats averaged across the replicate's
     *  chains.  Empty array on single-chain runs. */
    perRungAvg: { rung: number; T_sub: number; T_indel: number; meanMaxBranch: number; maxMaxBranch: number; meanInternalSeqLen: number; maxInternalSeqLen: number }[];
}

export interface RecoveryResult {
    config: RecoveryConfig;
    replicates: RecoveryReplicate[];
    elapsedMs: Real;
}

function leafBitvecKey(col: MSAColumn, leafSet: Set<Node>): string {
    const bits: string[] = [];
    for (const leaf of [...leafSet].sort((a, b) => a - b)) {
        bits.push(col.has(leaf) ? '1' : '0');
    }
    return bits.join('');
}

function quantile(sorted: Real[], q: Real): Real {
    if (sorted.length === 0) return NaN;
    const idx = q * (sorted.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return sorted[lo];
    const frac = idx - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/** One chain's aggregated metrics, written by recovery-worker.ts. */
interface ChainOutput {
    replicateIdx: number;
    chainIdx: number;
    isDisplacedChain: boolean;
    nSamples: number;
    llTrace: number[];
    topoIndicator: number[];
    topoChangeRate: number;
    meanRFstep: number;
    ess: number;
    branchSamplesAtTruthTopology: Record<string, number[]>;
    columnKeys: string[];
    /** Replica-only: per-pair swap acceptance.  Empty array on single-chain. */
    swapStats: { pair: number; T_sub_lo: number; T_sub_hi: number; accepted: number; proposed: number; rate: number }[];
    /** Replica-only: per-rung length stats over the post-burn-in trace.
     *  Empty array on single-chain. */
    perRung: { rung: number; T_sub: number; T_indel: number; meanMaxBranch: number; maxMaxBranch: number; meanInternalSeqLen: number; maxInternalSeqLen: number }[];
}

/** Spawn one `recovery-worker.ts` subprocess for chain (r, c).  Resolves
 *  to the worker's JSON output, rejects on non-zero exit. */
function runChainWorker(
    config: RecoveryConfig, replicateIdx: Integer, chainIdx: Integer,
): Promise<ChainOutput> {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'recovery-'));
    const outputPath = path.join(tmpDir, `r${replicateIdx}-c${chainIdx}.json`);
    const workerScript = path.resolve(__dirname, 'recovery-worker.ts');
    const job = { config, replicateIdx, chainIdx, outputPath };
    return new Promise((resolve, reject) => {
        const child = spawn('npx', ['tsx', workerScript, JSON.stringify(job)], {
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        let stderr = '';
        child.stderr.on('data', d => { stderr += String(d); });
        child.on('error', reject);
        child.on('exit', code => {
            if (code !== 0) {
                reject(new Error(
                    `chain worker r=${replicateIdx} c=${chainIdx} exited ${code}\n${stderr.slice(-500)}`,
                ));
                return;
            }
            try {
                const result = JSON.parse(fs.readFileSync(outputPath, 'utf8')) as ChainOutput;
                fs.unlinkSync(outputPath);
                fs.rmdirSync(tmpDir);
                resolve(result);
            } catch (e) {
                reject(e);
            }
        });
    });
}

export async function runRecovery(config: RecoveryConfig): Promise<RecoveryResult> {
    const replicates: RecoveryReplicate[] = [];
    const t0 = Date.now();
    const params = config.alphabet === 'protein'
        ? buildProteinTkfParams(config.lambda, config.mu, config.r)
        : buildDnaTkfParams(config.lambda, config.mu, config.r);
    const logL = makeTKFLogLikelihood(params);

    const numChains = config.numChains ?? 1;
    const initPerturbMoves = config.initPerturbationMoves ?? 0;
    const numDisplacedChains = config.numDisplacedChains ?? (initPerturbMoves > 0 ? numChains : 0);
    if (numDisplacedChains > numChains) {
        throw new Error(`numDisplacedChains (${numDisplacedChains}) must be ≤ numChains (${numChains})`);
    }

    for (let r = 0; r < config.R; r++) {
        const repT0 = Date.now();
        process.stderr.write(`[replicate ${r + 1}/${config.R}] starting\n`);
        // Seed allocation: truth uses seedBase + 100*r; chain k uses
        // seedBase + 100*r + 1 + k.  Spacing of 100 avoids collisions
        // when numChains is bumped.
        const truthSeed = config.seedBase + 100 * r;
        const truthRng = seededRNG(truthSeed);

        const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, config.nLeaves);
        const branchKeys = Array.from(tree);
        const blDraw = sampleUniformSimplex(truthRng, branchKeys.length, config.treeHeight);
        const branchLength: BranchLengthMap = new Map();
        for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);

        const truthHistory = SimulateHistory(
            truthRng, tree, branchLength, rootNode, nodeName, params,
        );

        // treeToNewick takes a `string[]` of node names indexed by node id,
        // not the Map<Node, string> in NodeNameMap.
        const nodeNameArr: string[] = [];
        for (const [n, name] of nodeName.nodeToName) nodeNameArr[n] = name;
        const truthNewick = treeToNewick(tree, branchLength, nodeNameArr, rootNode);
        const truthLL = await logL(truthHistory);   // logL is async (async rollup)
        const seqLens = Array.from(truthHistory.seqLen.entries())
            .filter(([n]) => {
                // leaves only
                let deg = 0;
                for (const bk of tree) {
                    const [i, j] = parseBranch(bk);
                    if (i === n || j === n) deg++;
                }
                return deg === 1;
            })
            .map(([, len]) => len);
        const meanSeqLen = seqLens.length > 0
            ? seqLens.reduce((s, v) => s + v, 0) / seqLens.length : 0;

        const leafSet = new Set<Node>();
        for (let i = 0; i < config.nLeaves; i++) leafSet.add(i);
        const truthMSA = BuildMSA(truthHistory);
        const truthBranches = [...tree];

        // Run each chain in its own subprocess.  Each worker regenerates
        // the truth deterministically from `seedBase + 100*r` (so no
        // History serialization across IPC) and writes a small JSON of
        // per-chain aggregated metrics that the parent reads back.
        const chainOutputs: ChainOutput[] = await Promise.all(
            Array.from({ length: numChains }, (_, c) => runChainWorker(config, r, c)),
        );
        const allLogL: Real[][] = chainOutputs.map(co => co.llTrace);
        const allTopoIndicator: Real[][] = chainOutputs.map(co => co.topoIndicator);
        const allEssLogL: Real[] = chainOutputs.map(co => co.ess);
        const nPerChain = chainOutputs.length > 0 ? chainOutputs[0].nSamples : 0;

        // Recovery-free topology exploration, averaged over the displaced chains
        // (fall back to all chains if none are displaced) — same chain subset as
        // pTopoDisp, but a metric that does not require reaching truth.
        const explCos = chainOutputs.filter(co => co.isDisplacedChain);
        const explSubset = explCos.length > 0 ? explCos : chainOutputs;
        const meanFinite = (xs: number[]) => {
            const v = xs.filter(Number.isFinite);
            return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
        };
        const topoChangeRateAgg = meanFinite(explSubset.map(co => co.topoChangeRate));
        const meanRFstepAgg = meanFinite(explSubset.map(co => co.meanRFstep));

        // ---- Metric (a): pooled fraction of samples matching truth. ----
        let matchTopo = 0;
        let totalSamples = 0;
        let matchTopoTruth = 0, totalTruth = 0;
        let matchTopoDisp = 0, totalDisp = 0;
        for (let c = 0; c < numChains; c++) {
            const ind = allTopoIndicator[c];
            const isDisp = c >= numChains - numDisplacedChains;
            for (const v of ind) {
                matchTopo += v; totalSamples++;
                if (isDisp) { matchTopoDisp += v; totalDisp++; }
                else        { matchTopoTruth += v; totalTruth++; }
            }
        }
        const pTruthTopology = totalSamples > 0 ? matchTopo / totalSamples : NaN;
        const pTruthTopologyTruthInit = totalTruth > 0 ? matchTopoTruth / totalTruth : NaN;
        const pTruthTopologyDisplaced = totalDisp > 0 ? matchTopoDisp / totalDisp : NaN;

        // ---- Metric (b): per-branch 95% CI coverage of truth bl. ----
        // Pool across chains; workers already filtered to samples at
        // truth topology.
        const branchSamples = new Map<BranchKey, Real[]>();
        for (const bk of truthBranches) branchSamples.set(bk, []);
        for (const co of chainOutputs) {
            for (const bk of truthBranches) {
                const arr = co.branchSamplesAtTruthTopology[bk];
                if (arr) branchSamples.get(bk)!.push(...arr);
            }
        }
        let covered = 0;
        let countedBranches = 0;
        for (const [bk, arr] of branchSamples) {
            if (arr.length < 10) continue;
            const truthBl = branchLength.get(bk)!;
            const sorted = [...arr].sort((a, b) => a - b);
            const lo = quantile(sorted, 0.025);
            const hi = quantile(sorted, 0.975);
            countedBranches++;
            if (truthBl >= lo && truthBl <= hi) covered++;
        }
        const pBranchLenCI = countedBranches > 0 ? covered / countedBranches : NaN;

        // ---- Metric (c): pooled fraction of truth columns present. ----
        // Each worker emits the set of leaf-bitvec keys it observed; union
        // across chains.
        const sampleColKeys = new Set<string>();
        for (const co of chainOutputs) for (const k of co.columnKeys) sampleColKeys.add(k);
        let colHits = 0;
        for (const col of truthMSA) {
            const key = leafBitvecKey(col, leafSet);
            if (sampleColKeys.has(key)) colHits++;
        }
        const pAlignColumn = truthMSA.length > 0 ? colHits / truthMSA.length : NaN;

        // ---- Convergence diagnostics: R̂ on logL and on topo indicator. ----
        const rHatLL = numChains >= 2 ? rHat(allLogL) : NaN;
        const rHatTopo = numChains >= 2 ? rHat(allTopoIndicator) : NaN;
        const meanEssLL = allEssLogL.reduce((s, v) => s + v, 0) / allEssLogL.length;

        // ---- Replica-only diagnostics: average swap acceptance + per-rung length
        // stats across the replicate's chains (each chain ran its own ladder). ----
        const sampleCo = chainOutputs[0];
        let swapStatsAvg: RecoveryReplicate['swapStatsAvg'] = [];
        let perRungAvg: RecoveryReplicate['perRungAvg'] = [];
        if (sampleCo && sampleCo.swapStats.length > 0) {
            const nPairs = sampleCo.swapStats.length;
            swapStatsAvg = Array.from({ length: nPairs }, (_, p) => {
                const accs = chainOutputs.map(co => co.swapStats[p]);
                const totalProposed = accs.reduce((s, x) => s + x.proposed, 0);
                const totalAccepted = accs.reduce((s, x) => s + x.accepted, 0);
                return {
                    pair: accs[0].pair,
                    T_sub_lo: accs[0].T_sub_lo,
                    T_sub_hi: accs[0].T_sub_hi,
                    meanRate: totalProposed > 0 ? totalAccepted / totalProposed : NaN,
                    totalProposed,
                };
            });
        }
        if (sampleCo && sampleCo.perRung.length > 0) {
            const nRungs = sampleCo.perRung.length;
            const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
            const max = (xs: number[]) => Math.max(...xs);
            perRungAvg = Array.from({ length: nRungs }, (_, ri) => {
                const rs = chainOutputs.map(co => co.perRung[ri]);
                return {
                    rung: ri,
                    T_sub: rs[0].T_sub,
                    T_indel: rs[0].T_indel,
                    meanMaxBranch: mean(rs.map(r => r.meanMaxBranch)),
                    maxMaxBranch:  max(rs.map(r => r.maxMaxBranch)),
                    meanInternalSeqLen: mean(rs.map(r => r.meanInternalSeqLen)),
                    maxInternalSeqLen:  max(rs.map(r => r.maxInternalSeqLen)),
                };
            });
        }
        replicates.push({
            replicate: r,
            truthNewick,
            truthLogLikelihood: truthLL,
            truthMeanSeqLen: meanSeqLen,
            nChains: numChains,
            nDisplacedChains: numDisplacedChains,
            nPostBurnInSamplesPerChain: nPerChain,
            pTruthTopology,
            pTruthTopologyTruthInit,
            pTruthTopologyDisplaced,
            pBranchLenCI,
            pAlignColumn,
            rHatLogLikelihood: rHatLL,
            rHatTruthTopoIndicator: rHatTopo,
            essLogLikelihood: meanEssLL,
            topoChangeRate: topoChangeRateAgg,
            meanRFstep: meanRFstepAgg,
            elapsedMs: Date.now() - repT0,
            swapStatsAvg,
            perRungAvg,
        });
        const repSec = ((Date.now() - repT0) / 1000).toFixed(1);
        process.stderr.write(
            `[replicate ${r + 1}/${config.R}] done in ${repSec}s ` +
            `(pTopo=${pTruthTopology.toFixed(3)}, rHat_LL=${rHatLL.toFixed(2)})\n`,
        );
        void logSumExp;
    }

    return { config, replicates, elapsedMs: Date.now() - t0 };
}
