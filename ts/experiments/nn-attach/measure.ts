/**
 * EvolBrew 0D / P3 — the neural-residual GO/NO-GO measurement harness.
 *
 * Answers the one thing the firewall CANNOT settle by construction (nn-mcmc-proposal-plan.md H2 + §5):
 * does the TRAINED attachment residual actually improve MIXING?  It is an EXPERIMENT (uncertain outcome,
 * prints a table + a GO/NO-GO/INCONCLUSIVE verdict), not a hard-assert test — the residual is DB-safe for
 * any weights, so correctness is never in question here; only efficiency is.
 *
 * Pipeline: (1) run ONE base likelihood-attach chain with trajectory logging → (2) train the linear
 * residual offline → (3) A/B two chains over N paired-seed replicates — BASE (no residual) vs TRAINED
 * (`attachmentResidual` set) — measuring topology/logL ESS, ESS-per-second, windowed-MSD displacement,
 * and (oracle mode) the approach-to-truth RF curve on SIMULATED data.
 *
 * Usage (CPU-deterministic timing):
 *   EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-measure.ts --mode oracle --leaves 6 --reps 3
 *   npx tsx ts/experiments/nn-measure.ts --mode self --leaves 5 --ab-iters 40000 --reps 3
 *
 * It is a tsx SCRIPT, NOT the evolmoves CLI (touches no ts/cli/ or options-spec).
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { performance } from 'perf_hooks';
import { runMCMC, MCMCConfig, MCMCMoveWeights } from '../../mcmc-runner';
import { History } from '../../history';
import { TKF92Params } from '../../tkf';
import { BranchKey, Tree, Node, makeBranchKey } from '../../tree';
import { NodeNameMap } from '../../msa';
import { Alphabet, createDummyAlphabetMapping } from '../../sequence';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../../submat';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { SimulateHistory } from '../../simulator';
import { makeTrajectoryLogger } from '../../nn/shared/trajectory-logger';
import { readTrajectory } from './replay';
import { trainFromData } from './train-run';
import { makeLinearResidualScorer } from '../../nn/attach/train';
import { FEATURE_NAMES_V1, FEATURE_DIM_V1 } from '../../nn/attach/features';
import { windowedStructureESS, lugsailESS, topologyTraceESSGuarded, robinsonFouldsDistance } from '../../diagnostics';
import { computeWindowedMSD } from '../../nn/shared/reward';
import { isEntryModule } from '../entry-guard';
import { parseGappedMSA } from '../../msa-score';
import { initialAlignmentPipelineAuto } from '../../wasm/fsa-wasm';

const mean = (xs: number[]): number => (xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : 0);
const sd = (xs: number[]): number => {
    if (xs.length < 2) return 0;
    const m = mean(xs);
    return Math.sqrt(xs.reduce((s, x) => s + (x - m) * (x - m), 0) / xs.length);
};

// Self-contained (jest-safe) fixture builders — deliberately NOT imported from
// experiments/benchmarks/recovery.ts (that file is ESM-only: it redeclares `__dirname` via
// `import.meta.url`, which breaks when a jest test pulls this harness into a CommonJS graph).
const DNA: Alphabet = ['A', 'C', 'G', 'T'];
function dnaTkfParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(DNA);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.1);
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}
/** A random bifurcating (unrooted) tree by iterated random pair-joins — leaves `L0..`, internals `I0..`. */
function randomBifurcatingTree(rng: () => number, nLeaves: number): { tree: Tree; nodeName: NodeNameMap; rootNode: Node } {
    if (nLeaves < 2) throw new Error(`nLeaves must be >= 2; got ${nLeaves}`);
    const tree: Tree = new Set<BranchKey>();
    const active: Node[] = [];
    for (let i = 0; i < nLeaves; i++) active.push(i);
    let nextInternal = nLeaves;
    while (active.length > 1) {
        const i = Math.floor(rng() * active.length); const ni = active[i]; active.splice(i, 1);
        const j = Math.floor(rng() * active.length); const nj = active[j]; active.splice(j, 1);
        const parent = nextInternal++;
        tree.add(makeBranchKey(ni, parent));
        tree.add(makeBranchKey(nj, parent));
        active.push(parent);
    }
    const rootNode = active[0];
    const nameToNode = new Map<string, number>();
    const nodeToName = new Map<number, string>();
    for (let i = 0; i < nLeaves; i++) { nameToNode.set(`L${i}`, i); nodeToName.set(i, `L${i}`); }
    for (let i = nLeaves; i < nextInternal; i++) { nameToNode.set(`I${i - nLeaves}`, i); nodeToName.set(i, `I${i - nLeaves}`); }
    return { tree, nodeName: { nameToNode, nodeToName }, rootNode };
}

/** Immutable A/B setup: the shared start history + model params (+ truth in oracle mode). */
export interface Fixture {
    startH: History;
    params: TKF92Params;
    truth?: { tree: Tree; rootNode: Node; nodeName: NodeNameMap };
    /** pfam mode: the ACHIEVED mean pairwise %identity of the subsample (bin the sweep by this, not the target). */
    meanPercentId?: number;
}

/** Per-arm mixing metrics from one runMCMC result + its measured wall seconds. */
export interface ArmMetrics {
    label: string; seed: number; wallSec: number; nSamples: number;
    topoESS: number; topoDistinct: number; topoFrozen: boolean; alignESS: number; logLESS: number;
    meanRfSq: number; meanBlSq: number; meanAlnSq: number;
    logLESSperSec: number; topoESSperSec: number;
    // Wall-clock-FREE topology metrics (the acceptance-rate pivot): compared at EQUAL iters, no timing arbiter.
    reattachAcc: number; reattachProp: number;   // reattachMtm accepted/proposed — THE treatment move (only one the residual touches)
    pgaAcc: number; pgaProp: number;             // pruneGraftAlign accepted/proposed — negative control (residual does NOT touch it ⇒ should match)
    finalRfToTruth?: number; meanRfToTruth?: number; pHitTruth?: number;
}

export interface NnMeasureOpts {
    mode: 'oracle' | 'self' | 'pfam';
    nLeaves: number; treeHeight: number; protein: boolean;
    nReplicates: number; trainIters: number; abIters: number; thinning: number; burnIn: number;
    window: number; nDisplace: number; seedBase: number; verdictThresholdPct: number;
    maxSeqLength?: number; lr?: number; epochs?: number; l2?: number; warmupIters?: number;
    /** Reward axis weights [topology, branch, alignment] for training (default equal).  [1,0,0] rewards
     *  the attachment head for TOPOLOGY displacement — the aligned reward for a topology move. */
    rewardWeights?: [number, number, number];
    /** Freeze the sSubst anchor (feature 0): the residual can only add structural nudges, never re-weight
     *  or invert the fixed `β·sSubst` likelihood policy. */
    freezeAnchor?: boolean;
    /** Off-policy correction: clip value for the per-action importance ratio (fix #2 for the biased
     *  offline trainer).  Unset ⇒ the uncorrected (biased-past-epoch-1) form. */
    importanceClip?: number;
    /** ON-POLICY re-log loop (fix #3): number of {collect-under-current-policy → few steps → accumulate}
     *  rounds.  Unset / ≤1 ⇒ the single-shot OFFLINE path. */
    onPolicyRounds?: number;
    /** REINFORCE steps per on-policy round (small keeps each round near on-policy).  Default 10. */
    epochsPerRound?: number;
    /** Pfam mode: path to a Pfam seed Stockholm file — real protein, self-mode mixing (no ground truth). */
    pfamFile?: string;
    /** Pfam mode: number of sequences to subsample from the family (defaults to nLeaves). */
    subsample?: number;
    /** Pfam mode: target mean pairwise %identity in [0,1] for the subsample (the divergence knob);
     *  undefined ⇒ pick the MOST divergent set (min identity). */
    targetIdentity?: number;
    lambda?: number; mu?: number; r?: number; quiet?: boolean;
    /** Append one JSON cell-result line (pooled acceptance counts per arm) to this path — for the parallel sweep. */
    outJson?: string;
    /** Stable cell identifier (family_rung_seed) stamped into the JSON row — lets the sweep's manifest
     *  cross-check detect a MISSING cell (silent attrition) rather than under-counting invisibly. */
    cellId?: string;
    /** Lever 1 — the GAME: on-policy training on a FRESH simulated episode (fresh truth + N-displaced start)
     *  every round.  `game:true` selects it over the fixed-fixture on-policy / offline paths. */
    game?: boolean;
    /** GAME episodes (defaults to `onPolicyRounds ?? 10`). */
    gameRounds?: number;
    /** GAME curriculum on N (prune-graft moves the start is displaced off truth): anneal start→end over
     *  rounds (defaults: both = `nDisplace`, i.e. constant difficulty). */
    nDisplaceStart?: number; nDisplaceEnd?: number;
    /** Discount γ for the forward reward-to-go (default in the trainer). */
    gamma?: number;
}

/** GPU routing for the A/B + training chains — 'neither' by default (CPU-deterministic timing).  The
 *  entry point may set it via `--gpu` (run the whole thing under `node-gpu` so Dawn/WGSL loads).  A
 *  module-level knob because both arms AND training must share it; it is NOT part of the paired-seed
 *  control (both arms use the SAME value, so the BASE-vs-TRAINED comparison stays fair). */
let nnMeasureGpuPolicy: 'neither' | 'felsenstein' | 'both' = 'neither';

/** The shared base config; both arms differ ONLY in `seed` + `attachmentResidual` (injected via `over`). */
export function baseConfig(fx: Fixture, over: Partial<MCMCConfig>): MCMCConfig {
    const moveWeights: MCMCMoveWeights = {
        alignSubtree: 0, alignBranch: 3, alignNode: 2,
        // reattachMtm is the SOLE SPR move.  pga/pruneGraft are its single-try siblings sharing the SAME
        // attachment engine (mcmc-runner cfgAttach) ⇒ the residual affects them too, so they are NOT
        // independent controls, and running them alongside reattachMtm is redundant.  The clean control is
        // the SAME variant with the residual off — the BASE arm.  (pga's old weight folded onto reattachMtm.)
        pruneGraftAlign: 0, pruneGraft: 0, reattachMtm: 4,
        nni: 0, nniAlign: 0, treeScale: 1, branchSlide: 1,
    };
    return {
        params: fx.params,
        numIterations: 0, seed: 0,               // overridden by `over`
        moveWeights,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,                     // never band a divergent alignment
        reattachAttach: 'likelihood',            // REQUIRED for the residual to fire
        reattachAttachBeta: 1,
        gpuPolicy: nnMeasureGpuPolicy,           // 'neither' (default, deterministic CPU) unless --gpu
        thinning: 5, burnIn: 0,
        maxWallClockSeconds: 900,
        ...over,
    } as MCMCConfig;
}

/** Build the ORACLE fixture: a simulated TRUTH history + a displaced shared start (RF-to-truth arm). */
export async function buildOracleFixture(opts: NnMeasureOpts): Promise<Fixture> {
    if (opts.protein) throw new Error('nn-measure v1 is DNA-only (protein fixture is a named TODO).');
    const cap = opts.maxSeqLength ?? 200;
    const params = dnaTkfParams(opts.lambda ?? 0.03, opts.mu ?? 0.035, opts.r ?? 0.5);   // λ<μ ⇒ no ∞-length runaway
    const rng = seededRNG(opts.seedBase);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, opts.nLeaves);
    const bk = [...tree] as BranchKey[];
    const bl = new Map<BranchKey, number>();
    sampleUniformSimplex(rng, bk.length, opts.treeHeight).forEach((v, i) => bl.set(bk[i], v));
    const truthHistory = SimulateHistory(rng, tree, bl, rootNode, nodeName, params, cap);
    // Displace the start AWAY from truth by running a few moves off it (jest-safe; reuses runMCMC),
    // so the oracle's approach-to-truth RF curve has room to move.  finalHistory keeps the node ids
    // (leaf⇄name mapping) so RF-to-truth can root both trees at the truth's rootNode.
    const disp = await runMCMC(truthHistory, baseConfig({ startH: truthHistory, params }, {
        seed: opts.seedBase + 500000, numIterations: Math.max(1, opts.nDisplace), thinning: 1,
    }));
    return { startH: disp.finalHistory, params, truth: { tree, rootNode, nodeName } };
}

/** SELF fixture: the same simulate+displace path but WITHOUT keeping truth (mixing-only, no oracle arm). */
export async function buildSelfFixture(opts: NnMeasureOpts): Promise<Fixture> {
    const fx = await buildOracleFixture(opts);
    return { startH: fx.startH, params: fx.params };   // drop truth
}

// ============================================================================
// Pfam real-protein fixture (self-mode; divergence-controlled subsample).
//
// The "hard regime" substrate.  Pick K sequences from a DEEP Pfam seed alignment at a
// TARGET pairwise %identity (the divergence knob), and KEEP the curated Pfam alignment
// as the starting MSA (feed its columns straight in — we do NOT re-align: the deep
// alignment is the whole reason to use Pfam).  The only thing Pfam seed lacks is a tree,
// so a BioNJ tree is built from the real alignment; Fitch fills internal presence; the
// History is assembled under the LG protein model.  Self-mode: mixing metrics only
// (real data ⇒ no RF-to-truth arm).
// ============================================================================
const PROTEIN_INDEL_DEFAULTS = { lambda: 0.02, mu: 0.025, r: 0.7 };
const AA_GAP = new Set(['-', '.', '~']);

let _lgCache: { sub: DenseRateMatrix; charIndex: Map<string, number> } | undefined;
function loadLG(): { sub: DenseRateMatrix; charIndex: Map<string, number> } {
    if (!_lgCache) {
        const json = JSON.parse(fs.readFileSync(new URL('../__tests__/__data__/lg.json', import.meta.url), 'utf8'));
        const sub = denseRateMatrixFromJSON(json);
        const alphRaw = (json as { alphabet: unknown }).alphabet;
        const alph: string[] = Array.isArray(alphRaw) ? alphRaw.map(String) : String(alphRaw).split('');
        const charIndex = new Map<string, number>();
        alph.forEach((c, i) => charIndex.set(c.toUpperCase(), i));
        _lgCache = { sub, charIndex };
    }
    return _lgCache;
}

/** Pairwise %identity of two aligned Pfam rows, over columns where BOTH hold a residue. */
function alignedPercentIdentity(a: string, b: string): number {
    let same = 0, comp = 0;
    const L = Math.min(a.length, b.length);
    for (let k = 0; k < L; k++) {
        const ca = a[k], cb = b[k];
        if (AA_GAP.has(ca) || AA_GAP.has(cb)) continue;
        comp++;
        if (ca.toUpperCase() === cb.toUpperCase()) same++;
    }
    return comp > 0 ? same / comp : 0;
}

/** Greedily pick K row-indices toward a target mean pairwise %identity (the divergence knob).
 *  `targetId` undefined ⇒ the MOST divergent set (min identity).  A random candidate pool caps the
 *  O(n²) identity cost on large families. */
function selectByDivergence(rows: string[], K: number, targetId: number | undefined, rng: () => number): number[] {
    const n = rows.length;
    const order = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const pool = order.slice(0, Math.min(n, 240));
    const cache = new Map<number, number>();
    const pid = (i: number, j: number): number => {
        const key = i < j ? i * n + j : j * n + i;
        let v = cache.get(key);
        if (v === undefined) { v = alignedPercentIdentity(rows[i], rows[j]); cache.set(key, v); }
        return v;
    };
    const chosen: number[] = [pool[0]];
    const inChosen = new Set<number>(chosen);
    while (chosen.length < K && chosen.length < pool.length) {
        let best = -1, bestScore = Infinity;
        for (const c of pool) {
            if (inChosen.has(c)) continue;
            const meanId = chosen.reduce((s, j) => s + pid(c, j), 0) / chosen.length;
            const score = targetId !== undefined ? Math.abs(meanId - targetId) : meanId;
            if (score < bestScore) { bestScore = score; best = c; }
        }
        if (best < 0) break;
        chosen.push(best); inChosen.add(best);
    }
    return chosen;
}

/** Build the Pfam fixture: subsample K sequences at a target divergence, KEEP the Pfam alignment
 *  columns (no re-alignment), and warm-start a BioNJ tree + History under LG. */
export async function buildPfamFixture(opts: NnMeasureOpts): Promise<Fixture> {
    if (!opts.pfamFile) throw new Error('pfam mode requires --pfam-file <path to PFxxxxx.sto>');
    const K = opts.subsample ?? opts.nLeaves;
    if (K < 3) throw new Error(`pfam subsample K must be >= 3; got ${K}`);
    const indel = { lambda: opts.lambda ?? PROTEIN_INDEL_DEFAULTS.lambda, mu: opts.mu ?? PROTEIN_INDEL_DEFAULTS.mu, r: opts.r ?? PROTEIN_INDEL_DEFAULTS.r };
    const lg = loadLG();
    const params: TKF92Params = { sub: lg.sub, indel };

    const rowsMap = parseGappedMSA(fs.readFileSync(opts.pfamFile, 'utf8'));
    const rows = [...rowsMap.values()];
    if (rows.length < K) throw new Error(`family ${path.basename(opts.pfamFile)} has ${rows.length} sequences, need >= ${K}`);

    const rng = seededRNG(opts.seedBase);
    const sel = selectByDivergence(rows, K, opts.targetIdentity, rng);

    // KEEP the curated Pfam alignment: build colAssignments (column index per residue) over the
    // selected rows, dropping only columns empty within the subset.  Residues → LG indices; drop
    // non-standard chars (X/B/Z/U/O/…) — their columns stay if another selected row has a residue.
    const W = Math.max(...sel.map((i) => rows[i].length));
    const colUsed: boolean[] = new Array(W).fill(false);
    for (const i of sel) { const r = rows[i]; for (let k = 0; k < r.length; k++) { const ch = r[k]; if (!AA_GAP.has(ch) && lg.charIndex.has(ch.toUpperCase())) colUsed[k] = true; } }
    const compact: number[] = new Array(W).fill(-1);
    let nCols = 0;
    for (let k = 0; k < W; k++) if (colUsed[k]) compact[k] = nCols++;

    const sequences: number[][] = [];
    const colAssignments: number[][] = [];
    const names: string[] = [];
    for (let s = 0; s < sel.length; s++) {
        const r = rows[sel[s]];
        const seq: number[] = []; const ca: number[] = [];
        for (let k = 0; k < r.length; k++) {
            const ch = r[k];
            if (AA_GAP.has(ch)) continue;
            const idx = lg.charIndex.get(ch.toUpperCase());
            if (idx === undefined) continue;   // non-standard residue: drop
            seq.push(idx); ca.push(compact[k]);
        }
        if (seq.length === 0) throw new Error(`selected pfam sequence #${sel[s]} has no standard residues`);
        sequences.push(seq); colAssignments.push(ca); names.push('S' + s);
    }

    // Aligner SKIPPED (msa supplied): the pipeline only runs distances → BioNJ tree → Fitch → History.
    const dense = params.sub.getRepresentativeDense();
    const Qsub = dense.getMatrix().toArray() as number[][];
    const pi = dense.getEqmProbs();
    const out = initialAlignmentPipelineAuto({
        sequences, names,
        params: { lambda: indel.lambda, mu: indel.mu, r: indel.r, Qsub, pi },
        msa: { colAssignments, nCols },
    });

    let sumId = 0, cnt = 0;
    for (let i = 0; i < sel.length; i++) for (let j = i + 1; j < sel.length; j++) { sumId += alignedPercentIdentity(rows[sel[i]], rows[sel[j]]); cnt++; }
    const meanPercentId = cnt ? (sumId / cnt) * 100 : 0;
    if (!opts.quiet) {
        console.error(`[nn-measure] pfam fixture: ${path.basename(opts.pfamFile)} K=${K} cols=${nCols} ` +
            `mean %id=${meanPercentId.toFixed(1)}%` +
            `${opts.targetIdentity !== undefined ? ` (target ${(opts.targetIdentity * 100).toFixed(0)}%)` : ' (max-divergence)'} ` +
            `mean len=${mean(sequences.map((s) => s.length)).toFixed(0)}`);
    }
    return { startH: out.history, params, meanPercentId };
}

/** Phase 1 — run ONE chain with logging on; collect rows + a (samples, iters) sequence for training.
 *  `residual` (on-policy re-logging): when set, the chain runs UNDER the current learned policy, so the
 *  logged rows + the windowed-MSD reward reflect the CURRENT policy's own trajectory (not the base's) — the
 *  logged `logWs` are then `β·sSubst + w·features`, i.e. the deltas the trainer learns are w.r.t. the
 *  collection policy.  Unset ⇒ collect under the base likelihood policy (the offline path). */
export async function collectTrainingData(fx: Fixture, opts: {
    seed: number; numIterations: number; thinning: number; burnIn: number; tmpDir: string;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    residual?: (ctx: any) => number;
}): Promise<{ rows: ReturnType<typeof readTrajectory>; samples: History[]; sampleIters: number[] }> {
    const trajPath = path.join(opts.tmpDir, `nn-measure-traj-${opts.seed}.jsonl`);
    const logger = makeTrajectoryLogger(trajPath);
    const samples: History[] = [];
    const sampleIters: number[] = [];
    const stride = Math.max(1, opts.thinning);   // bound memory: capture at the thinning cadence
    await runMCMC(fx.startH, baseConfig(fx, {
        seed: opts.seed, numIterations: opts.numIterations, thinning: opts.thinning, burnIn: opts.burnIn,
        logTrajectory: true, skipSampledHistoriesStorage: true, attachmentResidual: opts.residual,
        onProposal: logger.onProposal,
        onSample: (h: History, iter: number) => { if (iter % stride === 0) { samples.push(h); sampleIters.push(iter); } },
    }));
    await logger.close();
    const rows = readTrajectory(trajPath);
    try { fs.unlinkSync(trajPath); } catch { /* leave for debugging */ }
    return { rows, samples, sampleIters };
}

/** Phase 2 — train the linear residual offline (empty rows ⇒ zero residual ⇒ TRAINED == BASE). */
export function trainResidual(
    data: { rows: ReturnType<typeof readTrajectory>; samples: History[]; sampleIters: number[] },
    opts: { window: number; lr: number; epochs: number; l2: number; rewardWeights?: [number, number, number]; freezeFeatureIndices?: number[]; importanceClip?: number; gamma?: number },
): { weights: number[]; rewardMean: number; objectiveTrace: number[] } {
    if (data.rows.length === 0) return { weights: [], rewardMean: 0, objectiveTrace: [] };
    const res = trainFromData(data.rows, data.samples, data.sampleIters, opts);
    return { weights: res.weights, rewardMean: res.rewardMean, objectiveTrace: res.objectiveTrace };
}

/** Fix #3 — the ON-POLICY re-log loop.  R rounds of {collect a trajectory UNDER the current policy → take a
 *  few REINFORCE steps on that fresh data → accumulate the delta into `w`}.  Because each round re-collects
 *  (and re-measures the windowed-MSD reward) under the CURRENT policy, the gradient is on-policy at the start
 *  of each round and the reward reflects the policy's OWN mixing — so a policy that begins to collapse sees
 *  its reward fall and is pushed back, the corrective signal the frozen offline reward lacks.  This removes
 *  the off-policy STATE-distribution staleness the action-level importance weight could not.  The KEY
 *  diagnostic is the per-round `rewardMean` trace: does on-policy training RAISE the actual reward (RL works)
 *  or does it fall (the reward-attribution confound dominates even on-policy)? */
export async function trainOnPolicy(fx: Fixture, opts: {
    rounds: number; epochsPerRound: number; trainIters: number; thinning: number; burnIn: number; window: number;
    lr: number; l2: number; rewardWeights?: [number, number, number]; freezeFeatureIndices?: number[];
    importanceClip?: number; tmpDir: string; seedBase: number; quiet?: boolean;
}): Promise<{ weights: number[]; rounds: { deltaInf: number; totalInf: number; rewardMean: number; rows: number }[] }> {
    const D = FEATURE_DIM_V1;
    const wTotal = new Float64Array(D);
    const roundStats: { deltaInf: number; totalInf: number; rewardMean: number; rows: number }[] = [];
    for (let r = 0; r < opts.rounds; r++) {
        const scorer = makeLinearResidualScorer(wTotal);   // r=0 ⇒ zeros ⇒ base policy (bit-identical)
        const data = await collectTrainingData(fx, {
            seed: opts.seedBase - 1 - r, numIterations: opts.trainIters, thinning: opts.thinning,
            burnIn: opts.burnIn, tmpDir: opts.tmpDir, residual: scorer,
        });
        if (data.rows.length === 0) break;
        // A FEW steps on the fresh (on-policy) data — small so the delta stays near the collection policy.
        const res = trainResidual(data, {
            window: opts.window, lr: opts.lr, epochs: opts.epochsPerRound, l2: opts.l2,
            rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeFeatureIndices, importanceClip: opts.importanceClip,
        });
        let deltaInf = 0;
        for (let d = 0; d < D; d++) { wTotal[d] += res.weights[d] ?? 0; deltaInf = Math.max(deltaInf, Math.abs(res.weights[d] ?? 0)); }
        const totalInf = Math.max(0, ...Array.from(wTotal, Math.abs));
        roundStats.push({ deltaInf, totalInf, rewardMean: res.rewardMean, rows: data.rows.length });
        if (!opts.quiet) console.error(`[nn-measure]   on-policy round ${r + 1}/${opts.rounds}: ` +
            `rows=${data.rows.length} reward=${f(res.rewardMean, 4)} ‖δ‖∞=${f(deltaInf, 3)} ‖w‖∞=${f(totalInf, 3)}`);
    }
    return { weights: Array.from(wTotal), rounds: roundStats };
}

/** Lever 1 — the "GAME": on-policy training on a FRESH simulated episode EVERY round (Ian, 2026-07-04:
 *  "train ONLY on simulated data each time; regenerate data fresh for EVERY trajectory; start chain N
 *  prune-graft moves from truth").  Unlike {@link trainOnPolicy} (which re-logs under the current policy but
 *  on ONE fixed fixture), each round simulates a NEW truth (fresh random topology + branch lengths + data via
 *  `buildOracleFixture`) displaced `nDisplace` moves off truth, then re-logs UNDER THE CURRENT policy and
 *  takes a step.  Fresh diverse puzzles + a known truth per episode ⇒ no memorisation and an oracle to
 *  validate against; `nDisplace` is a difficulty dial with an optional curriculum (anneal start→end).
 *  Reward is the truth-free windowed/discounted displacement (matches deployment); a truth-referenced
 *  RF-to-truth reward is a named follow-on knob.  DB-safe for any weights (the firewall — training never
 *  touches acceptance).  The KEY diagnostic is the per-round `rewardMean`: on-policy fresh-episode training
 *  should RAISE the policy's own reward if the residual class helps (vs the biased-offline collapse). */
export async function trainOnPolicyGame(baseOpts: NnMeasureOpts, opts: {
    rounds: number; epochsPerRound: number; trainIters: number; thinning: number; burnIn: number; window: number;
    lr: number; l2: number; rewardWeights?: [number, number, number]; freezeFeatureIndices?: number[];
    importanceClip?: number; gamma?: number; tmpDir: string; seedBase: number; quiet?: boolean;
    /** Curriculum on the number of prune-graft moves the start is displaced off truth (defaults: both =
     *  `baseOpts.nDisplace` ⇒ constant difficulty). */
    nDisplaceStart?: number; nDisplaceEnd?: number;
}): Promise<{ weights: number[]; rounds: { deltaInf: number; totalInf: number; rewardMean: number; rows: number; nDisplace: number }[] }> {
    const D = FEATURE_DIM_V1;
    const wTotal = new Float64Array(D);
    const roundStats: { deltaInf: number; totalInf: number; rewardMean: number; rows: number; nDisplace: number }[] = [];
    const nStart = opts.nDisplaceStart ?? baseOpts.nDisplace;
    const nEnd = opts.nDisplaceEnd ?? baseOpts.nDisplace;
    for (let r = 0; r < opts.rounds; r++) {
        const frac = opts.rounds > 1 ? r / (opts.rounds - 1) : 0;
        const nDisplace = Math.max(0, Math.round(nStart + frac * (nEnd - nStart)));
        // FRESH episode: a new simulated truth + data + N-displaced start (distinct seedBase per round).
        const fx = await buildOracleFixture({ ...baseOpts, seedBase: opts.seedBase + r * 100003 + 1, nDisplace });
        const scorer = makeLinearResidualScorer(wTotal);   // r=0 ⇒ zeros ⇒ base policy (bit-identical)
        const data = await collectTrainingData(fx, {
            seed: opts.seedBase - 1 - r, numIterations: opts.trainIters, thinning: opts.thinning,
            burnIn: opts.burnIn, tmpDir: opts.tmpDir, residual: scorer,
        });
        if (data.rows.length === 0) {                       // a fresh episode may yield no regraft moves — skip it, don't abort the game
            roundStats.push({ deltaInf: 0, totalInf: Math.max(0, ...Array.from(wTotal, Math.abs)), rewardMean: 0, rows: 0, nDisplace });
            continue;
        }
        const res = trainResidual(data, {
            window: opts.window, lr: opts.lr, epochs: opts.epochsPerRound, l2: opts.l2,
            rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeFeatureIndices, importanceClip: opts.importanceClip, gamma: opts.gamma,
        });
        let deltaInf = 0;
        for (let d = 0; d < D; d++) { wTotal[d] += res.weights[d] ?? 0; deltaInf = Math.max(deltaInf, Math.abs(res.weights[d] ?? 0)); }
        const totalInf = Math.max(0, ...Array.from(wTotal, Math.abs));
        roundStats.push({ deltaInf, totalInf, rewardMean: res.rewardMean, rows: data.rows.length, nDisplace });
        if (!opts.quiet) console.error(`[nn-measure]   GAME round ${r + 1}/${opts.rounds} (N=${nDisplace}): ` +
            `rows=${data.rows.length} reward=${f(res.rewardMean, 4)} ‖δ‖∞=${f(deltaInf, 3)} ‖w‖∞=${f(totalInf, 3)}`);
    }
    return { weights: Array.from(wTotal), rounds: roundStats };
}

/** Phase 3 — run ONE arm (residual undefined ⇒ BASE) and compute every mixing metric. */
export async function runArm(fx: Fixture, opts: {
    label: string; seed: number; numIterations: number; thinning: number; burnIn: number;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    residual?: (ctx: any) => number; window: number; warmupIters: number;
}): Promise<ArmMetrics> {
    const cfg = baseConfig(fx, {
        seed: opts.seed, numIterations: opts.numIterations, thinning: opts.thinning, burnIn: opts.burnIn,
        attachmentResidual: opts.residual,
    });
    // JIT warm-up (both arms identical) so the timed run measures steady-state cost, not compilation.
    if (opts.warmupIters > 0) await runMCMC(fx.startH, baseConfig(fx, { seed: opts.seed, numIterations: opts.warmupIters, thinning: 1, attachmentResidual: opts.residual }));
    const t0 = performance.now();
    const result = await runMCMC(fx.startH, cfg);
    const wallSec = (performance.now() - t0) / 1000;

    const H = result.sampledHistories;
    const { topoESS, alignESS } = windowedStructureESS(H, { maxLag: 200 });
    const g = topologyTraceESSGuarded(H, { maxLag: 200 });
    const logLESS = lugsailESS([result.logLikelihoodThinned]);
    const msd = computeWindowedMSD(H, { window: opts.window });
    const ac = result.acceptanceCounts;
    const m: ArmMetrics = {
        label: opts.label, seed: opts.seed, wallSec, nSamples: H.length,
        topoESS, topoDistinct: g.distinct, topoFrozen: g.frozen, alignESS, logLESS,
        meanRfSq: mean(msd.rfSq), meanBlSq: mean(msd.blSq), meanAlnSq: mean(msd.alnSq),
        logLESSperSec: logLESS / wallSec,
        topoESSperSec: (Number.isFinite(topoESS) ? topoESS : 0) / wallSec,
        reattachAcc: ac.reattachMtm.accepted, reattachProp: ac.reattachMtm.proposed,
        pgaAcc: ac.pruneGraftAlign.accepted, pgaProp: ac.pruneGraftAlign.proposed,
    };
    if (fx.truth) {
        const { tree, rootNode, nodeName } = fx.truth;
        const rf = H.map((h) => robinsonFouldsDistance(tree, rootNode, nodeName.nodeToName, h.tree, rootNode, h.nodeName.nodeToName));
        m.finalRfToTruth = rf.length ? rf[rf.length - 1] : NaN;
        m.meanRfToTruth = mean(rf);
        m.pHitTruth = rf.length ? rf.filter((x) => x === 0).length / rf.length : 0;
    }
    return m;
}

/** Reduce N replicate arms to mean±sd on every numeric ArmMetrics key. */
export function summarizeArm(arms: ArmMetrics[]): Record<string, { mean: number; sd: number }> {
    const keys: (keyof ArmMetrics)[] = ['wallSec', 'nSamples', 'topoESS', 'topoDistinct', 'alignESS', 'logLESS',
        'meanRfSq', 'meanBlSq', 'meanAlnSq', 'logLESSperSec', 'topoESSperSec',
        'reattachAcc', 'reattachProp', 'pgaAcc', 'pgaProp', 'meanRfToTruth', 'pHitTruth', 'finalRfToTruth'];
    const out: Record<string, { mean: number; sd: number }> = {};
    for (const k of keys) {
        const vals = arms.map((a) => a[k] as number).filter((v) => typeof v === 'number' && Number.isFinite(v));
        out[k] = { mean: mean(vals), sd: sd(vals) };
    }
    out.__anyFrozen = { mean: arms.every((a) => a.topoFrozen) ? 1 : 0, sd: 0 };
    return out;
}

const f = (x: number, d = 2): string => (Number.isFinite(x) ? x.toFixed(d) : 'n/a');

/** Print the A/B table + the GO/NO-GO verdict; returns the verdict for the smoke test. */
export function printReport(
    base: Record<string, { mean: number; sd: number }>,
    trained: Record<string, { mean: number; sd: number }>,
    opts: { verdictThresholdPct: number; oracle: boolean; header: string; quiet?: boolean },
): { trainedWins: boolean; deltaPct: number; verdictMetric: string } {
    // PRIMARY metric = reattachMtm ACCEPTANCE RATE — the ONLY move the residual touches, wall-clock-free,
    // directly comparable at equal iters.  pruneGraftAlign accept rate is a NEGATIVE CONTROL (residual does
    // not touch it ⇒ BASE≈TRAINED; a divergence there flags a confound).  Aggregating across replicates uses
    // POOLED counts (mean(acc)/mean(prop) = ΣΣacc/Σprop), the correct binomial estimate.
    const rate = (s: Record<string, { mean: number; sd: number }>, acc: string, prop: string): number =>
        s[prop].mean > 0 ? s[acc].mean / s[prop].mean : 0;
    const bR = rate(base, 'reattachAcc', 'reattachProp'), tR = rate(trained, 'reattachAcc', 'reattachProp');
    const bC = rate(base, 'pgaAcc', 'pgaProp'), tC = rate(trained, 'pgaAcc', 'pgaProp');
    const verdictMetric = 'reattachAcceptRate';
    const deltaPct = bR > 0 ? (100 * (tR - bR) / bR) : (tR > 0 ? Infinity : 0);
    const trainedWins = (bR === 0 && tR > 0) || deltaPct > opts.verdictThresholdPct;
    const tag = trainedWins ? 'GO ✓'
        : (tR === 0 && bR > 0) || deltaPct < -opts.verdictThresholdPct ? 'NO-GO ✗' : 'INCONCLUSIVE';
    if (opts.quiet) return { trainedWins, deltaPct, verdictMetric };

    const pct = (x: number): string => (100 * x).toFixed(2) + '%';
    const row = (label: string, s: Record<string, { mean: number; sd: number }>, r: number, c: number): string =>
        `${label.padEnd(9)} ${(`${f(s.reattachAcc.mean, 0)}/${f(s.reattachProp.mean, 0)}`).padStart(13)} ${pct(r).padStart(8)} ` +
        `${(`${f(s.pgaAcc.mean, 0)}/${f(s.pgaProp.mean, 0)}`).padStart(13)} ${pct(c).padStart(8)} ` +
        `${f(s.topoDistinct.mean, 1).padStart(8)} ${f(s.meanRfSq.mean, 2).padStart(7)} ${f(s.topoESS.mean, 1).padStart(8)}` +
        (opts.oracle ? `  ${f(s.pHitTruth.mean, 2).padStart(5)} ${f(s.meanRfToTruth.mean, 2).padStart(6)}` : '');

    console.log(`\n=== NN-MEASURE A/B  ${opts.header} ===`);
    console.log(`ARM        reattach(a/p)   accept   pga-ctrl(a/p)    ctrl  topoDist    rfSq  topoESS` + (opts.oracle ? '   pHit  meanRF' : ''));
    console.log(row('BASE', base, bR, bC));
    console.log(row('TRAINED', trained, tR, tC));
    console.log(`\nVERDICT: TRAINED reattach-accept ${pct(tR)} vs BASE ${pct(bR)}  →  ${f(deltaPct, 1)}%  ` +
        `(threshold +${opts.verdictThresholdPct}%)  ⇒  ${tag}    [control pga-accept ${pct(bC)}→${pct(tC)}, should ≈ equal]`);
    return { trainedWins, deltaPct, verdictMetric };
}

/** End-to-end driver: build fixture → collect → train → A/B over paired seeds → report. */
export async function runNnMeasure(opts: NnMeasureOpts): Promise<{
    report: ReturnType<typeof printReport>; baseArms: ArmMetrics[]; trainedArms: ArmMetrics[]; weights: number[];
}> {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-measure-'));
    try {
        const fx = opts.mode === 'oracle' ? await buildOracleFixture(opts)
            : opts.mode === 'pfam' ? await buildPfamFixture(opts)
            : await buildSelfFixture(opts);

        // Phase 1+2: train the residual weights `w`.  ON-POLICY (rounds>1): the re-log loop (fix #3).
        // OFFLINE (default): one base chain (disjoint seed) + full-batch REINFORCE (the biased path, kept for
        // comparison / the importance-weight fix #2).
        const rw = opts.rewardWeights ?? [1, 1, 1];
        let weights: number[];
        if (opts.game) {
            const rounds = opts.gameRounds ?? opts.onPolicyRounds ?? 10;
            if (!opts.quiet) console.error(`[nn-measure] GAME (fresh simulated episode/round): ${rounds} rounds, ` +
                `N=${opts.nDisplaceStart ?? opts.nDisplace}→${opts.nDisplaceEnd ?? opts.nDisplace} from truth, ` +
                `reward [topo,branch,aln]=[${rw.join(',')}]; A/B on a held-out fresh oracle fixture (seed ${opts.seedBase}).`);
            const gp = await trainOnPolicyGame(opts, {
                rounds, epochsPerRound: opts.epochsPerRound ?? 1, trainIters: opts.trainIters,
                thinning: opts.thinning, burnIn: opts.burnIn, window: opts.window, lr: opts.lr ?? 0.05, l2: opts.l2 ?? 0,
                rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeAnchor ? [0] : undefined,
                importanceClip: opts.importanceClip, gamma: opts.gamma, tmpDir, seedBase: opts.seedBase, quiet: opts.quiet,
                nDisplaceStart: opts.nDisplaceStart, nDisplaceEnd: opts.nDisplaceEnd,
            });
            weights = gp.weights;
            if (!opts.quiet) {
                const rr = gp.rounds.filter(x => x.rows > 0);
                const first = rr[0]?.rewardMean ?? 0, last = rr[rr.length - 1]?.rewardMean ?? 0;
                console.error(`[nn-measure]   GAME reward trace: ${f(first, 4)} → ${f(last, 4)} over ${rr.length} scored rounds ` +
                    `(RL should RAISE it if the residual class helps).`);
            }
        } else if (opts.onPolicyRounds && opts.onPolicyRounds > 1) {
            if (!opts.quiet) console.error(`[nn-measure] ON-POLICY re-log: ${opts.onPolicyRounds} rounds × ` +
                `${opts.epochsPerRound ?? 10} epochs, reward [topo,branch,aln]=[${rw.join(',')}]${opts.importanceClip !== undefined ? `, IS-clip=${opts.importanceClip}` : ''}`);
            const op = await trainOnPolicy(fx, {
                rounds: opts.onPolicyRounds, epochsPerRound: opts.epochsPerRound ?? 1, trainIters: opts.trainIters,   // 1 = every accumulated step on-policy (audit 2026-07-04: >1 without IS-clip is biased)
                thinning: opts.thinning, burnIn: opts.burnIn, window: opts.window, lr: opts.lr ?? 0.05, l2: opts.l2 ?? 0,
                rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeAnchor ? [0] : undefined,
                importanceClip: opts.importanceClip, tmpDir, seedBase: opts.seedBase, quiet: opts.quiet,
            });
            weights = op.weights;
        } else {
            const data = await collectTrainingData(fx, {
                seed: opts.seedBase - 1, numIterations: opts.trainIters, thinning: opts.thinning, burnIn: opts.burnIn, tmpDir,
            });
            const trained = trainResidual(data, { window: opts.window, lr: opts.lr ?? 0.05, epochs: opts.epochs ?? 200, l2: opts.l2 ?? 0,
                rewardWeights: opts.rewardWeights, freezeFeatureIndices: opts.freezeAnchor ? [0] : undefined, importanceClip: opts.importanceClip });
            weights = trained.weights;
            if (!opts.quiet) {
                const ot = trained.objectiveTrace;
                console.error(`[nn-measure] OFFLINE: ${data.rows.length} reattach rows over ${data.samples.length} samples; ` +
                    `reward [topo,branch,aln]=[${rw.join(',')}]${opts.importanceClip !== undefined ? `; IS-clip=${opts.importanceClip}` : ''}; ` +
                    `train-objective ${ot.length ? `${f(ot[0], 4)} → ${f(ot[ot.length - 1], 4)}` : 'n/a'}`);
            }
        }
        const scorer = makeLinearResidualScorer(weights);
        if (!opts.quiet) console.error(`[nn-measure]   w = { ${FEATURE_NAMES_V1.map((nm, d) => `${nm}: ${f(weights[d] ?? 0, 3)}`).join(', ')} }`);

        // Phase 3: A/B over paired seeds (BASE and TRAINED share the seed; only the residual differs).
        const baseArms: ArmMetrics[] = [], trainedArms: ArmMetrics[] = [];
        const warmupIters = opts.warmupIters ?? 100;
        for (let rIdx = 0; rIdx < opts.nReplicates; rIdx++) {
            const common = { numIterations: opts.abIters, thinning: opts.thinning, burnIn: opts.burnIn, window: opts.window, warmupIters };
            // A stochastic forward-density NaN (the deliberate mcmc.ts guard) can throw mid-A/B on a
            // heavily-displaced fixture. It's ORTHOGONAL to the residual — it fires in the MTM weight
            // over the candidate set, identically in BOTH arms — so it's noise, not a NO-GO. Reseed the
            // WHOLE paired replicate (BASE and TRAINED must keep a shared seed) up to maxReseeds times
            // so one flaky draw can't nuke the sweep; a NaN that survives every reseed still THROWS
            // (a persistent kernel bug must stay loud, not be silently skipped).
            const maxReseeds = 4;
            let placed = false;
            for (let attempt = 0; attempt <= maxReseeds && !placed; attempt++) {
                const seed = opts.seedBase + 1000 + rIdx + attempt * 100000;
                try {
                    const b = await runArm(fx, { label: 'BASE', seed, residual: undefined, ...common });
                    const t = await runArm(fx, { label: 'TRAINED', seed, residual: scorer, ...common });
                    baseArms.push(b); trainedArms.push(t);   // push only after BOTH succeed (keeps pairing intact)
                    if (!opts.quiet) console.error(`[nn-measure] replicate ${rIdx + 1}/${opts.nReplicates} done (seed ${seed})`);
                    placed = true;
                } catch (e) {
                    const msg = e instanceof Error ? e.message : String(e);
                    const transient = /NaN|logSampledPathsProb|logSampledMidpointPathProb/.test(msg);
                    if (attempt < maxReseeds && transient) {
                        if (!opts.quiet) console.error(`[nn-measure] replicate ${rIdx + 1} seed ${seed} hit a kernel NaN — reseeding ` +
                            `(retry ${attempt + 1}/${maxReseeds}): ${msg.split('\n')[0]}`);
                    } else { throw e; }   // non-transient, or out of reseeds ⇒ stay loud
                }
            }
        }
        const header = `mode=${opts.mode}, leaves=${opts.mode === 'pfam' ? (opts.subsample ?? opts.nLeaves) : opts.nLeaves}, reps=${opts.nReplicates}, ab-iters=${opts.abIters}`;
        const report = printReport(summarizeArm(baseArms), summarizeArm(trainedArms),
            { verdictThresholdPct: opts.verdictThresholdPct, oracle: opts.mode === 'oracle', header, quiet: opts.quiet });
        if (opts.outJson) {
            const sum = (arms: ArmMetrics[], k: keyof ArmMetrics): number => arms.reduce((s, a) => s + ((a[k] as number) || 0), 0);
            const fin = (x: number): number | null => (Number.isFinite(x) ? x : null);   // Infinity/NaN ⇒ null (JSON-safe)
            // Acceptance = pooled COUNTS (additive).  ESS is per-CHAIN and NOT additive ⇒ emit per-replicate
            // ARRAYS with a topoFrozen flag (topoESS returns the artifact N when frozen), so the aggregator
            // drops frozen cells then takes a distribution / harmonic mean — never a sum.  Wall-clock-FREE:
            // no per-second fields (compared at equal abIters).
            const armCounts = (arms: ArmMetrics[]) => ({
                reattachAcc: sum(arms, 'reattachAcc'), reattachProp: sum(arms, 'reattachProp'),
            });
            const armMixing = (arms: ArmMetrics[]) => ({
                topoESS: arms.map((a) => fin(a.topoESS)), topoDistinct: arms.map((a) => a.topoDistinct),
                topoFrozen: arms.map((a) => a.topoFrozen), alignESS: arms.map((a) => fin(a.alignESS)),
                logLESS: arms.map((a) => fin(a.logLESS)), meanRfSq: arms.map((a) => a.meanRfSq),
                nSamples: arms.map((a) => a.nSamples),
            });
            // valid = both arms actually proposed reattachments (else the accept RATE is undefined — a degenerate
            // cell must NOT masquerade as data).  base-accept=0 with proposals>0 is a REAL result, not invalid.
            const valid = sum(baseArms, 'reattachProp') > 0 && sum(trainedArms, 'reattachProp') > 0;
            const cell = {
                cellId: opts.cellId ?? null, valid,
                family: opts.pfamFile ? path.basename(opts.pfamFile) : opts.mode,
                targetIdentity: opts.targetIdentity ?? null, meanPercentId: fx.meanPercentId ?? null,
                K: opts.subsample ?? opts.nLeaves,
                seedBase: opts.seedBase, reps: opts.nReplicates, abIters: opts.abIters,
                base: armCounts(baseArms), trained: armCounts(trainedArms),
                baseMixing: armMixing(baseArms), trainedMixing: armMixing(trainedArms),
                weights, deltaPct: fin(report.deltaPct),
            };
            fs.appendFileSync(opts.outJson, JSON.stringify(cell) + '\n');   // atomic O_APPEND < PIPE_BUF ⇒ concurrency-safe
        }
        return { report, baseArms, trainedArms, weights };
    } finally {
        try { fs.rmSync(tmpDir, { recursive: true, force: true }); } catch { /* best-effort */ }
    }
}

// --- tsx entry (NOT the evolmoves CLI). ---
if (isEntryModule(import.meta.url)) {
    const flag = (n: string, d: string): string => {
        const i = process.argv.indexOf(`--${n}`);
        return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d;
    };
    if (process.argv.includes('--gpu')) nnMeasureGpuPolicy = flag('gpu', 'felsenstein') === 'both' ? 'both' : 'felsenstein';
    runNnMeasure({
        mode: (() => { const m = flag('mode', 'oracle'); return m === 'self' ? 'self' : m === 'pfam' ? 'pfam' : 'oracle'; })(),
        nLeaves: Number(flag('leaves', '6')), treeHeight: Number(flag('height', '1.0')), protein: flag('protein', '0') === '1',
        nReplicates: Number(flag('reps', '3')), trainIters: Number(flag('train-iters', '40000')), abIters: Number(flag('ab-iters', '40000')),
        thinning: Number(flag('thin', '5')), burnIn: Number(flag('burnin', '0')), window: Number(flag('window', '8')),
        nDisplace: Number(flag('displace', '4')), seedBase: Number(flag('seed', '1000')), verdictThresholdPct: Number(flag('threshold', '10')),
        pfamFile: flag('pfam-file', '') || undefined,
        outJson: flag('out-json', '') || undefined,
        cellId: flag('cell-id', '') || undefined,
        subsample: process.argv.includes('--subsample') ? Number(flag('subsample', '8')) : undefined,
        targetIdentity: process.argv.includes('--target-identity') ? Number(flag('target-identity', '0.3')) : undefined,
        maxSeqLength: Number(flag('max-seq', '200')), epochs: Number(flag('epochs', '200')),
        lr: Number(flag('lr', '0.05')), l2: Number(flag('l2', '0')),
        // --reward-weights "topo,branch,aln" (e.g. "1,0,0" to reward the attachment head for topology only).
        rewardWeights: (() => { const v = flag('reward-weights', ''); if (!v) return undefined;
            const p = v.split(',').map(Number); return p.length === 3 ? [p[0], p[1], p[2]] as [number, number, number] : undefined; })(),
        freezeAnchor: process.argv.includes('--freeze-anchor'),   // residual can't touch/invert the sSubst anchor
        importanceClip: process.argv.includes('--is-clip') ? Number(flag('is-clip', '10')) : undefined,   // off-policy correction
        onPolicyRounds: process.argv.includes('--on-policy-rounds') ? Number(flag('on-policy-rounds', '10')) : undefined,   // fix #3
        epochsPerRound: Number(flag('epochs-per-round', '1')),   // on-policy default (audit 2026-07-04)
        game: process.argv.includes('--game'),   // lever 1: fresh simulated episode per round
        gameRounds: process.argv.includes('--game-rounds') ? Number(flag('game-rounds', '20')) : undefined,
        nDisplaceStart: process.argv.includes('--displace-start') ? Number(flag('displace-start', '2')) : undefined,
        nDisplaceEnd: process.argv.includes('--displace-end') ? Number(flag('displace-end', '8')) : undefined,
        gamma: process.argv.includes('--gamma') ? Number(flag('gamma', '0.9')) : undefined,
        quiet: process.argv.includes('--quiet'),   // parallel sweep: suppress table, still writes --out-json
    }).then((r) => process.exit(r.report.trainedWins ? 0 : 0)).catch((e) => { console.error(e); process.exit(1); });
}
