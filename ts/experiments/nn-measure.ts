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
import { runMCMC, MCMCConfig, MCMCMoveWeights } from '../mcmc-runner';
import { History } from '../history';
import { TKF92Params } from '../tkf';
import { BranchKey, Tree, Node, makeBranchKey } from '../tree';
import { NodeNameMap } from '../msa';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { seededRNG } from '../rng';
import { sampleUniformSimplex } from '../mathutil';
import { SimulateHistory } from '../simulator';
import { makeTrajectoryLogger } from '../nn-trajectory-logger';
import { readTrajectory } from './nn-replay';
import { trainFromData } from './nn-train-run';
import { makeLinearResidualScorer } from '../nn-train';
import { FEATURE_NAMES_V1, FEATURE_DIM_V1 } from '../nn-features';
import { windowedStructureESS, lugsailESS, topologyTraceESSGuarded, robinsonFouldsDistance } from '../diagnostics';
import { computeWindowedMSD } from '../nn-reward';
import { isEntryModule } from './entry-guard';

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
}

/** Per-arm mixing metrics from one runMCMC result + its measured wall seconds. */
export interface ArmMetrics {
    label: string; seed: number; wallSec: number; nSamples: number;
    topoESS: number; topoDistinct: number; topoFrozen: boolean; alignESS: number; logLESS: number;
    meanRfSq: number; meanBlSq: number; meanAlnSq: number;
    logLESSperSec: number; topoESSperSec: number;
    finalRfToTruth?: number; meanRfToTruth?: number; pHitTruth?: number;
}

export interface NnMeasureOpts {
    mode: 'oracle' | 'self';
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
    lambda?: number; mu?: number; r?: number; quiet?: boolean;
}

/** The shared base config; both arms differ ONLY in `seed` + `attachmentResidual` (injected via `over`). */
export function baseConfig(fx: Fixture, over: Partial<MCMCConfig>): MCMCConfig {
    const moveWeights: MCMCMoveWeights = {
        alignSubtree: 0, alignBranch: 3, alignNode: 2,
        pruneGraftAlign: 2, pruneGraft: 0, reattachMtm: 2,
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
        gpuPolicy: 'neither',                    // deterministic CPU timing (both arms identical)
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
    opts: { window: number; lr: number; epochs: number; l2: number; rewardWeights?: [number, number, number]; freezeFeatureIndices?: number[]; importanceClip?: number },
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
    const m: ArmMetrics = {
        label: opts.label, seed: opts.seed, wallSec, nSamples: H.length,
        topoESS, topoDistinct: g.distinct, topoFrozen: g.frozen, alignESS, logLESS,
        meanRfSq: mean(msd.rfSq), meanBlSq: mean(msd.blSq), meanAlnSq: mean(msd.alnSq),
        logLESSperSec: logLESS / wallSec,
        topoESSperSec: (Number.isFinite(topoESS) ? topoESS : 0) / wallSec,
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
    const keys: (keyof ArmMetrics)[] = ['wallSec', 'nSamples', 'topoESS', 'alignESS', 'logLESS',
        'meanRfSq', 'meanBlSq', 'meanAlnSq', 'logLESSperSec', 'topoESSperSec', 'meanRfToTruth', 'pHitTruth', 'finalRfToTruth'];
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
    // Topology mixing is the go/no-go (§5); fall back to logL-ESS/s when topology is frozen in both arms.
    const bothFrozen = base.__anyFrozen.mean === 1 && trained.__anyFrozen.mean === 1;
    const verdictMetric = bothFrozen ? 'logLESSperSec' : 'topoESSperSec';
    const b = base[verdictMetric].mean, t = trained[verdictMetric].mean;
    const deltaPct = b > 0 ? (100 * (t - b) / b) : (t > 0 ? Infinity : 0);
    const trainedWins = deltaPct > opts.verdictThresholdPct;
    const tag = !Number.isFinite(deltaPct) ? 'INCONCLUSIVE' : trainedWins ? 'GO ✓' : deltaPct < -opts.verdictThresholdPct ? 'NO-GO ✗' : 'INCONCLUSIVE';
    if (opts.quiet) return { trainedWins, deltaPct, verdictMetric };

    const row = (label: string, s: Record<string, { mean: number; sd: number }>): string =>
        `${label.padEnd(9)} ${f(s.nSamples.mean, 0).padStart(6)} ${(f(s.wallSec.mean, 1) + '±' + f(s.wallSec.sd, 1)).padStart(10)} ` +
        `${f(s.logLESS.mean, 0).padStart(8)} ${f(s.topoESS.mean, 1).padStart(8)} ${f(s.alignESS.mean, 0).padStart(9)} ` +
        `${f(s.logLESSperSec.mean, 2).padStart(10)} ${f(s.topoESSperSec.mean, 3).padStart(10)} ` +
        `${f(s.meanRfSq.mean, 2).padStart(7)} ${f(s.meanAlnSq.mean, 3).padStart(7)}` +
        (opts.oracle ? `  ${f(s.pHitTruth.mean, 2).padStart(5)} ${f(s.meanRfToTruth.mean, 2).padStart(6)}` : '');

    console.log(`\n=== NN-MEASURE A/B  ${opts.header} ===`);
    console.log(`ARM        nSamp    wallSec   logL-ESS  topo-ESS  align-ESS  logLESS/s  topoESS/s   rfSq   alnSq` + (opts.oracle ? '   pHit  meanRF' : ''));
    console.log(row('BASE', base));
    console.log(row('TRAINED', trained));
    console.log(`\nVERDICT: TRAINED ${verdictMetric} = ${f(t, 3)} vs BASE ${f(b, 3)}  →  ${f(deltaPct, 1)}%  ` +
        `(threshold +${opts.verdictThresholdPct}%${bothFrozen ? ', topology frozen ⇒ logL fallback' : ''})  ⇒  ${tag}`);
    return { trainedWins, deltaPct, verdictMetric };
}

/** End-to-end driver: build fixture → collect → train → A/B over paired seeds → report. */
export async function runNnMeasure(opts: NnMeasureOpts): Promise<{
    report: ReturnType<typeof printReport>; baseArms: ArmMetrics[]; trainedArms: ArmMetrics[]; weights: number[];
}> {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-measure-'));
    try {
        const fx = opts.mode === 'oracle' ? await buildOracleFixture(opts) : await buildSelfFixture(opts);

        // Phase 1+2: train the residual weights `w`.  ON-POLICY (rounds>1): the re-log loop (fix #3).
        // OFFLINE (default): one base chain (disjoint seed) + full-batch REINFORCE (the biased path, kept for
        // comparison / the importance-weight fix #2).
        const rw = opts.rewardWeights ?? [1, 1, 1];
        let weights: number[];
        if (opts.onPolicyRounds && opts.onPolicyRounds > 1) {
            if (!opts.quiet) console.error(`[nn-measure] ON-POLICY re-log: ${opts.onPolicyRounds} rounds × ` +
                `${opts.epochsPerRound ?? 10} epochs, reward [topo,branch,aln]=[${rw.join(',')}]${opts.importanceClip !== undefined ? `, IS-clip=${opts.importanceClip}` : ''}`);
            const op = await trainOnPolicy(fx, {
                rounds: opts.onPolicyRounds, epochsPerRound: opts.epochsPerRound ?? 10, trainIters: opts.trainIters,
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
            const seed = opts.seedBase + 1000 + rIdx;
            const common = { numIterations: opts.abIters, thinning: opts.thinning, burnIn: opts.burnIn, window: opts.window, warmupIters };
            baseArms.push(await runArm(fx, { label: 'BASE', seed, residual: undefined, ...common }));
            trainedArms.push(await runArm(fx, { label: 'TRAINED', seed, residual: scorer, ...common }));
            if (!opts.quiet) console.error(`[nn-measure] replicate ${rIdx + 1}/${opts.nReplicates} done (seed ${seed})`);
        }
        const header = `mode=${opts.mode}, leaves=${opts.nLeaves}, reps=${opts.nReplicates}, ab-iters=${opts.abIters}`;
        const report = printReport(summarizeArm(baseArms), summarizeArm(trainedArms),
            { verdictThresholdPct: opts.verdictThresholdPct, oracle: opts.mode === 'oracle', header, quiet: opts.quiet });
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
    runNnMeasure({
        mode: flag('mode', 'oracle') === 'self' ? 'self' : 'oracle',
        nLeaves: Number(flag('leaves', '6')), treeHeight: Number(flag('height', '1.0')), protein: flag('protein', '0') === '1',
        nReplicates: Number(flag('reps', '3')), trainIters: Number(flag('train-iters', '40000')), abIters: Number(flag('ab-iters', '40000')),
        thinning: Number(flag('thin', '5')), burnIn: Number(flag('burnin', '0')), window: Number(flag('window', '8')),
        nDisplace: Number(flag('displace', '4')), seedBase: Number(flag('seed', '1000')), verdictThresholdPct: Number(flag('threshold', '10')),
        maxSeqLength: Number(flag('max-seq', '200')), epochs: Number(flag('epochs', '200')),
        lr: Number(flag('lr', '0.05')), l2: Number(flag('l2', '0')),
        // --reward-weights "topo,branch,aln" (e.g. "1,0,0" to reward the attachment head for topology only).
        rewardWeights: (() => { const v = flag('reward-weights', ''); if (!v) return undefined;
            const p = v.split(',').map(Number); return p.length === 3 ? [p[0], p[1], p[2]] as [number, number, number] : undefined; })(),
        freezeAnchor: process.argv.includes('--freeze-anchor'),   // residual can't touch/invert the sSubst anchor
        importanceClip: process.argv.includes('--is-clip') ? Number(flag('is-clip', '10')) : undefined,   // off-policy correction
        onPolicyRounds: process.argv.includes('--on-policy-rounds') ? Number(flag('on-policy-rounds', '10')) : undefined,   // fix #3
        epochsPerRound: Number(flag('epochs-per-round', '10')),
    }).then((r) => process.exit(r.report.trainedWins ? 0 : 0)).catch((e) => { console.error(e); process.exit(1); });
}
