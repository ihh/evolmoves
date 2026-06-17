/**
 * #35 — END-TO-END memo on/off MCMC timing (the honest chain-level number).
 *
 * Runs the SAME seeded chain (same seed, same iteration count, realistic CLI
 * move mix) with the column memo OFF then ON.  The memo is bit-identical, so the
 * two trajectories are identical — asserted by matching final logL + total
 * accepts — and the wall-clock delta is the pure memo effect on a whole chain
 * (diluted by the indel pair-HMM term, the proposal Forward DP, and traceback,
 * which the memo does NOT touch; and by the branch-length/topology moves in the
 * mix, which change the context → full recompute).
 *
 * Usage: npx tsx ts/experiments/benchmarks/column-memo-e2e.ts
 */
import { runMCMC } from '../../mcmc-runner';
import { makeTKFLogLikelihood } from '../../mcmc';
import { History } from '../../history';
import { resetColumnMemo } from '../../cache/column-memo';
import { resetFelsensteinCaches } from '../../cache/felsenstein-cache';
import { SimulateHistory } from '../../simulator';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap } from '../../tree';
import { TKF92Params } from '../../tkf';
import { buildProteinTkfParams, randomBifurcatingTree } from './recovery';

function build(nLeaves: number, treeHeight: number, seed: number): { h: History; p: TKF92Params } {
    const p = buildProteinTkfParams(0.475, 0.5, 0.90);
    const rng = seededRNG(seed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nLeaves);
    const bks = Array.from(tree);
    const bl: BranchLengthMap = new Map();
    const draw = sampleUniformSimplex(rng, bks.length, treeHeight);
    for (let i = 0; i < bks.length; i++) bl.set(bks[i], draw[i]);
    return { h: SimulateHistory(rng, tree, bl, rootNode, nodeName, p), p };
}

// Realistic CLI default move mix (alignment-heavy; treeScale/branchSlide/nni
// change the context so the memo can't help them — that dilution is the point).
const moveWeights = {
    alignSubtree: 5, alignBranch: 3, alignNode: 3,
    pruneGraftAlign: 1, pruneGraft: 1, nniAlign: 2, nni: 2, treeScale: 2, branchSlide: 3,
};

async function runChain(h: History, p: TKF92Params, iters: number): Promise<{ ms: number; finalHistory: History; accepts: number }> {
    const cfg = {
        seed: 20260617, numIterations: iters, params: p, moveWeights,
        subtreeExpansionProb: 0.5, bandWidth: 24, thinning: 10, burnIn: 0,
        logScaleBound: 0.1, skipSampledHistoriesStorage: true, gpuPolicy: 'neither',
        maxBranchLength: 10, maxInternalSeqLenRatio: 1.3,
    } as any;
    const t0 = process.hrtime.bigint();
    const res = await runMCMC(h, cfg);
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    let accepts = 0;
    for (const v of Object.values(res.acceptanceCounts as Record<string, { accepted: number }>)) accepts += v.accepted;
    return { ms, finalHistory: res.finalHistory, accepts };
}

/** Deterministic final-state logL (memo forced OFF) for the identity cross-check. */
async function cleanLL(h: History, p: TKF92Params): Promise<number> {
    const saved = process.env.EVOLMOVES_DISABLE_COLUMN_MEMO;
    process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = '1';
    const v = await makeTKFLogLikelihood(p)(h);
    if (saved === undefined) delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO; else process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = saved;
    return v;
}

(async () => {
    process.env.EVOLMOVES_DISABLE_WGSL = '1';
    console.log('# column-memo END-TO-END MCMC timing (#35) — LG protein, CLI move mix, banded(24), CPU/WASM\n');
    for (const sc of [{ n: 12, iters: 700 }, { n: 16, iters: 450 }]) {
        const { h, p } = build(sc.n, 1.0, 20260617 + sc.n);

        // memo OFF (== today's behaviour)
        process.env.EVOLMOVES_DISABLE_COLUMN_MEMO = '1';
        resetColumnMemo(); resetFelsensteinCaches();
        const off = await runChain(h, p, sc.iters);
        delete process.env.EVOLMOVES_DISABLE_COLUMN_MEMO;

        // memo ON
        resetColumnMemo(); resetFelsensteinCaches();
        const on = await runChain(h, p, sc.iters);

        const offLL = await cleanLL(off.finalHistory, p);
        const onLL = await cleanLL(on.finalHistory, p);
        const identical = Object.is(offLL, onLL) && off.accepts === on.accepts;
        console.log(`## n=${sc.n}  iters=${sc.iters}`);
        console.log(`   memo OFF: ${off.ms.toFixed(0)} ms  (${(1000 * sc.iters / off.ms).toFixed(0)} iter/s, ${off.accepts} accepts)`);
        console.log(`   memo ON : ${on.ms.toFixed(0)} ms  (${(1000 * sc.iters / on.ms).toFixed(0)} iter/s, ${on.accepts} accepts)`);
        console.log(`   chain identical (final logL + accepts): ${identical}`);
        console.log(`   END-TO-END speedup: ${(off.ms / on.ms).toFixed(2)}×  (${(100 * (1 - on.ms / off.ms)).toFixed(0)}% faster)`);
        console.log('');
    }
    console.log('# DONE');
})().catch(e => { console.error('E2E ERROR:', e); process.exit(2); });
