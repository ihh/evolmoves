/**
 * Replica-exchange demonstration for the 12-leaf topology-mixing failure.
 *
 * Single-cold-chain MCMC freezes alignment/topology at 12-leaf L≈307 (see
 * diag-topology-mixing.ts: SPR/realign acceptance ~0; displaced chain stalls at
 * RF≈11, never reaches truth).  This runs the SAME displaced instance through a
 * substitution-only temperature ladder and reports:
 *   - per-rung acceptance of the bold moves (alignSubtree / SPRA / SPR) — does
 *     tempering restore acceptance on the hot rungs?
 *   - cold-chain (T=1) topology mixing: distinct topologies, RF-to-truth
 *     trajectory, did it reach the true topology?
 *   - swap acceptance between adjacent rungs.
 *
 *   npx tsx ts/experiments/benchmarks/m3/diag-topology-replica.ts [numIter]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { robinsonFouldsDistance } from '../../../diagnostics';
import { runReplicaMCMC, ReplicaMCMCAsyncConfig } from '../../../replica-mcmc';
import { MCMCMoveWeights } from '../../../mcmc-runner';
import { randomBifurcatingTree, buildProteinTkfParams, displaceHistory } from '../recovery';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
const LEAN: MCMCMoveWeights = { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, treeScale: 1.0, branchSlide: 0.5 };
const ROOT = 2 * 12 - 2;
const TSUB = [1, 2, 4, 8, 16, 32];

function rfTo(a: History, b: History): number {
    return robinsonFouldsDistance(a.tree, ROOT, a.nodeName.nodeToName, b.tree, ROOT, b.nodeName.nodeToName);
}

async function main() {
    const numIter = Number(process.argv[2] ?? 5000);
    // mode: 'sub' (default) tempers substitution only; 'modelwide' tempers indel
    // too (flattens the alignment surface) with a hard internal-length cap to
    // control the indel-length runaway that model-wide tempering invites.
    const mode = process.argv[3] ?? 'sub';
    const indelLadder = mode === 'modelwide' ? TSUB : TSUB.map(() => 1);
    const maxIntLenRatio = mode === 'modelwide' ? 3 : undefined;
    console.log(`# mode=${mode}: T_indel=[${indelLadder}]${maxIntLenRatio ? `, maxInternalSeqLenRatio=${maxIntLenRatio}` : ''}`);
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(20260611);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, 12);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const d = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, d[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);

    const dispRng = seededRNG(20260611 + 50 + 2);
    const displaced = await displaceHistory(dispRng, truth, 5, params, 24);
    console.log(`# 12-leaf replica-exchange demo (lean mix, T_sub=[${TSUB}], indel all 1, swapInterval 50)`);
    console.log(`# displaced init RF-to-truth = ${rfTo(displaced, truth)}; numIter=${numIter} per rung`);

    const cfg: ReplicaMCMCAsyncConfig = {
        seed: 20260611 + 99, numIterations: numIter, params, moveWeights: LEAN, subtreeExpansionProb: 0.2,
        bandWidth: 24, logScaleBound: 0.5, burnIn: Math.floor(numIter * 0.2), thinning: 25,
        alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy: 'neither',
        temperatures: { sub: TSUB, indel: indelLadder }, swapInterval: 50,
        maxInternalSeqLenRatio: maxIntLenRatio,
        rungConcurrency: TSUB.length, maxWallClockSeconds: 3600,
    };
    const res = await runReplicaMCMC(displaced, cfg);

    // Per-rung acceptance of the bold moves.
    console.log('\n## Per-rung acceptance (rung 0 = cold T=1)');
    console.log('rung  T_sub | alignSubtree |   SPRA   |   SPR    | treeScale');
    res.allResults.forEach((r, i) => {
        const a = r.acceptanceCounts;
        const rate = (x: { accepted: number; proposed: number }) => x.proposed ? (x.accepted / x.proposed).toFixed(3) : '—';
        console.log(`${String(i).padStart(2)}   ${String(TSUB[i]).padStart(4)}  | ${rate(a.alignSubtree).padStart(12)} | ${rate(a.pruneGraftAlign).padStart(8)} | ${rate(a.pruneGraft).padStart(8)} | ${rate(a.treeScale).padStart(8)}`);
    });

    // Swap acceptance between adjacent rungs.
    console.log('\n## Swap acceptance (adjacent rungs)');
    console.log(res.swapStats.map(s => `${(s as any).lowerIndex ?? '?'}<->: ${JSON.stringify(s).slice(0, 120)}`).join('\n').slice(0, 600));

    // Cold-chain topology mixing.
    const cold = res.coldResult.sampledHistories;
    const reps: History[] = []; let atTruth = 0; const rfs: number[] = [];
    for (const s of cold) {
        const r = rfTo(s, truth); rfs.push(r); if (r === 0) atTruth++;
        if (!reps.some(rep => rfTo(s, rep) === 0)) reps.push(s);
    }
    console.log('\n## COLD chain (T=1) topology mixing');
    console.log(`post-burn-in samples: ${cold.length}`);
    console.log(`distinct topologies visited: ${reps.length}`);
    console.log(`fraction at TRUTH topology (pTopoD-equiv): ${(atTruth / cold.length).toFixed(3)}`);
    console.log(`RF-to-truth: min=${Math.min(...rfs)}, mean=${(rfs.reduce((a, b) => a + b, 0) / rfs.length).toFixed(1)}, final=${rfs[rfs.length - 1]}`);
    console.log(`(single-chain baseline was: stalled at RF≈11, fraction-at-truth 0.000)`);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
