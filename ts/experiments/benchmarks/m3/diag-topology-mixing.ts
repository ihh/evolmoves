/**
 * Topology-mixing diagnostic for the M3 Stage-3 failure (pTopoD=0 at 12 leaves).
 *
 * Runs the lean-mix kernel on the 12-leaf F-holdout fixture (seedBase 20260611,
 * the Stage-3 instance) from BOTH a truth init and a 5-PGA-displaced init, with
 * the onProposal hook instrumented, and reports:
 *   - per-move-type attempt / accept counts (so we see how many moves even
 *     attempt a topology change, and how many are accepted);
 *   - of the accepted SPR-family moves, how many actually changed the unrooted
 *     topology (RF(h_pre,h_proposed) > 0);
 *   - distinct topologies visited (RF-dedup over post-burn-in samples);
 *   - RF-distance-to-truth trajectory across the whole run (incl. burn-in);
 *   - topologyTraceESS.
 *
 *   npx tsx ts/experiments/benchmarks/m3/diag-topology-mixing.ts [numIter]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { robinsonFouldsDistance, topologyTraceESS } from '../../../diagnostics';
import { runMCMCAsync, AsyncMCMCConfig, MoveTypeAsync } from '../../../mcmc-runner-async';
import { MCMCMoveWeights } from '../../../mcmc-runner';
import { randomBifurcatingTree, buildProteinTkfParams, displaceHistory } from '../recovery';

const PROTEIN = 'arndcqeghilkmfpstwyv'.split('');
const LEAN: MCMCMoveWeights = { alignSubtree: 0.5, pruneGraftAlign: 0.5, pruneGraft: 0.5, treeScale: 1.0, branchSlide: 0.5 };
const ROOT = 2 * 12 - 2; // 12-leaf root node id (22); a valid node in every sampled tree (RF is unrooted)

// RF distance by leaf NAME between two histories' trees (matches recovery-worker usage).
function rfTo(a: History, b: History): number {
    return robinsonFouldsDistance(a.tree, ROOT, a.nodeName.nodeToName, b.tree, ROOT, b.nodeName.nodeToName);
}

async function runOne(
    label: string, init: History, truth: History, seed: number, numIter: number,
): Promise<void> {
    const attempts: Record<string, number> = {};
    const accepts: Record<string, number> = {};
    const topoChangedProposed: Record<string, number> = {};
    const topoChangedAccepted: Record<string, number> = {};
    const rfTraj: { iter: number; rf: number }[] = [];
    let cur = init;

    const cfg: AsyncMCMCConfig = {
        seed, numIter, params: buildProteinTkfParams(0.475, 0.5, 0.90), moveWeights: LEAN,
        asExpansionProb: 0.2, bandWidth: 24, logScaleBound: 0.5, burnIn: Math.floor(numIter * 0.2),
        thinning: 25, alphabet: PROTEIN, maxBranchLength: 10, gpuPolicy: 'neither',
        maxWallClockSeconds: 3600,
        onProposal: (h_pre, h_prop, iter, mv: MoveTypeAsync, acc) => {
            attempts[mv] = (attempts[mv] ?? 0) + 1;
            if (acc) accepts[mv] = (accepts[mv] ?? 0) + 1;
            if ((mv === 'pruneGraftAlign' || mv === 'pruneGraft') && h_prop) {
                const changed = rfTo(h_pre, h_prop) > 0;
                if (changed) topoChangedProposed[mv] = (topoChangedProposed[mv] ?? 0) + 1;
                if (changed && acc) topoChangedAccepted[mv] = (topoChangedAccepted[mv] ?? 0) + 1;
            }
        },
        onSample: (h, iter) => {
            cur = h;
            if (iter % 50 === 0) rfTraj.push({ iter, rf: rfTo(h, truth) });
        },
    };
    const res = await runMCMCAsync(init, cfg);
    const samples = res.sampledHistories;

    // Distinct topologies among post-burn-in samples (RF-dedup).
    const reps: History[] = [];
    let atTruth = 0;
    const rfToTruth: number[] = [];
    for (const s of samples) {
        const r = rfTo(s, truth); rfToTruth.push(r); if (r === 0) atTruth++;
        if (!reps.some(rep => rfTo(s, rep) === 0)) reps.push(s);
    }
    const minRF = Math.min(...rfTraj.map(p => p.rf), ...(rfToTruth.length ? rfToTruth : [Infinity]));
    const initRF = rfTo(init, truth);

    const tot = Object.values(attempts).reduce((a, b) => a + b, 0);
    console.log(`\n## ${label}  (numIter=${numIter}, init RF-to-truth=${initRF})`);
    console.log('move           | attempts |  accepts | acc-rate | topo-changed(prop/acc)');
    for (const mv of ['alignSubtree', 'pruneGraftAlign', 'pruneGraft', 'treeScale', 'branchSlide'] as const) {
        const a = attempts[mv] ?? 0, ac = accepts[mv] ?? 0;
        const tc = topoChangedProposed[mv] !== undefined ? `${topoChangedProposed[mv]}/${topoChangedAccepted[mv] ?? 0}` : '—';
        console.log(`${mv.padEnd(15)}| ${String(a).padStart(8)} | ${String(ac).padStart(8)} | ${(a ? ac / a : 0).toFixed(3).padStart(8)} | ${tc}`);
    }
    const topoAttempt = (attempts['pruneGraftAlign'] ?? 0) + (attempts['pruneGraft'] ?? 0);
    const topoAcceptedChanges = (topoChangedAccepted['pruneGraftAlign'] ?? 0) + (topoChangedAccepted['pruneGraft'] ?? 0);
    console.log(`topology-attempt fraction: ${(topoAttempt / tot).toFixed(3)} of ${tot} moves`);
    console.log(`ACCEPTED topology changes: ${topoAcceptedChanges} over the whole run (${(topoAcceptedChanges / numIter * 1000).toFixed(2)} per 1000 iter)`);
    console.log(`distinct topologies visited (post-burn-in): ${reps.length} over ${samples.length} samples`);
    console.log(`fraction of post-burn-in samples at TRUTH topology (pTopoT-equiv): ${(atTruth / samples.length).toFixed(3)}`);
    console.log(`RF-to-truth: init=${initRF}, min-ever=${minRF}, post-burn-in mean=${(rfToTruth.reduce((a, b) => a + b, 0) / rfToTruth.length).toFixed(1)}, final=${rfToTruth[rfToTruth.length - 1]}`);
    console.log(`topologyTraceESS (post-burn-in): ${topologyTraceESS(samples).toFixed(1)} of ${samples.length}`);
    console.log(`RF-to-truth trajectory (every 500 iter): ${rfTraj.filter(p => p.iter % 500 === 0).map(p => `${p.iter}:${p.rf}`).join('  ')}`);
}

async function main() {
    const numIter = Number(process.argv[2] ?? 5000);
    const params = buildProteinTkfParams(0.475, 0.5, 0.90);
    const truthRng = seededRNG(20260611); // F-holdout rep-0 seed
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, 12);
    const bk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const d = sampleUniformSimplex(truthRng, bk.length, 1.0); bk.forEach((k, i) => bl.set(k, d[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    console.log(`# 12-leaf F-holdout topology-mixing diagnostic (lean mix, seedBase 20260611)`);
    console.log(`# truth: ${[...truth.seqLen].filter(([n]) => n < 12).length} leaves, mean leaf L≈${([...truth.seqLen].filter(([n]) => n < 12).reduce((s, [, l]) => s + l, 0) / 12).toFixed(0)}`);

    // Truth init.
    await runOne('TRUTH-INIT', truth, truth, 20260611 + 1, numIter);
    // Displaced init (5 forced PGA moves off truth — the Stage-3 displacement).
    const dispRng = seededRNG(20260611 + 50 + 2);
    const displaced = displaceHistory(dispRng, truth, 5, params, 24);
    await runOne('DISPLACED-INIT (5 PGA)', displaced, truth, 20260611 + 1 + 2, numIter);
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
