/**
 * Why does AlignSubtree accept ~0% on the stuck state?  Decompose its logHR.
 *
 * From the D=1 displaced (stuck, bad-alignment) history, draw N AlignSubtree
 * proposals and split each proposal's logHR into:
 *   Q_rewind   = rewindLogHR                              (split-and-align Q ratio)
 *   Q_paths    = logSampledPathsRev − logSampledPathsFwd  (SamplePaths Q ratio)
 *   Target     = logTarget(h') − logTarget(h)             (likelihood ratio)
 *   logHR      = Q_rewind + Q_paths + Target              (= kernel's returned ratio)
 * and also dSub(h') − dSub(h): does the proposed alignment IMPROVE the
 * substitution term at all?
 *
 * Sweeps bandWidth (24 vs ∞).  The decisive readout:
 *   - if even the BEST proposal has Target ≪ 0  ⇒ the move can't FIND a better
 *     alignment in the envelope (proposal/band trap = efficiency problem);
 *   - if some proposals have Target > 0 but logHR < 0 via the Q terms ⇒ a
 *     proposal-density asymmetry rejects good moves.
 * Comparing band 24 vs ∞ tells us whether widening the envelope unlocks
 * better-target proposals.
 *
 *   npx tsx diag-as-reject-decompose.ts [D] [nProp] [subExp]
 */
import { sampleUniformSimplex } from '../../../mathutil';
import { BranchLengthMap, GetTreeNodes, degree } from '../../../tree';
import { History } from '../../../history';
import { SimulateHistory } from '../../../simulator';
import { seededRNG } from '../../../rng';
import { SampleSubtree, AlignSubtree, makeTKFLogLikelihood, makeTKFLogLikelihoodComponents } from '../../../mcmc';

async function main() {
    const D = Number(process.argv[2] ?? 1);
    const nProp = Number(process.argv[3] ?? 300);
    const subExp = Number(process.argv[4] ?? 0.2);
    const r = Number(process.argv[5] ?? 0.90);
    const nLeaves = Number(process.argv[6] ?? 12);
    const truthSeed = Number(process.argv[7] ?? 20260611);
    const dispSeed = 52;

    const { buildProteinTkfParams, randomBifurcatingTree, displaceHistory } = await import('../recovery');
    const params = buildProteinTkfParams(0.475, 0.5, r);
    const logL = makeTKFLogLikelihood(params);
    const comp = makeTKFLogLikelihoodComponents(params);

    const truthRng = seededRNG(truthSeed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(truthRng, nLeaves);
    const bkk = Array.from(tree); const bl: BranchLengthMap = new Map();
    const dd = sampleUniformSimplex(truthRng, bkk.length, 1.0); bkk.forEach((k, i) => bl.set(k, dd[i]));
    const truth = SimulateHistory(truthRng, tree, bl, rootNode, nodeName, params);
    const truthSub = comp(truth).logSub;

    const start = D === 0 ? truth : displaceHistory(seededRNG(truthSeed + dispSeed), truth, D, params, 24);
    const startSub = comp(start).logSub;
    const leafLens = Array.from(start.seqLen.entries()).filter(([n]) => degree(n, start.tree) === 1).map(([, L]) => L);
    const meanLeafL = leafLens.reduce((a, b) => a + b, 0) / Math.max(1, leafLens.length);
    console.log(`# nLeaves=${nLeaves} r=${r} meanLeafL=${meanLeafL.toFixed(0)} D=${D} start: logL=${logL(start).toFixed(1)} dSub(start−truth)=${(startSub - truthSub).toFixed(1)} subExp=${subExp} nProp=${nProp}`);

    for (const band of [24, Infinity]) {
        const rng = seededRNG(909);
        let nValid = 0, nAcc = 0, nTargetPos = 0, nSubImproved = 0;
        let sumTarget = 0, sumQrewind = 0, sumQpaths = 0;
        let bestTarget = -Infinity, bestSubGain = -Infinity;
        const targets: number[] = [];
        for (let p = 0; p < nProp; p++) {
            const [subtree, sRoot, leaves] = SampleSubtree(rng, start.tree, subExp);
            const filtered = leaves.filter(l => l !== sRoot);
            if (filtered.length < 2) continue;
            const nodes = new Set(GetTreeNodes(subtree)); nodes.add(sRoot);
            let h2: History, logHR: number, bd: any;
            try { [h2, logHR, bd] = AlignSubtree(rng, nodes, sRoot, filtered, start, band, params); }
            catch { continue; }
            nValid++;
            const target = bd.logTargetHistoryPrime - bd.logTargetHistory;
            const qPaths = bd.logSampledPathsProbRev_usingPostRebuild - bd.logProbSampledPathsFwd;
            const qRewind = bd.rewindLogHR;
            const subGain = (comp(h2).logSub) - startSub; // >0 ⇒ proposed alignment better on substitution
            sumTarget += target; sumQrewind += qRewind; sumQpaths += qPaths;
            targets.push(target);
            if (target > 0) nTargetPos++;
            if (subGain > 0) nSubImproved++;
            bestTarget = Math.max(bestTarget, target);
            bestSubGain = Math.max(bestSubGain, subGain);
            if (Math.log(rng()) < logHR) nAcc++;
        }
        const mean = (s: number) => (s / Math.max(1, nValid));
        targets.sort((a, b) => a - b);
        const med = targets.length ? targets[Math.floor(targets.length / 2)] : NaN;
        console.log(`band=${band === Infinity ? 'inf' : band}: valid=${nValid} accept=${nAcc}/${nValid} (${(nAcc / Math.max(1, nValid) * 100).toFixed(1)}%)`);
        console.log(`   Target: mean=${mean(sumTarget).toFixed(1)} median=${med.toFixed(1)} BEST=${bestTarget.toFixed(1)}  frac(Target>0)=${(nTargetPos / Math.max(1, nValid)).toFixed(3)}`);
        console.log(`   Q_rewind: mean=${mean(sumQrewind).toFixed(1)}   Q_paths: mean=${mean(sumQpaths).toFixed(1)}`);
        console.log(`   substitution: frac(proposed dSub better)=${(nSubImproved / Math.max(1, nValid)).toFixed(3)}  BEST subGain=${bestSubGain.toFixed(1)}`);
    }
}

main().then(() => process.exit(0)).catch(e => { console.error(e); process.exit(1); });
