/**
 * F3 Yule pure-birth tree prior — GENERATIVE simulation-based calibration
 * (`\secref{yuleprior}`).
 *
 * Draws (λ⁰, tree⁰) from the term's exact joint `T ∝ exp(yuleTerm.logProb)` by
 * self-normalised importance resampling (see `__test_helpers__/tree-prior-sbc.ts` for
 * why a forward simulator is the wrong recipe here — the crown-conditioned density's
 * times-normaliser is `∝ 1/λ`, so the joint's λ-marginal is NOT the Exp hyperprior),
 * then runs the term's conjugate-Gamma λ-Gibbs against the fixed tree⁰ and ranks λ⁰
 * among the draws.  Correct sampling ⇒ ranks pool to Uniform ⇒ small χ².  A miscoded
 * density / tree-stat / Gibbs shape would pile the ranks at an end.
 */
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { Tree, Node, BranchKey } from '../tree';
import { yuleTerm, yuleLogDensity, rootAgeLogPrior } from '../timetree/yule';
import { drawTreePriorTruthSNIS, normalisedRank, intervalTreeLen } from './__test_helpers__/tree-prior-sbc';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { mersenneTwisterRNG } from '../rng';

function emptyHistory(tree: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(tree: Tree, nodeTimes: Map<Node, number>, root: Node, lambda: number): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['yule.lambda', { kind: 'RealArray', value: [lambda] }],
    ]);
    return { history: emptyHistory(tree), extra };
}

describe('_stat_ Yule generative SBC (\\secref{yuleprior})', () => {
    it('conjugate λ-Gibbs recovers the prior posterior: λ⁰ ranks pool to uniform', () => {
        const N = 5, RATE_LAMBDA = 1, RATE_ROOT = 1;
        const R = 300;               // SBC replicates
        const K = 40_000;            // importance proposals per truth draw
        const M = 1200;              // λ-Gibbs draws per posterior
        const BINS = 4;              // rank-histogram bins
        const CHI2_CRIT = 16.27;     // χ²_{3, 0.999} — loose vs MC noise, tight vs a real bug

        const term = yuleTerm({ lambdaPriorRate: RATE_LAMBDA, rootAgePriorRate: RATE_ROOT });
        const gibbs = term.operators.find((o) => o.name === 'yule.lambdaGibbs')!;

        const ranks: number[] = [];
        let essMin = Infinity;
        for (let rep = 0; rep < R; rep++) {
            const rng = mersenneTwisterRNG(70_001 + rep);
            const truth = drawTreePriorTruthSNIS<number>({
                N, rng, K, rootAgePriorRate: RATE_ROOT,
                sampleTheta: (r) => { let u = r(); while (u <= 0) u = r(); return -Math.log(u) / RATE_LAMBDA; },
                envelopeLambdas: (lam) => [lam],   // single component = exact Yule conditional
                logTimesDensity: (lam, w, n) => {
                    const treeLen = intervalTreeLen(w, n);
                    const rootAge = w.slice(2, n + 1).reduce((s, x) => s + x, 0);   // t_1 = Σ w_k
                    return yuleLogDensity(n, treeLen, lam) + rootAgeLogPrior(rootAge, RATE_ROOT);
                },
            });
            essMin = Math.min(essMin, truth.ess);

            // Posterior: fix tree⁰, draw λ from the exact conjugate Gibbs M times.
            let st = mode2State(truth.tree, truth.nodeTimes, truth.root, truth.theta);
            const chain: number[] = [];
            for (let m = 0; m < M; m++) {
                const { proposed } = gibbs.propose(st, rng);
                chain.push((proposed.extra.get('yule.lambda')!.value as number[])[0]);
                st = proposed;
            }
            ranks.push(normalisedRank(truth.theta, chain));
        }

        const counts = histogramRanks(ranks, BINS);
        const chi2 = chiSquaredUniformity(counts);
        console.log(`Yule-SBC λ: R=${ranks.length} counts=[${counts.join(',')}] χ²=${chi2.toFixed(2)} (min IS ess=${essMin.toFixed(0)}/${K})`);
        expect(essMin).toBeGreaterThan(K * 0.05);   // importance sampler healthy
        expect(chi2).toBeLessThan(CHI2_CRIT);
    });
});
