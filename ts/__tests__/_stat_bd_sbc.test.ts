/**
 * F3 constant-rate birth-death (crBD) tree prior — GENERATIVE simulation-based
 * calibration (`\secref{bdpriors}`).
 *
 * The companion to `_stat_yule_sbc`, and the more discriminating of the two: the crBD
 * parameters (net diversification d = λ−μ, turnover ε = μ/λ) are resampled by METROPOLIS
 * slides (no closed-form conjugate), so this validates that those slides actually
 * EQUILIBRATE to the crBD-prior posterior — not just that a Gibbs formula matches.
 *
 * Draws (d⁰, ε⁰, tree⁰) from the term's exact joint `T ∝ exp(birthDeathTerm.logProb)` by
 * self-normalised importance resampling (the crBD times-normaliser is (d,ε)-dependent —
 * verified numerically — so a naive θ⁰ ~ hyperprior draw would target the wrong joint),
 * runs the (d, ε) slides against the fixed tree⁰, and ranks d⁰ and ε⁰ among the draws.
 * Correct sampling ⇒ ranks pool to Uniform ⇒ small χ².
 */
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { Tree, Node, BranchKey } from '../tree';
import {
    birthDeathTerm, birthDeathLogDensity, lambdaMuFromDiversificationTurnover,
} from '../timetree/birth-death';
import { rootAgeLogPrior } from '../timetree/yule';
import { drawTreePriorTruthSNIS, normalisedRank, intervalAgesAsc } from './__test_helpers__/tree-prior-sbc';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { mersenneTwisterRNG } from '../rng';

function emptyHistory(tree: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}
function mode2State(tree: Tree, nt: Map<Node, number>, root: Node, d: number, eps: number): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['bd.diversification', { kind: 'RealArray', value: [d] }],
        ['bd.turnover', { kind: 'RealArray', value: [eps] }],
    ]);
    return { history: emptyHistory(tree), extra };
}

interface DE { d: number; eps: number; }

describe('_stat_ crBD generative SBC (\\secref{bdpriors})', () => {
    it('(d, ε) Metropolis slides recover the prior posterior: ranks pool to uniform', () => {
        const N = 5, RATE_D = 1, RATE_ROOT = 1, RHO = 1, SURVIVAL = true;
        const R = 300;               // SBC replicates
        const K = 50_000;            // importance proposals per truth draw
        const ITERS = 9000, BURN = 3000, THIN = 6;   // posterior chain (MH slides)
        const BINS = 4;
        const CHI2_CRIT = 16.27;     // χ²_{3, 0.999}

        const term = birthDeathTerm({ diversificationPriorRate: RATE_D, samplingFraction: RHO, conditionOnSurvival: SURVIVAL });
        const ops = term.operators;
        const logTarget = (st: ChainState) => term.logProb(st);

        const rankD: number[] = [], rankE: number[] = [];
        const essAll: number[] = [];
        for (let rep = 0; rep < R; rep++) {
            const rng = mersenneTwisterRNG(80_001 + rep);
            const truth = drawTreePriorTruthSNIS<DE>({
                N, rng, K, rootAgePriorRate: RATE_ROOT,
                sampleTheta: (r) => {
                    let u = r(); while (u <= 0) u = r();
                    const d = -Math.log(u) / RATE_D;      // d ~ Exp
                    let eps = r(); while (eps <= 0 || eps >= 1) eps = r();   // ε ~ Uniform(0,1) open
                    return { d, eps };
                },
                // 2-component mixture envelope: the crBD peak time-scale runs from ~1/d (low
                // turnover, Yule-like) to ~1/λ (high turnover, the (λ−μe^{−rt})² denominator).
                // Neither single rate covers both — a mismatch collapses ess to ~10 — but the
                // {d, λ} mixture keeps the worst-case ess in the hundreds (probed).
                envelopeLambdas: ({ d, eps }) => [d, d / (1 - eps)],
                logTimesDensity: ({ d, eps }, w, n) => {
                    const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
                    const agesAsc = intervalAgesAsc(w, n);
                    const rootAge = agesAsc[agesAsc.length - 1];
                    return birthDeathLogDensity(agesAsc, n, lambda, mu, RHO, SURVIVAL)
                        + rootAgeLogPrior(rootAge, RATE_ROOT);
                },
            });
            essAll.push(truth.ess);

            // Posterior: fix tree⁰, run the (d, ε) slides with the runner's accept rule
            // (operator returns proposal HR; add Δ target logProb).
            let st = mode2State(truth.tree, truth.nodeTimes, truth.root, truth.theta.d, truth.theta.eps);
            let cur = logTarget(st);
            const chainD: number[] = [], chainE: number[] = [];
            for (let it = 0; it < ITERS; it++) {
                const op = ops[it % ops.length];
                const { proposed, logHR } = op.propose(st, rng);
                const prop = logTarget(proposed);
                let u = rng(); while (u <= 0) u = rng();
                if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
                if (it >= BURN && it % THIN === 0) {
                    chainD.push((st.extra.get('bd.diversification')!.value as number[])[0]);
                    chainE.push((st.extra.get('bd.turnover')!.value as number[])[0]);
                }
            }
            rankD.push(normalisedRank(truth.theta.d, chainD));
            rankE.push(normalisedRank(truth.theta.eps, chainE));
        }

        const chi2D = chiSquaredUniformity(histogramRanks(rankD, BINS));
        const chi2E = chiSquaredUniformity(histogramRanks(rankE, BINS));
        const sortedEss = [...essAll].sort((a, b) => a - b);
        const essP05 = sortedEss[Math.floor(0.05 * sortedEss.length)];   // 5th-percentile ess
        const essMed = sortedEss[Math.floor(0.5 * sortedEss.length)];
        console.log(`crBD-SBC d: counts=[${histogramRanks(rankD, BINS).join(',')}] χ²=${chi2D.toFixed(2)}`);
        console.log(`crBD-SBC ε: counts=[${histogramRanks(rankE, BINS).join(',')}] χ²=${chi2E.toFixed(2)}`);
        console.log(`crBD-SBC IS ess: min=${sortedEss[0].toFixed(0)} p05=${essP05.toFixed(0)} median=${essMed.toFixed(0)} /${K}`);
        // Importance-sampler health (fixed seeds ⇒ deterministic).  The {d, λ} mixture
        // envelope gives median ess ≈ 4200 and p05 ≈ 930; a single-rate regression collapses
        // both (single-λ: median 1074, p05 53; single-d: 311, 18 — measured).  Gate on the
        // stable median AND the tail-sensitive p05, both catching such a regression with
        // margin.  The single MIN (~10) is left to the near-critical (ε→1, μ→λ) boundary,
        // where NO fixed envelope is efficient and a lone low-ess truth draw is diluted
        // 1/300 in the histogram.  The rank χ² is the actual correctness gate.
        expect(essMed).toBeGreaterThan(2000);
        expect(essP05).toBeGreaterThan(400);
        expect(chi2D).toBeLessThan(CHI2_CRIT);
        expect(chi2E).toBeLessThan(CHI2_CRIT);
    });
});
