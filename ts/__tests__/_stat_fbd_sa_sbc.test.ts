/**
 * F3.1 FBD sampled ancestors (`\secref{fbdsa}`, Gavryushkina et al. 2014) — GENERATIVE
 * simulation-based calibration of the full FBD-SA sampler.
 *
 * The roadmap listed "a generative SA SBC" as the remaining FBD-SA item (the density,
 * the RJMCMC toggle, and the degree-2 likelihood integration are SHIPPED, and the toggle
 * is DB-gated by `_stat_db_fbd_sa`).  This is that calibration: it ranks the CONTINUOUS
 * parameters (net diversification d, turnover ε, serial rate ψ) of the truth among
 * posterior draws produced by the WHOLE FBD-SA MCMC — the three (d, ε, ψ) slides RUN
 * ALONGSIDE the sampled-ancestor toggle (`makeSampledAncestorToggle`) and a t_p
 * node-height resample, with the SA-status of the flippable serial sample a genuine
 * LATENT the toggle moves.  Under exact sampling the pooled rank histogram is uniform
 * (Talts et al. 2018) ⇒ small χ².  A bug in a slide's equilibration OR in the toggle's
 * Hastings ratio (which would mis-weight the two modes, whose (d, ε, ψ)-conditionals
 * differ) shows up as a rank pile-up — so this calibrates the slides and the toggle as
 * ONE integrated sampler.
 *
 * ## Why this scoping (and what is deferred)
 *
 * A valid SBC draws the truth from the joint the sampler targets, then samples the
 * posterior and ranks the truth.  Here the DATA held fixed per replicate is the set of
 * SAMPLING TIMES (the dated tips / fossil ages — genuinely input data in FBD,
 * `ts/timetree/fbd.ts`), and the LATENTS are (d, ε, ψ) PLUS the tree's SA structure
 * (whether the flippable serial sample is a degree-2 sampled ancestor or a degree-1
 * terminal tip, and the free branching age t_p in the latter mode).  Because the
 * sampling times are DATA, the truth is drawn from the clean CONDITIONAL posterior
 * `p(θ, structure | times) ∝ prior(θ)·q(structure)·exp(fbdLogDensitySA)` by importance
 * resampling — with NO θ-dependent times-normaliser to fight (the subtlety that forced
 * the Yule/crBD truth to be drawn from the full joint; see
 * `__test_helpers__/tree-prior-sbc.ts` and `doc/findings/tree-prior-generative-sbc-2026-07-01.md`).
 * SBC's uniformity holds pointwise in the data, so generating a fresh (t_f, t_g) per
 * replicate gives coverage while each truth-draw stays exact.
 *
 * DEFERRED (documented, not built): a FULLY generative SBC that draws the entire
 * SA-structured timed tree — the NUMBER of serial samples and sampled ancestors, and all
 * their ages — from the term's joint.  That is a trans-dimensional importance-sampling
 * problem (variable count of SAs / serial tips) whose envelope is far harder to make
 * reliable than the Yule/crBD interval-width envelope, and a subtly-wrong envelope would
 * make the SBC pass/fail for the wrong reason (the finding's explicit warning).  The
 * tree-STRUCTURE prior is instead validated by the DB gates (`_stat_db_fbd_sa`, both
 * tree-prior-only and end-to-end with the real substitution + indel likelihood), which
 * pin the toggle's stationary distribution over (SA-status, t_p) at fixed parameters; the
 * SBC here adds the missing PARAMETER-calibration leg with the toggle live.  (The
 * separate multi-residue RJMCMC alignment integral for the toggle is a deliberate
 * deferral — see the roadmap.)
 */
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import {
    nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot,
    nodeTimesFromState, rootFromState,
} from '../tree-state';
import { Tree, Node, BranchKey, makeBranchKey, getDirectedTopology } from '../tree';
import { fbdTerm, sampledAncestorSet, makeSampledAncestorToggle } from '../timetree/fbd';
import { lambdaMuFromDiversificationTurnover } from '../timetree/birth-death';
import { normalisedRank, snisResample } from './__test_helpers__/tree-prior-sbc';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { mersenneTwisterRNG } from '../rng';
import * as fs from 'fs';
import * as path from 'path';

// Fixed FBD hyperparameters (r < 1 ⇒ sampled ancestors admissible).
const RATE_D = 1, RATE_PSI = 1, RATE_ROOT = 1, RHO = 1, R = 0.5, COND = false;

function emptyHistory(t: Tree): History {
    return {
        pairwise: new PairwiseAlignmentMap(), tree: t, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
    };
}

/** Build a Mode-2 state with the fixed FBD-SA slots + the (d, ε, ψ) parameter slots. */
function makeState(
    tree: Tree, nodeTimes: Map<Node, number>, root: Node, sa: number[],
    d: number, eps: number, psi: number,
): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nodeTimes)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        ['fbd.sampledAncestors', { kind: 'IntegerArray', value: sa }],
        ['bd.diversification', { kind: 'RealArray', value: [d] }],
        ['bd.turnover', { kind: 'RealArray', value: [eps] }],
        ['fbd.serialRate', { kind: 'RealArray', value: [psi] }],
    ]);
    return { history: emptyHistory(tree), extra };
}

// The two modes of the (proven `_stat_db_fbd_sa`) two-mode fixture.  Nodes: 0, 4 extant
// tips (age 0); 1 = the flippable serial sample (age t_f, DATA); 3 = root (age t_g, DATA);
// 2 = the leaf-mode branching node (free age t_p).
function leafState(tf: number, tg: number, tp: number, d: number, eps: number, psi: number): ChainState {
    const tree = new Set<BranchKey>([
        makeBranchKey(0, 2), makeBranchKey(1, 2), makeBranchKey(2, 3), makeBranchKey(4, 3),
    ]);
    return makeState(tree, new Map<Node, number>([[0, 0], [1, tf], [2, tp], [3, tg], [4, 0]]), 3, [], d, eps, psi);
}
function saState(tf: number, tg: number, d: number, eps: number, psi: number): ChainState {
    const tree = new Set<BranchKey>([makeBranchKey(0, 1), makeBranchKey(1, 3), makeBranchKey(4, 3)]);
    return makeState(tree, new Map<Node, number>([[0, 0], [1, tf], [3, tg], [4, 0]]), 3, [1], d, eps, psi);
}

/** The (d ~ Exp(RATE_D), ε ~ Uniform(0,1), ψ ~ Exp(RATE_PSI)) hyperprior log-density,
 *  used to strip the proposal-prior off the importance weight (ε contributes 0). */
function paramPriorLog(d: number, psi: number): number {
    return (Math.log(RATE_D) - RATE_D * d) + (Math.log(RATE_PSI) - RATE_PSI * psi);
}

describe('_stat_ FBD sampled-ancestor generative SBC (\\secref{fbdsa})', () => {
    it('(d, ε, ψ) slides + SA toggle recover the prior posterior: ranks pool to uniform', () => {
        const REPS = 300;            // SBC replicates
        const K = 20_000;            // importance proposals per truth draw
        const ITERS = 8000, BURN = 2000, THIN = 4;   // posterior chain
        const BINS = 4;
        const CHI2_CRIT = 16.27;     // χ²_{3, 0.999}

        // The term whose 3 slides + toggle the chain runs; its logProb is the target the
        // truth-draw weight and the chain both score (density + paramPrior + rootPrior).
        const term = fbdTerm({
            diversificationPriorRate: RATE_D, serialRatePriorRate: RATE_PSI,
            samplingFraction: RHO, conditionOnSampling: COND, rootAgePriorRate: RATE_ROOT,
            removalProb: R, sampledAncestorWeight: 1,   // r<1 ⇒ SA path + toggle included
        });
        const logTarget = (st: ChainState) => term.logProb(st);
        // Sanity: fbdTerm with r<1 exposes exactly the 3 slides + the toggle.
        expect(term.operators.map(o => o.name).sort()).toEqual(
            ['bd.diversificationSlide', 'bd.turnoverSlide', 'fbd.sampledAncestorToggle', 'fbd.serialRateSlide'],
        );

        const rankD: number[] = [], rankE: number[] = [], rankP: number[] = [];
        const essAll: number[] = [];
        const truths: Array<Record<string, number | boolean>> = [];

        for (let rep = 0; rep < REPS; rep++) {
            const seed = 90_001 + rep;
            const rng = mersenneTwisterRNG(seed);

            // --- Per-replicate DATA: the sampling times (t_f, t_g).  SBC uniformity holds
            //     pointwise in the data, so any generating distribution is valid; we vary
            //     them for coverage.  t_g (root) ∈ (0.7, 1.7); t_f (flippable sample) below it.
            const tg = 0.7 + rng();
            const tf = 0.15 + rng() * 0.4 * tg;   // 0 < t_f < t_g

            // --- Draw the truth (θ⁰, SA-status⁰, t_p⁰) from the CONDITIONAL posterior
            //     p(θ, structure | t_f, t_g) by self-normalised importance resampling.
            //     Proposal: θ ~ prior, mode ~ Bernoulli(0.5), t_p ~ Uniform(t_f, t_g) (leaf).
            //     Weight = target − proposal = (density + rootPrior[const]) − q(structure);
            //     the θ-prior cancels (proposed from it) and the constant rootPrior(t_g)
            //     cancels in the resample normalisation (t_g fixed within the replicate).
            const cand: Array<{ d: number; eps: number; psi: number; sa: boolean; tp: number }> = [];
            const logW: number[] = [];
            for (let k = 0; k < K; k++) {
                let u = rng(); while (u <= 0) u = rng();
                const d = -Math.log(u) / RATE_D;
                let eps = rng(); while (eps <= 0 || eps >= 1) eps = rng();
                let up = rng(); while (up <= 0) up = rng();
                const psi = -Math.log(up) / RATE_PSI;
                const sa = rng() < 0.5;
                const tp = tf + rng() * (tg - tf);
                const st = sa ? saState(tf, tg, d, eps, psi) : leafState(tf, tg, tp, d, eps, psi);
                const logqStruct = Math.log(0.5) + (sa ? 0 : -Math.log(tg - tf));
                const lp = logTarget(st);
                logW.push(Number.isFinite(lp) ? lp - paramPriorLog(d, psi) - logqStruct : -Infinity);
                cand.push({ d, eps, psi, sa, tp });
            }
            const { idx, ess } = snisResample(logW, rng);
            essAll.push(ess);
            const t = cand[idx];

            // --- Posterior chain from the truth: 3 slides + SA toggle + t_p resample,
            //     runner accept rule = logHR + Δ logTarget (mirrors mcmc-runner).
            const toggle = makeSampledAncestorToggle(1);
            const tpResample = (st: ChainState): { proposed: ChainState; logHR: number } => {
                if (sampledAncestorSet(st).has(1)) return { proposed: st, logHR: 0 };  // SA mode: no free t_p
                const root = rootFromState(st.extra)!;
                const p = getDirectedTopology(st.history.tree, root).parent.get(1);
                if (p === undefined) return { proposed: st, logHR: 0 };
                const nt = new Map(nodeTimesFromState(st.extra)!);
                nt.set(p, tf + rng() * (tg - tf));                                     // t_p ~ Uniform(t_f, t_g)
                const extra = new Map(st.extra); extra.set('tree.nodeTimes', nodeTimesStateSlot(nt));
                return { proposed: { history: st.history, extra }, logHR: 0 };
            };
            const proposers: Array<(st: ChainState) => { proposed: ChainState; logHR: number }> = [
                ...term.operators.map(op => (st: ChainState) => op.propose(st, rng)),
                tpResample,
            ];

            let st = t.sa ? saState(tf, tg, t.d, t.eps, t.psi) : leafState(tf, tg, t.tp, t.d, t.eps, t.psi);
            let cur = logTarget(st);
            const chainD: number[] = [], chainE: number[] = [], chainP: number[] = [];
            for (let it = 0; it < ITERS; it++) {
                const { proposed, logHR } = proposers[it % proposers.length](st);
                const prop = logTarget(proposed);
                let u = rng(); while (u <= 0) u = rng();
                if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
                if (it >= BURN && it % THIN === 0) {
                    chainD.push((st.extra.get('bd.diversification')!.value as number[])[0]);
                    chainE.push((st.extra.get('bd.turnover')!.value as number[])[0]);
                    chainP.push((st.extra.get('fbd.serialRate')!.value as number[])[0]);
                }
            }
            rankD.push(normalisedRank(t.d, chainD));
            rankE.push(normalisedRank(t.eps, chainE));
            rankP.push(normalisedRank(t.psi, chainP));
            truths.push({ rep, seed, tf, tg, d0: t.d, eps0: t.eps, psi0: t.psi, sa0: t.sa, tp0: t.tp, ess });
        }

        // Retain the truth datasets (SBC harness standard: full truth + seeds).  Written to
        // the gitignored test-results dir; the fixed seeds make every truth reproducible.
        try {
            const outDir = path.resolve(__dirname, '../../test-results');
            fs.mkdirSync(outDir, { recursive: true });
            fs.writeFileSync(path.join(outDir, 'fbd-sa-sbc-truths.json'), JSON.stringify({
                config: { REPS, K, ITERS, BURN, THIN, RATE_D, RATE_PSI, RATE_ROOT, RHO, R, COND }, truths,
            }, null, 2));
        } catch (e) { console.warn(`fbd-sa SBC: could not persist truths (${e})`); }

        const chi2D = chiSquaredUniformity(histogramRanks(rankD, BINS));
        const chi2E = chiSquaredUniformity(histogramRanks(rankE, BINS));
        const chi2P = chiSquaredUniformity(histogramRanks(rankP, BINS));
        const sortedEss = [...essAll].sort((a, b) => a - b);
        const essP05 = sortedEss[Math.floor(0.05 * sortedEss.length)];
        const essMed = sortedEss[Math.floor(0.5 * sortedEss.length)];
        /* eslint-disable no-console */
        console.log(`FBD-SA SBC d: counts=[${histogramRanks(rankD, BINS).join(',')}] χ²=${chi2D.toFixed(2)}`);
        console.log(`FBD-SA SBC ε: counts=[${histogramRanks(rankE, BINS).join(',')}] χ²=${chi2E.toFixed(2)}`);
        console.log(`FBD-SA SBC ψ: counts=[${histogramRanks(rankP, BINS).join(',')}] χ²=${chi2P.toFixed(2)}`);
        console.log(`FBD-SA SBC IS ess: min=${sortedEss[0].toFixed(0)} p05=${essP05.toFixed(0)} median=${essMed.toFixed(0)} /${K}`);
        /* eslint-enable no-console */
        // Importance-sampler health (the conditional-posterior draw is easy here — the tiny
        // tree makes exp(density) a mild function of θ).  Not the correctness gate (χ² is),
        // but a regression guard on the truth-draw.
        expect(essMed).toBeGreaterThan(K * 0.1);
        expect(essP05).toBeGreaterThan(K * 0.02);
        // The correctness gate: ranks of the truth (d, ε, ψ) pool to uniform under the
        // integrated (slides + SA toggle) sampler.
        expect(chi2D).toBeLessThan(CHI2_CRIT);
        expect(chi2E).toBeLessThan(CHI2_CRIT);
        expect(chi2P).toBeLessThan(CHI2_CRIT);
    });
});
