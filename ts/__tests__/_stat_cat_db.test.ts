/**
 * CAT (F2.5) detailed-balance gate: the combined DP-mixture sampler (Neal
 * Algorithm-8 reassignment Gibbs + per-class profile Dirichlet-RW MH, α held fixed)
 * must reproduce the EXACT Dirichlet-process posterior over the site-class partition
 * on a tiny fixture (`\secref{cat-inference}`).
 *
 * The fixture has just TWO alignment columns, so the partition posterior has two
 * outcomes — both columns share a class, or each has its own — and the exact
 * marginal is available in closed form up to a base-measure integral:
 *
 *   P(same) ∝ P_CRP(same)·∫ f_1(π) f_2(π) dG_0(π)
 *   P(diff) ∝ P_CRP(diff)·[∫ f_1(π) dG_0(π)]·[∫ f_2(π) dG_0(π)]
 *
 * where f_k(π) = ColumnProb(column k | Q_F81(π)) and G_0 = Dirichlet(a_π·1).  For two
 * items the CRP prior is P(same):P(diff) = 1:α, so the common Ewens factor cancels.
 * The G_0 integrals are estimated by a large Monte-Carlo average over π ~ G_0 (an
 * independent reference for the smooth 3-simplex integral).  A correct joint sampler's
 * partition marginal must match P(same) within Monte-Carlo tolerance.
 *
 * (Neal Algorithm 8 alone freezes each class's π at its creation-time draw; only WITH
 * the profile resample does the chain target the true DP posterior — hence the two
 * moves are validated together here.)
 */
import { catPoissonPrior, buildF81PoissonQ, readCatClass, CAT_ALPHA_SLOT } from '../cluster/cat';
import { parseTreeAndMSA } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { sampleDirichlet } from '../substmodels/gtr';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { ChainState, chainStateFromHistory } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

// Two columns, 3 taxa (+ internal placeholders).  The two columns carry different
// residue patterns so the posterior over "same class vs different" is interior.
function twoColHistory() {
    const rows = new Map<string, string>([
        ['A', 'ac'], ['B', 'ag'], ['C', 'tc'], ['P', '**'], ['R', '**'],
    ]);
    return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,C:0.6)R;', rows, dna).history;
}

const A_PI = 1;         // Dirichlet base-measure concentration (uniform on the simplex)
const ALPHA = 1;        // fixed CRP concentration

/** Exact posterior probability the two columns share a class (MC-integrated marginals). */
function exactPSame(history: ReturnType<typeof twoColHistory>, base: TKF92Params, N: number, rng: () => number): number {
    const ctx = buildClusterContext(history);
    const [c0, c1] = ctx.msa, root = ctx.root;
    const r0 = ColumnResidues(c0, history.seqs), r1 = ColumnResidues(c1, history.seqs);
    let e0 = 0, e1 = 0, e01 = 0;
    const aVec = [A_PI, A_PI, A_PI, A_PI];
    for (let n = 0; n < N; n++) {
        const pi = sampleDirichlet(aVec, rng);
        const pf = precomputeFelsensteinParams(buildF81PoissonQ(pi, base.sub), history.branchLength, history.tree, root);
        const f0 = Math.exp(ColumnLogProb(r0, c0, history.tree, pf, root));
        const f1 = Math.exp(ColumnLogProb(r1, c1, history.tree, pf, root));
        e0 += f0; e1 += f1; e01 += f0 * f1;
    }
    e0 /= N; e1 /= N; e01 /= N;
    // P(same) ∝ 1·E[f0 f1], P(diff) ∝ α·E[f0]·E[f1] (the shared Ewens factor cancels).
    return e01 / (e01 + ALPHA * e0 * e1);
}

/** Run the CAT sampler (reassign Gibbs + profile MH, α fixed); return P̂(same). */
async function samplerPSame(base: TKF92Params, history: ReturnType<typeof twoColHistory>, iters: number, burn: number, rng: () => number): Promise<number> {
    const term = catPoissonPrior(base, { alphaZ: ALPHA, dirichletConc: A_PI, auxClasses: 3, profileKappa: 300 });
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const reassign = term.operators.find(o => o.name === 'cat.reassignGibbs')!;
    const profile = term.operators.find(o => o.name === 'cat.profileSlide')!;
    const ctx = buildClusterContext(history);
    const k0 = ctx.colHash.get(ctx.msa[0])!, k1 = ctx.colHash.get(ctx.msa[1])!;

    let state: ChainState = chainStateFromHistory(history);
    for (const [k, v] of term.sampleInitial(rng, state)) state.extra.set(k, v);
    state.extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [ALPHA] });   // α held fixed

    let same = 0, n = 0;
    for (let it = 0; it < iters; it++) {
        // Reassignment sweep (Gibbs — always accept).
        state = reassign.propose(state, rng).proposed;
        const curLL = await override(history, {} as any, state.extra);
        const curPrior = term.logProb(state);
        // Per-class profile resample (M-H): logHR + Δloglik + Δprior.
        const { proposed, logHR } = profile.propose(state, rng);
        const newLL = await override(history, {} as any, proposed.extra);
        const newPrior = term.logProb(proposed);
        if (Math.log(rng()) < logHR + (newLL - curLL) + (newPrior - curPrior)) state = proposed;

        if (it >= burn) {
            const cc = readCatClass(state.extra);
            if ((cc.get(k0) ?? 0) === (cc.get(k1) ?? 0)) same++;
            n++;
        }
    }
    return same / n;
}

describe('CAT — detailed balance vs exact DP-mixture partition posterior', () => {
    jest.setTimeout(600_000);

    test('the reassign+profile sampler reproduces P(same class) on a 2-column fixture', async () => {
        const base = dnaBase();
        const h = twoColHistory();
        const exact = exactPSame(h, base, 120_000, mersenneTwisterRNG(4242));
        const mc = await samplerPSame(base, h, 9_000, 1_000, mersenneTwisterRNG(20260701));

        // The posterior must be genuinely interior (else the test is vacuous).
        expect(exact).toBeGreaterThan(0.05);
        expect(exact).toBeLessThan(0.95);
        // Sampler vs exact within Monte-Carlo tolerance.
        expect(Math.abs(mc - exact)).toBeLessThan(0.035);
    });
});
