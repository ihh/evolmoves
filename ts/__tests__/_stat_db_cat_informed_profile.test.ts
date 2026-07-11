/**
 * CAT data-informed profile move (`\secref{cat-datainformed-profile}`) — the DECISIVE
 * detailed-balance gate.
 *
 * The move proposes a class equilibrium π' from the DATA in the class's columns (an
 * expected residue-occupancy Dirichlet, \eqref{eq:catoccupancy}) and metropolizes it
 * against the true CAT likelihood via the reverse-E-step firewall (\eqref{eq:catinformedhr}).
 * Correctness rests ENTIRELY on the exact Hastings ratio — a data-informed proposal that
 * mis-shaped π would merely mix badly, but a mis-wired Hastings ratio would BIAS the
 * sampler.  This test is the proof that the wiring is exact.
 *
 * Fixture: a SINGLE class holding all the alignment columns (a fixed partition — no
 * reassignment).  The exact profile posterior is then
 *
 *   p(π | data) ∝ Dir(π; a_π·1) · Π_c f_c(π),   f_c(π) = ColumnProb(c | Q_F81(π)),
 *
 * a smooth density on the 3-simplex.  Its moments and a marginal are computed by an
 * INDEPENDENT, NOISE-FREE deterministic quadrature over a uniform simplex grid (each lattice
 * point weighted by Dir(π;a_π)·Π f_c(π)) — sharing no code with the MCMC move.  Running the
 * informed move ALONE must reproduce them.  (An earlier importance-sampling reference had too
 * low an effective sample size on this peaked 4-column target to pin the π₀ marginal tightly;
 * the grid reference has zero Monte-Carlo error, so the residual TV is purely MCMC sampling noise.)
 */
import { catPoissonPrior, buildF81PoissonQ, CAT_ALPHA_SLOT, readProfiles } from '../cluster/cat';
import { parseTreeAndMSA } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { ChainState, chainStateFromHistory } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const dna = ['a', 'c', 'g', 't'];
const A_PI = 1;   // Dirichlet base measure (uniform on the simplex)

function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

// Four taxa, several columns with a varied-but-interior residue composition (so the
// profile posterior is genuinely away from the corners AND away from uniform).
function history() {
    const rows = new Map<string, string>([
        ['A', 'aacg'], ['B', 'aatt'], ['C', 'aacg'], ['D', 'aacg'],
        ['P', '****'], ['Q', '****'], ['R', '****'],
    ]);
    return parseTreeAndMSA('(((A:0.3,B:0.35)P:0.2,C:0.4)Q:0.25,D:0.5)R;', rows, dna).history;
}

/** Exact profile posterior moments by DETERMINISTIC quadrature over a uniform simplex grid:
 *  each interior lattice point π = (i,j,k,l)/G is weighted by Dir(π;a_π)·Π_c f_c(π). */
function exactPosterior(h: ReturnType<typeof history>, base: TKF92Params, G: number) {
    const ctx = buildClusterContext(h);
    const root = ctx.root;
    const cols = ctx.msa.map(c => ({ col: c, res: ColumnResidues(c, h.seqs) }));
    const mean = new Array(4).fill(0);
    let wsum = 0;
    const hist = new Array(10).fill(0);   // marginal of π[0] on [0,1) in 10 bins
    for (let i = 1; i < G; i++) for (let j = 1; j < G - i; j++) for (let k = 1; k < G - i - j; k++) {
        const l = G - i - j - k;
        if (l < 1) continue;
        const pi = [i / G, j / G, k / G, l / G];
        const pf = precomputeFelsensteinParams(buildF81PoissonQ(pi, base.sub), h.branchLength, h.tree, root);
        let logw = 0;
        for (const { col, res } of cols) logw += ColumnLogProb(res, col, h.tree, pf, root);
        // Dir(π;a_π) density weight (constant at a_π=1); the uniform lattice has equal simplex area/point.
        let w = Math.exp(logw);
        if (A_PI !== 1) for (const p of pi) w *= Math.pow(p, A_PI - 1);
        wsum += w;
        for (let a = 0; a < 4; a++) mean[a] += w * pi[a];
        hist[Math.min(9, Math.floor(pi[0] * 10))] += w;
    }
    for (let a = 0; a < 4; a++) mean[a] /= wsum;
    for (let b = 0; b < 10; b++) hist[b] /= wsum;
    return { mean, hist };
}

/** Run the informed profile move ALONE against the true target; return sampled moments. */
async function sampledPosterior(h: ReturnType<typeof history>, base: TKF92Params, iters: number, burn: number, rng: () => number) {
    const term = catPoissonPrior(base, { alphaZ: 1, dirichletConc: A_PI, profileInformedWeight: 1 });
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const informed = term.operators.find(o => o.name === 'cat.profileInformed')!;

    let state: ChainState = chainStateFromHistory(h);
    for (const [k, v] of term.sampleInitial(rng, state)) state.extra.set(k, v);
    state.extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [1] });   // α inert (single fixed class)

    const mean = new Array(4).fill(0);
    const hist = new Array(10).fill(0);
    let n = 0;
    for (let it = 0; it < iters; it++) {
        const curLL = await override(h, {} as never, state.extra);
        const curPrior = term.logProb(state);
        const { proposed, logHR } = informed.propose(state, rng);
        const newLL = await override(h, {} as never, proposed.extra);
        const newPrior = term.logProb(proposed);
        if (Math.log(rng()) < logHR + (newLL - curLL) + (newPrior - curPrior)) state = proposed;
        if (it >= burn) {
            const pi = readProfiles(state.extra)[0];
            for (let a = 0; a < 4; a++) mean[a] += pi[a];
            hist[Math.min(9, Math.floor(pi[0] * 10))]++;
            n++;
        }
    }
    for (let a = 0; a < 4; a++) mean[a] /= n;
    for (let b = 0; b < 10; b++) hist[b] /= n;
    return { mean, hist };
}

describe('CAT data-informed profile move — detailed balance vs the exact profile posterior', () => {
    jest.setTimeout(600_000);

    test('the informed move samples the exact single-class profile posterior', async () => {
        const base = dnaBase();
        const h = history();
        const exact = exactPosterior(h, base, 64);   // deterministic simplex-grid quadrature (noise-free)
        const iters = parseInt(process.env.CAT_INFORMED_DB_ITERS ?? '150000', 10);
        const mc = await sampledPosterior(h, base, iters, Math.floor(iters / 10), mersenneTwisterRNG(20260710));

        // The posterior must be genuinely interior (else the gate is vacuous): π[0] should
        // be pulled well above the uniform 0.25 by the 'a'-heavy columns but not saturated.
        expect(exact.mean[0]).toBeGreaterThan(0.35);
        expect(exact.mean[0]).toBeLessThan(0.9);

        // Per-component posterior mean recovered.
        for (let a = 0; a < 4; a++) expect(Math.abs(mc.mean[a] - exact.mean[a])).toBeLessThan(0.02);

        // Marginal of π[0]: total-variation distance under 0.05 (the tree-prior-DB standard).
        let tv = 0;
        for (let b = 0; b < 10; b++) tv += Math.abs(mc.hist[b] - exact.hist[b]);
        tv *= 0.5;
        expect(tv).toBeLessThan(0.05);
    });
});
