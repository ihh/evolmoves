/**
 * RASER covarion switching-rate ν sampler — detailed-balance / correct-posterior gate
 * (`\secref{raser}`).
 *
 * As in the Goldman–Yang ω gate, the detailed-balance risk lives in the MOVE: the
 * multiplicative ν-slide's proposal Hastings ratio (log(ν'/ν), the Jacobian of the
 * multiplicative kernel) and the M-H accept accounting.  The compound-generator
 * LIKELIHOOD is validated separately — `raser.test.ts` pins the m=1→base and ν=0→+Γ
 * reductions and the compound Q's reversibility.  So this gate isolates the move: the
 * ACTUAL plugin `nuSlide` operator, driven with the runner's exact accept rule, must
 * sample the intended 1-D ν posterior.
 *
 * The smooth 1-D target is precomputed ONCE on a fine ν-grid (each point a 16-state
 * compound Felsenstein at m=4 over DNA) and the MCMC then runs many iterations against a
 * linear interpolant — the move is exercised over ~2·10⁴ steps for a low-variance
 * marginal while the likelihood is evaluated only ~60 times.  The reference posterior is
 * the grid's own normalised Riemann integral.  The indel factor is ν-independent, so it
 * cancels from every acceptance ratio and is omitted.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { yangGammaRates } from '../substmodels/gamma';
import { buildRaserCompoundQ, raserPrior } from '../substmodels/raser';
import { logGammaDensity, GammaPrior } from '../substmodels/goldman-yang';
import { ChainState, StateSlot } from '../priors';
import { logSumExp } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';

const DNA = ['A', 'C', 'G', 'T'];
const M = 4;                     // Γ rate classes
const ALPHA = 0.5;              // Γ shape (marked rate variation ⇒ ν is identifiable)
const PRIOR: GammaPrior = { shape: 2, rate: 2 };   // mean 1, std ≈ 0.71

function jc69(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
}

// A fixed DNA history: some columns conserved (favouring a slow class), others variable
// (favouring a fast class) — the fast/slow contrast is what makes the switching rate ν
// identifiable (heterotachy vs static rate variation).
function fixedDnaHistory() {
    const newick = '(((A:0.3,B:0.35)P:0.2,C:0.45)Q:0.25,D:0.5)R;';
    const rows = new Map<string, string>([
        ['A', 'AAACGTACGTGGCC'],
        ['B', 'AAAGGTATGTGGCC'],
        ['C', 'AAACTTACCTGACC'],
        ['D', 'AAACGAAGGTAGCC'],
        ['P', '**************'],
        ['Q', '**************'],
        ['R', '**************'],
    ]);
    return parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
}

const RATES = yangGammaRates(M, ALPHA);
const W = new Array(M).fill(1 / M);

/** Unnormalised log ν-marginal posterior at ν (compound Felsenstein + Gamma prior). */
function logPost(history: ReturnType<typeof fixedDnaHistory>, ctx: ReturnType<typeof buildClusterContext>, nu: number): number {
    const pf = precomputeFelsensteinParams(buildRaserCompoundQ(jc69(), RATES, nu, W), history.branchLength, history.tree, ctx.root);
    let sub = 0;
    for (const col of ctx.msa) sub += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
    return sub + logGammaDensity(nu, PRIOR);
}

const GRID_LO = 0.001, GRID_HI = 6.0, GRID_N = 60;
const GRID_DW = (GRID_HI - GRID_LO) / GRID_N;

function precomputeGrid(history: ReturnType<typeof fixedDnaHistory>, ctx: ReturnType<typeof buildClusterContext>) {
    const nu: number[] = [], logp: number[] = [];
    for (let i = 0; i <= GRID_N; i++) { const v = GRID_LO + i * GRID_DW; nu.push(v); logp.push(logPost(history, ctx, v)); }
    return { nu, logp };
}

function makeInterp(grid: { nu: number[]; logp: number[] }) {
    return (v: number): number => {
        if (v < GRID_LO || v > GRID_HI) return -Infinity;
        const t = (v - GRID_LO) / GRID_DW;
        const k = Math.min(GRID_N - 1, Math.max(0, Math.floor(t)));
        const frac = t - k;
        return grid.logp[k] * (1 - frac) + grid.logp[k + 1] * frac;
    };
}

function gridSummary(grid: { nu: number[]; logp: number[] }) {
    const logw = grid.logp.map(l => l + Math.log(GRID_DW));
    const norm = logSumExp(logw);
    const p = logw.map(l => Math.exp(l - norm));
    const mean = grid.nu.reduce((s, v, i) => s + v * p[i], 0);
    const m2 = grid.nu.reduce((s, v, i) => s + v * v * p[i], 0);
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (target: number) => { let c = 0; for (let i = 0; i <= GRID_N; i++) { c += p[i]; if (c >= target) return grid.nu[i]; } return grid.nu[GRID_N]; };
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75) };
}

/** Drive the ACTUAL plugin ν-slide operator with the runner's exact accept rule,
 *  scoring against the interpolated target. */
function sampleNu(interp: (v: number) => number, iters: number, burnIn: number) {
    const term = raserPrior({ sub: jc69(), indel: { lambda: 0.1, mu: 0.12, r: 0.4 } }, { gammaK: M, gammaAlpha: ALPHA, nuPrior: PRIOR, initialNu: 1 });
    const op = term.operators.find(o => o.name === 'nuSlide')!;
    const rng = mersenneTwisterRNG(20260702);
    let state: ChainState = { history: fixedDnaHistory(), extra: new Map<string, StateSlot>([['raser.nu', { kind: 'RealArray', value: [1] }]]) };
    let curLP = interp(1);
    const samples: number[] = [];
    for (let it = 0; it < iters; it++) {
        const { proposed, logHR } = op.propose(state, rng);
        const vNew = (proposed.extra.get('raser.nu')!.value as number[])[0];
        const propLP = interp(vNew);
        if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
        if (it >= burnIn) samples.push((state.extra.get('raser.nu')!.value as number[])[0]);
    }
    samples.sort((a, b) => a - b);
    const mean = samples.reduce((s, x) => s + x, 0) / samples.length;
    const m2 = samples.reduce((s, x) => s + x * x, 0) / samples.length;
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (t: number) => samples[Math.min(samples.length - 1, Math.floor(t * samples.length))];
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75), n: samples.length };
}

describe('RASER ν sampler — posterior correctness (grid vs MCMC)', () => {
    jest.setTimeout(600_000);

    test('ν-slide reproduces the fine-grid ν posterior', () => {
        const h = fixedDnaHistory();
        const ctx = buildClusterContext(h);
        const grid = precomputeGrid(h, ctx);
        const ref = gridSummary(grid);
        const interp = makeInterp(grid);
        const mc = sampleNu(interp, 20_000, 2_000);

        // Sanity: the grid posterior must be non-degenerate and interior.
        expect(ref.std).toBeGreaterThan(0.05);
        expect(ref.mean).toBeGreaterThan(0.05);
        expect(ref.mean).toBeLessThan(GRID_HI - 0.5);

        // The move's marginal must match the reference within Monte-Carlo tolerance.
        expect(Math.abs(mc.mean - ref.mean)).toBeLessThan(0.10 * ref.std + 0.02);
        expect(Math.abs(mc.q50 - ref.q50)).toBeLessThan(0.12 * ref.std + 0.02);
        expect(Math.abs(mc.q25 - ref.q25)).toBeLessThan(0.15 * ref.std + 0.02);
        expect(Math.abs(mc.q75 - ref.q75)).toBeLessThan(0.15 * ref.std + 0.02);
        expect(Math.abs(mc.std - ref.std)).toBeLessThan(0.15 * ref.std + 0.02);
    });
});
