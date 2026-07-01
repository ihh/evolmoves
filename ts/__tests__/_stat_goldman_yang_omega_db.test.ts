/**
 * Goldman–Yang ω (dN/dS) sampler — detailed-balance / correct-posterior gate.
 *
 * The detailed-balance risk in this plugin lives entirely in the MOVE: the
 * multiplicative ω-slide's proposal Hastings ratio (log(ω'/ω), the Jacobian of
 * the multiplicative kernel) and the M-H accept accounting.  The LIKELIHOOD is
 * already validated separately — `goldman-yang.test.ts` pins `override ==
 * computeLogSub` and the GY94 Q's reversibility/ts-tv/syn-nonsyn/unit-rate.  So
 * this gate isolates the move: it checks that the ACTUAL plugin operator, driven
 * with the runner's exact accept rule, samples the intended 1-D ω posterior.
 *
 * To make it cheap AND tight, the smooth 1-D target is precomputed ONCE on a fine
 * ω-grid (each point a 61×61 codon-Q eigendecomposition, ~50 ms) and the MCMC then
 * runs many iterations against a linear interpolant of that grid — so the move is
 * exercised over ~2·10⁴ steps for a low-variance marginal, while the expensive
 * likelihood is evaluated only ~300 times.  The reference posterior is the grid's
 * own normalised Riemann integral; a correct move must reproduce its mean, median,
 * spread and quartiles within Monte-Carlo tolerance.  The indel factor is
 * ω-independent, so it cancels from every acceptance ratio and is omitted.
 */
import {
    buildGY94RateMatrix, goldmanYangKaKsPrior, logGammaDensity, N_SENSE_CODONS, GammaPrior,
} from '../substmodels/goldman-yang';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { chainStateFromHistory, ChainState } from '../priors';
import { logSumExp } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';

const KAPPA = 2;
const FREQS = Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const PRIOR: GammaPrior = { shape: 2, rate: 2 };   // mean 1, moderately informative

// A fixed codon history with several columns carrying BOTH synonymous and
// non-synonymous variation, so ω is well identified.  Internal nodes P,Q,R carry
// the '***' placeholder codon rows (present-but-unobserved) so the pruning
// propagates up the tree (see goldman-yang.test.ts for why leaf-only fails).
function fixedCodonHistory() {
    const newick = '(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,D:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTGGGAAACCCGAT'],
        ['B', 'TTCGGAAAGCCCGAC'],
        ['C', 'TTAGGGAATCCGGAT'],
        ['D', 'CTTGGGAAACCAGAA'],
        ['P', '***************'],
        ['Q', '***************'],
        ['R', '***************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

/** Unnormalised log ω-marginal posterior at ω (indel term cancels). */
function logPost(history: ReturnType<typeof fixedCodonHistory>, omega: number): number {
    return computeLogSub(history, buildGY94RateMatrix(omega, KAPPA, FREQS, true))
        + logGammaDensity(omega, PRIOR);
}

// Grid confined to where the posterior actually lives (mean≈0.28, std≈0.18, q99≈0.94;
// mass above 2.0 is ~1.2e-4).  Both the reference AND the MCMC target are this same
// truncated grid, so the (negligible) >2.0 tail cancels and the comparison is exact for
// the truncated posterior.  ~50 exact 61-codon evals keeps the gate near ~3 min under jest.
const GRID_LO = 0.01, GRID_HI = 2.0, GRID_N = 49;
const GRID_DW = (GRID_HI - GRID_LO) / GRID_N;

/** Precompute the (expensive) log-posterior on a fine ω-grid: grid[i] at
 *  ω_i = GRID_LO + i·dw, i = 0..GRID_N. */
function precomputeGrid(history: ReturnType<typeof fixedCodonHistory>) {
    const omega: number[] = [], logp: number[] = [];
    for (let i = 0; i <= GRID_N; i++) {
        const w = GRID_LO + i * GRID_DW;
        omega.push(w);
        logp.push(logPost(history, w));
    }
    return { omega, logp };
}

/** Linear interpolant of the precomputed log-posterior; −∞ outside the grid. */
function makeInterp(grid: { omega: number[]; logp: number[] }) {
    return (w: number): number => {
        if (w < GRID_LO || w > GRID_HI) return -Infinity;
        const t = (w - GRID_LO) / GRID_DW;
        const k = Math.min(GRID_N - 1, Math.max(0, Math.floor(t)));
        const frac = t - k;
        return grid.logp[k] * (1 - frac) + grid.logp[k + 1] * frac;
    };
}

/** Reference posterior summary from the grid (normalised Riemann integral). */
function gridSummary(grid: { omega: number[]; logp: number[] }) {
    const logw = grid.logp.map(l => l + Math.log(GRID_DW));
    const norm = logSumExp(logw);
    const p = logw.map(l => Math.exp(l - norm));
    const mean = grid.omega.reduce((s, w, i) => s + w * p[i], 0);
    const m2 = grid.omega.reduce((s, w, i) => s + w * w * p[i], 0);
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (target: number) => {
        let c = 0;
        for (let i = 0; i <= GRID_N; i++) { c += p[i]; if (c >= target) return grid.omega[i]; }
        return grid.omega[GRID_N];
    };
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75) };
}

/** Drive the ACTUAL plugin ω-slide operator with the runner's exact accept rule,
 *  scoring against the interpolated target. */
function sampleOmega(interp: (w: number) => number, iters: number, burnIn: number, history: ReturnType<typeof fixedCodonHistory>) {
    const term = goldmanYangKaKsPrior({ codonFreqs: FREQS, omegaPrior: PRIOR, initialKappa: KAPPA, initialOmega: 1 });
    const op = term.operators[0];   // omegaSlide
    const rng = mersenneTwisterRNG(20260701);
    let state: ChainState = chainStateFromHistory(history);
    state.extra.set('codon.omega', { kind: 'RealArray', value: [1] });
    let curLP = interp(1);
    const samples: number[] = [];
    for (let it = 0; it < iters; it++) {
        const { proposed, logHR } = op.propose(state, rng);
        const wNew = (proposed.extra.get('codon.omega')!.value as number[])[0];
        const propLP = interp(wNew);                    // includes prior (grid = logPost)
        const logAccept = logHR + (propLP - curLP);
        if (Math.log(rng()) < logAccept) { state = proposed; curLP = propLP; }
        if (it >= burnIn) samples.push((state.extra.get('codon.omega')!.value as number[])[0]);
    }
    samples.sort((a, b) => a - b);
    const mean = samples.reduce((s, x) => s + x, 0) / samples.length;
    const m2 = samples.reduce((s, x) => s + x * x, 0) / samples.length;
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (t: number) => samples[Math.min(samples.length - 1, Math.floor(t * samples.length))];
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75), n: samples.length };
}

describe('Goldman–Yang ω sampler — posterior correctness (grid vs MCMC)', () => {
    // ~300 exact 61-codon evals (grid) + a fast 2·10⁴-iter interpolant MCMC.
    jest.setTimeout(600_000);

    test('ω-slide reproduces the fine-grid ω posterior', () => {
        const h = fixedCodonHistory();
        const grid = precomputeGrid(h);
        const ref = gridSummary(grid);
        const interp = makeInterp(grid);
        const mc = sampleOmega(interp, 20_000, 2_000, h);

        // Sanity: the grid posterior must be non-degenerate and interior.
        expect(ref.std).toBeGreaterThan(0.02);
        expect(ref.mean).toBeGreaterThan(0.02);
        expect(ref.mean).toBeLessThan(GRID_HI - 0.5);

        // The move's marginal must match the reference within Monte-Carlo tolerance.
        // With ~1.8·10⁴ samples the mean/quantile SEs are a small fraction of the std.
        expect(Math.abs(mc.mean - ref.mean)).toBeLessThan(0.10 * ref.std + 0.01);
        expect(Math.abs(mc.q50 - ref.q50)).toBeLessThan(0.12 * ref.std + 0.01);
        expect(Math.abs(mc.q25 - ref.q25)).toBeLessThan(0.15 * ref.std + 0.01);
        expect(Math.abs(mc.q75 - ref.q75)).toBeLessThan(0.15 * ref.std + 0.01);
        expect(Math.abs(mc.std - ref.std)).toBeLessThan(0.15 * ref.std + 0.01);
    });
});
