/**
 * MutSel (mutation–selection) fitness sampler — detailed-balance / correct-posterior gate.
 *
 * The DB risk in this plugin lives in the MOVE: the per-amino-acid ADDITIVE fitness
 * slide (a symmetric random walk, so proposal Hastings ratio 0) and the runner's
 * accept accounting.  The LIKELIHOOD is validated separately (`mutsel.test.ts` pins
 * `override == computeLogSub`, reversibility, and the flat-fitness reduction).  So
 * this gate isolates the move: it checks the ACTUAL plugin fitness-slide operator,
 * driven with the runner's exact accept rule, samples the intended fitness posterior.
 *
 * Following `_stat_goldman_yang_omega_db`: the smooth low-dimensional target is
 * precomputed ONCE on a fitness grid (each cell a fresh 61-codon MutSel-Q
 * eigendecomposition), then the MCMC runs many cheap iterations against a bilinear
 * interpolant of that grid.  A correct move must reproduce the grid's own
 * (normalised) per-fitness marginals within Monte-Carlo tolerance — this is a valid
 * DB check at ANY grid resolution, because BOTH the reference marginals AND the MCMC
 * target are the same interpolant (grid coarseness affects only fidelity to the true
 * continuous posterior, never the MCMC-vs-target comparison).
 *
 * Two amino-acid fitnesses are FREE (K, N — Lys/Asn, non-synonymous single-nt
 * neighbours), so the move's random free-coordinate selection is exercised; all
 * other fitnesses are pinned at 0 (A is the reference).  The indel factor is
 * fitness-independent and cancels from every acceptance ratio (omitted).
 *
 * SMOKE-tunable: MUTSEL_DB_GRID_N (grid cells per axis), MUTSEL_DB_ITERS.
 */
import { buildMutSelRateMatrix, mutSelPrior, AA_ORDER, N_AMINO_ACIDS } from '../substmodels/mutsel';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { chainStateFromHistory, ChainState } from '../priors';
import { logSumExp } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';

const KAPPA = 2;
const NUC = [0.3, 0.2, 0.2, 0.3];
const PRIOR_SD = 2;
const KI = AA_ORDER.indexOf('K');
const NI = AA_ORDER.indexOf('N');

const GN = parseInt(process.env.MUTSEL_DB_GRID_N ?? '8', 10);     // cells per axis (GN+1 nodes)
const ITERS = parseInt(process.env.MUTSEL_DB_ITERS ?? '40000', 10);
const BURN = Math.floor(ITERS / 10);
const LO = -4, HI = 4, DW = (HI - LO) / GN;
const gridVal = (i: number) => LO + i * DW;

const logN = (x: number, sd: number) => -0.5 * Math.log(2 * Math.PI * sd * sd) - (x * x) / (2 * sd * sd);

// A fixed codon history with Lys (K: AAA/AAG) / Asn (N: AAT/AAC) variation (so F_K, F_N
// are identified) plus Ala (A, the reference) columns.  Internal nodes carry the '***'
// placeholder codon rows so the pruning propagates up the tree.
function fixedCodonHistory() {
    const newick = '(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,D:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAAATGCTAAAAAT'],
        ['B', 'AAGAACGCCAATAAA'],
        ['C', 'AATAAAGCAAAGAAC'],
        ['D', 'AAAAACGCTAATAAA'],
        ['P', '***************'],
        ['Q', '***************'],
        ['R', '***************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

/** log posterior at (F_K, F_N), other fitnesses 0 (indel term cancels). */
function logPost(history: ReturnType<typeof fixedCodonHistory>, fk: number, fn: number): number {
    const F = Array(N_AMINO_ACIDS).fill(0);
    F[KI] = fk; F[NI] = fn;
    return computeLogSub(history, buildMutSelRateMatrix(F, KAPPA, NUC, true)) + logN(fk, PRIOR_SD) + logN(fn, PRIOR_SD);
}

/** Precompute the (expensive) 2-D log-posterior grid. */
function precomputeGrid(history: ReturnType<typeof fixedCodonHistory>) {
    const lp: number[][] = [];
    for (let i = 0; i <= GN; i++) {
        lp[i] = [];
        for (let j = 0; j <= GN; j++) lp[i][j] = logPost(history, gridVal(i), gridVal(j));
    }
    return lp;
}

/** Bilinear interpolant of the log-posterior grid; −∞ outside the grid box. */
function makeInterp(lp: number[][]) {
    return (fk: number, fn: number): number => {
        if (fk < LO || fk > HI || fn < LO || fn > HI) return -Infinity;
        const ti = (fk - LO) / DW, tj = (fn - LO) / DW;
        const i = Math.min(GN - 1, Math.max(0, Math.floor(ti)));
        const j = Math.min(GN - 1, Math.max(0, Math.floor(tj)));
        const a = ti - i, b = tj - j;
        return lp[i][j] * (1 - a) * (1 - b) + lp[i + 1][j] * a * (1 - b)
            + lp[i][j + 1] * (1 - a) * b + lp[i + 1][j + 1] * a * b;
    };
}

/** Reference per-axis marginal summaries — the marginals of the SAME bilinear
 *  interpolant the MCMC targets, integrated on a fine sub-mesh (cheap: pure interp,
 *  no eigendecompositions).  This makes reference ≡ MCMC-target, so the DB check is
 *  exact at ANY grid resolution (coarseness only affects fidelity to the true
 *  continuous posterior, which is not under test here). */
function gridMarginals(interp: (fk: number, fn: number) => number) {
    const FN = 200, step = (HI - LO) / FN;
    const at = (m: number) => LO + m * step;
    const logw: number[] = [];
    for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) logw.push(interp(at(a), at(b)) + 2 * Math.log(step));
    const norm = logSumExp(logw);
    let mK = 0, mN = 0, m2K = 0, m2N = 0, idx = 0;
    for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) {
        const p = Math.exp(logw[idx++] - norm);
        mK += at(a) * p; mN += at(b) * p; m2K += at(a) ** 2 * p; m2N += at(b) ** 2 * p;
    }
    return { mK, mN, sdK: Math.sqrt(m2K - mK * mK), sdN: Math.sqrt(m2N - mN * mN) };
}

function summarise(xs: number[]) {
    xs = [...xs].sort((a, b) => a - b);
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    const m2 = xs.reduce((s, x) => s + x * x, 0) / xs.length;
    const q = (t: number) => xs[Math.min(xs.length - 1, Math.floor(t * xs.length))];
    return { mean, std: Math.sqrt(m2 - mean * mean), q50: q(0.5) };
}

describe('MutSel fitness sampler — posterior correctness (2-D grid vs MCMC)', () => {
    jest.setTimeout(900_000);

    test('the per-AA fitness slide reproduces the fitness posterior marginals', () => {
        const h = fixedCodonHistory();
        const lp = precomputeGrid(h);
        const interp = makeInterp(lp);
        const ref = gridMarginals(interp);

        // Sanity: the grid posterior must be non-degenerate and interior.
        expect(ref.sdK).toBeGreaterThan(0.2);
        expect(ref.sdN).toBeGreaterThan(0.2);
        expect(Math.abs(ref.mK)).toBeLessThan(HI - 0.5);
        expect(Math.abs(ref.mN)).toBeLessThan(HI - 0.5);

        // Drive the ACTUAL plugin fitness-slide operator with the runner's accept rule.
        const term = mutSelPrior({ nucFreqs: NUC, initialKappa: KAPPA, fitnessPriorSd: PRIOR_SD, freeAAs: ['K', 'N'], referenceAA: 'A' });
        const op = term.operators[0];   // fitnessSlide
        expect(op.name).toBe('fitnessSlide');
        const rng = mersenneTwisterRNG(20260710);
        let state: ChainState = chainStateFromHistory(h);
        state.extra.set('mutsel.fitness', { kind: 'RealArray', value: Array(N_AMINO_ACIDS).fill(0) });
        const readF = (s: ChainState) => s.extra.get('mutsel.fitness')!.value as number[];
        let curLP = interp(0, 0);
        const kSamp: number[] = [], nSamp: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = op.propose(state, rng);
            const F = readF(proposed);
            const propLP = interp(F[KI], F[NI]);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
            if (it >= BURN) { const cur = readF(state); kSamp.push(cur[KI]); nSamp.push(cur[NI]); }
        }
        const mcK = summarise(kSamp), mcN = summarise(nSamp);

        // Each marginal must match the grid reference within Monte-Carlo tolerance.
        expect(Math.abs(mcK.mean - ref.mK)).toBeLessThan(0.15 * ref.sdK + 0.05);
        expect(Math.abs(mcN.mean - ref.mN)).toBeLessThan(0.15 * ref.sdN + 0.05);
        expect(Math.abs(mcK.std - ref.sdK)).toBeLessThan(0.2 * ref.sdK + 0.05);
        expect(Math.abs(mcN.std - ref.sdN)).toBeLessThan(0.2 * ref.sdN + 0.05);
    });
});
