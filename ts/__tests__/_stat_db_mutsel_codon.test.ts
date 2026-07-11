/**
 * MutSel CODON-LEVEL fitness sampler (`\secref{mutsel}`) — detailed-balance / correct-posterior gate.
 *
 * The codon-level analogue of `_stat_db_mutsel` (which validates the AA-level slide).  Two free
 * fitnesses here are SYNONYMOUS codons (AAA/AAG, both Lys) — a pair the AA-level parameterisation
 * CANNOT distinguish (they share their amino acid's fitness), so this exercises exactly the
 * codon-level degree of freedom.  The move is the plugin's ACTUAL codon-mode `fitnessSlide`,
 * driven with the runner's accept rule.
 *
 * Method (identical to `_stat_db_mutsel` / `_stat_goldman_yang_omega_db`): the smooth 2-D
 * log-posterior is precomputed ONCE on a fitness grid (each cell a fresh 61-codon codon-level
 * MutSel-Q eigendecomposition), then the MCMC runs many cheap iterations against a bilinear
 * interpolant of that grid.  A correct move reproduces the grid's own per-fitness marginals
 * within Monte-Carlo tolerance (reference ≡ MCMC-target, so exact at any grid resolution).
 *
 * SMOKE-tunable: MUTSEL_CODON_DB_GRID_N, MUTSEL_CODON_DB_ITERS.
 */
import { buildMutSelRateMatrixCodon, mutSelPrior, N_SENSE_CODONS } from '../substmodels/mutsel';
import { STANDARD_CODON_ORDER, codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { chainStateFromHistory, ChainState } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const KAPPA = 2;
const NUC = [0.3, 0.2, 0.2, 0.3];
const PRIOR_SD = 2;
const codonIdx = (c: string) => {
    const i = STANDARD_CODON_ORDER.indexOf(c);
    if (i < 0) throw new Error(`codon ${c} not in sense order`);
    return i;
};
// Two SYNONYMOUS Lys codons (single-nt neighbours, differ at position 3, a transition).
const C0 = codonIdx('AAA'), C1 = codonIdx('AAG');
const REF = 'GCT';   // Ala codon, pinned to 0

const GN = parseInt(process.env.MUTSEL_CODON_DB_GRID_N ?? '8', 10);
const ITERS = parseInt(process.env.MUTSEL_CODON_DB_ITERS ?? '40000', 10);
const BURN = Math.floor(ITERS / 10);
const LO = -4, HI = 4, DW = (HI - LO) / GN;
const gridVal = (i: number) => LO + i * DW;
const logN = (x: number, sd: number) => -0.5 * Math.log(2 * Math.PI * sd * sd) - (x * x) / (2 * sd * sd);

// A codon history with AAA/AAG (Lys) variation plus GCT (Ala, reference) columns; internal
// nodes carry '***' placeholder codon rows so the pruning propagates up the tree.
function fixedCodonHistory() {
    const newick = '(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,D:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAGCTAAG'],
        ['B', 'AAGGCTAAA'],
        ['C', 'AAAGCTAAA'],
        ['D', 'AAGGCTAAG'],
        ['P', '*********'],
        ['Q', '*********'],
        ['R', '*********'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

/** log posterior at (F_{AAA}, F_{AAG}), other codon fitnesses 0. */
function logPost(history: ReturnType<typeof fixedCodonHistory>, f0: number, f1: number): number {
    const F = Array(N_SENSE_CODONS).fill(0);
    F[C0] = f0; F[C1] = f1;
    return computeLogSub(history, buildMutSelRateMatrixCodon(F, KAPPA, NUC, true)) + logN(f0, PRIOR_SD) + logN(f1, PRIOR_SD);
}

function precomputeGrid(history: ReturnType<typeof fixedCodonHistory>) {
    const lp: number[][] = [];
    for (let i = 0; i <= GN; i++) { lp[i] = []; for (let j = 0; j <= GN; j++) lp[i][j] = logPost(history, gridVal(i), gridVal(j)); }
    return lp;
}
function makeInterp(lp: number[][]) {
    return (f0: number, f1: number): number => {
        if (f0 < LO || f0 > HI || f1 < LO || f1 > HI) return -Infinity;
        const ti = (f0 - LO) / DW, tj = (f1 - LO) / DW;
        const i = Math.min(GN - 1, Math.max(0, Math.floor(ti)));
        const j = Math.min(GN - 1, Math.max(0, Math.floor(tj)));
        const a = ti - i, b = tj - j;
        return lp[i][j] * (1 - a) * (1 - b) + lp[i + 1][j] * a * (1 - b) + lp[i][j + 1] * (1 - a) * b + lp[i + 1][j + 1] * a * b;
    };
}
function gridMarginals(interp: (f0: number, f1: number) => number) {
    const FN = 200, step = (HI - LO) / FN, at = (m: number) => LO + m * step;
    const logw: number[] = [];
    for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) logw.push(interp(at(a), at(b)) + 2 * Math.log(step));
    let mx = -Infinity; for (const v of logw) if (v > mx) mx = v;
    let Z = 0; for (const v of logw) Z += Math.exp(v - mx);
    const norm = mx + Math.log(Z);
    let m0 = 0, m1 = 0, s0 = 0, s1 = 0, idx = 0;
    for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) {
        const p = Math.exp(logw[idx++] - norm);
        m0 += at(a) * p; m1 += at(b) * p; s0 += at(a) ** 2 * p; s1 += at(b) ** 2 * p;
    }
    return { m0, m1, sd0: Math.sqrt(s0 - m0 * m0), sd1: Math.sqrt(s1 - m1 * m1) };
}
function summarise(xs: number[]) {
    const mean = xs.reduce((s, x) => s + x, 0) / xs.length;
    const m2 = xs.reduce((s, x) => s + x * x, 0) / xs.length;
    return { mean, std: Math.sqrt(m2 - mean * mean) };
}

describe('MutSel codon-level fitness sampler — posterior correctness (2-D grid vs MCMC)', () => {
    jest.setTimeout(900_000);

    test('the codon-mode fitness slide reproduces the synonymous-codon fitness posterior', () => {
        const h = fixedCodonHistory();
        const lp = precomputeGrid(h);
        const interp = makeInterp(lp);
        const ref = gridMarginals(interp);

        expect(ref.sd0).toBeGreaterThan(0.2);
        expect(ref.sd1).toBeGreaterThan(0.2);
        expect(Math.abs(ref.m0)).toBeLessThan(HI - 0.5);
        expect(Math.abs(ref.m1)).toBeLessThan(HI - 0.5);

        // Drive the ACTUAL codon-mode plugin fitness-slide operator with the runner's accept rule.
        const term = mutSelPrior({
            fitnessMode: 'codon', nucFreqs: NUC, initialKappa: KAPPA, fitnessPriorSd: PRIOR_SD,
            freeCodons: ['AAA', 'AAG'], referenceCodon: REF,
        });
        const op = term.operators[0];
        expect(op.name).toBe('fitnessSlide');
        const rng = mersenneTwisterRNG(20260710);
        let state: ChainState = chainStateFromHistory(h);
        state.extra.set('mutsel.fitness', { kind: 'RealArray', value: Array(N_SENSE_CODONS).fill(0) });
        const readF = (s: ChainState) => s.extra.get('mutsel.fitness')!.value as number[];
        let curLP = interp(0, 0);
        const s0: number[] = [], s1: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = op.propose(state, rng);
            const F = readF(proposed);
            const propLP = interp(F[C0], F[C1]);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
            if (it >= BURN) { const cur = readF(state); s0.push(cur[C0]); s1.push(cur[C1]); }
        }
        const mc0 = summarise(s0), mc1 = summarise(s1);

        expect(Math.abs(mc0.mean - ref.m0)).toBeLessThan(0.15 * ref.sd0 + 0.05);
        expect(Math.abs(mc1.mean - ref.m1)).toBeLessThan(0.15 * ref.sd1 + 0.05);
        expect(Math.abs(mc0.std - ref.sd0)).toBeLessThan(0.2 * ref.sd0 + 0.05);
        expect(Math.abs(mc1.std - ref.sd1)).toBeLessThan(0.2 * ref.sd1 + 0.05);
    });
});
