/**
 * F2.6 UNLINKED per-partition GTR models (`\secref{partitionunlinked}`) — detailed-balance /
 * correct-posterior gate.
 *
 * The correctness risk lives in the per-category MOVES: the `partition.freqSlide` /
 * `partition.exchSlide` Dirichlet random-walk proposals' Hastings ratio + the M-H accept
 * accounting (the `_stat_db_partition_rate` methodology, applied to the per-category GTR simplices).
 *
 * ## Part 1 — freqSlide grid-vs-MCMC (a true DB test, per category)
 * Over a BINARY alphabet ('01') each category's GTR generator is fully described by a single free
 * scalar π_0 ∈ (0,1) (its exchangeability is the trivial 1-vector, unit-rate-normalised away).  With
 * K=2 the categories are INDEPENDENT given the fixed alignment (each column belongs to exactly one
 * category and each π_k is sampled independently), so the joint posterior factorises
 * p(π_0^{(0)},π_0^{(1)}) = p_0(π_0^{(0)})·p_1(π_0^{(1)}), and each 1-D marginal is precomputed ONCE
 * on a fine grid.  The ACTUAL plugin `partition.freqSlide` operator is then driven with the runner's
 * exact accept rule against the EXACT target (likelihood + Dirichlet prior); a correct move must
 * reproduce each category's grid mean / median / quartiles / spread within Monte-Carlo tolerance.
 *
 * ## Part 2 — exchSlide recovery (DNA, exercises the exchangeability move)
 * `partition.exchSlide` shares the IDENTICAL Dirichlet-random-walk machinery as freqSlide (the one
 * `PerCategorySimplexSlideOperator`), so Part 1 validates the Hastings accounting; Part 2 is a
 * marginal-RECOVERY check on DNA that the exch (and freq) moves TOGETHER recover DIFFERENT
 * per-category models — a transition-biased category ends up with a larger posterior-mean transition
 * exchangeability than a transversion-biased one, and vice-versa.
 *
 * SMOKE-tunable via PARTITION_UNLINKED_DB_ITERS (default 30000; the parent runs it full).
 */
import {
    parsePartition, categoryProportions, partitionedUnlinkedLogSub, perCategorySimplexSlideOperator,
    PARTITION_FREQ_SLOT, PARTITION_EXCH_SLOT,
} from '../substmodels/partition-rate';
import { parseTreeAndMSA } from '../history';
import { TKF92Params, buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';
import { ChainState } from '../priors';
import { logSumExp } from '../mathutil';
import { logDirichletDensity } from '../substmodels/gtr';
import { mersenneTwisterRNG } from '../rng';

const A_FREQ = 1;   // symmetric Dirichlet(1) base measure on each category's frequencies
const KAPPA = 200;  // Dirichlet-RW proposal concentration

// ===========================================================================
// Part 1 — binary-alphabet freqSlide grid-vs-MCMC (per-category true DB)
// ===========================================================================

const BIN = ['0', '1'];

function binParams(): TKF92Params {
    const rep = denseRateMatrixFromJSON({
        alphabet: '01',
        rootprob: { '0': 0.5, '1': 0.5 },
        subrate: { '0': { '1': 1 }, '1': { '0': 1 } },
    });
    const sub: DenseRateMatrix = buildGtrRateMatrix([1], [0.5, 0.5], rep, true);
    return { sub, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

// A binary fixture whose two halves carry DIFFERENT composition: cat0 columns (1-4) mostly '0',
// cat1 columns (5-8) mostly '1' ⇒ the per-category π_0 posteriors are pulled to opposite ends.
function binHistory() {
    const rows = new Map<string, string>([
        ['A', '00001111'],
        ['B', '00011110'],
        ['C', '00101101'],
        ['D', '01001011'],
        ['P', '********'],
        ['Q', '********'],
        ['R', '********'],
    ]);
    return parseTreeAndMSA('(((A:0.3,B:0.35)P:0.2,C:0.4)Q:0.15,D:0.5)R;', rows, BIN).history;
}

const BIN_LABELS = parsePartition('1-4:catA,5-8:catB', 8).labels;   // [0,0,0,0,1,1,1,1]
const RATES1 = [1, 1];
const EXCH_TRIVIAL = [[1], [1]];

/** Full target logProb (likelihood + per-category freq Dirichlet prior), rates=1, exch trivial. */
function targetLP(history: ReturnType<typeof binHistory>, base: TKF92Params, freqs: number[][]): number {
    const ll = partitionedUnlinkedLogSub(history, base.sub, BIN_LABELS, RATES1, freqs, EXCH_TRIVIAL);
    let prior = 0;
    for (const f of freqs) prior += logDirichletDensity(f, [A_FREQ, A_FREQ]);
    return ll + prior;
}

const GRID_N = 60;
const GRID_LO = 0.02, GRID_HI = 0.98, GRID_DW = (GRID_HI - GRID_LO) / GRID_N;

/** Grid the 1-D marginal of category `cat`'s π_0 (the other category held fixed — categories are
 *  independent given the fixed alignment, so the fixed value only shifts the additive constant). */
function categoryMarginalGrid(history: ReturnType<typeof binHistory>, base: TKF92Params, cat: number) {
    const other = cat === 0 ? [0.5, 0.5] : [0.5, 0.5];
    const x: number[] = [], logp: number[] = [];
    for (let i = 0; i <= GRID_N; i++) {
        const p0 = GRID_LO + i * GRID_DW;
        const freqs = cat === 0 ? [[p0, 1 - p0], other] : [other, [p0, 1 - p0]];
        x.push(p0); logp.push(targetLP(history, base, freqs));
    }
    return { x, logp };
}

function gridSummary(grid: { x: number[]; logp: number[] }) {
    const logw = grid.logp.map(l => l + Math.log(GRID_DW));
    const norm = logSumExp(logw);
    const p = logw.map(l => Math.exp(l - norm));
    const mean = grid.x.reduce((s, w, i) => s + w * p[i], 0);
    const m2 = grid.x.reduce((s, w, i) => s + w * w * p[i], 0);
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (t: number) => { let c = 0; for (let i = 0; i <= GRID_N; i++) { c += p[i]; if (c >= t) return grid.x[i]; } return grid.x[GRID_N]; };
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75) };
}

function samplesSummary(s: number[]) {
    s = [...s].sort((a, b) => a - b);
    const mean = s.reduce((a, x) => a + x, 0) / s.length;
    const m2 = s.reduce((a, x) => a + x * x, 0) / s.length;
    const std = Math.sqrt(m2 - mean * mean);
    const quant = (t: number) => s[Math.min(s.length - 1, Math.floor(t * s.length))];
    return { mean, std, q25: quant(0.25), q50: quant(0.5), q75: quant(0.75) };
}

/** Drive the ACTUAL freqSlide operator with the runner's exact accept rule against the EXACT target. */
function sampleFreqs(history: ReturnType<typeof binHistory>, base: TKF92Params, iters: number, burnIn: number) {
    const op = perCategorySimplexSlideOperator(PARTITION_FREQ_SLOT, 'partition.freqSlide', 'π_k', KAPPA, 1);
    const rng = mersenneTwisterRNG(20260710);
    const packInit = { kind: 'RealArray' as const, value: [2, 2, 0.5, 0.5, 0.5, 0.5] };   // [K,L, cat0, cat1]
    let state: ChainState = { history, extra: new Map([[PARTITION_FREQ_SLOT, packInit]]) } as ChainState;
    const readFreqs = (st: ChainState): number[][] => {
        const arr = st.extra.get(PARTITION_FREQ_SLOT)!.value as number[];
        return [[arr[2], arr[3]], [arr[4], arr[5]]];
    };
    let curLP = targetLP(history, base, readFreqs(state));
    const s0: number[] = [], s1: number[] = [];
    for (let it = 0; it < iters; it++) {
        const { proposed, logHR } = op.propose(state, rng);
        const propLP = targetLP(history, base, readFreqs(proposed));
        if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
        if (it >= burnIn) { const f = readFreqs(state); s0.push(f[0][0]); s1.push(f[1][0]); }
    }
    return { s0: samplesSummary(s0), s1: samplesSummary(s1), n: s0.length };
}

describe('unlinked per-partition GTR — freqSlide posterior correctness (grid vs MCMC)', () => {
    jest.setTimeout(600_000);

    test('partition.freqSlide reproduces each category’s fine-grid π_0 marginal', () => {
        const base = binParams();
        const h = binHistory();
        const ref0 = gridSummary(categoryMarginalGrid(h, base, 0));
        const ref1 = gridSummary(categoryMarginalGrid(h, base, 1));

        // Sanity: the two categories must carry OPPOSITE composition signal (cat0 π_0 high, cat1 low).
        expect(ref0.std).toBeGreaterThan(0.02);
        expect(ref1.std).toBeGreaterThan(0.02);
        expect(ref0.mean).toBeGreaterThan(ref1.mean + 0.1);

        const iters = parseInt(process.env.PARTITION_UNLINKED_DB_ITERS ?? '30000', 10);
        const mc = sampleFreqs(h, base, iters, Math.floor(iters * 0.1));

        for (const [ref, mc1] of [[ref0, mc.s0], [ref1, mc.s1]] as const) {
            expect(Math.abs(mc1.mean - ref.mean)).toBeLessThan(0.12 * ref.std + 0.01);
            expect(Math.abs(mc1.q50 - ref.q50)).toBeLessThan(0.15 * ref.std + 0.01);
            expect(Math.abs(mc1.q25 - ref.q25)).toBeLessThan(0.18 * ref.std + 0.01);
            expect(Math.abs(mc1.q75 - ref.q75)).toBeLessThan(0.18 * ref.std + 0.01);
            expect(Math.abs(mc1.std - ref.std)).toBeLessThan(0.20 * ref.std + 0.01);
        }
    });
});

// ===========================================================================
// Part 2 — DNA exchSlide + freqSlide recovery (DIFFERENT per-category models)
// ===========================================================================

const DNA = ['a', 'c', 'g', 't'];

function dnaRep(): DenseRateMatrix {
    return denseRateMatrixFromJSON({
        alphabet: 'acgt',
        rootprob: { a: 0.25, c: 0.25, g: 0.25, t: 0.25 },
        subrate: { a: { c: 1, g: 1, t: 1 }, c: { a: 1, g: 1, t: 1 }, g: { a: 1, c: 1, t: 1 }, t: { a: 1, c: 1, g: 1 } },
    });
}

// DNA exchangeability order (i<j lexicographic): AC AG AT CG CT GT.  Transitions are A<->G (idx 1)
// and C<->T (idx 4); the rest are transversions.  cat0 columns evolve transition-heavy (A<->G / C<->T),
// cat1 columns transversion-heavy (A<->C / G<->T), so the recovered per-category exch should differ.
function dnaBase(): TKF92Params {
    return { sub: buildGtrRateMatrix([1, 1, 1, 1, 1, 1], [0.25, 0.25, 0.25, 0.25], dnaRep(), true), indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

function dnaHistory() {
    // cat0 (cols 1-4): A<->G, C<->T substitutions (transitions).  cat1 (cols 5-8): A<->C, G<->T (transversions).
    const rows = new Map<string, string>([
        ['A', 'agctacgt'],
        ['B', 'ggttccga'],   // cols1-4 transitions of A; cols5-8 transversions
        ['C', 'aacttcaa'],
        ['D', 'ggccagtt'],
        ['P', '********'],
        ['Q', '********'],
        ['R', '********'],
    ]);
    return parseTreeAndMSA('(((A:0.4,B:0.4)P:0.3,C:0.5)Q:0.2,D:0.6)R;', rows, DNA).history;
}

const DNA_LABELS = parsePartition('1-4:transition,5-8:transversion', 8).labels;

function normSimplex(v: number[]) { const s = v.reduce((a, b) => a + b, 0); return v.map(x => x / s); }

/** Transition-exchangeability fraction = (ρ_AG + ρ_CT) / Σρ, of the normalised exchangeability simplex. */
function transitionFraction(exch: number[]) { const s = normSimplex(exch); return s[1] + s[4]; }

describe('unlinked per-partition GTR — exch/freq recovery (different per-category models)', () => {
    jest.setTimeout(600_000);

    test('the transition-biased category recovers a larger transition-exchangeability than the transversion one', () => {
        const base = dnaBase();
        const h = dnaHistory();
        const seedExch = [1, 1, 1, 1, 1, 1];
        const seedFreq = [0.25, 0.25, 0.25, 0.25];
        const K = 2;
        // State: per-category freq + exch, seeded uniform.
        const packFreq = { kind: 'RealArray' as const, value: [K, 4, ...seedFreq, ...seedFreq] };
        const packExch = { kind: 'RealArray' as const, value: [K, 6, ...seedExch, ...seedExch] };
        let state: ChainState = { history: h, extra: new Map([[PARTITION_FREQ_SLOT, packFreq], [PARTITION_EXCH_SLOT, packExch]]) } as ChainState;

        const freqOp = perCategorySimplexSlideOperator(PARTITION_FREQ_SLOT, 'partition.freqSlide', 'π_k', 150, 1);
        const exchOp = perCategorySimplexSlideOperator(PARTITION_EXCH_SLOT, 'partition.exchSlide', 'ρ_k', 150, 1);
        const rng = mersenneTwisterRNG(424242);

        const readCat = (st: ChainState, slot: string, L: number) => {
            const arr = st.extra.get(slot)!.value as number[];
            return [arr.slice(2, 2 + L), arr.slice(2 + L, 2 + 2 * L)];
        };
        const lp = (st: ChainState): number => {
            const freqs = readCat(st, PARTITION_FREQ_SLOT, 4);
            const exch = readCat(st, PARTITION_EXCH_SLOT, 6);
            let p = partitionedUnlinkedLogSub(h, base.sub, DNA_LABELS, RATES1, freqs, exch);
            for (const f of freqs) p += logDirichletDensity(f, new Array(4).fill(A_FREQ));
            for (const e of exch) p += logDirichletDensity(normSimplex(e), new Array(6).fill(A_FREQ));
            return p;
        };
        let curLP = lp(state);

        const iters = parseInt(process.env.PARTITION_UNLINKED_DB_ITERS ?? '30000', 10);
        const burn = Math.floor(iters * 0.2);
        let tf0 = 0, tf1 = 0, n = 0;
        for (let it = 0; it < iters; it++) {
            const op = rng() < 0.5 ? freqOp : exchOp;
            const { proposed, logHR } = op.propose(state, rng);
            const propLP = lp(proposed);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
            if (it >= burn) {
                const exch = readCat(state, PARTITION_EXCH_SLOT, 6);
                tf0 += transitionFraction(exch[0]); tf1 += transitionFraction(exch[1]); n++;
            }
        }
        const meanTf0 = tf0 / n, meanTf1 = tf1 / n;
        // cat0 (transition data) should carry MORE transition-exchangeability mass than cat1 (transversion data).
        expect(meanTf0).toBeGreaterThan(meanTf1);
    });
});
