/**
 * F2.6 within-locus category partitions (given-label per-partition relative rates,
 * `\secref{partitionrate}`) — partition parsing + the substitution-likelihood reduction.
 *
 *   - parse: codon-position + explicit ranges give the right per-column labels.
 *   - reduction: K=1 (or all rates = 1, i.e. q = p) ⇒ the partitioned Felsenstein is
 *     BIT-IDENTICAL to the base single-Q `computeLogSub` (Object.is).
 *   - term wiring: slots, initial q = p, the override matches `partitionedLogSub`.
 */
import {
    parsePartition, categoryProportions, scaleBranchLengths, partitionedLogSub,
    relativeRatesFromMass, partitionRatePrior, PARTITION_RATE_SLOT,
} from '../substmodels/partition-rate';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { TKF92Params } from '../tkf';
import { chainStateFromHistory } from '../priors';
import { seededRNG } from '../rng';

const DNA = ['a', 'c', 'g', 't'];

// A small DNA history with internal placeholder rows ('*') so the pruning propagates.
// 9 columns (3 codons) so the codon-position partition splits 3/3/3.
function dnaHistory() {
    const rows = new Map<string, string>([
        ['A', 'acgtacgtc'],
        ['B', 'acgaacgtc'],
        ['C', 'acttacgac'],
        ['P', '*********'],
        ['R', '*********'],
    ]);
    return parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,C:0.5)R;', rows, DNA).history;
}

// A simple DNA rate matrix from a JC-like generator via the parsed history's alphabet.
// We build a JC matrix by hand through buildGtrRateMatrix's uniform case indirectly:
// use the history's default equal frequencies + uniform exchangeabilities.
import { buildGtrRateMatrix } from '../tkf';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../submat';

function jcParams(): TKF92Params {
    // A representative dense carrying the DNA alphabet (its rates are only used for the
    // alphabet mapping by buildGtrRateMatrix); JC = uniform exchangeabilities × uniform π.
    const rep = denseRateMatrixFromJSON({
        alphabet: 'acgt',
        rootprob: { a: 0.25, c: 0.25, g: 0.25, t: 0.25 },
        subrate: {
            a: { c: 1, g: 1, t: 1 }, c: { a: 1, g: 1, t: 1 },
            g: { a: 1, c: 1, t: 1 }, t: { a: 1, c: 1, g: 1 },
        },
    });
    const pi = [0.25, 0.25, 0.25, 0.25];
    const exch = new Array(4 * 3 / 2).fill(1);
    const sub: DenseRateMatrix = buildGtrRateMatrix(exch, pi, rep, true);
    return { sub, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

describe('parsePartition', () => {
    test('codon-position: column i → i mod 3 (three categories over 9 columns)', () => {
        const { labels, names } = parsePartition('codon', 9);
        expect(labels).toEqual([0, 1, 2, 0, 1, 2, 0, 1, 2]);
        expect(names).toEqual(['pos1', 'pos2', 'pos3']);
    });

    test('codon-position with < 3 columns drops empty positions (contiguous relabel)', () => {
        const { labels, names } = parsePartition('codon', 2);
        expect(labels).toEqual([0, 1]);            // only pos1, pos2 occupied
        expect(names).toEqual(['pos1', 'pos2']);
    });

    test('explicit ranges: 1-based inclusive, first-appearance category order', () => {
        const { labels, names } = parsePartition('1-3:gene1,4-6:gene2,7-9:gene1', 9);
        // gene1 → 0 (first seen), gene2 → 1; 7-9 re-uses gene1.
        expect(labels).toEqual([0, 0, 0, 1, 1, 1, 0, 0, 0]);
        expect(names).toEqual(['gene1', 'gene2']);
    });

    test('uncovered columns fall into a trailing "rest" category', () => {
        const { labels, names } = parsePartition('1-2:stem,5-6:stem', 6);
        // columns 1,2 (idx 0,1) + 5,6 (idx 4,5) → stem (0); 3,4 (idx 2,3) → rest (1)
        expect(labels).toEqual([0, 0, 1, 1, 0, 0]);
        expect(names).toEqual(['stem', 'rest']);
    });

    test('rejects malformed range specs', () => {
        expect(() => parsePartition('abc', 4)).toThrow();
        expect(() => parsePartition('5-1:x', 4)).toThrow();     // hi < lo
        expect(() => parsePartition('1-2:', 4)).toThrow();      // empty name
        expect(() => parsePartition('codon', 0)).toThrow();     // bad nCols
    });
});

describe('categoryProportions', () => {
    test('p_k = m_k / m', () => {
        const p = categoryProportions([0, 1, 2, 0, 1, 2, 0, 1, 2], 3);
        expect(p).toEqual([3 / 9, 3 / 9, 3 / 9]);
    });
    test('unequal partition sizes', () => {
        const p = categoryProportions([0, 0, 0, 1], 2);
        expect(p).toEqual([3 / 4, 1 / 4]);
    });
});

describe('scaleBranchLengths', () => {
    test('scaling by exactly 1 is value-bit-identical (a fresh map)', () => {
        const h = dnaHistory();
        const scaled = scaleBranchLengths(h.branchLength, 1);
        expect(scaled).not.toBe(h.branchLength);                // fresh map
        for (const [k, v] of h.branchLength) expect(Object.is(scaled.get(k), v)).toBe(true);
    });
});

describe('partitionedLogSub reduction (\\secref{partitionrate})', () => {
    const base = jcParams();

    test('K=1, r=1 ⇒ BIT-IDENTICAL to base computeLogSub (Object.is)', () => {
        const h = dnaHistory();
        const nCols = 9;
        const labels = new Array(nCols).fill(0);
        const got = partitionedLogSub(h, base.sub, labels, [1]);
        const ref = computeLogSub(h, base.sub);
        expect(Object.is(got, ref)).toBe(true);
    });

    test('K=3 with ALL rates = 1 ⇒ BIT-IDENTICAL to base computeLogSub (Object.is)', () => {
        const h = dnaHistory();
        const { labels } = parsePartition('codon', 9);
        const got = partitionedLogSub(h, base.sub, labels, [1, 1, 1]);
        const ref = computeLogSub(h, base.sub);
        expect(Object.is(got, ref)).toBe(true);
    });

    test('genuine per-category rates differ from base (non-degenerate)', () => {
        const h = dnaHistory();
        const { labels } = parsePartition('codon', 9);
        const got = partitionedLogSub(h, base.sub, labels, [0.3, 0.6, 2.4]);
        const ref = computeLogSub(h, base.sub);
        expect(Math.abs(got - ref)).toBeGreaterThan(1e-6);
    });

    test('partitionedLogSub column-count guard throws on a mismatched partition', () => {
        const h = dnaHistory();
        expect(() => partitionedLogSub(h, base.sub, new Array(5).fill(0), [1])).toThrow();
    });
});

describe('relativeRatesFromMass / normalisation', () => {
    test('r_k = q_k/p_k and Σ p_k r_k = 1 at any q on the simplex', () => {
        const p = [3 / 9, 3 / 9, 3 / 9];
        const q = [0.2, 0.3, 0.5];
        const r = relativeRatesFromMass(q, p);
        const meanRate = p.reduce((s, pk, k) => s + pk * r[k], 0);
        expect(meanRate).toBeCloseTo(1, 12);
    });
});

describe('partitionRatePrior term wiring', () => {
    const base = jcParams();

    test('seeds q = p (all rates 1) ⇒ override is a base no-op', async () => {
        const h = dnaHistory();
        const { labels } = parsePartition('codon', 9);
        const term = partitionRatePrior(base, { labels });
        const init = term.sampleInitial!(seededRNG(1), { history: h, extra: new Map() });
        const q = init.get(PARTITION_RATE_SLOT)!.value as number[];
        expect(q).toEqual(categoryProportions(labels, 3));      // q = p
        // The override at q = p must equal the base substitution likelihood.
        const state = chainStateFromHistory(h);
        for (const [k, v] of init) state.extra.set(k, v);
        const ov = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const got = await ov(h, base as any, state.extra);
        expect(Object.is(got, computeLogSub(h, base.sub))).toBe(true);
    });

    test('exposes the partition.rates slot + one MH slide operator', () => {
        const term = partitionRatePrior(base, { labels: parsePartition('codon', 9).labels });
        expect(term.stateSchema!.map(s => s.slotName)).toEqual([PARTITION_RATE_SLOT]);
        expect(term.operators!.length).toBe(1);
        expect(term.operators![0].name).toBe('partition.rateSlide');
        expect((term.operators![0] as any).kind).toBe('mh');
    });

    test('rejects a non-contiguous / empty-category partition', () => {
        // labels with a gap (category 1 unoccupied) must throw.
        expect(() => partitionRatePrior(base, { labels: [0, 0, 2, 2] })).toThrow();
        expect(() => partitionRatePrior(base, { labels: [] })).toThrow();
    });
});
