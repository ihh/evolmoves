/**
 * Tests for ts/marginal.ts (Felsenstein-over-alignments marginal log Z).
 *
 * These tests live separately from the boss oracle so that the
 * marginal-likelihood machinery is exercised independently of any
 * external software. The oracle test (ts/__tests__/oracle.test.ts)
 * cross-checks the same routine against Machine Boss; this file
 * checks the routine against analytical limits and self-consistency.
 */
import {
    unaryMarginal2LeafLogZ,
    marginal2LeafLogZ,
    tkf91RootLengthDist,
    tkf92RootLengthDist,
} from '../marginal';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';

const dummyAlph: Alphabet = ['X'];

function unaryParams(
    lambda: number, mu: number, r: number,
): TKF92Params {
    const mapping = createDummyAlphabetMapping(dummyAlph);
    const Q = new DenseRateMatrix(mapping, [1]);
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('root length distributions', () => {
    test('tkf91RootLengthDist sums to 1 over all k', () => {
        const dist = tkf91RootLengthDist(0.1, 0.12);
        let s = 0;
        for (let k = 0; k <= 1000; k++) s += dist(k);
        expect(s).toBeCloseTo(1, 10);
    });

    test('tkf92RootLengthDist sums to 1 over all k', () => {
        const dist = tkf92RootLengthDist(0.1, 0.12, 0.5);
        let s = 0;
        for (let k = 0; k <= 1000; k++) s += dist(k);
        expect(s).toBeCloseTo(1, 10);
    });

    test('tkf91 and tkf92 root distributions agree at r=0', () => {
        const tkf91 = tkf91RootLengthDist(0.1, 0.12);
        const tkf92 = tkf92RootLengthDist(0.1, 0.12, 0);
        for (let k = 0; k <= 20; k++) {
            expect(tkf92(k)).toBeCloseTo(tkf91(k), 12);
        }
    });

    test('tkf92 root P(L=0) = 1 - κ regardless of r', () => {
        for (const r of [0, 0.3, 0.5, 0.9, 0.99]) {
            const dist = tkf92RootLengthDist(0.1, 0.12, r);
            expect(dist(0)).toBeCloseTo(1 - 0.1 / 0.12, 12);
        }
    });

    test('rejects pathological parameters', () => {
        expect(() => tkf91RootLengthDist(0.1, 0.05)).toThrow();   // λ ≥ μ
        expect(() => tkf91RootLengthDist(-0.1, 0.5)).toThrow();   // λ < 0
        expect(() => tkf92RootLengthDist(0.1, 0.12, 1.0)).toThrow(); // r = 1
        expect(() => tkf92RootLengthDist(0.1, 0.12, -0.1)).toThrow(); // r < 0
    });
});

describe('unaryMarginal2LeafLogZ — analytical limits', () => {
    const params = unaryParams(0.1, 0.12, 0.5);
    const tkf91 = tkf91RootLengthDist(0.1, 0.12);
    const tkf92 = tkf92RootLengthDist(0.1, 0.12, 0.5);

    test('empty leaves at any branch length: log Z(0,0) is finite and negative', () => {
        // For empty leaves the only Forward contribution per root
        // length k is (S → D)^k applied to both branches.  In the
        // regularized cond pair HMM individual transitions can exceed
        // 1 (S → E = (1-β)/(1-r) when β < r) so the per-k path
        // probabilities are NOT bounded by 1; we only assert
        // finiteness and that the marginal is in valid log-prob range.
        const logZ = unaryMarginal2LeafLogZ(
            params, 0.5, 0.5, 0, 0, tkf91,
        );
        expect(Number.isFinite(logZ)).toBe(true);
        expect(logZ).toBeLessThanOrEqual(0 + 1e-9);
    });

    test('matches at r=0 between TKF92 and TKF91 root specifications', () => {
        const params0 = unaryParams(0.1, 0.12, 0);
        const dist91 = tkf91RootLengthDist(0.1, 0.12);
        const dist92 = tkf92RootLengthDist(0.1, 0.12, 0);
        // At r=0 the two distributions are identical, so the
        // marginals should agree (they reuse the same Forward DP).
        for (const ab of [[0, 0], [1, 1], [2, 1], [2, 2]]) {
            const z91 = unaryMarginal2LeafLogZ(
                params0, 0.4, 0.4, ab[0], ab[1], dist91,
            );
            const z92 = unaryMarginal2LeafLogZ(
                params0, 0.4, 0.4, ab[0], ab[1], dist92,
            );
            expect(z91).toBeCloseTo(z92, 12);
        }
    });

    test('marginal log Z(empty) → log[(1-κ)((1-κ)/(1-ν))^2] at t → 0 (TKF91 root, regularized cond)', () => {
        // At t=0 the conditional pair HMM degenerates: only Lroot=0
        // contributes (longer roots can't make empty leaves).  The
        // S→E weight in the *regularized* cond pair HMM is
        // (1-β)(1-κ)/(1-ν), which → (1-κ)/(1-ν) as β → 0.  So the
        // limit is P_root(0) × ((1-κ)/(1-ν))^2.
        const lambda = 0.1, mu = 0.12, r = 0.5;
        const kappa = lambda / mu;
        const nu = r + (1 - r) * kappa;
        const z = unaryMarginal2LeafLogZ(
            params, 1e-9, 1e-9, 0, 0, tkf91, 100,
        );
        const expected = Math.log(1 - kappa)
            + 2 * Math.log((1 - kappa) / (1 - nu));
        expect(z).toBeCloseTo(expected, 6);
    });

    test('TKF92-root and TKF91-root marginals differ at r > 0 with non-empty leaves', () => {
        // The two root distributions disagree on P(L>0) when r > 0,
        // so the marginals should disagree for any non-empty case.
        const z91 = unaryMarginal2LeafLogZ(
            params, 0.3, 0.4, 1, 1, tkf91,
        );
        const z92 = unaryMarginal2LeafLogZ(
            params, 0.3, 0.4, 1, 1, tkf92,
        );
        expect(Math.abs(z91 - z92)).toBeGreaterThan(0.01);
    });

    test('reproducible: two calls with identical inputs return identical output', () => {
        const z1 = unaryMarginal2LeafLogZ(
            params, 0.3, 0.4, 2, 2, tkf91,
        );
        const z2 = unaryMarginal2LeafLogZ(
            params, 0.3, 0.4, 2, 2, tkf91,
        );
        expect(z1).toBe(z2);
    });
});

describe('marginal2LeafLogZ — internal consistency', () => {
    // The general-alphabet phylo Forward DP should reduce exactly to
    // the unary explicit-root-length sum when σ = 1 (every emission
    // factor collapses to 1).  This is the strongest sanity check
    // of the synchronised DP: a bug in the synchronisation logic or
    // emission-factor accounting would surface here as a mismatch
    // against the proven-correct unary routine.
    const params = unaryParams(0.1, 0.12, 0.5);
    const tkf91 = tkf91RootLengthDist(0.1, 0.12);

    test.each([
        [0, 0], [1, 0], [0, 1], [1, 1], [2, 1], [2, 2], [3, 2],
    ])('unary phylo DP matches unary explicit-root-length sum (a=%i, b=%i)',
        (a: number, b: number) => {
            const seqA = new Array(a).fill(0);
            const seqB = new Array(b).fill(0);
            const eqm = [1];
            const zPhylo = marginal2LeafLogZ(
                params, 0.3, 0.4, seqA, seqB, eqm, tkf91, 100,
            );
            const zUnary = unaryMarginal2LeafLogZ(
                params, 0.3, 0.4, a, b, tkf91, 100,
            );
            expect(zPhylo).toBeCloseTo(zUnary, 10);
        },
    );
});
