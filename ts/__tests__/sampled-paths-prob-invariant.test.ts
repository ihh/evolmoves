/**
 * `logSampledPathsProb` invariant (issue #48).
 *
 * Each per-branch term is log P(path | alignment): the alignment's gap probability sums over
 * exactly the indel orderings that realize it, so P(alignment) >= P(path) and the term is <= 0.
 *
 * At extreme branch lengths that broke NUMERICALLY — the summed-over-orderings gap probability
 * underflowed to -inf while the single path's transition probability stayed finite, giving +inf.
 * A -inf from another branch then made the SUM NaN and aborted a production chain mid-run:
 *
 *     4->2  t=256.9    lpt=-14.71   lga=-4.73     term=-9.99
 *     2->1  t=7105.7   lpt=-788.05  lga=-Infinity term=+Infinity
 *     4->3  t=15607.7  lpt=-Infinity lga=-4.35    term=-Infinity
 *
 * The observed branch lengths above are used directly as the fixture.
 */
import { describe, it, expect } from '@jest/globals';
import { SamplePaths, logSampledPathsProb } from '../mcmc';
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { seededRNG } from '../rng';
import { GetTreeNodes } from '../tree';

const ALPHABET: Alphabet = ['0', '1'];

function binaryParams(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPHABET));
    for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) Q.setRate(i, j, i === j ? -1 : 1);
    // The indel rates of the fixture the failure was observed on.
    return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.37 } };
}

/** The 3-leaf oracle fixture, with the branch lengths the chain had wandered to. */
function historyAt(tA: number, tB: number, tP: number, tC: number) {
    return parseTreeAndMSA(
        `((A:${tA},B:${tB})P:${tP},C:${tC})R;`,
        new Map([['A', '01'], ['B', '10'], ['C', '1-'], ['P', '**'], ['R', '**']]),
        ALPHABET,
    ).history;
}

describe('logSampledPathsProb stays a valid log-conditional-probability (issue #48)', () => {
    const params = binaryParams();

    /** Sample paths on the whole tree and score them. */
    function score(h: ReturnType<typeof historyAt>, seed: number): number {
        const root = Math.max(...GetTreeNodes(h.tree));
        const [paths] = SamplePaths(seededRNG(seed), h.tree, root, h, params);
        return logSampledPathsProb(h.tree, root, h, paths, params);
    }

    it('does not throw at the branch lengths that aborted the chain', () => {
        // t values taken from the observed failure.
        const h = historyAt(256.94531315843443, 7105.679762363309, 0.12, 15607.731696478018);
        for (let seed = 1; seed <= 20; seed++) {
            expect(() => score(h, seed)).not.toThrow();
        }
    });

    it('never returns NaN across a wide sweep of extreme branch lengths', () => {
        const scales = [1e-6, 1e-3, 0.1, 1, 10, 256.9, 1e3, 7105.7, 15607.7, 1e5, 1e7];
        for (const t of scales) {
            for (const seed of [1, 2, 3]) {
                const v = score(historyAt(t, t, t, t), seed);
                expect(Number.isNaN(v)).toBe(false);
            }
        }
    });

    it('never returns a POSITIVE value — it is a log conditional probability', () => {
        const scales = [1e-6, 0.1, 1, 256.9, 7105.7, 15607.7, 1e6];
        for (const t of scales) {
            for (const seed of [1, 2, 3, 4, 5]) {
                // <= 0, and specifically never +Infinity (the value that poisoned the sum).
                const v = score(historyAt(t, t * 2, 0.12, t * 3), seed);
                expect(v).toBeLessThanOrEqual(0);
                expect(v).not.toBe(Number.POSITIVE_INFINITY);
            }
        }
    });

    it('stays finite and valid at ordinary branch lengths', () => {
        // A sound evaluation is already <= 0, so the clamp cannot have altered it. 0 is a legitimate
        // value here (the sampled path can be the ONLY one consistent with the alignment, giving
        // P(path | alignment) = 1) — the bit-identicality goldens are what pin no-op-ness.
        const h = historyAt(0.25, 0.55, 0.12, 0.8);
        for (const seed of [1, 2, 3]) {
            const v = score(h, seed);
            expect(Number.isFinite(v)).toBe(true);
            expect(v).toBeLessThanOrEqual(0);
        }
    });
});
