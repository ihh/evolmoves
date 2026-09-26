/** Issue #48: logGapProb must not underflow to −∞ when linear-space products of
 *  transition probabilities fall below the smallest double, although every factor
 *  has a finite log.  (A −∞ gap probability against a finite path probability made
 *  the SPR/SPRA Hastings ratio NaN at extreme branch lengths.) */
import { PairHMM, logGapProb, initGapTracebackState } from '../hmm';
import { logSumExp } from '../mathutil';

// States: S=0, M=1, I=2, D=3, E=4.
const X = 1, Y = 1, I = 2, D = 3;

function mockHMM(logT: number[][]): PairHMM {
    return { getLogTransitionMatrix: () => logT } as unknown as PairHMM;
}

/** Log-space DP over (deletions, insertions, last state) — independent of the 2F1 closed form. */
function logGapDP(logT: number[][], i: number, j: number): number {
    const NEG = -Infinity;
    const mx = Array.from({ length: i + 1 }, () => Array.from({ length: j + 1 }, () => [NEG, NEG, NEG, NEG, NEG]));
    mx[0][0][X] = 0;
    for (let m = 0; m <= i; m++)
        for (let n = 0; n <= j; n++) {
            if (m > 0) mx[m][n][D] = logSumExp([X, I, D].map(s => mx[m - 1][n][s] + logT[s][D]));
            if (n > 0) mx[m][n][I] = logSumExp([X, I, D].map(s => mx[m][n - 1][s] + logT[s][I]));
        }
    return logSumExp([X, I, D].map(s => mx[i][j][s] + logT[s][Y]));
}

/** Transitions whose linear products underflow: every entry is ~e^-250, so a 3-factor
 *  product is ~e^-750 < 2.2e-308 ≈ e^-708, while the gap probability is finite. */
function extremeLogT(): number[][] {
    const t = Array.from({ length: 5 }, () => Array(5).fill(-Infinity));
    for (const u of [X, I, D]) for (const v of [Y, I, D]) t[u][v] = -250 - 3 * u - v;
    t[I][I] = -0.01; t[D][D] = -0.02; // long gaps are cheap to extend
    return t;
}

function moderateLogT(): number[][] {
    const t = Array.from({ length: 5 }, () => Array(5).fill(-Infinity));
    const lin = [[0, 0, 0, 0, 0], [0, 0.8, 0.1, 0.1, 0], [0, 0.3, 0.5, 0.2, 0], [0, 0.35, 0.15, 0.5, 0], [0, 0, 0, 0, 0]];
    for (const u of [X, I, D]) for (const v of [Y, I, D]) t[u][v] = Math.log(lin[u][v]);
    return t;
}

describe('logGapProb underflow (issue #48)', () => {
    it.each([[0, 3], [3, 0], [1, 1], [2, 5], [5, 2], [4, 4]])('stays finite and matches a log-space DP at (i,j)=(%i,%i)', (i, j) => {
        const logT = extremeLogT();
        const got = logGapProb(mockHMM(logT), X, Y, I, D, i, j);
        const want = logGapDP(logT, i, j);
        expect(Number.isFinite(want)).toBe(true);
        expect(Number.isFinite(got)).toBe(true);
        expect(got).toBeCloseTo(want, 8);
    });

    it('is unchanged on non-degenerate transitions (matches the log-space DP)', () => {
        const logT = moderateLogT();
        for (const [i, j] of [[0, 0], [0, 2], [2, 0], [1, 1], [3, 4]])
            expect(logGapProb(mockHMM(logT), X, Y, I, D, i, j)).toBeCloseTo(logGapDP(logT, i, j), 10);
    });

    it('gap traceback probabilities stay finite in the underflow regime', () => {
        const st = initGapTracebackState(mockHMM(extremeLogT()), X, Y, I, D, 3, 3);
        const p = st.pDelete();
        expect(Number.isFinite(p)).toBe(true);
        expect(p).toBeGreaterThan(0);
        expect(p).toBeLessThan(1);
    });
});
