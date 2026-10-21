/** Issue #48 / PR #61: the Rust engine's `log_gap_prob` must be bit-identical to TS `logGapProb`,
 *  INCLUDING the underflow regime where linear-space products of transition probabilities fall
 *  below f64::MIN_POSITIVE (the #61 fix reads the log-transition matrix directly there).  This is
 *  the direct TS↔Rust parity companion to the independent-DP checks in `gap-prob-underflow.test.ts`
 *  (TS) and the `log_gap_prob_*` cargo tests (Rust). */
import { PairHMM, logGapProb } from '../hmm';
import { getWasmModuleSync } from '../wasm/wasm-loader';

// States: S=0, M=1, I=2, D=3, E=4.
const X = 1, Y = 1, I = 2, D = 3;

function mockHMM(logT: number[][]): PairHMM {
    return { getLogTransitionMatrix: () => logT } as unknown as PairHMM;
}
function flat(logT: number[][]): Float64Array {
    const f = new Float64Array(25);
    for (let u = 0; u < 5; u++) for (let v = 0; v < 5; v++) f[u * 5 + v] = logT[u][v];
    return f;
}
/** Transitions whose linear products underflow (each entry ~e^-250). */
function extremeLogT(): number[][] {
    const t = Array.from({ length: 5 }, () => Array(5).fill(-Infinity));
    for (const u of [X, I, D]) for (const v of [Y, I, D]) t[u][v] = -250 - 3 * u - v;
    t[I][I] = -0.01; t[D][D] = -0.02;
    return t;
}
function moderateLogT(): number[][] {
    const t = Array.from({ length: 5 }, () => Array(5).fill(-Infinity));
    const lin = [[0, 0, 0, 0, 0], [0, 0.8, 0.1, 0.1, 0], [0, 0.3, 0.5, 0.2, 0], [0, 0.35, 0.15, 0.5, 0], [0, 0, 0, 0, 0]];
    for (const u of [X, I, D]) for (const v of [Y, I, D]) t[u][v] = Math.log(lin[u][v]);
    return t;
}

describe('logGapProb TS↔Rust parity (issue #48 / PR #61)', () => {
    const mod = getWasmModuleSync() as unknown as {
        engine_log_gap_prob?: (logtFlat: Float64Array, xs: number, ys: number, iSt: number, dSt: number, i: number, j: number) => number;
    } | null;
    const run = (!mod || typeof mod.engine_log_gap_prob !== 'function') ? it.skip : it;

    run('matches TS at extreme (underflow) transitions — both finite', () => {
        const logT = extremeLogT();
        const fl = flat(logT);
        let maxDelta = 0;
        for (const [i, j] of [[0, 3], [3, 0], [1, 1], [2, 5], [5, 2], [4, 4], [3, 3]]) {
            const ts = logGapProb(mockHMM(logT), X, Y, I, D, i, j);
            const rust = mod!.engine_log_gap_prob!(fl, X, Y, I, D, i, j);
            expect(Number.isFinite(ts)).toBe(true);
            expect(Number.isFinite(rust)).toBe(true);
            maxDelta = Math.max(maxDelta, Math.abs(ts - rust));
        }
        console.log(`[gap-prob-parity extreme] maxΔ=${maxDelta.toExponential(2)}`);
        expect(maxDelta).toBe(0);   // CO-1 canary-tight: 2F1 gap-prob bit-identical (measured 0.00e+0)
    });

    run('matches TS at moderate transitions', () => {
        const logT = moderateLogT();
        const fl = flat(logT);
        let maxDelta = 0;
        for (const [i, j] of [[0, 0], [0, 2], [2, 0], [1, 1], [3, 4]]) {
            const ts = logGapProb(mockHMM(logT), X, Y, I, D, i, j);
            const rust = mod!.engine_log_gap_prob!(fl, X, Y, I, D, i, j);
            maxDelta = Math.max(maxDelta, Math.abs(ts - rust));
        }
        console.log(`[gap-prob-parity moderate] maxΔ=${maxDelta.toExponential(2)}`);
        expect(maxDelta).toBe(0);   // CO-1 canary-tight: 2F1 gap-prob bit-identical (measured 0.00e+0)
    });
});
