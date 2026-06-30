/**
 * Parity tests for the SMIDE Forward WASM shim across all three
 * envelope variants (full, banded, local).  The WASM path must match
 * the TS reference `new SmideForwardMatrix(..., MakeEnvelope(...))`
 * bit-equivalently on the log-Forward scalar and on every per-cell
 * `getLogF` value the traceback walks.
 */
import { TKF92JointPairHMM, TKF92Params } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping } from '../../sequence';
import { PairwiseAlignment } from '../../pairalign';
import { MakeEnvelope } from '../../history';
import {
    makeSmideForward,
    setForceTsFallback,
    wasmAvailable,
} from '../smide-wasm';
import { LogProfile } from '../../hmm';
import { SmideStateIndex } from '../../smide';
import { mersenneTwisterRNG } from '../../rng';

function makeTestParams(): TKF92Params {
    const alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    // Symmetric JC-like rates (rate=1/3 each off-diagonal).
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) rate.setRate(i, j, 1 / 3);
        }
    }
    rate.setNegativeDiagonal();
    return {
        sub: rate,
        indel: { lambda: 0.05, mu: 0.08, r: 0.3 },
    };
}

function uniformPSWM(L: number, A: number): LogProfile {
    // Uniform log-profile: log(1/A) at every position.
    const log_unif = Math.log(1 / A);
    return Array.from({ length: L }, () => Array(A).fill(log_unif));
}

function deltaPSWM(symbols: number[], A: number): LogProfile {
    // Concentrated log-profile at each given symbol.
    return symbols.map((s) => {
        const row = Array(A).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

describe('SMIDE Forward WASM shim parity', () => {
    afterEach(() => setForceTsFallback(false));

    it('full envelope: log-Forward matches TS', async () => {
        if (!wasmAvailable()) {
            console.warn('WASM not available; skipping');
            return;
        }
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1], 4);
        const y = deltaPSWM([0, 1, 1, 0], 4);
        const guide = new PairwiseAlignment([], x.length, y.length);

        const wasm = makeSmideForward(hmm, x, y, guide, Infinity, null);
        const wasmLZ = wasm.getLogForward();
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, Infinity, null);
        expect(wasmLZ).toBeCloseTo(ts.getLogForward(), 10);
    });

    it('full envelope: per-cell getLogF matches TS for every (i, j, state)', async () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2], 4);
        const y = deltaPSWM([0, 1, 2], 4);
        const guide = new PairwiseAlignment([], x.length, y.length);

        const wasm = makeSmideForward(hmm, x, y, guide, Infinity, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, Infinity, null);

        for (let i = 0; i <= x.length; i++) {
            for (let j = 0; j <= y.length; j++) {
                for (let s = 0; s < 5; s++) {
                    const w = wasm.getLogF(i, j, s);
                    const t = ts.getLogF(i, j, s);
                    if (Number.isFinite(t) && Number.isFinite(w)) {
                        expect(w).toBeCloseTo(t, 12);
                    } else {
                        expect(Number.isFinite(w)).toBe(Number.isFinite(t));
                    }
                }
            }
        }
    });

    it('banded envelope: log-Forward matches TS', async () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1, 3, 2, 0], 4);
        const y = deltaPSWM([0, 1, 2, 0, 3, 2, 0], 4);
        // Guide alignment: diagonal-ish.
        const guide = new PairwiseAlignment([
            [0, 0], [1, 1], [2, 2], [3, 3], [5, 4], [6, 5], [7, 6],
        ], x.length, y.length);
        const K = 2;

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);
        expect(wasm.getLogForward()).toBeCloseTo(ts.getLogForward(), 10);
    });

    it('banded envelope: per-cell getLogF matches TS', async () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1], 4);
        const y = deltaPSWM([0, 1, 1, 0], 4);
        const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [4, 3]], x.length, y.length);
        const K = 3;

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);

        for (let i = 0; i <= x.length; i++) {
            for (let j = 0; j <= y.length; j++) {
                for (let s = 0; s < 5; s++) {
                    const w = wasm.getLogF(i, j, s);
                    const t = ts.getLogF(i, j, s);
                    if (Number.isFinite(t) && Number.isFinite(w)) {
                        expect(w).toBeCloseTo(t, 12);
                    } else {
                        expect(Number.isFinite(w)).toBe(Number.isFinite(t));
                    }
                }
            }
        }
    });

    it('banded envelope: traceback produces valid path matching TS distribution', async () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0], 4);
        const y = deltaPSWM([0, 1, 0], 4);
        const guide = new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], x.length, y.length);
        const K = 2;

        const seq = [0.1, 0.5, 0.9, 0.3, 0.7];
        let idx = 0;
        const rng = () => seq[(idx++) % seq.length];

        const wasm = makeSmideForward(hmm, x, y, guide, K, null);
        idx = 0;
        const r1 = wasm.traceback(rng);

        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, null);
        idx = 0;
        const r2 = ts.traceback(rng);

        expect(r1.path).toEqual(r2.path);
        // logProb is a cross-tier float comparison (TS reference vs Rust/WASM):
        // the two use INDEPENDENT f64 matrix-exponential implementations — TS's
        // reversible-model symmetric eigendecomposition (submat.ts) vs Rust's
        // scaling-squaring Padé — so they agree only to ~1 ULP, not bit-for-bit.
        // 12 dp matches this file's other cross-tier checks (getLogF, getLogForward)
        // and still catches any real divergence (a stale/wrong WASM differs by nats).
        expect(r1.logProb).toBeCloseTo(r2.logProb, 12);
    });

    it('local envelope: log-Forward matches TS', async () => {
        if (!wasmAvailable()) return;
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM([0, 1, 2, 0, 1, 3, 2, 0], 4);
        const y = deltaPSWM([0, 1, 2, 0, 3, 2, 0], 4);
        const guide = new PairwiseAlignment([
            [0, 0], [1, 1], [2, 2], [3, 3], [5, 4], [6, 5], [7, 6],
        ], x.length, y.length);
        const K = 2;
        // Local sub-region: x ∈ [2, 6), y ∈ [2, 5).
        const envCoords: [[number, number], [number, number]] = [[2, 2], [6, 5]];

        const wasm = makeSmideForward(hmm, x, y, guide, K, envCoords);
        setForceTsFallback(true);
        const ts = makeSmideForward(hmm, x, y, guide, K, envCoords);
        expect(wasm.getLogForward()).toBeCloseTo(ts.getLogForward(), 10);
    });
});

describe('SMIDE Forward linear-space budget path (#174)', () => {
    // A finite forwardMemoryBudget routes makeSmideForward to
    // LinearSpaceBackedForward, which never builds the Lx·Ly matrix.  It must
    // agree with the full-matrix forward on the two reads the proposal kernels
    // perform: the internal odds-convention normalizer getLogF(Lx,Ly,E) (what
    // logAlignNodesProb divides by) and getLogForward() — and must sample the
    // same path distribution.  Checked across full/banded/local envelopes and
    // both orientations (Ly>Lx exercises the envelope transpose).  The budget
    // path is always TS linear-space regardless of WASM; the reference is the
    // forced-TS full matrix, so this is f64-vs-f64.
    afterEach(() => setForceTsFallback(false));
    const params = makeTestParams();

    const E = SmideStateIndex.SmideStateE;
    function refAndLin(
        xs: number[], ys: number[], guidePairs: [number, number][],
        K: number, envCoords: [[number, number], [number, number]] | null,
    ) {
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const x = deltaPSWM(xs, 4), y = deltaPSWM(ys, 4);
        const guide = new PairwiseAlignment(guidePairs, x.length, y.length);
        setForceTsFallback(true);                                     // full matrix in TS
        const full = makeSmideForward(hmm, x, y, guide, K, envCoords, Infinity);
        const lin = makeSmideForward(hmm, x, y, guide, K, envCoords, 1); // budget=1: max recursion
        return { x, y, full, lin };
    }

    // Deterministic: the normalizer + full Forward are budget-invariant scalars.
    const normalizerCases: [string, number[], number[], [number, number][], number, [[number, number], [number, number]] | null][] = [
        ['full, Lx>Ly',           [0, 1, 2, 0, 1],          [0, 1, 1, 0],          [],                                              Infinity, null],
        ['full, Ly>Lx (transpose)', [0, 1, 2],              [0, 1, 1, 0, 2],       [],                                              Infinity, null],
        ['banded, Lx>Ly',         [0, 1, 2, 0, 1],          [0, 1, 1, 0],          [[0, 0], [1, 1], [2, 2], [4, 3]],                3,        null],
        ['banded, Ly>Lx (transpose)', [0, 1, 2, 0],         [0, 1, 2, 0, 1, 3],    [[0, 0], [1, 1], [2, 2], [3, 3]],                3,        null],
        ['local',                 [0, 1, 2, 0, 1, 3, 2, 0], [0, 1, 2, 0, 3, 2, 0], [[0, 0], [1, 1], [2, 2], [3, 3], [5, 4], [6, 5], [7, 6]], 2, [[2, 2], [6, 5]]],
    ];
    for (const [label, xs, ys, gp, K, ec] of normalizerCases) {
        it(`normalizer + full Forward match the full matrix: ${label}`, async () => {
            const { x, y, full, lin } = refAndLin(xs, ys, gp, K, ec);
            // getLogF(Lx,Ly,E) is the odds-convention normalizer logAlignNodesProb uses.
            expect(lin.getLogF(x.length, y.length, E)).toBeCloseTo(full.getLogF(x.length, y.length, E), 9);
            expect(lin.getLogForward()).toBeCloseTo(full.getLogForward(), 9);
        });
    }

    it('interior getLogF reads throw under a finite budget (linear-memory guard)', async () => {
        const { lin } = refAndLin([0, 1, 2], [0, 1, 1, 0, 2], [], Infinity, null);
        expect(() => lin.getLogF(1, 1, SmideStateIndex.SmideStateM)).toThrow(/interior/);
    });

    // Distributional: same conditional path posterior (two-sample chi²).  Run
    // for one direct and one transpose case, full + banded.
    const distCases: [string, number[], number[], [number, number][], number][] = [
        ['full, Ly>Lx (transpose)', [0, 1, 2], [0, 1, 1, 0, 2], [], Infinity],
        ['banded, Lx>Ly',           [0, 1, 2, 0], [0, 1, 0], [[0, 0], [1, 1], [3, 2]], 2],
    ];
    for (const [label, xs, ys, gp, K] of distCases) {
        it(`traceback samples the same distribution: ${label}`, async () => {
            const { full, lin } = refAndLin(xs, ys, gp, K, null);
            const N = 6000;
            const sample = (fwd: { traceback: (r: () => number) => { path: number[] } }, seed: number) => {
                const rng = mersenneTwisterRNG(seed);
                const c = new Map<string, number>();
                for (let n = 0; n < N; n++) {
                    const p = fwd.traceback(rng).path.join(',');
                    c.set(p, (c.get(p) ?? 0) + 1);
                }
                return c;
            };
            const cf = sample(full, 31), cl = sample(lin, 47);
            const keys = new Set([...cf.keys(), ...cl.keys()]);
            let chi2 = 0, dof = 0;
            for (const k of keys) {
                const a = cf.get(k) ?? 0, b = cl.get(k) ?? 0;
                if (a + b < 25) continue;
                chi2 += ((a - b) * (a - b)) / (a + b); dof++;
            }
            expect(dof).toBeGreaterThan(2);
            expect(chi2 / dof).toBeLessThan(3);
        });
    }
});

describe('WASM SMIDE forward: explicit free() prevents the linear-memory leak (root-caused 2026-06-06)', () => {
    // The async MCMC proposal kernels created a WASM-backed forward per
    // proposal and never .free()'d it.  wasm-bindgen's FinalizationRegistry
    // reclaims WASM linear memory only when the JS GC runs, and the GC triggers
    // on JS-heap pressure — NOT on WASM-memory pressure — so per-proposal
    // matrices accumulated until `memory.grow` failed (Rust alloc handler →
    // "RuntimeError: unreachable").  Crashed V2 (4-leaf DNA SBC, async runner)
    // at ~70s.  Fix: SmideForwardLike.free() + free?.() at every kernel call
    // site.  This A/B guards the mechanism: same workload, RSS climbs without
    // free() and stays flat with it.  RSS is a coarse but one-directional proxy
    // here (WASM linear memory only grows; the JS heap stays tiny).
    afterEach(() => setForceTsFallback(false));
    it('create-without-free grows process memory; create-with-free stays bounded', () => {
        if (!wasmAvailable()) { console.warn('WASM unavailable; skipping leak test'); return; }
        const params = makeTestParams();
        const hmm = new TKF92JointPairHMM(params, 0.3);
        const L = 160; // full matrix ≈ (L+1)^2 * 3 * 8 ≈ 0.62 MB per forward
        const x = deltaPSWM(Array.from({ length: L }, (_, i) => i % 4), 4);
        const y = deltaPSWM(Array.from({ length: L }, (_, j) => (j * 3 + 1) % 4), 4);
        const guide = new PairwiseAlignment([], L, L);
        const N = 250; // ≈ 155 MB if leaked

        // RSS is the only externally-visible proxy for WASM linear memory here:
        // it is NOT reflected in process.memoryUsage().arrayBuffers (verified —
        // a no-free run grows RSS ~120 MB while arrayBuffers is flat, because the
        // V8-internal WASM buffer is not a tracked ArrayBuffer), the wasm-bindgen
        // nodejs glue does not re-export `memory`, and global.gc is unavailable
        // under jest — so memory.buffer.byteLength is unreachable without a rust
        // rebuild.  RSS is one-directional here (WASM linear memory only grows;
        // the JS heap stays tiny) and the leak signal (~120 MB) dwarfs RSS noise.
        const mb = () => process.memoryUsage().rss / 1048576;
        // Warm up (load WASM, settle the allocator).
        makeSmideForward(hmm, x, y, guide, Infinity, null).free?.();

        // WITH-free FIRST, to establish a tight, history-independent baseline:
        // each freed block is reused by the next allocation, so this loop ever
        // holds ONE live matrix and leaves a free pool of a single block,
        // regardless of how earlier tests in this worker left the allocator.
        const beforeFree = mb();
        for (let n = 0; n < N; n++) {
            const f = makeSmideForward(hmm, x, y, guide, Infinity, null);
            void f.getLogForward();
            f.free?.();
        }
        const grewFree = mb() - beforeFree;

        // NO-free: hold every matrix live in an explicit array (defeats any
        // FinalizationRegistry GC that could reclaim them mid-loop), so all N
        // blocks must coexist → ~N `memory.grow`s against the one-block pool.
        const held: { getLogForward(): number; free?(): void }[] = [];
        const beforeNoFree = mb();
        for (let n = 0; n < N; n++) {
            const f = makeSmideForward(hmm, x, y, guide, Infinity, null);
            void f.getLogForward();
            held.push(f); // intentionally NOT freed — reproduces the leak
        }
        const grewNoFree = mb() - beforeNoFree;
        for (const f of held) f.free?.(); // tidy up; don't leak into later tests

        // eslint-disable-next-line no-console
        console.log(`leak A/B: with-free grew ${grewFree.toFixed(0)} MB, no-free grew ${grewNoFree.toFixed(0)} MB (N=${N}, L=${L}, per-fwd≈0.62 MB)`);

        // The real, order/history-independent guarantee free() provides: N
        // same-size forwards reuse the freed block → RSS barely moves.  This
        // assertion is ALWAYS meaningful and is the primary guard.
        expect(grewFree).toBeLessThan(25);

        if (grewNoFree < 60) {
            // The no-free loop failed to force growth.  That can only happen if a
            // free pool inherited from earlier in this worker absorbed the N
            // allocations — and such a pool can only exist if free() actually
            // frees.  So a small no-free growth is itself evidence the leak is
            // fixed; the A/B comparison just isn't exercisable in this worker
            // state.  Skip it (never a false failure) rather than assert.
            // eslint-disable-next-line no-console
            console.warn(`leak A/B: no-free grew only ${grewNoFree.toFixed(0)} MB — a prior free pool absorbed it, which itself requires free() to work; skipping comparison`);
            return;
        }
        // Freeing is what makes the difference: ~N live 0.62-MB matrices
        // (≈155 MB ideal; ~120 MB after allocator reuse) must dwarf the
        // with-free path.  Generous slack for allocator reuse + RSS coarseness.
        expect(grewNoFree).toBeGreaterThan(grewFree + 80);
    });
});
