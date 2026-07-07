/**
 * Ledger determinism gate — CONTROL leg (same engine, twice → byte-identical).
 *
 * A signed ledger block asserts "state X + manifest M + n iters + seed S → state X'".  For that to be
 * bit-PROVABLE (anyone re-runs and checks), `hashChainState(state)` must be byte-identical across
 * re-executions.  This CONTROL gate (Node/V8, run twice at a fixed seed) is CI-BLOCKING: it catches any
 * per-engine nondeterminism (Map iteration order, Date.now, Math.random leakage, unstable sort, the
 * chunk-duplicated module state that bit us repeatedly this session).
 *
 * The CROSS-ENGINE leg (the North-Star metric — the first iteration where V8 and JSC diverge, ~9 today,
 * ∞ = done) runs the SAME harness (`runDeterminismHashVector`) under two browser engines via Playwright;
 * see web/playwright + the WASM-everywhere plan (doc/plans/wasm-everywhere.md).
 */
import { runDeterminismHashVector, firstDivergence } from '../ledger/determinism-harness';

describe('ledger determinism gate — CONTROL (same engine, twice → byte-identical)', () => {
    it('two identical-seed runs produce a byte-identical H(state) trajectory', async () => {
        const a = await runDeterminismHashVector(42, 500, 25);
        const b = await runDeterminismHashVector(42, 500, 25);
        expect(a.length).toBeGreaterThanOrEqual(10);   // the run actually produced a trajectory
        // CI-BLOCKING: any per-engine nondeterminism surfaces as a divergent hash here.
        expect(firstDivergence(a, b)).toBe(-1);
    }, 60000);

    it('the digest is state-sensitive: a different seed yields a different trajectory', async () => {
        // Guards against a degenerate/constant hash silently passing the control gate.
        const a = await runDeterminismHashVector(42, 500, 25);
        const c = await runDeterminismHashVector(7, 500, 25);
        expect(firstDivergence(a, c)).toBeGreaterThanOrEqual(0);
    }, 60000);
});
