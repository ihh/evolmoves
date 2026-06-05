/**
 * TS shim around the Rust+WASM SMIDE Forward kernel.
 *
 * Use:
 *   import { smideLogForwardFullWasm } from '../wasm/smide-wasm';
 *   const logZ = smideLogForwardFullWasm({ logTrans, logSub, logIns,
 *                                          logDel, x, y, A, Lx, Ly });
 *
 * Loads the WASM module at first call (lazy).  In Node uses
 * `require('../rust/pkg/...')`; in the browser the caller should
 * import the web-target build (`../rust/pkg-web/`) ahead of time and
 * call `initWasm(...)` with the resolved module.
 *
 * The kernel matches `ts/smide.ts:SmideForwardMatrix.getLogForward()`
 * bit-for-bit at f64 precision; see `rust/tests/smide_parity.rs` for
 * the parity test suite.
 */
import { createRequire } from 'module';
const require = createRequire(import.meta.url);

let wasmModule: any = null;

function loadNodeWasm(): any {
    if (wasmModule) return wasmModule;
    // Node target: synchronous CJS require.
    wasmModule = require('../../rust/pkg/evolmoves.js');
    return wasmModule;
}

/** Manually inject a pre-loaded module (for browser callers). */
export function initWasm(mod: any): void {
    wasmModule = mod;
}

export interface SmideLogForwardInputs {
    logTrans: number[];   // 5×5 row-major
    logSub: number[];     // A×A row-major
    logIns: number[];     // A
    logDel: number[];     // A
    x: number[];          // Lx×A row-major
    y: number[];          // Ly×A row-major
    A: number;
    Lx: number;
    Ly: number;
}

export function smideLogForwardFullWasm(i: SmideLogForwardInputs): number {
    const mod = loadNodeWasm();
    return mod.smide_log_forward_full(
        new Float64Array(i.logTrans),
        new Float64Array(i.logSub),
        new Float64Array(i.logIns),
        new Float64Array(i.logDel),
        new Float64Array(i.x),
        new Float64Array(i.y),
        i.A, i.Lx, i.Ly,
    );
}
