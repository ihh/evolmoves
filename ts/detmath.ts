/**
 * detmath.ts — deterministic scalar transcendentals for the bit-identical ledger
 * (WASM-everywhere M2a, doc/plans/wasm-everywhere.md).
 *
 * The ONLY cross-engine floating-point nondeterminism is the `Math.*` transcendentals: IEEE-754 does not
 * mandate correct rounding for `exp`/`log`/`pow`/…, so each JS engine's libm differs in the last ULP — and a
 * near-boundary Metropolis accept tipping on that ULP forks the chain within ~10 iterations.  These route to
 * Rust's `f64` transcendentals (the pure-software `libm` compiled into the wasm binary — IDENTICAL across
 * every wasm runtime, and the SAME libm the Rust kernel ports use, so a `detmath.log` in a JS prior is
 * bit-identical to an `f64::ln` inside a Rust port).  `Math.*` is the NON-SIGNED oracle fallback when wasm is
 * unavailable (e.g. pre-init, or a host without the kernel) — correct but not cross-engine deterministic.
 *
 * Basic arithmetic (`+ − × ÷ √`) is already IEEE-754 bit-identical across engines by the ECMAScript spec, so
 * it stays raw — do NOT wrap it.  Chain-affecting code must call these for the transcendentals (a lint rule
 * enforces it; the cross-engine determinism gate is the empirical backstop).
 */
import { getWasmModuleSync } from './wasm/wasm-loader';

interface DetMathWasm {
    det_exp(x: number): number;
    det_ln(x: number): number;
    det_ln_1p(x: number): number;
    det_exp_m1(x: number): number;
    det_powf(x: number, y: number): number;
    det_log2(x: number): number;
    det_log10(x: number): number;
    det_sin(x: number): number;
    det_cos(x: number): number;
    det_tan(x: number): number;
    det_asin(x: number): number;
    det_acos(x: number): number;
    det_atan(x: number): number;
    det_atan2(y: number, x: number): number;
    det_sinh(x: number): number;
    det_cosh(x: number): number;
    det_tanh(x: number): number;
    det_asinh(x: number): number;
    det_acosh(x: number): number;
    det_atanh(x: number): number;
    det_cbrt(x: number): number;
    det_hypot(x: number, y: number): number;
}

let cached: DetMathWasm | null = null;
/** The wasm det-math module, or null (⇒ Math.* fallback).  Cached once found; while unavailable it retries
 *  (so a pre-init browser call falls back to Math.* now and picks up wasm after initBrowserWasm()). */
function mod(): DetMathWasm | null {
    if (cached) return cached;
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') return null;
    try {
        const m = getWasmModuleSync() as unknown as Partial<DetMathWasm> | null;
        if (m && typeof m.det_exp === 'function') { cached = m as DetMathWasm; return cached; }
    } catch { /* wasm not ready (browser pre-init) — Math.* fallback, retry next call */ }
    return null;
}

export function exp(x: number): number { const m = mod(); return m ? m.det_exp(x) : Math.exp(x); }
export function log(x: number): number { const m = mod(); return m ? m.det_ln(x) : Math.log(x); }
export function log1p(x: number): number { const m = mod(); return m ? m.det_ln_1p(x) : Math.log1p(x); }
export function expm1(x: number): number { const m = mod(); return m ? m.det_exp_m1(x) : Math.expm1(x); }
export function pow(x: number, y: number): number { const m = mod(); return m ? m.det_powf(x, y) : Math.pow(x, y); }
export function log2(x: number): number { const m = mod(); return m ? m.det_log2(x) : Math.log2(x); }
export function log10(x: number): number { const m = mod(); return m ? m.det_log10(x) : Math.log10(x); }
export function sin(x: number): number { const m = mod(); return m ? m.det_sin(x) : Math.sin(x); }
export function cos(x: number): number { const m = mod(); return m ? m.det_cos(x) : Math.cos(x); }
export function tan(x: number): number { const m = mod(); return m ? m.det_tan(x) : Math.tan(x); }
export function asin(x: number): number { const m = mod(); return m ? m.det_asin(x) : Math.asin(x); }
export function acos(x: number): number { const m = mod(); return m ? m.det_acos(x) : Math.acos(x); }
export function atan(x: number): number { const m = mod(); return m ? m.det_atan(x) : Math.atan(x); }
export function atan2(y: number, x: number): number { const m = mod(); return m ? m.det_atan2(y, x) : Math.atan2(y, x); }
export function sinh(x: number): number { const m = mod(); return m ? m.det_sinh(x) : Math.sinh(x); }
export function cosh(x: number): number { const m = mod(); return m ? m.det_cosh(x) : Math.cosh(x); }
export function tanh(x: number): number { const m = mod(); return m ? m.det_tanh(x) : Math.tanh(x); }
export function asinh(x: number): number { const m = mod(); return m ? m.det_asinh(x) : Math.asinh(x); }
export function acosh(x: number): number { const m = mod(); return m ? m.det_acosh(x) : Math.acosh(x); }
export function atanh(x: number): number { const m = mod(); return m ? m.det_atanh(x) : Math.atanh(x); }
export function cbrt(x: number): number { const m = mod(); return m ? m.det_cbrt(x) : Math.cbrt(x); }
export function hypot(x: number, y: number): number { const m = mod(); return m ? m.det_hypot(x, y) : Math.hypot(x, y); }

/** True when the deterministic (wasm) path is active; false ⇒ the Math.* oracle fallback is in use.  For
 *  diagnostics / the determinism-gate breadcrumb only — correctness does not depend on it. */
export function detMathDeterministic(): boolean { return mod() !== null; }
