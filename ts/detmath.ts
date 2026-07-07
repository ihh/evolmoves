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

// Bound implementations: native `Math.*` until the wasm substrate binds ONCE, then the deterministic Rust
// libm.  Binding once — rather than a module lookup + property access PER transcendental — is the whole point:
// the old per-call `mod()` wrapper was ~35% of MCMC runtime (millions of transcendentals per iteration).
// After binding, each exported function is a direct call through a captured function reference.
let _exp = Math.exp, _log = Math.log, _log1p = Math.log1p, _expm1 = Math.expm1, _pow = Math.pow,
    _log2 = Math.log2, _log10 = Math.log10, _sin = Math.sin, _cos = Math.cos, _tan = Math.tan,
    _asin = Math.asin, _acos = Math.acos, _atan = Math.atan, _atan2 = Math.atan2,
    _sinh = Math.sinh, _cosh = Math.cosh, _tanh = Math.tanh, _asinh = Math.asinh, _acosh = Math.acosh,
    _atanh = Math.atanh, _cbrt = Math.cbrt, _hypot = Math.hypot;
let ready = false;      // true once resolved — bound to wasm OR settled permanently on native Math.*
let boundToWasm = false;

/** Resolve the substrate once: bind to the Rust-libm-via-WASM det-math if available, else settle on native
 *  `Math.*`.  In the browser wasm arrives after `initBrowserWasm()`, so a pre-init call retries; in Node wasm
 *  is synchronous, so a failure there settles permanently on native (no per-call retry). */
function resolve(): void {
    if (ready) return;
    if (typeof process !== 'undefined' && process.env.EVOLMOVES_DISABLE_WASM === '1') { ready = true; return; }
    try {
        const m = getWasmModuleSync() as unknown as DetMathWasm | null;
        if (m && typeof m.det_exp === 'function') {
            _exp = m.det_exp; _log = m.det_ln; _log1p = m.det_ln_1p; _expm1 = m.det_exp_m1; _pow = m.det_powf;
            _log2 = m.det_log2; _log10 = m.det_log10; _sin = m.det_sin; _cos = m.det_cos; _tan = m.det_tan;
            _asin = m.det_asin; _acos = m.det_acos; _atan = m.det_atan; _atan2 = m.det_atan2;
            _sinh = m.det_sinh; _cosh = m.det_cosh; _tanh = m.det_tanh; _asinh = m.det_asinh; _acosh = m.det_acosh;
            _atanh = m.det_atanh; _cbrt = m.det_cbrt; _hypot = m.det_hypot;
            boundToWasm = true; ready = true; return;
        }
    } catch { /* wasm not ready */ }
    // Not bound.  In Node (no window/importScripts) wasm should be synchronous ⇒ settle on native permanently;
    // in the browser it comes later ⇒ leave `ready` false to retry.
    if (typeof (globalThis as { window?: unknown }).window === 'undefined'
        && typeof (globalThis as { importScripts?: unknown }).importScripts === 'undefined') ready = true;
}
resolve();   // eager: Node binds at module load; browser is a no-op here and rebinds on first use

// Each export: a single predicted-false branch (after `ready`) + a direct call — no per-call module lookup.
export function exp(x: number): number { if (!ready) resolve(); return _exp(x); }
export function log(x: number): number { if (!ready) resolve(); return _log(x); }
export function log1p(x: number): number { if (!ready) resolve(); return _log1p(x); }
export function expm1(x: number): number { if (!ready) resolve(); return _expm1(x); }
export function pow(x: number, y: number): number { if (!ready) resolve(); return _pow(x, y); }
export function log2(x: number): number { if (!ready) resolve(); return _log2(x); }
export function log10(x: number): number { if (!ready) resolve(); return _log10(x); }
export function sin(x: number): number { if (!ready) resolve(); return _sin(x); }
export function cos(x: number): number { if (!ready) resolve(); return _cos(x); }
export function tan(x: number): number { if (!ready) resolve(); return _tan(x); }
export function asin(x: number): number { if (!ready) resolve(); return _asin(x); }
export function acos(x: number): number { if (!ready) resolve(); return _acos(x); }
export function atan(x: number): number { if (!ready) resolve(); return _atan(x); }
export function atan2(y: number, x: number): number { if (!ready) resolve(); return _atan2(y, x); }
export function sinh(x: number): number { if (!ready) resolve(); return _sinh(x); }
export function cosh(x: number): number { if (!ready) resolve(); return _cosh(x); }
export function tanh(x: number): number { if (!ready) resolve(); return _tanh(x); }
export function asinh(x: number): number { if (!ready) resolve(); return _asinh(x); }
export function acosh(x: number): number { if (!ready) resolve(); return _acosh(x); }
export function atanh(x: number): number { if (!ready) resolve(); return _atanh(x); }
export function cbrt(x: number): number { if (!ready) resolve(); return _cbrt(x); }
export function hypot(x: number, y: number): number { if (!ready) resolve(); return _hypot(x, y); }

/** True when the deterministic (wasm) path is active; false ⇒ the Math.* oracle fallback is in use.  For
 *  diagnostics / the determinism-gate breadcrumb only — correctness does not depend on it. */
export function detMathDeterministic(): boolean { if (!ready) resolve(); return boundToWasm; }
