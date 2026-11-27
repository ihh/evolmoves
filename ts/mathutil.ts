/**
 * A collection of mathematical utility functions and types for numerical computations,
 * including log-sum-exp, hypergeometric functions, reproducible math operations,
 * and randomization utilities.
 *
 * @packageDocumentation
 *
 * @remarks
 * This module provides:
 * - Type aliases for real and integer numbers.
 * - Numerically stable log-sum-exp computation.
 * - Hypergeometric function 2F1 for non-positive integer parameters, both in normal and log-space.
 * - Fisher-Yates shuffle with a customizable random number generator.
 * - A namespace for reproducible math functions (`Repro`) with custom implementations of `log` and `exp`.
 * - A utility namespace (`Util`) with the same interface as Repro, wrapping the standard library implementations of `Math.log` and `Math.exp`.
 *
 * The functions are designed for use in probabilistic modeling, statistical computation,
 * and reproducible scientific workflows.
 */
/**
 * Type representing a real number (floating-point).
 */
export type Real = number;

/**
 * Type representing an integer number.
 */
export type Integer = number;

// Deterministic scalar transcendentals (WASM-everywhere M2, doc/plans/wasm-everywhere.md).  `detmath` is the
// internal impl layer (Rust-libm-via-WASM); chain code never calls it directly — it calls the `Util.*` seam
// below, which routes here.  This gives ONE indirection point for the accepted trajectory to be bit-identical
// across JS engines (V8/JSC/…).  Basic arithmetic (+ − × ÷ √) is already IEEE-754 bit-identical, so it stays raw.
// (mathutil→detmath→wasm-loader is acyclic: wasm-loader imports nothing from mathutil.)
import * as detmath from './detmath';

/**
 * Computes the log-sum-exp of an array of numbers.
 * 
 * This function computes log(sum(exp(x_i))) in a numerically stable way
 * by factoring out the maximum value to prevent overflow/underflow.
 * 
 * @param arr Array of numbers in log space
 * @returns The log-sum-exp of the input values
 */
export function logSumExp(arr: Real[]): Real {
  const max = Math.max(...arr);
  if (max === -Infinity) return -Infinity;
  return max + Util.log(arr.reduce((sum, val) => sum + Util.exp(val - max), 0));
}

/**
 * Numerically stable log(1 − exp(−x)) for x > 0.
 *
 * Two-branch implementation per Mächler (2012) "Accurately computing
 * log(1 − exp(.))": for small x use log(−expm1(−x)) (avoids precision
 * loss in the 1 − exp(−x) cancellation when x is small); for larger x
 * use log1p(−exp(−x)) (cheaper and equally accurate).  Branch boundary
 * at x = log(2) gives uniform ulp accuracy across the input range.
 *
 * Returns −Infinity at x = 0 (since log(0) = −∞) and NaN for x < 0.
 */
export function log1mexp(x: Real): Real {
  if (x < 0) return NaN;
  if (x === 0) return -Infinity;
  return x < Math.LN2 ? Util.log(-Util.expm1(-x)) : Util.log1p(-Util.exp(-x));
}

/**
 * ★★ **The κ-slide Hastings ratio, computed in LOGIT space so `κ → 1⁻` never has to be represented.**
 *
 * The indel ratio move is `κ' = expit(logit(κ) + δ)` with `δ = σz`, whose Hastings ratio is
 * `log[ κ'(1−κ') / (κ(1−κ)) ]`.  Written that way it must MATERIALISE `1 − κ`, and that is where it
 * fails — not through cancellation in the subtraction (`1 − κ` is EXACT for `κ ≥ ½` by Sterbenz) but
 * because **`κ` itself cannot resolve `1 − κ`**: the f64 spacing just below 1 is `2⁻⁵³ ≈ 1.1e-16`, so a
 * `κ` near 1 carries only as many significant digits of `1 − κ` as that spacing allows, and none at all
 * once `1 − κ < 1.1e-16`.
 *
 * ✔ **MEASURED against 60-digit mpmath at the production σ = 0.3** — relative error of the shipped form
 * against this one: κ = 0.909 (the model default λ/μ) 6.5e-15 vs 1.1e-16; κ = 0.999 2.4e-13 vs 7.5e-16;
 * κ = 1−1e-6 1.5e-10 vs 1.4e-15; κ = 1−1e-9 4.3e-07 vs 6.8e-15; κ = 1−1e-12 **2.8e-04** vs 2.5e-14. At
 * κ = 1−1e-15 the shipped form fails outright. The support is all of `(0,1)` — the default is
 * `--indel-kappa-max 1.0` — so `κ → 1⁻` needs no special configuration.
 *
 * ## The identity
 * With `t = logit(κ)`: `log κ = −softplus(−t)`, `log(1−κ) = −softplus(t)`, so the ratio telescopes to
 * `logHR = (softplus(t) + softplus(−t)) − (softplus(t′) + softplus(−t′))`, `t′ = t + δ`.
 *
 * ★ Exact, branch-free in κ, no threshold and no fitted constant — the `\secref{logspace}` `expm1`
 * shape (#193/#196): the cure is algebraic, not a tolerance.
 *
 * ⛔ **This MUST stay bit-identical to Rust `numerics::math::kappa_logit_slide_log_hr`.** The two tiers
 * share the engine-vs-TS parity gates; a divergence here is a divergence in every `--sample-indel` chain.
 *
 * ⚠ **A limit this does NOT fix:** the move's STATE is `κ`, and `expit(t)` saturates to exactly `1` once
 * `t ≳ 37`. This makes the HR right at every representable κ; it cannot make `1` mean `1 − 8e-17`.
 */
export function kappaLogitSlideLogHR(kappa: Real, delta: Real): Real {
  const t = Util.log(kappa / (1 - kappa));
  const tn = t + delta;
  return (softplus(t) + softplus(-t)) - (softplus(tn) + softplus(-tn));
}

/**
 * `log(1 + eˣ)`, in the overflow-free form `max(x,0) + log1p(e^−|x|)`.
 *
 * ⛔ The naive `log(1 + exp(x))` overflows for `x ≳ 709` and loses the whole answer for `x ≲ −37` (where
 * `1 + eˣ` rounds to 1 and the log to 0, discarding `eˣ`). Both ends are reachable from `logit(κ)` at
 * the extremes of the κ support.
 */
export function softplus(x: Real): Real {
  return Math.max(x, 0) + Util.log1p(Util.exp(-Math.abs(x)));
}

/**
 * φ(x) = e^x − 1 − x, accurate to a few ulp for EVERY x.  Mirrored
 * operation-for-operation by `rust/src/numerics/math.rs exp_m1_minus_x`
 * (bit-identical under WASM, where both bind the same libm).
 *
 * Needed because the TKF91 γ numerator is a sum of two φ's whose LINEAR
 * terms cancel symbolically (doc/tex §"Calculations in log space");
 * evaluating it as `expm1(x) − x` would re-introduce exactly the
 * cancellation the reformulation removes, since expm1(x) → x as x → 0.
 *
 * TWO REPRESENTATIONS OF ONE ANALYTIC FUNCTION — not a clamp, not a
 * truncation:
 *   - |x| ≥ 1: the direct difference.  |expm1(x)|/|φ(x)| ≤ 2.4 there, so
 *     the subtraction costs at most ~2 ulp.
 *   - |x| < 1: the Maclaurin series Σ_{n≥2} xⁿ/n!, summed until the
 *     running term falls below the partial sum's own ulp.  No fixed term
 *     count and no fitted constant: the series IS the function.
 * The arms agree to ≤ 6e-16 relative throughout the overlap, so the
 * crossover introduces no step — unlike a Taylor *cliff*, which switches
 * to an expression only O(x²)-accurate and so changes the ANSWER
 * discontinuously.
 */
export function expm1MinusX(x: Real): Real {
  if (Math.abs(x) >= 1) return Util.expm1(x) - x;
  // Σ_{n≥2} xⁿ/n!, built as term_{n+1} = term_n · x/(n+1) from term_2 = x²/2.
  let term = x * x / 2;
  let sum = term;
  let n = 3;
  for (let i = 0; i < 40; i++) {
    term *= x / n;
    if (term === 0 || Math.abs(term) < Math.abs(sum) * 1e-17) break;
    sum += term;
    n += 1;
  }
  return sum;
}

/**
 * Numerically stable log(exp(a) + exp(b)) for two arguments.  Equivalent to
 * `logSumExp([a, b])` but doesn't allocate an array.  Either argument may be
 * `-Infinity`; the result is the other.
 */
export function logAddExp(a: Real, b: Real): Real {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const max = a > b ? a : b;
  const min = a > b ? b : a;
  return max + Util.log1p(Util.exp(min - max));
}

/**
 * Safe log-space subtraction `a - b` of two log-probabilities (a log-ratio).
 *
 * Plain `a - b` is NaN when BOTH operands underflow to `-Infinity`
 * (IEEE `(-∞) - (-∞) = NaN`).  This arises for log-probability ratios such as
 * `logPathTransProb - logPairAlignGapProb` or `logPathProb - logForwardLikelihood`
 * when the path/joint probability AND its marginal both underflow to 0 — e.g. at
 * very large or very small branch lengths where TKF92 pair-HMM transition entries
 * round to 0.  For that numerically zero-probability event we return `-Infinity`,
 * so the Metropolis-Hastings ratio rejects it rather than propagating NaN.  Every
 * other case is the exact difference, so a GENUINE NaN summand (a real kernel bug)
 * passes through and still trips the caller's NaN guard.  (`finite - (-∞) = +∞` is
 * left as-is: it cannot occur for a true conditional probability, since the
 * marginal dominates the joint.)
 */
export function safeLogSub(a: Real, b: Real): Real {
  if (a === -Infinity && b === -Infinity) return -Infinity;
  return a - b;
}

/**
 * Computes the hypergeometric function 2F1(a,b;c;z) for non-positive integer a,b.
 * 
 * This function computes the hypergeometric series sum_{k=0}^{min(-a,-b)} ((a)_k (b)_k / (c)_k) * z^k
 * where (x)_k is the Pochhammer symbol (rising factorial).
 * 
 * Used in the gap probability calculations for phylogenetic alignment HMMs.
 * 
 * @param a First parameter (must be non-positive integer)
 * @param b Second parameter (must be non-positive integer)
 * @param c Third parameter (must be non-negative integer)
 * @param z Argument
 * @returns The value of the hypergeometric function
 */
export function hypergeom2F1(a: Integer, b: Integer, c: Integer, z: Real): Real {
  if (!(a <= 0 && Math.floor(a) === a && b <= 0 && Math.floor(b) === b))
    throw new Error('a and b must be non-positive integers');
  if (!(c >= 0 && Math.floor(c) === c))
    throw new Error('c must be a non-negative integer');
  
  const max_k = Math.min(-a, -b);
  
  let poch_a = 1;  // (a)_k
  let poch_b = 1;  // (b)_k
  let poch_c = 1;  // (c)_k
  let k_factorial = 1; // k! = (1)_k
  let pow = 1;     // z^k
  let sum = pow * poch_a * poch_b / (poch_c * k_factorial); // Initial term for k=0
  
  for (let k = 1; k <= max_k; k++) {
    poch_a *= a + k - 1;
    poch_b *= b + k - 1;
    poch_c *= c + k - 1;
    k_factorial *= k;
    pow *= z;
    sum += pow * poch_a * poch_b / (poch_c * k_factorial); // Add term for current k
  }
  
  return sum;
}

/**
 * Computes the log of the hypergeometric function 2F1(a,b;c;z) for non-positive integer a,b.
 * 
 * This is the log-space version of hypergeom2F1, which is numerically more stable
 * for small values. It computes log(2F1(a,b;c;z)) using log-space arithmetic.
 * 
 * @param a First parameter (must be non-positive integer)
 * @param b Second parameter (must be non-positive integer)
 * @param c Third parameter (must be non-negative integer)
 * @param z Argument
 * @returns The log of the hypergeometric function value
 */
export function logHypergeom2F1(a: Integer, b: Integer, c: Integer, z: Real): Real {
  if (!(a <= 0 && Math.floor(a) === a && b <= 0 && Math.floor(b) === b))
    throw new Error(`a and b must be non-positive integers (got a=${a}, b=${b}, c=${c}, z=${z})`);
  if (!(c >= 0 && Math.floor(c) === c))
    throw new Error(`c must be a non-negative integer (got a=${a}, b=${b}, c=${c}, z=${z})`);
  
  const max_k = Math.min(-a, -b);
  const log_z = Util.log(z);
  
  let poch_a = 0;  // log (a)_k
  let poch_b = 0;  // log (b)_k
  let poch_c = 0;  // log (c)_k
  let k_factorial = 0; // log(k!) = log (1)_k
  let pow = 0;     // log z^k
  let sum = [pow + poch_a + poch_b - poch_c - k_factorial]; // Initial term for k=0
  
  for (let k = 1; k <= max_k; k++) {
    poch_a += Util.log(1 - a - k);
    poch_b += Util.log(1 - k - b);
    poch_c += Util.log(c + k - 1);
    k_factorial += Util.log(k);
    pow += log_z;
    sum.push (pow + poch_a + poch_b - poch_c - k_factorial); // Add term for current k
  }

  return logSumExp(sum);
}

/**
 * Type representing a stateful random number generator function.
 * Should return values in the range [0, 1).
 */
export type RandomNumberGenerator = () => Real;  // Stateful random number generator

/**
 * Performs a Fisher-Yates shuffle on an array using a provided random number generator.
 * 
 * This algorithm generates a random permutation of the input array elements
 * in O(n) time with uniform distribution over all possible permutations.
 * 
 * @param rng Random number generator function
 * @param array Array to shuffle
 * @returns A new shuffled array (original array is not modified)
 */
export function fisherYatesShuffle<T>(rng: RandomNumberGenerator, array: T[]): T[] {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

/**
 * Sample `k` non-negative values from the uniform distribution on the
 * simplex `{ x ∈ R^k_{≥0} : Σ x = T }` (equivalently Dirichlet(1,…,1)
 * scaled by T).  Each draw is `T · E_i / Σ E_j` with `E_i ~ Exp(1)`,
 * generated as `E_i = -log(1 - U_i)` to avoid `log(0)` when `U_i = 0`.
 *
 * Used by SBC and per-state DB diagnostics to draw branch lengths from
 * the natural test prior implied by PGA/PG (both moves preserve the
 * total tree branch length, so the chain explores the constant-T
 * sub-manifold of branch-length space).
 */
export function sampleUniformSimplex(
  rng: RandomNumberGenerator, k: Integer, T: Real,
): Real[] {
  if (k <= 0) throw new Error(`sampleUniformSimplex: k must be positive; got ${k}`);
  if (!(T > 0) || !Number.isFinite(T)) {
    throw new Error(`sampleUniformSimplex: T must be a positive finite number; got ${T}`);
  }
  const e = new Array<Real>(k);
  let sum = 0;
  for (let i = 0; i < k; i++) {
    e[i] = -Util.log(1 - rng());
    sum += e[i];
  }
  const scale = T / sum;
  for (let i = 0; i < k; i++) e[i] *= scale;
  return e;
}

/**
 * Namespace for reproducible mathematical functions.
 * 
 * This namespace provides implementations of common mathematical functions
 * that may behave differently across platforms. By using these implementations,
 * we ensure reproducible results across different environments.
 */
export namespace RUtil {
  /* eslint-disable no-restricted-properties -- RUtil is a SELF-CONTAINED reproducible software libm
     (its own polynomial reduction, deterministic by construction); it is deliberately NOT routed through
     the detmath/WASM substrate and is not on the MCMC accept path.  The `Math.pow(2, e)` calls use INTEGER
     exponents (exact / correctly-rounded), and `Math.log2` here is part of its own radix decomposition. */
  /**
   * Approximates the natural logarithm function.
   *
   * @param x Input value (must be positive)
   * @returns Natural logarithm of x
   */
  export function log(x: Real): Real {
    if (x <= 0) return NaN;
    if (x === 1) return 0;

    // Decompose x into mantissa m and exponent e such that x = m * 2^e, m in [0.5, 1)
    const e = Math.floor(Math.log2(x));
    const m = x / Math.pow(2, e);

    // Change of base: ln(x) = ln(m * 2^e) = ln(m) + e * ln(2)
    const ln2 = 0.6931471805599453;

    // For m close to 1, use log(1 + y) ≈ y - y²/2 + y³/3 - y⁴/4 + ... (alternating series)
    const y = m - 1;
    const y2 = y * y;
    const y3 = y2 * y;
    const y4 = y3 * y;
    const y5 = y4 * y;

    // 5-term Taylor series centered at y = 0
    const ln_m = y - y2 / 2 + y3 / 3 - y4 / 4 + y5 / 5;

    return ln_m + e * ln2;
  }

  /**
   * Approximates the exponential function.
   * 
   * @param x Input value
   * @returns e^x
   */
  export function exp(x: Real): Real {
    if (x === 0) return 1;
    if (x < -709) return 0; // Underflow limit for double precision
    if (x > 709) return Infinity; // Overflow

    const ln2_inv = 1.4426950408889634; // 1 / ln(2)
    const ln2 = 0.6931471805599453;

    // Reduce: x = n * ln(2) + r, where r in [-ln(2)/2, ln(2)/2]
    const n = Math.round(x * ln2_inv);
    const r = x - n * ln2;

    // Compute exp(r) with a 6th-degree Taylor polynomial
    const r2 = r * r;
    const r3 = r2 * r;
    const r4 = r3 * r;
    const r5 = r4 * r;
    const r6 = r5 * r;

    const exp_r = 1 + r + r2 / 2 + r3 / 6 + r4 / 24 + r5 / 120 + r6 / 720;

    // Reconstruct: exp(x) = exp(r) * 2^n
    return exp_r * Math.pow(2, n);
  }
  /* eslint-enable no-restricted-properties */
}

/**
 * Namespace for standard mathematical utility functions.
 *
 * This namespace provides simple wrappers around the standard `Math.log` and `Math.exp`
 * functions for convenience. For reproducible results across platforms, consider using
 * the {@link RUtil} namespace instead.
 */
export namespace Util {
  // WASM-everywhere M2: `Util.*` is THE deterministic-transcendental seam.  Chain-affecting code calls these
  // (never `Math.{exp,log,log1p,expm1,pow}` and never `detmath.*` directly — a lint rule enforces it); they
  // dispatch to the deterministic Rust-libm-via-WASM substrate so the accepted chain is bit-identical across
  // JS engines.  `detmath` itself falls back to `Math.*` (its non-signed oracle) only when wasm is unavailable.
  export function exp(x: Real): Real { return detmath.exp(x); }
  export function log(x: Real): Real { return detmath.log(x); }
  export function log1p(x: Real): Real { return detmath.log1p(x); }
  export function expm1(x: Real): Real { return detmath.expm1(x); }
  export function pow(x: Real, y: Real): Real { return detmath.pow(x, y); }
  export function log2(x: Real): Real { return detmath.log2(x); }
  export function log10(x: Real): Real { return detmath.log10(x); }
  export function sin(x: Real): Real { return detmath.sin(x); }
  export function cos(x: Real): Real { return detmath.cos(x); }
  export function tan(x: Real): Real { return detmath.tan(x); }
  export function asin(x: Real): Real { return detmath.asin(x); }
  export function acos(x: Real): Real { return detmath.acos(x); }
  export function atan(x: Real): Real { return detmath.atan(x); }
  export function atan2(y: Real, x: Real): Real { return detmath.atan2(y, x); }
  export function sinh(x: Real): Real { return detmath.sinh(x); }
  export function cosh(x: Real): Real { return detmath.cosh(x); }
  export function tanh(x: Real): Real { return detmath.tanh(x); }
  export function asinh(x: Real): Real { return detmath.asinh(x); }
  export function acosh(x: Real): Real { return detmath.acosh(x); }
  export function atanh(x: Real): Real { return detmath.atanh(x); }
  export function cbrt(x: Real): Real { return detmath.cbrt(x); }
  export function hypot(x: Real, y: Real): Real { return detmath.hypot(x, y); }
};
