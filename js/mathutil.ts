import { log } from "mathjs";

export type Real = number;
export type Integer = number;

/**
 * Compute the log-sum-exp of a list of numbers.
 * @param values List of numbers.
 * @returns The log-sum-exp of the input values.
 */
export function logSumExp(arr: Real[]): Real {
  const max = Math.max(...arr);
  return max + Repro.log(arr.reduce((sum, val) => sum + Repro.exp(val - max), 0));
}

/**
 * Hypergeometric 2F1(a,b;c;z)
 * @param a 
 * @param b 
 * @param c
 * @param z 
 * @returns sum_{k=0}^{min(-a,-b)} ((a)_k (b)_k / (c)_k) * z^k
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
 * Log of hypergeometric 2F1(a,b;c;z)
 * @param a 
 * @param b 
 * @param c
 * @param z 
 * @returns log sum_{k=0}^{min(-a,-b)} ((a)_k (b)_k / (c)_k) * z^k
*/
export function logHypergeom2F1(a: Integer, b: Integer, c: Integer, z: Real): Real {
  if (!(a <= 0 && Math.floor(a) === a && b <= 0 && Math.floor(b) === b))
    throw new Error('a and b must be non-positive integers');
  if (!(c >= 0 && Math.floor(c) === c))
    throw new Error('c must be a non-negative integer');
  
  const max_k = Math.min(-a, -b);
  const log_z = Repro.log(z);
  
  let poch_a = 0;  // log (a)_k
  let poch_b = 0;  // log (b)_k
  let poch_c = 0;  // log (c)_k
  let k_factorial = 0; // log(k!) = log (1)_k
  let pow = 0;     // log z^k
  let sum = [pow + poch_a + poch_b - poch_c - k_factorial]; // Initial term for k=0
  
  for (let k = 1; k <= max_k; k++) {
    poch_a += Repro.log(1 - a - k);
    poch_b += Repro.log(1 - k - b);
    poch_c += Repro.log(c + k - 1);
    k_factorial += Repro.log(k);
    pow += log_z;
    sum.push (pow + poch_a + poch_b - poch_c - k_factorial); // Add term for current k
  }

  return logSumExp(sum);
}

export type RandomNumberGenerator = () => Real;  // Stateful random number generator

export function fisherYatesShuffle<T>(rng: RandomNumberGenerator, array: T[]): T[] {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

// Reproducible implementations of log and exp functions
export function logApprox(x: Real): Real {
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

export function expApprox(x: Real): Real {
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

export const Repro = { log: Math.log, exp: Math.exp, logSumExp };
