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
  return max + Math.log(arr.reduce((sum, val) => sum + Math.exp(val - max), 0));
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
  const log_z = Math.log(z);
  
  let poch_a = 0;  // log (a)_k
  let poch_b = 0;  // log (b)_k
  let poch_c = 0;  // log (c)_k
  let k_factorial = 0; // log(k!) = log (1)_k
  let pow = 0;     // log z^k
  let sum = [pow + poch_a + poch_b - poch_c - k_factorial]; // Initial term for k=0
  
  for (let k = 1; k <= max_k; k++) {
    poch_a += Math.log(1 - a - k);
    poch_b += Math.log(1 - k - b);
    poch_c += Math.log(c + k - 1);
    k_factorial += Math.log(k);
    pow += log_z;
    sum.push (pow + poch_a + poch_b - poch_c - k_factorial); // Add term for current k
  }

  return logSumExp(sum);
}

export type RandomNumberGenerator = () => Real;

export function fisherYatesShuffle<T>(array: T[], rng: RandomNumberGenerator = Math.random): T[] {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}