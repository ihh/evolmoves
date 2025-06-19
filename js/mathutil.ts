/**
 * Compute the log-sum-exp of a list of numbers.
 * @param values List of numbers.
 * @returns The log-sum-exp of the input values.
 */
export function logSumExp(arr: number[]): number {
  const max = Math.max(...arr);
  return max + Math.log(arr.reduce((sum, val) => sum + Math.exp(val - max), 0));
}

export function gaussianHypergeometric(a: number, b: number, z: number): number {
  if (!(a <= 0 && Math.floor(a) === a && b <= 0 && Math.floor(b) === b))
    throw new Error('a and b must be non-positive integers');
  
  const m = -a, n = -b;
  const limit = Math.min(m, n);
  
  let binom_m = 1;  // binomial(m, 0)
  let binom_n = 1;  // binomial(n, 0)
  let pow = 1;      // z^0
  let sum = binom_m * binom_n * pow;
  
  for (let k = 1; k <= limit; k++) {
    binom_m = binom_m * (m - k + 1) / k;
    binom_n = binom_n * (n - k + 1) / k;
    pow *= z;
    sum += binom_m * binom_n * pow;
  }
  
  return sum;
}
