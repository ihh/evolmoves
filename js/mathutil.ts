/**
 * Compute the log-sum-exp of a list of numbers.
 * @param values List of numbers.
 * @returns The log-sum-exp of the input values.
 */
export function logSumExp(arr: number[]): number {
  const max = Math.max(...arr);
  return max + Math.log(arr.reduce((sum, val) => sum + Math.exp(val - max), 0));
}

/**
 * Gaussian Hypergeometric Function, 2F1(a,b,c,z)
 */
export function gaussianHypergeometric(a: number, b: number, c: number, z: number): number {
    if (z === 0) return 1;
    if (c === 0 || c === -Math.floor(c)) throw new Error("Singular c");
  
    let sum = 0;
    let term = 1;
    let n = 0;
  
    while (true) {
      sum += term;
      n++;
      term *= ((a + n - 1) * (b + n - 1)) / ((c + n - 1) * n) * z;
      if (Math.abs(term) < 1e-10) break;
    }
  
    return sum;
}

