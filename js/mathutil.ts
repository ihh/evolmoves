/**
 * Compute the log-sum-exp of a list of numbers.
 * @param values List of numbers.
 * @returns The log-sum-exp of the input values.
 */
export function logSumExp(arr: number[]): number {
  const max = Math.max(...arr);
  return max + Math.log(arr.reduce((sum, val) => sum + Math.exp(val - max), 0));
}
