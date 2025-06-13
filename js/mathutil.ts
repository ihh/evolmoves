
/**
 * Compute the log-sum-exp of a list of numbers.
 * @param values List of numbers.
 * @returns The log-sum-exp of the input values.
 */
export function logSumExp(values: number[]): number {
  const maxVal = Math.max(...values);
  if (maxVal === -Infinity) return -Infinity; // Handle edge case where all values are -Infinity
  const sumExp = values.reduce((sum, val) => sum + Math.exp(val - maxVal), 0);
  return maxVal + Math.log(sumExp);
}

/**
 * Apply elementwise log to a 1D array.
 * @param values Array of numbers.
 * @returns A new array where each element is the log of the corresponding input element.
 */
export function vectorLog(values: number[]): number[] {
    return values.map(val => Math.log(val));
}