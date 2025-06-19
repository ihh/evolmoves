import { logSumExp, gaussianHypergeometric } from '../mathutil';

describe('logSumExp', () => {
  test('calculates log-sum-exp for positive numbers', () => {
    const arr = [1, 2, 3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Math.log(Math.exp(1) + Math.exp(2) + Math.exp(3)), 5);
  });

  test('calculates log-sum-exp for negative numbers', () => {
    const arr = [-1, -2, -3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Math.log(Math.exp(-1) + Math.exp(-2) + Math.exp(-3)), 5);
  });

  test('calculates log-sum-exp for an array with zeros', () => {
    const arr = [0, 0, 0];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Math.log(Math.exp(0) + Math.exp(0) + Math.exp(0)), 5);
  });

  test('returns -Infinity for an empty array', () => {
    const arr: number[] = [];
    const result = logSumExp(arr);
    expect(result).toBe(-Infinity);
  });

  test('calculates log-sum-exp for a single-element array', () => {
    const arr = [5];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(5, 5);
  });
});

describe('gaussianHypergeometric', () => {
  test('calculates hypergeometric function for small negative integers', () => {
    const i = 2, j = 2, z = 0.12345;
    const result = gaussianHypergeometric(-i, -j, z);
    const expected = 1 + 2*2*z + z*z;
    expect(result).toBeCloseTo(expected, 5);
  });

  test('throws error for negative a or b', () => {
    expect(() => gaussianHypergeometric(-1, 2, 0.5)).toThrow();
    expect(() => gaussianHypergeometric(2, -1, 0.5)).toThrow();
  });
});
