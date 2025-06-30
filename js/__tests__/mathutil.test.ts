import { Repro, logSumExp, hypergeom2F1, logHypergeom2F1 } from '../mathutil';

describe('logSumExp', () => {
  test('calculates log-sum-exp for positive numbers', () => {
    const arr = [1, 2, 3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Repro.log(Repro.exp(1) + Repro.exp(2) + Repro.exp(3)), 5);
  });

  test('calculates log-sum-exp for negative numbers', () => {
    const arr = [-1, -2, -3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Repro.log(Repro.exp(-1) + Repro.exp(-2) + Repro.exp(-3)), 5);
  });

  test('calculates log-sum-exp for an array with zeros', () => {
    const arr = [0, 0, 0];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Repro.log(Repro.exp(0) + Repro.exp(0) + Repro.exp(0)), 5);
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

describe('Hypergeometric 2F1', () => {
  test('calculates hypergeometric function for small negative integers', () => {
    const i = 3, j = 2, z = 0.12345;
    const result = hypergeom2F1(-i, -j, 1, z);
    const expected = 1 + 3*2*z + 3*z*z;
    expect(result).toBeCloseTo(expected, 5);
  });

  test('throws error for positive or noninteger args', () => {
    expect(() => hypergeom2F1(-1, 2, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, -1, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, 2, .3, 0.5)).toThrow();
  });
});

describe('Log of hypergeometric 2F1', () => {
  test('calculates log of hypergeometric function for small negative integers', () => {
    const i = 3, j = 2, z = 0.12345;
    const result = logHypergeom2F1(-i, -j, 1, z);
    const expected = Repro.log(1 + 3*2*z + 3*z*z);
    expect(result).toBeCloseTo(expected, 5);
  });

  test('throws error for positive or noninteger args', () => {
    expect(() => hypergeom2F1(-1, 2, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, -1, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, 2, .3, 0.5)).toThrow();
  });
});
