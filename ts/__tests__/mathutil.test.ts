import { Util, logSumExp, hypergeom2F1, logHypergeom2F1, sampleUniformSimplex } from '../mathutil';
import { seededRNG } from '../rng';

describe('logSumExp', () => {
  test('calculates log-sum-exp for positive numbers', async () => {
    const arr = [1, 2, 3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Util.log(Util.exp(1) + Util.exp(2) + Util.exp(3)), 5);
  });

  test('calculates log-sum-exp for negative numbers', async () => {
    const arr = [-1, -2, -3];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Util.log(Util.exp(-1) + Util.exp(-2) + Util.exp(-3)), 5);
  });

  test('calculates log-sum-exp for an array with zeros', async () => {
    const arr = [0, 0, 0];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(Util.log(Util.exp(0) + Util.exp(0) + Util.exp(0)), 5);
  });

  test('returns -Infinity for an empty array', async () => {
    const arr: number[] = [];
    const result = logSumExp(arr);
    expect(result).toBe(-Infinity);
  });

  test('calculates log-sum-exp for a single-element array', async () => {
    const arr = [5];
    const result = logSumExp(arr);
    expect(result).toBeCloseTo(5, 5);
  });
});

describe('Hypergeometric 2F1', () => {
  test('calculates hypergeometric function for small negative integers', async () => {
    const i = 3, j = 2, z = 0.12345;
    const result = hypergeom2F1(-i, -j, 1, z);
    const expected = 1 + 3*2*z + 3*z*z;
    expect(result).toBeCloseTo(expected, 5);
  });

  test('throws error for positive or noninteger args', async () => {
    expect(() => hypergeom2F1(-1, 2, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, -1, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, 2, .3, 0.5)).toThrow();
  });
});

describe('Log of hypergeometric 2F1', () => {
  test('calculates log of hypergeometric function for small negative integers', async () => {
    const i = 3, j = 2, z = 0.12345;
    const result = logHypergeom2F1(-i, -j, 1, z);
    const expected = Util.log(1 + 3*2*z + 3*z*z);
    expect(result).toBeCloseTo(expected, 5);
  });

  test('throws error for positive or noninteger args', async () => {
    expect(() => hypergeom2F1(-1, 2, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, -1, 1, 0.5)).toThrow();
    expect(() => hypergeom2F1(2, 2, .3, 0.5)).toThrow();
  });
});

describe('sampleUniformSimplex', () => {
  test('returns k non-negative values summing to T', async () => {
    const rng = seededRNG(42);
    const k = 5;
    const T = 3.7;
    const x = sampleUniformSimplex(rng, k, T);
    expect(x.length).toBe(k);
    for (const v of x) expect(v).toBeGreaterThanOrEqual(0);
    const sum = x.reduce((s, v) => s + v, 0);
    expect(sum).toBeCloseTo(T, 10);
  });

  test('marginal mean of each coordinate ≈ T/k', async () => {
    const rng = seededRNG(1234);
    const k = 4;
    const T = 1.0;
    const N = 20_000;
    const sums = new Array(k).fill(0);
    for (let i = 0; i < N; i++) {
      const x = sampleUniformSimplex(rng, k, T);
      for (let j = 0; j < k; j++) sums[j] += x[j];
    }
    const expected = T / k;
    // Variance of Dirichlet(1,…,1) marginal × T^2:
    //   Var(X_i) = (k-1) / (k^2 (k+1)) × T^2; SE = sqrt(Var/N).
    const variance = (k - 1) / (k * k * (k + 1)) * T * T;
    const se = Math.sqrt(variance / N);
    for (let j = 0; j < k; j++) {
      expect(Math.abs(sums[j] / N - expected)).toBeLessThan(4 * se);
    }
  });

  test('throws for invalid k or T', async () => {
    const rng = seededRNG(1);
    expect(() => sampleUniformSimplex(rng, 0, 1)).toThrow();
    expect(() => sampleUniformSimplex(rng, -1, 1)).toThrow();
    expect(() => sampleUniformSimplex(rng, 3, 0)).toThrow();
    expect(() => sampleUniformSimplex(rng, 3, -1)).toThrow();
    expect(() => sampleUniformSimplex(rng, 3, Infinity)).toThrow();
  });
});
