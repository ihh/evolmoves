/**
 * TS ↔ WASM parity for the pairwise Viterbi port.  Both tiers take the SAME
 * pre-built (χ, P, π), so the only cross-tier difference is f64 ln() rounding
 * in the emission tables — logJoint agrees at ~1e-9 and, for generic (tie-free)
 * params, the alignment is identical.  Covers the full-matrix and the
 * linear-space (Hirschberg) WASM kernels + the TS fallback.
 *
 * Skipped if `rust/pkg/evolmoves.js` is absent (fresh checkout pre-`build:wasm`).
 */
import * as fs from 'fs';
import * as path from 'path';
import { Real } from '../../mathutil';
import { mersenneTwisterRNG } from '../../rng';
import { buildPairHMMParams, PairHMMParams } from '../../fsa/pair_fb';
import { pairViterbi } from '../../fsa/viterbi_sl';

const WASM_PKG = path.resolve(__dirname, '../../../rust/pkg/evolmoves.js');
const maybeDescribe = fs.existsSync(WASM_PKG) ? describe : describe.skip;

function reversibleParams(tau: Real): PairHMMParams {
  const pi = [0.27, 0.21, 0.33, 0.19];
  const exch = [
    [0, 1.3, 0.7, 0.9], [1.3, 0, 1.1, 0.5], [0.7, 1.1, 0, 1.7], [0.9, 0.5, 1.7, 0],
  ];
  const A = 4;
  const Q: Real[][] = Array.from({ length: A }, () => Array<Real>(A).fill(0));
  for (let a = 0; a < A; a++) {
    let rs = 0;
    for (let b = 0; b < A; b++) if (a !== b) { Q[a][b] = exch[a][b] * pi[b]; rs += Q[a][b]; }
    Q[a][a] = -rs;
  }
  return buildPairHMMParams({ lambda: 0.03, mu: 0.034, r: 0.55, tau, Qsub: Q, pi });
}

function randSeq(rng: () => number, len: number): number[] {
  const s: number[] = []; for (let k = 0; k < len; k++) s.push(Math.floor(rng() * 4)); return s;
}
function colsEqual(a: { a?: number; b?: number }[], b: { a?: number; b?: number }[]): boolean {
  if (a.length !== b.length) return false;
  for (let k = 0; k < a.length; k++) if ((a[k].a ?? -1) !== (b[k].a ?? -1) || (a[k].b ?? -1) !== (b[k].b ?? -1)) return false;
  return true;
}

maybeDescribe('pairViterbiWasm == TS pairViterbi', () => {
  let pairViterbiWasm: typeof import('../fsa-wasm').pairViterbiWasm;
  let setForceTsFallbackFsa: typeof import('../fsa-wasm').setForceTsFallbackFsa;
  let fsaWasmAvailable: typeof import('../fsa-wasm').fsaWasmAvailable;

  beforeAll(async () => {
    const shim = await import('../fsa-wasm');
    pairViterbiWasm = shim.pairViterbiWasm;
    setForceTsFallbackFsa = shim.setForceTsFallbackFsa;
    fsaWasmAvailable = shim.fsaWasmAvailable;
  });

  it('loads the WASM module', () => {
    expect(fsaWasmAvailable()).toBe(true);
  });

  it('full-matrix WASM matches TS (logJoint + alignment)', () => {
    const params = reversibleParams(0.5);
    const cases: Array<[number[], number[]]> = [
      [[0, 1, 2], [0, 1, 2]],
      [[0, 1, 2, 3], [0, 2, 3]],
      [[3, 2, 1, 0, 3], [3, 2, 0, 3]],
      [[], [0, 1, 2]],
      [[0, 1, 2], []],
      [[1], [2, 3, 1]],
    ];
    for (const [X, Y] of cases) {
      const ref = pairViterbi(X, Y, params);
      const got = pairViterbiWasm(X, Y, params);
      expect(got.logJoint).toBeCloseTo(ref.logJoint, 9);
      expect(colsEqual(got.columns, ref.columns)).toBe(true);
    }
  });

  it('linear-space WASM matches TS across budgets + long sequences', () => {
    for (const [seed, tau, lx, ly] of [[7, 0.6, 47, 39], [11, 0.3, 220, 190], [23, 1.1, 300, 120]] as Array<[number, number, number, number]>) {
      const rng = mersenneTwisterRNG(seed);
      const params = reversibleParams(tau);
      const X = randSeq(rng, lx), Y = randSeq(rng, ly);
      const ref = pairViterbi(X, Y, params);
      for (const budgetCells of [undefined, Infinity, 64] as (number | undefined)[]) {
        const got = pairViterbiWasm(X, Y, params, { linearSpace: true, budgetCells });
        expect(got.logJoint).toBeCloseTo(ref.logJoint, 6);
        expect(colsEqual(got.columns, ref.columns)).toBe(true);
      }
    }
  });

  it('falls back to TS when WASM is force-disabled', () => {
    setForceTsFallbackFsa(true);
    try {
      const params = reversibleParams(0.7);
      const X = [0, 1, 2, 3, 0], Y = [0, 2, 3, 0];
      const ref = pairViterbi(X, Y, params);
      const got = pairViterbiWasm(X, Y, params);
      expect(got.logJoint).toBe(ref.logJoint);       // identical TS code path → exact
      expect(colsEqual(got.columns, ref.columns)).toBe(true);
    } finally {
      setForceTsFallbackFsa(false);
    }
  });
});
