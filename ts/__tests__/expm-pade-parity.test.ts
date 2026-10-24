/**
 * Inc 19 (MASCO) foundation: the shared Padé-13 matrix exponential (ts/timetree/expm.ts) is
 * BIT-IDENTICAL to the Rust twin (rust/src/numerics/matexp_pade.rs, wasm export `expm_pade13_json`).
 *
 * This is the FIRST gate of the MASCO port — it catches the LU-pivot / accumulation-order / scaling
 * landmines EARLY (a dumped f64-hex cross-check), not only at full chain parity.  If this passes, the
 * MASCO structured-coalescent density (which propagates per-deme vectors through `exp(Gᵀ·dt)`) can be
 * bit-identical between the tiers; if it fails, no amount of density work will make the chain gate 0.
 */
import { getWasmModuleSync } from '../wasm/wasm-loader';
import { expmPade13, transposeDense, scaleMat, matVec } from '../timetree/expm';

const f64hex = (x: number): string => {
  const b = new DataView(new ArrayBuffer(8));
  b.setFloat64(0, x, false);
  return b.getBigUint64(0, false).toString(16).padStart(16, '0');
};
const matHex = (m: number[][]): string => m.map((r) => r.map(f64hex).join(',')).join(';');

describe('Inc 19 — shared Padé-13 expm bit-identical Rust↔TS', () => {
  const mod = getWasmModuleSync() as unknown as { expm_pade13_json?: (j: string) => string } | null;
  if (!mod || typeof mod.expm_pade13_json !== 'function') {
    test.skip('WASM expm_pade13_json unavailable — build with `npm run build:wasm`', () => {});
    return;
  }
  const rustExpm = (m: number[][]): number[][] => JSON.parse(mod.expm_pade13_json!(JSON.stringify(m)));

  // A spread of generators exercising: 1×1 (K=1 anchor), small/large 1-norm (scaling s=0 and s>0),
  // asymmetric off-diagonals, negative diagonals, and a non-reversible (column-stochastic) generator
  // transpose — the exact shape MASCO feeds (Gᵀ scaled by dt).
  const mkGenT = (off: number[][]): number[][] => {
    // off[k][l] = backward migration rate k→l (k≠l); build G (rows sum 0), then transpose for Gᵀ.
    const K = off.length;
    const G = Array.from({ length: K }, () => new Array<number>(K).fill(0));
    for (let k = 0; k < K; k++) { let row = 0; for (let l = 0; l < K; l++) if (l !== k) { G[k][l] = off[k][l]; row += off[k][l]; } G[k][k] = -row; }
    return transposeDense(G);
  };

  const fixtures: { name: string; m: number[][] }[] = [
    { name: 'K=1 zero (anchor)', m: [[0]] },
    { name: 'K=1 nonzero', m: [[-0.37]] },
    { name: 'K=2 symmetric small dt', m: scaleMat(mkGenT([[0, 0.1], [0.2, 0]]), 0.5) },
    { name: 'K=2 asymmetric large dt (s>0)', m: scaleMat(mkGenT([[0, 3.1], [0.7, 0]]), 5.0) },
    { name: 'K=3 asymmetric', m: scaleMat(mkGenT([[0, 0.3, 0.2], [0.1, 0, 0.7], [0.4, 0.1, 0]]), 1.7) },
    { name: 'K=3 large-norm forces scaling', m: scaleMat(mkGenT([[0, 2.0, 1.5], [1.1, 0, 0.9], [0.6, 2.3, 0]]), 4.0) },
    { name: 'K=4 dense', m: scaleMat(mkGenT([
      [0, 0.3, 0.1, 0.2], [0.4, 0, 0.2, 0.1], [0.15, 0.25, 0, 0.35], [0.2, 0.1, 0.3, 0],
    ]), 2.2) },
    // Non-generator arbitrary matrices (NOT column-stochastic): exercise the LU solve on a (V−U) that need
    // not be diagonally dominant — a small (0,0) with a large sub-diagonal is prone to a partial-pivot row
    // swap, whose branch the generator-transpose fixtures never hit.  Bit-identity must still hold.
    { name: 'K=2 arbitrary asymmetric (swap-prone)', m: [[0.05, 4.0], [3.5, 0.2]] },
    { name: 'K=3 arbitrary (mixed signs, large norm)', m: [[-2.0, 3.0, 1.0], [4.0, -1.0, 0.5], [0.2, 5.0, -3.0]] },
  ];

  for (const { name, m } of fixtures) {
    test(`${name}: TS expmPade13 == Rust expm_pade13 (f64 hex)`, () => {
      const ts = expmPade13(m);
      const rust = rustExpm(m);
      expect(matHex(ts)).toBe(matHex(rust));
    });
  }

  test('column mass is conserved for a generator transpose (sanity, TS)', () => {
    const m = scaleMat(mkGenT([[0, 0.3, 0.2], [0.1, 0, 0.7], [0.4, 0.1, 0]]), 1.7);
    const e = expmPade13(m);
    for (let j = 0; j < 3; j++) { let cs = 0; for (let i = 0; i < 3; i++) cs += e[i][j]; expect(cs).toBeCloseTo(1, 9); }
  });

  test('matVec matches naive product (TS)', () => {
    const m = [[1, 2], [3, 4]];
    expect(matVec(m, [5, 6])).toEqual([1 * 5 + 2 * 6, 3 * 5 + 4 * 6]);
  });
});
