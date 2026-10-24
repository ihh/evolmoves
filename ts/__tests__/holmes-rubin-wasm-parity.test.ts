/**
 * #171 — TS≡WASM parity for the Holmes-Rubin E-step.
 *
 * The Rust f64 port (`rust/src/kernels/holmes_rubin.rs`, exposed via
 * `holmesRubinEStepAuto`) must reproduce the TS reference
 * (`holmesRubinEStep`) to f64 round-off on every output — logL, dwell times
 * `Ti`, root occupancy, and the expected-count matrix `Nij` — across both a
 * full (no-gap) alignment and a GAPPY one that exercises the partial-order
 * induced-subtree path (present nodes a proper subtree, induced root ≠ chain
 * root).  Parity is checked relative, ~1e-9 (the two tiers use different
 * eigendecompositions — math.js vs nalgebra — but the E-step is sign/order
 * invariant in the eigenbasis, so they agree to round-off).
 *
 * Skips its assertions gracefully when the WASM artifact is absent (fresh
 * checkout / `rust/pkg` gitignored): `holmesRubinEStepAuto` then returns the TS
 * result and parity is trivial.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { holmesRubinEStep } from '../substmodels/holmes-rubin';
import { holmesRubinEStepAuto, holmesRubinWasmAvailable } from '../wasm/holmes-rubin-wasm';

describe('Holmes-Rubin E-step TS≡WASM parity', () => {
  const dna: Alphabet = ['A', 'C', 'G', 'T'];
  const A = 4;
  const pi = [0.15, 0.30, 0.35, 0.20];
  const rho = [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]];
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  const newick = '((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;';

  const buildHistory = (rows: Record<string, string>) => {
    const L = rows.A.length;
    return parseTreeAndMSA(newick,
      new Map([['A', rows.A], ['B', rows.B], ['C', rows.C], ['D', rows.D],
      ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)]] as any),
      dna, '-').history;
  };

  const maxRel = (a: number[], b: number[]) => {
    let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]) / (1 + Math.abs(b[i]))); return m;
  };

  const checkParity = (label: string, rows: Record<string, string>) => {
    const history = buildHistory(rows);
    const ts = holmesRubinEStep(history, Q);
    const wasm = holmesRubinEStepAuto(history, Q);
    const tol = 1e-9;
    // logL (absolute, since it's a single moderate-magnitude scalar)
    expect(Math.abs(wasm.logL - ts.logL)).toBeLessThan(1e-7);
    // Ti, rootOcc (relative)
    expect(maxRel(wasm.Ti, ts.Ti)).toBeLessThan(tol);
    expect(maxRel(wasm.rootOcc, ts.rootOcc)).toBeLessThan(tol);
    // Nij (relative, flattened)
    expect(maxRel(wasm.Nij.flat(), ts.Nij.flat())).toBeLessThan(tol);
    if (process.env.HR_PARITY_DEBUG) {
      // eslint-disable-next-line no-console
      console.log(`${label}: |ΔlogL|=${Math.abs(wasm.logL - ts.logL).toExponential(2)} relTi=${maxRel(wasm.Ti, ts.Ti).toExponential(2)} relNij=${maxRel(wasm.Nij.flat(), ts.Nij.flat()).toExponential(2)} wasm=${holmesRubinWasmAvailable()}`);
    }
  };

  test('reports whether the WASM artifact is loaded', () => {
    // Not a hard failure (fresh checkouts lack rust/pkg); just surfaces the tier.
    // eslint-disable-next-line no-console
    console.log(`HR-WASM available: ${holmesRubinWasmAvailable()}`);
    expect(typeof holmesRubinWasmAvailable()).toBe('boolean');
  });

  test('parity on a full (no-gap) alignment', () => {
    checkParity('full', {
      A: 'ACGTACGTACGTACGTACGTACGT',
      B: 'ACGTACGTACGTACGAACGTACGT',
      C: 'ACGTTCGTACGTACGTACCTACGT',
      D: 'ACGTACGAACGTACGTACGTAGGT',
    });
  });

  test('parity on a gappy alignment (partial-order induced subtrees)', () => {
    // '-' gaps drop leaves from columns → induced subtrees with induced roots
    // that are not the chain root; some columns lose a whole cherry.
    checkParity('gappy', {
      A: 'ACGT--GTACGTAC-TACGTACGT',
      B: 'AC-TACG--CGTACGAACG--CGT',
      C: 'ACGTTCGTAC--ACGTACCT--GT',
      D: '-CGTACGAACGT--GTAC-TAGGT',
    });
  });
});
