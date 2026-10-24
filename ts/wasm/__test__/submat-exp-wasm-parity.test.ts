/**
 * TS ↔ WASM parity + determinism for the reversible matrix exponential
 * `exp(Q·t)` — the keystone of the "WASM everywhere" bit-identical-ledger
 * program (`doc/plans/wasm-everywhere.md`, milestone M1, VALIDATION stage).
 *
 * The TS `DenseRateMatrix.exp` uses a mathjs symmetric eigendecomposition
 * (`math.eigs`, cross-engine NON-deterministic iterative QR) + `Math.exp`
 * (nondeterministic libm).  The Rust kernel (`rust/src/numerics/matexp.rs`
 * `ReversibleExp`, via `dense_reversible_exp_wasm`) does the SAME reversible-eig
 * scheme in pure Rust, which IS deterministic across wasm runtimes.
 *
 * This test proves the Rust exp is:
 *  - CORRECT — matches the mathjs path to `< 1e-9` (both are exact `exp(Q·t)`;
 *    different eigensolvers ⇒ ~1e-12 agreement, NOT bit-identical);
 *  - a valid stochastic matrix — each row of `P(t)` sums to `1 ± 1e-9`;
 *  - stationary-consistent — `π·P(t) ≈ π` (± 1e-9);
 *  - DETERMINISTIC — two `expAt(t)` calls (and two freshly-built objects)
 *    return BIT-identical arrays (exact `Object.is` per element).
 *
 * It does NOT wire the Rust exp into `DenseRateMatrix` (a later stage does that,
 * re-baselining goldens) — it only exercises the newly-exposed capability.
 * Skips if the WASM artifact is absent (fresh checkout without
 * `npm run build:wasm`).
 */
import * as fs from 'fs';
import * as path from 'path';
import { DenseRateMatrix, denseRateMatrixFromJSON } from '../../submat';
import { createDummyAlphabetMapping, Alphabet } from '../../sequence';
import { seededRNG } from '../../rng';
import { reversibleExpWasm, submatWasmAvailable } from '../submat-wasm';

const TIMES = [0.01, 0.1, 0.5, 1.0, 3.0];

/** Build a GTR-style rate matrix reversible w.r.t. `pi`:
 *  `Q[i][j] = exch[i][j] · π[j]` for `i ≠ j` (`exch` symmetric ⇒ detailed
 *  balance `π_i Q_ij = π_j Q_ji`), then row-sum-to-zero diagonal. */
function reversibleQ(alphabet: Alphabet, pi: number[], exch: number[][]): DenseRateMatrix {
  const A = pi.length;
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
  for (let i = 0; i < A; i++) {
    for (let j = 0; j < A; j++) if (i !== j) Q.setRate(i, j, exch[i][j] * pi[j]);
  }
  Q.setNegativeDiagonal();
  return Q;
}

/** math.Matrix → number[][]. */
function toRows(m: { toArray(): unknown }): number[][] {
  return m.toArray() as number[][];
}

function maxAbsDiff(a: number[][], b: number[][]): number {
  let d = 0;
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < a[i].length; j++) d = Math.max(d, Math.abs(a[i][j] - b[i][j]));
  }
  return d;
}

// ---- Fixtures --------------------------------------------------------------

// (a) reversible DNA GTR-like 4×4.
const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const dnaPi = [0.15, 0.30, 0.25, 0.30];
const dnaExch = [
  [0.0, 0.7, 1.3, 0.4],
  [0.7, 0.0, 0.5, 1.1],
  [1.3, 0.5, 0.0, 0.9],
  [0.4, 1.1, 0.9, 0.0],
];
const dnaQ = reversibleQ(DNA, dnaPi, dnaExch);

// (b) protein LG 20×20 (reversible w.r.t. its rootprob).
const lgJson = JSON.parse(fs.readFileSync(
  path.join(__dirname, '..', '..', '__tests__', '__data__', 'lg.json'), 'utf8'));
const lgQ = denseRateMatrixFromJSON(lgJson);

// (c) small random reversible 5×5 (seeded ⇒ deterministic fixture).
function randomReversibleQ(): DenseRateMatrix {
  const rng = seededRNG(20260706);
  const A = 5;
  const alphabet: Alphabet = ['0', '1', '2', '3', '4'];
  const rawPi = Array.from({ length: A }, () => 0.2 + rng());
  const sumPi = rawPi.reduce((s, x) => s + x, 0);
  const pi = rawPi.map((x) => x / sumPi);
  const exch = Array.from({ length: A }, () => new Array<number>(A).fill(0));
  for (let i = 0; i < A; i++) {
    for (let j = i + 1; j < A; j++) {
      const s = 0.1 + rng();  // strictly positive ⇒ irreducible
      exch[i][j] = s;
      exch[j][i] = s;
    }
  }
  return reversibleQ(alphabet, pi, exch);
}
const randQ = randomReversibleQ();

const fixtures: Array<{ name: string; Q: DenseRateMatrix }> = [
  { name: 'DNA GTR-like 4×4', Q: dnaQ },
  { name: 'protein LG 20×20', Q: lgQ },
  { name: 'random reversible 5×5', Q: randQ },
];

const maybe = submatWasmAvailable() ? describe : describe.skip;

maybe('reversible exp(Q·t): Rust/WASM ≡ mathjs (parity + determinism)', () => {
  for (const { name, Q } of fixtures) {
    const n = Q.getSize();
    const pi = Q.getEqmProbs();
    const matrix = toRows(Q.getMatrix());

    describe(name, () => {
      test('constructs a WASM reversible-exp object', () => {
        expect(reversibleExpWasm(matrix, pi)).not.toBeNull();
      });

      for (const t of TIMES) {
        test(`t=${t}: parity < 1e-9, rows sum to 1, πP≈π`, () => {
          const wasm = reversibleExpWasm(matrix, pi);
          expect(wasm).not.toBeNull();
          const P = (wasm as NonNullable<typeof wasm>).expAt(t);
          const ref = toRows(Q.exp(t));

          // Parity vs the mathjs eigendecomposition path.
          const diff = maxAbsDiff(P, ref);
          expect(diff).toBeLessThan(1e-9);

          // Row sums = 1.
          for (let i = 0; i < n; i++) {
            const rowSum = P[i].reduce((s, x) => s + x, 0);
            expect(Math.abs(rowSum - 1)).toBeLessThan(1e-9);
          }

          // Stationarity: (πP)_j = π_j.
          for (let j = 0; j < n; j++) {
            let acc = 0;
            for (let i = 0; i < n; i++) acc += pi[i] * P[i][j];
            expect(Math.abs(acc - pi[j])).toBeLessThan(1e-9);
          }
        });
      }

      test('determinism: repeated calls + fresh objects are BIT-identical', () => {
        const objA = reversibleExpWasm(matrix, pi);
        const objB = reversibleExpWasm(matrix, pi);
        expect(objA).not.toBeNull();
        expect(objB).not.toBeNull();
        for (const t of TIMES) {
          const p1 = (objA as NonNullable<typeof objA>).expAt(t);
          const p2 = (objA as NonNullable<typeof objA>).expAt(t);   // same object, twice
          const p3 = (objB as NonNullable<typeof objB>).expAt(t);   // freshly-built object
          for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
              expect(Object.is(p1[i][j], p2[i][j])).toBe(true);
              expect(Object.is(p1[i][j], p3[i][j])).toBe(true);
            }
          }
        }
      });
    });
  }

  test('non-positive π ⇒ null (mathjs-fallback guard)', () => {
    // A π with a zero entry has D^{±½} undefined ⇒ the Rust constructor returns
    // undefined ⇒ the wrapper returns null (mirrors DenseRateMatrix.ensureEig).
    expect(reversibleExpWasm(toRows(dnaQ.getMatrix()), [0.25, 0.25, 0.5, 0.0])).toBeNull();
  });
});
