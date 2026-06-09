/**
 * SmideForwardBandCompact (band-compact, analytic-delete Forward) vs the
 * materialize-everything SmideForwardMatrix oracle.  Validates that the
 * optimized form computes the IDENTICAL F(i,j,k) at every cell (band cells
 * from storage, trailing-delete staircase cells from the closed-form
 * geometric continuation) and the identical ForwardLikelihood.
 *
 * Guides include deletions/insertions so the band SHIFTS row-to-row,
 * exercising the analytic overhang bridge [xend(y), xend(y+1)) — the whole
 * point of the optimization.
 */
import { SmideForwardMatrix, SmideForwardBandCompact, SmideStateIndex } from '../smide';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { FullEnvelope } from '../envelope';
import { LogProfile } from '../felsenstein';
import { seededRNG } from '../rng';

const STATES = [SmideStateIndex.SmideStateM, SmideStateIndex.SmideStateI, SmideStateIndex.SmideStateD];

function makeParams(A: number): TKF92Params {
  const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
  const mapping = createDummyAlphabetMapping(alphabet);
  const rate = new DenseRateMatrix(mapping);
  for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
  rate.setNegativeDiagonal();
  return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
  return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}
function softPSWM(symbols: number[], A: number, sd: number): LogProfile {
  let s = sd >>> 0;
  return symbols.map((dom) => {
    const probs = new Array<number>(A); let tot = 0;
    for (let k = 0; k < A; k++) { s = (s * 1103515245 + 12345) & 0x7fffffff; const w = (k === dom ? 4 : 0) + 0.05 + (s % 1000) / 1000; probs[k] = w; tot += w; }
    return probs.map((w) => Math.log(w / tot));
  });
}
// A guide with random match/insert/delete steps, so the band shifts (exercises overhang).
function indelGuide(Lx: number, Ly: number, seed: number): PairwiseAlignment {
  const rng = seededRNG(seed);
  const pairs: [number, number][] = [];
  let i = 0, j = 0;
  while (i < Lx && j < Ly) {
    const r = rng();
    if (r < 0.7) { pairs.push([i, j]); i++; j++; }       // match
    else if (r < 0.85) { i++; }                          // delete (x advances)
    else { j++; }                                        // insert (y advances)
  }
  return new PairwiseAlignment(pairs, Lx, Ly);
}

function compare(label: string, oracle: SmideForwardMatrix, bc: SmideForwardBandCompact, Lx: number, Ly: number) {
  let maxAbs = 0, nBad = 0, firstMsg = '';
  for (let i = 0; i <= Lx; i++) {
    for (let j = 0; j <= Ly; j++) {
      for (const s of STATES) {
        const a = oracle.getLogF(i, j, s), b = bc.getLogF(i, j, s);
        const af = Number.isFinite(a), bf = Number.isFinite(b);
        if (af !== bf) { nBad++; if (!firstMsg) firstMsg = `finiteness@(${i},${j},${s}) oracle=${a} bc=${b}`; continue; }
        if (af && bf) { const d = Math.abs(a - b); if (d > maxAbs) maxAbs = d; if (d > 1e-7) { nBad++; if (!firstMsg) firstMsg = `val@(${i},${j},${s}) oracle=${a} bc=${b} d=${d}`; } }
      }
    }
  }
  const lzO = oracle.getLogForward(), lzB = bc.getLogForward();
  const lzD = Math.abs(lzO - lzB);
  expect(nBad).toBe(0);
  expect(lzD).toBeLessThan(1e-7);
  // eslint-disable-next-line no-console
  if (process.env.BC_VERBOSE) console.log(`${label}: maxAbsCell=${maxAbs.toExponential(2)} logZ d=${lzD.toExponential(2)} (oracle=${lzO.toFixed(6)})`);
  void firstMsg;
}

describe('SmideForwardBandCompact matches SmideForwardMatrix oracle', () => {
  const cases: Array<[string, number, number, number, number, boolean]> = [
    // [label, A, Lx, Ly, K, soft]
    ['DNA banded 40x38 K=4', 4, 40, 38, 4, false],
    ['DNA banded 40x38 K=8', 4, 40, 38, 8, false],
    ['DNA banded 50x40 K=6 soft', 4, 50, 40, 6, true],
    ['DNA banded 30x44 K=5', 4, 30, 44, 5, false],
    ['PRO banded 60x55 K=10', 20, 60, 55, 10, false],
    ['PRO banded 80x60 K=12 soft', 20, 80, 60, 12, true],
    ['DNA banded 25x25 K=3 (narrow)', 4, 25, 25, 3, false],
  ];
  test.each(cases)('%s', (label, A, Lx, Ly, K, soft) => {
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
    const xs: number[] = [], ys: number[] = [];
    const rng = seededRNG(label.length * 7 + Lx + Ly + K);
    for (let i = 0; i < Lx; i++) xs.push(Math.floor(rng() * A));
    for (let j = 0; j < Ly; j++) ys.push(Math.floor(rng() * A));
    const x = soft ? softPSWM(xs, A, 7) : deltaPSWM(xs, A);
    const y = soft ? softPSWM(ys, A, 13) : deltaPSWM(ys, A);
    const guide = indelGuide(Lx, Ly, 999 + K);
    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
    expect(env.coordBounds).toBeDefined();
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const bc = new SmideForwardBandCompact(hmm, x, y, env);
    compare(label, oracle, bc, Lx, Ly);
  });

  test('full envelope (no staircase savings, must still match)', async () => {
    const A = 4, Lx = 20, Ly = 18;
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    const rng = seededRNG(4242);
    const xs = Array.from({ length: Lx }, () => Math.floor(rng() * A));
    const ys = Array.from({ length: Ly }, () => Math.floor(rng() * A));
    const x = deltaPSWM(xs, A), y = deltaPSWM(ys, A);
    const env = FullEnvelope(Lx, Ly, hmm.getNumStates());
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const bc = new SmideForwardBandCompact(hmm, x, y, env);
    compare('full', oracle, bc, Lx, Ly);
  });

  test('traceback matches oracle (identical path + logProb under same RNG)', async () => {
    const A = 4, Lx = 50, Ly = 46, K = 6;
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
    const rng0 = seededRNG(123);
    const xs = Array.from({ length: Lx }, () => Math.floor(rng0() * A));
    const ys = Array.from({ length: Ly }, () => Math.floor(rng0() * A));
    const x = deltaPSWM(xs, A), y = deltaPSWM(ys, A);
    const guide = indelGuide(Lx, Ly, 321);
    const env = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
    const oracle = new SmideForwardMatrix(hmm, x, y, env);
    const bc = new SmideForwardBandCompact(hmm, x, y, env);
    // Same seeded RNG stream + cell-equal getLogF ⇒ identical sampled path.
    for (const seed of [1, 7, 42, 100, 2024]) {
      const o = oracle.traceback(seededRNG(seed));
      const b = bc.traceback(seededRNG(seed));
      expect(b.path).toEqual(o.path);
      expect(Math.abs(b.logProb - o.logProb)).toBeLessThan(1e-9);
    }
  });

  test('degenerate Ly=0 (all-delete) and Lx=0 (all-insert)', async () => {
    const A = 4;
    const hmm = new TKF92JointPairHMM(makeParams(A), 0.3);
    for (const [Lx, Ly] of [[7, 0], [0, 6], [0, 0]] as Array<[number, number]>) {
      const x = deltaPSWM(Array.from({ length: Lx }, (_, i) => i % A), A);
      const y = deltaPSWM(Array.from({ length: Ly }, (_, j) => j % A), A);
      const guide = new PairwiseAlignment([], Lx, Ly);
      const env = MakeEnvelope(Lx, Ly, hmm, guide, 4, null);
      const oracle = new SmideForwardMatrix(hmm, x, y, env);
      const bc = new SmideForwardBandCompact(hmm, x, y, env);
      compare(`Lx=${Lx} Ly=${Ly}`, oracle, bc, Lx, Ly);
    }
  });
});
