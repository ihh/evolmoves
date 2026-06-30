/**
 * Regression for the WASM local-envelope `bandwidth: u32` bug.
 *
 * The production WASM local Forward (`smide_forward_local_wasm`) was handed the band width
 * `K` directly; `K = Infinity` (the "full band" convention used everywhere else) is coerced
 * to `ToInt32(Infinity) = 0` at the JS→wasm boundary, collapsing the in-box band to the guide
 * DIAGONAL.  A pure-diagonal (m=x) alignment survived, but any alignment needing an indel
 * BETWEEN the pins (m≠x) was forbidden ⇒ `getLogForward = −∞` ⇒ `NoTracebackPathError`.  This
 * silently killed ~87% of alignNode-pinned realign proposals (TKF-DP S-1).
 *
 * The TS reference Forward (`SmideForwardMatrix` over `MakeEnvelope`) treats `Infinity` as a
 * full band correctly, so it is the oracle here.  The 3-tier parity suite never exercised a
 * LOCAL envelope with `K=Infinity` AND m≠x lengths — this closes that gap.
 */
import { makeSmideForward, wasmAvailable } from '../wasm/smide-wasm';
import { SmideForwardMatrix } from '../smide';
import { MakeEnvelope } from '../history';
import { PairwiseAlignment } from '../pairalign';
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const params: TKF92Params = { sub: reversibleBin([0.55, 0.45], 1.3), indel: { lambda: 0.35, mu: 0.40, r: 0.5 } };
const hmm = new TKF92JointPairHMM(params, 0.3);

// Soft per-position log profiles over the 2-letter alphabet (no -Inf, so the odds-emission
// is well-defined regardless of envelope).
const soft = (c: string) => c === '0' ? [Math.log(0.9), Math.log(0.1)] : [Math.log(0.1), Math.log(0.9)];

describe('WASM local-envelope Forward parity (K=Infinity, m≠x)', () => {
  // m has 4 residues, x has 6: an in-box indel (two inserts) is REQUIRED between the pins.
  const seqm = '0110'.split('').map(soft);
  const seqx = '011110'.split('').map(soft);
  const Lm = seqm.length, Lx = seqx.length;
  // Guide: m0~x0 m1~x1 m2~x2 m3~x5  (x3,x4 inserted) — the realign's competing register.
  const guide = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 5]], Lm, Lx);
  // Local envelope flanked by match pins at the run's ends (the TKF-DP pinned-realign box).
  const box: [[number, number], [number, number]] = [[1, 1], [Lm, Lx]];

  test('production (WASM) local Forward matches the TS reference and is finite', () => {
    const ref = new SmideForwardMatrix(hmm, seqm, seqx, MakeEnvelope(Lm, Lx, hmm, guide, Infinity, box)).getLogForward();
    const prod = makeSmideForward(hmm, seqm, seqx, guide, Infinity, box).getLogForward();
    // The TS oracle finds the path (a valid in-box indel alignment exists).
    expect(Number.isFinite(ref)).toBe(true);
    // The production path (WASM when available) must agree — NOT collapse to −∞.
    expect(Number.isFinite(prod)).toBe(true);
    expect(prod).toBeCloseTo(ref, 6);
  });

  test('a finite full-width band already matched the reference (band collapse was the only fault)', () => {
    const ref = new SmideForwardMatrix(hmm, seqm, seqx, MakeEnvelope(Lm, Lx, hmm, guide, Infinity, box)).getLogForward();
    // K >= box size is a full band; this path never marshalled Infinity, so it was always correct.
    const prodFiniteK = makeSmideForward(hmm, seqm, seqx, guide, Lm + Lx, box).getLogForward();
    expect(prodFiniteK).toBeCloseTo(ref, 6);
  });

  test('m=x (pure diagonal) was unaffected — sanity that the trigger is the in-box indel', () => {
    const sm = '0110'.split('').map(soft), sx = '0110'.split('').map(soft);
    const g = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 4);
    const b: [[number, number], [number, number]] = [[1, 1], [4, 4]];
    const ref = new SmideForwardMatrix(hmm, sm, sx, MakeEnvelope(4, 4, hmm, g, Infinity, b)).getLogForward();
    const prod = makeSmideForward(hmm, sm, sx, g, Infinity, b).getLogForward();
    expect(prod).toBeCloseTo(ref, 6);
  });

  test('wasm availability (diagnostic — the bug only manifests with WASM)', () => {
    // Not an assertion on the value; records whether this run exercised the WASM kernel.
    expect(typeof wasmAvailable()).toBe('boolean');
  });
});
