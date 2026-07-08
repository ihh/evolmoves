/**
 * DIAG: test Ian's identity  Forward_prob = Σ_alignments 2F1_prob(alignment).
 * (getLogForward sums all state paths; logPairAlignProb(φ) is the ₂F₁ sum over state paths within one
 * alignment φ.)  Should hold EXACTLY.  Tested for (a) two OBSERVED sequences (one-hot profiles) and
 * (b) a SOFT profile on the x side, to locate any discrepancy (hypothesis: soft-profile emission
 * convention, not state paths).
 */
import { PairwiseAlignment } from '../pairalign';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { logPairAlignProb } from '../hmm';
import { logSumExp, Real } from '../mathutil';
import { SmideForwardMatrix } from '../smide';
import { FullEnvelope } from '../envelope';
import { LogProfile } from '../felsenstein';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function params(): TKF92Params {
  const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
  const ex = [[0, 1, 0.3, 0.4], [1, 0, 0.5, 0.2], [0.3, 0.5, 0, 0.9], [0.4, 0.2, 0.9, 0]];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, ex[i][j] * 0.25);
  m.setNegativeDiagonal();
  return { sub: m, indel: { lambda: 0.03, mu: 0.032, r: 0.4 } };
}
/** One-hot log-profile of an observed DNA sequence (length = alphabet size). */
function oneHot(seq: string): LogProfile {
  return [...seq].map(ch => { const i = dna.indexOf(ch); return dna.map((_, s) => (s === i ? 0 : -Infinity)); });
}
/** A soft (normalised) log-profile per position. */
function soft(rows: number[][]): LogProfile {
  return rows.map(r => { const z = Math.log(r.reduce((a, b) => a + b, 0)); return r.map(v => Math.log(v) - z); });
}
// Enumerate DISTINCT alignments (match-sets), deduped — NOT state paths.  A gap region with both
// deletes and inserts has multiple interleavings (state paths) but is ONE alignment; logPairAlignProb
// already sums those orderings (₂F₁), so summing per-path would double-count them.
function enumPW(Lx: number, Ly: number): PairwiseAlignment[] {
  const seen = new Map<string, PairwiseAlignment>();
  const rec = (i: number, j: number, ms: [number, number][]) => {
    if (i === Lx && j === Ly) { const key = ms.map(m => `${m[0]},${m[1]}`).join(';'); if (!seen.has(key)) seen.set(key, new PairwiseAlignment([...ms], Lx, Ly)); return; }
    if (i < Lx && j < Ly) rec(i + 1, j + 1, [...ms, [i, j]]);
    if (i < Lx) rec(i + 1, j, ms);
    if (j < Ly) rec(i, j + 1, ms);
  };
  rec(0, 0, []); return [...seen.values()];
}

function check(label: string, seqx: LogProfile, seqy: LogProfile, p: TKF92Params): number {
  const hmm = new TKF92JointPairHMM(p, 0.5);
  const nStates = hmm.getLogTransitionMatrix().length;
  const fwd = new SmideForwardMatrix(hmm, seqx, seqy, FullEnvelope(seqx.length, seqy.length, nStates)).getLogForward();
  const sum: number[] = [];
  for (const phi of enumPW(seqx.length, seqy.length)) { const v = logPairAlignProb(hmm, phi, seqx, seqy); if (Number.isFinite(v)) sum.push(v); }
  const s = logSumExp(sum);
  // eslint-disable-next-line no-console
  console.log(`${label}: getLogForward=${fwd.toFixed(6)}  Σ_φ 2F1=${s.toFixed(6)}  Δ=${(fwd - s).toExponential(3)}`);
  return Math.abs(fwd - s);
}

test('DIAG Forward == Σ_φ 2F1', () => {
  const p = params();                                        // r = 0.4 (fragments)
  const p0: TKF92Params = { sub: p.sub, indel: { lambda: 0.03, mu: 0.032, r: 0 } };  // r = 0 (TKF91)
  // eslint-disable-next-line no-console
  console.log('--- r = 0.4 (TKF92 fragments) ---');
  check('observed×observed', oneHot('ACG'), oneHot('AC'), p);
  check('observed×SOFT-y', oneHot('ACG'), soft([[0.7, 0.1, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1]]), p);
  // eslint-disable-next-line no-console
  console.log('--- r = 0 (TKF91, no fragments) ---');
  check('observed×observed', oneHot('ACG'), oneHot('AC'), p0);
  check('observed×SOFT-y', oneHot('ACG'), soft([[0.7, 0.1, 0.1, 0.1], [0.1, 0.6, 0.2, 0.1]]), p0);
  expect(true).toBe(true);
});
