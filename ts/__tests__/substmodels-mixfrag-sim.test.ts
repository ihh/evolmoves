/**
 * MixFrag v2-D — the forward-generative cherry simulator ({@link simulateMixFragCherry}),
 * the generative model the mixture-sampling SBC/DB tests draw from.
 *
 * Validated three ways:
 *  1. the empirical state-transition frequencies converge to the (normalised) MixFrag
 *     pair-HMM matrix it walks — the mechanical sampling is correct;
 *  2. the recorded M/I/D columns reconstruct a consistent pairwise alignment
 *     (#M+#D = lenX, #M+#I = lenY, the matched pairs are the M columns in order);
 *  3. a simulated cherry scores finitely under the MixFrag indel target, and a
 *     simulated F=2-[r,r] cherry's indel score equals the F=1(r) score of the same
 *     alignment (the MixFrag≡TKF92 reduction holds on simulated data).
 */
import { TKF92Params, ComputeTKFProbs } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { collectLikelihoodFactorOverrides } from '../priors';
import { mixfragPairTransLog, mixfragPairIndex, mixfragIndelTarget, MixFragMixture } from '../substmodels/mixfrag';
import { simulateMixFragCherry } from '../substmodels/mixfrag-sim';
import { seededRNG } from '../rng';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function mkParams(lambda: number, mu: number, r: number): TKF92Params {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), [0.25, 0.25, 0.25, 0.25]);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda, mu, r } };
}

/** exp + row-normalise (mirrors the simulator's internal rowStochastic). */
function rowStochastic(logT: number[][]): number[][] {
  return logT.map((row) => {
    let m = -Infinity; for (const x of row) if (x > m) m = x;
    if (!Number.isFinite(m)) return new Array(row.length).fill(0);
    const e = row.map((x) => (Number.isFinite(x) ? Math.exp(x - m) : 0));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / s);
  });
}

describe('simulateMixFragCherry', () => {
  const params = mkParams(0.03, 0.04, 0.5);       // κ = λ/μ = 0.75
  const t = 0.6;
  const mixture: MixFragMixture = { exts: [0.3, 0.7], weights: [0.4, 0.6] };

  test('empirical transition frequencies converge to the MixFrag pair-HMM matrix', () => {
    const P = rowStochastic(mixfragPairTransLog(ComputeTKFProbs(params, t, true), mixture));
    const n = P.length;
    const rng = seededRNG(12321);
    const count = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let s = 0; s < 6000; s++) {
      const { states } = simulateMixFragCherry(rng, params, mixture, t);
      for (let k = 0; k + 1 < states.length; k++) count[states[k]][states[k + 1]]++;
    }
    let maxDev = 0, checked = 0;
    for (let i = 0; i < n; i++) {
      const tot = count[i].reduce((a, b) => a + b, 0);
      if (tot < 400) continue;                    // only well-visited source states
      for (let j = 0; j < n; j++) { maxDev = Math.max(maxDev, Math.abs(count[i][j] / tot - P[i][j])); checked++; }
    }
    expect(checked).toBeGreaterThan(0);
    expect(maxDev).toBeLessThan(0.03);
  });

  test('M/I/D columns reconstruct a consistent pairwise alignment', () => {
    const rng = seededRNG(777);
    for (let s = 0; s < 200; s++) {
      const { history, lenX, lenY, cols } = simulateMixFragCherry(rng, params, mixture, t);
      const nM = cols.filter((c) => c === 'M').length;
      const nI = cols.filter((c) => c === 'I').length;
      const nD = cols.filter((c) => c === 'D').length;
      expect(nM + nD).toBe(lenX);
      expect(nM + nI).toBe(lenY);
      const align = history.pairwise.get(0, 1)!;
      expect(align.getPairs().length).toBe(nM);   // matched pairs = M columns
      expect(history.seqLen.get(0)).toBe(lenX);
      expect(history.seqLen.get(1)).toBe(lenY);
    }
  });

  test('a simulated cherry scores finitely; F=2-[r,r] indel score equals F=1(r) (reduce on simulated data)', async () => {
    const rng = seededRNG(909);
    const r = 0.5;
    const scoreF1 = collectLikelihoodFactorOverrides([mixfragIndelTarget({ mixture: { exts: [r], weights: [1] } })])!.get('indel-pairhmm')!;
    const scoreF2rr = collectLikelihoodFactorOverrides([mixfragIndelTarget({ mixture: { exts: [r, r], weights: [0.3, 0.7] } })])!.get('indel-pairhmm')!;
    for (let s = 0; s < 40; s++) {
      const { history } = simulateMixFragCherry(rng, mkParams(0.03, 0.04, r), { exts: [r, r], weights: [0.3, 0.7] }, t);
      const s1 = await scoreF1(history, mkParams(0.03, 0.04, r), new Map());
      const s2 = await scoreF2rr(history, mkParams(0.03, 0.04, r), new Map());
      expect(Number.isFinite(s1)).toBe(true);
      expect(s2).toBeCloseTo(s1, 8);
    }
  });
});
