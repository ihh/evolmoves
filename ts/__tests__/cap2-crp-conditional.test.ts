/**
 * DP-6 repair sampler — `sampleCRPCap2Conditional` (`ts/cluster/cap2-crp.ts`,
 * LaTeX `\secref{tkfdp-column-changing}` repair proposal `\proposal_{rep}`).
 *
 * The repair proposal is the honest (un-renormalised) **full-CRP predictive** of seating
 * the W columns onto the outside, over ALL columns at once.  Cap-2 is enforced at the
 * SAMPLER level: a single draw that seats a W item into a size-2 block (→ size 3) is
 * OUTSIDE cap-2 support and is reported `declined` (the composite move rejects); it is NOT
 * resampled, and the size-2 columns are NOT dropped from the live-weight denominator.
 * Pairings are PRESENCE-AGNOSTIC — any two columns may pair (coupling is gated per branch
 * in the likelihood, not by the partition prior).
 *
 * The correctness property is the CRP chain rule P_DP(C') = P_DP(C'_{\W})·Q_rep, which
 * holds EXACTLY only for the un-renormalised predictive.  So the gate is on the
 * UN-renormalised draw frequencies (over ALL draws, decline included):
 *   - each cap-2 outcome's frequency  ≈  Q_pred = α^{K_W}·Γ(α+M_out)/Γ(α+M');
 *   - the decline frequency           ≈  1 − Σ Q_pred.
 * (M_out = nOpen + 2·nClosed, M' = M_out + nW, K_W = #W-singletons + #W–W-pairs; a W–open
 *  pair joins an existing block so leaves K_W unchanged.)  A whole-draw rejection-RESAMPLE
 * or a per-class factorisation would FAIL here (declines→0 / renormalised by 1/P(accept)).
 */
import { sampleCRPCap2Conditional } from '../cluster/cap2-crp';
import { logGamma } from '../substmodels/gamma';
import { seededRNG } from '../rng';

/** Enumerate every cap-2 completion of the W items given `nOpen` outside opens.  Combined
 *  ids: 0..nW-1 = W items, nW..nW+nOpen-1 = outside opens.  `kW` = #W-singletons + #W–W-pairs
 *  (a W–open pair joins an existing block, so it leaves K unchanged). */
function enumerate(nW: number, nOpen: number): { partner: number[]; kW: number }[] {
  const out: { partner: number[]; kW: number }[] = [];
  const partner = new Array<number>(nW).fill(-1);
  const openUsed = new Array<boolean>(nOpen).fill(false);
  const rec = (i: number, sing: number, wPairs: number): void => {
    if (i >= nW) { out.push({ partner: partner.slice(), kW: sing + wPairs }); return; }
    if (partner[i] !== -1) { rec(i + 1, sing, wPairs); return; }              // paired by an earlier item
    rec(i + 1, sing + 1, wPairs);                                             // (a) singleton
    for (let j = i + 1; j < nW; j++) if (partner[j] === -1) {                 // (b) W–W pair
      partner[i] = j; partner[j] = i; rec(i + 1, sing, wPairs + 1); partner[i] = -1; partner[j] = -1;
    }
    for (let k = 0; k < nOpen; k++) if (!openUsed[k]) {                       // (c) W–open pair
      partner[i] = nW + k; openUsed[k] = true; rec(i + 1, sing, wPairs); partner[i] = -1; openUsed[k] = false;
    }
  };
  rec(0, 0, 0);
  return out;
}

const keyOf = (partner: number[]): string => partner.join(',');
const DECLINE = 'DECLINE';

/** Un-renormalised full-CRP predictive over cap-2 W-completions (the chain-rule target),
 *  plus the decline probability (1 − Σ Q_pred). */
function predictive(nW: number, nOpen: number, nClosed: number, alphaZ: number): { probs: Map<string, number>; pDecline: number } {
  const mOut = nOpen + 2 * nClosed, mPrime = mOut + nW;
  const constFactor = Math.exp(logGamma(alphaZ + mOut) - logGamma(alphaZ + mPrime));
  const probs = new Map<string, number>();
  let pAcc = 0;
  for (const c of enumerate(nW, nOpen)) { const q = Math.pow(alphaZ, c.kW) * constFactor; probs.set(keyOf(c.partner), q); pAcc += q; }
  return { probs, pDecline: 1 - pAcc };
}

describe('sampleCRPCap2Conditional (DP-6 repair)', () => {
  test('valid cap-2 involution on every NON-declined draw', () => {
    const rng = seededRNG(11);
    const nW = 4, nOpen = 3, nClosed = 2;
    for (let t = 0; t < 5000; t++) {
      const { partner, declined } = sampleCRPCap2Conditional(nW, nOpen, nClosed, 1.0, rng);
      if (declined) continue;
      const openSeen = new Set<number>();
      for (let i = 0; i < nW; i++) {
        const p = partner[i];
        if (p === -1) continue;
        if (p < nW) { expect(partner[p]).toBe(i); }
        else { expect(p).toBeLessThan(nW + nOpen); expect(openSeen.has(p)).toBe(false); openSeen.add(p); }
      }
    }
  });

  test('UN-renormalised draw freqs match the full-CRP predictive + decline rate (the chain rule)', () => {
    for (const [nW, nOpen, nClosed, alphaZ] of [[3, 0, 1, 0.6], [4, 1, 1, 1.3], [3, 2, 0, 0.6]] as [number, number, number, number][]) {
      const { probs, pDecline } = predictive(nW, nOpen, nClosed, alphaZ);
      const rng = seededRNG(2026 + nW + nOpen + nClosed);
      const N = 150000;
      const count = new Map<string, number>();
      for (let t = 0; t < N; t++) {
        const { partner, declined } = sampleCRPCap2Conditional(nW, nOpen, nClosed, alphaZ, rng);
        const k = declined ? DECLINE : keyOf(partner);
        count.set(k, (count.get(k) ?? 0) + 1);
      }
      let maxDev = 0;
      for (const [k, p] of probs) maxDev = Math.max(maxDev, Math.abs((count.get(k) ?? 0) / N - p));
      const declineDev = Math.abs((count.get(DECLINE) ?? 0) / N - pDecline);
      if (nClosed > 0) expect(pDecline).toBeGreaterThan(0.02);
      expect(maxDev).toBeLessThan(0.01);
      expect(declineDev).toBeLessThan(0.01);
    }
  });

  test('α_z → ∞ forces all-singleton (no declines); α_z → 0 forces maximal pairing', () => {
    const rngBig = seededRNG(3);
    let allSingle = 0;
    for (let t = 0; t < 2000; t++) {
      const { partner, declined } = sampleCRPCap2Conditional(3, 2, 0, 1e6, rngBig);
      if (!declined && partner.every(p => p === -1)) allSingle++;
    }
    expect(allSingle / 2000).toBeGreaterThan(0.99);
    const rngSmall = seededRNG(4);
    let notMaximalPair = 0;
    for (let t = 0; t < 2000; t++) {
      const { partner, declined } = sampleCRPCap2Conditional(2, 0, 0, 1e-6, rngSmall);
      if (declined || partner.some(p => p === -1)) notMaximalPair++;
    }
    expect(notMaximalPair / 2000).toBeLessThan(0.01);
  });
});
