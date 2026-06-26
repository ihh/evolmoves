/** Confirm the cap-2 repair-proposal direction BEFORE editing:
 *
 *  Spec (`\secref{tkfdp-column-changing}`): Q_rep = the CRP predictive conditional, and
 *  by the CRP chain rule  P_DP(C') / P_DP(C'_{\W}) = Q_rep(C'_W | C'_{\W})  EXACTLY —
 *  so the prior cancels with NO normaliser.  Cap-2 is at the sampler level: a draw that
 *  exits cap-2 is DECLINED (move rejects), not resampled.
 *
 *  The current `sampleCRPCap2Conditional` RETRIES until cap-2 → it realises
 *  Q_pred / P(accept) (locally renormalised), which BREAKS the chain rule.
 *
 *  This script enumerates a small W-region (nW columns) seated onto a fixed outside
 *  with `nClosed` closed pairs (nOpen=0, the W-region-fix regime) and checks, for each
 *  cap-2 outcome:
 *    Q_pred (honest single-draw full-CRP predictive)  ==  P_DP(C')/P_DP(C'_{\W})   ?
 *    Q_retry (= Q_pred / Σ_cap2 Q_pred)               ==  P_DP(C')/P_DP(C'_{\W})   ?
 *  Q_pred should match (chain rule); Q_retry should NOT (off by 1/P(accept)).  */
import { logGamma } from '../substmodels/gamma';

const alpha = 0.6;

// Enumerate cap-2 seatings of nW W-columns given `nClosed` outside closed pairs
// (nOpen=0).  A W column may: open new (singleton), join a W singleton (→W-W pair),
// or join an outside closed pair (→size-3 ⇒ NON-cap-2, declined).  Return each cap-2
// outcome with its honest full-CRP predictive probability Q_pred (product of seating
// weights / live totals), plus the count of W-W pairs and W singletons (→ K_W).
function enumerate(nW: number, nClosed: number): { kW: number; qPred: number; label: string }[] {
  type Tbl = { sizes: number[]; q: number; pairs: number; singles: number; label: string[] };
  let states: Tbl[] = [{ sizes: Array(nClosed).fill(2), q: 1, pairs: 0, singles: 0, label: [] }];
  for (let i = 0; i < nW; i++) {
    const next: Tbl[] = [];
    for (const s of states) {
      const live = alpha + s.sizes.reduce((a, b) => a + b, 0);
      // new table
      next.push({ sizes: [...s.sizes, 1], q: s.q * (alpha / live), pairs: s.pairs, singles: s.singles + 1, label: [...s.label, `${i}:new`] });
      // join an existing size-1 table (a W singleton) → W-W pair
      for (let t = 0; t < s.sizes.length; t++) {
        if (s.sizes[t] !== 1) continue;
        const sizes = s.sizes.slice(); sizes[t] = 2;
        next.push({ sizes, q: s.q * (1 / live), pairs: s.pairs + 1, singles: s.singles - 1, label: [...s.label, `${i}:pair`] });
      }
      // join a size-2 table → size-3 ⇒ NON-cap-2 (declined): excluded from cap-2 outcomes.
    }
    states = next;
  }
  return states.map((s) => ({ kW: s.pairs + s.singles, qPred: s.q, label: s.label.join(',') }));
}

// P_DP(C')/P_DP(C'_{\W}) = α^{K_W} · Γ(α+M_out)/Γ(α+M'),  M_out = 2·nClosed, M' = M_out + nW.
function chainRuleRatio(kW: number, nW: number, nClosed: number): number {
  const mOut = 2 * nClosed, mPrime = mOut + nW;
  return Math.exp(kW * Math.log(alpha) + logGamma(alpha + mOut) - logGamma(alpha + mPrime));
}

for (const [nW, nClosed] of [[2, 1], [3, 0], [3, 1], [4, 1]] as [number, number][]) {
  const outs = enumerate(nW, nClosed);
  const pAccept = outs.reduce((a, o) => a + o.qPred, 0);
  let maxPredErr = 0, maxRetryErr = 0;
  for (const o of outs) {
    const cr = chainRuleRatio(o.kW, nW, nClosed);
    maxPredErr = Math.max(maxPredErr, Math.abs(o.qPred - cr));
    maxRetryErr = Math.max(maxRetryErr, Math.abs(o.qPred / pAccept - cr));
  }
  process.stderr.write(`nW=${nW} nClosed=${nClosed}: P(accept)=${pAccept.toFixed(4)} (1/P=${(1 / pAccept).toFixed(3)}, log=${Math.log(1 / pAccept).toFixed(3)})\n`);
  process.stderr.write(`   max|Q_pred  - chainRule| = ${maxPredErr.toExponential(2)}  ${maxPredErr < 1e-12 ? '(chain rule HOLDS — single-draw predictive is correct)' : '(MISMATCH)'}\n`);
  process.stderr.write(`   max|Q_retry - chainRule| = ${maxRetryErr.toExponential(2)}  ${maxRetryErr > 1e-6 ? '(retry BREAKS chain rule — the bug)' : '(ok)'}\n`);
}
