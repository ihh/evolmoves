/** Verify the repair's per-PRESENCE-CLASS factorization breaks the CRP chain rule.
 *
 *  The repair seats the W columns from the full-CRP predictive conditional; the chain rule
 *  P_DP(C') = P_DP(C'_{\W}) · Q_rep needs the predictive over ALL columns (presence-agnostic
 *  CRP prior).  A cap-2 pair must be SAME-presence (cross-presence pPmarg is out of support),
 *  so a full-CRP draw that pairs cross-presence — like one that makes a size-3 — must DECLINE
 *  (the move rejects), NOT be dropped from the denominator.
 *
 *  Current code seats each presence class INDEPENDENTLY: when seating class-X W columns it
 *  drops the class-Y columns from the live weight.  That renormalises the proposal exactly
 *  like the old size-2 retry — locally, by an outside-config-dependent factor — and breaks DB.
 *
 *  Fixture: classes X and Y, each with some W columns + some outside open singletons.  Enumerate
 *  the same-presence cap-2 completions of W and compare, for each:
 *    Q_full  = full-CRP predictive over ALL W columns (cross-presence/size-2 join ⇒ decline)
 *    Q_perclass = product of independent per-class predictives (current code)
 *  against the chain-rule target  P_DP(C')/P_DP(C'_{\W}) = α^{K_W}·Γ(α+M_out)/Γ(α+M').
 *  Q_full should match; Q_perclass should NOT (when both classes are present). */
import { logGamma } from '../substmodels/gamma';

const alpha = 0.6;

// A W column is {pres}.  Outside = open singletons {pres} + nClosed size-2 blocks (presence
// irrelevant: joining any size-2 ⇒ size-3 ⇒ decline).  Enumerate cap-2 same-presence
// completions and their honest full-CRP predictive prob (single global seating).
interface Comp { pairs: [number, number][]; kW: number; q: number }
function enumerateFull(wPres: string[], openPres: string[], nClosed: number): Comp[] {
  const nW = wPres.length;
  const out: Comp[] = [];
  // state: tables = list of {size, pres, isW?} for size-1 tables we can join; we only need
  // size-1 tables (size-2 join ⇒ decline, counted via nClosed in the live weight).
  const rec = (i: number, singles: { idx: number; pres: string }[], opensLeft: string[], closedFormed: number, pairs: [number, number][], kW: number, q: number): void => {
    if (i >= nW) { out.push({ pairs: pairs.slice(), kW, q }); return; }
    const live = alpha + singles.length + opensLeft.length + 2 * (nClosed + closedFormed);
    // (a) new singleton table
    rec(i + 1, [...singles, { idx: i, pres: wPres[i] }], opensLeft, closedFormed, pairs, kW + 1, q * (alpha / live));
    // (b) join a W singleton (weight 1 each) — same presence ⇒ pair (kW: -1 net, the new col
    //     doesn't open a block); different presence ⇒ would be cross-presence ⇒ NOT enumerated
    //     (it is a decline, so it contributes to `live` but not to any cap-2 completion).
    for (let s = 0; s < singles.length; s++) {
      if (singles[s].pres !== wPres[i]) continue;                 // cross-presence join ⇒ decline (skip)
      const sing2 = singles.slice(); const j = sing2[s].idx; sing2.splice(s, 1);
      rec(i + 1, sing2, opensLeft, closedFormed + 1, [...pairs, [j, i]], kW, q * (1 / live));
    }
    // (c) join an outside open (weight 1 each) — same presence ⇒ W–open pair (kW unchanged,
    //     no new block); different presence ⇒ decline (skip).
    for (let o = 0; o < opensLeft.length; o++) {
      if (opensLeft[o] !== wPres[i]) continue;
      const opens2 = opensLeft.slice(); opens2.splice(o, 1);
      rec(i + 1, singles, opens2, closedFormed + 1, [...pairs, [-1 - o, i]], kW, q * (1 / live));
    }
  };
  rec(0, [], openPres.slice(), 0, [], 0, 1);
  return out;
}

// Current per-class product: seat each presence class independently (its own live weight,
// cross-presence columns dropped).  We just need Σ over its cap-2 completions = P(accept_class),
// and the joint accept = Π_class P(accept_class); the SHAPE matches α^{K_W} per class.
function perClassAccept(wPres: string[], openPres: string[], nClosed: number): number {
  const classes = new Set([...wPres, ...openPres]);
  let pAcc = 1;
  for (const c of classes) {
    const wc = wPres.filter(p => p === c).length;
    const oc = openPres.filter(p => p === c).length;
    // per-class enumerate (single presence ⇒ reuse enumerateFull with one class, nClosed=0:
    // a class's own closed pairs would matter but the bimodal regime has none in-W).
    const comps = enumerateFull(Array(wc).fill(c), Array(oc).fill(c), 0);
    pAcc *= comps.reduce((a, k) => a + k.q, 0);
  }
  return pAcc;
}

function chainRuleRatio(kW: number, nW: number, mOut: number): number {
  return Math.exp(kW * Math.log(alpha) + logGamma(alpha + mOut) - logGamma(alpha + mOut + nW));
}

const cases: { wPres: string[]; openPres: string[]; nClosed: number; label: string }[] = [
  { wPres: ['X'], openPres: ['Y'], nClosed: 0, label: 'W={X}, outside={Y open}  (the minimal cross-presence case)' },
  { wPres: ['X', 'X'], openPres: ['Y', 'Y'], nClosed: 0, label: 'W={X,X}, outside={Y,Y opens}  (bimodal-like)' },
  { wPres: ['X', 'X', 'Y', 'Y'], openPres: [], nClosed: 0, label: 'W={X,X,Y,Y}, no outside  (the ACTUAL bimodal regime: both classes in W)' },
  { wPres: ['X', 'Y'], openPres: [], nClosed: 0, label: 'W={X,Y} mixed, no outside' },
  { wPres: ['X'], openPres: ['X'], nClosed: 0, label: 'W={X}, outside={X open}  (same-presence outside open: W CAN pair it)' },
];
for (const c of cases) {
  const nW = c.wPres.length, mOut = c.openPres.length + 2 * c.nClosed;
  const comps = enumerateFull(c.wPres, c.openPres, c.nClosed);
  const pAccFull = comps.reduce((a, k) => a + k.q, 0);
  let maxFullErr = 0;
  for (const k of comps) maxFullErr = Math.max(maxFullErr, Math.abs(k.q - chainRuleRatio(k.kW, nW, mOut)));
  const pAccPerClass = perClassAccept(c.wPres, c.openPres, c.nClosed);
  process.stderr.write(`${c.label}\n`);
  process.stderr.write(`   full-CRP predictive: max|Q_full - chainRule| = ${maxFullErr.toExponential(2)}  ${maxFullErr < 1e-12 ? '(chain rule HOLDS)' : '(MISMATCH)'}\n`);
  process.stderr.write(`   P(accept): full=${pAccFull.toFixed(4)}  per-class=${pAccPerClass.toFixed(4)}  ratio=${(pAccPerClass / pAccFull).toFixed(3)} (log=${Math.log(pAccPerClass / pAccFull).toFixed(3)})  ${Math.abs(pAccPerClass - pAccFull) > 1e-6 ? '← per-class renormalises differently (the bug)' : '(same)'}\n\n`);
}
