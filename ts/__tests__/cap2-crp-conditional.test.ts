/**
 * DP-6 repair sampler — `sampleCRPCap2Conditional` (`ts/cluster/cap2-crp.ts`,
 * LaTeX `\secref{tkfdp-column-changing}`).
 *
 * Gate: the conditional sampler reproduces the EXACT cap-2 CRP conditional
 * `q(C_W | C_{\W}) ∝ α_z^{K⁺}` enumerated and renormalised, within MC noise — the
 * property the column-changing move relies on for the spec's clean acceptance (the
 * CRP prior cancels because the repair proposal IS this q, via the chain rule
 * `P_CRP(C')/P_CRP(C'_{\W}) = q`).  We also pin that:
 *   - the target `q` is INDEPENDENT of the outside closed-pair count `nClosed`
 *     (only `K⁺` and `nOpen` enter), so the SAME `q` is recovered for nClosed ∈ {0,3}
 *     (nClosed only raises the rejection rate); and
 *   - every draw is a valid cap-2 involution (no item paired twice, opens used ≤ once).
 */
import { sampleCRPCap2Conditional } from '../cluster/cap2-crp';
import { seededRNG } from '../rng';

/** Enumerate every cap-2 completion of `nW` W-items given `nOpen` outside open
 *  singletons.  Combined ids: 0..nW-1 = W items, nW..nW+nOpen-1 = outside opens.
 *  Returns each completion's `partner` array (sampler convention) + its `K⁺`
 *  (= #W-singletons + #W–W-pairs; a W–open pair contributes 0). */
function enumerateConditional(nW: number, nOpen: number): { partner: number[]; kPlus: number }[] {
  const out: { partner: number[]; kPlus: number }[] = [];
  const partner = new Array<number>(nW).fill(-1);
  const openUsed = new Array<boolean>(nOpen).fill(false);
  const rec = (i: number, sing: number, wPairs: number): void => {
    if (i >= nW) { out.push({ partner: partner.slice(), kPlus: sing + wPairs }); return; }
    if (partner[i] !== -1) { rec(i + 1, sing, wPairs); return; }   // already paired by an earlier item
    rec(i + 1, sing + 1, wPairs);                                  // (a) i is a singleton
    for (let j = i + 1; j < nW; j++) if (partner[j] === -1) {      // (b) i pairs with a later W item
      partner[i] = j; partner[j] = i;
      rec(i + 1, sing, wPairs + 1);
      partner[i] = -1; partner[j] = -1;
    }
    for (let k = 0; k < nOpen; k++) if (!openUsed[k]) {            // (c) i pairs with an outside open
      partner[i] = nW + k; openUsed[k] = true;
      rec(i + 1, sing, wPairs);                                    // W–open pair: K⁺ unchanged
      partner[i] = -1; openUsed[k] = false;
    }
  };
  rec(0, 0, 0);
  return out;
}

const keyOf = (partner: number[]): string => partner.join(',');

function targetProbs(nW: number, nOpen: number, alphaZ: number): Map<string, number> {
  const comps = enumerateConditional(nW, nOpen);
  const logW = comps.map(c => c.kPlus * Math.log(alphaZ));
  const mx = Math.max(...logW);
  const w = logW.map(l => Math.exp(l - mx));
  const Z = w.reduce((a, b) => a + b, 0);
  const m = new Map<string, number>();
  comps.forEach((c, i) => m.set(keyOf(c.partner), w[i] / Z));
  return m;
}

describe('sampleCRPCap2Conditional (DP-6 repair)', () => {
  test('valid cap-2 involution on every draw', () => {
    const rng = seededRNG(11);
    const nW = 4, nOpen = 3, nClosed = 2;
    for (let t = 0; t < 5000; t++) {
      const { partner } = sampleCRPCap2Conditional(nW, nOpen, nClosed, 1.0, rng);
      const openSeen = new Set<number>();
      for (let i = 0; i < nW; i++) {
        const p = partner[i];
        if (p === -1) continue;
        if (p < nW) { expect(partner[p]).toBe(i); }                // W–W: symmetric
        else { expect(p).toBeLessThan(nW + nOpen); expect(openSeen.has(p)).toBe(false); openSeen.add(p); }
      }
    }
  });

  test('matches the enumerated q ∝ α_z^{K⁺} within MC noise', () => {
    const nW = 3, nOpen = 2, alphaZ = 1.3, N = 60000;
    const target = targetProbs(nW, nOpen, alphaZ);
    const rng = seededRNG(2026);
    const count = new Map<string, number>();
    for (let t = 0; t < N; t++) {
      const { partner } = sampleCRPCap2Conditional(nW, nOpen, /*nClosed*/ 0, alphaZ, rng);
      const k = keyOf(partner);
      count.set(k, (count.get(k) ?? 0) + 1);
    }
    // every sampled key is a valid completion; max deviation small.
    for (const k of count.keys()) expect(target.has(k)).toBe(true);
    let maxDev = 0;
    for (const [k, p] of target) maxDev = Math.max(maxDev, Math.abs((count.get(k) ?? 0) / N - p));
    expect(maxDev).toBeLessThan(0.01);
  });

  test('q is independent of nClosed (closed pairs only change the rejection rate)', () => {
    const nW = 4, nOpen = 2, alphaZ = 1.6, N = 60000;
    const target = targetProbs(nW, nOpen, alphaZ);
    for (const nClosed of [0, 3]) {
      const rng = seededRNG(7 + nClosed);
      const count = new Map<string, number>();
      for (let t = 0; t < N; t++) {
        const { partner } = sampleCRPCap2Conditional(nW, nOpen, nClosed, alphaZ, rng);
        const k = keyOf(partner);
        count.set(k, (count.get(k) ?? 0) + 1);
      }
      let maxDev = 0;
      for (const [k, p] of target) maxDev = Math.max(maxDev, Math.abs((count.get(k) ?? 0) / N - p));
      expect(maxDev).toBeLessThan(0.012);
    }
  });

  test('α_z → ∞ forces all-singleton; α_z → 0 forces maximal pairing', () => {
    // Large α_z: new-block weight dominates ⇒ every W item a singleton.
    const rngBig = seededRNG(3);
    let allSingle = 0;
    for (let t = 0; t < 2000; t++) {
      const { partner } = sampleCRPCap2Conditional(3, 2, 0, 1e6, rngBig);
      if (partner.every(p => p === -1)) allSingle++;
    }
    expect(allSingle / 2000).toBeGreaterThan(0.99);
    // Tiny α_z: pairing dominates ⇒ (almost) no singletons when partners are available.
    const rngSmall = seededRNG(4);
    let anySingleton = 0;
    for (let t = 0; t < 2000; t++) {
      const { partner } = sampleCRPCap2Conditional(2, 2, 0, 1e-6, rngSmall);
      if (partner.some(p => p === -1)) anySingleton++;
    }
    expect(anySingleton / 2000).toBeLessThan(0.01);
  });
});
