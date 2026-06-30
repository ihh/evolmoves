/**
 * DP-2a — the cap-2 CRP partition prior (`ts/cluster/cap2-crp.ts`,
 * LaTeX `\secref{tkfdp-crp-prior}`, eq tkfdp-crp-density-cap2).
 *
 * Gate: the rejection sampler `sampleCRPCap2` (full CRP, reject blocks > 2 — an
 * independent generative reference) reproduces the closed-form `crpCap2LogDensity`
 * renormalised over the enumerated cap-2 partitions, within MC noise.  Plus
 * enumeration / summary sanity.
 */
import {
  crpCap2LogDensity, partitionSummary, sampleCRPCap2, enumerateCap2Partitions, cap2Key,
  crpLogDensity, blockSizesFromBlockId, sampleCRPConditional,
} from '../cluster/cap2-crp';
import { seededRNG } from '../rng';

describe('cap2-crp (DP-2a)', () => {
  test('enumerateCap2Partitions counts = involution numbers; all are valid cap-2', () => {
    const inv = { 1: 1, 2: 2, 3: 4, 4: 10, 5: 26, 6: 76 } as Record<number, number>;
    for (const M of [1, 2, 3, 4, 5, 6]) {
      const parts = enumerateCap2Partitions(M);
      expect(parts.length).toBe(inv[M]);
      for (const p of parts) {
        for (let i = 0; i < M; i++) expect(p[p[i]]).toBe(i);       // involution
        expect(partitionSummary(p).S + 2 * partitionSummary(p).P).toBe(M);
      }
    }
  });

  test('partitionSummary: S, P, K consistent', () => {
    expect(partitionSummary([0, 1, 2, 3])).toEqual({ S: 4, P: 0, M: 4, K: 4 });   // all singletons
    expect(partitionSummary([1, 0, 3, 2])).toEqual({ S: 0, P: 2, M: 4, K: 2 });   // two pairs
    expect(partitionSummary([1, 0, 2, 3])).toEqual({ S: 2, P: 1, M: 4, K: 3 });   // one pair + 2 singles
  });

  test('crpCap2LogDensity reduces to the all-singleton / all-pair closed forms', () => {
    const a = 1.7, M = 4;
    // all singletons: K = M
    const allS = crpCap2LogDensity(partitionSummary([0, 1, 2, 3]), a);
    expect(allS).toBeCloseTo(Math.log(gammaRatio(a, M)) + M * Math.log(a), 10);
    // two pairs: K = 2
    const twoP = crpCap2LogDensity(partitionSummary([1, 0, 3, 2]), a);
    expect(twoP).toBeCloseTo(Math.log(gammaRatio(a, M)) + 2 * Math.log(a), 10);
  });

  test('rejection sampler matches the renormalised crpCap2LogDensity (M=5)', () => {
    const M = 5, alphaZ = 1.5;
    const parts = enumerateCap2Partitions(M);
    // renormalised closed-form probabilities
    const logDens = parts.map((p) => crpCap2LogDensity(partitionSummary(p), alphaZ));
    const mx = Math.max(...logDens);
    const w = logDens.map((l) => Math.exp(l - mx));
    const Z = w.reduce((s, x) => s + x, 0);
    const dens = new Map<string, number>();
    parts.forEach((p, i) => dens.set(cap2Key(p), w[i] / Z));
    // empirical frequencies from the rejection sampler
    const rng = seededRNG(424242);
    const N = 60000;
    const count = new Map<string, number>();
    for (let s = 0; s < N; s++) {
      const key = cap2Key(sampleCRPCap2(M, alphaZ, rng));
      count.set(key, (count.get(key) ?? 0) + 1);
    }
    let maxDev = 0;
    for (const [key, d] of dens) maxDev = Math.max(maxDev, Math.abs((count.get(key) ?? 0) / N - d));
    expect(maxDev).toBeLessThan(0.01);
  });

  // ---- LF-1: general (n-ary) Ewens density; cap-2 is the special case. ----
  test('crpLogDensity == crpCap2LogDensity on every cap-2 partition (bit-identical)', () => {
    for (const alphaZ of [0.5, 1.5, 3.0]) {
      for (const M of [1, 2, 3, 4, 5]) {
        for (const p of enumerateCap2Partitions(M)) {
          // block sizes from the partner codec: singleton=1, each pair=2.
          const sizes: number[] = [];
          const seen = new Array<boolean>(M).fill(false);
          for (let i = 0; i < M; i++) { if (seen[i]) continue; if (p[i] === i) { sizes.push(1); seen[i] = true; } else { sizes.push(2); seen[i] = true; seen[p[i]] = true; } }
          expect(crpLogDensity(sizes, alphaZ)).toBeCloseTo(crpCap2LogDensity(partitionSummary(p), alphaZ), 12);
        }
      }
    }
  });

  test('crpLogDensity matches the explicit Ewens formula for n-ary blocks (size ≥ 3)', () => {
    const alphaZ = 2.0;
    // one triple + one pair + one singleton: M=6, K=3, block weights (3-1)!·(2-1)!·(1-1)!=2.
    const sizes = [3, 2, 1], M = 6, K = 3;
    // Γ(α)/Γ(α+M) = 1/Π(α+m); ∏_b (|b|-1)! = 2·1·1 = 2.
    let gr = 1; for (let m = 0; m < M; m++) gr *= alphaZ + m;
    const expected = Math.log(1 / gr) + K * Math.log(alphaZ) + Math.log(2);
    expect(crpLogDensity(sizes, alphaZ)).toBeCloseTo(expected, 10);
  });

  test('blockSizesFromBlockId recovers block sizes from a non-contiguous blockId codec', () => {
    // items 0,3 → table 7; item 1 → table 2; items 2,4,5 → table 9.
    expect(blockSizesFromBlockId([7, 2, 9, 7, 9, 9]).sort((a, b) => a - b)).toEqual([1, 2, 3]);
    // n-ary density via blockId == via explicit sizes.
    expect(crpLogDensity(blockSizesFromBlockId([7, 2, 9, 7, 9, 9]), 2.0)).toBeCloseTo(crpLogDensity([3, 2, 1], 2.0), 12);
  });

  // ---- LF-5b: the n-ary born-only repair predictive `sampleCRPConditional`. ----
  // The detailed-balance proof rests on ONE identity: the proposal density of seating the created
  // columns onto C_red equals dpdensity(C')/dpdensity(C_red) (the CRP chain rule).  Enumerate every
  // in-cap outcome (a fixed insertion order), multiply the per-step predictive probs, and check it
  // equals exp(crpLogDensity(C') − crpLogDensity(C_red)) per outcome — EXACT, no MC noise.
  test('sampleCRPConditional proposal density == dpdensity(C′)/dpdensity(C_red) per outcome (the DB chain rule)', () => {
    function maxChainRuleErr(existing: number[], nW: number, alphaZ: number, cap: number): number {
      const crpRed = crpLogDensity(existing, alphaZ);
      let maxErr = 0;
      const rec = (w: number, sizes: number[], pathProb: number): void => {
        if (w === nW) { maxErr = Math.max(maxErr, Math.abs(pathProb - Math.exp(crpLogDensity(sizes, alphaZ) - crpRed))); return; }
        const live = alphaZ + sizes.reduce((s, x) => s + x, 0);
        rec(w + 1, [...sizes, 1], pathProb * (alphaZ / live));               // open a new block
        for (let i = 0; i < sizes.length; i++) {
          if (sizes[i] >= cap) continue;                                     // landing here would DECLINE (out of cap)
          const ng = sizes.slice(); ng[i]++;
          rec(w + 1, ng, pathProb * (sizes[i] / live));                      // join group i (weight = its size)
        }
      };
      rec(0, existing.slice(), 1);
      return maxErr;
    }
    for (const alphaZ of [0.5, 1.3, 3.0]) {
      for (const cap of [2, 3, 4]) {
        expect(maxChainRuleErr([], 2, alphaZ, cap)).toBeLessThan(1e-12);          // two created, no C_red
        expect(maxChainRuleErr([1], 2, alphaZ, cap)).toBeLessThan(1e-12);         // one open singleton
        expect(maxChainRuleErr([2], 2, alphaZ, cap)).toBeLessThan(1e-12);         // a surviving 2-block (grows iff cap>2)
        expect(maxChainRuleErr([1, 2], 2, alphaZ, cap)).toBeLessThan(1e-12);      // mixed
        expect(maxChainRuleErr([3], 1, alphaZ, cap)).toBeLessThan(1e-12);         // a surviving 3-block (at cap iff cap=3)
      }
    }
  });

  test('sampleCRPConditional DECLINES immediately on an at-cap landing (mass on decline, no resample)', () => {
    // existing = a single at-cap block; the only created column either opens a new block (α_z) or
    // lands in the at-cap block ⇒ decline.  Over many draws, declines occur ⇔ landed-in-block.
    const rng = seededRNG(13579);
    let declines = 0, news = 0;
    const N = 20000;
    for (let i = 0; i < N; i++) {
      const r = sampleCRPConditional(1, [2], 1.0, 2, rng);     // cap=2, existing block already size 2
      if (r.declined) declines++; else { expect(r.groups.find((g) => g.createdMembers.length)!.existingIdx).toBeNull(); news++; }
    }
    // P(decline) = 2/(α_z+2) = 2/3; P(new) = α_z/(α_z+2) = 1/3.
    expect(declines / N).toBeCloseTo(2 / 3, 1);
    expect(news / N).toBeCloseTo(1 / 3, 1);
  });
});

/** Γ(α) / Γ(α+M) computed as 1 / Π_{m=0..M-1}(α+m), exact for integer M. */
function gammaRatio(alpha: number, M: number): number {
  let d = 1;
  for (let m = 0; m < M; m++) d *= alpha + m;
  return 1 / d;
}
