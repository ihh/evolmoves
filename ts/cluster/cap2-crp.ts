/**
 * DP-2a — the cap-2 CRP partition prior of the TKF-DP model
 * (LaTeX `\secref{tkfdp-crp-prior}`).
 *
 * A column partition with M columns has S singletons and P pairs (S + 2P = M,
 * K = S + P blocks).  Under the standard CRP with concentration α_z (the prior is
 * the *full* CRP, NOT cap-2-truncated — only the move kernel restricts to cap-2),
 * the Ewens sampling formula reduces on any cap-2 partition (every (|C|-1)! = 1) to
 *
 *   P(C | α_z) = Γ(α_z) · α_z^{S+P} / Γ(α_z + M).      (\eqref{tkfdp-crp-density-cap2})
 *
 * The Γ(α_z + M) denominator is the FULL-CRP normaliser; it (and Γ(α_z)) are
 * constant given (M, α_z), so they cancel in every M-H ratio between cap-2
 * partitions, leaving only the α_z^{S+P} factor.  The chain therefore samples the
 * full-Ewens density restricted-and-renormalised over the reachable cap-2 set —
 * which a rejection sampler (draw a full CRP, reject any block of size ≥3)
 * reproduces exactly, giving an independent reference for {@link crpCap2LogDensity}.
 *
 * Partition representation here (the prior's own, NOT the term's coord-hash
 * StringMap): `partner: number[]` over items {0..M-1}, with `partner[i] = i` for a
 * singleton and `partner[i] = j`, `partner[j] = i` for the pair {i, j}.
 */
import { RandomNumberGenerator } from './../mathutil';
import { logGamma } from '../substmodels/gamma';

/** A cap-2 partition of {0..M-1}: `partner[i] = i` (singleton) or the pair partner. */
export type Cap2Partition = number[];

export interface PartitionSummary { S: number; P: number; M: number; K: number; }

/** Count singletons S, pairs P, blocks K = S+P of a cap-2 partition. */
export function partitionSummary(partner: Cap2Partition): PartitionSummary {
  const M = partner.length;
  let S = 0;
  for (let i = 0; i < M; i++) if (partner[i] === i) S++;
  const P = (M - S) / 2;
  return { S, P, M, K: S + P };
}

/** `log P(C | α_z) = log Γ(α_z) + (S+P) log α_z − log Γ(α_z + M)` (\eqref{tkfdp-crp-density-cap2}). */
export function crpCap2LogDensity(summary: PartitionSummary, alphaZ: number): number {
  return logGamma(alphaZ) + summary.K * Math.log(alphaZ) - logGamma(alphaZ + summary.M);
}

/** Sequential standard-CRP seating of M items → table id per item (blocks any size).
 *  Exported for the TKF-DP SBC truth-draw, which draws `(α_z, B)` JOINTLY from the
 *  full CRP + Gamma and rejects the whole replicate when B is not cap-2 — i.e. truth
 *  ~ (full model | cap-2), the cap-2-restricted chain's actual stationary (Model B:
 *  the model is the full projective CRP, cap-2 is a sampler approximation). */
export function sampleFullCRPBlocks(M: number, alphaZ: number, rng: RandomNumberGenerator): number[] {
  const blockId = new Array<number>(M);
  const sizes: number[] = [];
  for (let i = 0; i < M; i++) {
    let u = rng() * (alphaZ + i);
    let chosen = -1;
    for (let t = 0; t < sizes.length; t++) { u -= sizes[t]; if (u <= 0) { chosen = t; break; } }
    if (chosen < 0) { chosen = sizes.length; sizes.push(0); }   // new table (weight α_z)
    blockId[i] = chosen; sizes[chosen]++;
  }
  return blockId;
}

/**
 * Forward sample a cap-2 partition from the full-Ewens density conditioned on
 * cap-2 (rejection of the standard CRP).  Exact reference for the chain's
 * partition-prior stationary.
 */
export function sampleCRPCap2(M: number, alphaZ: number, rng: RandomNumberGenerator, maxTries = 100000): Cap2Partition {
  for (let attempt = 0; attempt < maxTries; attempt++) {
    const blockId = sampleFullCRPBlocks(M, alphaZ, rng);
    const members = new Map<number, number[]>();
    for (let i = 0; i < M; i++) { const t = blockId[i]; (members.get(t) ?? members.set(t, []).get(t)!).push(i); }
    let ok = true;
    for (const blk of members.values()) if (blk.length > 2) { ok = false; break; }
    if (!ok) continue;
    const partner = Array.from({ length: M }, (_unused, i) => i);
    for (const blk of members.values()) if (blk.length === 2) { const [a, b] = blk; partner[a] = b; partner[b] = a; }
    return partner;
  }
  throw new Error(`sampleCRPCap2: rejection exceeded ${maxTries} tries (α_z=${alphaZ} too large for M=${M}?)`);
}

/**
 * DP-6 repair (`\secref{tkfdp-column-changing}`): forward-sample the W-region of a
 * cap-2 partition from the EXACT cap-2 CRP conditional
 * `q(C_W \mid C_{\setminus W}) \propto \alpha_z^{K^+}` — `K^+` = (# W singletons) +
 * (# W–W pairs), the new blocks W contributes.  The outside partition enters only
 * through its OPEN-singleton count `nOpen` (size-1 blocks a W column may pair with);
 * `nClosed` (size-2 outside blocks) affects the sampler's rejection rate but NOT `q`
 * (a closed pair cannot be joined under cap-2, and `K^+` ignores it).
 *
 * Method: CONTINUE the full standard-CRP seating for the `nW` W items on top of the
 * already-seated outside blocks (join a block of size `s` with weight `s`, open a new
 * block with weight `\alpha_z`), and REJECT the whole draw if any W item lands in a
 * size-≥3 block.  This is exactly {@link sampleCRPCap2}'s "full CRP, reject blocks > 2"
 * reference restricted to the W items, hence exactly `q` — which is what the spec's
 * clean acceptance (eq tkfdp-column-changing-accept) needs, because by the CRP chain
 * rule `P_CRP(C')/P_CRP(C'_{\setminus W}) = q(C'_W \mid C_{\setminus W})` and this is
 * the factor that cancels the prior in the column-changing move's Hastings ratio.
 *
 * The naive predictive ("join an open singleton with weight 1, new with weight α_z")
 * is NOT `q`: once a pair forms during seating, the full-CRP live weight stays
 * `\alpha_z + (\text{# seated})` only if size-2 blocks keep contributing weight 2 — the
 * naive form drops them, so its denominators diverge from the CRP (checkable at M=4
 * with an early pair).  The rejection form keeps every size-2 block in the live weight.
 *
 * Returns `partner` over the COMBINED id space {0..nW-1} = W items,
 * {nW..nW+nOpen-1} = outside open singletons:
 *   - `partner[i] = -1`         → W item `i` is a singleton,
 *   - `partner[i] = j ∈ [0,nW)` → W items `i,j` are a pair (symmetric: `partner[j]=i`),
 *   - `partner[i] = nW+k`       → W item `i` pairs with outside open singleton `k`.
 * (Outside opens never appear as an index `i`; they only appear as a partner value.)
 */
export function sampleCRPCap2Conditional(
  nW: number, nOpen: number, nClosed: number, alphaZ: number,
  rng: RandomNumberGenerator, maxTries = 100000,
): { partner: number[] } {
  for (let attempt = 0; attempt < maxTries; attempt++) {
    const partner = new Array<number>(nW).fill(-1);
    const openAvail = Array.from({ length: nOpen }, (_unused, k) => nW + k); // outside opens, still size-1
    const wSingles: number[] = [];      // W items currently singleton (size-1 blocks, weight 1)
    let closedFormed = 0;               // size-2 blocks created during seating (weight 2 → reject if joined)
    let rejected = false;
    for (let i = 0; i < nW; i++) {
      const totalClosed = nClosed + closedFormed;
      const totalW = alphaZ + openAvail.length + wSingles.length + 2 * totalClosed;
      let u = rng() * totalW;
      // (a) open a new block — W item i is (for now) a singleton.
      if ((u -= alphaZ) < 0) { wSingles.push(i); continue; }
      // (b) land in any size-2 block (weight 2 each) → would make size 3 → reject the whole draw.
      if ((u -= 2 * totalClosed) < 0) { rejected = true; break; }
      // (c) join an outside open singleton (weight 1) → W–outside pair (that block closes).
      let done = false;
      for (let o = 0; o < openAvail.length; o++) {
        if ((u -= 1) < 0) { partner[i] = openAvail[o]; openAvail.splice(o, 1); closedFormed++; done = true; break; }
      }
      if (done) continue;
      // (d) join a live W singleton (weight 1) → W–W pair (that block closes).
      for (let s = 0; s < wSingles.length; s++) {
        if ((u -= 1) < 0) { const j = wSingles[s]; partner[i] = j; partner[j] = i; wSingles.splice(s, 1); closedFormed++; done = true; break; }
      }
      if (!done) throw new Error('sampleCRPCap2Conditional: categorical underflow (live weights inconsistent).');
    }
    if (!rejected) return { partner };
  }
  throw new Error(`sampleCRPCap2Conditional: rejection exceeded ${maxTries} tries (α_z=${alphaZ}, nClosed=${nClosed} too large for nW=${nW}?).`);
}

/** Enumerate ALL cap-2 partitions of {0..M-1} (the involutions of M items). */
export function enumerateCap2Partitions(M: number): Cap2Partition[] {
  const result: Cap2Partition[] = [];
  const partner = Array.from({ length: M }, (_unused, i) => i);
  const used = new Array<boolean>(M).fill(false);
  const rec = (i: number): void => {
    if (i >= M) { result.push(partner.slice()); return; }
    if (used[i]) { rec(i + 1); return; }
    used[i] = true;                          // i as a singleton
    rec(i + 1);
    for (let j = i + 1; j < M; j++) if (!used[j]) {   // i paired with j
      used[j] = true; partner[i] = j; partner[j] = i;
      rec(i + 1);
      used[j] = false; partner[j] = j;
    }
    used[i] = false; partner[i] = i;
  };
  rec(0);
  return result;
}

/** Canonical string key for a cap-2 partition (singletons + sorted pairs). */
export function cap2Key(partner: Cap2Partition): string {
  const parts: string[] = [];
  for (let i = 0; i < partner.length; i++) {
    if (partner[i] === i) parts.push(`${i}`);
    else if (partner[i] > i) parts.push(`${i}-${partner[i]}`);
  }
  return parts.join(',');
}
