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
