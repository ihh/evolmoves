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
import { RandomNumberGenerator , Util } from './../mathutil';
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
  return logGamma(alphaZ) + summary.K * Util.log(alphaZ) - logGamma(alphaZ + summary.M);
}

/**
 * LF-1 — the GENERAL Ewens partition log-density for an arbitrary (n-ary) block
 * structure, the cap>2 generalisation of {@link crpCap2LogDensity} for the
 * dynamic-latent-field model (which permits blocks of size > 2):
 *
 *   log P(C | α_z) = log Γ(α_z) + K log α_z + Σ_b log Γ(|b|) − log Γ(α_z + M),
 *
 * where the standard CRP block weight `(|b|−1)! = Γ(|b|)` is no longer 1 once a
 * block exceeds size 2.  On any cap-2 partition every `|b| ∈ {1,2}` so
 * `log Γ(|b|) = 0` and this reduces EXACTLY to `crpCap2LogDensity` (bit-identical).
 * `blockSizes` is the multiset of block sizes (`Σ = M`); order is irrelevant.
 */
export function crpLogDensity(blockSizes: number[], alphaZ: number): number {
  let M = 0, blockTerm = 0;
  for (const s of blockSizes) { M += s; blockTerm += logGamma(s); }
  return logGamma(alphaZ) + blockSizes.length * Util.log(alphaZ) + blockTerm - logGamma(alphaZ + M);
}

/** Block sizes (one entry per distinct table) from a `blockId: number[]` codec
 *  (item `i` belongs to table `blockId[i]`; table ids need not be contiguous). */
export function blockSizesFromBlockId(blockId: number[]): number[] {
  const sizes = new Map<number, number>();
  for (const t of blockId) sizes.set(t, (sizes.get(t) ?? 0) + 1);
  return [...sizes.values()];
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
 * cap-2 partition from the CRP **predictive conditional** — the repair proposal
 * `\proposal_{\mathrm{rep}}(\columnpartition'_{\mathcal W} \mid
 * \columnpartition_{\mathrm{red}})` of the spec.  The `nW = wPres.length` W items are
 * seated ONCE by the standard (full) CRP predictive: join a block of size `s` with weight
 * `s`, open a new block with weight `\alpha_z`.  The denominator is the FULL CRP — it
 * includes EVERY existing block (the `nOpen` outside opens at weight 1 and the `nClosed`
 * outside size-2 blocks at weight 2), so seating ALL W columns in ONE call (not
 * per-presence-class) is essential: dropping columns from the denominator renormalises the
 * proposal and breaks the chain rule.  The cap-2 restriction is enforced at the **sampler**
 * level (`\secref{tkfdp-crp-prior}`): the model is the full CRP, and a single draw that
 * seats a W item into a size-2 block (→ size 3) is a draw OUTSIDE cap-2 support — the
 * composite column-changing move then DECLINES (`declined:true`, the caller rejects).  The
 * draw is NOT resampled.  Pairings are presence-agnostic (any two columns may pair; the
 * coupling is gated per branch by matching in the likelihood, not by the partition prior).
 *
 * Why single-draw + decline, NOT whole-draw rejection-resample: the spec's clean
 * acceptance (eq tkfdp-column-changing-accept) cancels the CRP prior via the chain rule
 * `\dpdensity(\columnpartition') = \dpdensity(\columnpartition'_{\setminus\mathcal W})\,
 * \proposal_{\mathrm{rep}}`, which holds EXACTLY (to machine precision; see
 * `ts/experiments/diag-crp-chainrule.ts`) only for the honest un-renormalised full-CRP
 * predictive `\proposal_{\mathrm{rep}} = \dpdensity(\columnpartition')/
 * \dpdensity(\columnpartition'_{\setminus\mathcal W})`.  Rejection-RESAMPLE (retry until
 * cap-2) instead realises `\proposal_{\mathrm{rep}}/P(\mathrm{cap}\text{-}2)` — locally
 * renormalised by the outside-config-dependent `1/P(\mathrm{accept})`, which does NOT
 * cancel forward/reverse and BREAKS detailed balance (the original DP-6a
 * `_stat_db_tkfdp_column_changing` violation: pairs under-sampled ~7×).  Single-draw
 * keeps the missing mass on the decline outcome, exactly as the sampler-level cap-2 of
 * `\secref{tkfdp-crp-prior}` prescribes.  (The "naive predictive" — drop size-2 blocks
 * from the live weight — is a DIFFERENT error, with the wrong denominators; we keep
 * size-2 blocks at weight 2, they just route to a decline.)
 *
 * Cap-2 pairs are PRESENCE-AGNOSTIC: any two columns may pair (the coupling acts only on
 * branches where both are present — `\secref{tkfdp-pair-ctmc}` "Partial presence" — but the
 * partition prior and sampler impose no same-presence restriction).  Only the cap-2 bound
 * is enforced at the sampler level: a draw that seats a W item into a size-2 block (→ size 3)
 * declines.
 *
 * Returns `{ partner, declined }`.  `declined:true` ⇒ the single draw left cap-2 support and
 * the caller MUST reject the move; `partner` is then partial and unused.  Otherwise `partner`
 * is over the COMBINED id space {0..nW-1} = W items, {nW..nW+nOpen-1} = outside open
 * singletons:
 *   - `partner[i] = -1`         → W item `i` is a singleton,
 *   - `partner[i] = j ∈ [0,nW)` → W items `i,j` are a pair (symmetric: `partner[j]=i`),
 *   - `partner[i] = nW+k`       → W item `i` pairs with outside open singleton `k`.
 * (Outside opens never appear as an index `i`; they only appear as a partner value.)
 */
export function sampleCRPCap2Conditional(
  nW: number, nOpen: number, nClosed: number, alphaZ: number,
  rng: RandomNumberGenerator,
): { partner: number[]; declined: boolean } {
  const partner = new Array<number>(nW).fill(-1);
  const openAvail: number[] = Array.from({ length: nOpen }, (_unused, k) => nW + k);   // outside opens, size-1
  const wSingles: number[] = [];      // W items currently singleton (size-1 blocks, weight 1)
  let closedFormed = 0;               // size-2 blocks created during seating (weight 2 → size-3 ⇒ decline)
  for (let i = 0; i < nW; i++) {
    const totalClosed = nClosed + closedFormed;
    const live = alphaZ + openAvail.length + wSingles.length + 2 * totalClosed;
    let u = rng() * live;
    // (a) open a new block — W item i is (for now) a singleton.
    if ((u -= alphaZ) < 0) { wSingles.push(i); continue; }
    // (b) land in any size-2 block (weight 2 each) → would make size 3 ⇒ OUTSIDE cap-2:
    //     decline this single draw (the composite move rejects); do NOT resample.
    if ((u -= 2 * totalClosed) < 0) return { partner, declined: true };
    // (c) join an outside open singleton (weight 1) → a valid W–outside pair (the W
    // column's i.i.d. key draw simply coincides with that outside column's key).
    let done = false;
    for (let o = 0; o < openAvail.length; o++) {
      if ((u -= 1) < 0) { partner[i] = openAvail[o]; openAvail.splice(o, 1); closedFormed++; done = true; break; }
    }
    if (done) continue;
    // (d) join a live W singleton (weight 1) → a valid W–W pair.
    for (let s = 0; s < wSingles.length; s++) {
      if ((u -= 1) < 0) { const j = wSingles[s]; partner[i] = j; partner[j] = i; wSingles.splice(s, 1); closedFormed++; done = true; break; }
    }
    if (!done) throw new Error('sampleCRPCap2Conditional: categorical underflow (live weights inconsistent).');
  }
  return { partner, declined: false };
}

/**
 * LF-5b — the GENERAL (n-ary) CRP predictive seating of `nW` CREATED columns onto an existing
 * partition `C_red`, for the dynamic-latent-field born-only column-changing repair (the cap>2
 * generalisation of {@link sampleCRPCap2Conditional}).  `existingBlockSizes` are the sizes of the
 * blocks of `C_red` (surviving blocks of any size ≥ 2, AND open singletons of size 1).
 *
 * Each created column is seated ONE AT A TIME by the HONEST un-renormalised full-CRP predictive:
 * open a NEW block at weight `α_z`, or JOIN an existing group at weight = its CURRENT size.  The
 * live denominator `α_z + Σ_groups size` includes EVERY group at its true weight — including groups
 * already at `maxBlockSize` — so the seating density equals `dpdensity(C') / dpdensity(C_red)`
 * exactly (the CRP chain rule; the n-ary Ewens block weight `Γ(|b|)` is what makes the join weight
 * the block SIZE).  A draw that lands in a group already at `maxBlockSize` (→ would exceed the cap)
 * is OUTSIDE support: it DECLINES IMMEDIATELY (`declined:true`, the composite move rejects) — the
 * missing mass stays on the decline outcome, NOT renormalised away (rejection-resample would break
 * detailed balance, exactly as in the cap-2 case).
 *
 * Returns `{ groups, declined }`.  Each group records the index of the existing block it grew from
 * (`existingIdx`, `null` for a freshly-opened block) and the indices (`0..nW-1`) of the created
 * columns seated into it.  `declined:true` ⇒ the draw left cap support; `groups` is then partial.
 * Reduces (in DISTRIBUTION, not draw order — the caller dispatches cap-2 to
 * {@link sampleCRPCap2Conditional} for bit-identicality) to the cap-2 predictive at `maxBlockSize=2`.
 */
export function sampleCRPConditional(
  nW: number, existingBlockSizes: number[], alphaZ: number, maxBlockSize: number,
  rng: RandomNumberGenerator,
): { groups: { existingIdx: number | null; createdMembers: number[] }[]; declined: boolean } {
  const groups: { existingIdx: number | null; size: number; createdMembers: number[] }[] =
    existingBlockSizes.map((sz, i) => ({ existingIdx: i, size: sz, createdMembers: [] }));
  for (let w = 0; w < nW; w++) {
    let live = alphaZ;
    for (const g of groups) live += g.size;
    let u = rng() * live;
    if ((u -= alphaZ) < 0) { groups.push({ existingIdx: null, size: 1, createdMembers: [w] }); continue; }
    let seated = false;
    for (const g of groups) {
      if ((u -= g.size) < 0) {
        // Landed in this group (weight = its current size).  At-cap ⇒ OUTSIDE support ⇒ decline now.
        if (g.size >= maxBlockSize) return { groups: groups.map(({ existingIdx, createdMembers }) => ({ existingIdx, createdMembers })), declined: true };
        g.size++; g.createdMembers.push(w); seated = true; break;
      }
    }
    if (!seated) throw new Error('sampleCRPConditional: categorical underflow (live weights inconsistent).');
  }
  return { groups: groups.map(({ existingIdx, createdMembers }) => ({ existingIdx, createdMembers })), declined: false };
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
