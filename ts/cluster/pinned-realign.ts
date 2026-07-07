/**
 * DP-6 "real S-1" — pinned-pair realign anchor selection
 * (LaTeX `\secref{tkfdp-column-changing}`, the "Pinned-pair realign" paragraph).
 *
 * The partition-preserving column-changing move realigns ONLY a span bounded by two
 * coevolved (cap-2 paired) columns that are MATCHES on the realigned branch (present and
 * aligned at both endpoints — so each supplies a fixed `(u_i, v_j)` coordinate pair to
 * anchor the local envelope on both sequences; an indel column, present at one endpoint
 * only, supplies no such correspondence and cannot pin).  Because the two pins are
 * ADJACENT coupled columns (no coupled column lies between them in alignment order), every
 * column strictly inside the span is a singleton, so realigning it maps singletons to
 * singletons and leaves the partition invariant — no unpair, no repair, no key re-draw,
 * hence no cap-2 decline.
 *
 * A coupled INDEL column on the branch is a "wall": it can neither anchor (no two-sided
 * coordinate) nor be crossed (moving it would change a paired column), so it bounds the
 * realignable spans without itself being usable as a pin.  Ordering the branch's coupled
 * columns by alignment position and taking ADJACENT pairs makes walls block automatically
 * (a wall between two matches makes them non-adjacent).
 *
 * (First version: spans bounded by two coupled match-pins only.  Branch-end-bounded spans
 * — a sequence boundary as the outer anchor — are a later extension.)
 */
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { Node } from '../tree';
import { MSAColumn, MSALengths } from '../msa';
import { ClusterContext, blockClusterId, blockMembersOf } from './cluster-likelihood';
import { columnCoordsKey } from '../cache/canonical-hash';
import { EnvelopeCoordinates } from '../history';

/** A chosen pinned-realign span: the two match-pin columns bounding a singleton-only
 *  interior, plus the log-probability of having selected it (uniform over the branch's
 *  realignable spans) for the move's Hastings ratio. */
export interface PinnedRealignSpan {
  /** `[colL, colR]` — the two coupled match-columns whose interior is realigned. */
  anchors: [MSAColumn, MSAColumn];
  /** `log(1 / nSpans)` — uniform over the realignable spans on this branch. */
  logProb: Real;
  /** number of realignable spans on the branch (the uniform base). */
  nSpans: number;
}

/** Is `col` a PIN for `region` — present (a residue or carried ancestral state) at EVERY
 *  node of the realigned region?  Only such a column supplies a two-sided coordinate on
 *  EVERY pairwise alignment the realign touches, so it anchors the local envelope on all of
 *  them and is never moved.  (For a single branch `region={u,v}` this is the old
 *  match-on-branch test: present at both endpoints.) */
function isPinForRegion(col: MSAColumn, region: Set<Node>): boolean {
  for (const n of region) if (!col.has(n)) return false;
  return true;
}

/** Does `col` TOUCH `region` (present at ANY of its nodes)?  A coupled column that touches
 *  but is not a pin (present at some, not all region nodes) is a WALL: it bounds the
 *  realignable spans without anchoring them — moving it would change a paired column. */
function touchesRegion(col: MSAColumn, region: Set<Node>): boolean {
  for (const n of region) if (col.has(n)) return true;
  return false;
}

/** True iff `col` is a coupled (cap-2-paired) column under `partition`. */
function isCoupled(hash: string, partition: Map<string, string>): boolean {
  const cid = partition.get(hash);
  return cid !== undefined && cid !== hash;
}

/**
 * Enumerate the realignable spans for a realign of node-set `region` under `partition`:
 * each is the interior between two ADJACENT coupled columns (in MSA order) that are BOTH
 * PINS for the region (present at every region node).  Returns the list of `[colL, colR]`
 * anchor pairs (the caller picks one).  A single branch is `region = {u, v}`.
 *
 * Because the pins are adjacent in the coupled-columns-touching-`region` order, no coupled
 * column lies strictly between them, so every interior column present at a region node is a
 * SINGLETON — realigning it maps singletons to singletons and the partition is invariant. A
 * wall (a coupled indel column present at only some region nodes) between two pins makes
 * them non-adjacent, so it blocks the span automatically.
 */
export function pinnedRealignSpans(
  ctx: ClusterContext, partition: Map<string, string>, region: Set<Node>,
): Array<[MSAColumn, MSAColumn]> {
  // Coupled columns that touch the region, in MSA order, tagged pin (anchorable) vs wall.
  const coupled: Array<{ col: MSAColumn; pin: boolean }> = [];
  for (const col of ctx.msa) {
    if (!touchesRegion(col, region)) continue;             // not on the realigned region
    const hash = ctx.colHash.get(col)!;
    if (!isCoupled(hash, partition)) continue;             // singleton — not an anchor/wall
    coupled.push({ col, pin: isPinForRegion(col, region) });
  }
  const spans: Array<[MSAColumn, MSAColumn]> = [];
  for (let i = 0; i + 1 < coupled.length; i++) {
    if (coupled[i].pin && coupled[i + 1].pin) spans.push([coupled[i].col, coupled[i + 1].col]);
  }
  return spans;
}

/** Number of realignable spans for a realign of `region` under `partition` — the base of
 *  the uniform span-selection density.  The reverse density of the pinned move recomputes
 *  this on the POST-move MSA (a fresh {@link ClusterContext} over `BuildMSA(history')`);
 *  under partition invariance it equals the forward count, so the `−log(nSpans)` cancel. */
export function nSpansForRegion(
  ctx: ClusterContext, partition: Map<string, string>, region: Set<Node>,
): number {
  return pinnedRealignSpans(ctx, partition, region).length;
}

/**
 * Select one pinned-realign span for a realign of `region` uniformly at random, or `null`
 * if the region has no realignable span (fewer than two adjacent coupled pins).  The
 * selection is symmetric under the move (the partition — hence the coupled-column set and
 * its pin-status — is invariant), so `logProb` is the same forward and reverse and the
 * anchor-choice contribution to the Hastings ratio cancels; it is returned for the runner
 * to fold (and to make any future asymmetry explicit).
 */
export function selectPinnedRealignSpan(
  ctx: ClusterContext, partition: Map<string, string>, region: Set<Node>, rng: RandomNumberGenerator,
): PinnedRealignSpan | null {
  const spans = pinnedRealignSpans(ctx, partition, region);
  if (spans.length === 0) return null;
  const pick = Math.min(spans.length - 1, Math.floor(rng() * spans.length));
  return { anchors: spans[pick], logProb: -Util.log(spans.length), nSpans: spans.length };
}

/** Bridge to the `EnvelopeCoordinates` the realign envelope consumes (`[colL, colR]`). */
export function spanToEnvelopeCoords(span: PinnedRealignSpan): EnvelopeCoordinates {
  return [span.anchors[0], span.anchors[1]];
}

/**
 * Re-key the coupled (cap-2) partition from `ctxOld`'s MSA onto a target MSA produced by a pinned
 * realign of the span ending at `rightPin`.
 *
 * The `columnCoordsKey` that keys the partition encodes each node's SEQPOS.  A pinned realign of a
 * span only changes node lengths WITHIN that span, so for a node `n` whose length changed by
 * `δ_n = len'(n) − len(n)`, every one of `n`'s residues AT OR AFTER the span's right pin has its
 * seqpos shifted by exactly `δ_n` (residues before the span are untouched).  Applying that shift to
 * each coupled column's key gives its image in the target MSA — so the partition is carried across a
 * length-changing realign (alignNode / alignSubtree) without losing the pairing, which a naive
 * re-hash would (the right pin's hash changes even though the column is the SAME homology).  For a
 * single-branch (alignBranch) realign no node length changes (δ≡0), so this is the identity re-key.
 *
 * `rightPin` is the span's right anchor column (in `ctxOld`'s MSA): a node's residue shifts iff its
 * seqpos `≥ rightPin`'s seqpos for that node.  Only COUPLED entries are re-keyed (singletons are
 * implicit / re-derived by the sweep); the pair cluster-id is recomputed from the shifted members.
 */
export function relabelCoupledPartitionByDelta(
  ctxOld: ClusterContext, targetMSA: MSAColumn[], oldPartition: Map<string, string>, rightPin: MSAColumn,
): Map<string, string> {
  const oldLens = MSALengths(ctxOld.msa);
  const newLens = MSALengths(targetMSA);
  const delta = new Map<Node, number>();
  for (const [n, nl] of newLens) { const ol = oldLens.get(n) ?? 0; if (nl !== ol) delta.set(n, nl - ol); }

  const shiftKey = (oldKey: string): string => {
    const col = ctxOld.hashToCol.get(oldKey);
    if (!col) return oldKey;                                   // not in this MSA (shouldn't happen for a pin)
    const shifted = new Map<Node, number>();
    for (const [n, pos] of col) {
      const d = delta.get(n);
      const thr = rightPin.get(n);
      shifted.set(n, (d !== undefined && thr !== undefined && pos >= thr) ? pos + d : pos);
    }
    return columnCoordsKey(shifted, ctxOld.canon);
  };

  const newPartition = new Map<string, string>();
  const seenCid = new Set<string>();
  for (const [key, cid] of oldPartition) {
    if (cid === key) continue;                                 // singleton (not normally stored)
    if (seenCid.has(cid)) continue;
    seenCid.add(cid);
    // LF-5: re-key EVERY member of the block by its per-node Δlength shift (cap-2: 2 members ⇒
    // blockClusterId == pairClusterId, BIT-IDENTICAL).
    const newMembers = blockMembersOf(cid).map(shiftKey);
    const newCid = blockClusterId(newMembers);
    for (const m of newMembers) newPartition.set(m, newCid);
  }
  return newPartition;
}
