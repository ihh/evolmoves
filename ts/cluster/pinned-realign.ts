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
import { Real, RandomNumberGenerator } from './../mathutil';
import { Node } from '../tree';
import { MSAColumn, ColumnNodes } from '../msa';
import { ClusterContext } from './cluster-likelihood';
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

/** Is `col` a MATCH on branch `(u, v)` — present (a residue or carried ancestral
 *  state) at BOTH endpoints?  Only a match has the two-sided coordinate to anchor. */
function isMatchOnBranch(col: MSAColumn, u: Node, v: Node): boolean {
  const ns = ColumnNodes(col);
  return ns.has(u) && ns.has(v);
}

/** True iff `col` is a coupled (cap-2-paired) column under `partition`. */
function isCoupled(hash: string, partition: Map<string, string>): boolean {
  const cid = partition.get(hash);
  return cid !== undefined && cid !== hash;
}

/**
 * Enumerate the realignable spans on branch `(u, v)` under `partition`: each is the
 * interior between two ADJACENT coupled columns (in MSA order) that are BOTH matches on
 * the branch.  Returns the list of `[colL, colR]` anchor pairs (the caller picks one).
 */
export function pinnedRealignSpans(
  ctx: ClusterContext, partition: Map<string, string>, u: Node, v: Node,
): Array<[MSAColumn, MSAColumn]> {
  // Coupled columns that touch the branch (present at u or v), in MSA order, tagged with
  // whether they are a match (anchorable) or a wall (indel — blocks but cannot anchor).
  const coupled: Array<{ col: MSAColumn; match: boolean }> = [];
  for (const col of ctx.msa) {
    const ns = ColumnNodes(col);
    if (!ns.has(u) && !ns.has(v)) continue;                 // not on this branch
    const hash = ctx.colHash.get(col)!;
    if (!isCoupled(hash, partition)) continue;              // singleton — not an anchor/wall
    coupled.push({ col, match: ns.has(u) && ns.has(v) });
  }
  // Adjacent coupled pairs that are BOTH matches bound a singleton-only interior; a wall
  // between two matches makes them non-adjacent, so it blocks the span automatically.
  const spans: Array<[MSAColumn, MSAColumn]> = [];
  for (let i = 0; i + 1 < coupled.length; i++) {
    if (coupled[i].match && coupled[i + 1].match) spans.push([coupled[i].col, coupled[i + 1].col]);
  }
  return spans;
}

/** Number of realignable spans on branch `(u, v)` under `partition` — the base of the
 *  uniform span-selection density.  The reverse density of the S-1 move recomputes this on
 *  the POST-move MSA (a fresh {@link ClusterContext} over `BuildMSA(history')`); under
 *  partition invariance it equals the forward count, so the `−log(nSpans)` terms cancel. */
export function nSpansForBranch(
  ctx: ClusterContext, partition: Map<string, string>, u: Node, v: Node,
): number {
  return pinnedRealignSpans(ctx, partition, u, v).length;
}

/**
 * Select one pinned-realign span on branch `(u, v)` uniformly at random, or `null` if the
 * branch has no realignable span (fewer than two adjacent coupled match-columns).  The
 * selection is symmetric under the move (the partition — hence the coupled-column set and
 * its match-status — is invariant), so `logProb` is the same forward and reverse and the
 * anchor-choice contribution to the Hastings ratio cancels; it is returned for the runner
 * to fold (and to make any future asymmetry explicit).
 */
export function selectPinnedRealignSpan(
  ctx: ClusterContext, partition: Map<string, string>, u: Node, v: Node, rng: RandomNumberGenerator,
): PinnedRealignSpan | null {
  const spans = pinnedRealignSpans(ctx, partition, u, v);
  if (spans.length === 0) return null;
  const pick = Math.min(spans.length - 1, Math.floor(rng() * spans.length));
  return { anchors: spans[pick], logProb: -Math.log(spans.length), nSpans: spans.length };
}

/** Bridge to the `EnvelopeCoordinates` the realign envelope consumes (`[colL, colR]`). */
export function spanToEnvelopeCoords(span: PinnedRealignSpan): EnvelopeCoordinates {
  return [span.anchors[0], span.anchors[1]];
}
