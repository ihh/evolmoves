/**
 * DP-6 "real S-1" anchor selection (`ts/cluster/pinned-realign.ts`, LaTeX
 * `\secref{tkfdp-column-changing}` "Pinned-pair realign").  A realignable span on a
 * branch is the interior between two ADJACENT coupled columns that are both MATCHES on the
 * branch; a coupled indel (a "wall") and a singleton both fail to anchor, so a wall between
 * two matches blocks the span.
 *
 * `ColumnNodes(col) = new Set(col.keys())`, so a column's branch presence is exactly its
 * map keys — we hand-build columns and a mock `ClusterContext` (the selector reads only
 * `ctx.msa` and `ctx.colHash`).
 */
import { MSAColumn } from '../msa';
import { Node } from '../tree';
import { ClusterContext, pairClusterId } from '../cluster/cluster-likelihood';
import { pinnedRealignSpans, selectPinnedRealignSpan } from '../cluster/pinned-realign';
import { seededRNG } from '../rng';

const U: Node = 0, V: Node = 1, EXT: Node = 9;   // branch (U,V); EXT = an off-branch node

/** A column present at the given nodes (positions are irrelevant to the selector). */
function col(...nodes: Node[]): MSAColumn { return new Map(nodes.map((n, i) => [n, i])); }

/** Mock ctx from an ordered column list; hash = the column's index label. */
function mockCtx(cols: MSAColumn[]): { ctx: ClusterContext; hash: (c: MSAColumn) => string } {
  const colHash = new Map<MSAColumn, string>();
  cols.forEach((c, i) => colHash.set(c, `h${i}`));
  const ctx = { msa: cols, colHash } as unknown as ClusterContext;
  return { ctx, hash: (c) => colHash.get(c)! };
}

/** Mark columns coupled: pair each listed column with an off-branch partner (so the only
 *  thing the selector sees is `cid !== hash`). */
function partitionCoupling(hashes: string[]): Map<string, string> {
  const p = new Map<string, string>();
  hashes.forEach((h, i) => { const partner = `ext${i}`; p.set(h, pairClusterId(h, partner)); });
  return p;
}

describe('pinned-realign span selection', () => {
  test('no coupled columns on the branch ⇒ no realignable span', () => {
    const cols = [col(U, V), col(U), col(U, V)];            // all singletons
    const { ctx } = mockCtx(cols);
    expect(pinnedRealignSpans(ctx, new Map(), new Set([U, V]))).toHaveLength(0);
    expect(selectPinnedRealignSpan(ctx, new Map(), new Set([U, V]), seededRNG(1))).toBeNull();
  });

  test('one coupled column ⇒ no span (needs two adjacent match-pins)', () => {
    const cols = [col(U, V), col(U), col(U, V)];
    const { ctx, hash } = mockCtx(cols);
    const partition = partitionCoupling([hash(cols[0])]);   // only c0 coupled
    expect(pinnedRealignSpans(ctx, partition, new Set([U, V]))).toHaveLength(0);
  });

  test('two adjacent coupled match-columns ⇒ exactly one span = those two', () => {
    const cols = [col(U, V), col(U), col(V), col(U, V)];    // c0,c3 matched; c1,c2 singleton indels
    const { ctx, hash } = mockCtx(cols);
    const partition = partitionCoupling([hash(cols[0]), hash(cols[3])]);
    const spans = pinnedRealignSpans(ctx, partition, new Set([U, V]));
    expect(spans).toHaveLength(1);
    expect(spans[0]).toEqual([cols[0], cols[3]]);
    const sel = selectPinnedRealignSpan(ctx, partition, new Set([U, V]), seededRNG(7))!;
    expect(sel.anchors).toEqual([cols[0], cols[3]]);
    expect(sel.nSpans).toBe(1);
    expect(sel.logProb).toBeCloseTo(0, 12);                 // -log(1)
  });

  test('three adjacent coupled matches ⇒ two spans, uniform logProb', () => {
    const cols = [col(U, V), col(U), col(U, V), col(V), col(U, V)];   // c0,c2,c4 matched
    const { ctx, hash } = mockCtx(cols);
    const partition = partitionCoupling([hash(cols[0]), hash(cols[2]), hash(cols[4])]);
    const spans = pinnedRealignSpans(ctx, partition, new Set([U, V]));
    expect(spans).toHaveLength(2);
    expect(spans).toEqual([[cols[0], cols[2]], [cols[2], cols[4]]]);
    expect(selectPinnedRealignSpan(ctx, partition, new Set([U, V]), seededRNG(7))!.logProb).toBeCloseTo(-Math.log(2), 12);
  });

  test('a coupled INDEL (wall) between two matches BLOCKS the span', () => {
    // c0 match, c1 coupled-indel (present only at U) = wall, c2 match.  c0 and c2 are NOT
    // adjacent coupled columns (the wall is between), so no span spans the wall.
    const cols = [col(U, V), col(U), col(U, V)];
    const { ctx, hash } = mockCtx(cols);
    const partition = partitionCoupling([hash(cols[0]), hash(cols[1]), hash(cols[2])]);
    expect(pinnedRealignSpans(ctx, partition, new Set([U, V]))).toHaveLength(0);
  });

  test('off-branch coupled columns are ignored', () => {
    // c1 is coupled but present only at EXT (not on the branch) ⇒ neither pin nor wall.
    const cols = [col(U, V), col(EXT), col(U, V)];
    const { ctx, hash } = mockCtx(cols);
    const partition = partitionCoupling([hash(cols[0]), hash(cols[1]), hash(cols[2])]);
    const spans = pinnedRealignSpans(ctx, partition, new Set([U, V]));
    expect(spans).toEqual([[cols[0], cols[2]]]);             // c0,c2 are adjacent ON the branch
  });
});
