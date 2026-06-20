/**
 * Unit tests for `suppressDegree2Nodes` — the Mode-1 un-rooting primitive that
 * merges every degree-2 node (the bifurcating root) out via MergeBranches, leaving
 * a clean unrooted binary tree (all internal nodes degree-3).  Structural invariants
 * only; the likelihood is NOT exactly preserved (TKF92 isn't Chapman-Kolmogorov),
 * which is the accepted small approximation, so no logL-equality assertion here.
 */
import { parseTreeAndMSA, suppressDegree2Nodes, isValidHistory, History } from '../history';
import { parseBranch, makeBranchKey, degree, GetTreeNodes, Node } from '../tree';

const alphabet = ['0', '1'];

function nodeName(h: History, name: string): Node {
  return h.nodeName.nameToNode.get(name)!;
}
function degOf(h: History): Map<Node, number> {
  const m = new Map<Node, number>();
  for (const n of GetTreeNodes(h.tree)) m.set(n, degree(n, h.tree));
  return m;
}

describe('suppressDegree2Nodes', () => {
  it('removes the bifurcating root of a 4-leaf tree → unrooted binary (degree-3 internals)', () => {
    const { history } = parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
      ['A', '0101'], ['B', '1010'], ['C', '0011'], ['D', '1100'],
      ['P', '0101'], ['Q', '0011'], ['R', '0101'],
    ]), alphabet);
    const R = nodeName(history, 'R'), P = nodeName(history, 'P'), Q = nodeName(history, 'Q');
    expect(degree(R, history.tree)).toBe(2); // root is degree-2 before

    const s = suppressDegree2Nodes(history);
    const degs = degOf(s);
    // R is gone; P,Q now degree-3; leaves degree-1; no degree-2 node anywhere.
    expect([...GetTreeNodes(s.tree)].includes(R)).toBe(false);
    expect(degs.get(P)).toBe(3);
    expect(degs.get(Q)).toBe(3);
    for (const nm of ['A', 'B', 'C', 'D']) expect(degs.get(nodeName(s, nm))).toBe(1);
    for (const d of degs.values()) expect(d).not.toBe(2);
  });

  it('merges branch lengths through the suppressed node (ℓ_PQ = ℓ_PR + ℓ_RQ)', () => {
    const { history } = parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.6)R;', new Map([
      ['A', '0101'], ['B', '1010'], ['C', '0011'], ['D', '1100'],
      ['P', '0101'], ['Q', '0011'], ['R', '0101'],
    ]), alphabet);
    const R = nodeName(history, 'R'), P = nodeName(history, 'P'), Q = nodeName(history, 'Q');
    const lPR = history.branchLength.get(makeBranchKey(P, R))!;
    const lRQ = history.branchLength.get(makeBranchKey(R, Q))!;
    const s = suppressDegree2Nodes(history);
    const lPQ = s.branchLength.get(makeBranchKey(P, Q));
    expect(lPQ).toBeCloseTo(lPR + lRQ, 12);
  });

  it('leaves leaf sequences unchanged and yields a valid history', () => {
    const { history } = parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
      ['A', '0101'], ['B', '1010'], ['C', '0011'], ['D', '1100'],
      ['P', '0101'], ['Q', '0011'], ['R', '0101'],
    ]), alphabet);
    const s = suppressDegree2Nodes(history);
    for (const nm of ['A', 'B', 'C', 'D']) {
      const n0 = nodeName(history, nm), n1 = nodeName(s, nm);
      expect(s.seqs.get(n1)).toEqual(history.seqs.get(n0));
    }
    const reasons: string[] = [];
    expect(isValidHistory(s, { logger: m => reasons.push(m) })).toBe(true);
  });

  it('is idempotent (suppressing the already-unrooted tree is a no-op on structure)', () => {
    const { history } = parseTreeAndMSA('(((A:.3,B:.3)u:.2,(C:.3,D:.3)v:.2)w:.2,(E:.3,F:.3)z:.2)R;', new Map([
      ['A', '010'], ['B', '101'], ['C', '001'], ['D', '110'], ['E', '011'], ['F', '100'],
      ['u', '010'], ['v', '001'], ['w', '010'], ['z', '011'], ['R', '010'],
    ]), alphabet);
    const s1 = suppressDegree2Nodes(history);
    const s2 = suppressDegree2Nodes(s1);
    expect([...s2.tree].sort((a, b) => a - b)).toEqual([...s1.tree].sort((a, b) => a - b));
    for (const d of degOf(s1).values()) expect(d).not.toBe(2);
  });

  it('preserves the ids of the surviving nodes (only degree-2 nodes are deleted)', () => {
    const { history } = parseTreeAndMSA('((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;', new Map([
      ['A', '0101'], ['B', '1010'], ['C', '0011'], ['D', '1100'],
      ['P', '0101'], ['Q', '0011'], ['R', '0101'],
    ]), alphabet);
    const R = nodeName(history, 'R');
    const before = new Set(GetTreeNodes(history.tree));
    const s = suppressDegree2Nodes(history);
    const after = new Set(GetTreeNodes(s.tree));
    // exactly {R} removed; every other id survives unchanged.
    for (const n of before) if (n !== R) expect(after.has(n)).toBe(true);
    expect(after.has(R)).toBe(false);
    expect(after.size).toBe(before.size - 1);
  });
});
