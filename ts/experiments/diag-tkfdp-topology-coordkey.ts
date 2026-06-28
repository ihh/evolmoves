/**
 * #230 design probe — does the born-only column diff (over `columnCoordsKey`) survive a TOPOLOGY
 * change, or does an NNI re-number internal nodes enough that columns whose LEAF homology is
 * unchanged still read as created+destroyed?
 *
 * canonicalizeTree assigns LEAF ids by name (topology-stable) but INTERNAL ids by post-order from
 * the root (topology-dependent).  A present column's coordKey includes its internal-node entries, so
 * an NNI that re-orders the post-order traversal can shift those entries even when the leaf homology
 * is identical.  This script builds a small history, performs an NNI (swap two subtrees across an
 * internal edge), and reports how many columns' coordKeys MATCH across the two topologies vs how
 * many match on their LEAF-ONLY projection — i.e. how much acceptance born-only would lose to
 * internal-id churn, and whether a leaf-projection identity is needed for the topology diff.
 */
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { GetTreeNodes, Leaves, parseBranch, makeBranchKey } from '../tree';
import { canonicalizeTree, columnCoordsKey } from '../cache/canonical-hash';
import { ColumnNodes } from '../msa';
import { Alphabet } from '../sequence';

const bin: Alphabet = ['0', '1'];

/** coordKey set + leaf-only-projection key set for a history. */
function keysFor(h: History): { full: Set<string>; leafProj: Set<string>; fullByLeafProj: Map<string, string[]> } {
  const nodes = Array.from(GetTreeNodes(h.tree));
  const root = nodes[nodes.length - 1];
  const canon = canonicalizeTree(h.tree, root, h.nodeName?.nodeToName);
  const leafSet = new Set(Leaves(h.tree));
  const msa = BuildMSA(h);
  const full = new Set<string>();
  const leafProj = new Set<string>();
  const fullByLeafProj = new Map<string, string[]>();
  for (const col of msa) {
    const fk = columnCoordsKey(col, canon);
    full.add(fk);
    // Leaf-only projection: drop internal nodes from the coord map, then key the same way.
    const leafCoords = new Map<number, number>();
    for (const n of ColumnNodes(col)) if (leafSet.has(n)) leafCoords.set(n, (col.get(n) as number));
    // Re-key using a Map<Node,number> over leaves only (canon restricted to leaves is name-stable).
    const lk = columnCoordsKey(leafCoords as unknown as Map<number, number>, canon);
    leafProj.add(lk);
    if (!fullByLeafProj.has(lk)) fullByLeafProj.set(lk, []);
    fullByLeafProj.get(lk)!.push(fk);
  }
  return { full, leafProj, fullByLeafProj };
}

function setStats(a: Set<string>, b: Set<string>): { inter: number; onlyA: number; onlyB: number } {
  let inter = 0, onlyA = 0;
  for (const x of a) (b.has(x) ? inter++ : onlyA++);
  let onlyB = 0;
  for (const x of b) if (!a.has(x)) onlyB++;
  return { inter, onlyA, onlyB };
}

/** A simple NNI: pick an internal edge (u,v) both internal; swap one child of u (≠v) with one child
 *  of v (≠u).  Returns a new tree (branch-key set) with the interchange. */
function nni(h: History): History {
  const adj = new Map<number, number[]>();
  for (const bk of h.tree) { const [u, v] = parseBranch(bk); (adj.get(u) ?? adj.set(u, []).get(u)!).push(v); (adj.get(v) ?? adj.set(v, []).get(v)!).push(u); }
  const internal = [...adj].filter(([, ns]) => ns.length >= 3).map(([n]) => n);
  // find an internal edge
  for (const u of internal) for (const v of adj.get(u)!) {
    if ((adj.get(v)?.length ?? 0) >= 3) {
      const a = adj.get(u)!.find(x => x !== v)!;             // a child of u (other side)
      const b = adj.get(v)!.find(x => x !== u)!;             // a child of v
      const tree = new Set(h.tree);
      tree.delete(makeBranchKey(u, a)); tree.delete(makeBranchKey(v, b));
      tree.add(makeBranchKey(u, b)); tree.add(makeBranchKey(v, a));
      const bl = new Map(h.branchLength);
      bl.delete(makeBranchKey(u, a)); bl.delete(makeBranchKey(v, b));
      bl.set(makeBranchKey(u, b), 0.3); bl.set(makeBranchKey(v, a), 0.3);
      return { ...h, tree, branchLength: bl };
    }
  }
  throw new Error('no internal edge for NNI');
}

function main() {
  // 5-leaf fixture, gap-free-ish so columns are leaf-present.
  const newick = '(((A:0.3,B:0.3)P:0.2,C:0.3)Q:0.2,(D:0.3,E:0.3)R:0.2)S;';
  const h0 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '0101'], ['C', '0110'], ['D', '1010'], ['E', '1001'],
    ['P', '0101'], ['Q', '0101'], ['R', '1010'], ['S', '0101'],
  ]), bin).history;

  const k0 = keysFor(h0);
  const h1 = nni(h0);
  const k1 = keysFor(h1);

  const full = setStats(k0.full, k1.full);
  const leaf = setStats(k0.leafProj, k1.leafProj);
  process.stdout.write(`columns H0=${k0.full.size} H1=${k1.full.size}\n`);
  process.stdout.write(`FULL coordKey:      persist=${full.inter}  created=${full.onlyB}  destroyed=${full.onlyA}\n`);
  process.stdout.write(`LEAF-projection:    persist=${leaf.inter}  created=${leaf.onlyB}  destroyed=${leaf.onlyA}\n`);
  // Cross-history collision risk: a leaf-projection key whose FULL coordKey differs across H0/H1
  // (same leaf homology, different internal id) — these are the columns born-only would needlessly
  // re-draw if it keyed on full coordKey, and the ones a leaf-projection diff would correctly keep.
  let stableLeafChurnFull = 0;
  for (const [lk, fks0] of k0.fullByLeafProj) {
    const fks1 = k1.fullByLeafProj.get(lk);
    if (fks1 && !fks0.every(f => fks1.includes(f))) stableLeafChurnFull++;
  }
  process.stdout.write(`leaf-stable columns whose FULL coordKey churned under NNI: ${stableLeafChurnFull}\n`);
}
main();
