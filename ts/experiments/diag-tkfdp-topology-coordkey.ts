/**
 * #230 design probe — does the born-only column diff (over `columnCoordsKey`) survive a TOPOLOGY
 * change, or does an NNI re-number internal nodes enough that columns whose LEAF homology is
 * unchanged still read as created+destroyed?
 *
 * canonicalizeTree assigns LEAF ids by name (topology-stable) but INTERNAL ids by post-order from
 * the root (topology-dependent).  This isolates exactly that: take ONE history's MSA columns and key
 * each TWICE — under the original tree's canon and under an NNI'd tree's canon (SAME node objects,
 * only internal canonical ids shift).  No realign / new pairwise alignments needed: the question is
 * purely whether the canonicalization shift churns the coord keys of identical-homology columns.
 * Reports FULL-coordKey persistence vs LEAF-only-projection persistence across the two canons.
 */
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { GetTreeNodes, parseBranch, makeBranchKey, Node, Tree } from '../tree';
import { canonicalizeTree, columnCoordsKey } from '../cache/canonical-hash';
import { ColumnNodes } from '../msa';
import { MSAColumn } from '../msa';
import { Alphabet } from '../sequence';

const bin: Alphabet = ['0', '1'];

function leafSetOf(tree: Tree): Set<Node> {
  const deg = new Map<Node, number>();
  for (const bk of tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
  const s = new Set<Node>();
  for (const [n, d] of deg) if (d === 1) s.add(n);
  return s;
}

/** An NNI on the tree alone (same node objects): swap a child of u with a child of v across an
 *  internal edge (u,v).  Returns the new branch-key set. */
function nniTree(tree: Tree): Tree {
  const adj = new Map<Node, Node[]>();
  for (const bk of tree) { const [u, v] = parseBranch(bk); (adj.get(u) ?? adj.set(u, []).get(u)!).push(v); (adj.get(v) ?? adj.set(v, []).get(v)!).push(u); }
  const internal = [...adj].filter(([, ns]) => ns.length >= 3).map(([n]) => n);
  for (const u of internal) for (const v of adj.get(u)!) {
    if ((adj.get(v)?.length ?? 0) >= 3) {
      const a = adj.get(u)!.find(x => x !== v)!;
      const b = adj.get(v)!.find(x => x !== u)!;
      const t = new Set(tree);
      t.delete(makeBranchKey(u, a)); t.delete(makeBranchKey(v, b));
      t.add(makeBranchKey(u, b)); t.add(makeBranchKey(v, a));
      return t;
    }
  }
  throw new Error('no internal edge for NNI');
}

function keysFor(msa: MSAColumn[], canon: Map<Node, number>, leafSet: Set<Node>):
    { full: Set<string>; leafProj: Set<string>; fullByLeaf: Map<string, Set<string>> } {
  const full = new Set<string>();
  const leafProj = new Set<string>();
  const fullByLeaf = new Map<string, Set<string>>();
  for (const col of msa) {
    const fk = columnCoordsKey(col, canon);
    full.add(fk);
    const leafCoords = new Map<Node, number>();
    for (const n of ColumnNodes(col)) if (leafSet.has(n)) leafCoords.set(n, col.get(n) as number);
    const lk = columnCoordsKey(leafCoords, canon);   // leaf canon ids are name-stable across topologies
    leafProj.add(lk);
    if (!fullByLeaf.has(lk)) fullByLeaf.set(lk, new Set());
    fullByLeaf.get(lk)!.add(fk);
  }
  return { full, leafProj, fullByLeaf };
}

function interOnly(a: Set<string>, b: Set<string>): { inter: number; onlyA: number; onlyB: number } {
  let inter = 0, onlyA = 0, onlyB = 0;
  for (const x of a) (b.has(x) ? inter++ : onlyA++);
  for (const x of b) if (!a.has(x)) onlyB++;
  return { inter, onlyA, onlyB };
}

function main() {
  const newick = '(((A:0.3,B:0.3)P:0.2,C:0.3)Q:0.2,(D:0.3,E:0.3)R:0.2)S;';
  const h0: History = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '0101'], ['C', '0110'], ['D', '1010'], ['E', '1001'],
    ['P', '0101'], ['Q', '0101'], ['R', '1010'], ['S', '0101'],
  ]), bin).history;

  const msa = BuildMSA(h0);                              // the SAME columns keyed under two canons
  const nodes = Array.from(GetTreeNodes(h0.tree));
  const root = nodes[nodes.length - 1];
  const leafSet = leafSetOf(h0.tree);

  const canon0 = canonicalizeTree(h0.tree, root, h0.nodeName?.nodeToName);
  const tree1 = nniTree(h0.tree);
  const canon1 = canonicalizeTree(tree1, root, h0.nodeName?.nodeToName);

  const k0 = keysFor(msa, canon0, leafSet);
  const k1 = keysFor(msa, canon1, leafSet);

  const full = interOnly(k0.full, k1.full);
  const leaf = interOnly(k0.leafProj, k1.leafProj);
  process.stdout.write(`columns=${msa.length}\n`);
  process.stdout.write(`FULL coordKey across canon0/canon1:  persist=${full.inter} churn(only0=${full.onlyA}, only1=${full.onlyB})\n`);
  process.stdout.write(`LEAF-projection across canon0/canon1: persist=${leaf.inter} churn(only0=${leaf.onlyA}, only1=${leaf.onlyB})\n`);
  // canonical id maps, for eyeballing which internal ids moved
  const idLine = (canon: Map<Node, number>) => [...canon].sort((a, b) => a[1] - b[1])
    .map(([n, id]) => `${h0.nodeName?.nodeToName?.get(n) ?? n}=${id}`).join(' ');
  process.stdout.write(`canon0: ${idLine(canon0)}\n`);
  process.stdout.write(`canon1: ${idLine(canon1)}\n`);
}
main();
