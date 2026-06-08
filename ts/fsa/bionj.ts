/**
 * BioNJ tree reconstruction from a distance matrix.
 *
 * Gascuel 1997, "BIONJ: an improved version of the NJ algorithm based on a
 * simple model of sequence data", Mol. Biol. Evol. 14(7), 685–695.
 *
 * BioNJ extends Neighbor-Joining (Saitou & Nei 1987) by tracking *variances*
 * of the entries in the distance matrix and using them to weight the
 * estimate of the merged node's distances to remaining taxa.  The variance
 * recursion is:
 *
 *   λ = 1/2 + (Σ_k v(j, k) − v(i, k)) / (2 (n − 2) v(i, j))
 *   λ = clip(λ, 0, 1)
 *   d(u, k) = λ·(d(i, k) − d(i, u)) + (1 − λ)·(d(j, k) − d(j, u))
 *   v(u, k) = λ·v(i, k) + (1 − λ)·v(j, k) − λ·(1 − λ)·v(i, j)
 *
 * where u is the merged node, and d(i, u) = (d(i, j) + r(i)/(n−2) − r(j)/(n−2)) / 2
 * with r(i) = Σ_k d(i, k).
 *
 * Output is a tree in the EvolMoves convention: branches as canonical
 * "min,max" string keys via `makeBranchKey`, branch lengths in a `Map`,
 * and node names per `nodeNames`.  Leaves are nodes 0..n−1 (matching
 * the input order); internal nodes get fresh IDs n, n+1, ...
 */

import { Real } from '../mathutil';
import { Tree, BranchKey, BranchLengthMap, Node, makeBranchKey } from '../tree';
import { NodeNameMap } from '../msa';

export interface BioNJResult {
  tree: Tree;
  branchLengths: BranchLengthMap;
  nodeNames: NodeNameMap;
}

/**
 * BioNJ on a square symmetric distance matrix.  `taxonNames[i]` is the
 * label for leaf i; internal nodes get auto-generated names "anc_{id}".
 */
export function bionj(args: {
  distances: Real[][];
  taxonNames: string[];
}): BioNJResult {
  const n = args.distances.length;
  if (n !== args.taxonNames.length) {
    throw new Error(`bionj: distance matrix size ${n} ≠ taxonNames length ${args.taxonNames.length}`);
  }
  if (n < 2) throw new Error('bionj: need at least 2 taxa');

  // Active node set (initially leaves 0..n-1).
  let active: number[] = Array.from({ length: n }, (_, i) => i);
  // Distance map: dMap[i].get(j) = d(i, j), and same for varMap.
  // We use the full n × n initial matrix and grow it with new internal nodes.
  const d = new Map<number, Map<number, Real>>();
  const v = new Map<number, Map<number, Real>>();
  for (let i = 0; i < n; i++) {
    const di = new Map<number, Real>();
    const vi = new Map<number, Real>();
    for (let j = 0; j < n; j++) {
      di.set(j, args.distances[i][j]);
      vi.set(j, args.distances[i][j]);  // BioNJ initialises variance = distance
    }
    d.set(i, di);
    v.set(i, vi);
  }

  const tree: Tree = new Set<BranchKey>();
  const branchLengths: BranchLengthMap = new Map<BranchKey, Real>();
  const nodeToName = new Map<Node, string>();
  const nameToNode = new Map<string, Node>();
  for (let i = 0; i < n; i++) {
    nodeToName.set(i as Node, args.taxonNames[i]);
    nameToNode.set(args.taxonNames[i], i as Node);
  }

  let nextId = n;

  while (active.length > 3) {
    // Compute net divergence r(i) = Σ_k d(i, k) for k in active
    const r = new Map<number, Real>();
    for (const i of active) {
      let s = 0;
      for (const k of active) if (k !== i) s += d.get(i)!.get(k)!;
      r.set(i, s);
    }
    const N = active.length;
    // Q(i, j) = (N − 2) d(i, j) − r(i) − r(j); choose pair minimising Q.
    let bestI = -1, bestJ = -1;
    let bestQ = Infinity;
    for (let a = 0; a < active.length; a++) {
      for (let b = a + 1; b < active.length; b++) {
        const i = active[a], j = active[b];
        const q = (N - 2) * d.get(i)!.get(j)! - r.get(i)! - r.get(j)!;
        if (q < bestQ) { bestQ = q; bestI = i; bestJ = j; }
      }
    }
    if (bestI < 0) throw new Error('bionj: no joinable pair found');
    const i = bestI, j = bestJ;
    const u = nextId++;
    // Branch lengths from i, j to u
    const diu = 0.5 * (d.get(i)!.get(j)! + (r.get(i)! - r.get(j)!) / (N - 2));
    const dju = d.get(i)!.get(j)! - diu;
    // Clip to ≥ 0 (BioNJ allows negative; for our pipeline we clip)
    const diuClip = Math.max(0, diu);
    const djuClip = Math.max(0, dju);
    tree.add(makeBranchKey(i, u));
    tree.add(makeBranchKey(j, u));
    branchLengths.set(makeBranchKey(i, u), diuClip);
    branchLengths.set(makeBranchKey(j, u), djuClip);
    nodeToName.set(u as Node, `anc_${u}`);
    nameToNode.set(`anc_${u}`, u as Node);

    // λ for variance-weighted merging
    let lamSum = 0;
    for (const k of active) {
      if (k === i || k === j) continue;
      lamSum += v.get(j)!.get(k)! - v.get(i)!.get(k)!;
    }
    let lam = 0.5;
    const vij = v.get(i)!.get(j)!;
    if (vij > 0 && N > 2) {
      lam = 0.5 + lamSum / (2 * (N - 2) * vij);
      lam = Math.min(1, Math.max(0, lam));
    }

    // d(u, k) = λ(d(i, k) − d(i, u)) + (1 − λ)(d(j, k) − d(j, u))
    // v(u, k) = λ v(i, k) + (1 − λ) v(j, k) − λ(1 − λ) v(i, j)
    const du = new Map<number, Real>();
    const vu = new Map<number, Real>();
    du.set(u, 0); vu.set(u, 0);
    for (const k of active) {
      if (k === i || k === j) continue;
      const duk = lam * (d.get(i)!.get(k)! - diu) + (1 - lam) * (d.get(j)!.get(k)! - dju);
      const vuk = lam * v.get(i)!.get(k)! + (1 - lam) * v.get(j)!.get(k)! - lam * (1 - lam) * vij;
      du.set(k, Math.max(0, duk));
      vu.set(k, Math.max(0, vuk));
      d.get(k)!.set(u, Math.max(0, duk));
      v.get(k)!.set(u, Math.max(0, vuk));
    }
    d.set(u, du);
    v.set(u, vu);

    // Remove i and j from active
    active = active.filter(x => x !== i && x !== j);
    active.push(u);
  }

  // Final cleanup: 3 (or 2) remaining active nodes — connect via a single
  // internal "root" node.
  if (active.length === 3) {
    const [a, b, c] = active;
    const u = nextId++;
    const dab = d.get(a)!.get(b)!;
    const dac = d.get(a)!.get(c)!;
    const dbc = d.get(b)!.get(c)!;
    const dau = Math.max(0, 0.5 * (dab + dac - dbc));
    const dbu = Math.max(0, 0.5 * (dab + dbc - dac));
    const dcu = Math.max(0, 0.5 * (dac + dbc - dab));
    tree.add(makeBranchKey(a, u));
    tree.add(makeBranchKey(b, u));
    tree.add(makeBranchKey(c, u));
    branchLengths.set(makeBranchKey(a, u), dau);
    branchLengths.set(makeBranchKey(b, u), dbu);
    branchLengths.set(makeBranchKey(c, u), dcu);
    nodeToName.set(u as Node, `anc_${u}`);
    nameToNode.set(`anc_${u}`, u as Node);
  } else if (active.length === 2) {
    // Two leaves — single branch between them, half-distance each (no internal node)
    const [a, b] = active;
    const dab = d.get(a)!.get(b)!;
    tree.add(makeBranchKey(a, b));
    branchLengths.set(makeBranchKey(a, b), Math.max(0, dab));
  }

  return { tree, branchLengths, nodeNames: { nodeToName, nameToNode } };
}
