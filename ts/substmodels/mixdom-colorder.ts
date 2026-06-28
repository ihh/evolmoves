/**
 * MixDom canonical column order (`\secref{mixdom-colorder}` in `doc/tex/main.tex`).
 *
 * MixDom's O(L^2) partition Forward is column-order sensitive — an inserted column is scored under
 * whichever contiguous domain block it falls in — so the target consumes a SPECIFIC column order.
 * That order is the alignment's chain order (the left-to-right order columns occur in), a linearisation
 * of the alignment's partial order, with the two residual freedoms resolved canonically:
 *
 *  - **within a gap on a branch** `u→w`: the relative order of `u`'s deletions and `w`'s insertions is
 *    the order of the `D`/`I` steps in that branch's state path ψ_{u→w} (the indel-ordering auxiliary).
 *    This is what assigns an inserted column to a domain (Ian's DIDDD vs DDDID), so ψ is sampled and
 *    the chain marginalises it.
 *  - **between insertions on different branches** not ordered by homology: the inserting branch's index
 *    in a preorder/postorder traversal under CANONICAL CHILD ORDER (a node's children ranked by the
 *    least leaf LABEL in each child's subtree).  Leaf labels are the observed data — they do not
 *    renumber and they round-trip through serialisation — so the order is invariant under node
 *    relabelling and save/reload (Ian's stability requirement), unlike `BuildMSA`'s `Tree`-Set /
 *    max-node ordering.
 *
 * This is `BuildMSA`'s exact column-emission mechanics (`history.ts`) with two surgical changes:
 * (1) each branch's state path comes from ψ (a {@link BranchPaths}) rather than `MostProbableStatePath`
 * (which hardcodes all-insertions-before-all-deletions and ignores ψ); (2) the leader-selection
 * traversal uses a leaf-label-ordered postorder rather than the `Tree`-Set postorder.  The column SET
 * (homology classes + per-column node membership) is order-independent and identical to `BuildMSA`'s;
 * only the column ORDER changes.
 */
import { Node, Tree, parseBranch, GetTreeNodes, Anc, Desc, Children } from '../tree';
import { History } from '../history';
import { MSAColumn } from '../msa';
import { SeqPos } from '../sequence';
import { BranchPaths } from '../mcmc';

// SMIDE state indices (the `SmideStateIndex` const enum is erased under swc — use literals).
const ST_I = 2, ST_M = 1, ST_D = 3, ST_E = 4, ST_S = 0;

/** Least descendant-leaf label per node (bottom-up), defining the canonical child order.  A node's
 *  children are ranked by this key; since sibling subtrees have disjoint leaf sets it is a strict total
 *  order, and it depends only on the rooted topology and the observed leaf labels. */
function leastLeafLabels(tree: Tree, root: Node, nodeToName: Map<Node, string>): Map<Node, string> {
  const least = new Map<Node, string>();
  const visit = (n: Node): string => {
    const kids = Children(n, tree, root);
    if (kids.length === 0) {                       // leaf (no children away from root)
      const nm = nodeToName.get(n) ?? String(n);
      least.set(n, nm);
      return nm;
    }
    let best: string | undefined;
    for (const c of kids) { const cm = visit(c); if (best === undefined || cm < best) best = cm; }
    least.set(n, best!);
    return best!;
  };
  visit(root);
  return least;
}

/** Postorder traversal with children visited in canonical (least-leaf-label) order. */
function leafLabelPostorder(tree: Tree, root: Node, least: Map<Node, string>): Node[] {
  const out: Node[] = [];
  const cmp = (a: Node, b: Node) => {
    const la = least.get(a)!, lb = least.get(b)!;
    return la < lb ? -1 : la > lb ? 1 : 0;
  };
  const visit = (n: Node) => {
    for (const c of Children(n, tree, root).slice().sort(cmp)) visit(c);
    out.push(n);
  };
  visit(root);
  return out;
}

/**
 * Build the MixDom canonical column order (`\secref{mixdom-colorder}`) for a history under the
 * within-gap ordering ψ (`ordering`).  Returns the columns as {@link MSAColumn}s in chain order.
 *
 * Mirrors `BuildMSA` exactly except the per-branch state paths come from `ordering` (oriented
 * ancestor→descendant via `BranchPaths.get`) and the leader-selection postorder is leaf-label-ordered.
 * `ordering` must supply a path for every branch (the indel-ordering plugin seeds it for all branches).
 */
export function mixdomColumnOrder(history: History, ordering: BranchPaths): MSAColumn[] {
  const { tree, seqLen, nodeName } = history;
  if (tree.size === 0) return [];

  const allNodes = GetTreeNodes(tree);
  const rootNode = Math.max(...allNodes);

  const least = leastLeafLabels(tree, rootNode, nodeName.nodeToName);
  const postorderNodes = leafLabelPostorder(tree, rootNode, least);

  // Per-node state path: root row is all-insertions; each branch's path is ψ oriented parent→child.
  const statePath = new Map<Node, number[]>();
  statePath.set(rootNode, [ST_S, ...Array(seqLen.get(rootNode)!).fill(ST_I), ST_E]);
  for (const branchKey of tree) {
    const branch = parseBranch(branchKey);
    const m = Anc(branch, rootNode, tree);
    const n = Desc(branch, rootNode, tree);
    const path = ordering.get(m, n);
    if (path === undefined) {
      throw new Error(`mixdomColumnOrder: ψ ('indel.ordering') has no path for branch ${m}→${n}; the indel-ordering plugin must seed every branch.`);
    }
    statePath.set(n, path as number[]);
  }

  const j = new Map<Node, SeqPos>();   // residue cursor per node
  const k = new Map<Node, SeqPos>();   // state-path cursor per node
  for (const node of allNodes) { j.set(node, 0); k.set(node, 0); }

  const columns: MSAColumn[] = [];
  while (statePath.get(rootNode)![k.get(rootNode)!] !== ST_E) {
    let leader = rootNode;
    for (const n of postorderNodes) {
      if (statePath.get(n)![k.get(n)! + 1] === ST_I) { leader = n; break; }
    }
    const column: MSAColumn = new Map();
    const stack: Node[] = [leader];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      k.set(cur, k.get(cur)! + 1);
      const state = statePath.get(cur)![k.get(cur)!];
      if (state === ST_M || state === ST_I) {
        column.set(cur, j.get(cur)!);
        j.set(cur, j.get(cur)! + 1);
      }
      if (state !== ST_D) {
        for (const child of Children(cur, tree, rootNode)) stack.push(child);
      }
    }
    if (column.size > 0) columns.push(column);
  }
  return columns;
}
