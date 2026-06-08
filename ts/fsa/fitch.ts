/**
 * Fitch parsimony for ancestral presence/absence imputation.
 *
 * Step (D) of the initial-alignment pipeline: given an MSA and a tree,
 * impute whether each ancestral (internal) node has a residue in each
 * column (i.e. presence/absence at that column).
 *
 * Fitch's algorithm (Fitch 1971, "Toward Defining the Course of Evolution:
 * Minimum Change for a Specific Tree Topology", Systematic Zoology 20(4)):
 *   - Bottom-up pass: at each internal node, compute the set of states that
 *     minimise changes — intersection of children's sets if non-empty,
 *     else union.
 *   - Top-down pass: assign each internal node a state from its set,
 *     preferring its parent's state if the parent's state is in the node's
 *     set; otherwise pick any (here, the smaller of {0, 1}).
 *
 * For presence/absence (a binary character), this collapses to a simple
 * recursion on {gap, residue} per (column, node).
 */

import { Tree, Node, Children, GetTreeNodes } from '../tree';

export interface FitchResult {
  /** presence[col][node] = true iff `node` carries a residue at MSA column `col`. */
  presence: boolean[][];
}

/**
 * Run Fitch parsimony on a binary character (residue / gap) per MSA column.
 *
 * `leafPresence[col][leafIdx]` should be true if leaf `leafIdx` has a
 * residue in column `col` (i.e. column is not a gap for that leaf).
 *
 * `tree`/`children`/`leafNodes` describe the tree topology; `internalNodes`
 * lists the internal nodes in postorder (children before parent).  `root`
 * is the topological root for the top-down pass.
 */
export function fitchPresence(args: {
  leafPresence: boolean[][];
  leafNodes: Node[];
  internalNodes: Node[];   // postorder (children before parent)
  tree: Tree;
  root: Node;
}): FitchResult {
  const { leafPresence, leafNodes, internalNodes, tree, root } = args;
  const nCols = leafPresence.length;
  const allNodes = new Set<Node>([...leafNodes, ...internalNodes, root]);
  const nNodes = Math.max(...Array.from(allNodes)) + 1;

  // Encode states as bitmasks over {0=absent, 1=present}: bit 0 = absent, bit 1 = present.
  const ABSENT = 1, PRESENT = 2;
  const ABSENT_PRESENT = ABSENT | PRESENT;

  const stateSet: Uint8Array[] = Array.from({ length: nCols }, () => new Uint8Array(nNodes));
  // Bottom-up pass per column
  for (let col = 0; col < nCols; col++) {
    // Initialise leaves
    for (let li = 0; li < leafNodes.length; li++) {
      const n = leafNodes[li];
      stateSet[col][n] = leafPresence[col][li] ? PRESENT : ABSENT;
    }
    // Internal nodes in postorder
    for (const n of internalNodes) {
      const kids = Children(n, tree, root);
      let inter = ABSENT_PRESENT;
      let union = 0;
      for (const k of kids) {
        inter &= stateSet[col][k];
        union |= stateSet[col][k];
      }
      stateSet[col][n] = inter !== 0 ? inter : union;
    }
  }

  // Top-down: pick state at root, then propagate to children preferring
  // parent's state if it's in the child's set.
  const finalState: Uint8Array[] = Array.from({ length: nCols }, () => new Uint8Array(nNodes));
  // Build adjacency-from-root via BFS from root using `Children` (which
  // requires knowing parent direction).  In this codebase the tree is
  // undirected branches; the standard root convention is the max node id
  // and Children(tree, n) returns nodes adjacent to n via branches but
  // farther from root.  Our `internalNodes` postorder already encodes the
  // rooted direction we want.
  const preorder: Node[] = [root];
  for (let i = internalNodes.length - 1; i >= 0; i--) {
    if (internalNodes[i] !== root) preorder.push(internalNodes[i]);
  }
  // Append leaves at the end (they have no children to process)
  for (const l of leafNodes) preorder.push(l);

  for (let col = 0; col < nCols; col++) {
    // Root: pick deterministically — prefer PRESENT if available.
    const rs = stateSet[col][root];
    finalState[col][root] = (rs & PRESENT) ? PRESENT : ABSENT;
    // Propagate
    for (const parent of preorder) {
      const kids = Children(parent, tree, root);
      const parentState = finalState[col][parent];
      for (const k of kids) {
        // Skip if we haven't visited the parent yet (preorder guarantees we have)
        const childSet = stateSet[col][k];
        if (childSet & parentState) finalState[col][k] = parentState;
        else finalState[col][k] = (childSet & PRESENT) ? PRESENT : ABSENT;
      }
    }
  }

  const presence: boolean[][] = Array.from({ length: nCols }, () => new Array(nNodes).fill(false));
  for (let col = 0; col < nCols; col++) {
    for (let n = 0; n < nNodes; n++) {
      presence[col][n] = finalState[col][n] === PRESENT;
    }
  }
  return { presence };
}
