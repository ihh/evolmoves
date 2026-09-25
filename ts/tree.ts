// tree.ts

import { Integer, Real } from './mathutil';

/**
 * Represents a node in a phylogenetic tree as a nonnegative integer index.
 */
export type Node = Integer; // Node is represented as a nonnegative integer index

/**
 * Represents an undirected branch as a pair of nodes.
 */
export type Branch = [Node, Node];

// We need maps from branches to some objects (branch lengths & pairwise alignments).
// For these maps, we require that the branches are in canonical form, i.e., (i,j) where i < j.
//
// Encoding: a BranchKey is a packed JS number, `lo * 2^26 + hi` where `lo =
// min(i, j)` and `hi = max(i, j)`.  IEEE-754 doubles can represent integers
// exactly up to 2^53, so 26 bits per node (67M nodes per side) leaves
// comfortable headroom.  Numbers are value-equal Map/Set keys with hashing
// proportional to one float compare — far cheaper than the previous "i,j"
// string keys whose parse cost dominated MCMC wall-clock at small leaf
// counts (profile 2026-06-04: parseBranch ~22% of CPU).
//
// The branded `BranchKey` type prevents arithmetic on keys at compile
// time; if you need the components, call `parseBranch`.

const NODE_BITS = 26;
const NODE_SHIFT = 1 << NODE_BITS;     // 67108864
const NODE_MASK = NODE_SHIFT - 1;      // 67108863
const NODE_MAX = NODE_MASK;            // max node index supported

/**
 * Packed-integer representation of an undirected branch in canonical
 * form (smaller node first).  Two branches are equal iff their packed
 * integers compare equal — works directly as a Map/Set key.
 */
export type BranchKey = number & { readonly __branchKeyBrand: unique symbol };

/**
 * Represents a phylogenetic tree as a set of canonical-form branches.
 */
export type Tree = Set<BranchKey>; // A Tree is a set of canonical-form Branches

/**
 * Represents the length of a branch, often interpreted as evolutionary time.
 */
export type BranchLength = Real; // Length of a branch, often interpreted as time

/**
 * Maps branch keys to their corresponding branch lengths.
 */
export type BranchLengthMap = Map<BranchKey, BranchLength>; // Maps BranchKey to branch length

/**
 * Returns the canonical packed-integer representation of an unordered
 * branch.  Smaller node index becomes the high-order bits, so two
 * branches `(i,j)` and `(j,i)` produce the same key.
 *
 * @param i First node (must be in [0, 2^26-1])
 * @param j Second node (must be in [0, 2^26-1])
 * @returns Packed-integer BranchKey
 */
export function makeBranchKey(i: Node, j: Node): BranchKey {
  const lo = i < j ? i : j;
  const hi = i < j ? j : i;
  // Bounds are checked once per construction; the alternative would be to
  // silently truncate, which can mask phylogenetic-tree-construction bugs.
  if (lo < 0 || hi > NODE_MAX || !Number.isInteger(lo) || !Number.isInteger(hi)) {
    throw new Error(`makeBranchKey: node indices must be integers in [0, ${NODE_MAX}]; got (${i}, ${j})`);
  }
  return (lo * NODE_SHIFT + hi) as BranchKey;
}

/**
 * Decodes a BranchKey into its node-index components.
 *
 * @param b Packed BranchKey
 * @returns Branch tuple [lo, hi] where lo < hi
 */
export function parseBranch(b: BranchKey): Branch {
  const lo = Math.floor(b / NODE_SHIFT);
  const hi = b - lo * NODE_SHIFT;
  return [lo, hi];
}

/**
 * Serialise a BranchKey to a human-readable string `"lo,hi"`.  Used at
 * IO boundaries (JSON snapshots, debug output) where the packed integer
 * would be cryptic.  Inverse: `deserializeBranchKey`.
 */
export function serializeBranchKey(b: BranchKey): string {
  const lo = Math.floor(b / NODE_SHIFT);
  const hi = b - lo * NODE_SHIFT;
  return `${lo},${hi}`;
}

/**
 * Parse a `"lo,hi"` string back into a BranchKey.  Inverse of
 * `serializeBranchKey`.  Tolerates either order of the two integers
 * (re-canonicalises).
 */
export function deserializeBranchKey(s: string): BranchKey {
  const [i, j] = s.split(',').map(Number);
  return makeBranchKey(i, j);
}

/**
 * Calculates the degree (number of incident branches) of a node in a tree.
 * 
 * In phylogenetic contexts, leaf nodes typically have degree 1,
 * while internal nodes in binary trees have degree 3.
 * 
 * @param n The node whose degree to calculate
 * @param T The tree
 * @returns The degree of node n
 */
export function degree(n: Node, T: Tree): Integer {
  let d = 0;
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (i === n || j === n) d++;
  }
  return d;
}

/**
 * Extracts all nodes present in a tree.
 * 
 * @param T The tree
 * @returns A set containing all nodes in the tree
 */
export function GetTreeNodes(T: Tree): Set<Node> {
  const nodes = new Set<Node>();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    nodes.add(i);
    nodes.add(j);
  }
  // CANONICAL (ascending-id) iteration order — NOT tree-Set-insertion order.  A checkpoint→cigartree→
  // History round trip rebuilds the tree Set in a DIFFERENT insertion order, so any consumer that reads
  // `[...GetTreeNodes(t)][k]` / `.values().next()` (e.g. the Felsenstein root `nodes[last]`) or accumulates
  // floats in this order gets a DIFFERENT result after resume — the checkpoint-resume-safety bug class
  // ([[checkpoint-resume-safety-class]]).  Sorting here makes the order a pure function of CONTENT, so every
  // such consumer is resume-safe by construction.  (2026-07-15.)  For a root, prefer `canonicalRoot(T)`.
  return new Set([...nodes].sort((a, b) => a - b));
}

/**
 * A STABLE, content-determined "arbitrary" root node for a tree.
 *
 * Felsenstein pruning is root-INDEPENDENT for a reversible rate matrix (the pulley
 * principle), so any node may serve as the peel root — but the CHOICE must be a pure
 * function of tree CONTENT, never of `Tree`-Set iteration order.  Selecting a root by
 * position — `[...GetTreeNodes(T)][k]`, `nodes[nodes.length - 1]`, `set.values().next()` —
 * reads Set INSERTION order, which a checkpoint→cigartree→History round trip permutes, so
 * the SAME history picks a DIFFERENT root after resume.  Reversibility makes the likelihood
 * VALUE root-independent only in exact arithmetic; in floating point the two rootings differ
 * at the ULP, and with a tight realignment envelope that ULP amplifies into a divergent
 * sampled trajectory — the checkpoint-resume-safety bug class ([[checkpoint-resume-safety-class]]).
 *
 * **Contract:** returns the maximum node id in `T` — deterministic, O(#branches), independent
 * of how the `Tree` Set was built.  Throws on an empty tree (no nodes to root at).  Callers
 * that want a degree≥2 (internal) root should still find one explicitly and fall back to this.
 *
 * Use this at EVERY "pick a root" site instead of a positional read; that makes the
 * resume-safety invariant legible and greppable, and lets a guard flag positional roots.
 */
export function canonicalRoot(T: Tree): Node {
  let root = -1;
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (i > root) root = i;
    if (j > root) root = j;
  }
  if (root < 0) throw new Error('canonicalRoot: empty tree has no nodes to root at');
  return root;
}

/** `canonicalRoot` for a pre-computed node collection (same stable-maximum-id contract). */
export function canonicalRootOf(nodes: Iterable<Node>): Node {
  let root = -1;
  for (const n of nodes) if (n > root) root = n;
  if (root < 0) throw new Error('canonicalRootOf: no nodes to root at');
  return root;
}

/**
 * Cached directed topology of a Tree, computed once per `(Tree, root)`
 * pair via `getDirectedTopology` and reused across all navigation calls
 * (Children, Parent, Descendants, ...).
 *
 * Profile (2026-06-04) showed the un-cached `buildDirectedMap`
 * accounted for ~16 % of MCMC CPU; combined with the prior O(N) full
 * BFS per `Children`/`Parent` call, the per-iteration overhead
 * dominated at small leaf counts.
 */
export interface DirectedTopology {
  children: Map<Node, Node[]>;
  parent: Map<Node, Node>;
}

/**
 * Per-Tree, per-root cache of the directed topology.  `WeakMap` keyed
 * by the `Tree` (Set) so cache entries vanish when the tree is GC'd.
 * Trees are effectively immutable in this codebase (history mutations
 * return new Tree objects; in-place `.add` happens only during initial
 * construction, before the Tree is used elsewhere), so the cache
 * doesn't need invalidation.
 */
const _directedCache = new WeakMap<Tree, Map<Node, DirectedTopology>>();

function computeDirectedTopology(T: Tree, root: Node): DirectedTopology {
  if (typeof root !== 'number' || !Number.isInteger(root) || root < 0) {
    throw new Error("Root must be a nonnegative integer Node");
  }
  const children = new Map<Node, Node[]>();
  const parent = new Map<Node, Node>();
  if (T.size > 0) {
    const adj = new Map<Node, Node[]>();
    for (const b of T) {
      const [i, j] = parseBranch(b);
      if (!adj.has(i)) adj.set(i, []);
      if (!adj.has(j)) adj.set(j, []);
      adj.get(i)!.push(j);
      adj.get(j)!.push(i);
    }
    // CANONICAL (ascending node-id) adjacency — a CONTENT-derived order, NOT the tree-Set
    // (branch-insertion) order.  The DFS below emits each node's `children` in this adjacency
    // order, so the Felsenstein/CLV child-iteration order (via Children → parentToChildrenMap)
    // becomes a pure function of tree CONTENT, not build history.  This (a) removes a latent
    // resume/platform-nondeterminism (a checkpoint round-trip or a different JS Set order could
    // otherwise reorder a ≥3-child node's CLV product, shifting the f64 by ~1e-15 and — for the
    // likelihood-weighted attachment score — potentially flipping a selection), and (b) matches
    // the Rust `directed_topology` (rust/src/tree.rs) child order BYTE-FOR-BYTE, so the ported
    // engine's peels are bit-identical (not merely machine-precision) at internal-rooted trees
    // (e.g. the carried-CLV scorer's degree-3 T′ root).  Likelihood is child-order-invariant, so
    // this only re-labels the summation order (DB-neutral; decision-preserving).
    for (const list of adj.values()) list.sort((a, b) => a - b);

    const stack: Node[] = [root];
    const visited = new Set<Node>([root]);
    while (stack.length) {
      const n = stack.pop()!;
      const neighbours = adj.get(n);
      if (!neighbours) continue;  // root may not be in the tree
      for (const neighbor of neighbours) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          parent.set(neighbor, n);
          if (!children.has(n)) children.set(n, []);
          children.get(n)!.push(neighbor);
          stack.push(neighbor);
        }
      }
    }
  }
  return { children, parent };
}

/**
 * Returns the cached directed topology for `(T, root)`, computing
 * it on first access.  Exported for callers that need both
 * `children` and `parent` in one access (cheaper than two separate
 * `Children` / `Parent` calls even with the cache).
 */
export function getDirectedTopology(T: Tree, root: Node): DirectedTopology {
  let byRoot = _directedCache.get(T);
  if (!byRoot) {
    byRoot = new Map();
    _directedCache.set(T, byRoot);
  }
  let topo = byRoot.get(root);
  if (!topo) {
    topo = computeDirectedTopology(T, root);
    byRoot.set(root, topo);
  }
  return topo;
}

/**
 * Returns the children of a node in a rooted tree.
 *
 * @param n The node whose children to find
 * @param T The tree
 * @param root The root node
 * @returns Array of child nodes
 */
export function Children(n: Node, T: Tree, root: Node): Node[] {
  return getDirectedTopology(T, root).children.get(n) || [];
}

/**
 * Returns the parent of a node in a rooted tree.
 *
 * @param n The node whose parent to find
 * @param T The tree
 * @param root The root node
 * @returns The parent node, or null if n is the root
 */
export function Parent(n: Node, T: Tree, root: Node): Node | null {
  const p = getDirectedTopology(T, root).parent.get(n);
  return typeof(p) === 'undefined' ? null : p;
}

/**
 * Returns all descendants of a node in a rooted tree.
 * 
 * Performs a depth-first traversal to collect all nodes in the subtree rooted at n.
 * The result includes n itself.
 * 
 * @param n The root node of the subtree
 * @param T The tree
 * @param root The root of the entire tree
 * @returns Set of all descendant nodes (including n)
 */
export function Descendants(n: Node, T: Tree, root: Node): Set<Node> {
  const directed = getDirectedTopology(T, root).children;
  const result = new Set<Node>();
  const stack: Node[] = [n];
  while (stack.length) {
    const current = stack.pop()!;
    result.add(current);
    for (const child of directed.get(current) || []) {
      stack.push(child);
    }
  }
  return result;
}

/**
 * Returns all leaf nodes descended from a given node.
 * 
 * A leaf node is defined as having degree 1 (connected to only one other node).
 * 
 * @param n The root node of the subtree
 * @param T The tree
 * @param root The root of the entire tree
 * @returns Set of all leaf nodes in the subtree rooted at n (in the `root` orientation)
 */
export function Leaves(n: Node, T: Tree, root: Node): Set<Node> {
  // The subtree below `n` is `Descendants(n, T, root)` — the `root` orientation.  (Passing
  // `n` as the root would re-root the traversal AT `n` and return EVERY leaf of the tree.)
  const descendants = Descendants(n, T, root);
  const result = new Set<Node>();
  for (const m of descendants) {
    if (degree(m, T) === 1) result.add(m);
  }
  return result;
}

/**
 * The most-recent common ancestor of a node set `S` in the tree rooted at `root`:
 * the deepest node whose descendant set (in the `root`-orientation) contains all of `S`.
 *
 * Walks up from an arbitrary member of `S` via {@link Parent} until the node's
 * `Descendants` superset-covers `S`.  `S` must be non-empty and every member must be a
 * node of `T`.  For a single-node `S` the MRCA is that node.  (Rooted notion: the MRCA
 * of a leaf set is `root`-dependent, matching the rooted-clade constraint of `\secref{pluggableattach}`.)
 *
 * @param S     the node (typically leaf) set.
 * @param T     the tree.
 * @param root  the root of the tree.
 * @returns the MRCA node.
 */
export function mrca(S: Set<Node>, T: Tree, root: Node): Node {
  if (S.size === 0) throw new Error('mrca: empty node set');
  const start = S.values().next().value as Node;
  let node = start;
  // Climb until Descendants(node) ⊇ S.
  for (;;) {
    const desc = Descendants(node, T, root);
    let covers = true;
    for (const s of S) if (!desc.has(s)) { covers = false; break; }
    if (covers) return node;
    const parent = Parent(node, T, root);
    if (parent === null || parent === undefined) return node;   // reached root
    node = parent;
  }
}

/**
 * Whether the leaf set `S` is *monophyletic* (a clade) in the tree rooted at `root`:
 * some node's leaf-descendant set equals `S` exactly.  Equivalently, the MRCA of `S` has
 * no leaf descendants outside `S`.  (`\eqref{eq:monophyly}` / `\secref{pluggableattach}`.)
 *
 * @param S     the leaf set (each member should be a leaf of `T`; membership is by node id).
 * @param T     the tree.
 * @param root  the root of the tree.
 */
export function isMonophyletic(S: Set<Node>, T: Tree, root: Node): boolean {
  if (S.size === 0) return true;                       // vacuously a clade
  const lm = Leaves(mrca(S, T, root), T, root);        // root-oriented leaf descendants of the MRCA
  if (lm.size !== S.size) return false;                // MRCA subtends extra leaves ⇒ not a clade
  for (const s of S) if (!lm.has(s)) return false;     // (defensive; lm ⊇ S already holds)
  return true;
}

/**
 * Returns the ancestor node of a directed branch.
 * 
 * Given a branch [i,j], determines which node is the ancestor based on the tree structure.
 * 
 * @param b The branch
 * @param root The root of the tree
 * @param T The tree
 * @returns The ancestor node of the branch
 */
export function Anc(b: Branch, root: Node, T: Tree): Node {
  const [i, j] = b;
  const parent = Parent(j, T, root);
  return parent === i ? i : j;
}

/**
 * Returns the descendant node of a directed branch.
 * 
 * Given a branch [i,j], determines which node is the descendant based on the tree structure.
 * 
 * @param b The branch
 * @param root The root of the tree
 * @param T The tree
 * @returns The descendant node of the branch
 */
export function Desc(b: Branch, root: Node, T: Tree): Node {
  const [i, j] = b;
  const parent = Parent(j, T, root);
  return parent === i ? j : i;
}

/**
 * Returns the branches that are internal to a given set of nodes.
 * 
 * This function extracts the subtree induced by a set of nodes,
 * including only branches where both endpoints are in the node set.
 * 
 * @param r The set of nodes defining the subtree
 * @param T The full tree
 * @returns The set of branches internal to the subtree
 */
export function SubtreeBranches(r: Set<Node>, T: Tree): Tree {
  const result: Tree = new Set();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (r.has(i) && r.has(j)) result.add(b);
  }
  return result;
}

/**
 * Finds the root node of a subtree within a larger tree.
 * 
 * The subtree root is the node in the given set that is closest to the tree root.
 * 
 * @param r The set of nodes defining the subtree
 * @param root The root of the full tree
 * @param T The tree
 * @returns The root node of the subtree
 * @throws Error if no node in r is reachable from root
 */
export function SubtreeRoot(r: Set<Node>, root: Node, T: Tree): Node {
  const parents = new Map<Node, Node>();
  const adj = new Map<Node, Node[]>();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (!adj.has(i)) adj.set(i, []);
    if (!adj.has(j)) adj.set(j, []);
    adj.get(i)!.push(j);
    adj.get(j)!.push(i);
  }
  const visited = new Set<Node>([root]);
  const queue = [root];
  while (queue.length) {
    const n = queue.shift()!;
    if (r.has(n)) return n;
    for (const neighbor of adj.get(n)!) {
      if (!visited.has(neighbor)) {
        visited.add(neighbor);
        parents.set(neighbor, n);
        queue.push(neighbor);
      }
    }
  }
  throw new Error("No node in r reachable from root");
}

/**
 * Performs a postorder traversal of a tree.
 * 
 * Returns nodes in postorder: children are visited before their parents.
 * This ordering is useful for bottom-up algorithms like computing likelihoods.
 * 
 * @param T The tree
 * @param root The root node
 * @returns Array of nodes in postorder
 */
export function postorderTraversal(T: Tree, root: Node): Node[] {
  const result: Node[] = [];
  const visited = new Set<Node>();

  function dfs(node: Node) {
    visited.add(node);
    for (const child of Children(node, T, root)) {
      if (!visited.has(child)) {
        dfs(child);
      }
    }
    result.push(node);
  }

  dfs(root);
  return result;
}

/**
 * Parses a Newick-format string into a tree structure.
 * 
 * The Newick format is a standard way to represent phylogenetic trees as parenthesized strings.
 * This function handles branch lengths, node names, and internal nodes robustly.
 * Node indices start at 0, and the function returns both the tree structure and metadata.
 * 
 * @param newick The Newick-format string to parse
 * @returns An object containing:
 *   - tree: The parsed tree structure
 *   - branchLengths: Map from branches to their lengths
 *   - nodeNames: Array mapping node indices to their names
 */
export function parseNewick(newick: string): { tree: Tree, branchLengths: BranchLengthMap, nodeNames: string[] } {
  let nodeId = 0;
  const nameToId = new Map<string, Node>();
  const idToName: string[] = [];
  type NodeInfo = { id: Node, name: string, parent: Node | null, length: Real | null };
  const nodes: NodeInfo[] = [];
  // Stack: { id, name, lengthToParent }
  const stack: Array<{ id: Node, name: string, length: Real | null }> = [];
  let pos = 0;
  let unnamedInternal = 0;

  function nextToken() {
    let s = '';
    while (pos < newick.length && /[\s]/.test(newick[pos])) pos++;
    if (pos >= newick.length) return null;
    const c = newick[pos];
    if (c === '(' || c === ')' || c === ',' || c === ':' || c === ';') {
      pos++;
      return c;
    }
    while (pos < newick.length && !/[\s():;,]/.test(newick[pos])) {
      s += newick[pos++];
    }
    return s;
  }

  function getNodeId(name: string): Node {
    if (nameToId.has(name)) return nameToId.get(name)!;
    const id = nodeId++;
    nameToId.set(name, id);
    idToName[id] = name;
    return id;
  }

  let token;
  while ((token = nextToken()) !== null) {
    if (token === '(') {
      // Start a new internal node (marker)
      stack.push({ id: -1, name: '', length: null });
    } else if (token === ',') {
      continue;
    } else if (token === ')') {
      // End of a subtree: may be followed by name and/or length
      let name: string | null = null;
      let length: Real | null = null;
      let peek = nextToken();
      if (peek && peek !== ':' && peek !== ',' && peek !== ')' && peek !== ';') {
        name = peek;
        peek = nextToken();
      }
      if (peek === ':') {
        const lenStr = nextToken();
        length = lenStr ? parseFloat(lenStr) : null;
      } else if (peek) {
        pos -= peek.length;
      }
      if (!name) name = `*${++unnamedInternal}`;
      const id = getNodeId(name);
      // Pop children from stack until we reach the start of this group
      const children: Array<{ id: Node, name: string, length: Real | null }> = [];
      while (stack.length && stack[stack.length - 1].id !== -1) {
        const child = stack.pop()!;
        children.push(child);
      }
      // Pop the marker for this group
      stack.pop();
      // Add this internal node
      nodes[id] = { id, name, parent: null, length };
      // Attach children to this node
      for (const child of children) {
        if (nodes[child.id]) {
          nodes[child.id].parent = id;
          nodes[child.id].length = child.length;
        }
      }
      // Push this node onto the stack for possible parent
      stack.push({ id, name, length });
    } else if (token === ':') {
      // Should never occur here; skip
      continue;
    } else if (token === ';') {
      continue;
    } else {
      // token is a leaf name, may be followed by :length
      let name = token;
      let length: Real | null = null;
      let peek = nextToken();
      if (peek === ':') {
        const lenStr = nextToken();
        length = lenStr ? parseFloat(lenStr) : null;
      } else if (peek) {
        pos -= peek.length;
      }
      const id = getNodeId(name);
      nodes[id] = { id, name, parent: null, length };
      stack.push({ id, name, length });
    }
  }
  // The root is the only node left on the stack
  if (stack.length === 1) {
    const root = stack[0];
    nodes[root.id] = { ...nodes[root.id], parent: null, length: null };
  }

  // Build Tree and BranchLengths
  const tree: Tree = new Set();
  const branchLengths: BranchLengthMap = new Map();
  for (const node of nodes) {
    if (node && node.parent !== null) {
      tree.add(makeBranchKey(node.id, node.parent));
      if (node.length !== null) {
        branchLengths.set(makeBranchKey(node.id, node.parent), node.length);
      }
    }
  }
  return { tree, branchLengths, nodeNames: idToName };
}

/**
 * Converts a tree structure back to Newick format.
 * 
 * This function performs the inverse operation of parseNewick, reconstructing
 * a Newick-format string from the tree structure and metadata.
 * 
 * @param T The tree structure
 * @param branchLengths Map from branches to their lengths
 * @param nodeNames Array mapping node indices to their names
 * @param root The root node for the output
 * @returns A Newick-format string representation of the tree
 */
export function treeToNewick(
  T: Tree,
  branchLengths: BranchLengthMap,
  nodeNames: string[],
  root: Node
): string {
  const children = getDirectedTopology(T, root).children;
  const visited = new Set<Node>();
  
  function dfs(node: Node): string {
    visited.add(node);
    const childStrings = (children.get(node) || []).map(dfs);
    let result = '';
    if (childStrings.length > 0) {
      result += '(' + childStrings.join(',') + ')';
    }
    result += nodeNames[node];
    const parent = Parent(node, T, root);
    if (parent !== null) {
      const length = branchLengths.get(makeBranchKey(node, parent));
      if (length !== undefined) {
        result += `:${length}`;
      }
    }
    return result;
  }

  return dfs(root) + ';';
}