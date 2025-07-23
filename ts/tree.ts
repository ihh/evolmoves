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
// JavaScript does not allow arbitrary types as key indices, so we use a string representation:

/**
 * String representation "i,j" of an undirected branch in canonical form (that is, with i<j).
 * Example: "3,5" is the canonical representation of an undirected branch between nodes 3 and 5.
 * (And therefore, by definition, it is also the canonical representation of an undirected branch between nodes 5 and 3.)
 */
export type BranchKey = string; // string representation "i,j" of a branch in canonical form (so i<j), e.g. "3,5"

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
 * Returns the canonical representation of an unordered branch.
 * 
 * Ensures that the smaller node index comes first in the string representation.
 * This is essential for consistent storage and retrieval in maps.
 * 
 * @param i First node
 * @param j Second node
 * @returns Canonical string representation of the branch
 */
export function makeBranchKey(i: Node, j: Node): BranchKey {
  return i < j ? `${i},${j}` : `${j},${i}`;
}

/**
 * Parses a canonical branch string back into a Branch tuple.
 * 
 * @param b Canonical branch string (e.g., "3,5")
 * @returns Branch tuple [i, j] where i and j are node indices
 */
export function parseBranch(b: BranchKey): Branch {
  const [i, j] = b.split(",").map(Number);
  return [i, j];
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
  return nodes;
}

/**
 * Builds a directed tree representation from an undirected tree.
 * 
 * Creates a parent-to-children mapping by performing a traversal from the root.
 * This is used internally by other tree navigation functions.
 * 
 * @param T The undirected tree
 * @param root The root node
 * @returns A map from parent nodes to their children
 */
function buildDirectedMap(T: Tree, root: Node): Map<Node, Node[]> {
  // insist root is integer
  if (typeof root !== 'number' || !Number.isInteger(root) || root < 0) {
    throw new Error("Root must be a nonnegative integer Node");
  } 
  const children = new Map<Node, Node[]>();
  if (T.size > 0) {
    const adj = new Map<Node, Node[]>();
    for (const b of T) {
      const [i, j] = parseBranch(b);
      if (!adj.has(i)) adj.set(i, []);
      if (!adj.has(j)) adj.set(j, []);
      adj.get(i)!.push(j);
      adj.get(j)!.push(i);
    }

    const parent = new Map<Node, Node>();
    const stack: Node[] = [root];
    const visited = new Set<Node>([root]);

    while (stack.length) {
      const n = stack.pop()!;
      for (const neighbor of adj.get(n)!) {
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
  return children;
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
  return buildDirectedMap(T, root).get(n) || [];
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
  const parentMap = new Map<Node, Node>();
  const adj = new Map<Node, Node[]>();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (!adj.has(i)) adj.set(i, []);
    if (!adj.has(j)) adj.set(j, []);
    adj.get(i)!.push(j);
    adj.get(j)!.push(i);
  }
  const stack = [root];
  const visited = new Set<Node>([root]);
  while (stack.length) {
    const n_ = stack.pop()!;
    for (const neighbor of adj.get(n_)!) {
      if (!visited.has(neighbor)) {
        visited.add(neighbor);
        parentMap.set(neighbor, n_);
        stack.push(neighbor);
      }
    }
  }
  const p = parentMap.get(n);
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
  const directed = buildDirectedMap(T, root);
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
 * @returns Set of all leaf nodes in the subtree rooted at n
 */
export function Leaves(n: Node, T: Tree, root: Node): Set<Node> {
  const descendants = Descendants(n, T, n);
  const result = new Set<Node>();
  for (const m of descendants) {
    if (degree(m, T) === 1) result.add(m);
  }
  return result;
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
  const result = new Set<string>();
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
  const children = buildDirectedMap(T, root);
  const visited = new Set<Node>();
  
  function dfs(node: Node): string {
    visited.add(node);
    const childStrings = (children.get(node) || []).map(dfs);
    let result = '';
    if (childStrings.length > 0) {
      result += '(' + childStrings.join(',') + ')';
    }
    result += nodeNames[node];
    const length = branchLengths.get(makeBranchKey(node, Parent(node, T, root) || -1));
    if (length !== undefined) {
      result += `:${length}`;
    }
    return result;
  }

  return dfs(root) + ';';
}