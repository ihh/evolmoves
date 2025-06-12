// tree.ts

// Remove SeqIndex and SeqLen from here; now imported from sequence.ts
export type BranchKey = string; // canonical branch string, e.g., "3,5"

export type Node = number;
export type Branch = [Node, Node]; // unordered, but stored canonically
export type Tree = Set<BranchKey>; // Set of canonically ordered edge strings

// Canonical representation of unordered branch
export function canonicalBranch(i: Node, j: Node): BranchKey {
  return i < j ? `${i},${j}` : `${j},${i}`;
}

export function parseBranch(b: BranchKey): Branch {
  const [i, j] = b.split(",").map(Number);
  return [i, j];
}

export function degree(n: Node, T: Tree): number {
  let d = 0;
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (i === n || j === n) d++;
  }
  return d;
}

// Build a directed tree map: parent -> children
function buildDirectedMap(T: Tree, root: Node): Map<Node, Node[]> {
  const adj = new Map<Node, Node[]>();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (!adj.has(i)) adj.set(i, []);
    if (!adj.has(j)) adj.set(j, []);
    adj.get(i)!.push(j);
    adj.get(j)!.push(i);
  }

  const parent = new Map<Node, Node>();
  const children = new Map<Node, Node[]>();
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
  return children;
}

export function Children(n: Node, T: Tree, root: Node): Node[] {
  return buildDirectedMap(T, root).get(n) || [];
}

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
  return parentMap.get(n) || null;
}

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

export function Leaves(n: Node, T: Tree, root: Node): Set<Node> {
  const descendants = Descendants(n, T, n);
  const result = new Set<Node>();
  for (const m of descendants) {
    if (degree(m, T) === 1) result.add(m);
  }
  return result;
}

export function Anc(b: Branch, root: Node, T: Tree): Node {
  const [i, j] = b;
  const parent = Parent(j, T, root);
  return parent === i ? i : j;
}

export function Desc(b: Branch, root: Node, T: Tree): Node {
  const [i, j] = b;
  const parent = Parent(j, T, root);
  return parent === i ? j : i;
}

export function SubtreeBranches(r: Set<Node>, T: Tree): Tree {
  const result = new Set<string>();
  for (const b of T) {
    const [i, j] = parseBranch(b);
    if (r.has(i) && r.has(j)) result.add(b);
  }
  return result;
}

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
