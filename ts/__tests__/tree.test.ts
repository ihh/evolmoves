// tree.test.ts
import {
  makeBranchKey,
  degree,
  Children,
  Parent,
  Descendants,
  Leaves,
  Anc,
  Desc,
  SubtreeBranches,
  SubtreeRoot,
  postorderTraversal,
  Tree,
  parseNewick
} from "../tree";

// Helper to build a Tree from a list of [i,j] pairs (avoids depending on
// the BranchKey encoding in test fixtures).
function treeOf(pairs: Array<[number, number]>): Tree {
  const T: Tree = new Set();
  for (const [i, j] of pairs) T.add(makeBranchKey(i, j));
  return T;
}

test("canonicalBranch orders correctly", async () => {
  expect(makeBranchKey(3, 1)).toBe(makeBranchKey(1, 3));
  expect(makeBranchKey(2, 2)).toBe(makeBranchKey(2, 2));
});

test("degree counts correctly", async () => {
  const T = treeOf([[1, 2], [1, 3], [1, 4]]);
  expect(degree(1, T)).toBe(3);
  expect(degree(2, T)).toBe(1);
});

test("Children and Parent in binary tree", async () => {
  const T = treeOf([[1, 2], [1, 3], [3, 4]]);
  expect(Children(1, T, 1).sort()).toEqual([2, 3]);
  expect(Children(3, T, 1)).toEqual([4]);
  expect(Parent(4, T, 1)).toBe(3);
  expect(Parent(1, T, 1)).toBeNull();
});

test("Descendants and Leaves", async () => {
  const T = treeOf([[1, 2], [1, 3], [3, 4], [4, 5]]);
  expect([...Descendants(3, T, 1)].sort()).toEqual([3, 4, 5]);
  expect([...Leaves(1, T, 1)].sort()).toEqual([2, 5]);
});

test("Anc and Desc of branch", async () => {
  const T = treeOf([[1, 2], [1, 3], [3, 4]]);
  const b = [3, 4] as [number, number];
  expect(Anc(b, 1, T)).toBe(3);
  expect(Desc(b, 1, T)).toBe(4);
});

test("SubtreeBranches and SubtreeRoot", async () => {
  const T = treeOf([[1, 2], [1, 3], [3, 4], [2, 5]]);
  const r = new Set([2, 5]);
  expect(SubtreeBranches(r, T)).toEqual(new Set([makeBranchKey(2, 5)]));
  expect(SubtreeRoot(r, 1, T)).toBe(2);
});

test("postorderTraversal returns nodes in postorder", async () => {
  const T = treeOf([[1, 2], [1, 3], [3, 4], [4, 5]]);
  const root = 1;
  expect(postorderTraversal(T, root)).toEqual([2, 5, 4, 3, 1]);
});

test("parseNewick parses a simple tree", async () => {
  // (A:0.1,B:0.2)R;
  const newick = "(A:0.1,B:0.2)R;";
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Node assignment order: A=0, B=1, R=2
  // There should be two branches: R-A and R-B
  expect(tree.has(makeBranchKey(2, 0))).toBe(true); // R-A
  expect(tree.has(makeBranchKey(2, 1))).toBe(true); // R-B
  // Branch lengths
  expect(branchLengths.get(makeBranchKey(2, 0))).toBeCloseTo(0.1);
  expect(branchLengths.get(makeBranchKey(2, 1))).toBeCloseTo(0.2);
  // Node names
  expect(nodeNames[0]).toBe("A");
  expect(nodeNames[1]).toBe("B");
  expect(nodeNames[2]).toBe("R");
});

test("parseNewick parses a tree with internal nodes", async () => {
  // ((A:0.1,B:0.2)X:0.3,C:0.4)R;
  const newick = "((A:0.1,B:0.2)X:0.3,C:0.4)R;";
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Node assignment order: A=0, B=1, X=2, C=3, R=4
  // Branches: R-X, R-C, X-A, X-B
  expect(tree.has(makeBranchKey(4, 2))).toBe(true); // R-X
  expect(tree.has(makeBranchKey(4, 3))).toBe(true); // R-C
  expect(tree.has(makeBranchKey(2, 0))).toBe(true); // X-A
  expect(tree.has(makeBranchKey(2, 1))).toBe(true); // X-B
  // Branch lengths
  expect(branchLengths.get(makeBranchKey(2, 0))).toBeCloseTo(0.1); // X-A
  expect(branchLengths.get(makeBranchKey(2, 1))).toBeCloseTo(0.2); // X-B
  expect(branchLengths.get(makeBranchKey(4, 2))).toBeCloseTo(0.3); // R-X
  expect(branchLengths.get(makeBranchKey(4, 3))).toBeCloseTo(0.4); // R-C
  // Node names
  expect(nodeNames[0]).toBe("A");
  expect(nodeNames[1]).toBe("B");
  expect(nodeNames[2]).toBe("X");
  expect(nodeNames[3]).toBe("C");
  expect(nodeNames[4]).toBe("R");
});

test("parseNewick parses a deeper tree with more nesting", async () => {
  // (((A:0.1,B:0.2)X:0.3,C:0.4)Y:0.5,D:0.6)R;
  const newick = "(((A:0.1,B:0.2)X:0.3,C:0.4)Y:0.5,D:0.6)R;";
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Node assignment order: A=0, B=1, X=2, C=3, Y=4, D=5, R=6
  // Branches: X-A, X-B, Y-X, Y-C, R-Y, R-D
  expect(tree.has(makeBranchKey(2, 0))).toBe(true); // X-A
  expect(tree.has(makeBranchKey(2, 1))).toBe(true); // X-B
  expect(tree.has(makeBranchKey(4, 2))).toBe(true); // Y-X
  expect(tree.has(makeBranchKey(4, 3))).toBe(true); // Y-C
  expect(tree.has(makeBranchKey(6, 4))).toBe(true); // R-Y
  expect(tree.has(makeBranchKey(6, 5))).toBe(true); // R-D
  // Branch lengths
  expect(branchLengths.get(makeBranchKey(2, 0))).toBeCloseTo(0.1);
  expect(branchLengths.get(makeBranchKey(2, 1))).toBeCloseTo(0.2);
  expect(branchLengths.get(makeBranchKey(4, 2))).toBeCloseTo(0.3);
  expect(branchLengths.get(makeBranchKey(4, 3))).toBeCloseTo(0.4);
  expect(branchLengths.get(makeBranchKey(6, 4))).toBeCloseTo(0.5);
  expect(branchLengths.get(makeBranchKey(6, 5))).toBeCloseTo(0.6);
  // Node names
  expect(nodeNames[0]).toBe("A");
  expect(nodeNames[1]).toBe("B");
  expect(nodeNames[2]).toBe("X");
  expect(nodeNames[3]).toBe("C");
  expect(nodeNames[4]).toBe("Y");
  expect(nodeNames[5]).toBe("D");
  expect(nodeNames[6]).toBe("R");
});

test("parseNewick parses a non-binary tree", async () => {
  // (A:0.1,B:0.2,C:0.3,D:0.4)R;
  const newick = "(A:0.1,B:0.2,C:0.3,D:0.4)R;";
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Node assignment order: A=0, B=1, C=2, D=3, R=4
  expect(tree.has(makeBranchKey(4, 0))).toBe(true);
  expect(tree.has(makeBranchKey(4, 1))).toBe(true);
  expect(tree.has(makeBranchKey(4, 2))).toBe(true);
  expect(tree.has(makeBranchKey(4, 3))).toBe(true);
  expect(branchLengths.get(makeBranchKey(4, 0))).toBeCloseTo(0.1);
  expect(branchLengths.get(makeBranchKey(4, 1))).toBeCloseTo(0.2);
  expect(branchLengths.get(makeBranchKey(4, 2))).toBeCloseTo(0.3);
  expect(branchLengths.get(makeBranchKey(4, 3))).toBeCloseTo(0.4);
  expect(nodeNames[0]).toBe("A");
  expect(nodeNames[1]).toBe("B");
  expect(nodeNames[2]).toBe("C");
  expect(nodeNames[3]).toBe("D");
  expect(nodeNames[4]).toBe("R");
});

test("parseNewick parses a tree with an unnamed internal node", async () => {
  // ((A:0.1,B:0.2):0.3,C:0.4)R;
  const newick = "((A:0.1,B:0.2):0.3,C:0.4)R;";
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  // Node assignment order: A=0, B=1, *=2, C=3, R=4 (unnamed internal node is *1)
  // Branches: *-A, *-B, R-*, R-C
  expect(tree.has(makeBranchKey(2, 0))).toBe(true); // *-A
  expect(tree.has(makeBranchKey(2, 1))).toBe(true); // *-B
  expect(tree.has(makeBranchKey(4, 2))).toBe(true); // R-*
  expect(tree.has(makeBranchKey(4, 3))).toBe(true); // R-C
  expect(branchLengths.get(makeBranchKey(2, 0))).toBeCloseTo(0.1);
  expect(branchLengths.get(makeBranchKey(2, 1))).toBeCloseTo(0.2);
  expect(branchLengths.get(makeBranchKey(4, 2))).toBeCloseTo(0.3);
  expect(branchLengths.get(makeBranchKey(4, 3))).toBeCloseTo(0.4);
  expect(nodeNames[0]).toBe("A");
  expect(nodeNames[1]).toBe("B");
  expect(nodeNames[2].startsWith("*")); // unnamed internal node
  expect(nodeNames[3]).toBe("C");
  expect(nodeNames[4]).toBe("R");
});
