// tree.test.ts
import {
  canonicalBranch,
  degree,
  Children,
  Parent,
  Descendants,
  Leaves,
  Anc,
  Desc,
  SubtreeBranches,
  SubtreeRoot,
  parseBranch,
  postorderTraversal,
  Tree
} from "../tree";

test("canonicalBranch orders correctly", () => {
  expect(canonicalBranch(3, 1)).toBe("1,3");
  expect(canonicalBranch(2, 2)).toBe("2,2");
});

test("degree counts correctly", () => {
  const T: Tree = new Set(["1,2", "1,3", "1,4"]);
  expect(degree(1, T)).toBe(3);
  expect(degree(2, T)).toBe(1);
});

test("Children and Parent in binary tree", () => {
  const T: Tree = new Set(["1,2", "1,3", "3,4"]);
  expect(Children(1, T, 1).sort()).toEqual([2, 3]);
  expect(Children(3, T, 1)).toEqual([4]);
  expect(Parent(4, T, 1)).toBe(3);
  expect(Parent(1, T, 1)).toBeNull();
});

test("Descendants and Leaves", () => {
  const T: Tree = new Set(["1,2", "1,3", "3,4", "4,5"]);
  expect([...Descendants(3, T, 1)].sort()).toEqual([3, 4, 5]);
  expect([...Leaves(1, T, 1)].sort()).toEqual([2, 5]);
});

test("Anc and Desc of branch", () => {
  const T: Tree = new Set(["1,2", "1,3", "3,4"]);
  const b = [3, 4] as [number, number];
  expect(Anc(b, 1, T)).toBe(3);
  expect(Desc(b, 1, T)).toBe(4);
});

test("SubtreeBranches and SubtreeRoot", () => {
  const T: Tree = new Set(["1,2", "1,3", "3,4", "2,5"]);
  const r = new Set([2, 5]);
  expect(SubtreeBranches(r, T)).toEqual(new Set(["2,5"]));
  expect(SubtreeRoot(r, 1, T)).toBe(2);
});

test("postorderTraversal returns nodes in postorder", () => {
  const T: Tree = new Set(["1,2", "1,3", "3,4", "4,5"]);
  const root = 1;
  expect(postorderTraversal(T, root)).toEqual([2, 5, 4, 3, 1]);
});
