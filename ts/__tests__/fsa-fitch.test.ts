import { describe, it, expect } from '@jest/globals';
import { Tree, Node, makeBranchKey } from '../tree';
import { fitchPresence } from '../fsa/fitch';

/**
 * Fitch parsimony on presence/absence — minimum-change ancestral imputation.
 *
 * Test case: 4-leaf tree ((A, B), (C, D)) with internal nodes 4 (parent of
 * A, B) and 5 (parent of C, D), root = 6.  For a column where {A, B, C, D}
 * have {present, present, present, absent}, Fitch should infer:
 *   - node 4 (sister of A, B): present (intersection of A=present, B=present)
 *   - node 5 (sister of C, D): present ∪ absent → both, so picks one; the
 *     top-down pass prefers parent's state (root=present) → so node 5 = present
 *   - root: present (intersection of node 4 = present, node 5 = either)
 */

describe('Fitch parsimony — presence/absence', () => {
  it('infers ancestral state by minimum-change rule on a 4-leaf tree', async () => {
    // Tree topology:
    //         6 (root)
    //        / \
    //       4   5
    //      / \ / \
    //     A B C D
    //     0 1 2 3
    const tree: Tree = new Set();
    tree.add(makeBranchKey(0 as Node, 4 as Node));
    tree.add(makeBranchKey(1 as Node, 4 as Node));
    tree.add(makeBranchKey(2 as Node, 5 as Node));
    tree.add(makeBranchKey(3 as Node, 5 as Node));
    tree.add(makeBranchKey(4 as Node, 6 as Node));
    tree.add(makeBranchKey(5 as Node, 6 as Node));

    const leafNodes: Node[] = [0, 1, 2, 3] as Node[];
    const internalNodes: Node[] = [4, 5, 6] as Node[];  // postorder
    const root = 6 as Node;

    // 3 columns:
    //   col 0: A=P, B=P, C=P, D=A → expect node 4 = P, node 5 = P (parent
    //          prefers parent's state), root = P
    //   col 1: A=A, B=A, C=A, D=A → all absent → expect all internal absent
    //   col 2: A=P, B=A, C=P, D=A → node 4 = P|A (union), node 5 = P|A; root
    //          inter = P|A & P|A = P|A → picks P (preference)
    const leafPresence: boolean[][] = [
      [true,  true,  true,  false],
      [false, false, false, false],
      [true,  false, true,  false],
    ];

    const { presence } = fitchPresence({
      leafPresence, leafNodes, internalNodes, tree, root,
    });

    // Column 0 expectations
    expect(presence[0][4]).toBe(true);
    expect(presence[0][6]).toBe(true);
    // Column 1: all absent
    for (const n of [4, 5, 6]) {
      expect(presence[1][n]).toBe(false);
    }
    // Column 2: parent preference kicks in to give present
    expect(presence[2][6]).toBe(true);
  });

  it('handles entirely-present column (all internal nodes are present)', async () => {
    const tree: Tree = new Set();
    tree.add(makeBranchKey(0 as Node, 2 as Node));
    tree.add(makeBranchKey(1 as Node, 2 as Node));

    const leafNodes: Node[] = [0, 1] as Node[];
    const internalNodes: Node[] = [2] as Node[];
    const root = 2 as Node;

    const leafPresence: boolean[][] = [[true, true]];
    const { presence } = fitchPresence({
      leafPresence, leafNodes, internalNodes, tree, root,
    });
    expect(presence[0][2]).toBe(true);
  });
});
