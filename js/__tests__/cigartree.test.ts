import { encodeCigarString, cigarTreeFromHistory } from '../cigartree';
import { PairwiseAlignment, PairwiseAlignmentMap, SetPairwiseAlignment } from '../pairalign';
import { History } from '../history';
import { Node, canonicalBranch } from '../tree';
import { SeqLen, NodeSeqMap, SeqLenMap, Alphabet } from '../sequence';
import { BranchLengthMap } from '../tree';
import { NodeNameMap } from '../msa';

describe('CIGAR Tree', () => {
  describe('encodeCigarString', () => {
    test('should encode simple match alignment', () => {
      const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3);
      const cigar = encodeCigarString(alignment, 3, 3, 0, 1);
      expect(cigar).toBe('3M');
    });

    test('should encode alignment with insertions', () => {
      // Parent: ABC (length 3), Child: ABXC (length 4)
      // Alignment: A-A, B-B, C-C (positions 0-0, 1-1, 2-3)
      const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 3]], 3, 4);
      const cigar = encodeCigarString(alignment, 3, 4, 0, 1);
      expect(cigar).toBe('2M1I1M');
    });

    test('should encode alignment with deletions', () => {
      // Parent: ABXC (length 4), Child: ABC (length 3)
      // Alignment: A-A, B-B, C-C (positions 0-0, 1-1, 3-2)
      const alignment = new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], 4, 3);
      const cigar = encodeCigarString(alignment, 4, 3, 0, 1);
      expect(cigar).toBe('2M1D1M');
    });

    test('should encode complex alignment with mixed operations', () => {
      // More complex alignment with multiple I/D/M operations
      const alignment = new PairwiseAlignment([[0, 1], [2, 3], [4, 4]], 5, 5);
      const cigar = encodeCigarString(alignment, 5, 5, 0, 1);
      expect(cigar).toBe('1I1M1I1D1M1D1M');
    });

    test('should handle empty alignment (all insertions)', () => {
      const alignment = new PairwiseAlignment([], 0, 3);
      const cigar = encodeCigarString(alignment, 0, 3, 0, 1);
      expect(cigar).toBe('3I');
    });

    test('should handle empty alignment (all deletions)', () => {
      const alignment = new PairwiseAlignment([], 3, 0);
      const cigar = encodeCigarString(alignment, 3, 0, 0, 1);
      expect(cigar).toBe('3D');
    });

    test('should run-length encode consecutive operations', () => {
      // Multiple consecutive insertions and deletions
      const alignment = new PairwiseAlignment([[3, 0], [4, 1]], 5, 2);
      const cigar = encodeCigarString(alignment, 5, 2, 0, 1);
      expect(cigar).toBe('3D2M');
    });
  });

  describe('cigarTreeFromHistory', () => {
    let simpleHistory: History;
    let alphabet: Alphabet;

    beforeEach(() => {
      // Create a simple tree with 3 nodes: 0-1-2 (linear tree)
      const tree = new Set([canonicalBranch(0, 1), canonicalBranch(1, 2)]);
      
      const branchLength: BranchLengthMap = new Map([
        [canonicalBranch(0, 1), 0.1],
        [canonicalBranch(1, 2), 0.2]
      ]);

      const seqLen: SeqLenMap = new Map([
        [0, 3],
        [1, 4], 
        [2, 3]
      ]);

      const pairwise: PairwiseAlignmentMap = new Map();
      // Alignment 0->1: ABC -> ABXC (insert X at position 2)
      SetPairwiseAlignment(pairwise, 0, 1, new PairwiseAlignment([[0, 0], [1, 1], [2, 3]], 3, 4));
      // Alignment 1->2: ABXC -> ABC (delete X)
      SetPairwiseAlignment(pairwise, 1, 2, new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], 4, 3));

      const seqs: NodeSeqMap = new Map([
        [0, [0, 1, 2]], // ABC
        [1, [0, 1, 3, 2]], // ABXC  
        [2, [0, 1, 2]]  // ABC
      ]);

      const nodeName: NodeNameMap = {
        nodeToName: new Map([[0, 'root'], [1, 'internal'], [2, 'leaf']]),
        nameToNode: new Map([['root', 0], ['internal', 1], ['leaf', 2]])
      };

      simpleHistory = {
        tree,
        branchLength,
        seqLen,
        pairwise,
        seqs,
        nodeName
      };

      alphabet = ['A', 'B', 'C', 'X'];
    });

    test('should create CIGAR tree with root node', () => {
      const cigarTree = cigarTreeFromHistory(simpleHistory, 0, alphabet);
      
      expect(cigarTree.id).toBe('root');
      expect(cigarTree.cigar).toBe('3I'); // Root is encoded as full insertion
      expect(cigarTree.sequence).toBe('ABC');
      expect(cigarTree.child).toHaveLength(1);
    });

    test('should encode child nodes with distance and CIGAR', () => {
      const cigarTree = cigarTreeFromHistory(simpleHistory, 0, alphabet);
      
      const child1 = cigarTree.child[0];
      expect(child1.id).toBe('internal');
      expect(child1.distance).toBe(0.1);
      expect(child1.cigar).toBe('2M1I1M'); // ABC -> ABXC
      expect(child1.sequence).toBe('ABXC');
      expect(child1.child).toHaveLength(1);

      const child2 = child1.child[0];
      expect(child2.id).toBe('leaf');
      expect(child2.distance).toBe(0.2);
      expect(child2.cigar).toBe('2M1D1M'); // ABXC -> ABC
      expect(child2.sequence).toBe('ABC');
      expect(child2.child).toBeUndefined(); // Leaf node has no children
    });

    test('should work without alphabet (no sequences)', () => {
      const cigarTree = cigarTreeFromHistory(simpleHistory, 0);
      
      expect(cigarTree.id).toBe('root');
      expect(cigarTree.cigar).toBe('3I');
      expect(cigarTree.sequence).toBeUndefined();
      
      const child1 = cigarTree.child[0];
      expect(child1.sequence).toBeUndefined();
    });

    test('should work without node names', () => {
      const historyNoNames = {
        ...simpleHistory,
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }
      };
      
      const cigarTree = cigarTreeFromHistory(historyNoNames, 0, alphabet);
      
      expect(cigarTree.id).toBeUndefined();
      expect(cigarTree.cigar).toBe('3I');
      expect(cigarTree.sequence).toBe('ABC');
    });

    test('should default to largest node as root', () => {
      const cigarTree = cigarTreeFromHistory(simpleHistory, undefined, alphabet);
      
      // Should use node 2 (largest) as root
      expect(cigarTree.id).toBe('leaf');
      expect(cigarTree.cigar).toBe('3I'); // Root encoding
    });

    test('should throw error for empty tree', () => {
      const emptyHistory: History = {
        tree: new Set(),
        branchLength: new Map(),
        seqLen: new Map(),
        pairwise: new Map(),
        seqs: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }
      };

      expect(() => cigarTreeFromHistory(emptyHistory)).toThrow('Empty tree');
    });

    test('should handle single node tree', () => {
      const singleNodeHistory: History = {
        tree: new Set(),
        branchLength: new Map(),
        seqLen: new Map([[0, 5]]),
        pairwise: new Map(),
        seqs: new Map([[0, [0, 1, 2, 3, 4]]]),
        nodeName: { 
          nodeToName: new Map([[0, 'single']]), 
          nameToNode: new Map([['single', 0]]) 
        }
      };

      const cigarTree = cigarTreeFromHistory(singleNodeHistory, 0, alphabet);
      
      expect(cigarTree.id).toBe('single');
      expect(cigarTree.cigar).toBe('5I');
      expect(cigarTree.child).toBeUndefined();
    });

    test('should handle tree with multiple children', () => {
      // Create a tree with root 0 and two children 1, 2
      const tree = new Set([canonicalBranch(0, 1), canonicalBranch(0, 2)]);
      
      const branchLength: BranchLengthMap = new Map([
        [canonicalBranch(0, 1), 0.1],
        [canonicalBranch(0, 2), 0.15]
      ]);

      const seqLen: SeqLenMap = new Map([
        [0, 2],
        [1, 2], 
        [2, 2]
      ]);

      const pairwise: PairwiseAlignmentMap = new Map();
      SetPairwiseAlignment(pairwise, 0, 1, new PairwiseAlignment([[0, 0], [1, 1]], 2, 2));
      SetPairwiseAlignment(pairwise, 0, 2, new PairwiseAlignment([[0, 0], [1, 1]], 2, 2));

      const seqs: NodeSeqMap = new Map([
        [0, [0, 1]], // AB
        [1, [0, 1]], // AB  
        [2, [0, 1]]  // AB
      ]);

      const nodeName: NodeNameMap = {
        nodeToName: new Map([[0, 'root'], [1, 'child1'], [2, 'child2']]),
        nameToNode: new Map([['root', 0], ['child1', 1], ['child2', 2]])
      };

      const multiChildHistory: History = {
        tree,
        branchLength,
        seqLen,
        pairwise,
        seqs,
        nodeName
      };

      const cigarTree = cigarTreeFromHistory(multiChildHistory, 0, alphabet);
      
      expect(cigarTree.child).toHaveLength(2);
      expect(cigarTree.child[0].id).toBe('child1');
      expect(cigarTree.child[1].id).toBe('child2');
      expect(cigarTree.child[0].distance).toBe(0.1);
      expect(cigarTree.child[1].distance).toBe(0.15);
    });
  });
});
