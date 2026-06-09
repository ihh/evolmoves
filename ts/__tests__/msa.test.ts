import { GetPair, AlignedPos, MSA, MSAColumn, ColumnNodes, ColumnResidues, parseMSA, isValidNodeNameMap } from '../msa';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Sequence, SeqLen, SeqLenMap, NodeSymMap, symbolsToSequence, lookupSymIndex, Alphabet, SymIndex, SeqPos } from '../sequence';
import { BranchKey, Node, makeBranchKey } from '../tree';

import * as path from 'path';
import { readFileSync } from 'fs';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];


function mockHistory(): History {
    const { history } = parseTreeAndMSA(
        '((a:0.1,b:0.3)c:0.2,(d:0.15,e:0.25)f:0.05)g;',
        new Map([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**'], ['d', 'h-ds'], ['e', 'm-ds'], ['f', '*-**'], ['g', '*-**']]),
        proteinAlphabet
    );
    return history;
}

describe('MSA types and functions', () => {
  const col: MSAColumn = new Map<Node, SeqPos>([
    [1, 3],
    [2, 5]
  ]);
  const msa: MSA = [col];
  const lengths: SeqLenMap = new Map<Node, SeqLen>([
    [1, 6],
    [2, 6]
  ]);
  test('GetPair returns correct pairs', async () => {
    expect(GetPair(msa, 1, 2).getPairs()).toEqual([[3, 5]]);
    expect(GetPair(msa, 2, 1).getPairs()).toEqual([[5, 3]]);
  });

  test('AlignedPos finds aligned position', async () => {
    expect(AlignedPos(msa, 1, 2, 3)).toBe(5);
    expect(AlignedPos(msa, 2, 1, 5)).toBe(3);
    expect(AlignedPos(msa, 1, 2, 2)).toBeNull();
  });

  test('ColumnNodes infers node set from column', async () => {
    expect(ColumnNodes(col)).toEqual(new Set([1, 2]));
  });

  test('ColumnResidues returns correct residues', async () => {
    const DNA: Alphabet = ['A', 'C', 'G', 'T'];
    const seq = new Map<number, number[]>([
      [1, symbolsToSequence(DNA, ['A', 'C', 'G', 'T', 'C'])!],
      [2, symbolsToSequence(DNA, ['G', 'A', 'T', 'C', 'A', 'G', 'C'])!]
    ]);
    const expected: NodeSymMap = new Map<number, SymIndex>([
      [1, lookupSymIndex(DNA, 'T')!],
      [2, lookupSymIndex(DNA, 'G')!]
    ]);
    expect(ColumnResidues(col, seq)).toEqual(expected);
  });

  test('BuildMSA produces correct columns for ungapped, 0-based sequences', async () => {
    const nodes = [1, 2, 3];
    const tree = new Set([makeBranchKey(1, 2), makeBranchKey(2, 3)]);
    const lengths = new Map<number, number>([
      [1, 3],
      [2, 3],
      [3, 3]
    ]);
    const pairwise = new PairwiseAlignmentMap();
    pairwise.set(1, 2, new PairwiseAlignment([[0,0], [1,1]], 3, 2));
    pairwise.set(2, 3, new PairwiseAlignment([[0,0]], 2, 1));
    const branchLength = new Map<BranchKey, number>();
    branchLength.set(makeBranchKey(1, 2), 0.1);
    branchLength.set(makeBranchKey(2, 3), 0.2);
    const msa = BuildMSA({tree, seqLen: lengths, pairwise,
      nodeName: { nodeToName: new Map<Node,string>(), nameToNode: new Map<string,Node>() },
      seqs: new Map<Node,Sequence>(),
      branchLength});
    const cols = Array.from(msa);
    expect(ColumnNodes(cols[0])).toEqual(new Set([1, 2, 3]));
    expect(cols[0].get(1)).toBe(0);
    expect(cols[0].get(2)).toBe(0);
    expect(cols[0].get(3)).toBe(0);
    expect(ColumnNodes(cols[1])).toEqual(new Set([1, 2]));
    expect(cols[1].get(1)).toBe(1);
    expect(cols[1].get(2)).toBe(1);
    expect(ColumnNodes(cols[2])).toEqual(new Set([1]));
    expect(cols[2].get(1)).toBe(2);
  });

  test('BuildMSA returns empty array for empty input', async () => {
    expect(BuildMSA({tree:new Set(), branchLength: new Map(), seqLen: new Map(),
       seqs: new Map(), pairwise: new PairwiseAlignmentMap(),
        nodeName: { nameToNode: new Map(), nodeToName: new Map() }}).length).toBe(0);
  });
});

describe('GetPair and AlignedPos', () => {
  // Simple MSA: 2 nodes, 3 columns
  // Node 0: A B C
  // Node 1: X Y Z
  // Columns: [0,0], [1,1], [2,2]
  const nodes: Node[] = [0, 1];
  const msa: MSA = [
    new Map([[0, 0], [1, 0]]),
    new Map([[0, 1], [1, 1]]),
    new Map([[0, 2], [1, 2]])
  ];
  const lengths: SeqLenMap = new Map<Node, SeqLen>([
    [0, 3],
    [1, 3]
  ]);

  test('GetPair returns all aligned pairs', async () => {
    expect(GetPair(msa, 0, 1).getPairs()).toEqual([
      [0, 0],
      [1, 1],
      [2, 2]
    ]);
    expect(GetPair(msa, 1, 0).getPairs()).toEqual([
      [0, 0],
      [1, 1],
      [2, 2]
    ]);
  });

  test('AlignedPos finds aligned position', async () => {
    expect(AlignedPos(msa, 0, 1, 0)).toBe(0);
    expect(AlignedPos(msa, 0, 1, 1)).toBe(1);
    expect(AlignedPos(msa, 0, 1, 2)).toBe(2);
    expect(AlignedPos(msa, 1, 0, 1)).toBe(1);
    expect(AlignedPos(msa, 1, 0, 0)).toBe(0);
    expect(AlignedPos(msa, 1, 0, 2)).toBe(2);
    // Not aligned
    expect(AlignedPos(msa, 0, 1, 3)).toBeNull();
    expect(AlignedPos(msa, 1, 0, 3)).toBeNull();
  });

  test('GetPair and AlignedPos with missing columns', async () => {
    // MSA with a gap: [0,0], [1], [1,2]
    const msa2: MSA = [
      new Map([[0, 0], [1, 0]]),
      new Map([[1, 1]]),
      new Map([[1, 2]])
    ];
    const lengths2: SeqLenMap = new Map<Node, SeqLen>([
      [0, 3],
      [1, 2]
    ]);
    expect(GetPair(msa2, 0, 1).getPairs()).toEqual([[0, 0]]);
    expect(AlignedPos(msa2, 0, 1, 0)).toBe(0);
    expect(AlignedPos(msa2, 0, 1, 1)).toBeNull();
  });
});

describe('parseMSA', () => {
  const alphabet = ['A', 'C', 'G', 'T'];
  it('parses a simple MSA and filters out rows without alphabet chars', async () => {
    // Node 0: ACGT
    // Node 1: A-GT
    // Node 2: **** (invalid, * not in alphabet)
    // Node 3: --GT
    const rows = new Map([
      [0, 'ACGT'],
      [1, 'A-GT'],
      [2, '****'], // Invalid row, should be filtered out
      [3, '--GT']
    ]);
    const { msa, seqs } = parseMSA(rows, alphabet);
    // Only nodes 0, 1, 3 should be present in seqs
    expect(Array.from(seqs.keys()).sort()).toEqual([0, 1, 3]);
    expect(seqs.get(0)).toEqual([0, 1, 2, 3]); // ACGT
    expect(seqs.get(1)).toEqual([0, 2, 3]);    // AGT
    expect(seqs.get(3)).toEqual([2, 3]);       // GT
    // Check the MSA columns
    const expectedCols = [[0,0,0,null], [1,null,1,null], [2,1,2,0], [3,2,3,1]];
    const msaRows = Array.from ([0,1,2,3]);
    expect(msa.map(col => Array.from(msaRows.map((r) => col.has(r) ? col.get(r) : null)))).toEqual(expectedCols);
  });
});


describe('isValidNodeNameMap', () => {
    it('should validate consistent node name map', async () => {
        const history = mockHistory();
        expect(isValidNodeNameMap(history.nodeName)).toBe(true);
    });

    it('should accept empty node name map', async () => {
        const emptyNodeName = {
            nodeToName: new Map<Node, string>(),
            nameToNode: new Map<string, Node>()
        };
        expect(isValidNodeNameMap(emptyNodeName)).toBe(true);
    });

    it('should reject node name map with size mismatch', async () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>() // Missing the reverse mapping
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });

    it('should reject node name map with inconsistent forward mapping', async () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>([['a', 2]]) // Wrong node for 'a'
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });

    it('should reject node name map with inconsistent reverse mapping', async () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>([['b', 1]]) // Wrong name for node 1
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });
});
