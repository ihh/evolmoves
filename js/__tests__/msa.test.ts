import { GetPair, AlignedPos, MSA, MSAColumn, ColumnNodes, ColumnResidues, parseMSA, NodeNameMap, MSALengths, MSAToGappedFasta } from '../msa';
import { BuildMSA, History, parseStockholm, parseNewickAndFasta } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Sequence, SeqLen, SeqLenMap, NodeSymMap, NodeSeqMap, symbolsToSequence, lookupSymIndex, Alphabet, SymIndex, SeqPos } from '../sequence';
import { Tree, BranchLengthMap, canonicalBranch, BranchKey, Node, Branch } from '../tree';
import { cigarTreeFromHistory } from '../cigartree';

import * as path from 'path';
import { readFileSync } from 'fs';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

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
  test('GetPair returns correct pairs', () => {
    expect(GetPair(msa, 1, 2).getPairs()).toEqual([[3, 5]]);
    expect(GetPair(msa, 2, 1).getPairs()).toEqual([[5, 3]]);
  });

  test('AlignedPos finds aligned position', () => {
    expect(AlignedPos(msa, 1, 2, 3)).toBe(5);
    expect(AlignedPos(msa, 2, 1, 5)).toBe(3);
    expect(AlignedPos(msa, 1, 2, 2)).toBeNull();
  });

  test('ColumnNodes infers node set from column', () => {
    expect(ColumnNodes(col)).toEqual(new Set([1, 2]));
  });

  test('ColumnResidues returns correct residues', () => {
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

  test('BuildMSA produces correct columns for ungapped, 0-based sequences', () => {
    const nodes = [1, 2, 3];
    const tree = new Set(['1,2', '2,3']);
    const lengths = new Map<number, number>([
      [1, 3],
      [2, 3],
      [3, 3]
    ]);
    const pairwise = new Map<BranchKey,PairwiseAlignment>();
    pairwise.set('1,2', new PairwiseAlignment ([[0,0], [1,1]], 3, 2));
    pairwise.set('2,3', new PairwiseAlignment ([[0,0]], 2, 1));
    const branchLength = new Map<BranchKey, number>();
    branchLength.set('1,2', 0.1);
    branchLength.set('2,3', 0.2);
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

  test('BuildMSA returns empty array for empty input', () => {
    expect(BuildMSA({tree:new Set(), branchLength: new Map(), seqLen: new Map(),
       seqs: new Map(), pairwise: new Map(),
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

  test('GetPair returns all aligned pairs', () => {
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

  test('AlignedPos finds aligned position', () => {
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

  test('GetPair and AlignedPos with missing columns', () => {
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
  it('parses a simple MSA and filters out rows without alphabet chars', () => {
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

function runParseMSATest(pairwise : PairwiseAlignmentMap, tree : Tree, branchLengths : BranchLengthMap, nodeNameMap : NodeNameMap, seqs : NodeSeqMap, expectedMSA?: MSA) {
  // Check nodeNameMap
  expect(nodeNameMap.nameToNode.get('a')).toBe(0);
  expect(nodeNameMap.nameToNode.get('b')).toBe(1);
  expect(nodeNameMap.nameToNode.get('x')).toBe(2);
  expect(nodeNameMap.nameToNode.get('c')).toBe(3);
  expect(nodeNameMap.nameToNode.get('d')).toBe(4);
  expect(nodeNameMap.nameToNode.get('y')).toBe(5);
  expect(nodeNameMap.nameToNode.get('z')).toBe(6);
  // Check that all branches in the tree have pairwise alignments
  for (const b of tree) {
    expect(pairwise.has(b)).toBe(true);
    const a = pairwise.get(b)!;
  expect(a).toBeInstanceOf(PairwiseAlignment);
  }
  // Check that all valid nodes have sequences
  ['a', 'b', 'c', 'd'].forEach ((nodeName: string) => {
    const node = nodeNameMap.nameToNode.get(nodeName);
    expect(node).toBeDefined();
    expect(seqs.has(node || 0)).toBe(true);
  });
  // Check the branch lengths are correct
  expect(branchLengths.get(canonicalBranch(0,2))).toBeCloseTo(0.1);
  expect(branchLengths.get(canonicalBranch(1,2))).toBeCloseTo(0.3);
  expect(branchLengths.get(canonicalBranch(2,6))).toBeCloseTo(0.2);
  expect(branchLengths.get(canonicalBranch(3,5))).toBeCloseTo(0.4);
  expect(branchLengths.get(canonicalBranch(4,5))).toBeCloseTo(0.2);
  expect(branchLengths.get(canonicalBranch(5,6))).toBeCloseTo(0.1);

  // Check the pairwise alignments contain the correct match coordinates
  const expectedMatches = new Map<BranchKey, [SeqPos, SeqPos][]>([
      [canonicalBranch(0, 2), [[0,0], [1,1], [2,2], [3,3], [4,4]]],
      [canonicalBranch(1, 2), [[0,0], [1,1], [2,4]]],
      [canonicalBranch(2, 6), [[0,0], [1,3], [2,4], [3,5], [4,6]]],
      [canonicalBranch(3, 5), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [8,6]]],
      [canonicalBranch(4, 5), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [6,6]]],
      [canonicalBranch(5, 6), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [6,6]]]
  ]);
  for (const [branch, expectedAlignment] of expectedMatches.entries()) {
    const alignment = pairwise.get(branch);
    expect(alignment).toBeDefined();
    expect(alignment?.getPairs()).toEqual(expectedAlignment);
  }

  const seqLen : SeqLenMap = new Map<Node, SeqLen>();
  seqLen.set(0, 5);
  seqLen.set(1, 3);
  seqLen.set(2, 5);
  seqLen.set(3, 9);
  seqLen.set(4, 7);
  seqLen.set(5, 7);
  seqLen.set(6, 7);
  const history = { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs, seqLen };
  const msa = BuildMSA (history);
  const msa_fasta = MSAToGappedFasta(msa, history.seqs, history.nodeName, proteinAlphabet);
  const msaLengths = MSALengths(msa);
  expect(msaLengths).toEqual(seqLen);
  expect(msa).toEqual(expectedMSA);
}

describe('parseStockholm', () => {
  it('parses test.stk and returns correct mappings', () => {
    const fileContents = readFileSync(__dirname + '/__data__/test.stk', 'utf8');
    const alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
    const { history, msa } = parseStockholm(fileContents, alphabet);
    const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;

    runParseMSATest(pairwise, tree, branchLengths, nodeNameMap, seqs, msa);
  });
});

describe('parseFASTA', () => {
  it('parses test.newick and test.fa and returns correct mappings', () => {
    const fastaFileContents = readFileSync(__dirname + '/__data__/test.fa', 'utf8');
    const newickFileContents = readFileSync(__dirname + '/__data__/test.newick', 'utf8');
    const alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
    const { history, msa } = parseNewickAndFasta(newickFileContents, fastaFileContents, alphabet);
    const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;
    runParseMSATest(pairwise, tree, branchLengths, nodeNameMap, seqs, msa);
  });
});
