import { BuildMSA, GetPair, AlignedPos, MSA, MSAColumn, ColumnNodes, ColumnResidues } from '../msa';
import { PairwiseAlignment } from '../pairalign';
import { SeqLen, NodeSymMap, symbolsToSequence, lookupSymIndex, Alphabet, SymIndex, SeqPos } from '../sequence';
import { Tree, canonicalBranch, BranchKey, Node } from '../tree';

describe('MSA types and functions', () => {
  const col: MSAColumn = new Map<Node, SeqPos>([
    [1, 3],
    [2, 5]
  ]);
  const msa: MSA = [col];

  test('GetPair returns correct pairs', () => {
    expect(GetPair(msa, 1, 2)).toEqual([[3, 5]]);
    expect(GetPair(msa, 2, 1)).toEqual([[5, 3]]);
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
      [2, 2],
      [3, 1]
    ]);
    const pairwise = new Map();
    pairwise.set('1,2', { /* dummy PairwiseAlignment */ });
    pairwise.set('2,3', { /* dummy PairwiseAlignment */ });
    const msa = BuildMSA(nodes, tree, lengths, pairwise);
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
    expect(BuildMSA([], new Set(), new Map(), new Map()).length).toBe(0);
  });
});
