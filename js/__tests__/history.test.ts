import { GetPair, AlignedPos, MSA, MSAColumn, ColumnNodes, ColumnResidues, parseMSA, NodeNameMap, MSALengths, MSAToGappedFasta } from '../msa';
import { BuildMSA, History, historyToStockholm, parseStockholm, parseNewickAndFasta, parseTreeAndMSA,
     AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeSubtree, MakePairGuide } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { Sequence, SeqLen, SeqLenMap, NodeSymMap, NodeSeqMap, symbolsToSequence, lookupSymIndex, Alphabet, SymIndex, SeqPos } from '../sequence';
import { Tree, GetTreeNodes, BranchLength, BranchLengthMap, canonicalBranch, BranchKey, Node, Branch } from '../tree';
import { cigarTreeFromHistory } from '../cigartree';

import * as path from 'path';
import { readFileSync } from 'fs';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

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

describe('historyToStockholm', () => {
    it('prints out a history back to Stockholm format after parsing it in', () => {
        const { history } = parseTreeAndMSA ('(a:0.1,b:0.3)c;', new Map ([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**']]), proteinAlphabet);
        const stock = historyToStockholm(history, proteinAlphabet);
        expect(stock).toMatch("# STOCKHOLM 1.0\n#=GF NH (a:0.1,b:0.3)c;\na acds\nc *-**\nb a-ds\n//\n");
    });
});

function mockHistory(): History {
    const { history } = parseTreeAndMSA(
        '((a:0.1,b:0.3)c:0.2,(d:0.15,e:0.25)f:0.05)g;',
        new Map([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**'], ['d', 'h-ds'], ['e', 'm-ds'], ['f', '*-**'], ['g', '*-**']]),
        proteinAlphabet
    );
    return history;
}

describe('DeleteBranch', () => {
    it('deletes a branch and updates the history correctly', () => {
        const history = mockHistory();
        const [history_c, history_g, t_cg, a_cg] = DeleteBranch(2, 6, history);

        expect(historyToStockholm(history_c, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH (a:0.1,b:0.3)c;\na acds\nc *-**\nb a-ds\n//\n");
        expect(historyToStockholm(history_g, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH ((d:0.15,e:0.25)f:0.05)g;\nd hds\nf ***\ne mds\ng ***\n//\n");
    });
});

describe('AddBranch', () => {
    it('adds a branch and updates the history correctly', () => {
        const history = mockHistory();
        const [history_c, history_g, t_cg, a_cg] = DeleteBranch(2, 6, history);

        const history_cg = AddBranch(2, 6, history_c, history_g, t_cg, a_cg);

        expect(historyToStockholm(history_cg, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH ((d:0.15,e:0.25)f:0.05,(a:0.1,b:0.3)c:0.2)g;\na acds\nc *-**\nb a-ds\nd h-ds\nf *-**\ne m-ds\ng *-**\n//\n");
    });
});

describe('SplitBranch', () => {
    it('splits a branch and updates the history correctly', () => {
        const history = mockHistory();
        const m = Math.max(...GetTreeNodes(history.tree).values()) + 1;
        const m_name = `Node${m}`;

        const alm = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 4);
        const amn = new PairwiseAlignment([[0, 0], [2, 1], [3, 2]], 4, 3);
        const history_m = SplitBranch(0, m, 2, history, 0.03, 0.07, 4, alm, amn);

        expect(historyToStockholm(history_m, proteinAlphabet)).toMatch(`# STOCKHOLM 1.0\n#=GF NH (a:0.03,(b:0.3,((d:0.15,e:0.25)f:0.05)g:0.2)c:0.07)${m_name};\na acds\n${m_name} ****\nb a-ds\nc *-**\ng *-**\nd h-ds\nf *-**\ne m-ds\n//\n`);
    });
});

describe('MergeBranches', () => {
    it('merges two branches and updates the history correctly', () => {
        const history = mockHistory();
        const m = Math.max(...GetTreeNodes(history.tree).values()) + 1;
        const m_name = `Node${m}`;

        const alm = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 4);
        const amn = new PairwiseAlignment([[0, 0], [2, 1], [3, 2]], 4, 3);
        const history_lmn = SplitBranch(0, m, 2, history, 0.03, 0.07, 4, alm, amn);

        const [history_ln, t_lm, history_m] = MergeBranches(0, m, 2, history_lmn);
        expect(historyToStockholm(history_ln, proteinAlphabet)).toMatch(`# STOCKHOLM 1.0\n#=GF NH ((b:0.3,a:0.1)c:0.2,(d:0.15,e:0.25)f:0.05)g;\nb a-ds\nc *-**\ng *-**\nd h-ds\nf *-**\ne m-ds\na acds\n//\n`);
    });
});


// Test MakeSubtree


// Test MakePairGuide


// Test MakeEnvelope


// Test SampleSubtree
