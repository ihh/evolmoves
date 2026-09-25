import { MSA, MSALengths, MSAToGappedFasta, NodeNameMap } from '../msa';
import { BuildMSA, History, historyToStockholm, parseStockholm, parseNewickAndFasta, parseTreeAndMSA,
     AddBranch, DeleteBranch, SplitBranch, MergeBranches, MakeSubtree, MakePairGuide, MakeEnvelope, 
     PairwiseEnvelopeCoordinates, EnvelopeCoordinates, isValidHistory, suppressDegree2Nodes } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { SeqLen, SeqLenMap, NodeSeqMap, Alphabet, SeqPos, createDummyAlphabetMapping } from '../sequence';
import { Tree, Children, degree, GetTreeNodes, BranchLengthMap, makeBranchKey, BranchKey, Node, parseBranch } from '../tree';
import { TKF92JointPairHMM, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix, RateMatrix } from '../submat';

import { readFileSync } from 'fs';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];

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
    const [i, j] = parseBranch(b);
    expect(pairwise.has(i, j)).toBe(true);
    const a = pairwise.get(i, j)!;
  expect(a).toBeInstanceOf(PairwiseAlignment);
  }
  // Check that all valid nodes have sequences
  ['a', 'b', 'c', 'd'].forEach ((nodeName: string) => {
    const node = nodeNameMap.nameToNode.get(nodeName);
    expect(node).toBeDefined();
    expect(seqs.has(node || 0)).toBe(true);
  });
  // Check the branch lengths are correct
  expect(branchLengths.get(makeBranchKey(0,2))).toBeCloseTo(0.1);
  expect(branchLengths.get(makeBranchKey(1,2))).toBeCloseTo(0.3);
  expect(branchLengths.get(makeBranchKey(2,6))).toBeCloseTo(0.2);
  expect(branchLengths.get(makeBranchKey(3,5))).toBeCloseTo(0.4);
  expect(branchLengths.get(makeBranchKey(4,5))).toBeCloseTo(0.2);
  expect(branchLengths.get(makeBranchKey(5,6))).toBeCloseTo(0.1);

  // Check the pairwise alignments contain the correct match coordinates
  const expectedMatches = new Map<BranchKey, [SeqPos, SeqPos][]>([
      [makeBranchKey(0, 2), [[0,0], [1,1], [2,2], [3,3], [4,4]]],
      [makeBranchKey(1, 2), [[0,0], [1,1], [2,4]]],
      [makeBranchKey(2, 6), [[0,0], [1,3], [2,4], [3,5], [4,6]]],
      [makeBranchKey(3, 5), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [8,6]]],
      [makeBranchKey(4, 5), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [6,6]]],
      [makeBranchKey(5, 6), [[0,0], [1,1], [2,2], [3,3], [4,4], [5,5], [6,6]]]
  ]);
  for (const [branch, expectedAlignment] of expectedMatches.entries()) {
    const [i, j] = parseBranch(branch);
    const alignment = pairwise.get(i, j);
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
  it('parses test.stk and returns correct mappings', async () => {
    const fileContents = readFileSync(__dirname + '/__data__/test.stk', 'utf8');
    const alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
    const { history, msa } = parseStockholm(fileContents, alphabet);
    const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;

    runParseMSATest(pairwise, tree, branchLengths, nodeNameMap, seqs, msa);
  });

  it('historyToStockholm writes extra #=GF annotations (e.g. logL) and they round-trip', () => {
    const alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
    const { history } = parseStockholm(readFileSync(__dirname + '/__data__/test.stk', 'utf8'), alphabet);
    const out = historyToStockholm(history, alphabet, '-', '*', [['logL', '-42.5']]);
    // the extra annotation is emitted (was silently dropped before the extraGF fix)...
    expect(out).toContain('#=GF logL -42.5');
    // ...alongside the mandatory tree line...
    expect(out).toContain('#=GF NH ');
    // ...and the parser skips the non-NH #=GF line, so the record still round-trips.
    expect(() => parseStockholm(out, alphabet)).not.toThrow();
  });
});

describe('isValidHistory root-invariance (regression #27)', () => {
  it('accepts an unrooted star whose max node-id is a leaf', () => {
    // A 3-taxon tree, after Mode-1 degree-2 root suppression, is a degree-3 STAR whose
    // highest node-id is a LEAF (C).  isValidHistory used to classify leaf/internal by
    // rooting at Math.max(node); rooting AT that leaf mislabels it internal, so
    // seqs.size (3) !== leafNodes.size (2) → a spurious "sequence count mismatch" that
    // crashed the first alignNode move on any such tree.  Now classified by degree
    // (root-invariant).
    const stk = '# STOCKHOLM 1.0\n#=GF NH ((A:0.3,B:0.3):0.2,C:0.4);\nA ar\nB ar\nC ac\n//\n';
    const { history } = parseStockholm(stk, proteinAlphabet);
    const star = suppressDegree2Nodes(history);
    const maxId = Math.max(...GetTreeNodes(star.tree));
    expect(degree(maxId, star.tree)).toBe(1);   // the fixture genuinely puts a leaf at the max id
    expect(isValidHistory(star)).toBe(true);     // was false before the fix
  });

  it('parses (a)b; as a 2-leaf tree (root b is also a leaf) and accepts it', () => {
    // `(a)b;` is a two-leaf, one-branch tree: a—b, rooted at tip b, with a as b's
    // child.  BOTH a and b are leaves (degree 1); b is simultaneously the root AND a
    // tip.  It is an ordinary 2-taxon history rooted at one taxon — nothing latent,
    // and not the #27 star (4 nodes with a degree-3 centre).  The parser must KEEP b
    // as an observed leaf (the old Children-based filter dropped it), and
    // isValidHistory must accept it with leaves == seqs == {a,b}.
    const { history } = parseTreeAndMSA('(a:0.1)b;', new Map([['a', 'acd'], ['b', 'ace']]), proteinAlphabet);
    const nodes = GetTreeNodes(history.tree);
    expect(nodes.size).toBe(2);
    for (const n of nodes) expect(degree(n, history.tree)).toBe(1); // both degree 1 = both leaves
    expect([...history.seqs.keys()].sort()).toEqual([0, 1]);        // b kept as an observed leaf
    expect(isValidHistory(history)).toBe(true);
  });

  it('rejects (a)b; when the root-leaf b carries no sequence', () => {
    // Since b is a leaf, it must carry observed data.  Providing only a leaves b as a
    // leaf with no sequence — an incomplete 2-leaf history, correctly rejected.
    const { history } = parseTreeAndMSA('(a:0.1)b;', new Map([['a', 'acd']]), proteinAlphabet);
    expect([...history.seqs.keys()]).toEqual([0]);                  // only a observed
    expect(isValidHistory(history)).toBe(false);                    // b is a leaf missing its data
  });

  it('accepts a 2-node direct-ancestry tree whose root is also a leaf', () => {
    // A single branch a—b where BOTH sequences are observed: b is the ancestor (the
    // root) AND a genuine tip.  A "root that is also a leaf" is legitimate; the
    // observed degree-1 root stays classified as a leaf, so seqs (== {a,b}) matches.
    const alm = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3);
    const history: History = {
      tree: new Set([makeBranchKey(0, 1)]),
      branchLength: new Map([[makeBranchKey(0, 1), 0.2]]),
      nodeName: { nodeToName: new Map([[0, 'a'], [1, 'b']]), nameToNode: new Map([['a', 0], ['b', 1]]) },
      seqs: new Map([[0, [0, 1, 2]], [1, [0, 1, 3]]]),
      seqLen: new Map([[0, 3], [1, 3]]),
      pairwise: (() => { const p = new PairwiseAlignmentMap(); p.set(0, 1, alm); return p; })(),
    };
    expect(isValidHistory(history)).toBe(true);
  });

  it('rejects a cyclic (non-tree) graph with an unobserved degree-1 node', () => {
    // Adversarial regression: an earlier "delete the unobserved max-id root from the
    // leaf set" refinement let a CYCLIC graph slip through isValidHistory — it removed
    // exactly the degree-1 node whose leaf-count imbalance was the only thing catching
    // the cycle (there is no explicit acyclicity check).  Plain degree==1 keeps that
    // node in the leaf set, so leaves != seqs and the malformed graph is rejected.
    // Triangle 0-1-2 (a cycle) + stem 0-3; seqs empty.  Degrees: 0:3, 1:2, 2:2, 3:1.
    const branches = [makeBranchKey(0, 1), makeBranchKey(1, 2), makeBranchKey(0, 2), makeBranchKey(0, 3)];
    const empty = new PairwiseAlignment([], 0, 0);
    const pw = new PairwiseAlignmentMap();
    for (const b of branches) { const [i, j] = parseBranch(b); pw.set(i, j, empty); }
    const history: History = {
      tree: new Set(branches),
      branchLength: new Map(branches.map(b => [b, 0.1])),
      nodeName: { nodeToName: new Map([[0, 'n0'], [1, 'n1'], [2, 'n2'], [3, 'n3']]),
        nameToNode: new Map([['n0', 0], ['n1', 1], ['n2', 2], ['n3', 3]]) },
      seqs: new Map(),
      seqLen: new Map([[0, 0], [1, 0], [2, 0], [3, 0]]),
      pairwise: pw,
    };
    expect(isValidHistory(history)).toBe(false); // degree-1 node 3 stays a leaf; leaves != seqs
  });
});

describe('parseFASTA', () => {
  it('parses test.newick and test.fa and returns correct mappings', async () => {
    const fastaFileContents = readFileSync(__dirname + '/__data__/test.fa', 'utf8');
    const newickFileContents = readFileSync(__dirname + '/__data__/test.newick', 'utf8');
    const alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
    const { history, msa } = parseNewickAndFasta(newickFileContents, fastaFileContents, alphabet);
    const { pairwise, tree, branchLength: branchLengths, nodeName: nodeNameMap, seqs } = history;
    runParseMSATest(pairwise, tree, branchLengths, nodeNameMap, seqs, msa);
  });
});

describe('historyToStockholm', () => {
    it('prints out a history back to Stockholm format after parsing it in', async () => {
        const { history } = parseTreeAndMSA ('(a:0.1,b:0.3)c;', new Map ([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**']]), proteinAlphabet);
        const stock = historyToStockholm(history, proteinAlphabet);
        expect(stock).toMatch("# STOCKHOLM 1.0\n#=GF NH (a:0.1,b:0.3)c;\na acds\nb a-ds\nc *-**\n//\n");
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
    it('deletes a branch and updates the history correctly', async () => {
        const history = mockHistory();
        const [history_c, history_g, t_cg, a_cg] = DeleteBranch(2, 6, history);

        expect(historyToStockholm(history_c, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH (a:0.1,b:0.3)c;\na acds\nb a-ds\nc *-**\n//\n");
        expect(historyToStockholm(history_g, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH ((d:0.15,e:0.25)f:0.05)g;\nd hds\ne mds\nf ***\ng ***\n//\n");
    });
});

describe('AddBranch', () => {
    it('adds a branch and updates the history correctly', async () => {
        const history = mockHistory();
        const [history_c, history_g, t_cg, a_cg] = DeleteBranch(2, 6, history);

        const history_cg = AddBranch(2, 6, history_c, history_g, t_cg, a_cg);

        // Newick child order is now CANONICAL (ascending node-id) — computeDirectedTopology sorts
        // adjacency ascending (the determinism fix matching Rust), so root g's children print
        // c-clade (node 2) before f-clade, and c's children a(0) before b(1).  Same topology/homology.
        expect(historyToStockholm(history_cg, proteinAlphabet)).toMatch("# STOCKHOLM 1.0\n#=GF NH ((a:0.1,b:0.3)c:0.2,(d:0.15,e:0.25)f:0.05)g;\na acds\nb a-ds\nc *-**\nd h-ds\ne m-ds\nf *-**\ng *-**\n//\n");
    });
});

describe('SplitBranch', () => {
    it('splits a branch and updates the history correctly', async () => {
        const history = mockHistory();
        const m = Math.max(...GetTreeNodes(history.tree).values()) + 1;
        const m_name = `Node${m}`;

        const alm = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 4);
        const amn = new PairwiseAlignment([[0, 0], [2, 1], [3, 2]], 4, 3);
        const history_m = SplitBranch(0, m, 2, history, 0.03, 0.07, 4, alm, amn);

        expect(historyToStockholm(history_m, proteinAlphabet)).toMatch(`# STOCKHOLM 1.0\n#=GF NH (a:0.03,(b:0.3,((d:0.15,e:0.25)f:0.05)g:0.2)c:0.07)${m_name};\na acds\nb a-ds\nc *-**\nd h-ds\ne m-ds\nf *-**\ng *-**\n${m_name} ****\n//\n`);
    });
});

describe('MergeBranches', () => {
    it('merges two branches and updates the history correctly', async () => {
        const history = mockHistory();
        const m = Math.max(...GetTreeNodes(history.tree).values()) + 1;
        const m_name = `Node${m}`;

        const alm = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 4);
        const amn = new PairwiseAlignment([[0, 0], [2, 1], [3, 2]], 4, 3);
        const history_lmn = SplitBranch(0, m, 2, history, 0.03, 0.07, 4, alm, amn);

        const [history_ln, t_lm, history_m] = MergeBranches(0, m, 2, history_lmn);
        // Canonical child order (ascending node-id) — c's children now a(0) before b(1); see AddBranch note.
        expect(historyToStockholm(history_ln, proteinAlphabet)).toMatch(`# STOCKHOLM 1.0\n#=GF NH ((a:0.1,b:0.3)c:0.2,(d:0.15,e:0.25)f:0.05)g;\na acds\nb a-ds\nc *-**\nd h-ds\ne m-ds\nf *-**\ng *-**\n//\n`);
    });
});


// Test MakeSubtree
describe('MakeSubtree', () => {
    it('creates a subtree containing only specified nodes', async () => {
        const history = mockHistory();
        const nodeset = new Set<Node>([0, 1, 2]); // nodes a, b, c
        
        const subtree = MakeSubtree(nodeset, history);
        
        // Check that the subtree contains only the specified nodes
        expect(subtree.seqLen.size).toBe(3);
        expect(subtree.seqLen.has(0)).toBe(true); // node a
        expect(subtree.seqLen.has(1)).toBe(true); // node b
        expect(subtree.seqLen.has(2)).toBe(true); // node c
        expect(subtree.seqLen.has(3)).toBe(false); // node d should not be present
        
        // Check that only relevant branches are included
        expect(subtree.tree.has(makeBranchKey(0, 2))).toBe(true); // a-c
        expect(subtree.tree.has(makeBranchKey(1, 2))).toBe(true); // b-c
        expect(subtree.tree.has(makeBranchKey(2, 6))).toBe(false); // c-g should not be present
        
        // Check that branch lengths are preserved
        expect(subtree.branchLength.get(makeBranchKey(0, 2))).toBeCloseTo(0.1);
        expect(subtree.branchLength.get(makeBranchKey(1, 2))).toBeCloseTo(0.3);
        
        // Check that pairwise alignments are preserved
        expect(subtree.pairwise.has(0, 2)).toBe(true);
        expect(subtree.pairwise.has(1, 2)).toBe(true);
        
        // Check that node names are preserved
        expect(subtree.nodeName.nodeToName.get(0)).toBe('a');
        expect(subtree.nodeName.nodeToName.get(1)).toBe('b');
        expect(subtree.nodeName.nodeToName.get(2)).toBe('c');
    });
    
    it('handles empty nodeset', async () => {
        const history = mockHistory();
        const nodeset = new Set<Node>();
        
        const subtree = MakeSubtree(nodeset, history);
        
        expect(subtree.tree.size).toBe(0);
        expect(subtree.seqLen.size).toBe(0);
        expect(subtree.pairwise.size).toBe(0);
        expect(subtree.branchLength.size).toBe(0);
    });
    
    it('handles single node', async () => {
        const history = mockHistory();
        const nodeset = new Set<Node>([0]); // just node a
        
        const subtree = MakeSubtree(nodeset, history);
        
        expect(subtree.tree.size).toBe(0); // no branches with single node
        expect(subtree.seqLen.size).toBe(1);
        expect(subtree.seqLen.has(0)).toBe(true);
        expect(subtree.nodeName.nodeToName.get(0)).toBe('a');
    });
});

// Test MakePairGuide
describe('MakePairGuide', () => {
    it('creates a guide pairwise alignment', async () => {
        const history = mockHistory();
        const guideMSA = BuildMSA(history);
        
        // Test with nodes from the tree
        const l = 0; // node a
        const m = 2; // node c (internal)
        const n = 1; // node b
        const x = 3; // node d
        
        const envCoords: EnvelopeCoordinates = null; // no envelope constraints
        
        const [guideAlignment, pairwiseEnvCoords] = MakePairGuide(l, m, n, x, history, guideMSA, envCoords);
        
        // Check that we got a pairwise alignment
        expect(guideAlignment).toBeInstanceOf(PairwiseAlignment);
        
        // Check that envelope coordinates are null when input is null
        expect(pairwiseEnvCoords).toBe(null);
        
        // Check that the alignment has reasonable properties
        expect(guideAlignment.size()).toBeGreaterThan(0);
        expect(guideAlignment.getPairs().length).toBeGreaterThan(0);
    });
    
    it('handles envelope coordinates', async () => {
        const history = mockHistory();
        const guideMSA = BuildMSA(history);
        
        const l = 0; // node a
        const m = 2; // node c
        const n = 1; // node b
        const x = 3; // node d
        
        // Create mock envelope coordinates
        const col1 = new Map<Node, SeqPos>([[0, 1], [3, 1]]);
        const col2 = new Map<Node, SeqPos>([[0, 3], [3, 3]]);
        const envCoords: EnvelopeCoordinates = [col1, col2];
        
        const [guideAlignment, pairwiseEnvCoords] = MakePairGuide(l, m, n, x, history, guideMSA, envCoords);
        
        // Check that we got pairwise envelope coordinates
        expect(pairwiseEnvCoords).not.toBe(null);
        if (pairwiseEnvCoords && Array.isArray(pairwiseEnvCoords)) {
            expect(pairwiseEnvCoords).toHaveLength(2);
            expect(pairwiseEnvCoords[0]).toHaveLength(2);
            expect(pairwiseEnvCoords[1]).toHaveLength(2);
        }
    });
});

// Test MakeEnvelope
describe('MakeEnvelope', () => {
    // Helper to create a mock rate matrix
    function createMockRateMatrix(): RateMatrix {
        const alphabet = ['A', 'T'];
        const alphabetMapping = createDummyAlphabetMapping(alphabet);
        const rateMatrix = new DenseRateMatrix(alphabetMapping);
        // Set some rates to make it valid
        rateMatrix.setRate(0, 1, 0.5);
        rateMatrix.setRate(1, 0, 0.5);
        rateMatrix.setRate(0, 0, -0.5);
        rateMatrix.setRate(1, 1, -0.5);
        return rateMatrix;
    }

    it('creates a full envelope when K is Infinity', async () => {
        const Lx = 5;
        const Ly = 4;
        const indelParams: TKF92IndelParams = { lambda: 0.1, mu: 0.1, r: 0.5 };
        const mockHMM = new TKF92JointPairHMM({
            sub: createMockRateMatrix(),
            indel: indelParams
        }, 0.1);
        const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3);
        const K = Infinity;
        const envCoords: PairwiseEnvelopeCoordinates = null;
        
        const envelope = MakeEnvelope(Lx, Ly, mockHMM, alignment, K, envCoords);
        
        // Check that envelope is created and has expected structure
        expect(envelope).toBeDefined();
        expect(envelope.visits).toBeDefined();
        expect(typeof envelope.visits).toBe('function');
        
        // Full envelope should allow most coordinates
        expect(envelope.visits(0, 0, 0)).toBe(true);
        expect(envelope.visits(Lx, Ly, 0)).toBe(true);
    });
    
    it('creates a banded envelope when K is finite', async () => {
        const Lx = 5;
        const Ly = 4;
        const indelParams: TKF92IndelParams = { lambda: 0.1, mu: 0.1, r: 0.5 };
        const mockHMM = new TKF92JointPairHMM({
            sub: createMockRateMatrix(),
            indel: indelParams
        }, 0.1);
        const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 2]], 3, 3);
        const K = 2; // band width
        const envCoords: PairwiseEnvelopeCoordinates = null;
        
        const envelope = MakeEnvelope(Lx, Ly, mockHMM, alignment, K, envCoords);
        
        // Check that envelope is created
        expect(envelope).toBeDefined();
        expect(envelope.visits).toBeDefined();
        expect(typeof envelope.visits).toBe('function');
        
        // Banded envelope should be more restrictive
        expect(envelope.visits(0, 0, 0)).toBe(true);
        // Some coordinates should be rejected (exact behavior depends on implementation)
        expect(envelope.visits(0, Ly, 0)).toBe(false);
        expect(envelope.visits(Lx, 0, 0)).toBe(false);
    });
    
    it('creates a local envelope when coordinates are provided', async () => {
        const Lx = 5;
        const Ly = 4;
        const indelParams: TKF92IndelParams = { lambda: 0.1, mu: 0.1, r: 0.5 };
        const mockHMM = new TKF92JointPairHMM({
            sub: createMockRateMatrix(),
            indel: indelParams
        }, 0.1);
        const alignment = new PairwiseAlignment([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], 5, 5);
        const K = 2;
        const envCoords: PairwiseEnvelopeCoordinates = [[1, 1], [3, 3]];
        
        const envelope = MakeEnvelope(Lx, Ly, mockHMM, alignment, K, envCoords);
        
        // Check that envelope is created
        expect(envelope).toBeDefined();
        expect(envelope.visits).toBeDefined();
        expect(typeof envelope.visits).toBe('function');
        
        // Local envelope should respect the coordinate constraints
        expect(envelope.visits(1, 1, 1)).toBe(true);
        expect(envelope.visits(4, 4, 1)).toBe(true);
        expect(envelope.visits(4, 1, 1)).toBe(false); // outside the local region
    });
});

describe('isValidHistory', () => {
    it('should validate a correct history', async () => {
        const history = mockHistory();
        const allNodes = GetTreeNodes(history.tree);
        
        // Find leaf and internal nodes
        const leafNodes = new Set<Node>();
        const internalNodes = new Set<Node>();
        const root = Math.max(...allNodes);
        
        for (const node of allNodes) {
            const children = Children(node, history.tree, root);
            if (children.length === 0) {
                leafNodes.add(node);
            } else {
                internalNodes.add(node);
            }
        }
        
        // Let's try the validation step by step
        const result = isValidHistory(history);
        expect(result).toBe(true);
    });

    it('should reject history with missing branch lengths', async () => {
        const history = mockHistory();
        // Remove a branch length
        const firstBranch = Array.from(history.branchLength.keys())[0];
        history.branchLength.delete(firstBranch);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with negative branch length', async () => {
        const history = mockHistory();
        // Set negative branch length
        const firstBranch = Array.from(history.branchLength.keys())[0];
        history.branchLength.set(firstBranch, -0.1);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing sequence for leaf node', async () => {
        const history = mockHistory();
        // Remove a sequence
        const firstLeaf = Array.from(history.seqs.keys())[0];
        history.seqs.delete(firstLeaf);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing sequence length', async () => {
        const history = mockHistory();
        // Remove a sequence length
        const firstNode = Array.from(history.seqLen.keys())[0];
        history.seqLen.delete(firstNode);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing pairwise alignment', async () => {
        const history = mockHistory();
        // Remove a pairwise alignment
        const firstBranch = Array.from(history.pairwise.keys())[0];
        const [i, j] = parseBranch(firstBranch);
        history.pairwise.delete(i, j);
        expect(isValidHistory(history)).toBe(false);
    });
});
