import stringify from 'fast-json-stable-stringify';
import { History, parseTreeAndMSA, historyToStockholm, DeleteBranch, MergeBranches } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { SampleSubtree, SamplePaths, logSampledPathsProb, SampleMidpoint } from '../mcmc';
import { BranchKey, makeBranchKey, GetTreeNodes, Children, Node } from '../tree';
import { RandomNumberGenerator } from '../mathutil';
import { historyToCigarTree } from '../cigartree';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { SmideStateIndex } from '../smide';
import { DenseRateMatrix } from '../submat';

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

// Test SampleSubtree
describe('SampleSubtree', () => {
    // Mock random number generator for reproducible tests
    const mockRNG = (): RandomNumberGenerator => {
        let seed = 0.5;
        return () => {
            seed = (seed * 9301 + 49297) % 233280;
            return seed / 233280;
        };
    };
    
    it('samples a subtree from a given tree', () => {
        const history = mockHistory();
        const rng = mockRNG();
        const p = 0.5; // probability of expansion
        
        const [subtree, rootNode, leafNodes] = SampleSubtree(rng, history.tree, p);
        
        // Check that we got a valid subtree
        expect(subtree).toBeInstanceOf(Set);
        expect(subtree.size).toBeGreaterThan(0);
        
        // Check that root node is valid
        expect(typeof rootNode).toBe('number');
        expect(rootNode >= 0).toBe(true);
        
        // Check that leaf nodes are valid
        expect(Array.isArray(leafNodes)).toBe(true);
        expect(leafNodes.length).toBeGreaterThan(0);
        
        // All branches in subtree should be valid branches from original tree
        for (const branch of subtree) {
            expect(history.tree.has(branch)).toBe(true);
        }
    });

    it('expands subtree with higher probability', () => {
        const history = mockHistory();
        const rng1 = mockRNG();
        const rng2 = mockRNG();
        
        // Sample with low expansion probability
        const [subtree1] = SampleSubtree(rng1, history.tree, 0.1);
        
        // Sample with high expansion probability
        const [subtree2] = SampleSubtree(rng2, history.tree, 0.9);
        
        // Higher probability should tend to give larger subtrees
        // (This is probabilistic, but the RNG's we've used should yield consistent results)
        expect(subtree1.size).toBeGreaterThan(0);
        expect(subtree2.size).toBeGreaterThan(0);
        expect(subtree2.size).toBeGreaterThan(subtree1.size);
    });
});

// Function historiesAreEqual(h1,h2): to test whether two History's are equal,
// first convert to CIGAR trees then (canonical) JSON.stringify and compare the strings.
function historiesAreEqual(h1: History, h2: History): boolean {
    const tree1 = historyToCigarTree(h1);
    const tree2 = historyToCigarTree(h2);
    function replacer (key : string, val: any) {
      return val.toFixed ? Number(val.toFixed(5)) : val;
    }
//    console.warn({tree1:stringify(transformWithReplacer(tree1, replacer)),tree2: stringify(transformWithReplacer(tree2, replacer))});
    return stringify(transformWithReplacer(tree1, replacer)) === stringify(transformWithReplacer(tree2, replacer));
}

type Replacer = (this: any, key: string, value: any) => any;

function transformWithReplacer<T>(input: T, replacer: Replacer): any {
  const stack: any[] = [];

  function applyToJSON(value: any, key: string) {
    if (value && typeof value === "object") {
      const toJSON = (value as any).toJSON;
      if (typeof toJSON === "function") {
        return toJSON.call(value, key);
      }
    }
    return value;
  }

  function Str(key: string, holder: any): any {
    let value = holder[key];

    // Step 1: toJSON
    value = applyToJSON(value, key);

    // Step 2: replacer
    value = replacer.call(holder, key, value);

    // Handle primitives after replacer
    const t = typeof value;
    if (value === null) return null;

    if (t === "number") {
      // JSON.stringify renders NaN/±Infinity as null
      return Number.isFinite(value) ? value : null;
    }
    if (t === "string" || t === "boolean") return value;

    if (t === "bigint") {
      // Matches JSON.stringify behavior
      throw new TypeError("Do not know how to serialize a BigInt");
    }
    if (t === "undefined" || t === "function" || t === "symbol") {
      // Omit in objects; becomes null in arrays (handled by caller)
      return undefined;
    }

    // Objects/arrays
    if (t === "object") {
      // Circular reference check
      if (stack.indexOf(value) !== -1) {
        throw new TypeError("Converting circular structure to JSON");
      }

      stack.push(value);
      let result: any;

      if (Array.isArray(value)) {
        const len = value.length >>> 0;
        result = new Array(len);
        for (let i = 0; i < len; i++) {
          const v = Str(String(i), value);
          // In arrays, undefined/function/symbol -> null
          result[i] = v === undefined ? null : v;
        }
      } else {
        result = {};
        // Only enumerable own string keys, default property order
        for (const k of Object.keys(value)) {
          const v = Str(k, value);
          if (v !== undefined) {
            (result as any)[k] = v;
          }
          // else omit property (matches JSON.stringify)
        }
      }

      stack.pop();
      return result;
    }

    // Fallback: nothing else is representable
    return undefined;
  }

  // Per JSON.stringify, start with a wrapper holder { "": input }
  const holder = { "": input as any };
  return Str("", holder);
}

// A simple TKF92 model with very low indel rates (order 0.01) and a Jukes-Cantor DNA substitution model with a low substitution rate (order 0.1).
function mockTKF92Params(indelRate: number = 0.01): TKF92Params {
    const dnaAlphabet = ['A', 'C', 'G', 'T'];
    const alphabetMapping = createDummyAlphabetMapping(dnaAlphabet);
    
    // Create Jukes-Cantor substitution matrix with low substitution rate
    const jcMatrix = new DenseRateMatrix(alphabetMapping);
    const alpha = 0.1; // substitution rate (order 0.1)
    
    // Set all off-diagonal rates to alpha
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) {
                jcMatrix.setRate(i, j, alpha);
            }
        }
    }
    jcMatrix.setNegativeDiagonal();
    
    // Very low indel rates (order 0.01)
    const indelParams: TKF92IndelParams = {
        lambda: indelRate,    // insertion rate
        mu: indelRate * 1.1,  // deletion rate
        r: 0.5        // probability of match extension
    };
    
    return {
        sub: jcMatrix,
        indel: indelParams
    };
}

describe ('MCMC kernel moves', () => {
    // For the following tests, use two mock History's:
    //  H_abcdefg with tree (a:1,(b:1,(c:1,d:1)e:1)f:1)g; and the following MSA:
    //    a: ACGTA-
    //    b: AC-T-A
    //    c: A-GT--
    //    d: A-GC--
    //    e: *-**--
    //    f: ****--
    //    g: *****-
    //  H_xyz another with tree (y:1,z:1)x; and the following MSA:
    //    x: -***--
    //    y: TAGC-A
    //    z: -AGCA-
    // To ensure that node numbers are unique, it's probably best to construct these by starting with:
    //  H_abcdefgmxyz with tree (a:1,(b:1,((y:1,z:1)x:1,(c:1,d:1)e:0.01)m:0.99)f:1)g; and the following MSA:
    //    a: -ACGT-A--
    //    b: -AC-T--A-
    //    c: -A-GT----
    //    d: -A-GC----
    //    e: -*-**----
    //    f: -****----
    //    g: -****-*--
    //    m: -*-**----
    //    x: -*-**----
    //    y: TA-GC---A
    //    z: -A-GCA---
    // This History is best constructed by calling ParseTreeAndMSA.
    // Then call DeleteBranch on branch (m,x) to get H_xyz and (intermediate result) H_abcdefgm,
    // followed by MergeBranches on branches (f,m) and (m,e) of H_abcdefgm to get H_abcdefg.

    const H_abcdefgmxyz = parseTreeAndMSA(
        '((a:1,(b:1,((y:1,z:1)x:1,(c:1,d:1)e:0.01)m:0.99)f:1)g;',
        new Map([
            ['a', '-ACGT-A--'],
            ['b', '-AC-T--A-'],
            ['c', '-A-GT----'],
            ['d', '-A-GC----'],
            ['e', '-*-**----'],
            ['f', '-****----'],
            ['g', '-****-*--'],
            ['m', '-*-**----'],
            ['x', '-*-**----'],
            ['y', 'TA-GC---A'],
            ['z', '-A-GCA---']
        ]),
        dnaAlphabet
    ).history;
    const m = H_abcdefgmxyz.nodeName.nameToNode.get('m')!;
    const x = H_abcdefgmxyz.nodeName.nameToNode.get('x')!;
    const f = H_abcdefgmxyz.nodeName.nameToNode.get('f')!;
    const e = H_abcdefgmxyz.nodeName.nameToNode.get('e')!;
    const [H_abcdefgm, H_xyz] = DeleteBranch(m, x, H_abcdefgmxyz);
    const [H_abcdefg, l_fm, H_m] = MergeBranches(f, m, e, H_abcdefgm);

    // Test that H_abcdefg is the expected History
    it('constructs test history H_abcdefg and valid intermediate histories', () => {
        expect(isValidHistory(H_abcdefgmxyz)).toBe(true);
        expect(isValidHistory(H_abcdefgm)).toBe(true);
        expect(isValidHistory(H_abcdefg)).toBe(true);
        expect(historyToStockholm(H_abcdefg, dnaAlphabet))
        .toBe('# STOCKHOLM 1.0\n#=GF NH (a:1,(b:1,(c:1,d:1)e:1)f:1)g;\n'
            + 'a ACGT-A\ng ****-*\nb AC-TA-\nf ****--\nc A-GT--\ne *-**--\nd A-GC--\n//\n');
    });

    // Alignment tests should use no envelope constraints, and a deterministic RNG that generates numbers close to (or just equal to) 0.5,
    // which will (for example) tend to sample the modal option from a categorical distribution if the probability at the mode is >0.5.
    function mockRNG(): RandomNumberGenerator {
        let seed = 0.5;
        return () => seed;
    }

    // Test SamplePaths on branch e-f of H_abcdefg yields the state path S->M->I->M->M->E with probability 1
    // (no other state path is possible)
    const ef_key = makeBranchKey(e, f);
    const ef_subtree = new Set<BranchKey>([ef_key]);
    const SMIMME_path =
            [SmideStateIndex.SmideStateS,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateI,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateE];  // [0,1,2,1,1,4] = [S,M,I,M,M,E]
    const tkfParams = mockTKF92Params();
    it('samples correct path on branch e-f of H_abcdefg', () => {
        const rng = mockRNG();
        const [paths, logP] = SamplePaths(rng, ef_subtree, e, H_abcdefg, tkfParams);
        expect(paths.size).toBe(1);
        expect(paths.get(e, f)).toEqual(SMIMME_path);
        expect(logP).toBeCloseTo(0);
    });

    // Test logSampledPathsProb for the SamplePaths example yields the same log-probability as returned by SamplePaths
    it('computes correct log probability for SamplePaths', () => {
        const paths = new BranchPaths();
        paths.set(e, f, SMIMME_path);
        const logP = logSampledPathsProb(ef_subtree, e, H_abcdefg, paths, tkfParams);
        expect(logP).toBeCloseTo(0);
    });

    // Test SampleMidpoint (inserting midpoint m into branch f-e of H_abcdefg) produces H_abcdefgm
    // with state paths S->M->I->M->M->E (f-m) and S->M->M->M->M->E (m-e) and log-probability close to 0.0
    const SMMMME_path =
            [SmideStateIndex.SmideStateS,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateM,
             SmideStateIndex.SmideStateE];  // [0,1,1,1,1,4] = [S,M,M,M,M,E]
    it('samples midpoint m on branch f-e of H_abcdefg', () => {
        const rng = mockRNG();
        const [phi_fm, phi_me, H_m, logProb] = SampleMidpoint(rng, f, m, e, H_abcdefg, SMIMME_path, 0.99, tkfParams);

        // Validate that the sampled history H_m is well-formed
        expect(isValidHistory(H_m)).toBe(true);

        // DEBUGGING 8/10
        // Cigar tree for H_m has "cigar":"4M" on m->e branch, which is incorrect (length of node e should be 3)
        // Probably a branch is (not) getting flipped somewhere (using length of m's parent f instead of e)

        console.warn({H_m:JSON.stringify(historyToCigarTree(H_m)), H_abcdefgm: JSON.stringify(historyToCigarTree(H_abcdefgm)), H_abcdefg: JSON.stringify(historyToCigarTree(H_abcdefg))});
        expect(phi_fm).toEqual(SMIMME_path);
        expect(phi_me).toEqual(SMMMME_path);
        expect(historiesAreEqual(H_m, H_abcdefgm)).toBe(true);
        expect(logProb).toBeCloseTo(0);
    });

    // Test logSampledMidpointProb for the SampleMidpoint example yields the same log-probability as returned by SampleMidpoint

    // Test logSampledMidpairProb for the SampleMidpoint example yields a log-probability close to 0.0

    // Test AlignNodes (aligning H_xyz via x to H_abcdefgm via m) produces H_abcdefgmxyz and log-probability close to 0.0

    // Test logAlignNodesProb for the AlignNodes example yields the same log-probability as returned by AlignNodes

    // Test SplitAndAlign (splitting branch f-e of H_abcdefg into branches f-m and m-e, then aligning m to x) produces H_abcdefgmxyz,
    // i.e. combining the SampleMidpoint and AlignNodes tests, yielding consistent results

    // Test logSplitAndAlignProb for the SplitAndAlign example yields the same log-probability as returned by SplitAndAlign

    // Test the function returned by makeTKFLogLikelihood correctly computes the log likelihood of the mock History for the mock TKF92 params

    // Test AlignSubtree on H_abcdefgmxyz for nodes {g,f,m,x,y,z} with root g and "ordered leaves" [y,z,m,f] yields:
    //  H_abcdefgmxyz2 with tree (a:1,(b:1,((y:1,z:1)x:1,(c:1,d:1)e:0.01)m:0.99)f:1)g; and the following MSA:
    //    a: -ACGTA
    //    b: -AC-TA
    //    c: -A-GT-
    //    d: -A-GC-
    //    e: -*-**-
    //    f: -*****
    //    g: -*****
    //    m: -*-***
    //    x: -*-***
    //    y: TA-GCA
    //    z: -A-GCA


    // Test PruneGraft where the original subtree ((x,k)j)i is ((d,c)e)m and the branch for attachment l-n is m-x
    // Specifically the parameters (i,j,x,l,n,l_lm,l_mx) should be (m,e,d,m,x,0.6,0.3)
    // This should yield a new History with tree (a:1,(b:1,((((y:1,z:1)x:0.3,d:0.4)e:0.6,c:2)m:1)f:1)g:1; and the following MSA:
    //    a: -ACGTA
    //    b: -AC-TA
    //    c: -A-GT-
    //    d: -A-GC-
    //    e: -*-**-
    //    f: -*****
    //    g: -*****
    //    m: -*-***
    //    x: -*-***
    //    y: TA-GCA
    //    z: -A-GCA
    //
    // Note the MSA is unchanged; only the tree is modified.
    // This is a characteristic of the PruneGraft operation without realignment.


    // Test PruneGraftAlign where the original subtree ((x,k)j)i is ((z,y)x)m and the branch for attachment l-n is f-b
    // Specifically the parameters (i,j,x,l,n,l_lm,l_mx) should be (m,x,z,f,b,0.9,0.3)
    // This should yield a new History with tree (a:1,((b:0.1,z:0.3)x:0.9,(y:2,(c:1,d:1)e:1)m:1)f:1)g; and the following MSA:
    //    a: -ACGTA
    //    b: -AC-TA
    //    c: -A-GT-
    //    d: -A-GC-
    //    e: -*-**-
    //    f: -*****
    //    g: -*****
    //    m: -*-***
    //    x: -**-**
    //    y: TA-GCA
    //    z: -AG-CA
    //
    // Nodes x and z are realigned (favoring substitutions over indels to keep them the same length as node b),
    // while the rest of the MSA is unchanged.
});

// Import additional functions for testing
import { 
    BranchPaths, 
    isBranchPathsConsistentWithSeqLen
} from '../mcmc';
import { isValidHistory } from '../history'
import { isValidNodeNameMap } from '../msa';
import { SmideStatePath } from '../smide';

describe('BranchPaths', () => {
    let branchPaths: BranchPaths;

    beforeEach(() => {
        branchPaths = new BranchPaths();
    });

    it('should handle basic get and set operations', () => {
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateI,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.get(1, 2)).toEqual(path);
        expect(branchPaths.has(1, 2)).toBe(true);
    });

    it('should handle ancestor/descendant label flipping', () => {
        const originalPath: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateI,
            SmideStateIndex.SmideStateD,
            SmideStateIndex.SmideStateE
        ];
        
        const expectedReversed: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateD,
            SmideStateIndex.SmideStateI,
            SmideStateIndex.SmideStateE
        ];
        
        // Set with ancestor > descendant (should flip)
        branchPaths.set(3, 1, originalPath);
        
        // Get with original order (should return flipped path)
        expect(branchPaths.get(3, 1)).toEqual(originalPath);
        
        // Get with canonical order should return original
        expect(branchPaths.get(1, 3)).toEqual(expectedReversed);
    });

    it('should provide consistent key-based access', () => {
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.get(1, 2)).toEqual(path);
        expect(branchPaths.has(1, 2)).toBe(true);
    });

    it('should handle deletion operations', () => {
        const path: SmideStatePath = [SmideStateIndex.SmideStateS, SmideStateIndex.SmideStateE];
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.has(1, 2)).toBe(true);
        
        expect(branchPaths.delete(1, 2)).toBe(true);
        expect(branchPaths.has(1, 2)).toBe(false);
        expect(branchPaths.get(1, 2)).toBeUndefined();
    });
});

describe('isValidHistory', () => {
    it('should validate a correct history', () => {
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

    it('should reject history with missing branch lengths', () => {
        const history = mockHistory();
        // Remove a branch length
        const firstBranch = Array.from(history.branchLength.keys())[0];
        history.branchLength.delete(firstBranch);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with negative branch length', () => {
        const history = mockHistory();
        // Set negative branch length
        const firstBranch = Array.from(history.branchLength.keys())[0];
        history.branchLength.set(firstBranch, -0.1);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing sequence for leaf node', () => {
        const history = mockHistory();
        // Remove a sequence
        const firstLeaf = Array.from(history.seqs.keys())[0];
        history.seqs.delete(firstLeaf);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing sequence length', () => {
        const history = mockHistory();
        // Remove a sequence length
        const firstNode = Array.from(history.seqLen.keys())[0];
        history.seqLen.delete(firstNode);
        expect(isValidHistory(history)).toBe(false);
    });

    it('should reject history with missing pairwise alignment', () => {
        const history = mockHistory();
        // Remove a pairwise alignment
        const firstBranch = Array.from(history.pairwise.keys())[0];
        history.pairwise.delete(firstBranch);
        expect(isValidHistory(history)).toBe(false);
    });
});

describe('isValidNodeNameMap', () => {
    it('should validate consistent node name map', () => {
        const history = mockHistory();
        expect(isValidNodeNameMap(history.nodeName)).toBe(true);
    });

    it('should accept empty node name map', () => {
        const emptyNodeName = {
            nodeToName: new Map<Node, string>(),
            nameToNode: new Map<string, Node>()
        };
        expect(isValidNodeNameMap(emptyNodeName)).toBe(true);
    });

    it('should reject node name map with size mismatch', () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>() // Missing the reverse mapping
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });

    it('should reject node name map with inconsistent forward mapping', () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>([['a', 2]]) // Wrong node for 'a'
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });

    it('should reject node name map with inconsistent reverse mapping', () => {
        const inconsistentNodeName = {
            nodeToName: new Map<Node, string>([[1, 'a']]),
            nameToNode: new Map<string, Node>([['b', 1]]) // Wrong name for node 1
        };
        expect(isValidNodeNameMap(inconsistentNodeName)).toBe(false);
    });
});

describe('isBranchPathsConsistentWithSeqLen', () => {
    it('should validate consistent branch paths', () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2], [2, 3]]);
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 D = 2 (ancestor length) and 2 M + 1 I = 3 (descendant length)
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateI,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(true);
    });

    it('should reject inconsistent ancestor length', () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 3], [2, 2]]); // ancestor should have length 3
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 D = 2 (but ancestor length is 3)
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });

    it('should reject inconsistent descendant length', () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2], [2, 4]]); // descendant should have length 4
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 I = 2 (but descendant length is 4)
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });

    it('should handle paths with deletions', () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 3], [2, 2]]);
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 1 D = 3 (ancestor length) and 2 M + 0 I = 2 (descendant length)
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateD,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(true);
    });

    it('should reject missing sequence lengths', () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2]]); // missing length for node 2
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        const path: SmideStatePath = [
            SmideStateIndex.SmideStateS,
            SmideStateIndex.SmideStateM,
            SmideStateIndex.SmideStateE
        ];
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });
});

