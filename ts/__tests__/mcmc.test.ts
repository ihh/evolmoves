import stringify from 'fast-json-stable-stringify';
import { History, parseTreeAndMSA, historyToStockholm, DeleteBranch, MergeBranches, isValidHistory } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { SampleSubtree, SamplePaths, logSampledPathsProb, SampleMidpoint, logSampledMidpointPathProb, logSampledMidpointAlignProb, BranchPaths,
    isBranchPathsConsistentWithSeqLen, AlignNodes, logAlignNodesProb, SplitAndAlign, logSplitAndAlignProb, makeTKFLogLikelihood, AlignSubtree, PruneGraft, PruneGraftAlign } from '../mcmc';
import { BranchKey, makeBranchKey, Children, Parent, GetTreeNodes } from '../tree';
import { BuildMSA } from '../history';
import { RandomNumberGenerator } from '../mathutil';
import { historyToCigarTree } from '../cigartree';
import { TKF92Params, TKF92IndelParams, TriadHMM, TriadElim, TriadStateIndex } from '../tkf';
import { SmideStateIndex, SmideStatePath } from '../smide';
import { DenseRateMatrix } from '../submat';

const proteinAlphabet: Alphabet = ['a','c','d','e','f','g','h','i','k','l','m','n','p','q','r','s','t','v'];
const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

/**
 * Helper function to convert a string representation of states to a SmideStatePath.
 * 
 * @param stateString - String where each character represents a state:
 *   'S' = Start state (SmideStateS)
 *   'M' = Match state (SmideStateM) 
 *   'I' = Insert state (SmideStateI)
 *   'D' = Delete state (SmideStateD)
 *   'E' = End state (SmideStateE)
 * @returns SmideStatePath array of corresponding SmideStateIndex values
 * @throws Error if an invalid character is encountered
 * 
 * @example
 * stringToStatePath("SMDMME") returns [SmideStateS, SmideStateM, SmideStateD, SmideStateM, SmideStateM, SmideStateE]
 */
function stringToStatePath(stateString: string): SmideStatePath {
    const stateMap: { [key: string]: SmideStateIndex } = {
        'S': SmideStateIndex.SmideStateS,
        'M': SmideStateIndex.SmideStateM,
        'I': SmideStateIndex.SmideStateI,
        'D': SmideStateIndex.SmideStateD,
        'E': SmideStateIndex.SmideStateE
    };
    
    const result: SmideStatePath = [];
    for (let i = 0; i < stateString.length; i++) {
        const char = stateString[i];
        if (!(char in stateMap)) {
            throw new Error(`Invalid state character '${char}' at position ${i}. Valid characters are: S, M, I, D, E`);
        }
        result.push(stateMap[char]);
    }
    
    return result;
}

function mockHistory(): History {
    const { history } = parseTreeAndMSA(
        '((a:0.1,b:0.3)c:0.2,(d:0.15,e:0.25)f:0.05)g;',
        new Map([['a', 'acds'], ['b', 'a-ds'], ['c', '*-**'], ['d', 'h-ds'], ['e', 'm-ds'], ['f', '*-**'], ['g', '*-**']]),
        proteinAlphabet
    );
    return history;
}

describe('BranchPaths', () => {
    let branchPaths: BranchPaths;

    beforeEach(() => {
        branchPaths = new BranchPaths();
    });

    it('should handle basic get and set operations', async () => {
        const path: SmideStatePath = stringToStatePath("SMIME");
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.get(1, 2)).toEqual(path);
        expect(branchPaths.has(1, 2)).toBe(true);
    });

    it('should handle ancestor/descendant label flipping', async () => {
        const originalPath: SmideStatePath = stringToStatePath("SMIDE");
        const expectedReversed: SmideStatePath = stringToStatePath("SMDIE");
        
        // Set with ancestor > descendant (should flip)
        branchPaths.set(3, 1, originalPath);
        
        // Get with original order (should return flipped path)
        expect(branchPaths.get(3, 1)).toEqual(originalPath);
        
        // Get with canonical order should return original
        expect(branchPaths.get(1, 3)).toEqual(expectedReversed);
    });

    it('should provide consistent key-based access', async () => {
        const path: SmideStatePath = stringToStatePath("SME");
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.get(1, 2)).toEqual(path);
        expect(branchPaths.has(1, 2)).toBe(true);
    });

    it('should handle deletion operations', async () => {
        const path: SmideStatePath = stringToStatePath("SE");
        
        branchPaths.set(1, 2, path);
        expect(branchPaths.has(1, 2)).toBe(true);
        
        expect(branchPaths.delete(1, 2)).toBe(true);
        expect(branchPaths.has(1, 2)).toBe(false);
        expect(branchPaths.get(1, 2)).toBeUndefined();
    });
});

describe('isBranchPathsConsistentWithSeqLen', () => {
    it('should validate consistent branch paths', async () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2], [2, 3]]);
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 D = 2 (ancestor length) and 2 M + 1 I = 3 (descendant length)
        const path: SmideStatePath = stringToStatePath("SMIME");
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(true);
    });

    it('should reject inconsistent ancestor length', async () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 3], [2, 2]]); // ancestor should have length 3
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 D = 2 (but ancestor length is 3)
        const path: SmideStatePath = stringToStatePath("SMME");
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });

    it('should reject inconsistent descendant length', async () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2], [2, 4]]); // descendant should have length 4
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 0 I = 2 (but descendant length is 4)
        const path: SmideStatePath = stringToStatePath("SMME");
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });

    it('should handle paths with deletions', async () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 3], [2, 2]]);
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        // Path with 2 M + 1 D = 3 (ancestor length) and 2 M + 0 I = 2 (descendant length)
        const path: SmideStatePath = stringToStatePath("SMDME");
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(true);
    });

    it('should reject missing sequence lengths', async () => {
        const branchPaths = new BranchPaths();
        const seqLen = new Map([[1, 2]]); // missing length for node 2
        const tree = new Set<BranchKey>([makeBranchKey(1, 2)]);
        
        const path: SmideStatePath = stringToStatePath("SME");
        
        branchPaths.set(1, 2, path);
        expect(isBranchPathsConsistentWithSeqLen(branchPaths, tree, seqLen)).toBe(false);
    });
});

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
    
    it('samples a subtree from a given tree', async () => {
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

    it('expands subtree with higher probability', async () => {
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
    const areEqual = stringify(transformWithReplacer(tree1, replacer)) === stringify(transformWithReplacer(tree2, replacer));
    if (!areEqual) {
        console.warn({tree1:stringify(transformWithReplacer(tree1, replacer)),tree2: stringify(transformWithReplacer(tree2, replacer))});
    }
    return areEqual;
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
    const m = H_abcdefgmxyz.nodeName.nameToNode.get('m')!;  // 8
    const x = H_abcdefgmxyz.nodeName.nameToNode.get('x')!;  // 4
    const f = H_abcdefgmxyz.nodeName.nameToNode.get('f')!;  // 9
    const e = H_abcdefgmxyz.nodeName.nameToNode.get('e')!;  // 7
    const [H_abcdefgm, H_xyz] = DeleteBranch(m, x, H_abcdefgmxyz);
    const [H_abcdefg, l_fm, H_m] = MergeBranches(f, m, e, H_abcdefgm);

    // Test that H_abcdefg is the expected History
    it('constructs test history H_abcdefg and valid intermediate histories', async () => {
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
    const SMIMME_path = stringToStatePath("SMIMME");
    const tkfParams = mockTKF92Params();
    it('samples correct path on branch e-f of H_abcdefg', async () => {
        const rng = mockRNG();
        const [paths, logP] = SamplePaths(rng, ef_subtree, e, H_abcdefg, tkfParams);
        expect(paths.size).toBe(1);
        expect(paths.get(e, f)).toEqual(SMIMME_path);
        expect(logP).toBeCloseTo(0);
    });

    // Test logSampledPathsProb for the SamplePaths example yields the same log-probability as returned by SamplePaths
    it('computes correct log probability for SamplePaths', async () => {
        const paths = new BranchPaths();
        paths.set(e, f, SMIMME_path);
        const logP = logSampledPathsProb(ef_subtree, e, H_abcdefg, paths, tkfParams);
        expect(logP).toBeCloseTo(0);
    });

    // Test SampleMidpoint (inserting midpoint m into branch f-e of H_abcdefg) produces H_abcdefgm
    // with state paths S->M->D->M->M->E (f-m) and S->M->M->M->M->E (m-e) and appropriate log-probability
    const SMMME_path = stringToStatePath("SMMME");
    const SMDMME_path = stringToStatePath("SMDMME");

    // The options for the path through the triad HMM are essentially (ignoring low-probability detours through null state ID)
    //  Path A:  SS->MM->Dm->MM->MM->EE
    //  Path B:  SS->MM->MD->MM->MM->EE
    // We expect the posterior probability to be P(A)/(P(A)+P(B)) = 1/(1+P(B)/P(A)) = 1/(1 + P(MM->MD)*P(MD->MM)/(P(MM->Dm)*P(Dm->MM)))
    const triadHMM = new TriadHMM(tkfParams, 0.99, 0.01);
    const elimHMM = TriadElim(triadHMM);
    const trans = elimHMM.getLogTransitionMatrix().map(row => row.map(Math.exp));

    const MM = TriadStateIndex.MM;
    const MD = TriadStateIndex.MD;
    const Dm = TriadStateIndex.Dm;

    const expectedSampleMidpointLogProb = -Math.log(1 + trans[MM][MD] * trans[MD][MM] / (trans[MM][Dm] * trans[Dm][MM]));

    it('samples midpoint m on branch f-e of H_abcdefg', async () => {
        const rng = mockRNG();
        const [phi_fm, phi_me, H_m, logProb] = SampleMidpoint(rng, f, m, e, H_abcdefg, SMDMME_path, 0.99, tkfParams);

        // Validate that the sampled history H_m is well-formed
        expect(isValidHistory(H_m,{logWarnings:true})).toBe(true);

        expect(phi_fm).toEqual(SMDMME_path);
        expect(phi_me).toEqual(SMMME_path);

        H_m.nodeName.nameToNode.set('m', m);  // ensure nodeName maps 'm' to node m
        H_m.nodeName.nodeToName.set(m, 'm');  // ensure nodeName maps node m to 'm'
        
        expect(historiesAreEqual(H_m, H_abcdefgm)).toBe(true);
        expect(logProb).toBeCloseTo(expectedSampleMidpointLogProb, 5);  // 5 digits of precision
    });

    // Test logSampledMidpointPathProb for the SampleMidpoint example yields the same log-probability as returned by SampleMidpoint
    it('computes correct log probability for sampled midpoint', async () => {
        const rng = mockRNG();
        const [phi_fm, phi_me, H_m, logProb] = SampleMidpoint(rng, f, m, e, H_abcdefg, SMDMME_path, 0.99, tkfParams);
        const computedLogProb = logSampledMidpointPathProb(f, m, e, H_m, SMDMME_path, phi_fm, phi_me, tkfParams);

        // logSampledMidpointPathProb mirrors SampleMidpoint's construction exactly
        // (forward DP on the eliminated triad + the RestoreNull identity), so
        // agreement with logProb is to numerical precision.
        // Comparison to the closed-form expected log-prob is limited by the
        // analytical-vs-numerical gap in the TriadHMM transition matrix
        // construction (5 digits, see line 489).
        expect(computedLogProb).toBeCloseTo(logProb, 12);
        expect(computedLogProb).toBeCloseTo(expectedSampleMidpointLogProb, 5);
    });

    // Test logSampledMidpointAlignProb for the SampleMidpoint example yields a log-probability close to the log-probability returned by SampleMidpoint
    it('computes correct log probability for sampled midpoint pair', async () => {
        const rng = mockRNG();
        const [phi_fm, phi_me, H_m, logProb] = SampleMidpoint(rng, f, m, e, H_abcdefg, SMDMME_path, 0.99, tkfParams);
        
        // logSampledMidpointAlignProb calculates the log probability of the midpoint alignment pair
        // This tests the consistency between the sampling and probability calculation
        const computedMidpairLogProb = logSampledMidpointAlignProb(f, m, e, H_m, tkfParams);
        
        // The midpair probability should be related to the SampleMidpoint probability
        // Note: these may not be exactly equal as they measure slightly different things:
        // - SampleMidpoint returns the probability of the specific paths chosen
        // - logSampledMidpointAlignProb returns the probability of the pairwise alignments (sums over the paths)
        
        expect(computedMidpairLogProb).toBeCloseTo(expectedSampleMidpointLogProb, 3);
    });

    // Test AlignNodes (aligning H_xyz via x to H_abcdefgm via m) produces valid history and finite log-probability
    it('aligns H_xyz via x to H_abcdefgm via m using AlignNodes', async () => {
        const rng = mockRNG();
        const a_mx = H_abcdefgmxyz.pairwise.get(m, x)!;
        const [phi_mx, h_result, logProb] = await AlignNodes(
            rng, m, x, H_abcdefgm, H_xyz, 1.0, a_mx, Infinity, null, tkfParams
        );
        expect(isValidHistory(h_result, {logWarnings: true})).toBe(true);
        expect(Number.isFinite(logProb)).toBe(true);
        // The result should have the same tree topology as H_abcdefgmxyz
        expect(h_result.tree.size).toBe(H_abcdefgmxyz.tree.size);
    });

    // Test logAlignNodesProb for the AlignNodes example yields the same log-probability as returned by AlignNodes
    it('computes correct log probability for AlignNodes', async () => {
        const rng = mockRNG();
        const a_mx = H_abcdefgmxyz.pairwise.get(m, x)!;
        const [phi_mx, h_result, logProb] = await AlignNodes(
            rng, m, x, H_abcdefgm, H_xyz, 1.0, a_mx, Infinity, null, tkfParams
        );
        const computedLogProb = await logAlignNodesProb(m, x, h_result, phi_mx, a_mx, Infinity, null, tkfParams);
        expect(computedLogProb).toBeCloseTo(logProb, 9);
    });

    // Test SplitAndAlign (splitting branch f-e of H_abcdefg, then aligning m to x)
    it('performs SplitAndAlign on branch f-e of H_abcdefg', async () => {
        const rng = mockRNG();
        const guideMSA = BuildMSA(H_abcdefgmxyz);
        const [phi_lm, phi_mn, phi_mx, h_result, logProb] = await SplitAndAlign(
            rng, f, m, e, x, H_abcdefg, H_xyz, SMDMME_path, 0.99, 1.0, guideMSA, Infinity, null, tkfParams
        );
        expect(isValidHistory(h_result, {logWarnings: true})).toBe(true);
        expect(Number.isFinite(logProb)).toBe(true);
        expect(h_result.tree.size).toBe(H_abcdefgmxyz.tree.size);
    });

    // Test logSplitAndAlignProb for the SplitAndAlign example
    // Verify the midpoint and alignment probability components separately
    it('computes correct log probability for SplitAndAlign', async () => {
        const rng = mockRNG();
        const guideMSA = BuildMSA(H_abcdefgmxyz);
        const [phi_lm, phi_mn, phi_mx, h_result, logProb] = await SplitAndAlign(
            rng, f, m, e, x, H_abcdefg, H_xyz, SMDMME_path, 0.99, 1.0, guideMSA, Infinity, null, tkfParams
        );
        // Verify the midpoint probability component matches
        const logMidProb = logSampledMidpointPathProb(f, m, e, h_result, SMDMME_path, phi_lm, phi_mn, tkfParams);
        // Agreement with the closed-form `expectedSampleMidpointLogProb` is ~5
        // digits — the analytical-vs-numerical gap in the TriadHMM transition-
        // matrix construction (same limit as lines 487/503).  This is NOT a
        // sampler/scorer mismatch: logSampledMidpointPathProb matches
        // SampleMidpoint's own logProb to 12 dp on the same draw (see "computes
        // correct log probability for sampled midpoint" above).  Tightened from
        // the original 3 dp to 5 dp, consistent with the other analytic checks.
        expect(logMidProb).toBeCloseTo(expectedSampleMidpointLogProb, 5);
        // Verify the alignment probability component
        const a_mx = h_result.pairwise.get(m, x)!;
        const logAlignProb = await logAlignNodesProb(m, x, h_result, phi_mx, a_mx, Infinity, null, tkfParams);
        expect(Number.isFinite(logAlignProb)).toBe(true);
        expect(logAlignProb).toBeLessThanOrEqual(0);
        // Combined probability should be finite and negative
        const computedLogProb = logMidProb + logAlignProb;
        expect(Number.isFinite(computedLogProb)).toBe(true);
        expect(computedLogProb).toBeLessThan(0);
    });

    // Test makeTKFLogLikelihood computes finite, negative log-likelihood
    it('computes finite log-likelihood for mock history', async () => {
        const logLikelihood = await makeTKFLogLikelihood(tkfParams);
        const ll = await logLikelihood(H_abcdefgmxyz);
        expect(Number.isFinite(ll)).toBe(true);
        expect(ll).toBeLessThan(0);
        // Also test on the simpler history
        const ll2 = await logLikelihood(H_abcdefg);
        expect(Number.isFinite(ll2)).toBe(true);
        expect(ll2).toBeLessThan(0);
    });

    // Test AlignSubtree on H_abcdefgmxyz
    // Subtree {g,f,m,x,y,z} has branches g-f,f-m,m-x,x-y,x-z
    // Subtree leaves (degree 1, not root) are y and z
    it('performs AlignSubtree on subtree {g,f,m,x,y,z}', async () => {
        const rng = mockRNG();
        const g = H_abcdefgmxyz.nodeName.nameToNode.get('g')!;
        const y = H_abcdefgmxyz.nodeName.nameToNode.get('y')!;
        const z = H_abcdefgmxyz.nodeName.nameToNode.get('z')!;
        const nodesToRealign = new Set([g, f, m, x, y, z]);
        const orderedLeaves = [y, z];
        const [h_result, logHastingsRatio] = await AlignSubtree(
            rng, nodesToRealign, g, orderedLeaves, H_abcdefgmxyz, Infinity, tkfParams
        );
        expect(isValidHistory(h_result, {logWarnings: true})).toBe(true);
        expect(Number.isFinite(logHastingsRatio)).toBe(true);
        // Tree topology should be preserved
        expect(h_result.tree.size).toBe(H_abcdefgmxyz.tree.size);
    });

    // Test PruneGraft where ((d,c)e)m is pruned and regrafted onto m-x
    it('performs PruneGraft: prune (d,c)e from m, regraft onto m-x', async () => {
        const rng = mockRNG();
        const d = H_abcdefgmxyz.nodeName.nameToNode.get('d')!;
        const c = H_abcdefgmxyz.nodeName.nameToNode.get('c')!;
        // ((x,k)j)i = ((d,c)e)m, so i=m, j=e, x=d (the pruned node)
        // attachment branch l-n = m-x, l_lm=0.6, l_mx=0.3
        const { h_prime, logHastingsRatio } = await PruneGraft(
            rng, m, e, d, m, x, H_abcdefgmxyz, 0.6, 0.3, tkfParams
        );
        expect(isValidHistory(h_prime, {logWarnings: true})).toBe(true);
        expect(Number.isFinite(logHastingsRatio)).toBe(true);
    });

    // Test PruneGraftAlign where ((z,y)x)m is pruned and regrafted onto f-b
    it('performs PruneGraftAlign: prune (z,y)x from m, regraft onto f-b', async () => {
        const rng = mockRNG();
        const b = H_abcdefgmxyz.nodeName.nameToNode.get('b')!;
        const y = H_abcdefgmxyz.nodeName.nameToNode.get('y')!;
        const z = H_abcdefgmxyz.nodeName.nameToNode.get('z')!;
        // ((x,k)j)i = ((z,y)x)m, so i=m, j=x, x=z (the pruned node)
        // attachment branch l-n = f-b, l_lm=0.9, l_mx=0.3
        const { h_prime, logHastingsRatio } = await PruneGraftAlign(
            rng, m, x, z, f, b, H_abcdefgmxyz, 0.9, 0.3, Infinity, tkfParams
        );
        expect(isValidHistory(h_prime, {logWarnings: true})).toBe(true);
        expect(Number.isFinite(logHastingsRatio)).toBe(true);
    });
});

