import { History, parseTreeAndMSA } from '../history';
import { Alphabet } from '../sequence';
import { BranchKey, Node } from '../tree';
import { SampleSubtree } from '../mcmc';
import { RandomNumberGenerator } from '../mathutil';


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

// To test whether two History's are equal, first convert to CIGAR trees then JSON.stringify and compare the strings.

// Also use a simple TKF92 model with low indel rates and a Jukes-Cantor DNA substitution model with a low substitution rate.

// Alignment tests should use no envelope constraints, and a deterministic RNG.


// Test SamplePaths on branch e-f yields the state path S->M->I->M->M->E

// Test logSampledPathsProb for the SamplePaths example yields the same log-probability as returned by SamplePaths

// Test SampleMidpoint (inserting midpoint m into branch f-e of H_abcdefg) produces H_abcdefgm
// with state paths S->M->I->M->M->E (f-m) and S->M->M->M->E (m-e) and log-probability close to 0.0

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


// The following test specifications are TODOs:

// Test PruneGraft

// Test PruneGraftAlign
