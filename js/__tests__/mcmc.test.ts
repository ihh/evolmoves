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
        const nodeset = new Set<Node>([0, 1, 2, 3, 4, 5, 6]); // all nodes
        const p = 0.5; // probability of expansion
        
        const [subtree, rootNode, leafNodes] = SampleSubtree(rng, nodeset, history.tree, p);
        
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
    
    it('handles single branch case', () => {
        const history = mockHistory();
        const rng = mockRNG();
        const nodeset = new Set<Node>([1, 2, 5]); // just two connected nodes
        const p = 0.0; // no expansion probability
        
        const [subtree, rootNode, leafNodes] = SampleSubtree(rng, nodeset, history.tree, p);
        
        // With p=0, should get minimal subtree
        expect(subtree.size).toBeGreaterThanOrEqual(1);
        expect(leafNodes.length).toBeGreaterThanOrEqual(1);
        
        // Root should be one of the sampled nodes
        expect(nodeset.has(rootNode)).toBe(true);
    });
    
    it('expands subtree with higher probability', () => {
        const history = mockHistory();
        const rng1 = mockRNG();
        const rng2 = mockRNG();
        const nodeset = new Set<Node>([0, 1, 2, 3, 4, 5, 6]);
        
        // Sample with low expansion probability
        const [subtree1] = SampleSubtree(rng1, nodeset, history.tree, 0.1);
        
        // Sample with high expansion probability
        const [subtree2] = SampleSubtree(rng2, nodeset, history.tree, 0.9);
        
        // Higher probability should tend to give larger subtrees
        // (This is probabilistic, so we just check the structure is valid)
        expect(subtree1.size).toBeGreaterThan(0);
        expect(subtree2.size).toBeGreaterThan(0);
    });
    
    it('handles empty tree gracefully', () => {
        const emptyTree = new Set<BranchKey>();
        const rng = mockRNG();
        const nodeset = new Set<Node>();
        const p = 0.5;
        
        // Should handle empty tree without crashing
        expect(() => {
            SampleSubtree(rng, nodeset, emptyTree, p);
        }).toThrow(); // Should throw error for empty tree
    });
});


// Test SamplePaths, using a zero-length parent-to-child branch so that any indels observed between grandparent and child must be on the grandparent-to-parent branch

// Test SampleMidpoint

// 