/**
 * Warm-start pipeline with a USER-SUPPLIED tree: leaf nodes must be resolved by NAME.
 *
 * Regression for issue #38.  `parseNewick` assigns node ids in parse/COMPLETION order, so an
 * internal node that closes before the last leaf is read takes a low id — in `((a,b)x,(c,d)y)z`
 * the internal `x` is node 2 while the leaf `c` is node 3.  The pipeline assumed leaves were
 * ids `0..nSeqs-1` and stored sequence `si` at node `si`, so `c`'s residues landed on the
 * INTERNAL node `x`, `d`'s landed on `c`, and `d` was left with no observations — with exit 0
 * and no warning.
 */
import { describe, it, expect } from '@jest/globals';
import { initialAlignmentPipeline } from '../fsa/pipeline';
import { parseNewick, degree } from '../tree';
import { Real } from '../mathutil';

/** Unit-rate F81 generator as a plain Real[][] (the shape `FSAModelParams.Qsub` takes). */
function buildF81Q(pi: Real[]): Real[][] {
    const A = pi.length;
    const Q = Array.from({ length: A }, () => Array<Real>(A).fill(0));
    let totalRate = 0;
    for (let a = 0; a < A; a++) {
        let rowSum = 0;
        for (let b = 0; b < A; b++) { if (a !== b) { Q[a][b] = pi[b]; rowSum += pi[b]; } }
        Q[a][a] = -rowSum;
        totalRate += pi[a] * rowSum;
    }
    if (totalRate > 0) for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) Q[a][b] /= totalRate;
    return Q;
}
const PI: Real[] = [0.25, 0.25, 0.25, 0.25];

/** Newick whose parse order interleaves an internal node between the leaves (the bug trigger). */
const NEWICK = '((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;';

/** 4 distinct DNA sequences, one per leaf, so a mis-assignment is unambiguous. */
const SEQS: Record<string, number[]> = {
    a: [0, 1, 2, 3, 0, 1],   // ACGTAC
    b: [0, 1, 2, 3, 0, 0],   // ACGTAA
    c: [0, 1, 2, 3, 2, 2],   // ACGTGG
    d: [0, 1, 2, 3, 3, 3],   // ACGTTT
    // Only used by the internal-node-name rejection test; the tree calls `x` an internal node.
    x: [0, 1, 2, 3, 1, 2],   // ACGTCG
};

function runPipeline(names: string[], newick: string = NEWICK) {
    const parsed = parseNewick(newick);
    const nodeToName = new Map<number, string>();
    const nameToNode = new Map<string, number>();
    parsed.nodeNames.forEach((n, i) => { nodeToName.set(i, n); nameToNode.set(n, i); });
    const Q = buildF81Q(PI);
    return initialAlignmentPipeline({
        sequences: names.map(n => SEQS[n]),
        names,
        params: { lambda: 0.01, mu: 0.011, r: 0.5, Qsub: Q, pi: PI },
        tree: { tree: parsed.tree, branchLength: parsed.branchLengths, nodeName: { nodeToName, nameToNode } },
    });
}

describe('initialAlignmentPipeline with a user-supplied tree (issue #38)', () => {
    it('attaches each sequence to the LEAF NODE OF THE SAME NAME', () => {
        const names = ['a', 'b', 'c', 'd'];
        const out = runPipeline(names);
        const { seqs, nodeName, tree } = out.history;
        for (const name of names) {
            const node = nodeName.nameToNode.get(name)!;
            expect(seqs.get(node)).toEqual(SEQS[name]);
        }
    });

    it('never stores an observed sequence on an internal node', () => {
        const out = runPipeline(['a', 'b', 'c', 'd']);
        for (const node of out.history.seqs.keys()) {
            expect(degree(node, out.history.tree)).toBe(1);
        }
    });

    it('gives every leaf its own observations (none left empty)', () => {
        const out = runPipeline(['a', 'b', 'c', 'd']);
        expect(out.history.seqs.size).toBe(4);
        for (const s of out.history.seqs.values()) expect(s.length).toBe(6);
    });

    it('is order-independent: shuffling the input rows keeps each name on its own leaf', () => {
        const out = runPipeline(['d', 'c', 'b', 'a']);
        for (const name of ['a', 'b', 'c', 'd']) {
            const node = out.history.nodeName.nameToNode.get(name)!;
            expect(out.history.seqs.get(node)).toEqual(SEQS[name]);
        }
    });

    it('rejects a tree missing a leaf for an input sequence', () => {
        expect(() => runPipeline(['a', 'b', 'c', 'd'], '((a:.1,b:.3)x:.2,c:.4)z;'))
            .toThrow(/missing leaves for input sequence\(s\): d/);
    });

    it('rejects a tree carrying a leaf with no input sequence', () => {
        expect(() => runPipeline(['a', 'b', 'c'], NEWICK))
            .toThrow(/leaves with no matching input sequence: d/);
    });

    it('rejects an input name that matches an INTERNAL node of the tree', () => {
        expect(() => runPipeline(['a', 'b', 'c', 'x'], NEWICK))
            .toThrow(/matches an INTERNAL node/);
    });
});
