/**
 * Tests for the maximum-clade-credibility post-processor (`ts/postproc/mcc.ts`).
 *
 * Strategy: build a tiny synthetic posterior of three 4-leaf trees with
 * different topologies, with known clade frequencies, and verify the MCC
 * algorithm picks the right tree and emits per-clade `[&prob=…]`
 * annotations.
 */
import { describe, it, expect } from '@jest/globals';
import { parseNewick } from '../tree';
import { maximumCladeCredibility, mccToNewick, PosteriorTree } from '../postproc/mcc';

function fromNewick(newick: string): PosteriorTree {
    const { tree, branchLengths, nodeNames } = parseNewick(newick);
    const nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, idx) => nodeToName.set(idx, nm));
    return { tree, branchLengths, nodeNames: nodeToName };
}

describe('maximumCladeCredibility', () => {
    it('picks the tree whose clades have the highest joint posterior support', async () => {
        // 4 leaves: A, B, C, D.  Two competing topologies:
        //   T1 = ((A,B),(C,D))     — appears 7×
        //   T2 = ((A,C),(B,D))     — appears 2×
        //   T3 = ((A,D),(B,C))     — appears 1×
        const samples: PosteriorTree[] = [];
        for (let i = 0; i < 7; i++) samples.push(fromNewick('((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);'));
        for (let i = 0; i < 2; i++) samples.push(fromNewick('((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);'));
        for (let i = 0; i < 1; i++) samples.push(fromNewick('((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);'));
        const mcc = maximumCladeCredibility(samples);
        // Should pick one of the 7 instances of T1
        expect(mcc.sampleIndex).toBeLessThan(7);
        // Clade {A,B} has posterior 7/10 = 0.7; clade {C,D} also 7/10 = 0.7
        const ab = mcc.cladeProbs.get('A|B');
        const cd = mcc.cladeProbs.get('C|D');
        // bipartitions canonicalises to the smaller side — both have size 2 so we
        // could see either "A|B" or "C|D" as keys.  Just check that some clade
        // probability of 0.7 exists.
        const probs = Array.from(mcc.cladeProbs.values()).sort((a, b) => b - a);
        expect(probs[0]).toBeCloseTo(0.7, 6);
    });

    it('mccToNewick emits [&prob=…] annotations on internal nodes', async () => {
        const samples: PosteriorTree[] = [];
        for (let i = 0; i < 10; i++) samples.push(fromNewick('((A:0.1,B:0.1)c1:0.05,(C:0.1,D:0.1)c2:0.05)root;'));
        const mcc = maximumCladeCredibility(samples);
        const newick = mccToNewick(mcc);
        // 100% support so the annotation should be exactly 1.0000
        expect(newick).toContain('[&prob=1.0000]');
    });

    it('handles a single-sample posterior degenerately (every clade is at 100%)', async () => {
        const samples = [fromNewick('((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);')];
        const mcc = maximumCladeCredibility(samples);
        expect(mcc.sampleIndex).toBe(0);
        for (const p of mcc.cladeProbs.values()) expect(p).toBe(1);
    });

    it('throws on empty input', async () => {
        expect(() => maximumCladeCredibility([])).toThrow();
    });
});
