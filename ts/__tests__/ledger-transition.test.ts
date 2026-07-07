/**
 * buildBlock — assemble + sign a chain-linked ledger block from an actual MCMC transition.
 */
import { makeBranchKey, type BranchLengthMap } from '../tree';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import type { History } from '../history';
import type { NodeSeqMap, SeqLenMap, Alphabet } from '../sequence';
import type { NodeNameMap } from '../msa';
import { chainStateFromHistory } from '../priors';
import { generateIdentity } from '../ledger/identity';
import { verifyBlock, linksTo } from '../ledger/block';
import { buildBlock, manifestDigest, type BlockMeta } from '../ledger/transition';

const ALPHABET: Alphabet = ['A', 'B', 'C', 'X'];

function mkState(bl: [number, number]) {
    const tree = new Set([makeBranchKey(0, 1), makeBranchKey(1, 2)]);
    const branchLength: BranchLengthMap = new Map([[makeBranchKey(0, 1), bl[0]], [makeBranchKey(1, 2), bl[1]]]);
    const seqLen: SeqLenMap = new Map([[0, 3], [1, 4], [2, 3]]);
    const pairwise = new PairwiseAlignmentMap();
    pairwise.set(0, 1, new PairwiseAlignment([[0, 0], [1, 1], [2, 3]], 3, 4));
    pairwise.set(1, 2, new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], 4, 3));
    const seqs: NodeSeqMap = new Map([[0, [0, 1, 2]], [1, [0, 1, 3, 2]], [2, [0, 1, 2]]]);
    const nodeName: NodeNameMap = {
        nodeToName: new Map([[0, 'root'], [1, 'internal'], [2, 'leaf']]),
        nameToNode: new Map([['root', 0], ['internal', 1], ['leaf', 2]]),
    };
    return chainStateFromHistory({ tree, branchLength, seqLen, pairwise, seqs, nodeName } as History);
}

test('buildBlock signs a verifiable, chain-linked block from a transition', () => {
    const id = generateIdentity();
    const X0 = mkState([0.1, 0.2]), X1 = mkState([0.15, 0.25]), X2 = mkState([0.2, 0.3]);
    const meta = (height: number): BlockMeta =>
        ({ chainId: 'seed-7', height, manifestHash: manifestDigest({ model: 'lg' }), steps: 100, tier: 'gpu-f32' });
    const b0 = buildBlock(id, meta(0), { state: X0, rng: { seed: 7, callCount: 0 } }, { state: X1, rng: { seed: 7, callCount: 100 } }, ALPHABET);
    const b1 = buildBlock(id, meta(1), { state: X1, rng: { seed: 7, callCount: 100 } }, { state: X2, rng: { seed: 7, callCount: 200 } }, ALPHABET);

    expect(verifyBlock(b0)).toBe(true);
    expect(verifyBlock(b1)).toBe(true);
    expect(linksTo(b0, b1)).toBe(true);                    // b1.prev == b0.next == H(X1)
    expect(b0.nextStateHash).toBe(b1.prevStateHash);
    expect(b0.seedIn).toBe('7:0');
    expect(b0.seedOut).toBe('7:100');
    expect(b0.tier).toBe('gpu-f32');
    // a mismatched middle state would break the link
    const bBad = buildBlock(id, meta(1), { state: X2, rng: { seed: 7, callCount: 100 } }, { state: X0, rng: { seed: 7, callCount: 200 } }, ALPHABET);
    expect(linksTo(b0, bBad)).toBe(false);                 // bBad.prev == H(X2) != b0.next == H(X1)
});

test('manifestDigest is stable, key-order invariant, and sensitive', () => {
    expect(manifestDigest({ a: 1, b: 2 })).toBe(manifestDigest({ b: 2, a: 1 }));
    expect(manifestDigest({ a: 1 })).not.toBe(manifestDigest({ a: 2 }));
    expect(manifestDigest({ a: 1 })).toHaveLength(64);
});
