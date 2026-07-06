/**
 * Canonical, bit-exact ChainState digest (H(state)) for the crowdsourcing ledger.
 */
import { makeBranchKey, type BranchLengthMap } from '../tree';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import type { History } from '../history';
import type { NodeSeqMap, SeqLenMap, Alphabet } from '../sequence';
import type { NodeNameMap } from '../msa';
import { chainStateFromHistory, type ChainState, type StateSlot } from '../priors';
import { hashChainState, f64hex, canonicalStateString, rngStateId } from '../ledger/state-digest';

const ALPHABET: Alphabet = ['A', 'B', 'C', 'X'];

function mkHistory(bl: [number, number] = [0.1, 0.2], seq0: number[] = [0, 1, 2]): History {
    const tree = new Set([makeBranchKey(0, 1), makeBranchKey(1, 2)]);
    const branchLength: BranchLengthMap = new Map([[makeBranchKey(0, 1), bl[0]], [makeBranchKey(1, 2), bl[1]]]);
    const seqLen: SeqLenMap = new Map([[0, seq0.length], [1, 4], [2, 3]]);
    const pairwise = new PairwiseAlignmentMap();
    pairwise.set(0, 1, new PairwiseAlignment([[0, 0], [1, 1], [2, 3]], 3, 4));
    pairwise.set(1, 2, new PairwiseAlignment([[0, 0], [1, 1], [3, 2]], 4, 3));
    const seqs: NodeSeqMap = new Map([[0, seq0], [1, [0, 1, 3, 2]], [2, [0, 1, 2]]]);
    const nodeName: NodeNameMap = {
        nodeToName: new Map([[0, 'root'], [1, 'internal'], [2, 'leaf']]),
        nameToNode: new Map([['root', 0], ['internal', 1], ['leaf', 2]]),
    };
    return { tree, branchLength, seqLen, pairwise, seqs, nodeName };
}

/** the next-larger double after x (1 ULP up). */
function nextUlp(x: number): number {
    const b = new DataView(new ArrayBuffer(8));
    b.setFloat64(0, x);
    b.setBigUint64(0, b.getBigUint64(0) + 1n);
    return b.getFloat64(0);
}

describe('f64hex — bit-exact double encoding', () => {
    it('distinguishes distinct doubles incl. 1 ULP, ±0, NaN', () => {
        expect(f64hex(0.1)).toBe(f64hex(0.1));
        expect(f64hex(0.1)).not.toBe(f64hex(0.2));
        expect(f64hex(0.2)).not.toBe(f64hex(nextUlp(0.2)));   // 1 ULP apart ⇒ distinct
        expect(f64hex(0)).not.toBe(f64hex(-0));
        expect(f64hex(NaN)).not.toBe(f64hex(1));
        expect(f64hex(0.1)).toHaveLength(16);
    });
});

describe('canonicalStateString — canonical + bit-exact', () => {
    it('is object-key-order invariant but array-order sensitive', () => {
        const a: Record<string, number> = {}; a.x = 1; a.y = 2;
        const b: Record<string, number> = {}; b.y = 2; b.x = 1;
        expect(canonicalStateString(a)).toBe(canonicalStateString(b));         // key order irrelevant
        expect(canonicalStateString([1, 2])).not.toBe(canonicalStateString([2, 1]));  // array order matters
    });
    it('encodes numbers bit-exactly (embeds the f64 hex)', () => {
        expect(canonicalStateString({ v: 0.1 })).toContain(f64hex(0.1));
        expect(canonicalStateString(0.2)).not.toBe(canonicalStateString(nextUlp(0.2)));
    });
});

describe('hashChainState — H(state)', () => {
    it('is stable for equal states and depends on the alphabet only via encoding', () => {
        const s1 = chainStateFromHistory(mkHistory());
        const s2 = chainStateFromHistory(mkHistory());   // freshly built, equal value
        expect(hashChainState(s1, ALPHABET)).toBe(hashChainState(s1, ALPHABET));
        expect(hashChainState(s1, ALPHABET)).toBe(hashChainState(s2, ALPHABET));
        expect(hashChainState(s1, ALPHABET)).toHaveLength(64);
    });

    it('changes on ANY state difference — incl. a 1-ULP branch length (bit-exact end-to-end)', () => {
        const base = hashChainState(chainStateFromHistory(mkHistory([0.1, 0.2])), ALPHABET);
        expect(hashChainState(chainStateFromHistory(mkHistory([0.1, 0.3])), ALPHABET)).not.toBe(base);            // branch length
        expect(hashChainState(chainStateFromHistory(mkHistory([0.1, nextUlp(0.2)])), ALPHABET)).not.toBe(base);  // 1 ULP!
        expect(hashChainState(chainStateFromHistory(mkHistory([0.1, 0.2], [0, 1, 3])), ALPHABET)).not.toBe(base); // a residue
    });

    it('includes the extra map, canonically (slot-order invariant, value sensitive)', () => {
        const h = mkHistory();
        const noExtra = hashChainState(chainStateFromHistory(h), ALPHABET);
        const slotA: StateSlot = { kind: 'RealArray', value: [0.5, 0.25] };
        const slotB: StateSlot = { kind: 'RealArray', value: [9] };
        const withAB: ChainState = { history: h, extra: new Map([['a', slotA], ['b', slotB]]) };
        const withBA: ChainState = { history: h, extra: new Map([['b', slotB], ['a', slotA]]) };  // reverse insertion order
        expect(hashChainState(withAB, ALPHABET)).not.toBe(noExtra);                     // extra is included
        expect(hashChainState(withAB, ALPHABET)).toBe(hashChainState(withBA, ALPHABET)); // slot order irrelevant
        const withADiff: ChainState = { history: h, extra: new Map([['a', { kind: 'RealArray', value: [0.5, 0.2500001] }], ['b', slotB]]) };
        expect(hashChainState(withADiff, ALPHABET)).not.toBe(hashChainState(withAB, ALPHABET));  // value sensitive
    });
});

describe('rngStateId', () => {
    it('is a canonical seed:callCount id', () => {
        expect(rngStateId(42, 100)).toBe('42:100');
        expect(rngStateId(42, 100)).not.toBe(rngStateId(42, 101));
    });
});
