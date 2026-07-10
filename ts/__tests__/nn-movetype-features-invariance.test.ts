/**
 * The SOLE correctness gate for the axis-A move-type STATE featurizer (`ts/nn/movetype/features.ts`, M-A1).
 *
 * `extractMoveTypeStateFeatures` must be a deterministic function of the CANONICAL history — invariant under
 * (a) the insertion/iteration ORDER of the tree Set + branchLength/seqLen Maps, and (b) a consistent leaf
 * relabelling — so `p(m|x)` is well-defined as a function of the STATE, not its node-id representation (the
 * chain can revisit the same physical state with relabelled nodes).  A non-canonical featurizer silently
 * breaks the move-type selection ratio, and flux DB is provably blind to it
 * ([[flux-db-blind-to-selection-potential]]) — so this bit-identity test (not a _stat_ gate) is the proof.
 *
 * We exercise: (a) REORDER — rebuild the same history with tree/branchLength/seqLen inserted in reverse order
 * (JS iteration order = insertion order), stressing the sorted-multiset sums; (b) RELABEL — re-parse the SAME
 * physical tree+alignment written with the two top clades SWAPPED, which re-assigns node ids (the parser
 * builds a consistent pairwise map + BuildMSA), stressing node-id independence.  Both must give a
 * BIT-IDENTICAL vector.
 */
import { Alphabet } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { Tree, BranchKey, Node } from '../tree';
import {
    extractMoveTypeStateFeatures, extractMoveTypeSeqEmbedding, extractMoveTypeFeatures,
    MOVETYPE_STATE_FEATURE_DIM, MOVETYPE_SEQ_EMBED_DIM,
} from '../nn/movetype/features';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const ROWS = new Map<string, string>([
    ['A', 'ACGTAC'], ['B', 'AC-TAC'], ['C', 'AGGT-C'], ['D', 'ACGTAG'],
    ['E', '******'], ['F', '******'], ['G', '******'],
]);

/** Rebuild a history with tree/branchLength/seqLen inserted in REVERSE order (contents identical, pairwise
 *  untouched ⇒ BuildMSA unaffected). */
function reorderInsertion(h: History): History {
    const tree: Tree = new Set<BranchKey>();
    const branchLength = new Map<BranchKey, number>();
    const seqLen = new Map<Node, number>();
    for (const bk of [...h.tree].reverse()) { tree.add(bk); branchLength.set(bk, h.branchLength.get(bk)!); }
    for (const [n, L] of [...h.seqLen.entries()].reverse()) seqLen.set(n, L);
    return { ...h, tree, branchLength, seqLen };
}

function expectBitIdentical(a: Float32Array, b: Float32Array): void {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < a.length; i++) expect(Object.is(a[i], b[i])).toBe(true);
}

describe('nn/movetype — state featurizer is a CANONICAL function of the history (invariance gate)', () => {
    it('is BIT-IDENTICAL under (a) tree/map insertion reorder and (b) a clade-swap relabel', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const hSwap = parseTreeAndMSA('((C:0.4,D:0.35)F:0.25,(A:0.3,B:0.5)E:0.2)G;', ROWS, dna).history;
        // Confirm hSwap IS a genuine relabel (different node-id → name assignment), not a re-parse no-op.
        const idsA = [...h.nodeName.nameToNode.entries()].map(([n, id]) => `${n}=${id}`).sort().join(',');
        const idsB = [...hSwap.nodeName.nameToNode.entries()].map(([n, id]) => `${n}=${id}`).sort().join(',');
        expect(idsA).not.toBe(idsB);

        // (1) the v2 state scalars (incl. the alignment-uncertainty features).
        const f = extractMoveTypeStateFeatures(h);
        expect(f.length).toBe(MOVETYPE_STATE_FEATURE_DIM);
        expect(f[1]).toBe(4);   // nLeaves — non-degenerate
        expectBitIdentical(extractMoveTypeStateFeatures(reorderInsertion(h)), f);
        expectBitIdentical(extractMoveTypeStateFeatures(hSwap), f);

        // (2) the compositional SSM sequence embedding (the dataset descriptor — the new canonical block).
        const e = extractMoveTypeSeqEmbedding(h, dna.length);
        expect(e.length).toBe(MOVETYPE_SEQ_EMBED_DIM);
        expect([...e].some(x => x !== 0)).toBe(true);   // non-degenerate embedding
        expectBitIdentical(extractMoveTypeSeqEmbedding(reorderInsertion(h), dna.length), e);
        expectBitIdentical(extractMoveTypeSeqEmbedding(hSwap, dna.length), e);

        // (3) the FULL feature vector (scalars ++ embedding).
        const full = extractMoveTypeFeatures(h, { alphabetSize: dna.length });
        expect(full.length).toBe(MOVETYPE_STATE_FEATURE_DIM + MOVETYPE_SEQ_EMBED_DIM);
        expectBitIdentical(extractMoveTypeFeatures(reorderInsertion(h), { alphabetSize: dna.length }), full);
        expectBitIdentical(extractMoveTypeFeatures(hSwap, { alphabetSize: dna.length }), full);
    });
});
