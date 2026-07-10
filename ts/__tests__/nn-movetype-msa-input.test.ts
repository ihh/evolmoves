/**
 * Axis-A move-type MSA-embedding INPUT-ASSEMBLY (`ts/nn/movetype/msa-embedding-input.ts`) — the TS half that
 * feeds the selectssm Mamba.  Two things:
 *   (1) SANITY — shape `(nodes, cols, sub.getSize()+1)`; a leaf present in a column has a ~one-hot posterior at
 *       its observed residue with gap=0; an absent node is the one-hot gap row `[0…0,1]`.
 *   (2) CANONICALITY — the assembled tensor must be a canonical function of the history (the sole DB gate; flux
 *       is blind to a selection-weight bug).  Unlike the exact scalar featurizer this is a Felsenstein DP, so we
 *       MEASURE the max |Δ| under (a) map/tree insertion REORDER and (b) a clade-swap RELABEL rather than
 *       assuming bit-identity, and report it.  A gross non-canonicality (wrong node→row mapping, non-invariant
 *       marginal) would show up as an O(1) deviation; DP float-order shows up as ~1e-7 or smaller.
 */
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA, History } from '../history';
import { Tree, BranchKey, Node } from '../tree';
import { assembleMoveTypeMambaInput } from '../nn/movetype/msa-embedding-input';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const ROWS = new Map<string, string>([
    ['A', 'ACGTAC'], ['B', 'AC-TAC'], ['C', 'AGGT-C'], ['D', 'ACGTAG'],
    ['E', '******'], ['F', '******'], ['G', '******'],
]);

/** A simple reversible DNA rate matrix (JC-like: equal off-diagonal rates, uniform π). */
function dnaQ(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return Q;
}

/** Rebuild a history with tree/branchLength/seqLen inserted in REVERSE order (pairwise untouched). */
function reorderInsertion(h: History): History {
    const tree: Tree = new Set<BranchKey>();
    const branchLength = new Map<BranchKey, number>();
    const seqLen = new Map<Node, number>();
    for (const bk of [...h.tree].reverse()) { tree.add(bk); branchLength.set(bk, h.branchLength.get(bk)!); }
    for (const [n, L] of [...h.seqLen.entries()].reverse()) seqLen.set(n, L);
    return { ...h, tree, branchLength, seqLen };
}

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
    expect(a.length).toBe(b.length);
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
    return m;
}

describe('nn/movetype — MSA-embedding input assembly', () => {
    const Q = dnaQ();
    const aug = Q.getSize();               // 4
    const featDim = aug + 1;               // 5

    it('(1) has shape (nodes,cols,featDim); leaf posterior ~one-hot at its residue; absent node = gap row', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const mi = assembleMoveTypeMambaInput(h, Q);
        expect(mi.featDim).toBe(featDim);
        expect(mi.cols).toBe(6);           // alignment length of ROWS
        expect(mi.nodes).toBe(7);          // 4 leaves + 3 internal
        expect(mi.data.length).toBe(mi.nodes * mi.cols * featDim);

        // Scan every (row,col) cell: it is EITHER a gap one-hot [0..0,1], OR a distribution over residues with
        // gap=0 summing to 1; and at least one leaf cell is ~one-hot (an observed residue).
        let sawOneHotResidue = false, sawGap = false;
        for (let r = 0; r < mi.nodes; r++) for (let c = 0; c < mi.cols; c++) {
            const base = (r * mi.cols + c) * featDim;
            const gap = mi.data[base + aug];
            let s = 0, mx = 0;
            for (let i = 0; i < aug; i++) { s += mi.data[base + i]; mx = Math.max(mx, mi.data[base + i]); }
            if (gap === 1) { sawGap = true; expect(s).toBeCloseTo(0, 6); }
            else { expect(gap).toBe(0); expect(s).toBeCloseTo(1, 5); if (mx > 0.999) sawOneHotResidue = true; }
        }
        expect(sawGap).toBe(true);            // B has a gap in column 3, C in column 5
        expect(sawOneHotResidue).toBe(true);  // observed leaves are ~one-hot
    });

    it('(2) is canonical: measure max |Δ| under insertion-reorder and a clade-swap relabel', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const hSwap = parseTreeAndMSA('((C:0.4,D:0.35)F:0.25,(A:0.3,B:0.5)E:0.2)G;', ROWS, dna).history;
        const base = assembleMoveTypeMambaInput(h, Q).data;
        const reorder = assembleMoveTypeMambaInput(reorderInsertion(h), Q).data;
        const relabel = assembleMoveTypeMambaInput(hSwap, Q).data;

        const dReorder = maxAbsDiff(base, reorder);
        const dRelabel = maxAbsDiff(base, relabel);
        // eslint-disable-next-line no-console
        console.log(`[msa-input canonicality] max|Δ| reorder=${dReorder.toExponential(2)} relabel=${dRelabel.toExponential(2)}`);
        // Loose gate: a gross non-canonicality (wrong row mapping / non-invariant marginal) would be O(1).
        // The measured number tells us whether it's bit-exact, DP-float (~1e-7), or something to fix.
        expect(dReorder).toBeLessThan(1e-4);
        expect(dRelabel).toBeLessThan(1e-4);
    });
});
