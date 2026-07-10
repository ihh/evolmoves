/**
 * Axis-A move-type MSA embedding — the composite end-to-end (`ts/nn/movetype/msa-embedding.ts`): the
 * canonical PSWM-rows tensor → the burn `input_embed → BidirectionalMamba → mean-pool` forward (selectssm
 * via rust-mamba wasm).  Gates:
 *   (1) SHAPE/FINITE — a `dModel`-vector, all finite, not all-zero.
 *   (2) DETERMINISM — two calls (same history+seed) are bit-identical (seeded init + deterministic
 *       ndarray→wasm forward).  This is the property the bit-identical ledger needs.
 *   (3) CANONICALITY — the embedding is bit-identical under insertion-reorder AND a clade-swap relabel.
 *       It should be, and strongly: the input tensor is already bit-canonical (max|Δ|=0), and the forward
 *       is deterministic, so the embedding inherits it — the SOLE DB gate for the (later) policy.
 *
 * Requires the wasm build (`npm run build:wasm:mamba`); skips (loud) if the pkg is absent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA, History } from '../history';
import { Tree, BranchKey, Node } from '../tree';
import { moveTypeMsaEmbedding, moveTypeClassLogits } from '../nn/movetype/msa-embedding';

const PKG = path.join(__dirname, '..', '..', 'rust-mamba', 'pkg', 'evolmoves_mamba.js');
const dna: Alphabet = ['A', 'C', 'G', 'T'];
const ROWS = new Map<string, string>([
    ['A', 'ACGTAC'], ['B', 'AC-TAC'], ['C', 'AGGT-C'], ['D', 'ACGTAG'],
    ['E', '******'], ['F', '******'], ['G', '******'],
]);
const D_MODEL = 32;
const SEED = 12345;

function dnaQ(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return Q;
}

function reorderInsertion(h: History): History {
    const tree: Tree = new Set<BranchKey>();
    const branchLength = new Map<BranchKey, number>();
    const seqLen = new Map<Node, number>();
    for (const bk of [...h.tree].reverse()) { tree.add(bk); branchLength.set(bk, h.branchLength.get(bk)!); }
    for (const [n, L] of [...h.seqLen.entries()].reverse()) seqLen.set(n, L);
    return { ...h, tree, branchLength, seqLen };
}

function bitIdentical(a: Float32Array, b: Float32Array): void {
    expect(a.length).toBe(b.length);
    for (let i = 0; i < a.length; i++) expect(Object.is(a[i], b[i])).toBe(true);
}

const maybe = fs.existsSync(PKG) ? describe : describe.skip;
if (!fs.existsSync(PKG)) {
    // eslint-disable-next-line no-console
    console.warn('[nn-movetype-msa-embedding] SKIP — build the wasm: npm run build:wasm:mamba');
}

maybe('nn/movetype — MSA embedding composite (input-assembly → burn Mamba → pool)', () => {
    const Q = dnaQ();

    it('(1) returns a finite, non-degenerate dModel-vector', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const e = moveTypeMsaEmbedding(h, Q, { dModel: D_MODEL, seed: SEED });
        expect(e.length).toBe(D_MODEL);
        expect([...e].every(Number.isFinite)).toBe(true);
        expect([...e].some(x => x !== 0)).toBe(true);
    });

    it('(2) is bit-identical across two calls (deterministic seeded forward)', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        bitIdentical(
            moveTypeMsaEmbedding(h, Q, { dModel: D_MODEL, seed: SEED }),
            moveTypeMsaEmbedding(h, Q, { dModel: D_MODEL, seed: SEED }),
        );
    });

    it('(3) is bit-identical under insertion-reorder and a clade-swap relabel (canonical)', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const hSwap = parseTreeAndMSA('((C:0.4,D:0.35)F:0.25,(A:0.3,B:0.5)E:0.2)G;', ROWS, dna).history;
        const base = moveTypeMsaEmbedding(h, Q, { dModel: D_MODEL, seed: SEED });
        bitIdentical(moveTypeMsaEmbedding(reorderInsertion(h), Q, { dModel: D_MODEL, seed: SEED }), base);
        bitIdentical(moveTypeMsaEmbedding(hSwap, Q, { dModel: D_MODEL, seed: SEED }), base);
    });

    // T1: the full composite → per-MoveClass logits g_θ (readout MLP + class head on top of the embedding).
    const HID = 8, NC = 3;
    const lg = (hh: History) => moveTypeClassLogits(hh, Q, { dModel: D_MODEL, hidden: HID, nClasses: NC, seed: SEED });

    it('(4) composite logits: nClasses-vector, finite, deterministic + canonical', () => {
        const h = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', ROWS, dna).history;
        const hSwap = parseTreeAndMSA('((C:0.4,D:0.35)F:0.25,(A:0.3,B:0.5)E:0.2)G;', ROWS, dna).history;
        const base = lg(h);
        expect(base.length).toBe(NC);
        expect([...base].every(Number.isFinite)).toBe(true);
        bitIdentical(lg(h), base);                       // deterministic
        bitIdentical(lg(reorderInsertion(h)), base);     // canonical (reorder)
        bitIdentical(lg(hSwap), base);                   // canonical (relabel)
    });
});
