/**
 * Parity test: `felsensteinMSALogLikelihood` (WASM) vs. the TS
 * per-column `ColumnLogProb` loop in `makeTKFLogLikelihood`.  The
 * two must agree at atol = 1e-9 on every History we throw at them.
 *
 * Skips cleanly when the WASM artifact is missing.
 */
import * as fs from 'fs';
import * as path from 'path';

import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet } from '../../sequence';
import { History, BuildMSA } from '../../history';
import { precomputeFelsensteinParams } from '../../felsenstein';
import { Tree, BranchLengthMap, makeBranchKey, Node } from '../../tree';
import { NodeNameMap, MSAColumn } from '../../msa';
import { PairwiseAlignmentMap, PairwiseAlignment } from '../../pairalign';

const WASM_PKG = path.resolve(__dirname, '../../../rust/pkg/evolmoves.js');
const WASM_AVAILABLE = fs.existsSync(WASM_PKG);
const maybeDescribe = WASM_AVAILABLE ? describe : describe.skip;

maybeDescribe('Felsenstein WASM parity', () => {
    let felsensteinMSALogLikelihood: any;
    let setForceTsFallback: (v: boolean) => void;

    beforeAll(async () => {
        const mod = await import('../felsenstein-wasm');
        felsensteinMSALogLikelihood = mod.felsensteinMSALogLikelihood;
        setForceTsFallback = mod.setForceTsFallback;
    });

    function makeFixture(): { history: History; rateMatrix: DenseRateMatrix; root: Node } {
        // 4-leaf rooted JC tree: leaves 0..3, internals 4 (= MRCA(0,1)),
        // 5 (= MRCA(2,3)), 6 (= root).
        const dna: Alphabet = ['A', 'C', 'G', 'T'];
        const mapping = createDummyAlphabetMapping(dna);
        const sub = new DenseRateMatrix(mapping);
        for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
                if (i !== j) sub.setRate(i, j, 1.0 / 3.0);
        sub.setNegativeDiagonal();

        const tree: Tree = new Set();
        tree.add(makeBranchKey(0, 4));
        tree.add(makeBranchKey(1, 4));
        tree.add(makeBranchKey(2, 5));
        tree.add(makeBranchKey(3, 5));
        tree.add(makeBranchKey(4, 6));
        tree.add(makeBranchKey(5, 6));
        const branchLength: BranchLengthMap = new Map();
        for (const b of tree) branchLength.set(b, 0.3);

        // Simple aligned-everything MSA: 5 columns, each column has all
        // 4 leaves + 2 internal + root present.  Per-leaf sequences are
        // fixed.
        const seqs = new Map<Node, number[]>();
        seqs.set(0, [0, 1, 2, 3, 0]);
        seqs.set(1, [0, 1, 2, 3, 1]);
        seqs.set(2, [0, 1, 2, 3, 2]);
        seqs.set(3, [0, 1, 2, 3, 3]);
        const seqLen = new Map<Node, number>();
        for (let n = 0; n <= 6; n++) seqLen.set(n, 5);

        const nodeName: NodeNameMap = {
            nodeToName: new Map([[0, 'a'], [1, 'b'], [2, 'c'], [3, 'd'], [4, 'e'], [5, 'f'], [6, 'g']]),
            nameToNode: new Map([['a', 0], ['b', 1], ['c', 2], ['d', 3], ['e', 4], ['f', 5], ['g', 6]]),
        };
        // Per-branch alignment: all 5 columns matched 1:1 between parent and child
        const pairwise = new PairwiseAlignmentMap();
        for (const b of tree) {
            const [u, v] = (() => {
                // parse: lo, hi from packed key
                const lo = Math.floor(b / Math.pow(2, 26));
                const hi = b - lo * Math.pow(2, 26);
                return [lo, hi];
            })();
            const pa = new PairwiseAlignment(
                [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
                5,
                5,
            );
            pairwise.set(u, v, pa);
        }

        const history: History = { tree, branchLength, seqs, seqLen, pairwise, nodeName };
        return { history, rateMatrix: sub, root: 6 };
    }

    test('WASM batch matches TS per-column loop', async () => {
        const { history, rateMatrix, root } = makeFixture();
        const fels = precomputeFelsensteinParams(rateMatrix, history.branchLength, history.tree, root);
        const msa: MSAColumn[] = BuildMSA(history);

        setForceTsFallback(true);
        const tsResult = felsensteinMSALogLikelihood(history, rateMatrix, root, msa, fels);
        setForceTsFallback(false);
        const wasmResult = felsensteinMSALogLikelihood(history, rateMatrix, root, msa, fels);
        expect(Math.abs(wasmResult - tsResult)).toBeLessThan(1e-9);
    });

    test('WASM matches TS on parseTreeAndMSA-built history (checkpoint fixture)', async () => {
        const { parseTreeAndMSA } = await import('../../history');
        const dna: Alphabet = ['A', 'C', 'G', 'T'];
        const { history: h } = parseTreeAndMSA(
            '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
            new Map([
                ['a', 'AC-'],
                ['b', 'AC-'],
                ['c', '-AC'],
                ['d', '-AC'],
                ['e', '**-'],
                ['f', '-**'],
                ['g', '***'],
            ]),
            dna,
        );
        const sub = new DenseRateMatrix(createDummyAlphabetMapping(dna));
        for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
                if (i !== j) sub.setRate(i, j, 0.1);
        sub.setNegativeDiagonal();
        const root = Math.max(...Array.from(h.tree).map((b) => {
            const lo = Math.floor(b / Math.pow(2, 26));
            const hi = b - lo * Math.pow(2, 26);
            return Math.max(lo, hi);
        }));
        const fels = (await import('../../felsenstein')).precomputeFelsensteinParams(
            sub, h.branchLength, h.tree, root,
        );
        const msa = (await import('../../history')).BuildMSA(h);
        setForceTsFallback(true);
        const tsResult = felsensteinMSALogLikelihood(h, sub, root, msa, fels);
        setForceTsFallback(false);
        const wasmResult = felsensteinMSALogLikelihood(h, sub, root, msa, fels);
        console.log(`checkpoint-style fixture: TS = ${tsResult}, WASM = ${wasmResult}, diff = ${wasmResult - tsResult}, root = ${root}, n_cols = ${msa.length}`);
        for (let i = 0; i < msa.length; i++) {
            console.log(`  col ${i}: nodes = ${Array.from(msa[i].keys()).join(',')}`);
        }
        expect(Math.abs(wasmResult - tsResult)).toBeLessThan(1e-9);
    });

    /** Run a short MCMC chain to mutate the history, then check that
     *  makeTKFLogLikelihood matches between TS and WASM on the mutated
     *  history. */
    test('WASM matches TS after MCMC mutation', async () => {
        const { history: h0, rateMatrix, root } = makeFixture();
        // Apply a few iterations of AlignSubtree-only MCMC to mutate the alignment.
        const { runMCMC } = await import('../../mcmc-runner');
        const result = await runMCMC(h0, {
            seed: 42,
            numIterations: 15,
            params: { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.105, r: 0.5 } },
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6,
            bandWidth: 20,
            thinning: 100,
            logScaleBound: 0.5,
        });
        const h = result.finalHistory;
        const fels = (await import('../../felsenstein')).precomputeFelsensteinParams(
            rateMatrix, h.branchLength, h.tree, root,
        );
        const msa = (await import('../../history')).BuildMSA(h);

        setForceTsFallback(true);
        const tsResult = felsensteinMSALogLikelihood(h, rateMatrix, root, msa, fels);
        setForceTsFallback(false);
        const wasmResult = felsensteinMSALogLikelihood(h, rateMatrix, root, msa, fels);
        console.log(`After-MCMC: TS = ${tsResult}, WASM = ${wasmResult}, diff = ${wasmResult - tsResult}, n_cols = ${msa.length}`);
        // Diagnostic: per-column dump
        const ColumnLogProb = (await import('../../felsenstein')).ColumnLogProb;
        const ColumnResidues = (await import('../../msa')).ColumnResidues;
        for (let i = 0; i < Math.min(msa.length, 8); i++) {
            const ts = ColumnLogProb(ColumnResidues(msa[i], h.seqs), msa[i], h.tree, fels, root);
            console.log(`  col ${i} TS = ${ts}, nodes = ${Array.from(msa[i].keys()).join(',')}`);
        }
        expect(Math.abs(wasmResult - tsResult)).toBeLessThan(1e-9);
    });
});
