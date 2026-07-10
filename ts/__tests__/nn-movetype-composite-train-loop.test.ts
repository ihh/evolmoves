/**
 * Training T6 smoke — the composite ON-POLICY loop + ESS measurement compose and RUN end-to-end (short): the
 * deploy → logged-chain → windowed-MSD reward → REINFORCE ∂loss/∂logits → composite_grad_flat → Adam loop
 * produces finite gradient norms and a trained head, and `measureESS` returns finite per-iteration topology/
 * alignment/mixed trace-ESS (NO wall-clock).  The "does the trained composite raise ESS" result is the research
 * run (`ts/experiments/nn-movetype/composite-train-loop.ts`, bigger fixture + steps).
 *
 * Requires the wasm build (`npm run build:wasm:mamba`); skips (loud) if absent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA } from '../history';
import { exponentialBranchLengthPrior } from '../priors';
import type { MoveClass } from '../moves/move-descriptor';
import { CompositeDims } from '../wasm/mamba-wasm';
import { CompositeLoopConfig, trainCompositeOnPolicy, measureESS, deployComposite } from '../experiments/nn-movetype/composite-train-loop';

const PKG = path.join(__dirname, '..', '..', 'rust-mamba', 'pkg', 'evolmoves_mamba.js');
const dna: Alphabet = ['A', 'C', 'G', 'T'];
const CLASS_ORDER: MoveClass[] = ['alignment', 'topology', 'branchLength'];

function cfg(): CompositeLoopConfig {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    const rows = new Map([
        ['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'AGGTTC'], ['D', 'ACGAAC'],
        ['P', '******'], ['Q', '******'], ['R', '******'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, dna).history;
    const dims: CompositeDims = { featDim: Q.getSize() + 1, dModel: 16, hidden: 8, nClasses: CLASS_ORDER.length };
    return {
        h0, params: { sub: Q, indel: { lambda: 0.06, mu: 0.07, r: 0.4 } },
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)], dims, classOrder: CLASS_ORDER, iters: 120, lr: 0.02, seed: 4242,
    };
}

const maybe = fs.existsSync(PKG) ? describe : describe.skip;
if (!fs.existsSync(PKG)) {
    // eslint-disable-next-line no-console
    console.warn('[nn-movetype-composite-train-loop] SKIP — build the wasm: npm run build:wasm:mamba');
}

maybe('nn/movetype — composite on-policy loop + ESS smoke (T6)', () => {
    it('trains the composite over a couple on-policy steps and measures finite ESS', async () => {
        const c = cfg();
        const { flat, gradNorms } = await trainCompositeOnPolicy(c, 2);
        expect(gradNorms.length).toBe(2);
        expect(gradNorms.every(Number.isFinite)).toBe(true);
        expect(gradNorms.some(g => g > 0)).toBe(true);

        const ess = await measureESS(c, deployComposite(c, flat), 7, 300);
        for (const v of [ess.topo, ess.aln, ess.mixed]) expect(Number.isFinite(v)).toBe(true);
        expect(ess.n).toBeGreaterThan(100);
        // eslint-disable-next-line no-console
        console.log(`[composite-train-loop] gradNorms=${gradNorms.map(g => g.toExponential(1)).join(',')} ESS mixed=${ess.mixed.toFixed(1)}`);
    }, 180000);
});
