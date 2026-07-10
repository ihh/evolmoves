/**
 * Training T5 — the selectssm-Mamba composite deployed as a live move-type policy.  Smoke: a short MCMC chain
 * with `moveTypePolicy = makeCompositeClassHead(...)` runs end-to-end (the runner memoises the Mamba forward
 * per state, composes the `Δsel` acceptance correction, and produces samples) with no throw.
 *
 * DB-correctness is NOT re-tested here — it's inherited from the existing policy machinery (`Δsel` is composed
 * identically regardless of the `g_θ` source; target-law-gated by `_stat_db_movetype_selection`).  This only
 * confirms the composite head plugs into that machinery.
 *
 * Requires the wasm build (`npm run build:wasm:mamba`); skips (loud) if absent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import type { MoveClass } from '../moves/move-descriptor';
import { makeCompositeClassHead } from '../nn/movetype/composite-head';
import { mambaCompositeInitFlat, CompositeDims } from '../wasm/mamba-wasm';
import { defaultMoveTypeBlockConfig } from '../nn/movetype/msa-embedding';

const PKG = path.join(__dirname, '..', '..', 'rust-mamba', 'pkg', 'evolmoves_mamba.js');
const dna: Alphabet = ['A', 'C', 'G', 'T'];
const CLASS_ORDER: MoveClass[] = ['alignment', 'topology', 'branchLength'];

function dnaQ(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return Q;
}

const maybe = fs.existsSync(PKG) ? describe : describe.skip;
if (!fs.existsSync(PKG)) {
    // eslint-disable-next-line no-console
    console.warn('[nn-movetype-composite-head] SKIP — build the wasm: npm run build:wasm:mamba');
}

maybe('nn/movetype — composite class head deployed as a policy (T5)', () => {
    it('a short chain with the composite move-type policy runs and produces samples', async () => {
        const Q = dnaQ();
        const rows = new Map([
            ['A', 'ACGTAC'], ['B', 'AC-TAC'], ['C', 'AGGT-C'], ['D', 'ACGTAG'],
            ['E', '******'], ['F', '******'], ['G', '******'],
        ]);
        const h0 = parseTreeAndMSA('((A:0.3,B:0.5)E:0.2,(C:0.4,D:0.35)F:0.25)G;', rows, dna).history;

        const dims: CompositeDims = { featDim: Q.getSize() + 1, dModel: 16, hidden: 8, nClasses: CLASS_ORDER.length };
        const flat = mambaCompositeInitFlat(dims, defaultMoveTypeBlockConfig(), 3);
        const policy = makeCompositeClassHead({ flat, dims, sub: Q, classOrder: CLASS_ORDER });

        const result = await runMCMC(h0, {
            seed: 909090,
            numIterations: 120,
            params: { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.4 } },
            moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
            moveTypePolicy: policy,
            subtreeExpansionProb: 0.6,
            bandWidth: Infinity,
            priorTerms: [exponentialBranchLengthPrior(1)],
            recordSampledHistories: true,
        });
        expect(result.trace.sampledHistories.length).toBeGreaterThan(0);
        // the policy actually engaged: some moves proposed across classes.
        const proposed = Object.values(result.acceptanceCounts).reduce((s, c) => s + (c?.proposed ?? 0), 0);
        expect(proposed).toBeGreaterThan(100);
    }, 60000);
});
