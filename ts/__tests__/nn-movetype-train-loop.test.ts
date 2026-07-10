/**
 * M-A3(c) smoke: the on-policy training loop + the ESS-based measurement RUN end-to-end (short).  Verifies the
 * harness composes — multi-step deploy→re-log→REINFORCE produces a head, and `measureESS` returns finite
 * per-iteration topology/alignment/mixed trace-ESS (NO wall-clock; Ian: measure on ESS, not ESS/second).
 * The actual "does the trained head raise ESS" result is the research run (bigger fixture + iters).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { exponentialBranchLengthPrior } from '../priors';
import { makeLinearClassHead } from '../nn/movetype/class-head';
import { deployClassHead } from '../nn/movetype/train';
import { trainClassHeadOnPolicy, measureESS, LoopConfig } from '../experiments/nn-movetype/train-loop';

function smallCfg(): LoopConfig {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    const rows = new Map([
        ['A', 'ACGT'], ['B', 'ACCT'], ['C', 'AGGT'], ['D', 'ACGA'],
        ['P', '****'], ['Q', '****'], ['R', '****'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, alphabet).history;
    const params: TKF92Params = { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.4 } };
    return {
        h0, params,
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        priorTerms: [exponentialBranchLengthPrior(1)], iters: 500, lr: 0.15, seed: 42,
    };
}

describe('nn/movetype — on-policy loop + ESS measurement smoke (M-A3(c))', () => {
    it('trains a head over a few on-policy steps and measures finite per-iteration ESS (baseline vs trained)', async () => {
        const cfg = smallCfg();
        const base = await measureESS(cfg, makeLinearClassHead(new Map()), 7, 600);
        expect(base.n).toBeGreaterThan(100);
        for (const v of [base.topo, base.aln, base.mixed]) { expect(Number.isFinite(v)).toBe(true); expect(v).toBeGreaterThan(0); }

        const { weights, surrogates } = await trainClassHeadOnPolicy(cfg, 3);
        expect(surrogates.length).toBe(3);
        expect(surrogates.every(Number.isFinite)).toBe(true);
        expect(weights.size).toBeGreaterThanOrEqual(2);

        const trained = await measureESS(cfg, deployClassHead(weights), 7, 600);
        for (const v of [trained.topo, trained.aln, trained.mixed]) expect(Number.isFinite(v)).toBe(true);
        // eslint-disable-next-line no-console
        console.log(`  [smoke] ESS baseline mixed=${base.mixed.toFixed(1)} → trained mixed=${trained.mixed.toFixed(1)} (per-iteration)`);
    }, 120000);
});
