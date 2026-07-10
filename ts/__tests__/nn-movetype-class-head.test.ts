/**
 * M-A2 linear class head — reduction + effect.
 *
 * (a) REDUCTION: a `makeLinearClassHead(zero weights)` policy gives `g_θ≡0`, so on a fixture with no term-ops
 *     it is BIT-IDENTICAL to the no-policy fixed-weight runner (same selection distribution `p ∝ w`, same
 *     single `rng()` draw scaled by `Σw == totalWeight`, `Δsel=0`).  We check the per-iter logLikelihood trace
 *     is `Object.is`-equal.
 * (b) EFFECT: a head that up-weights the `topology` class (a positive weight on the bias feature) makes
 *     topology moves (`nni`) get PROPOSED more often than the fixed-weight baseline — the head steers
 *     selection, and the required `Δsel` correction keeps it DB-safe (gated separately by
 *     `_stat_db_movetype_selection`).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { runMCMC, MCMCResult } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import type { MoveClass } from '../moves/move-descriptor';
import { makeLinearClassHead, zeroClassWeights } from '../nn/movetype/class-head';
import type { MoveTypePolicy } from '../nn/movetype/policy';

function dnaParams(): TKF92Params {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.25);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.05, mu: 0.06, r: 0.4 } };
}

async function run(policy: MoveTypePolicy | undefined): Promise<MCMCResult> {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const rows = new Map([
        ['A', 'ACGT'], ['B', 'ACCT'], ['C', 'AGGT'], ['D', 'ACGA'],
        ['P', '****'], ['Q', '****'], ['R', '****'],
    ]);
    const h0 = parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;', rows, alphabet).history;
    return runMCMC(h0, {
        seed: 987654,
        numIterations: 1500,
        params: dnaParams(),
        // No term-ops ⇒ Σw == totalWeight exactly ⇒ the zero-head reduction is bit-identical.
        moveWeights: { alignSubtree: 1.0, nni: 0.6, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        moveTypePolicy: policy,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        priorTerms: [exponentialBranchLengthPrior(1)],
    });
}

describe('nn/movetype — linear class head (M-A2)', () => {
    it('(a) zero-weight head is BIT-IDENTICAL to the no-policy runner; (b) a topology-favoring head steers selection', async () => {
        const base = await run(undefined);
        const zero = await run(makeLinearClassHead(new Map<MoveClass, Float32Array>([
            ['alignment', zeroClassWeights()], ['topology', zeroClassWeights()], ['branchLength', zeroClassWeights()],
        ])));
        // (a) reduction — per-iter logLikelihood trace bit-identical.
        expect(zero.logLikelihoods.length).toBe(base.logLikelihoods.length);
        for (let i = 0; i < base.logLikelihoods.length; i++) {
            expect(Object.is(zero.logLikelihoods[i], base.logLikelihoods[i])).toBe(true);
        }

        // (b) a positive weight on feature[0] (the bias, always 1) ⇒ g_θ(topology) = +2 everywhere.
        const wTopo = zeroClassWeights(); wTopo[0] = 2.0;
        const steered = await run(makeLinearClassHead(new Map<MoveClass, Float32Array>([['topology', wTopo]])));
        const nniProposed = (r: MCMCResult) => r.acceptanceCounts.nni.proposed;
        // topology (nni) is proposed materially more often than the fixed-weight baseline.
        expect(nniProposed(steered)).toBeGreaterThan(nniProposed(base) * 1.3);
    }, 120000);
});
