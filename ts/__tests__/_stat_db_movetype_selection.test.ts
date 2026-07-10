/**
 * Detailed-balance / target-law gate for the AXIS-A move-type policy (`doc/plans/nn-movetype-policy.md`).
 *
 * A STATE-DEPENDENT move-type selection `p(m|x) ∝ w_m·exp(g_θ(class(m);x))` is the OUTER kernel choice, so —
 * unlike the axis-C within-proposal firewall (arbitrary selection weights free) — the selection ratio does
 * NOT cancel and MUST enter the acceptance: `logA = logHR_move + [log p(m|x') − log p(m|x)]`.
 *
 * WHY NOT A FLUX TEST: the per-state flux (`N(i→j)≈N(j→i)`) checks REVERSIBILITY, not the target law, so it
 * is BLIND to a missing SELECTION weight ([[flux-db-blind-to-selection-potential]]).  The right backstop is a
 * TARGET-LAW comparison (the `_stat_nn_control_firewall` pattern): a valid selection reweighting must leave the
 * stationary distribution UNCHANGED.  We summarise the stationary by a scalar the residual biases — the mean
 * alignment length — and compare three chains against the fixed-weight BASELINE:
 *   • REDUCTION (`g≡0`)            ⇒ stationary == baseline (recovers the fixed-weight kernel).
 *   • POSITIVE (with correction)   ⇒ stationary ≈ baseline (the correction PRESERVES the target).
 *   • NEGATIVE (no correction)     ⇒ stationary SHIFTS off the baseline (the correction is LOAD-BEARING).
 *
 * The NEGATIVE differing is the point: it proves the correction is required (the opposite of the axis-C
 * firewall).  Definitive target check for the whole policy is SBC-with-topology (named, deferred).
 * [[reason-dont-experiment-for-db]]: the informed-mixture MH derivation is the proof; this is the backstop.
 *
 * Env overrides: MT_DB_SEED, MT_DB_ITERS.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, BuildMSA, parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { exponentialBranchLengthPrior } from '../priors';
import type { MoveTypePolicy } from '../nn/movetype/policy';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Mean alignment (MSA column) length over the recorded chain — the stationary summary the residual biases. */
async function meanAlignLen(policy: MoveTypePolicy | undefined, seed: number, numIter: number): Promise<number> {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.06, 0.07, 0.4, alphabet);   // a bit more indel ⇒ alignment length moves around
    const rows = new Map([
        ['A', '0110'], ['B', '0100'], ['C', '1101'], ['D', '0011'],
        ['P', '****'], ['Q', '****'], ['R', '****'],
    ]);
    const newick = '((A:0.3,B:0.4)P:0.2,(C:0.35,D:0.45)Q:0.25)R;';
    const h0 = parseTreeAndMSA(newick, rows, alphabet).history;
    const result = await runMCMC(h0, {
        seed,
        numIterations: numIter,
        params,
        moveWeights: { alignSubtree: 1.0, nni: 0.5, pruneGraftAlign: 0.4, pruneGraft: 0, branchSlide: 0.5 },
        moveTypePolicy: policy,
        subtreeExpansionProb: 0.6,
        bandWidth: Infinity,
        thinning: 5,
        burnIn: Math.floor(numIter * 0.1),
        logScaleBound: 0.5,
        maxBranchLength: 100,
        priorTerms: [exponentialBranchLengthPrior(1)],
        recordSampledHistories: true,
    });
    const samples = result.trace.sampledHistories;
    let sum = 0;
    for (const h of samples) sum += BuildMSA(h).length;
    return sum / samples.length;
}

/** A STRONG, state-dependent class residual: a barrier at alignment length 4 — alignment moves are strongly
 *  FAVOURED when short (push longer) and strongly DISFAVOURED when long (don't shorten).  With the correction
 *  this is target-neutral; WITHOUT it the chain ratchets toward long alignments (a clear stationary shift). */
function barrierPolicy(omit: boolean): MoveTypePolicy {
    return {
        classResidual: (cls, ctx) => {
            if (cls !== 'alignment') return 0;
            return BuildMSA(ctx.history).length > 4 ? -2.5 : 2.5;
        },
        omitSelectionCorrection: omit,
    };
}

describe('axis-A move-type policy — target-law backstop (M-A0(b))', () => {
    const SEED = Number(process.env.MT_DB_SEED ?? 20260709);
    const ITERS = Number(process.env.MT_DB_ITERS ?? 120000);

    it('a valid selection reweighting leaves the stationary UNCHANGED; omitting the correction SHIFTS it', async () => {
        const base = await meanAlignLen(undefined, SEED, ITERS);
        const red = await meanAlignLen({ classResidual: () => 0 }, SEED, ITERS);
        const pos = await meanAlignLen(barrierPolicy(false), SEED, ITERS);
        const neg = await meanAlignLen(barrierPolicy(true), SEED, ITERS);
        // eslint-disable-next-line no-console
        console.log(`\n=== axis-A move-type target-law (seed=${SEED}, ${ITERS} iter) — mean alignment length ===`);
        // eslint-disable-next-line no-console
        console.log(`  BASELINE (no policy):        ${base.toFixed(3)}`);
        // eslint-disable-next-line no-console
        console.log(`  REDUCTION (g≡0):             ${red.toFixed(3)}  (Δ=${(red - base).toFixed(3)})`);
        // eslint-disable-next-line no-console
        console.log(`  POSITIVE  (with correction): ${pos.toFixed(3)}  (Δ=${(pos - base).toFixed(3)})`);
        // eslint-disable-next-line no-console
        console.log(`  NEGATIVE  (no correction):   ${neg.toFixed(3)}  (Δ=${(neg - base).toFixed(3)})`);

        // REDUCTION + POSITIVE track the baseline (the correction preserves the target); NEGATIVE shifts.
        // (Observed at 40k: red Δ=0.000, pos Δ=−0.020, neg Δ=+0.202 — the uncorrected barrier ratchets
        // alignment length UP.  Thresholds leave margin; higher ITERS sharpen the contrast.)
        expect(Math.abs(red - base)).toBeLessThan(0.06);
        expect(Math.abs(pos - base)).toBeLessThan(0.12);
        // The uncorrected barrier shifts the stationary alignment length UP — clearly beyond the corrected runs.
        expect(neg - base).toBeGreaterThan(0.10);
        expect(Math.abs(neg - base)).toBeGreaterThan(Math.abs(pos - base) + 0.08);
    }, 3600000);
});
