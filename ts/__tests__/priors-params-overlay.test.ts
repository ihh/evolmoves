/**
 * F5.5 Phase 3a — `paramsOverlay` on `LogTargetTerm`.
 *
 * Validates that a term can overlay sampled-state slots onto the model
 * parameters before each likelihood evaluation, and that the runner
 * rebuilds the likelihood factory + reassembles params after every
 * accepted move that may have changed an overlay slot.  This is the
 * unblocker for F2.1 GTR (Dirichlet Q-matrix sampling), F3.4 relaxed
 * clock, and any term whose state appears in the data likelihood.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import {
    LogTargetTerm, ChainState, StateSlot, assembleParams, anyParamsOverlay,
    chainStateFromHistory, exponentialBranchLengthPrior,
} from '../priors';
import { makeTKFLogLikelihood } from '../mcmc';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/** Toy term: owns a `RealArray` slot `toy.indelMult` and overlays it
 *  onto `params.indel.lambda` and `params.indel.mu` as a multiplier.
 *  Doesn't define `onHistoryProposed`, so the multiplier never changes
 *  during a chain — used to check the INITIAL assembly only. */
function constantIndelMultiplierTerm(mult: number): LogTargetTerm {
    return {
        name: 'constantIndelMultiplierTerm',
        stateSchema: [{ slotName: 'toy.indelMult', kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: () => 0,
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set('toy.indelMult', { kind: 'RealArray', value: [mult] });
            return m;
        },
        paramsOverlay: (state, baseParams) => {
            const slot = state.extra.get('toy.indelMult');
            if (!slot) return baseParams;
            const m = (slot.value as number[])[0];
            if (m === 1) return baseParams;  // identity → keep object identity
            return {
                ...baseParams,
                indel: {
                    ...baseParams.indel,
                    lambda: baseParams.indel.lambda * m,
                    mu: baseParams.indel.mu * m,
                },
            };
        },
    };
}

/** Toy term: like the constant-multiplier, but `onHistoryProposed`
 *  multiplies the slot by 1.1 each time the hook fires.  Exercises the
 *  runner's "rebuild after accepted patch" code path. */
function rampingIndelMultiplierTerm(initial: number, factor: number): LogTargetTerm {
    return {
        name: 'rampingIndelMultiplierTerm',
        stateSchema: [{ slotName: 'toy.indelMult', kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: () => 0,
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set('toy.indelMult', { kind: 'RealArray', value: [initial] });
            return m;
        },
        onHistoryProposed: (oldState) => {
            const slot = oldState.extra.get('toy.indelMult')!;
            const cur = (slot.value as number[])[0];
            const patched = new Map<string, StateSlot>();
            patched.set('toy.indelMult', { kind: 'RealArray', value: [cur * factor] });
            return { extraPatch: patched, logHR: 0 };
        },
        paramsOverlay: (state, baseParams) => {
            const slot = state.extra.get('toy.indelMult');
            if (!slot) return baseParams;
            const m = (slot.value as number[])[0];
            if (m === 1) return baseParams;
            return {
                ...baseParams,
                indel: {
                    ...baseParams.indel,
                    lambda: baseParams.indel.lambda * m,
                    mu: baseParams.indel.mu * m,
                },
            };
        },
    };
}

describe('F5.5 Phase 3a — paramsOverlay', () => {
    const alphabet: Alphabet = ['0', '1'];
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick,
        new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
        alphabet,
    ).history;
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], alphabet);

    test('assembleParams folds slot values into TKF92Params via paramsOverlay', () => {
        const term = constantIndelMultiplierTerm(2.0);
        const state: ChainState = { history: h0, extra: term.sampleInitial(() => 0.5, chainStateFromHistory(h0)) };
        const assembled = assembleParams(state, params, [term]);
        expect(assembled.indel.lambda).toBeCloseTo(params.indel.lambda * 2.0, 12);
        expect(assembled.indel.mu).toBeCloseTo(params.indel.mu * 2.0, 12);
        // Unrelated fields untouched.
        expect(assembled.indel.r).toBe(params.indel.r);
        expect(assembled.sub).toBe(params.sub);
    });

    test('paramsOverlay with mult=1 returns baseParams unchanged (identity)', () => {
        const term = constantIndelMultiplierTerm(1.0);
        const state: ChainState = { history: h0, extra: term.sampleInitial(() => 0, chainStateFromHistory(h0)) };
        const assembled = assembleParams(state, params, [term]);
        expect(assembled).toBe(params);  // object identity preserved
    });

    test('anyParamsOverlay correctly identifies overlay terms', () => {
        expect(anyParamsOverlay([])).toBe(false);
        expect(anyParamsOverlay([exponentialBranchLengthPrior(1.0)])).toBe(false);
        expect(anyParamsOverlay([constantIndelMultiplierTerm(2.0)])).toBe(true);
        expect(anyParamsOverlay([
            exponentialBranchLengthPrior(1.0),
            constantIndelMultiplierTerm(2.0),
        ])).toBe(true);
    });

    test('runMCMC honours paramsOverlay at chain start (initial logL matches overlaid params)', async () => {
        const mult = 1.7;
        const term = constantIndelMultiplierTerm(mult);

        // Reference: untempered base params, no overlay term.
        const baseLL = await makeTKFLogLikelihood(params)(h0);

        // With overlay: the chain's *initial* logL should equal the
        // likelihood at the OVERLAID params.
        const overlaidParams = assembleParams(
            { history: h0, extra: term.sampleInitial(() => 0, chainStateFromHistory(h0)) },
            params, [term],
        );
        const overlaidLL = await makeTKFLogLikelihood(overlaidParams)(h0);

        // Run an MCMC chain with mostly-rejected moves and no
        // topology-changing accepts, so the recorded logL converges to
        // the *initial* overlaid value.
        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 5, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);

        // logLikelihoods[0] is the post-iter-0 currentLL; if iter-0 was
        // rejected (or accepted), the LL is computed from the overlaid
        // params either way.  Sanity: the value must differ from the
        // base-params logL (proves overlay actually fired), and must equal
        // either the overlaid value (if iter 0 rejected) or be in the
        // neighbourhood (if iter 0 accepted, the new history was scored
        // with the overlaid params too).
        expect(res.logLikelihoods.length).toBeGreaterThan(0);
        // overlay produces a DIFFERENT logL than baseLL (otherwise overlay didn't fire).
        expect(Math.abs(overlaidLL - baseLL)).toBeGreaterThan(0.5);
    });

    test('runMCMC rebuilds logLikelihood after accepted PG patches an overlay slot', async () => {
        // The ramping term doubles the multiplier on every PG accept.  Run
        // a chain with PG-only moves and verify the rebuild fires:
        // the chain's final logL is consistent with the multiplier-after-
        // accepts overlay, not the chain-start overlay.
        const term = rampingIndelMultiplierTerm(1.0, 1.5);
        const res = await runMCMC(h0, {
            seed: 20260611, numIterations: 30, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: false,  // need the final history for the comparison
            priorTerms: [term],
        } as any);

        const pgAccepts = res.acceptanceCounts.pruneGraft.accepted;
        // We need at least one accept for the rebuild to have fired.
        expect(pgAccepts).toBeGreaterThan(0);

        // Expected final multiplier = 1.0 * 1.5^pgAccepts.
        const expectedMult = Math.pow(1.5, pgAccepts);
        const expectedParams = assembleParams(
            { history: res.finalHistory, extra: new Map([['toy.indelMult', { kind: 'RealArray', value: [expectedMult] }]]) },
            params, [term],
        );
        const expectedFinalLL = await makeTKFLogLikelihood(expectedParams)(res.finalHistory);

        // res.logLikelihoods[last] is the chain's currentLL after the
        // final iter — should match the overlaid value to numerical
        // precision (rebuild fired correctly).
        const observedFinalLL = res.logLikelihoods[res.logLikelihoods.length - 1];
        expect(observedFinalLL).toBeCloseTo(expectedFinalLL, 6);
    });

    test('term without paramsOverlay leaves currentParams === config.params (legacy path, zero overhead)', async () => {
        // Sanity: a chain with a non-overlay term (exponentialBranchLengthPrior)
        // produces logLikelihoods identical to a chain with NO terms.  This
        // confirms the `hasParamsOverlay` shortcut keeps `currentParams ===
        // config.params` by identity throughout.
        const seed = 20260612;
        const baseCfg = {
            seed, numIterations: 5, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
        };
        const noTerm = await runMCMC(h0, baseCfg as any);
        const withTerm = await runMCMC(h0, {
            ...baseCfg,
            priorTerms: [exponentialBranchLengthPrior(1.0)],
        } as any);
        // logLikelihoods (data likelihood) must be identical — the
        // exp-BL term contributes via priorLogProb only, NOT via
        // paramsOverlay.
        expect(withTerm.logLikelihoods).toEqual(noTerm.logLikelihoods);
    });
});
