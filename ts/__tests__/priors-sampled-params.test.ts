/**
 * F5.5 Phase 3a (registry version) — sampled-state slots fold into
 * TKF92Params via the canonical slot registry `TKF92_SLOT_SPECS` and
 * the model-specific reader `tkf92ParamsFromState`.  Replaces the
 * deleted `paramsOverlay` mechanism — the slot-fold logic lives in
 * the model, terms just own slots via `stateSchema`, and chain-start
 * `validateCanonicalSlotOwnership` catches kind mismatches and
 * multi-term ownership conflicts that the old design could not detect.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import {
    TKF92Params, TKF92_SLOT_SPECS, TKF92SlotName, tkf92ParamsFromState,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import {
    LogTargetTerm, ChainState, StateSlot, exponentialBranchLengthPrior,
    validateCanonicalSlotOwnership,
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

/** Toy term that owns the canonical `'indel.multiplier'` slot.  Doesn't
 *  define `onHistoryProposed`, so the multiplier never changes during a
 *  chain — used to check the INITIAL fold. */
function constantIndelMultiplierTerm(mult: number): LogTargetTerm {
    const slotName: TKF92SlotName = 'indel.multiplier';
    return {
        name: 'constantIndelMultiplierTerm',
        stateSchema: [{ slotName, kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: () => 0,
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set(slotName, { kind: 'RealArray', value: [mult] });
            return m;
        },
    };
}

/** Toy term that ramps the canonical `'indel.multiplier'` slot by a factor
 *  on every accepted PG move (via `onHistoryProposed`).  Exercises the
 *  runner's no-cache re-derivation: every iter's evalLL + iterParams reads
 *  the live currentExtra. */
function rampingIndelMultiplierTerm(initial: number, factor: number): LogTargetTerm {
    const slotName: TKF92SlotName = 'indel.multiplier';
    return {
        name: 'rampingIndelMultiplierTerm',
        stateSchema: [{ slotName, kind: 'RealArray' }],
        requiredConstraints: {},
        logProb: () => 0,
        operators: [],
        sampleInitial: () => {
            const m = new Map<string, StateSlot>();
            m.set(slotName, { kind: 'RealArray', value: [initial] });
            return m;
        },
        onHistoryProposed: (oldState) => {
            const slot = oldState.extra.get(slotName)!;
            const cur = (slot.value as number[])[0];
            const patched = new Map<string, StateSlot>();
            patched.set(slotName, { kind: 'RealArray', value: [cur * factor] });
            return { extraPatch: patched, logHR: 0 };
        },
    };
}

describe('F5.5 Phase 3a — tkf92ParamsFromState (canonical-slot registry)', () => {
    const alphabet: Alphabet = ['0', '1'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('returns baseParams by object identity when no canonical slot is set', () => {
        const extra = new Map<string, StateSlot>();
        expect(tkf92ParamsFromState(extra, params)).toBe(params);
    });

    test('returns baseParams by identity when indel.multiplier is exactly 1', () => {
        const extra = new Map<string, StateSlot>([
            ['indel.multiplier', { kind: 'RealArray', value: [1] }],
        ]);
        expect(tkf92ParamsFromState(extra, params)).toBe(params);
    });

    test('indel.multiplier scales lambda and mu, leaves r and sub untouched', () => {
        const extra = new Map<string, StateSlot>([
            ['indel.multiplier', { kind: 'RealArray', value: [2.5] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p).not.toBe(params);
        expect(p.indel.lambda).toBeCloseTo(params.indel.lambda * 2.5, 12);
        expect(p.indel.mu).toBeCloseTo(params.indel.mu * 2.5, 12);
        expect(p.indel.r).toBe(params.indel.r);
        expect(p.sub).toBe(params.sub);
    });

    test('private (non-canonical) slot in extra is ignored', () => {
        const extra = new Map<string, StateSlot>([
            ['my.private.slot', { kind: 'RealArray', value: [42] }],
        ]);
        expect(tkf92ParamsFromState(extra, params)).toBe(params);
    });

    test('GTR slots: both present rebuilds Q from exchangeabilities + frequencies', () => {
        // For alphabet size k=2, exchangeabilities length k(k-1)/2 = 1.
        const extra = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: [2.0] }],
            ['gtr.frequencies', { kind: 'RealArray', value: [0.3, 0.7] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p).not.toBe(params);
        // Q[0][1] = exch * pi[1] = 2.0 * 0.7 = 1.4; Q[1][0] = exch * pi[0] = 0.6.
        // RateMatrix doesn't expose getRate directly; spot-check via Felsenstein
        // by confirming p.sub is a different object than params.sub.
        expect(p.sub).not.toBe(params.sub);
        expect(p.indel).toBe(params.indel);  // indel branch unmodified
    });

    test('GTR slot present without its mate throws a descriptive error', () => {
        const xchOnly = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: [1.0] }],
        ]);
        expect(() => tkf92ParamsFromState(xchOnly, params)).toThrow(/frequencies/);
        const freqOnly = new Map<string, StateSlot>([
            ['gtr.frequencies', { kind: 'RealArray', value: [0.5, 0.5] }],
        ]);
        expect(() => tkf92ParamsFromState(freqOnly, params)).toThrow(/exchangeabilities/);
    });

    test('GTR slots with mismatched lengths throw', () => {
        const wrong = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: [1.0, 2.0] }],  // wrong: length 2 for k=2
            ['gtr.frequencies', { kind: 'RealArray', value: [0.5, 0.5] }],
        ]);
        expect(() => tkf92ParamsFromState(wrong, params)).toThrow(/exchangeabilities/);
    });
});

describe('F5.5 Phase 3a — validateCanonicalSlotOwnership', () => {
    test('empty terms list is OK', () => {
        expect(() => validateCanonicalSlotOwnership([], TKF92_SLOT_SPECS)).not.toThrow();
    });

    test('term with no canonical slots is OK', () => {
        expect(() => validateCanonicalSlotOwnership(
            [exponentialBranchLengthPrior(1.0)], TKF92_SLOT_SPECS,
        )).not.toThrow();
    });

    test('single term owning a canonical slot is OK', () => {
        expect(() => validateCanonicalSlotOwnership(
            [constantIndelMultiplierTerm(1.0)], TKF92_SLOT_SPECS,
        )).not.toThrow();
    });

    test('two terms BOTH claiming `indel.multiplier` throws an ownership conflict', () => {
        const termA = constantIndelMultiplierTerm(1.5);
        const termB: LogTargetTerm = { ...constantIndelMultiplierTerm(2.0), name: 'rivalTerm' };
        expect(() => validateCanonicalSlotOwnership(
            [termA, termB], TKF92_SLOT_SPECS,
        )).toThrow(/multiple terms/);
    });

    test('term declaring `indel.multiplier` with wrong kind throws a kind mismatch', () => {
        const term: LogTargetTerm = {
            name: 'badKindTerm',
            stateSchema: [{ slotName: 'indel.multiplier', kind: 'IntegerArray' }],
            requiredConstraints: {},
            logProb: () => 0,
            operators: [],
            sampleInitial: () => new Map(),
        };
        expect(() => validateCanonicalSlotOwnership(
            [term], TKF92_SLOT_SPECS,
        )).toThrow(/kind 'IntegerArray'.*kind 'RealArray'/);
    });

    test('two terms with private (non-canonical) slot of the same name do NOT conflict', () => {
        // Private slots are off-registry and the validator ignores them.
        const makeTerm = (name: string): LogTargetTerm => ({
            name,
            stateSchema: [{ slotName: 'private.shared', kind: 'RealArray' }],
            requiredConstraints: {},
            logProb: () => 0,
            operators: [],
            sampleInitial: () => new Map(),
        });
        expect(() => validateCanonicalSlotOwnership(
            [makeTerm('a'), makeTerm('b')], TKF92_SLOT_SPECS,
        )).not.toThrow();
    });
});

describe('F5.5 Phase 3a — runMCMC end-to-end with sampled params', () => {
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

    test('chain start: tkf92ParamsFromState honours the term sampleInitial-populated slot', async () => {
        const mult = 1.7;
        const term = constantIndelMultiplierTerm(mult);

        const baseLL = await makeTKFLogLikelihood(params)(h0);
        const overlaid = tkf92ParamsFromState(
            new Map([['indel.multiplier', { kind: 'RealArray', value: [mult] }]]),
            params,
        );
        const overlaidLL = await makeTKFLogLikelihood(overlaid)(h0);
        expect(Math.abs(overlaidLL - baseLL)).toBeGreaterThan(0.5);

        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 5, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);
        expect(res.logLikelihoods.length).toBeGreaterThan(0);
        // The first recorded logL is from a chain whose evalLL ran with
        // tkf92ParamsFromState(currentExtra={indel.multiplier:[1.7]}, base).
        // Sanity: not equal to baseLL (which would mean the fold didn't fire).
        expect(Math.abs(res.logLikelihoods[0] - baseLL)).toBeGreaterThan(0.1);
    });

    test('accept-time slot change is observed by the next iteration without explicit rebuild', async () => {
        // Ramping term doubles the multiplier on every PG accept.  Final
        // logL should reflect the multiplier-after-accepts, which proves
        // evalLL re-derives params from the live currentExtra without the
        // runner needing to maintain a currentParams cache.
        const term = rampingIndelMultiplierTerm(1.0, 1.5);
        const res = await runMCMC(h0, {
            seed: 20260611, numIterations: 30, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: false,
            priorTerms: [term],
        } as any);

        const pgAccepts = res.acceptanceCounts.pruneGraft.accepted;
        expect(pgAccepts).toBeGreaterThan(0);

        const expectedMult = Math.pow(1.5, pgAccepts);
        const expectedParams = tkf92ParamsFromState(
            new Map([['indel.multiplier', { kind: 'RealArray', value: [expectedMult] }]]),
            params,
        );
        const expectedFinalLL = await makeTKFLogLikelihood(expectedParams)(res.finalHistory);
        const observedFinalLL = res.logLikelihoods[res.logLikelihoods.length - 1];
        expect(observedFinalLL).toBeCloseTo(expectedFinalLL, 6);
    });

    test('term with no canonical slot leaves logLikelihoods bit-identical to no-term baseline', async () => {
        // exponentialBranchLengthPrior contributes via priorLogProb only;
        // tkf92ParamsFromState returns config.params by identity; evalLL
        // produces the same factory.  Compare element-by-element.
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
        expect(withTerm.logLikelihoods).toEqual(noTerm.logLikelihoods);
    });

    test('chain-start validator fires for an ownership conflict (two terms claiming indel.multiplier)', async () => {
        const termA = constantIndelMultiplierTerm(1.5);
        const termB: LogTargetTerm = { ...constantIndelMultiplierTerm(2.0), name: 'rivalTerm' };
        await expect(runMCMC(h0, {
            seed: 1, numIterations: 1, params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [termA, termB],
        } as any)).rejects.toThrow(/validateCanonicalSlotOwnership/);
    });
});
