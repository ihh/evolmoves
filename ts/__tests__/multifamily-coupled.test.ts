/**
 * F2.8 Inc 3 (wiring) — coupled multi-family run with a shared global parameter.
 *
 * Two families share one global indel-rate parameter (`indelRatesPrior`, cloned
 * to scope:'global').  Validates:
 *  - buildCoupledGlobalTarget genuinely COUPLES the families: changing the shared
 *    parameter changes BOTH families' data log-likelihoods, and the target's
 *    per-family LLs are the real makeTargetLogLikelihood values.
 *  - runMultiFamilyMCMC's coupled path runs end-to-end: per-family blocks update
 *    histories, the shared parameter is resampled by global MH moves (accepting
 *    over Σ_f), and the global parameter actually moves.
 *  - a shared global override now RUNS (Seam 1); the remaining config guards
 *    (mixed-scope term, global gibbs op, unowned global slot) throw.
 *
 * Correctness of the global accept (Σ_f ΔLL + prior counted once) is pinned by
 * the exact-oracle DB gate in multifamily-global-move.test.ts; this test pins the
 * real-machinery wiring on top of that validated kernel.
 */
import { runMultiFamilyMCMC, buildCoupledGlobalTarget } from '../multifamily-mcmc';
import { linkShared } from '../linkage';
import { buildTargetConfig } from '../mcmc-runner';
import { indelRatesPrior } from '../substmodels/indel-rates';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { emptyExtraState, LogTargetTerm, StateSlot } from '../priors';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dna);
    const m = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}

function histA(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'], ['e', '**-'], ['f', '-**'], ['g', '***']]),
        dna,
    ).history;
}
function histB(): History {
    return parseTreeAndMSA(
        '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        new Map([['a', 'GT-'], ['b', 'GA-'], ['c', '-TC'], ['d', '-TG'], ['e', '**-'], ['f', '-**'], ['g', '***']]),
        dna,
    ).history;
}

/** indelRatesPrior cloned so its slot is global-scoped (shared across families). */
function globalIndelTerm(): LogTargetTerm {
    const base = indelRatesPrior({ init: { lambda: 0.02, mu: 0.04, r: 0.5 } });
    return { ...base, stateSchema: base.stateSchema.map((s) => ({ ...s, scope: 'global' as const })) };
}

const indelSlot = (slotName: string, lambda: number, mu: number, r: number): Map<string, StateSlot> =>
    new Map([[slotName, { kind: 'RealArray', value: [lambda, mu, r] }]]);

describe('F2.8 Inc 3 — buildCoupledGlobalTarget couples families through the shared parameter', () => {
    test('changing the shared indel rate changes BOTH families data LL; prior counted once', async () => {
        const term = globalIndelTerm();
        const slotName = term.stateSchema[0].slotName;
        const config = { seed: 1, numIterations: 1, params: dnaParams(), moveWeights: {} } as never;
        const families = [
            { history: histA(), extra: emptyExtraState() },
            { history: histB(), extra: emptyExtraState() },
        ];
        const { targetConfig } = buildTargetConfig([term], undefined);
        const target = buildCoupledGlobalTarget(families, config, [term], targetConfig);

        const gA = indelSlot(slotName, 0.01, 0.02, 0.5);
        const gB = indelSlot(slotName, 0.08, 0.16, 0.5); // higher indel rates
        const llA = await target.familyDataLogLik(gA);
        const llB = await target.familyDataLogLik(gB);

        expect(llA).toHaveLength(2);
        // Coupling is real: BOTH families' data likelihoods respond to the shared param.
        expect(llA[0]).not.toBeCloseTo(llB[0], 6);
        expect(llA[1]).not.toBeCloseTo(llB[1], 6);
        expect(Number.isFinite(llA[0]) && Number.isFinite(llA[1])).toBe(true);

        // Global prior = the single term's logProb (counted once), finite at gA.
        expect(target.globalLogPrior(gA)).toBeCloseTo(term.logProb({ history: families[0].history, extra: gA }), 12);
        expect(Number.isFinite(target.globalLogPrior(gA))).toBe(true);
    });
});

describe('F2.8 Inc 3 — coupled runMultiFamilyMCMC end-to-end', () => {
    test('runs, resamples the shared parameter (accepts), updates per-family histories', async () => {
        const term = globalIndelTerm();
        const slotName = term.stateSchema[0].slotName;
        const config = {
            seed: 20260629,
            numIterations: 10,
            params: dnaParams(),
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1 },
            priorTerms: [term],
            bandWidth: Infinity,
            thinning: 1,
            burnIn: 0,
            logScaleBound: 0.1,
            subtreeExpansionProb: 0.5,
            skipSampledHistoriesStorage: true,
        } as never;

        const res = await runMultiFamilyMCMC(
            {
                families: [
                    { history: histA(), extra: emptyExtraState() },
                    { history: histB(), extra: emptyExtraState() },
                ],
                globalExtra: emptyExtraState(),
            },
            config,
            { rounds: 5, globalMovesPerRound: 4 },
        );

        expect(res.families).toHaveLength(2);
        expect(res.families[0].finalHistory).toBeDefined();
        expect(res.families[1].finalHistory).toBeDefined();
        // The shared parameter was sampled by global MH moves over all rounds...
        expect(res.globalAcceptance!.proposed).toBe(5 * 4);
        expect(res.globalAcceptance!.accepted).toBeGreaterThan(0);
        // ...and it actually moved from the seeded init [0.02, 0.04, 0.5].
        const finalRates = res.globalExtra.get(slotName)!.value as number[];
        expect(finalRates).toHaveLength(3);
        const moved = Math.abs(finalRates[0] - 0.02) > 1e-9 || Math.abs(finalRates[1] - 0.04) > 1e-9 || Math.abs(finalRates[2] - 0.5) > 1e-9;
        expect(moved).toBe(true);
        // valid TKF92 indel params
        expect(finalRates[0]).toBeGreaterThan(0);
        expect(finalRates[1]).toBeGreaterThan(finalRates[0]); // mu > lambda
        expect(finalRates[2]).toBeGreaterThan(0);
        expect(finalRates[2]).toBeLessThan(1);
    });
});

describe('F2.8 — LinkageSpec drives sharing at config time (no term edit)', () => {
    test('an UNSCOPED indel term is promoted to global purely by a LinkageSpec', async () => {
        // The term keeps its DEFAULT (per-family) scope — NOT cloned to global.
        const term = indelRatesPrior({ init: { lambda: 0.02, mu: 0.04, r: 0.5 } });
        const slotName = term.stateSchema[0].slotName;
        const config = {
            seed: 7, numIterations: 8, params: dnaParams(),
            moveWeights: { alignSubtree: 1, treeScale: 1 }, priorTerms: [term],
            bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.1,
            subtreeExpansionProb: 0.5, skipSampledHistoriesStorage: true,
        } as never;

        const res = await runMultiFamilyMCMC(
            {
                families: [
                    { history: histA(), extra: emptyExtraState() },
                    { history: histB(), extra: emptyExtraState() },
                ],
                globalExtra: emptyExtraState(),
            },
            config,
            { linkage: linkShared([slotName]), rounds: 4, globalMovesPerRound: 3 }, // config-driven sharing
        );

        // The spec routed the slot into the shared globalExtra and ran the coupled path.
        expect(res.globalExtra.get(slotName)).toBeDefined();
        expect(res.globalAcceptance!.proposed).toBe(4 * 3);
        expect(res.families).toHaveLength(2);
    });

    test('with NO linkage spec the same term stays per-family ⇒ uncoupled (independent chains)', async () => {
        const term = indelRatesPrior({ init: { lambda: 0.02, mu: 0.04, r: 0.5 } });
        const config = {
            seed: 7, numIterations: 6, params: dnaParams(),
            moveWeights: { alignSubtree: 1 }, priorTerms: [term],
            bandWidth: Infinity, thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
        } as never;
        const res = await runMultiFamilyMCMC(
            { families: [{ history: histA(), extra: emptyExtraState() }, { history: histB(), extra: emptyExtraState() }], globalExtra: emptyExtraState() },
            config, // no options.linkage
        );
        // Uncoupled: no global moves, families ran independently.
        expect(res.globalAcceptance).toBeUndefined();
        expect(res.families).toHaveLength(2);
    });
});

describe('F2.8 Inc 3 — config guards', () => {
    const cfg = (terms: LogTargetTerm[]) => ({
        seed: 1, numIterations: 4, params: dnaParams(),
        moveWeights: { alignSubtree: 1 }, priorTerms: terms, bandWidth: Infinity,
        thinning: 1, burnIn: 0, skipSampledHistoriesStorage: true,
    } as never);
    const coll = () => ({
        families: [{ history: histA(), extra: emptyExtraState() }], globalExtra: emptyExtraState(),
    });

    test('a global term registering a likelihood-factor override now RUNS (Seam 1), no longer throws', async () => {
        // Seam 1: a SHARED override (here a synthetic indel-pairhmm override) stays
        // active in each per-family block reading its shared slots, and is resampled
        // in the global sweep — it must NOT throw the old "global override" error.
        const base = globalIndelTerm();
        const withOverride: LogTargetTerm = {
            ...base,
            // a finite, history+param-dependent override (correctness of the value
            // is irrelevant here — DB is pinned by the dedicated Seam-1 test).
            likelihoodFactorOverrides: new Map([
                ['indel-pairhmm', (async (h: History) => -0.01 * h.tree.size) as never],
            ]),
        };
        const res = await runMultiFamilyMCMC(
            { families: [{ history: histA(), extra: emptyExtraState() }, { history: histB(), extra: emptyExtraState() }], globalExtra: emptyExtraState() },
            { ...(cfg([withOverride]) as object), numIterations: 6 } as never,
            { linkage: linkShared(base.stateSchema.map((s) => s.slotName)), rounds: 2, globalMovesPerRound: 2 },
        );
        expect(res.globalAcceptance!.proposed).toBe(2 * 2);
        expect(res.families).toHaveLength(2);
    });

    test('a global Gibbs operator throws', async () => {
        const base = globalIndelTerm();
        const gibbsy: LogTargetTerm = {
            ...base,
            operators: (base.operators ?? []).map((op) => ({ ...op, kind: 'gibbs' as const })),
        };
        await expect(runMultiFamilyMCMC(coll(), cfg([gibbsy]))).rejects.toThrow(/Gibbs operator/i);
    });

    test('globalExtra present but no global term throws', async () => {
        const localOnly = indelRatesPrior({ init: { lambda: 0.02, mu: 0.04, r: 0.5 } }); // default perFamily scope
        await expect(
            runMultiFamilyMCMC(
                { families: [{ history: histA(), extra: emptyExtraState() }], globalExtra: indelSlot('x', 0.01, 0.02, 0.5) },
                cfg([localOnly]),
            ),
        ).rejects.toThrow(/no prior term declares a 'global'/);
    });
});
