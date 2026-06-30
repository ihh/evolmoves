/**
 * F2.8 Seam-1 — cross-family sharing of the MixFrag fragtype-mixture OVERRIDE.
 *
 * MixFrag's sampling term owns ONE parameter slot (`mixfrag.mixture`) and no
 * per-family latent slot, so it is the UNIFORM (no-split) override-sharing case:
 * marking the slot `'global'` pools the mixture across families while each keeps
 * its own alignment + tree.
 *
 * The DB-load-bearing check mirrors `multifamily-override-seam1.test.ts`: for a
 * fixed (family history, shared mixture) the per-family BLOCK data-LL (the
 * operator-stripped override scoring under the merged extra, exactly as
 * `runCoupledMultiFamilyMCMC` feeds a block) EQUALS the family's contribution to
 * the GLOBAL SWEEP data-LL (`buildCoupledGlobalTarget`).  If they differed the
 * block and sweep would target different distributions.
 */
import { buildCoupledGlobalTarget, runMultiFamilyMCMC } from '../multifamily-mcmc';
import { prepareOverrideSharing } from '../multifamily-override-sharing';
import { buildTargetConfig, bindExtra } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { mergedExtra, emptyExtraState, LogTargetTerm, StateSlot } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { mixfragSamplingTarget, MIXFRAG_SLOT } from '../substmodels/mixfrag';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(): TKF92Params {
    const m = new DenseRateMatrix(createDummyAlphabetMapping(dna));
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) m.setRate(i, j, 0.1);
    m.setNegativeDiagonal();
    return { sub: m, indel: { lambda: 0.02, mu: 0.04, r: 0.5 } };
}
const histA = (): History => parseTreeAndMSA(
    '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
    new Map([['a', 'AC-'], ['b', 'AC-'], ['c', '-AC'], ['d', '-AC'], ['e', '**-'], ['f', '-**'], ['g', '***']]), dna).history;
const histB = (): History => parseTreeAndMSA(
    '((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
    new Map([['a', 'GT-'], ['b', 'GA-'], ['c', '-TC'], ['d', '-TG'], ['e', '**-'], ['f', '-**'], ['g', '***']]), dna).history;

const base = dnaParams();

describe('F2.8 Seam-1 — MixFrag mixture sharing: policy + split', () => {
    test('prepareOverrideSharing marks mixfrag.mixture global, no term split (uniform)', () => {
        const term = mixfragSamplingTarget({});
        const { terms, globalSlots } = prepareOverrideSharing([term]);
        expect(globalSlots).toContain(MIXFRAG_SLOT);
        // Uniform case: the single term passes through unchanged (no split).
        expect(terms).toHaveLength(1);
        expect(terms[0].stateSchema.map((s) => s.slotName)).toEqual([MIXFRAG_SLOT]);
    });
});

describe('F2.8 Seam-1 — MixFrag per-family block scores under the SHARED mixture', () => {
    // The shared global term: the mixfrag.mixture slot scoped 'global'.
    const ovr: LogTargetTerm = (() => {
        const t = mixfragSamplingTarget({});
        return { ...t, stateSchema: t.stateSchema.map((s) => ({ ...s, scope: 'global' as const })) };
    })();
    const ovrSlots = new Set(ovr.stateSchema.map((s) => s.slotName));
    const families = [
        { history: histA(), extra: emptyExtraState() },
        { history: histB(), extra: emptyExtraState() },
    ];
    const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;

    // Reproduce exactly what runCoupledMultiFamilyMCMC feeds a per-family block:
    // famParams from the global extra, the override operator-stripped, its shared
    // slots merged into the block's bound extra.
    function blockDataLL(globalExtra: Map<string, StateSlot>, f: number): Promise<number> {
        const famParams = tkf92ParamsFromState(globalExtra, base);
        const blockTerms: LogTargetTerm[] = [{ ...ovr, operators: [], collectionOperators: [] }];
        const overrideSlots = new Map<string, StateSlot>();
        for (const k of ovrSlots) { const v = globalExtra.get(k); if (v) overrideSlots.set(k, v); }
        const blockResume = mergedExtra(overrideSlots, families[f].extra);
        const { targetConfig } = buildTargetConfig(blockTerms, undefined);
        return makeTargetLogLikelihood(famParams, bindExtra(targetConfig, blockResume))(families[f].history);
    }
    // The OLD (buggy) behaviour: the block omits the override ⇒ scores base TKF92.
    function baseTkfDataLL(globalExtra: Map<string, StateSlot>, f: number): Promise<number> {
        const famParams = tkf92ParamsFromState(globalExtra, base);
        return makeTargetLogLikelihood(famParams, bindExtra(undefined, emptyExtraState()))(families[f].history);
    }

    /** A shared mixture slot value [r1,r2,w1,w2]. */
    const mixSlot = (r1: number, r2: number, w1: number): Map<string, StateSlot> =>
        new Map([[MIXFRAG_SLOT, { kind: 'RealArray', value: [r1, r2, w1, 1 - w1] }]]);

    test('block data-LL EQUALS the global-sweep data-LL for every family (one joint target)', async () => {
        const { targetConfig } = buildTargetConfig([ovr], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [ovr], targetConfig);
        const g = mixSlot(0.3, 0.8, 0.6);
        const sweepLL = await sweep.familyDataLogLik(g);
        for (let f = 0; f < families.length; f++) {
            const blockLL = await blockDataLL(g, f);
            expect(blockLL).toBeCloseTo(sweepLL[f], 9);
        }
    });

    test('the shared mixture genuinely drives the block LL (two mixtures give different block LLs)', async () => {
        const a1 = await blockDataLL(mixSlot(0.1, 0.2, 0.5), 0);
        const a2 = await blockDataLL(mixSlot(0.6, 0.9, 0.5), 0);
        expect(Math.abs(a1 - a2)).toBeGreaterThan(1e-6);
    });

    test('the test is sensitive: omitting the override (base TKF92) DIVERGES from the sweep', async () => {
        const { targetConfig } = buildTargetConfig([ovr], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [ovr], targetConfig);
        const g = mixSlot(0.3, 0.8, 0.6);
        const sweepLL = await sweep.familyDataLogLik(g);
        for (let f = 0; f < families.length; f++) {
            const wrongLL = await baseTkfDataLL(g, f);
            expect(Math.abs(wrongLL - sweepLL[f])).toBeGreaterThan(0.05);
        }
    });
});

describe('F2.8 Seam-1 — MixFrag end-to-end coupled run (CLI smoke equivalent)', () => {
    test('runs, pools the mixture across families, accepts global slides', async () => {
        const term = mixfragSamplingTarget({ extSigma: 0.5, weightSigma: 0.5 });
        const { terms, globalSlots } = prepareOverrideSharing([term]);
        expect(globalSlots).toContain(MIXFRAG_SLOT);
        const config = {
            seed: 20260630,
            numIterations: 8,
            params: base,
            moveWeights: { alignSubtree: 1, treeScale: 1, branchSlide: 1 },
            priorTerms: terms,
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
            { linkage: { scopeBySlot: new Map(globalSlots.map((s) => [s, 'global' as const])) }, rounds: 4, globalMovesPerRound: 4 },
        );

        expect(res.families).toHaveLength(2);
        // The shared mixture lives once in globalExtra and was sampled by global MH.
        expect(res.globalExtra.get(MIXFRAG_SLOT)).toBeDefined();
        expect(res.globalAcceptance!.proposed).toBe(4 * 4);
        const mix = res.globalExtra.get(MIXFRAG_SLOT)!.value as number[];
        expect(mix).toHaveLength(4);
        // valid mixture: r_f in (0,1), weights a 2-simplex.
        for (let i = 0; i < 2; i++) expect(mix[i]).toBeGreaterThan(0);
        expect(Math.abs(mix[2] + mix[3] - 1)).toBeLessThan(1e-9);
    });
});
