/**
 * F2.8 Seam 1 — cross-family sharing of a likelihood-factor OVERRIDE (MixFrag /
 * MixDom-style plugins).  A global override term must stay ACTIVE inside each
 * per-family block (so the block's alignment/tree moves score under the SHARED
 * override, reading its shared params from globalExtra), exactly as the global
 * sweep scores it.
 *
 * The load-bearing correctness property of the Metropolis-within-Gibbs scheme is
 * that the PER-FAMILY BLOCK and the GLOBAL SWEEP use ONE coherent joint target:
 * for a fixed (family history, shared override state) the data log-likelihood the
 * block sees must EQUAL what `buildCoupledGlobalTarget` (the sweep) sees.  If they
 * differed, block and sweep would target different distributions and the chain
 * would not sample the intended posterior.  This test pins that equality, and
 * shows it FAILS under the old behaviour (block scoring under base TKF92, i.e.
 * the override absent) — so the test genuinely distinguishes the fix.
 *
 * (The global accept itself — Σ_f ΔLL + shared prior counted once — is pinned by
 * multifamily-global-move.test.ts; the override resampling end-to-end by
 * multifamily-coupled.test.ts.)
 */
import { buildCoupledGlobalTarget } from '../multifamily-mcmc';
import { buildTargetConfig, bindExtra } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { tkf92ParamsFromState } from '../tkf';
import { mergedExtra, emptyExtraState, LogTargetTerm, StateSlot } from '../priors';
import { parseTreeAndMSA, History, BuildMSA } from '../history';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';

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

/** #columns in the built MSA — a genuine history-dependent quantity. */
const nCols = (h: History): number => BuildMSA(h).length;

/**
 * A SHARED 'indel-pairhmm' override whose value depends on BOTH the history AND
 * the shared slot `ovr.scale` — so the block scoring it correctly is observable.
 * Owns the whole indel block (replaces base TKF92's indel contribution).
 */
function globalOverrideTerm(): LogTargetTerm {
    return {
        name: 'sharedOverride',
        requiredConstraints: {},
        stateSchema: [{ slotName: 'ovr.scale', kind: 'RealArray', scope: 'global' as const }],
        sampleInitial: () => new Map([['ovr.scale', { kind: 'RealArray', value: [1.0] } as StateSlot]]),
        logProb: (st) => { const s = (st.extra.get('ovr.scale')?.value as number[])?.[0] ?? 0; return -0.5 * s * s; },
        likelihoodFactorOverrides: new Map([
            ['indel-pairhmm', (async (h: History, _p: unknown, extra: Map<string, StateSlot>) => {
                const s = (extra.get('ovr.scale')?.value as number[])?.[0] ?? 0;
                return -s * nCols(h);
            }) as never],
        ]),
        operators: [],
    };
}

describe('F2.8 Seam 1 — per-family block scores under the SHARED override', () => {
    const base = dnaParams();
    const ovr = globalOverrideTerm();
    const ovrSlots = new Set(ovr.stateSchema.map((s) => s.slotName));
    const families = [
        { history: histA(), extra: emptyExtraState() },
        { history: histB(), extra: emptyExtraState() },
    ];
    const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;

    // Reproduce exactly what runCoupledMultiFamilyMCMC feeds a per-family block:
    // famParams folded from the global extra, the override term operator-stripped,
    // its shared slots merged into the block's bound extra.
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

    test('block data-LL EQUALS the global-sweep data-LL for every family (one coherent joint target)', async () => {
        const { targetConfig } = buildTargetConfig([ovr], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [ovr], targetConfig);
        const g = new Map<string, StateSlot>([['ovr.scale', { kind: 'RealArray', value: [0.7] }]]);

        const sweepLL = await sweep.familyDataLogLik(g);
        for (let f = 0; f < families.length; f++) {
            const blockLL = await blockDataLL(g, f);
            expect(blockLL).toBeCloseTo(sweepLL[f], 9);
        }
    });

    test('the shared slot genuinely drives the block LL (two scales give different block LLs)', async () => {
        const g1 = new Map<string, StateSlot>([['ovr.scale', { kind: 'RealArray', value: [0.3] }]]);
        const g2 = new Map<string, StateSlot>([['ovr.scale', { kind: 'RealArray', value: [1.5] }]]);
        const a1 = await blockDataLL(g1, 0);
        const a2 = await blockDataLL(g2, 0);
        // -scale·nCols differs by (1.5-0.3)·nCols > 0.
        expect(Math.abs(a1 - a2)).toBeGreaterThan(1e-6);
    });

    test('the test is sensitive: omitting the override (old behaviour) DIVERGES from the sweep', async () => {
        const { targetConfig } = buildTargetConfig([ovr], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [ovr], targetConfig);
        const g = new Map<string, StateSlot>([['ovr.scale', { kind: 'RealArray', value: [0.7] }]]);
        const sweepLL = await sweep.familyDataLogLik(g);
        for (let f = 0; f < families.length; f++) {
            const wrongLL = await baseTkfDataLL(g, f);
            expect(Math.abs(wrongLL - sweepLL[f])).toBeGreaterThan(0.1);
        }
    });
});
