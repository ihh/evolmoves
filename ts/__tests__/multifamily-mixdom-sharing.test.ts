/**
 * F2.8 Seam-1 — cross-family sharing of the MixDom parameter-training OVERRIDE.
 *
 * MixDom-train is the MIXED-scope case: one term owns BOTH the global MixDom
 * parameter slots (per-domain π/S/λ/μ, ν, κ_main) AND a per-family latent slot (ψ
 * `indel.ordering`), plus the substitution+indel overrides + onHistoryProposed +
 * realignDecoupledFactors.  `prepareOverrideSharing` splits it into a GLOBAL
 * param term (carrying the overrides + hooks, prior = the parameter prior) and a
 * PER-FAMILY latent term (the ψ slot + resampleOrdering; its prior is 0 — ψ is
 * auxiliary).
 *
 * DB-load-bearing check (mirrors `multifamily-override-seam1.test.ts`): for a
 * fixed (family history, shared params, per-family ψ) the per-family BLOCK
 * data-LL — the operator-stripped GLOBAL override scoring under the merged extra
 * (global params + family ψ), exactly as `runCoupledMultiFamilyMCMC` feeds a
 * block — EQUALS the family's contribution to the GLOBAL SWEEP data-LL.  Plus the
 * split is exact: globalTerm.logProb + latentTerm.logProb === term.logProb.
 */
import { buildCoupledGlobalTarget } from '../multifamily-mcmc';
import { prepareOverrideSharing } from '../multifamily-override-sharing';
import { buildTargetConfig, bindExtra } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { mergedExtra, LogTargetTerm, StateSlot, ChainState } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { orderingFromExtra, INDEL_ORDERING_SLOT } from '../indel-ordering';
import {
    MixDomParams, MixDomDomain,
    MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU,
} from '../substmodels/mixdom';
import { mixdomTrainTarget } from '../substmodels/mixdom-train';

const DNA: Alphabet = ['A', 'C', 'G', 'T'];
const MIXDOM_PARAM_SLOTS = [MIXDOM_SLOT_FREQ, MIXDOM_SLOT_EXCH, MIXDOM_SLOT_INDEL, MIXDOM_SLOT_KAPPA, MIXDOM_SLOT_NU];

function domainQ(S: number[][], pi: number[]): DenseRateMatrix {
    const A = pi.length;
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), pi);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, S[a][b] * pi[b]);
    Q.setNegativeDiagonal();
    return Q;
}
const symExch = (u: number[]): number[][] =>
    [[0, u[0], u[1], u[2]], [u[0], 0, u[3], u[4]], [u[1], u[3], 0, u[5]], [u[2], u[4], u[5], 0]];

/** A tiny 2-domain DNA MixDom (F=1 per domain). */
function mixDomParams(): MixDomParams {
    const pi0 = [0.40, 0.20, 0.25, 0.15], pi1 = [0.15, 0.35, 0.30, 0.20];
    const S0 = symExch([1.0, 0.4, 0.8, 1.2, 0.5, 0.9]), S1 = symExch([0.6, 1.1, 0.5, 0.7, 1.3, 0.8]);
    const domains: MixDomDomain[] = [
        { insRate: 0.08, delRate: 0.12, rateMatrix: domainQ(S0, pi0), extMatrix: [[0.4]], fragDist: [1] },
        { insRate: 0.05, delRate: 0.10, rateMatrix: domainQ(S1, pi1), extMatrix: [[0.5]], fragDist: [1] },
    ];
    return { kappaMain: 0.6, domDist: [0.5, 0.5], domains };
}
const params0 = mixDomParams();
const baseParams: TKF92Params = { sub: params0.domains[0].rateMatrix, indel: { lambda: 0.08, mu: 0.12, r: 0.5 } };

const histA = (): History => parseTreeAndMSA('((A:0.3,B:0.4)X:0.2,(C:0.35,D:0.25)Y:0.2)Z;', new Map([
    ['A', 'ACGTACGA'], ['B', 'ACG-ACGT'], ['X', '********'],
    ['C', 'AGGTA-GA'], ['D', 'AGCTACGA'], ['Y', '********'], ['Z', '********'],
]) as never, DNA).history;
const histB = (): History => parseTreeAndMSA('((A:0.3,B:0.4)X:0.2,(C:0.35,D:0.25)Y:0.2)Z;', new Map([
    ['A', 'GTAC-TGA'], ['B', 'GTACATGA'], ['X', '********'],
    ['C', 'GAACGTGA'], ['D', 'GA-CGTGT'], ['Y', '********'], ['Z', '********'],
]) as never, DNA).history;

/** The base single-family MixDom-train term. */
const trainTerm = (): LogTargetTerm => mixdomTrainTarget(params0, baseParams);

describe('F2.8 Seam-1 — MixDom parameter sharing: split policy', () => {
    test('prepareOverrideSharing splits into a GLOBAL param term + a PER-FAMILY ψ term', () => {
        const { terms, globalSlots } = prepareOverrideSharing([trainTerm()]);
        // 5 MixDom parameter slots become global.
        for (const s of MIXDOM_PARAM_SLOTS) expect(globalSlots).toContain(s);
        expect(terms).toHaveLength(2);
        const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
        const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
        // Global term: the 5 param slots scoped 'global', carries the overrides.
        expect(globalTerm.stateSchema.map((s) => s.slotName).sort()).toEqual([...MIXDOM_PARAM_SLOTS].sort());
        expect(globalTerm.stateSchema.every((s) => s.scope === 'global')).toBe(true);
        expect((globalTerm.likelihoodFactorOverrides?.size ?? 0)).toBeGreaterThan(0);
        // Latent term: the ψ slot only, per-family, NO override.
        expect(latentTerm.stateSchema.map((s) => s.slotName)).toEqual([INDEL_ORDERING_SLOT]);
        expect(latentTerm.stateSchema.every((s) => s.scope === 'perFamily')).toBe(true);
        expect(latentTerm.likelihoodFactorOverrides).toBeUndefined();
        // The ψ operator (resampleOrdering) went to the latent term; the 6 param
        // operators stayed on the global term.
        expect((latentTerm.operators ?? []).map((o) => o.name)).toContain('resampleOrdering');
        expect((globalTerm.operators ?? []).some((o) => o.name === 'resampleOrdering')).toBe(false);
        expect((globalTerm.operators ?? []).length).toBeGreaterThan(0);
    });

    test('the split is exact: globalTerm.logProb + latentTerm.logProb === term.logProb', () => {
        const term = trainTerm();
        const { terms } = prepareOverrideSharing([term]);
        const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
        const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
        const rng = mersenneTwisterRNG(123);
        const h = histA();
        const extra = term.sampleInitial!(rng, { history: h, extra: new Map<string, StateSlot>() });
        const st: ChainState = { history: h, extra };
        expect(globalTerm.logProb(st) + latentTerm.logProb(st)).toBeCloseTo(term.logProb(st), 9);
        // The ψ prior is 0 (auxiliary), so the global term carries the WHOLE parameter prior.
        expect(latentTerm.logProb(st)).toBeCloseTo(0, 12);
    });
});

describe('F2.8 Seam-1 — MixDom per-family block scores under the SHARED params', () => {
    // Build the split terms.
    const term = trainTerm();
    const { terms } = prepareOverrideSharing([term]);
    const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
    const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
    const globalSlots = new Set(globalTerm.stateSchema.map((s) => s.slotName));

    // Seed: split the param slots (global) from the ψ slot (per-family).  Each
    // family gets its OWN ψ (seeded against its own history).
    const seedRng = mersenneTwisterRNG(0xABCDE);
    const fullExtraA = term.sampleInitial!(seedRng, { history: histA(), extra: new Map<string, StateSlot>() });
    const fullExtraB = term.sampleInitial!(seedRng, { history: histB(), extra: new Map<string, StateSlot>() });
    const globalExtra = new Map<string, StateSlot>();
    for (const [k, v] of fullExtraA) if (globalSlots.has(k)) globalExtra.set(k, v);   // shared params
    const psiA = new Map<string, StateSlot>([[INDEL_ORDERING_SLOT, fullExtraA.get(INDEL_ORDERING_SLOT)!]]);
    const psiB = new Map<string, StateSlot>([[INDEL_ORDERING_SLOT, fullExtraB.get(INDEL_ORDERING_SLOT)!]]);

    const families = [
        { history: histA(), extra: psiA },
        { history: histB(), extra: psiB },
    ];
    const config = { seed: 1, numIterations: 1, params: baseParams, moveWeights: {} } as never;

    // Reproduce exactly what runCoupledMultiFamilyMCMC feeds a per-family block:
    // famParams from globalExtra (the mixdom.* slots are NOT canonical TKF92, so
    // famParams === baseParams), the GLOBAL override operator-stripped + the local
    // ψ term, the shared param slots merged into the block's bound extra.
    function blockDataLL(g: Map<string, StateSlot>, f: number): Promise<number> {
        const famParams = tkf92ParamsFromState(g, baseParams);
        const blockTerms: LogTargetTerm[] = [
            { ...globalTerm, operators: [], collectionOperators: [] },
            latentTerm,
        ];
        const overrideSlots = new Map<string, StateSlot>();
        for (const k of globalSlots) { const v = g.get(k); if (v) overrideSlots.set(k, v); }
        const blockResume = mergedExtra(overrideSlots, families[f].extra);
        const { targetConfig } = buildTargetConfig(blockTerms, undefined);
        return makeTargetLogLikelihood(famParams, bindExtra(targetConfig, blockResume))(families[f].history);
    }

    test('block data-LL EQUALS the global-sweep data-LL for every family (one joint target)', async () => {
        // The global sweep scores all terms (global override + per-family latent).
        const { targetConfig } = buildTargetConfig([globalTerm, latentTerm], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [globalTerm], targetConfig);
        const sweepLL = await sweep.familyDataLogLik(globalExtra);
        for (let f = 0; f < families.length; f++) {
            const blockLL = await blockDataLL(globalExtra, f);
            expect(blockLL).toBeCloseTo(sweepLL[f], 9);
        }
    });

    test('the shared params genuinely drive the block LL (perturbing κ_main changes both families)', async () => {
        const base0 = await Promise.all(families.map((_, f) => blockDataLL(globalExtra, f)));
        const g2 = new Map(globalExtra);
        const kap = (g2.get(MIXDOM_SLOT_KAPPA)!.value as number[]).slice();
        g2.set(MIXDOM_SLOT_KAPPA, { kind: 'RealArray', value: [Math.min(0.95, kap[0] + 0.3)] });
        // Also perturb a per-domain frequency so the substitution factor moves.
        const fr = (g2.get(MIXDOM_SLOT_FREQ)!.value as number[]).slice();
        const total = fr[0] + fr[1]; fr[0] = total * 0.8; fr[1] = total * 0.2;
        g2.set(MIXDOM_SLOT_FREQ, { kind: 'RealArray', value: fr });
        const pert = await Promise.all(families.map((_, f) => blockDataLL(g2, f)));
        for (let f = 0; f < families.length; f++) expect(Math.abs(pert[f] - base0[f])).toBeGreaterThan(1e-6);
    });
});
