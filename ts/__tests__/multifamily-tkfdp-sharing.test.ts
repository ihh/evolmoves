/**
 * F2.8 Seam-1 — cross-family sharing of the TKF-DP coevolution OVERRIDE.
 *
 * TKF-DP is the MIXED-scope case authored as ONE term that owns the global Potts
 * H (`cluster.pottsMatrix`), the per-family column partition (`column.partition`),
 * and the per-family CRP concentration (`cluster.alphaZ`), plus the
 * substitution+coupling overrides + onHistoryProposed (column-changing repair) +
 * realignDecoupledFactors.  `prepareOverrideSharing` splits it into a GLOBAL term
 * (Potts H + the overrides/hooks + the Potts-H prior, counted once) and a
 * PER-FAMILY latent term (column.partition + cluster.alphaZ + the reassign/α_z
 * ops + the CRP + α_z prior).
 *
 * DB SAFETY: ONLY the Potts H is shared.  α_z stays PER-FAMILY because the CRP
 * partition prior `crpLogDensity(C_f | α_z)` depends on it — a shared α_z would
 * make the global accept miss the Σ_f CRP-prior change (the global accept sums
 * data-LL + a once-counted global prior, not per-family priors).  The Potts H is
 * safe to share: it enters the global accept ONLY through the data override, and
 * its N(0,σ_H) prior is a pure function of the single global slot.
 *
 * DB-load-bearing check (mirrors `multifamily-override-seam1.test.ts`): the
 * per-family BLOCK data-LL == the family's GLOBAL-SWEEP contribution to < 1e-9,
 * and the split is exact (globalTerm.logProb + latentTerm.logProb == term.logProb).
 */
import { buildCoupledGlobalTarget } from '../multifamily-mcmc';
import { prepareOverrideSharing } from '../multifamily-override-sharing';
import { buildTargetConfig, bindExtra } from '../mcmc-runner';
import { makeTargetLogLikelihood } from '../mcmc';
import { tkf92ParamsFromState, TKF92Params } from '../tkf';
import { mergedExtra, LogTargetTerm, StateSlot, ChainState, emptyExtraState } from '../priors';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { seededRNG } from '../rng';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { buildClusterContext, pairClusterId } from '../cluster/cluster-likelihood';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
const POTTS_SLOT = 'cluster.pottsMatrix';
const PARTITION_SLOT = 'column.partition';
const ALPHAZ_SLOT = 'cluster.alphaZ';

function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
    Q.setNegativeDiagonal();
    return Q;
}
const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);   // K_c = 2
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const L = 24;
const histA = (): History => parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', new Map<string, string>([
    ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
    ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
]) as never, dna).history;
const histB = (): History => parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', new Map<string, string>([
    ['A', 'TGCATGCATGCATGCATGCATGCA'], ['B', 'TGCATGCATGCATGGATGCATGCA'],
    ['C', 'TGCAAGCATGCATGCATGGATGCA'], ['D', 'TGCATGGATGCATGCATGCATCCA'],
    ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
]) as never, dna).history;

/** A non-zero Potts H so the shared coupling genuinely drives the override. */
const initH = [[0, -1.5, 0, 0], [-1.5, 0, 0, 0], [0, 0, 0, 0.8], [0, 0, 0.8, 0]];
const trainTerm = (): LogTargetTerm => columnCRPCap2Prior(base, { initH, alphaZWeight: 1 });

/** A partition that PAIRS columns 0 and 5 of a history (full-presence, gap-free). */
function pairedPartition(h: History): Map<string, string> {
    const ctx = buildClusterContext(h);
    const h0 = ctx.colHash.get(ctx.msa[0])!;
    const h5 = ctx.colHash.get(ctx.msa[5])!;
    const cid = pairClusterId(h0, h5);
    return new Map<string, string>([[h0, cid], [h5, cid]]);
}

describe('F2.8 Seam-1 — TKF-DP coevolution sharing: split policy', () => {
    test('prepareOverrideSharing splits into a GLOBAL Potts-H term + a PER-FAMILY partition/α_z term', () => {
        const { terms, globalSlots } = prepareOverrideSharing([trainTerm()]);
        // ONLY the Potts H is global (α_z stays per-family — DB safety).
        expect(globalSlots).toEqual([POTTS_SLOT]);
        expect(terms).toHaveLength(2);
        const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
        const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
        expect(globalTerm.stateSchema.map((s) => s.slotName)).toEqual([POTTS_SLOT]);
        expect(globalTerm.stateSchema.every((s) => s.scope === 'global')).toBe(true);
        expect((globalTerm.likelihoodFactorOverrides?.size ?? 0)).toBeGreaterThan(0);
        expect(latentTerm.stateSchema.map((s) => s.slotName).sort()).toEqual([ALPHAZ_SLOT, PARTITION_SLOT].sort());
        expect(latentTerm.stateSchema.every((s) => s.scope === 'perFamily')).toBe(true);
        expect(latentTerm.likelihoodFactorOverrides).toBeUndefined();
        // The reassign + α_z-slice ops went to the latent term; the Potts slide stayed global.
        const latentOps = (latentTerm.operators ?? []).map((o) => o.name);
        expect(latentOps).toContain('cluster.reassignColumns');
        expect(latentOps).toContain('cluster.alphaZSlice');
        expect((globalTerm.operators ?? []).map((o) => o.name)).toContain('cluster.pottsSlide');
        expect((globalTerm.operators ?? []).some((o) => o.name === 'cluster.reassignColumns')).toBe(false);
    });

    test('the split is exact: globalTerm.logProb + latentTerm.logProb === term.logProb', () => {
        const term = trainTerm();
        const { terms } = prepareOverrideSharing([term]);
        const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
        const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
        const h = histA();
        const extra = term.sampleInitial(seededRNG(7), { history: h, extra: emptyExtraState() });
        // Use a PAIRED partition + a moved α_z so every prior piece is non-trivial.
        extra.set(PARTITION_SLOT, { kind: 'StringMap', value: pairedPartition(h) });
        extra.set(ALPHAZ_SLOT, { kind: 'RealArray', value: [1.7] });
        const st: ChainState = { history: h, extra };
        expect(globalTerm.logProb(st) + latentTerm.logProb(st)).toBeCloseTo(term.logProb(st), 9);
        // The GLOBAL prior is the Potts-H prior ONLY — independent of the partition / α_z.
        const st2: ChainState = { history: h, extra: new Map(extra) };
        st2.extra.set(PARTITION_SLOT, { kind: 'StringMap', value: new Map() }); // singletons
        st2.extra.set(ALPHAZ_SLOT, { kind: 'RealArray', value: [3.3] });
        expect(globalTerm.logProb(st2)).toBeCloseTo(globalTerm.logProb(st), 9);
    });
});

describe('F2.8 Seam-1 — TKF-DP per-family block scores under the SHARED Potts H', () => {
    const term = trainTerm();
    const { terms } = prepareOverrideSharing([term]);
    const globalTerm = terms.find((t) => t.name.endsWith('.params'))!;
    const latentTerm = terms.find((t) => t.name.endsWith('.latent'))!;
    const globalSlots = new Set(globalTerm.stateSchema.map((s) => s.slotName));

    // Per-family latent extra: each family PAIRS its own columns 0/5 + its own α_z.
    const hA = histA(), hB = histB();
    const latentA = new Map<string, StateSlot>([
        [PARTITION_SLOT, { kind: 'StringMap', value: pairedPartition(hA) }],
        [ALPHAZ_SLOT, { kind: 'RealArray', value: [1.2] }],
    ]);
    const latentB = new Map<string, StateSlot>([
        [PARTITION_SLOT, { kind: 'StringMap', value: pairedPartition(hB) }],
        [ALPHAZ_SLOT, { kind: 'RealArray', value: [0.8] }],
    ]);
    const families = [{ history: hA, extra: latentA }, { history: hB, extra: latentB }];
    // The shared Potts H lives once in the global extra.
    const fullSeed = term.sampleInitial(seededRNG(11), { history: hA, extra: emptyExtraState() });
    const globalExtra = new Map<string, StateSlot>([[POTTS_SLOT, fullSeed.get(POTTS_SLOT)!]]);
    const config = { seed: 1, numIterations: 1, params: base, moveWeights: {} } as never;

    function blockDataLL(g: Map<string, StateSlot>, f: number): Promise<number> {
        const famParams = tkf92ParamsFromState(g, base);  // mixdom/cluster slots ignored ⇒ === base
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
        const { targetConfig } = buildTargetConfig([globalTerm, latentTerm], undefined);
        const sweep = buildCoupledGlobalTarget(families, config, [globalTerm], targetConfig);
        const sweepLL = await sweep.familyDataLogLik(globalExtra);
        for (let f = 0; f < families.length; f++) {
            const blockLL = await blockDataLL(globalExtra, f);
            expect(blockLL).toBeCloseTo(sweepLL[f], 9);
        }
    });

    test('the shared Potts H genuinely drives the block LL (a different H changes both families)', async () => {
        const base0 = await Promise.all(families.map((_, f) => blockDataLL(globalExtra, f)));
        // Flip the sign / magnitude of the coupling so the paired-column score moves.
        const g2 = new Map(globalExtra);
        const H = (g2.get(POTTS_SLOT)!.value as number[]).slice();
        for (let i = 0; i < H.length; i++) H[i] = H[i] === 0 ? 0 : -2.2;
        g2.set(POTTS_SLOT, { kind: 'RealArray', value: H });
        const pert = await Promise.all(families.map((_, f) => blockDataLL(g2, f)));
        for (let f = 0; f < families.length; f++) expect(Math.abs(pert[f] - base0[f])).toBeGreaterThan(1e-6);
    });
});
