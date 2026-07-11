/**
 * Site-heterogeneous MutSel (MutSel-CAT, `\secref{mutselsites}`) — the K=1 bit-identical
 * reduction to the global MutSel substitution factor, plugin wiring, and the mixture
 * bookkeeping.  The (z, w) Gibbs + fitness-slide detailed balance is validated separately in
 * `_stat_db_mutsel_sites.test.ts`.
 */
import {
    mutSelSitesPrior, mutselBlockSizes, readMutselClass, mutSelSitesClassPosterior,
    SITE_MUTSEL_CLASS_SLOT, SITE_MUTSEL_WEIGHT_SLOT, SITE_MUTSEL_FITNESS_SLOT,
} from '../substmodels/mutsel-sites';
import { mutSelPrior, AA_ORDER, N_AMINO_ACIDS, N_SENSE_CODONS } from '../substmodels/mutsel';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { chainStateFromHistory, ChainState, StateSlot } from '../priors';
import { seededRNG } from '../rng';

const NUC = [0.3, 0.2, 0.2, 0.3];

function codonHistory() {
    const newick = '((A:0.3,B:0.3)P:0.2,C:0.4)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAAATGCT'], ['B', 'AAGAACGCC'], ['C', 'AATAAAGCA'],
        ['P', '*********'], ['R', '*********'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

/** A length-20 fitness vector with a couple of non-zero coordinates. */
function someFitness(): number[] {
    const F = Array(N_AMINO_ACIDS).fill(0);
    F[AA_ORDER.indexOf('K')] = 1.3; F[AA_ORDER.indexOf('N')] = -0.7; F[AA_ORDER.indexOf('G')] = 0.5;
    return F;
}

describe('MutSel-CAT — K=1 bit-identical reduction to global MutSel (\\secref{mutselsites})', () => {
    it('the K=1 mixture substitution override equals the global MutSel override (same fitness)', async () => {
        const F = someFitness();
        const h = codonHistory();

        // Global MutSel override.
        const global = mutSelPrior({ nucFreqs: NUC, initialKappa: 2 });
        const globalOverride = global.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const globalLL = await globalOverride(h, {} as any, new Map([['mutsel.fitness', { kind: 'RealArray', value: F }]]) as any);

        // K=1 MutSel-CAT override with the single profile = F.
        const sites = mutSelSitesPrior({ numClasses: 1, nucFreqs: NUC, kappa: 2 });
        const sitesOverride = sites.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const extra = new Map<string, StateSlot>([
            [SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: [1] }],
            [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: [...F] }],
        ]);
        const sitesLL = await sitesOverride(h, {} as any, extra as any);

        expect(sitesLL).toBe(globalLL);   // Object.is: same root, same BuildMSA order, same Q
    });
});

describe('MutSel-CAT — plugin wiring', () => {
    it('owns the three site-mixture slots', () => {
        const t = mutSelSitesPrior({ numClasses: 3 });
        expect(t.stateSchema.map(s => s.slotName).sort()).toEqual(
            [SITE_MUTSEL_CLASS_SLOT, SITE_MUTSEL_FITNESS_SLOT, SITE_MUTSEL_WEIGHT_SLOT].sort());
        expect(t.name).toBe('mutselSites');
    });

    it('sampleInitial seeds uniform weights + K zeroed profiles + all-class-0 assignment', () => {
        const K = 3;
        const t = mutSelSitesPrior({ numClasses: K });
        const m = t.sampleInitial(seededRNG(1), chainStateFromHistory(codonHistory()));
        expect((m.get(SITE_MUTSEL_WEIGHT_SLOT)!.value as number[])).toEqual([1 / K, 1 / K, 1 / K]);
        expect((m.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[]).length).toBe(K * N_AMINO_ACIDS);
        expect((m.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[]).every(v => v === 0)).toBe(true);
        expect((m.get(SITE_MUTSEL_CLASS_SLOT)!.value as Map<string, string>).size).toBe(0);
    });

    it('exposes the reassign / weight / fitness operators with the right kinds', () => {
        const t = mutSelSitesPrior({ numClasses: 2 });
        const byName = new Map(t.operators.map(o => [o.name, o]));
        expect(byName.get('siteMutsel.reassignGibbs')!.kind).toBe('gibbs');
        expect(byName.get('siteMutsel.weightGibbs')!.kind).toBe('gibbs');
        expect(byName.get('siteMutsel.fitnessSlide')!.kind).toBe('mh');
    });

    it('mutselBlockSizes is FULL-length-K including zero-count classes', () => {
        const h = codonHistory();
        const ctx = buildClusterContext(h);
        const cls = new Map<string, number>();
        // put every column in class 1 of K=3
        for (const col of ctx.msa) cls.set(ctx.colHash.get(col)!, 1);
        const n = mutselBlockSizes(cls, ctx, 3);
        expect(n.length).toBe(3);
        expect(n[0]).toBe(0); expect(n[2]).toBe(0);
        expect(n[1]).toBe(ctx.msa.length);
    });

    it('the fitness slide moves exactly one (class, free-AA) coordinate, reference fixed, logHR 0', () => {
        const K = 2;
        const t = mutSelSitesPrior({ numClasses: K, referenceAA: 'A' });
        const op = t.operators.find(o => o.name === 'siteMutsel.fitnessSlide')!;
        const st: ChainState = { history: codonHistory(), extra: new Map<string, StateSlot>([
            [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: Array(K * N_AMINO_ACIDS).fill(0) }],
        ]) };
        const { proposed, logHR } = op.propose(st, seededRNG(5));
        expect(logHR).toBe(0);
        const flat = proposed.extra.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[];
        const moved = flat.map((v, i) => (v !== 0 ? i : -1)).filter(i => i >= 0);
        expect(moved.length).toBe(1);
        // The reference amino acid (A, index 0) must be 0 in every profile.
        for (let k = 0; k < K; k++) expect(flat[k * N_AMINO_ACIDS + AA_ORDER.indexOf('A')]).toBe(0);
        // Input state not mutated.
        expect((st.extra.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[]).every(v => v === 0)).toBe(true);
    });

    it('the per-site class posterior returns a soft label in [0, K-1] per column', () => {
        const K = 2;
        const h = codonHistory();
        const profiles = [Array(N_AMINO_ACIDS).fill(0), someFitness()];
        const st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: [0.5, 0.5] }],
            [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: [...profiles[0], ...profiles[1]] }],
        ]) };
        const post = mutSelSitesClassPosterior(st, { numClasses: K, nucFreqs: NUC, kappa: 2, fallbackProfiles: profiles });
        const ctx = buildClusterContext(h);
        expect(post.size).toBe(ctx.msa.length);
        for (const v of post.values()) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(K - 1); }
    });

    it('readMutselClass round-trips a StringMap assignment', () => {
        const extra = new Map<string, StateSlot>([
            [SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: new Map([['k0', '2'], ['k1', '0']]) }],
        ]);
        const m = readMutselClass(extra);
        expect(m.get('k0')).toBe(2); expect(m.get('k1')).toBe(0);
    });

    it('rejects a non-positive K', () => {
        expect(() => mutSelSitesPrior({ numClasses: 0 })).toThrow(/numClasses/);
    });
});
