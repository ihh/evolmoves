/**
 * S0 codon site-ω selection mixture (`\secref{codonsiteomega}`) — the FUBAR-style per-site ω
 * mixture over GY94 matrices.  Correctness backbone: the M0 REDUCTION — a single-cell grid with
 * all columns in class 0 makes the 'substitution-felsenstein' override BIT-IDENTICAL to
 * `computeLogSub(history, buildGY94RateMatrix(ω,κ,freqs))` (the Goldman-Yang M0 factor).
 */
import { parseTreeAndMSA } from '../history';
import { STANDARD_CODON_ORDER, codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { computeLogSub } from '../mcmc';
import {
    codonSiteOmegaPrior, defaultOmegaGrid, readOmegaClass, omegaBlockSizes, SITE_OMEGA_CLASS_SLOT, SITE_OMEGA_WEIGHT_SLOT,
} from '../substmodels/codon-site-omega';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { StateSlot } from '../priors';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);

function codonHistory() {
    const newick = '((A:0.3,B:0.3)P:0.2,C:0.4)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTAAAGGG'], ['B', 'TTCAAAGGG'], ['C', 'TTGAATGGG'],
        ['P', '*********'], ['R', '*********'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('codon site-ω — wiring + grid', () => {
    it('owns the two slots; sampleInitial seeds all-class-0 + uniform weights', () => {
        const t = codonSiteOmegaPrior({ codonFreqs: uniform(), gridSize: 4 });
        expect(t.name).toBe('codonSiteOmega');
        expect(t.stateSchema.map(s => s.slotName)).toEqual([SITE_OMEGA_CLASS_SLOT, SITE_OMEGA_WEIGHT_SLOT]);
        expect(t.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);
        expect(t.operators.map(o => o.name).sort()).toEqual(['siteOmega.reassignGibbs', 'siteOmega.weightGibbs']);
        const init = t.sampleInitial(undefined as any, undefined as any);
        expect((init.get(SITE_OMEGA_CLASS_SLOT)!.value as Map<string, string>).size).toBe(0);
        expect(init.get(SITE_OMEGA_WEIGHT_SLOT)!.value as number[]).toEqual([0.25, 0.25, 0.25, 0.25]);
    });

    it('defaultOmegaGrid spans (0,1] plus a positive-selection cell at 2.0', () => {
        const g = defaultOmegaGrid(4);
        expect(g.length).toBe(4);
        expect(g[g.length - 1]).toBe(2.0);          // ω>1 class
        expect(g.slice(0, 3).every(x => x > 0 && x <= 1)).toBe(true);
    });

    it('omegaBlockSizes is FULL length-G (including zero-count cells) and sums to #columns', () => {
        const h = codonHistory();
        const ctx = buildClusterContext(h);
        // all columns class 0 by default:
        const n0 = omegaBlockSizes(new Map(), ctx, 3);
        expect(n0.length).toBe(3);
        expect(n0[0]).toBe(ctx.msa.length);
        expect(n0[1]).toBe(0); expect(n0[2]).toBe(0);
        expect(n0.reduce((a, b) => a + b, 0)).toBe(ctx.msa.length);
    });
});

describe('codon site-ω — M0 REDUCTION bit-check (\\secref{codonsiteomega})', () => {
    it('single-cell grid + all-class-0 ⇒ override == computeLogSub(GY94 Q)', async () => {
        const h = codonHistory();
        for (const [omega, kappa] of [[0.33, 2.4], [1.0, 2.0], [2.5, 3.1]]) {
            const t = codonSiteOmegaPrior({ codonFreqs: uniform(), kappa, omegaGrid: [omega], normalize: true });
            const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
            // all columns in cell 0 (empty StringMap), weights [1]
            const extra = new Map<string, StateSlot>([
                [SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
                [SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [1] }],
            ]);
            const viaOverride = await override(h, {} as any, extra);
            const direct = computeLogSub(h, buildGY94RateMatrix(omega, kappa, uniform(), true));
            expect(viaOverride).toBeCloseTo(direct, 12);
        }
    });

    it('a two-cell grid with a column assigned to cell 1 differs from all-cell-0', async () => {
        const h = codonHistory();
        const t = codonSiteOmegaPrior({ codonFreqs: uniform(), kappa: 2, omegaGrid: [0.2, 3.0] });
        const override = t.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const ctx = buildClusterContext(h);
        const key = ctx.colHash.get(ctx.msa[0])!;
        const all0 = await override(h, {} as any, new Map<string, StateSlot>([[SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map() }], [SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [0.5, 0.5] }]]));
        const one1 = await override(h, {} as any, new Map<string, StateSlot>([[SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map([[key, '1']]) }], [SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [0.5, 0.5] }]]));
        expect(all0).not.toBeCloseTo(one1, 6);
        // sanity: readOmegaClass round-trips the assignment
        expect(readOmegaClass(new Map<string, StateSlot>([[SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map([[key, '1']]) }]])).get(key)).toBe(1);
    });
});
