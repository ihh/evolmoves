/**
 * RASER per-site ν (`\secref{raserpersite}`) — the per-column switching-rate mixture + the
 * shift-branch report decoder.  Correctness backbone:
 *   - G=1 single-cell (ν₀>0) ⇒ the subOverride is VALUE-bit-identical to the global-ν v1 override;
 *   - every column pinned to cell g ⇒ subOverride = the single-generator Felsenstein sum at ν_g;
 *   - `nuBlockSizes` is FULL length-G including zero-count cells;
 *   - the ν=0 cell ⇒ P(shift)=0 on every branch, and a ν>0 cell ⇒ switches DO appear — the
 *     contrast pins that the class is decoded with A (base alphabet size), NOT blockSize=m·A
 *     (which would make every symbol decode to class 0 ⇒ P(shift)≡0 at BOTH ν's).
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { yangGammaRates } from '../substmodels/gamma';
import { buildRaserCompoundQ, raserPrior } from '../substmodels/raser';
import {
    raserPerSitePrior, buildRaserPerSiteConfig, nuBlockSizes, defaultNuGrid,
    raserShiftReportSample, raserPerSiteNuPosterior, SITE_NU_CLASS_SLOT, SITE_NU_WEIGHT_SLOT, readNuClass,
} from '../substmodels/raser-persite';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const DNA = ['A', 'C', 'G', 'T'];
function jc69(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
}
function dnaHistory() {
    const newick = '((A:0.4,B:0.4)P:0.2,C:0.5)R;';
    const rows = new Map<string, string>([['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'AGGTTC'], ['P', '******'], ['R', '******']]);
    return parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
}
const base = (): TKF92Params => ({ sub: jc69(), indel: { lambda: 0.1, mu: 0.12, r: 0.4 } });

/** Sum ColumnLogProb over the columns under one compound generator at ν. */
function singleGenSum(h: ReturnType<typeof dnaHistory>, nu: number, m: number, alpha: number): number {
    const ctx = buildClusterContext(h);
    const Q = buildRaserCompoundQ(jc69(), yangGammaRates(m, alpha), nu, new Array(m).fill(1 / m));
    const pf = precomputeFelsensteinParams(Q, h.branchLength, h.tree, ctx.root);
    let s = 0; for (const col of ctx.msa) s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, ctx.root); return s;
}

describe('RASER per-site ν — mixture term (\\secref{raserpersite})', () => {
    it('G=1 single-cell (ν₀>0) subOverride is VALUE-bit-identical to the global-ν v1 override', async () => {
        const h = dnaHistory();
        const nu0 = 1.3;
        const perSite = raserPerSitePrior(base(), { nuGrid: [nu0], gammaK: 4, gammaAlpha: 1 });
        const v1 = raserPrior(base(), { gammaK: 4, gammaAlpha: 1 });
        const extra = new Map<string, StateSlot>([
            [SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: new Map() }],       // all cell 0 = ν₀
            [SITE_NU_WEIGHT_SLOT, { kind: 'RealArray', value: [1] }],
        ]);
        const v1extra = new Map<string, StateSlot>([['raser.nu', { kind: 'RealArray', value: [nu0] }]]);
        const a = await perSite.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, extra);
        const b = await v1.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, v1extra);
        expect(a).toBe(b);   // bit-identical (same buildRaserCompoundQ + same ctx.msa + same Felsenstein path)
    });

    it('every column pinned to cell g ⇒ subOverride = single-generator Felsenstein sum at ν_g', async () => {
        const h = dnaHistory();
        const grid = [0, 0.7, 2.5], m = 3, alpha = 0.8;
        const term = raserPerSitePrior(base(), { nuGrid: grid, gammaK: m, gammaAlpha: alpha });
        const ctx = buildClusterContext(h);
        for (let g = 0; g < grid.length; g++) {
            const nuClass = new Map<string, string>();
            for (const col of ctx.msa) nuClass.set(ctx.colHash.get(col)!, String(g));
            const extra = new Map<string, StateSlot>([[SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: nuClass }]]);
            const via = await term.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, extra);
            expect(via).toBeCloseTo(singleGenSum(h, grid[g], m, alpha), 9);
        }
    });

    it('nuBlockSizes is FULL length-G including zero-count cells', () => {
        const h = dnaHistory();
        const ctx = buildClusterContext(h);
        const nuClass = new Map<string, number>();
        // put first column in cell 2, rest in cell 0
        const keys = ctx.msa.map(c => ctx.colHash.get(c)!);
        nuClass.set(keys[0], 2);
        const n = nuBlockSizes(nuClass, ctx, 4);
        expect(n.length).toBe(4);
        expect(n[2]).toBe(1);
        expect(n[0]).toBe(keys.length - 1);
        expect(n[1]).toBe(0); expect(n[3]).toBe(0);
    });

    it('defaultNuGrid: cell 0 is ν=0 (static-rate) then geometric switching rates', () => {
        expect(defaultNuGrid(1)).toEqual([0]);
        expect(defaultNuGrid(4)).toEqual([0, 0.5, 1, 2]);
    });

    it('term owns site.nuClass + siteNu.weights, the two gibbs ops, and the substitution override', () => {
        const term = raserPerSitePrior(base(), { gridSize: 4 });
        expect(term.name).toBe('raserPerSite');
        expect(term.stateSchema.map(s => s.slotName)).toEqual([SITE_NU_CLASS_SLOT, SITE_NU_WEIGHT_SLOT]);
        expect(term.operators.map(o => o.name)).toEqual(['siteNu.reassignGibbs', 'siteNu.weightGibbs']);
        expect(term.operators.every(o => o.kind === 'gibbs')).toBe(true);
        expect(term.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);
    });
});

describe('RASER per-site ν — shift-branch report decoder (\\secref{raserpersite})', () => {
    it('ν=0 cell ⇒ P(shift)=0 on every branch; ν>0 cell ⇒ switches appear (pins augSymToClass with A, not m·A)', () => {
        const h = dnaHistory();
        const cfg = buildRaserPerSiteConfig(base(), { gammaK: 3, nuGrid: [0, 6.0] });
        const ctx = buildClusterContext(h);
        const rng = mersenneTwisterRNG(20260702);

        const allInCell = (g: number) => {
            const m = new Map<string, string>();
            for (const col of ctx.msa) m.set(ctx.colHash.get(col)!, String(g));
            return new Map<string, StateSlot>([[SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: m }]]);
        };
        const maxSwitch = (rep: Map<string, Map<number, number>>) => {
            let mx = 0; for (const bs of rep.values()) for (const p of bs.values()) mx = Math.max(mx, p); return mx;
        };

        // ν=0 (cell 0): the compound Q is block-diagonal ⇒ the class never changes down a column.
        const rep0 = raserShiftReportSample(cfg, h, allInCell(0), rng, 16);
        expect(maxSwitch(rep0)).toBeLessThan(1e-6);

        // ν=6 (cell 1): rapid switching ⇒ endpoint class-changes DO appear (≈ 1−1/m at high ν).
        // If the decode used blockSize=m·A instead of A, EVERY symbol would be class 0 ⇒ still 0 here.
        const rep1 = raserShiftReportSample(cfg, h, allInCell(1), rng, 16);
        expect(maxSwitch(rep1)).toBeGreaterThan(0.1);
    });

    it('per-site ν̄ posterior: weight on the ν=0 cell pulls ν̄ toward 0; P(ν>0) tracks the non-static weight', () => {
        const h = dnaHistory();
        const cfg = buildRaserPerSiteConfig(base(), { gammaK: 3, nuGrid: [0, 1.0, 4.0] });
        // Weights all on cell 0 (ν=0) ⇒ ν̄≈0 and P(ν>0)≈0 for every site.
        const extra0 = new Map<string, StateSlot>([[SITE_NU_WEIGHT_SLOT, { kind: 'RealArray', value: [0.98, 0.01, 0.01] }]]);
        const post = raserPerSiteNuPosterior(cfg, h, extra0);
        for (const v of post.nuMean.values()) expect(v).toBeLessThan(0.5);
        for (const v of post.pShifting.values()) expect(v).toBeLessThan(0.5);
        // sanity: posterior maps cover every column
        const ctx = buildClusterContext(h);
        expect(post.nuMean.size).toBe(ctx.msa.length);
    });
});
