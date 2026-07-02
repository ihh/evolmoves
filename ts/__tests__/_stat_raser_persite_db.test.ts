/**
 * RASER per-site ν — detailed-balance validation of the per-site reassignment + conjugate weight
 * Gibbs (`\secref{raserpersite}`).  Because the ν-grid is FIXED and finite, the exact 2-column
 * posterior over the class pair (z_0, z_1) is CLOSED FORM (no Monte-Carlo reference) — the SAME
 * proof-grade reference as codon site-ω (`_stat_codon_site_omega_db.test.ts`), model-agnostic
 * (only δ, G, and a=b enter the weight expectation; the model enters only through f_h):
 *
 *   P(z_0=a, z_1=b) ∝ E_w[w_a w_b] · f_0(ω_a) · f_1(ω_b),
 *   E_w[w_a w_b] = (δ + 1[a=b])·δ / (Gδ·(Gδ+1))   under  w ~ Dir(δ·1_G),
 *   f_h(g) = exp(ColumnLogProb(col_h | Q^{(g)})),   Q^{(g)} = buildRaserCompoundQ(ν_g).
 *
 * The augmented (z, w) Gibbs sampler must reproduce this z-marginal.
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { buildRaserCompoundQ, raserPrior } from '../substmodels/raser';
import { raserPerSitePrior, buildRaserPerSiteConfig, SITE_NU_CLASS_SLOT, SITE_NU_WEIGHT_SLOT, readNuClass } from '../substmodels/raser-persite';
import { yangGammaRates } from '../substmodels/gamma';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const DNA = ['A', 'C', 'G', 'T'];
function jc69(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
}
const base = (): TKF92Params => ({ sub: jc69(), indel: { lambda: 0.1, mu: 0.12, r: 0.4 } });

// 3-taxon, 2-codon-length DNA fixture (each column carries variation ⇒ ν affects the LL).
function dna2col() {
    const newick = '((A:0.5,B:0.5)P:0.3,C:0.6)R;';
    const rows = new Map<string, string>([['A', 'AC'], ['B', 'GC'], ['C', 'AT'], ['P', '**'], ['R', '**']]);
    return parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
}

describe('RASER per-site ν (z, w) Gibbs — detailed balance (\\secref{raserpersite})', () => {
    it('the reassign + conjugate-weight Gibbs reproduce the exact closed-form class-pair posterior', () => {
        const h = dna2col();
        const ctx = buildClusterContext(h);
        const grid = [0, 1.5, 5.0], G = grid.length, delta = 1, m = 3, alpha = 0.6;
        const cols = ctx.msa;
        expect(cols.length).toBe(2);

        // --- closed-form reference: f_h(g) then the 9-cell joint ----------------------
        const logf: number[][] = [[], []];
        for (let g = 0; g < G; g++) {
            const Q = buildRaserCompoundQ(jc69(), yangGammaRates(m, alpha), grid[g], new Array(m).fill(1 / m));
            const pf = precomputeFelsensteinParams(Q, h.branchLength, h.tree, ctx.root);
            for (let hIdx = 0; hIdx < 2; hIdx++) logf[hIdx][g] = ColumnLogProb(ColumnResidues(cols[hIdx], h.seqs), cols[hIdx], h.tree, pf, ctx.root);
        }
        const Ew = (a: number, b: number) => (delta + (a === b ? 1 : 0)) * delta / (G * delta * (G * delta + 1));
        const joint: number[][] = [];
        let Z = 0;
        for (let a = 0; a < G; a++) { joint[a] = []; for (let b = 0; b < G; b++) { const p = Ew(a, b) * Math.exp(logf[0][a] + logf[1][b]); joint[a][b] = p; Z += p; } }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) joint[a][b] /= Z;

        // --- the augmented (z, w) Gibbs sampler ----------------------------------------
        const term = raserPerSitePrior(base(), { nuGrid: grid, gammaK: m, gammaAlpha: alpha, dirichletConc: delta });
        const reassign = term.operators.find(o => o.name === 'siteNu.reassignGibbs')!;
        const weight = term.operators.find(o => o.name === 'siteNu.weightGibbs')!;
        const key0 = ctx.colHash.get(cols[0])!, key1 = ctx.colHash.get(cols[1])!;
        const rng = mersenneTwisterRNG(20260702);
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [SITE_NU_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [SITE_NU_WEIGHT_SLOT, { kind: 'RealArray', value: [1 / G, 1 / G, 1 / G] }],
        ]) };
        const ITERS = 30_000, BURN = 2_000;
        const emp: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        let kept = 0;
        for (let it = 0; it < ITERS; it++) {
            st = weight.propose(st, rng).proposed;       // w | z ~ Dir(δ+n)
            st = reassign.propose(st, rng).proposed;     // z | w
            if (it >= BURN) {
                const z = readNuClass(st.extra);
                emp[z.get(key0) ?? 0][z.get(key1) ?? 0] += 1; kept += 1;
            }
        }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) emp[a][b] /= kept;

        // Compare the full 9-cell joint (total-variation) + the diagonal P(z_0=z_1).
        let tv = 0, empSame = 0, refSame = 0, maxCell = 0;
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) { tv += Math.abs(emp[a][b] - joint[a][b]); maxCell = Math.max(maxCell, joint[a][b]); if (a === b) { empSame += emp[a][b]; refSame += joint[a][b]; } }
        expect(maxCell).toBeLessThan(0.97);          // non-degenerate (not all mass in one cell)
        expect(0.5 * tv).toBeLessThan(0.02);
        expect(Math.abs(empSame - refSame)).toBeLessThan(0.02);
    });
});
