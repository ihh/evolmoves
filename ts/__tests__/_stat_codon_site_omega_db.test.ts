/**
 * S0 codon site-ω — detailed-balance validation of the per-site reassignment + conjugate
 * weight Gibbs (`\secref{codonsiteomega}`).  Because the ω-grid is FIXED and finite, the exact
 * 2-column posterior over the class pair (z_0, z_1) is CLOSED FORM (no Monte-Carlo reference,
 * stronger than CAT's):
 *
 *   P(z_0=a, z_1=b) ∝ E_w[w_a w_b] · f_0(ω_a) · f_1(ω_b),
 *   E_w[w_a w_b] = (δ + 1[a=b])·δ / (Gδ·(Gδ+1))   under  w ~ Dir(δ·1_G),
 *   f_h(ω_g) = exp(ColumnLogProb(col_h | Q(ω_g))).
 *
 * The augmented (z, w) Gibbs sampler must reproduce this z-marginal.
 */
import { parseTreeAndMSA } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { codonSiteOmegaPrior, SITE_OMEGA_CLASS_SLOT, SITE_OMEGA_WEIGHT_SLOT, readOmegaClass } from '../substmodels/codon-site-omega';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { ChainState, StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);

// 3-taxon, 2-codon fixture (each column has a nonsynonymous change on C).
function codon2col() {
    const newick = '((A:0.5,B:0.5)P:0.3,C:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTAAA'], ['B', 'TTCAAA'], ['C', 'TTGAAT'], ['P', '******'], ['R', '******'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('codon site-ω (z, w) Gibbs — detailed balance (\\secref{codonsiteomega})', () => {
    it('the reassign + conjugate-weight Gibbs reproduce the exact closed-form class-pair posterior', () => {
        const h = codon2col();
        const ctx = buildClusterContext(h);
        const grid = [0.2, 1.0, 3.0], G = grid.length, delta = 1, kappa = 2;
        const cols = ctx.msa;   // 2 columns
        expect(cols.length).toBe(2);

        // --- closed-form reference: f_h(g) then the 9-cell joint --------------------
        const logf: number[][] = [[], []];   // logf[h][g]
        for (let g = 0; g < G; g++) {
            const pf = precomputeFelsensteinParams(buildGY94RateMatrix(grid[g], kappa, uniform(), true), h.branchLength, h.tree, ctx.root);
            for (let hIdx = 0; hIdx < 2; hIdx++) logf[hIdx][g] = ColumnLogProb(ColumnResidues(cols[hIdx], h.seqs), cols[hIdx], h.tree, pf, ctx.root);
        }
        const Ew = (a: number, b: number) => (delta + (a === b ? 1 : 0)) * delta / (G * delta * (G * delta + 1));
        const joint: number[][] = [];
        let Z = 0;
        for (let a = 0; a < G; a++) { joint[a] = []; for (let b = 0; b < G; b++) { const p = Ew(a, b) * Math.exp(logf[0][a] + logf[1][b]); joint[a][b] = p; Z += p; } }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) joint[a][b] /= Z;

        // --- the augmented (z, w) Gibbs sampler -------------------------------------
        const term = codonSiteOmegaPrior({ codonFreqs: uniform(), kappa, omegaGrid: grid, dirichletConc: delta });
        const reassign = term.operators.find(o => o.name === 'siteOmega.reassignGibbs')!;
        const weight = term.operators.find(o => o.name === 'siteOmega.weightGibbs')!;
        const key0 = ctx.colHash.get(cols[0])!, key1 = ctx.colHash.get(cols[1])!;
        const rng = mersenneTwisterRNG(20260701);
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [1 / G, 1 / G, 1 / G] }],
        ]) };
        const ITERS = 20_000, BURN = 1_500;   // 2-column G=3 Gibbs mixes near-instantly; eigendecomp-bound
        const emp: number[][] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
        let kept = 0;
        for (let it = 0; it < ITERS; it++) {
            st = weight.propose(st, rng).proposed;       // w | z ~ Dir(δ+n)
            st = reassign.propose(st, rng).proposed;     // z | w
            if (it >= BURN) {
                const z = readOmegaClass(st.extra);
                emp[z.get(key0) ?? 0][z.get(key1) ?? 0] += 1; kept += 1;
            }
        }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) emp[a][b] /= kept;

        // Compare the full 9-cell joint (total-variation) + the diagonal P(z_0=z_1).
        let tv = 0, empSame = 0, refSame = 0;
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) { tv += Math.abs(emp[a][b] - joint[a][b]); if (a === b) { empSame += emp[a][b]; refSame += joint[a][b]; } }
        expect(0.5 * tv).toBeLessThan(0.02);
        expect(Math.abs(empSame - refSame)).toBeLessThan(0.02);
    });
});
