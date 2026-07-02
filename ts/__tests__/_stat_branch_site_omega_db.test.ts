/**
 * S2 branch-site ω (Zhang-Nielsen-Yang 2005 model A) — the two isolated DB gates
 * (`\secref{branchsiteomega}`).  The composition introduces NO new DB surface: the mixture Gibbs
 * are the SAME augmented-(z, p, H) full conditionals as codon-site-ω (only the per-class likelihood
 * TABLE differs — a branch-masked pruning instead of a single-generator one, still a constant given
 * the ω's and branch lengths), and the ω0/ω2 slides are the Goldman-Yang M0 multiplicative-RW slide.
 * These two gates isolate exactly those two risk surfaces:
 *
 *   Gate A — the (z, p) Gibbs reproduce the CLOSED-FORM 4×4 class-pair posterior on a 2-column
 *   codon fixture with a NONEMPTY foreground (so classes 2a≠2b), FIXED ω0/ω2:
 *       P(z_0=a, z_1=b) ∝ E_p[p_a p_b] · f_0(a) · f_1(b),
 *       E_p[p_a p_b] = (δ + 1[a=b])·δ / (Gδ·(Gδ+1))   under  p ~ Dir(δ·1_G), G=4,
 *       f_h(k) = exp(ColumnLogProb(col_h | branch-masked prefels for class k)).
 *
 *   Gate B — the two ω-slides reproduce the 2-D (ω0, ω2) posterior at a FIXED seeded class-2a
 *   allocation (so ω0 = background ratio, ω2 = foreground ratio, separately identified), driven
 *   against a bilinear interpolant of a precomputed grid (the prefels-splice trick).  ω2 restricted
 *   to ≥ 1 (the branch-site-test constraint), so the grid starts at 1.
 */
import { parseTreeAndMSA } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, logGammaDensity, GammaPrior, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import {
    branchSiteOmegaPrior, buildBranchSiteOmegaConfig, BranchSiteColumnLLCache,
    SITE_CLASS_OF,
    readSiteClass,
    BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
    N_SITE_CLASSES,
} from '../substmodels/branch-site-omega';
import { foregroundBranchSet, branchMaskedPrefels } from '../substmodels/branch-omega';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { BranchKey } from '../tree';
import { ChainState, StateSlot } from '../priors';
import { logSumExp } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2;

// -------------------------------------------------------------------------------------------------
//  Gate A — closed-form 4×4 class-pair posterior
// -------------------------------------------------------------------------------------------------

// 4-taxon, 2-codon fixture with a foreground terminal branch (A) carrying nonsynonymous change ⇒
// classes 2a and 2b (which route the fg branch to ω2) are distinguishable.
function codon2col() {
    const newick = '((A:0.5,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;';
    const rows = new Map<string, string>([
        ['A', 'GATTGG'], ['B', 'AAAACC'], ['C', 'AAAACC'], ['D', 'AAAACG'],
        ['P', '******'], ['Q', '******'], ['R', '******'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('branch-site ω (z, p) Gibbs — detailed balance (\\secref{branchsiteomega})', () => {
    it('the reassign + conjugate-weight Gibbs reproduce the closed-form 4×4 class-pair posterior', () => {
        const h = codon2col();
        const ctx = buildClusterContext(h);
        const G = N_SITE_CLASSES, delta = 1;
        const omega0 = 0.3, omega2 = 3.0;
        const cols = ctx.msa;
        expect(cols.length).toBe(2);

        const fg = foregroundBranchSet(new Set([h.nodeName!.nameToNode!.get('A')!]), h.tree, ctx.root, 'stem');
        // three base generators + per-class branch-masked prefels (the SAME table the plugin builds).
        const gridQ = [buildGY94RateMatrix(omega0, KAPPA, uniform(), true), buildGY94RateMatrix(1, KAPPA, uniform(), true), buildGY94RateMatrix(omega2, KAPPA, uniform(), true)];
        const prefels: PrecomputedFelsensteinParams[] = SITE_CLASS_OF.map(build => branchMaskedPrefels(gridQ, h, ctx.root, build(fg)));

        // f_h(k) = exp(ColumnLogProb(col_h | branch-masked prefels for class k)).
        const logf: number[][] = [[], []];   // logf[h][k]
        for (let hIdx = 0; hIdx < 2; hIdx++) {
            const res = ColumnResidues(cols[hIdx], h.seqs);
            for (let k = 0; k < G; k++) logf[hIdx][k] = ColumnLogProb(res, cols[hIdx], h.tree, prefels[k], ctx.root);
        }
        // sanity: classes 2a (2) and 2b (3) genuinely differ on at least one column (fg routes to ω2).
        expect(Math.abs(logf[0][2] - logf[0][3])).toBeGreaterThan(1e-6);

        const Ew = (a: number, b: number) => (delta + (a === b ? 1 : 0)) * delta / (G * delta * (G * delta + 1));
        const joint: number[][] = [];
        let Z = 0;
        for (let a = 0; a < G; a++) { joint[a] = []; for (let b = 0; b < G; b++) { const p = Ew(a, b) * Math.exp(logf[0][a] + logf[1][b]); joint[a][b] = p; Z += p; } }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) joint[a][b] /= Z;

        // --- the augmented (z, p) Gibbs sampler at FIXED ω0/ω2 -------------------------------------
        const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [omega0, omega2], dirichletConc: delta });
        const reassign = term.operators.find(o => o.name === 'branchSite.reassignGibbs')!;
        const weight = term.operators.find(o => o.name === 'branchSite.weightGibbs')!;
        const key0 = ctx.colHash.get(cols[0])!, key1 = ctx.colHash.get(cols[1])!;
        const rng = mersenneTwisterRNG(20260702);
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(G).fill(1 / G) }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [omega0, omega2] }],
        ]) };
        const ITERS = 30_000, BURN = 2_000;
        const emp: number[][] = Array.from({ length: G }, () => new Array(G).fill(0));
        let kept = 0;
        for (let it = 0; it < ITERS; it++) {
            st = weight.propose(st, rng).proposed;       // p | z ~ Dir(δ+n)
            st = reassign.propose(st, rng).proposed;     // z | p
            if (it >= BURN) {
                const z = readSiteClass(st.extra);
                emp[z.get(key0) ?? 0][z.get(key1) ?? 0] += 1; kept += 1;
            }
        }
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) emp[a][b] /= kept;

        let tv = 0;
        for (let a = 0; a < G; a++) for (let b = 0; b < G; b++) tv += Math.abs(emp[a][b] - joint[a][b]);
        expect(0.5 * tv).toBeLessThan(0.02);
    });
});

// -------------------------------------------------------------------------------------------------
//  Gate B — 2-D (ω0, ω2) grid vs the two slides at a fixed class-2a allocation
// -------------------------------------------------------------------------------------------------

const PRIOR: GammaPrior = { shape: 2, rate: 2 };   // mean 1

// 4-taxon fixture: A on a divergent foreground terminal branch (nonsyn changes ⇒ ω2 high); B,C,D
// conserved (background ω0 low) ⇒ ω0 and ω2 separately identified (non-ridged).
function fixtureB() {
    const newick = '((A:0.6,B:0.4)P:0.2,(C:0.4,D:0.4)Q:0.2)R;';
    const rows = new Map<string, string>([
        ['A', 'GATTGGAAACAT'],
        ['B', 'AAAACCGGGCTT'],
        ['C', 'AAAACCGGGCTT'],
        ['D', 'AAAACGGGGCTT'],
        ['P', '************'], ['Q', '************'], ['R', '************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

// ω0 spans (0, 4); ω2 spans [1, 4) (branch-site test constraint ω2 ≥ 1).
const O0_LO = 0.02, O0_HI = 4.0, O2_LO = 1.0, O2_HI = 4.0, GN = 20;
const D0 = (O0_HI - O0_LO) / GN, D2 = (O2_HI - O2_LO) / GN;
const o0Val = (i: number) => O0_LO + i * D0;
const o2Val = (j: number) => O2_LO + j * D2;

describe('branch-site ω sampler — ω0/ω2 posterior correctness (2-D grid vs MCMC)', () => {
    jest.setTimeout(600_000);

    test('the two ω-slides reproduce the (ω0, ω2) grid posterior at a fixed class-2a allocation', () => {
        const h = fixtureB();
        const ctx = buildClusterContext(h);
        const fg = foregroundBranchSet(new Set([h.nodeName!.nameToNode!.get('A')!]), h.tree, ctx.root, 'stem');
        // Fix EVERY column to class 2a (bg=ω0, fg=ω2) — the identifiable two-ratio configuration.
        const classOf2a = SITE_CLASS_OF[2](fg);   // returns gridQ index into [Q(ω0),Q(1),Q(ω2)]

        // Pre-build ONE prefels per grid ω value (ω0 background bank + ω2 foreground bank) and SPLICE.
        // Under class 2a: background branches read Q(ω0), foreground branches read Q(ω2).  We build a
        // per-ω-value single-generator prefels for both ω0 and ω2 banks and splice by fg membership.
        const branchKeys = [...h.branchLength.keys()] as BranchKey[];
        const bank0: PrecomputedFelsensteinParams[] = [];   // Q(ω0=o0Val(i))
        const bank2: PrecomputedFelsensteinParams[] = [];   // Q(ω2=o2Val(j))
        // single-generator prefels: use branchMaskedPrefels with a 1-element gridQ + classOf→0.
        for (let i = 0; i <= GN; i++) bank0.push(branchMaskedPrefels([buildGY94RateMatrix(o0Val(i), KAPPA, uniform(), true)], h, ctx.root, () => 0));
        for (let j = 0; j <= GN; j++) bank2.push(branchMaskedPrefels([buildGY94RateMatrix(o2Val(j), KAPPA, uniform(), true)], h, ctx.root, () => 0));

        const logLik = (i: number, j: number): number => {
            // class 2a: bg from bank0[i] (Q(ω0)), fg from bank2[j] (Q(ω2)).
            const bm = new Map(bank0[i].branchMatrixLogExponentials);
            for (const b of branchKeys) if (classOf2a(b) === 2 /* GRIDQ_OMEGA2 */) bm.set(b, bank2[j].branchMatrixLogExponentials.get(b)!);
            const merged = { ...bank0[i], branchMatrixLogExponentials: bm };
            let s = 0; for (const col of ctx.msa) s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, merged, ctx.root); return s;
        };

        // 2-D log-posterior grid (+ the two Gamma priors; ω2 ≥ 1 already enforced by the grid range).
        const lp: number[][] = [];
        for (let i = 0; i <= GN; i++) { lp[i] = []; for (let j = 0; j <= GN; j++) lp[i][j] = logLik(i, j) + logGammaDensity(o0Val(i), PRIOR) + logGammaDensity(o2Val(j), PRIOR); }

        // Reference marginals + correlation from the normalised grid.
        const flat: number[] = []; for (let i = 0; i <= GN; i++) for (let j = 0; j <= GN; j++) flat.push(lp[i][j]);
        const norm = logSumExp(flat);
        let m0 = 0, m2 = 0, s0 = 0, s2 = 0, cov = 0;
        for (let i = 0; i <= GN; i++) for (let j = 0; j <= GN; j++) {
            const p = Math.exp(lp[i][j] - norm);
            m0 += o0Val(i) * p; m2 += o2Val(j) * p; s0 += o0Val(i) ** 2 * p; s2 += o2Val(j) ** 2 * p; cov += o0Val(i) * o2Val(j) * p;
        }
        const sd0 = Math.sqrt(s0 - m0 * m0), sd2 = Math.sqrt(s2 - m2 * m2);
        const refCorr = (cov - m0 * m2) / (sd0 * sd2);
        // sanity: non-degenerate, foreground ω2 above background ω0, not a ±1 ridge.
        expect(sd0).toBeGreaterThan(0.02); expect(sd2).toBeGreaterThan(0.05);
        expect(m2).toBeGreaterThan(m0);
        expect(Math.abs(refCorr)).toBeLessThan(0.9);

        // Bilinear interpolant of the log-posterior.
        const interp = (w0: number, w2: number): number => {
            if (w0 < O0_LO || w0 > O0_HI || w2 < O2_LO || w2 > O2_HI) return -Infinity;
            const ti = (w0 - O0_LO) / D0, tj = (w2 - O2_LO) / D2;
            const i = Math.min(GN - 1, Math.floor(ti)), j = Math.min(GN - 1, Math.floor(tj));
            const fi = ti - i, fj = tj - j;
            return lp[i][j] * (1 - fi) * (1 - fj) + lp[i + 1][j] * fi * (1 - fj) + lp[i][j + 1] * (1 - fi) * fj + lp[i + 1][j + 1] * fi * fj;
        };

        // Drive the ACTUAL term ω-slides against the interpolant, holding z ≡ class 2a fixed.
        const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [0.5, 2.0], omega0Prior: PRIOR, omega2Prior: PRIOR });
        const omega0Slide = term.operators.find(o => o.name === 'omega0Slide')!;
        const omega2Slide = term.operators.find(o => o.name === 'omega2Slide')!;
        const ops = [omega0Slide, omega2Slide];
        const rng = mersenneTwisterRNG(20260704);
        // fixed class-2a allocation lives in the class slot; the ω's live in the params slot.
        const allCls = new Map<string, string>();
        for (const col of ctx.msa) allCls.set(ctx.colHash.get(col)!, '2');
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: allCls }],
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES) }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [0.5, 2.0] }],
        ]) };
        const cur = () => st.extra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)!.value as number[];
        let curLP = interp(cur()[0], cur()[1]);
        const ITERS = 40_000, BURN = 4_000;
        const a0: number[] = [], a2: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, rng);
            const w = proposed.extra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)!.value as number[];
            const propLP = interp(w[0], w[1]);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { st = proposed; curLP = propLP; }
            if (it >= BURN) { const c = cur(); a0.push(c[0]); a2.push(c[1]); }
        }
        const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
        const std = (a: number[], m: number) => Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length);
        const mc0 = mean(a0), mc2 = mean(a2);
        const corr = (a0.reduce((s, x, k) => s + (x - mc0) * (a2[k] - mc2), 0) / a0.length) / (std(a0, mc0) * std(a2, mc2));

        expect(Math.abs(mc0 - m0)).toBeLessThan(0.12 * sd0 + 0.02);
        expect(Math.abs(mc2 - m2)).toBeLessThan(0.12 * sd2 + 0.02);
        expect(Math.abs(std(a0, mc0) - sd0)).toBeLessThan(0.2 * sd0 + 0.02);
        expect(Math.abs(std(a2, mc2) - sd2)).toBeLessThan(0.2 * sd2 + 0.02);
        expect(Math.sign(corr)).toBe(Math.sign(refCorr));
    });
});
