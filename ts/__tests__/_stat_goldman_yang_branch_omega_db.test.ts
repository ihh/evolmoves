/**
 * Branch-site ω (PAML two-ratio branch model) — detailed-balance / correct-posterior gate
 * (`\secref{branchmodel}`).  The DB risk lives entirely in the MOVE (the per-class multiplicative
 * ω-slide, identical to the Goldman-Yang M0 slide already gated by _stat_goldman_yang_omega_db); the
 * branch-masked LIKELIHOOD is validated separately (branch-omega.test.ts: C=1→M0, degenerate-2-class,
 * root-independence).  So this isolates the two class-ω slides: the ACTUAL term operators, driven
 * with the runner's accept rule, must sample the intended 2-D (ω_bg, ω_fg) posterior.
 *
 * The smooth 2-D target is precomputed ONCE on a grid — but instead of a full re-eval per (i,j) cell
 * (2 codon eigendecompositions × 400 cells), we pre-build ONE prefels per grid ω-value and SPLICE
 * (background from prefels[i], foreground from prefels[j]) per cell, so only ~20 eigendecompositions
 * run.  The MCMC then samples against a bilinear interpolant.  Fixture: a strongly-divergent
 * foreground terminal branch so ω_fg is pulled high and ω_bg low — SEPARATELY identified (non-ridged;
 * a ridge would make the grid reference unreliable, cf. exact-grid-unreliable-for-ridge-posteriors).
 */
import { parseTreeAndMSA } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, logGammaDensity, GammaPrior, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { branchOmegaPrior, foregroundBranchSet, BRANCH_SUB_CLASS_PARAMS_SLOT } from '../substmodels/branch-omega';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { BranchKey } from '../tree';
import { ChainState, StateSlot } from '../priors';
import { logSumExp } from '../mathutil';
import { mersenneTwisterRNG } from '../rng';

const KAPPA = 2;
const FREQS = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const PRIOR: GammaPrior = { shape: 2, rate: 2 };   // mean 1

// 4-taxon codon fixture: B,C,D conserved (background ω small); A on a divergent terminal branch with
// several NONSYNONYMOUS changes (foreground ω large) ⇒ ω_bg and ω_fg are separately identified.
function fixture() {
    const newick = '((A:0.6,B:0.4)P:0.2,(C:0.4,D:0.4)Q:0.2)R;';
    const rows = new Map<string, string>([
        ['A', 'GATTGGAAACAT'],   // divergent: nonsyn vs the conserved background
        ['B', 'AAAACCGGGCTT'],
        ['C', 'AAAACCGGGCTT'],
        ['D', 'AAAACGGGGCTT'],
        ['P', '************'], ['Q', '************'], ['R', '************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

const GRID_LO = 0.02, GRID_HI = 4.0, GN = 22;
const DW = (GRID_HI - GRID_LO) / GN;
const gridVal = (i: number) => GRID_LO + i * DW;

describe('branch-site ω sampler — posterior correctness (2-D grid vs MCMC)', () => {
    jest.setTimeout(600_000);

    test('the two class-ω slides reproduce the (ω_bg, ω_fg) grid posterior', () => {
        const h = fixture();
        const ctx = buildClusterContext(h);
        const fg = foregroundBranchSet(new Set([h.nodeName!.nameToNode!.get('A')!]), h.tree, ctx.root, 'stem');
        const classOf = (b: BranchKey) => (fg.has(b) ? 1 : 0);

        // Pre-build ONE prefels per grid ω-value (≈22 eigendecompositions, not 22² re-evals).
        const prefelsAt: PrecomputedFelsensteinParams[] = [];
        for (let i = 0; i <= GN; i++) prefelsAt.push(precomputeFelsensteinParams(buildGY94RateMatrix(gridVal(i), KAPPA, FREQS(), true), h.branchLength, h.tree, ctx.root));

        // Splice (background from prefels[i], foreground from prefels[j]) and sum column LL.
        const branchKeys = [...h.branchLength.keys()] as BranchKey[];
        const logLik = (i: number, j: number): number => {
            const bm = new Map(prefelsAt[i].branchMatrixLogExponentials);
            for (const b of branchKeys) if (classOf(b) === 1) bm.set(b, prefelsAt[j].branchMatrixLogExponentials.get(b)!);
            const merged = { ...prefelsAt[i], branchMatrixLogExponentials: bm };
            let s = 0; for (const col of ctx.msa) s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, merged, ctx.root); return s;
        };

        // 2-D log-posterior grid (+ the two Gamma priors).
        const lp: number[][] = [];
        for (let i = 0; i <= GN; i++) { lp[i] = []; for (let j = 0; j <= GN; j++) lp[i][j] = logLik(i, j) + logGammaDensity(gridVal(i), PRIOR) + logGammaDensity(gridVal(j), PRIOR); }

        // Reference marginals + correlation from the normalised grid.
        const flat: number[] = []; for (let i = 0; i <= GN; i++) for (let j = 0; j <= GN; j++) flat.push(lp[i][j]);
        const norm = logSumExp(flat);
        let mBg = 0, mFg = 0, m2Bg = 0, m2Fg = 0, cov = 0;
        const pBgRef = new Array(GN + 1).fill(0), pFgRef = new Array(GN + 1).fill(0);
        for (let i = 0; i <= GN; i++) for (let j = 0; j <= GN; j++) {
            const p = Math.exp(lp[i][j] - norm);
            pBgRef[i] += p; pFgRef[j] += p;
            mBg += gridVal(i) * p; mFg += gridVal(j) * p; m2Bg += gridVal(i) ** 2 * p; m2Fg += gridVal(j) ** 2 * p; cov += gridVal(i) * gridVal(j) * p;
        }
        const sdBg = Math.sqrt(m2Bg - mBg * mBg), sdFg = Math.sqrt(m2Fg - mFg * mFg);
        const refCorr = (cov - mBg * mFg) / (sdBg * sdFg);
        // sanity: non-degenerate, foreground identified above background, not a ±1 ridge.
        expect(sdBg).toBeGreaterThan(0.02); expect(sdFg).toBeGreaterThan(0.05);
        expect(mFg).toBeGreaterThan(mBg);
        expect(Math.abs(refCorr)).toBeLessThan(0.9);

        // Bilinear interpolant of the log-posterior.
        const interp = (wbg: number, wfg: number): number => {
            if (wbg < GRID_LO || wbg > GRID_HI || wfg < GRID_LO || wfg > GRID_HI) return -Infinity;
            const ti = (wbg - GRID_LO) / DW, tj = (wfg - GRID_LO) / DW;
            const i = Math.min(GN - 1, Math.floor(ti)), j = Math.min(GN - 1, Math.floor(tj));
            const fi = ti - i, fj = tj - j;
            return lp[i][j] * (1 - fi) * (1 - fj) + lp[i + 1][j] * fi * (1 - fj) + lp[i][j + 1] * (1 - fi) * fj + lp[i + 1][j + 1] * fi * fj;
        };

        // Drive the ACTUAL term operators against the interpolant.
        const term = branchOmegaPrior({ codonFreqs: FREQS(), foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [0.5, 1.0], omegaPrior: PRIOR });
        const ops = term.operators;   // [omegaSlide0 (bg), omegaSlide1 (fg)]
        const rng = mersenneTwisterRNG(20260703);
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([[BRANCH_SUB_CLASS_PARAMS_SLOT, { kind: 'RealArray', value: [0.5, 1.0] }]]) };
        const cur = () => st.extra.get(BRANCH_SUB_CLASS_PARAMS_SLOT)!.value as number[];
        let curLP = interp(cur()[0], cur()[1]);
        const ITERS = 40_000, BURN = 4_000;
        const bg: number[] = [], fgS: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const op = ops[it % ops.length];
            const { proposed, logHR } = op.propose(st, rng);
            const w = proposed.extra.get(BRANCH_SUB_CLASS_PARAMS_SLOT)!.value as number[];
            const propLP = interp(w[0], w[1]);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { st = proposed; curLP = propLP; }
            if (it >= BURN) { const c = cur(); bg.push(c[0]); fgS.push(c[1]); }
        }
        const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
        const std = (a: number[], m: number) => Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / a.length);
        const mcBg = mean(bg), mcFg = mean(fgS);
        const corr = (bg.reduce((s, x, k) => s + (x - mcBg) * (fgS[k] - mcFg), 0) / bg.length) / (std(bg, mcBg) * std(fgS, mcFg));

        // Both 1-D marginals within Monte-Carlo tolerance; correlation sign agrees.
        expect(Math.abs(mcBg - mBg)).toBeLessThan(0.12 * sdBg + 0.02);
        expect(Math.abs(mcFg - mFg)).toBeLessThan(0.12 * sdFg + 0.02);
        expect(Math.abs(std(bg, mcBg) - sdBg)).toBeLessThan(0.2 * sdBg + 0.02);
        expect(Math.abs(std(fgS, mcFg) - sdFg)).toBeLessThan(0.2 * sdFg + 0.02);
        expect(Math.sign(corr)).toBe(Math.sign(refCorr));
    });
});
