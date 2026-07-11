/**
 * Site-heterogeneous MutSel (MutSel-CAT, `\secref{mutselsites}`) — detailed-balance gate.
 *
 * Two parts isolate the two DB-critical kernels:
 *
 *  Part 1 (the decisive gate, closed-form) — the (z, w) per-site class Gibbs + conjugate weight
 *  Gibbs, with the K profiles held FIXED.  Because the profiles are fixed the exact 2-column
 *  posterior over the class pair (z_0, z_1) is CLOSED FORM (the `_stat_codon_site_omega_db`
 *  methodology, no Monte-Carlo reference):
 *      P(z_0=a, z_1=b) ∝ E_w[w_a w_b] · f_0(a) · f_1(b),
 *      E_w[w_a w_b]     = (δ + 1[a=b])·δ / (Kδ·(Kδ+1))   under w ~ Dir(δ·1_K),
 *      f_h(k)           = exp(ColumnLogProb(col_h | Q(F^{(k)}))).
 *  The augmented (z, w) Gibbs sampler must reproduce this z-marginal.
 *
 *  Part 2 — the per-class fitness slide, at K=1 (one profile, all columns class 0).  There the
 *  mixture likelihood is bit-identical to the global MutSel factor (`mutsel-sites.test.ts`), so
 *  the term's own `siteMutsel.fitnessSlide` must reproduce the same 2-D fitness posterior the
 *  global MutSel slide does (a bilinear-interpolant reference, the `_stat_db_mutsel` method).
 *
 * SMOKE-tunable: MUTSEL_SITES_DB_ITERS (Part 1), MUTSEL_SITES_FIT_ITERS (Part 2).
 */
import {
    mutSelSitesPrior, readMutselClass,
    SITE_MUTSEL_CLASS_SLOT, SITE_MUTSEL_WEIGHT_SLOT, SITE_MUTSEL_FITNESS_SLOT,
} from '../substmodels/mutsel-sites';
import { buildMutSelRateMatrix, AA_ORDER, N_AMINO_ACIDS } from '../substmodels/mutsel';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { ChainState, StateSlot, chainStateFromHistory } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const NUC = [0.3, 0.2, 0.2, 0.3];
const KAPPA = 2;

// A length-20 profile from a Record<aa, fitness>.
function profile(spec: Record<string, number>): number[] {
    const F = Array(N_AMINO_ACIDS).fill(0);
    for (const [aa, v] of Object.entries(spec)) F[AA_ORDER.indexOf(aa)] = v;
    return F;
}

// ---------------------------------------------------------------------------
// Part 1 — closed-form class-pair posterior (fixed profiles)
// ---------------------------------------------------------------------------

// 3-taxon, 2-codon fixture (col0 Phe-leaning TTT/TTC/TTG, col1 Lys-leaning AAA/AAA/AAT).
function codon2col() {
    const newick = '((A:0.5,B:0.5)P:0.3,C:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTAAA'], ['B', 'TTCAAA'], ['C', 'TTGAAT'], ['P', '******'], ['R', '******'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

describe('MutSel-CAT (z, w) Gibbs — detailed balance (\\secref{mutselsites})', () => {
    jest.setTimeout(900_000);

    it('the reassign + conjugate-weight Gibbs reproduce the exact closed-form class-pair posterior', () => {
        const h = codon2col();
        const ctx = buildClusterContext(h);
        const cols = ctx.msa;
        expect(cols.length).toBe(2);

        // Three distinct FIXED profiles: flat, Phe-favouring, Lys-favouring.
        const profiles = [
            profile({}),
            profile({ F: 2.0, L: 1.0 }),       // aromatic-favouring
            profile({ K: 2.0, N: 1.0 }),       // basic-favouring
        ];
        const K = profiles.length, delta = 1;

        // --- closed-form reference: f_h(k) then the K×K joint --------------------
        const logf: number[][] = [[], []];
        for (let k = 0; k < K; k++) {
            const pf = precomputeFelsensteinParams(buildMutSelRateMatrix(profiles[k], KAPPA, NUC, true), h.branchLength, h.tree, ctx.root);
            for (let hIdx = 0; hIdx < 2; hIdx++) logf[hIdx][k] = ColumnLogProb(ColumnResidues(cols[hIdx], h.seqs), cols[hIdx], h.tree, pf, ctx.root);
        }
        const Ew = (a: number, b: number) => (delta + (a === b ? 1 : 0)) * delta / (K * delta * (K * delta + 1));
        const joint: number[][] = [];
        let Z = 0;
        for (let a = 0; a < K; a++) { joint[a] = []; for (let b = 0; b < K; b++) { const p = Ew(a, b) * Math.exp(logf[0][a] + logf[1][b]); joint[a][b] = p; Z += p; } }
        for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) joint[a][b] /= Z;

        // --- the augmented (z, w) Gibbs sampler (profiles fixed: fitness slide not called) ---
        const term = mutSelSitesPrior({ numClasses: K, nucFreqs: NUC, kappa: KAPPA, dirichletConc: delta, initialProfiles: [{}, { F: 2.0, L: 1.0 }, { K: 2.0, N: 1.0 }] });
        const reassign = term.operators.find(o => o.name === 'siteMutsel.reassignGibbs')!;
        const weight = term.operators.find(o => o.name === 'siteMutsel.weightGibbs')!;
        const key0 = ctx.colHash.get(cols[0])!, key1 = ctx.colHash.get(cols[1])!;
        const rng = mersenneTwisterRNG(20260710);
        let st: ChainState = { history: h, extra: new Map<string, StateSlot>([
            [SITE_MUTSEL_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [SITE_MUTSEL_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(K).fill(1 / K) }],
            [SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: [...profiles[0], ...profiles[1], ...profiles[2]] }],
        ]) };
        const ITERS = parseInt(process.env.MUTSEL_SITES_DB_ITERS ?? '20000', 10), BURN = 1500;
        const emp: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
        let kept = 0;
        for (let it = 0; it < ITERS; it++) {
            st = weight.propose(st, rng).proposed;
            st = reassign.propose(st, rng).proposed;
            if (it >= BURN) { const z = readMutselClass(st.extra); emp[z.get(key0) ?? 0][z.get(key1) ?? 0] += 1; kept += 1; }
        }
        for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) emp[a][b] /= kept;

        let tv = 0, empSame = 0, refSame = 0;
        for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) { tv += Math.abs(emp[a][b] - joint[a][b]); if (a === b) { empSame += emp[a][b]; refSame += joint[a][b]; } }
        expect(0.5 * tv).toBeLessThan(0.03);
        expect(Math.abs(empSame - refSame)).toBeLessThan(0.03);
    });
});

// ---------------------------------------------------------------------------
// Part 2 — the per-class fitness slide at K=1 (bilinear-interpolant reference)
// ---------------------------------------------------------------------------

const PRIOR_SD = 2;
const KI = AA_ORDER.indexOf('K'), NI = AA_ORDER.indexOf('N');
const GN = 8, LO = -4, HI = 4, DW = (HI - LO) / GN;
const gridVal = (i: number) => LO + i * DW;
const logNrm = (x: number, sd: number) => -0.5 * Math.log(2 * Math.PI * sd * sd) - (x * x) / (2 * sd * sd);

function fixedCodonHistory() {
    const newick = '(((A:0.35,B:0.4)P:0.25,C:0.5)Q:0.2,D:0.6)R;';
    const rows = new Map<string, string>([
        ['A', 'AAAAATGCTAAAAAT'], ['B', 'AAGAACGCCAATAAA'], ['C', 'AATAAAGCAAAGAAC'], ['D', 'AAAAACGCTAATAAA'],
        ['P', '***************'], ['Q', '***************'], ['R', '***************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}
function logPost(h: ReturnType<typeof fixedCodonHistory>, fk: number, fn: number): number {
    const F = Array(N_AMINO_ACIDS).fill(0); F[KI] = fk; F[NI] = fn;
    return computeLogSub(h, buildMutSelRateMatrix(F, KAPPA, NUC, true)) + logNrm(fk, PRIOR_SD) + logNrm(fn, PRIOR_SD);
}

describe('MutSel-CAT per-class fitness slide — K=1 fitness recovery (\\secref{mutselsites})', () => {
    jest.setTimeout(900_000);

    it("the term's own fitness slide reproduces the K=1 fitness posterior marginals", () => {
        const h = fixedCodonHistory();
        const lp: number[][] = [];
        for (let i = 0; i <= GN; i++) { lp[i] = []; for (let j = 0; j <= GN; j++) lp[i][j] = logPost(h, gridVal(i), gridVal(j)); }
        const interp = (fk: number, fn: number): number => {
            if (fk < LO || fk > HI || fn < LO || fn > HI) return -Infinity;
            const ti = (fk - LO) / DW, tj = (fn - LO) / DW;
            const i = Math.min(GN - 1, Math.max(0, Math.floor(ti))), j = Math.min(GN - 1, Math.max(0, Math.floor(tj)));
            const a = ti - i, b = tj - j;
            return lp[i][j] * (1 - a) * (1 - b) + lp[i + 1][j] * a * (1 - b) + lp[i][j + 1] * (1 - a) * b + lp[i + 1][j + 1] * a * b;
        };
        // Fine-mesh reference marginals of the SAME interpolant.
        const FN = 200, step = (HI - LO) / FN, at = (m: number) => LO + m * step;
        const logw: number[] = [];
        for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) logw.push(interp(at(a), at(b)) + 2 * Math.log(step));
        let mx = -Infinity; for (const v of logw) if (v > mx) mx = v;
        let Zr = 0; for (const v of logw) Zr += Math.exp(v - mx); const norm = mx + Math.log(Zr);
        let mK = 0, mN = 0, s2K = 0, s2N = 0, idx = 0;
        for (let a = 0; a <= FN; a++) for (let b = 0; b <= FN; b++) { const p = Math.exp(logw[idx++] - norm); mK += at(a) * p; mN += at(b) * p; s2K += at(a) ** 2 * p; s2N += at(b) ** 2 * p; }
        const sdK = Math.sqrt(s2K - mK * mK), sdN = Math.sqrt(s2N - mN * mN);
        expect(sdK).toBeGreaterThan(0.2); expect(sdN).toBeGreaterThan(0.2);

        // Drive the K=1 MutSel-CAT fitness-slide operator with the runner's accept rule.
        const term = mutSelSitesPrior({ numClasses: 1, nucFreqs: NUC, kappa: KAPPA, fitnessPriorSd: PRIOR_SD, freeAAs: ['K', 'N'], referenceAA: 'A' });
        const op = term.operators.find(o => o.name === 'siteMutsel.fitnessSlide')!;
        const rng = mersenneTwisterRNG(20260711);
        let state: ChainState = chainStateFromHistory(h);
        state.extra.set(SITE_MUTSEL_FITNESS_SLOT, { kind: 'RealArray', value: Array(N_AMINO_ACIDS).fill(0) });
        const readF = (s: ChainState) => s.extra.get(SITE_MUTSEL_FITNESS_SLOT)!.value as number[];
        let curLP = interp(0, 0);
        const ITERS = parseInt(process.env.MUTSEL_SITES_FIT_ITERS ?? '40000', 10), BURN = Math.floor(ITERS / 10);
        const ks: number[] = [], ns: number[] = [];
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = op.propose(state, rng);
            const F = readF(proposed);
            const propLP = interp(F[KI], F[NI]);
            if (Math.log(rng()) < logHR + (propLP - curLP)) { state = proposed; curLP = propLP; }
            if (it >= BURN) { const cur = readF(state); ks.push(cur[KI]); ns.push(cur[NI]); }
        }
        const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
        const std = (xs: number[]) => { const m = mean(xs); return Math.sqrt(xs.reduce((s, x) => s + x * x, 0) / xs.length - m * m); };
        expect(Math.abs(mean(ks) - mK)).toBeLessThan(0.15 * sdK + 0.05);
        expect(Math.abs(mean(ns) - mN)).toBeLessThan(0.15 * sdN + 0.05);
        expect(Math.abs(std(ks) - sdK)).toBeLessThan(0.2 * sdK + 0.05);
        expect(Math.abs(std(ns) - sdN)).toBeLessThan(0.2 * sdN + 0.05);
    });
});
