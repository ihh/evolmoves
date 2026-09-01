/**
 * S2 full branch-site ω model (Yang-Nielsen 2002 / Zhang-Nielsen-Yang 2005 model A) —
 * the site×branch composition of codon-site-ω (mixture) and branch-ω (per-branch dispatch)
 * (`\secref{branchsiteomega}`).  Correctness backbone (the REDUCTIONS + the classOf-routing guard):
 *
 *   - R1 → branch-ω: pin every column to class 2a ⇒ the per-class table entry f_c(2a) IS the
 *     branch-ω two-ratio column LL (bit-check vs computeLogSubBranchwise);
 *   - R2 → Goldman-Yang M0: ω0=ω2=1 ⇒ every branch is Q(1) ⇒ single-generator pruning (bit-check
 *     vs computeLogSub);
 *   - R3 → codon-site-ω per-class table equivalence: empty foreground ⇒ f_c(0)==f_c(2a) (both ω0
 *     everywhere) AND f_c(1)==f_c(2b) (both 1 everywhere).  NOTE: this is a per-class TABLE
 *     equivalence, NOT an override-vs-mixture check — the override scores table[z_c] (the assigned
 *     class), not Σ_k w_k f_c(k);
 *   - R4 → branch-splice routing guard: nonempty fg, ω0≠1≠ω2 ⇒ f_c(2a)≠f_c(2b) and neither equals
 *     f_c(0) or f_c(1).  Protects the 2b-background=Q(1) cell against an off-by-one;
 *   - R5 → root-independence: every class Q shares codon π ⇒ each site-class's branch-masked pruning
 *     is root-independent (pulley principle branch-by-branch).
 *   - the 4 classOf index tables produce the exact gridQ-index arrays on a known foreground.
 */
import { parseTreeAndMSA } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { computeLogSub } from '../mcmc';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { makeBranchKey, BranchKey } from '../tree';
import {
    computeLogSubBranchwise, foregroundBranchSet, branchMaskedPrefels,
} from '../substmodels/branch-omega';
import {
    branchSiteOmegaPrior,
    buildBranchSiteOmegaConfig,
    BranchSiteColumnLLCache,
    SITE_CLASS_OF, GRIDQ_OMEGA0, GRIDQ_ONE, GRIDQ_OMEGA2,
    readSiteClass, readWeights, readOmegas, siteClassBlockSizes,
    branchSiteClassPosterior,
    BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
    N_SITE_CLASSES,
} from '../substmodels/branch-site-omega';
import { StateSlot } from '../priors';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2;

// 4-taxon codon fixture with named leaves + nonsynonymous variation (so ω is identified).
function codonHistory() {
    const newick = '((A:0.4,B:0.4)P:0.2,(C:0.5,D:0.5)Q:0.3)R;';
    const rows = new Map<string, string>([
        ['A', 'TTTAAAGGGCCC'], ['B', 'TTCAAAGGACCC'], ['C', 'TTGAATGGGCCA'], ['D', 'CTTAAAGGGCCC'],
        ['P', '************'], ['Q', '************'], ['R', '************'],
    ]);
    return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}
const nodeOf = (h: ReturnType<typeof codonHistory>, name: string) => h.nodeName!.nameToNode!.get(name)!;

// The branch-masked per-class table f_c(k) for a fixture, foreground set, and (ω0, ω2), via the cache.
function classTable(h: ReturnType<typeof codonHistory>, fg: Set<BranchKey>, omega0: number, omega2: number) {
    const cfg = buildBranchSiteOmegaConfig({ codonFreqs: uniform(), kappa: KAPPA, foregroundSetOverride: fg, initialOmegas: [omega0, omega2] });
    const cache = new BranchSiteColumnLLCache(cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);
    const ctx = buildClusterContext(h);
    return { table: cache.get(h, ctx, omega0, omega2), ctx };
}

describe('branch-site ω — the 4 classOf branch→gridQ-index tables', () => {
    it('classOf tables produce the exact gridQ-index arrays on a known foreground', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        // Foreground = clade {A,B}: stem (R,P) + (P,A),(P,B).
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A'), nodeOf(h, 'B')]), h.tree, root, 'clade');
        const branches = [...h.branchLength.keys()] as BranchKey[];
        const idx = (build: (b: BranchKey) => number) => branches.map(build);
        const [c0, c1, c2a, c2b] = SITE_CLASS_OF.map(f => f(fg));

        // class 0: ω0 (index 0) on every branch.
        expect(idx(c0)).toEqual(branches.map(() => GRIDQ_OMEGA0));
        // class 1: ω1≡1 (index 1) on every branch.
        expect(idx(c1)).toEqual(branches.map(() => GRIDQ_ONE));
        // class 2a: fg → ω2 (2), bg → ω0 (0).
        expect(idx(c2a)).toEqual(branches.map(b => (fg.has(b) ? GRIDQ_OMEGA2 : GRIDQ_OMEGA0)));
        // class 2b: fg → ω2 (2), bg → 1 (1) — the load-bearing 2b-background=Q(1) cell.
        expect(idx(c2b)).toEqual(branches.map(b => (fg.has(b) ? GRIDQ_OMEGA2 : GRIDQ_ONE)));

        // 2a and 2b differ ONLY on background branches (both give ω2 on fg, differ ω0 vs 1 on bg).
        for (const b of branches) {
            if (fg.has(b)) expect(c2a(b)).toBe(c2b(b));            // both ω2 on foreground
            else expect(c2a(b)).not.toBe(c2b(b));                 // ω0 vs 1 on background
        }
        // the foreground actually routes SOME branch to ω2 (else the guard is vacuous).
        expect(branches.some(b => c2a(b) === GRIDQ_OMEGA2)).toBe(true);
    });
});

describe('branch-site ω — reductions', () => {
    it('R1: class-2a table entry equals the branch-ω two-ratio column LL (composes branch-ω)', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const omega0 = 0.3, omega2 = 2.5;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, root, 'stem');
        const { table, ctx } = classTable(h, fg, omega0, omega2);

        // branch-ω reference: two-ratio with bg=Q(ω0), fg=Q(ω2), scored per column, summed.
        // computeLogSubBranchwise wants classOf → {0,1} into [Q(ω0), Q(ω2)].
        const classOf2a = (b: BranchKey) => (fg.has(b) ? 1 : 0);
        const gridBranchOmega = [buildGY94RateMatrix(omega0, KAPPA, uniform(), true), buildGY94RateMatrix(omega2, KAPPA, uniform(), true)];
        const branchwiseTotal = computeLogSubBranchwise(h, classOf2a, gridBranchOmega);

        // Σ_c f_c(2a) from the branch-site table must equal the branch-ω two-ratio total.
        let siteTotal2a = 0;
        for (const col of ctx.msa) siteTotal2a += table.get(ctx.colHash.get(col)!)![2];   // class 2a
        expect(siteTotal2a).toBeCloseTo(branchwiseTotal, 10);
    });

    it('R2: ω0=ω2=1 ⇒ every class is single-generator Q(1) ⇒ M0 (Goldman-Yang)', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, root, 'stem');
        const { table, ctx } = classTable(h, fg, 1, 1);
        const Q1 = buildGY94RateMatrix(1, KAPPA, uniform(), true);
        const m0 = computeLogSub(h, Q1);
        // EVERY class collapses to the single-generator Q(1) value, per column.
        for (const col of ctx.msa) {
            const f = table.get(ctx.colHash.get(col)!)!;
            const single = ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree,
                (() => { const pf = branchMaskedPrefels([Q1, Q1, Q1], h, ctx.root, () => 0); return pf; })(), ctx.root);
            for (let k = 0; k < N_SITE_CLASSES; k++) expect(f[k]).toBeCloseTo(single, 10);
        }
        // …and the class-0 total equals computeLogSub(Q1) (the M0 substitution factor).
        let tot0 = 0; for (const col of ctx.msa) tot0 += table.get(ctx.colHash.get(col)!)![0];
        expect(tot0).toBeCloseTo(m0, 10);
    });

    it('R2b: all columns class 0 with ω0=w ⇒ override == computeLogSub(Q(w)) (single ω everywhere)', async () => {
        const h = codonHistory();
        const w = 0.6;
        const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], initialOmegas: [w, 2.0] });
        // All columns class 0 (the default sampleInitial) ⇒ every branch Q(ω0)=Q(w).
        const extra = new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],   // all class 0
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES) }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [w, 2.0] }],
        ]);
        const ll = await term.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, extra);
        expect(ll).toBeCloseTo(computeLogSub(h, buildGY94RateMatrix(w, KAPPA, uniform(), true)), 10);
    });

    it('R3: empty foreground ⇒ f_c(0)==f_c(2a) and f_c(1)==f_c(2b), per column (composes codon-site-ω)', () => {
        const h = codonHistory();
        // Empty foreground passed DIRECTLY (bypasses foregroundBranchSet, which whole-tree-stem throws).
        const { table, ctx } = classTable(h, new Set<BranchKey>(), 0.4, 2.5);
        for (const col of ctx.msa) {
            const f = table.get(ctx.colHash.get(col)!)!;
            expect(f[2]).toBeCloseTo(f[0], 10);   // 2a (ω0 on bg, ω2 on ∅) == 0 (ω0 everywhere)
            expect(f[3]).toBeCloseTo(f[1], 10);   // 2b (1  on bg, ω2 on ∅) == 1 (1  everywhere)
        }
    });

    it('R3-marginal: the explicit mixture Σ_k w_k f_c(k) is a DIFFERENT quantity from the override', () => {
        // Documents the corrected-R3 caveat: the override scores table[z_c], NOT Σ_k w_k f_c(k).
        // With a non-degenerate z the two differ; here we just confirm the marginal is computable
        // from the table and differs from the assigned-class score at a fixed z.
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, root, 'stem');
        const { table, ctx } = classTable(h, fg, 0.3, 2.5);
        const w = [0.25, 0.25, 0.25, 0.25];
        const col0 = ctx.msa[0]; const f0 = table.get(ctx.colHash.get(col0)!)!;
        // marginal: log Σ_k w_k exp(f0[k]).
        const marg = Math.log(f0.reduce((s, fk, k) => s + w[k] * Math.exp(fk), 0));
        // assigned-class-0 score:
        const assigned = f0[0];
        expect(marg).not.toBeCloseTo(assigned, 3);
    });

    it('R4: nonempty fg, ω0≠1≠ω2 ⇒ f_c(2a)≠f_c(2b), and neither equals f_c(0) nor f_c(1)', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A'), nodeOf(h, 'B')]), h.tree, root, 'clade');
        const { table, ctx } = classTable(h, fg, 0.2, 3.0);
        // At least one column must distinguish all four (the fixture has nonsynonymous variation).
        let anyDistinct = false;
        for (const col of ctx.msa) {
            const f = table.get(ctx.colHash.get(col)!)!;
            if (Math.abs(f[2] - f[3]) > 1e-6 && Math.abs(f[2] - f[0]) > 1e-6 && Math.abs(f[3] - f[1]) > 1e-6) anyDistinct = true;
        }
        expect(anyDistinct).toBe(true);
        // Aggregate totals also differ (routing is not accidentally identical).
        const tot = (k: number) => ctx.msa.reduce((s, col) => s + table.get(ctx.colHash.get(col)!)![k], 0);
        expect(tot(2)).not.toBeCloseTo(tot(3), 4);
        expect(tot(2)).not.toBeCloseTo(tot(0), 4);
        expect(tot(3)).not.toBeCloseTo(tot(1), 4);
    });

    it('R-reversibility: each per-class Q is reversible w.r.t. codon π (πᵢQᵢⱼ=πⱼQⱼᵢ)', () => {
        for (const omega of [0.3, 1.0, 2.5]) {
            const Q = buildGY94RateMatrix(omega, KAPPA, uniform(), true);
            const A = N_SENSE_CODONS;
            const pi = Q.getEqmProbs();
            const M = Q.getMatrix();
            const at = (i: number, j: number) => M.get([i, j]) as number;
            let maxDev = 0;
            for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) {
                const fij = pi[i] * at(i, j), fji = pi[j] * at(j, i);
                maxDev = Math.max(maxDev, Math.abs(fij - fji));
            }
            expect(maxDev).toBeLessThan(1e-12);
        }
    });

    it('R5: root-independence — the 4-class column table is bit-identical across root choices', () => {
        const h = codonHistory();
        const rootA = buildClusterContext(h).root;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, rootA, 'stem');
        const omega0 = 0.3, omega2 = 2.5;
        const gridQ = [buildGY94RateMatrix(omega0, KAPPA, uniform(), true), buildGY94RateMatrix(1, KAPPA, uniform(), true), buildGY94RateMatrix(omega2, KAPPA, uniform(), true)];
        const ctx = buildClusterContext(h);
        const totalAtRoot = (root: number) => {
            // Sum the assigned-class score for a FIXED per-column class assignment, at the given root.
            const assign = [0, 1, 2, 3];   // cycle classes over the (4) columns to exercise all splices
            let s = 0, i = 0;
            for (const col of ctx.msa) {
                const k = assign[i % N_SITE_CLASSES];
                const pf = branchMaskedPrefels(gridQ, h, root, SITE_CLASS_OF[k](fg));
                s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, root);
                i++;
            }
            return s;
        };
        expect(totalAtRoot(rootA)).toBeCloseTo(totalAtRoot(nodeOf(h, 'P')), 10);
    });
});

describe('branch-site ω — term wiring', () => {
    it('owns 3 slots, 4 operators, and the substitution override', async () => {
        const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], initialOmegas: [0.4, 2.0] });
        expect(term.name).toBe('branchSiteOmega');
        expect(term.stateSchema.map(s => s.slotName)).toEqual([
            BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
        ]);
        expect(term.operators.map(o => o.name)).toEqual([
            'branchSite.reassignGibbs', 'branchSite.weightGibbs', 'omega0Slide', 'omega2Slide',
        ]);
        expect(term.operators.map(o => o.kind)).toEqual(['gibbs', 'gibbs', 'mh', 'mh']);
        expect(term.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);

        // The override runs finite on the fixture at the initial state.
        const h = codonHistory();
        const st = { history: h, extra: (term.sampleInitial as any)!() };
        const ll = await term.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, st.extra);
        expect(Number.isFinite(ll)).toBe(true);
        expect(Number.isFinite(term.logProb!(st))).toBe(true);
    });

    it('logProb enforces ω2 ≥ 1 as a −∞ reject (positive-selection semantics)', () => {
        const term = branchSiteOmegaPrior({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], initialOmegas: [0.4, 2.0] });
        const h = codonHistory();
        const mk = (o0: number, o2: number) => ({
            history: h, extra: new Map<string, StateSlot>([
                [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
                [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] }],
                [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [o0, o2] }],
            ]),
        });
        expect(term.logProb!(mk(0.4, 2.0))).toBeGreaterThan(-Infinity);   // ω2=2 ≥ 1 OK
        expect(term.logProb!(mk(0.4, 0.9))).toBe(-Infinity);             // ω2<1 rejected
        expect(term.logProb!(mk(0.4, 1.0))).toBeGreaterThan(-Infinity);   // ω2=1 boundary OK
        // ω0 unconstrained (allowed above 1, matching branch-ω).
        expect(term.logProb!(mk(1.5, 2.0))).toBeGreaterThan(-Infinity);
        expect(term.logProb!(mk(-0.1, 2.0))).toBe(-Infinity);            // ω0>0 required
    });

    it('slots + readers + blockSizes round-trip', () => {
        const h = codonHistory();
        const ctx = buildClusterContext(h);
        const clsMap = new Map<string, string>();
        // assign each column a class: 0,1,2,3,0,1,...
        ctx.msa.forEach((col, i) => clsMap.set(ctx.colHash.get(col)!, String(i % N_SITE_CLASSES)));
        const extra = new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: clsMap }],
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [0.4, 0.3, 0.2, 0.1] }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [0.5, 3.0] }],
        ]);
        const sc = readSiteClass(extra);
        expect(readWeights(extra)).toEqual([0.4, 0.3, 0.2, 0.1]);
        expect(readOmegas(extra, [0, 0])).toEqual([0.5, 3.0]);
        const n = siteClassBlockSizes(sc, ctx);
        expect(n.reduce((a, b) => a + b, 0)).toBe(ctx.msa.length);   // FULL-length-4, sums to #cols
        expect(n.length).toBe(N_SITE_CLASSES);
    });

    it('branchSiteClassPosterior returns per-site P(positive selection) in [0,1]', () => {
        const cfg = buildBranchSiteOmegaConfig({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], initialOmegas: [0.3, 3.0] });
        const h = codonHistory();
        const extra = new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [0.3, 3.0] }],
        ]);
        const { pPositive, pClass } = branchSiteClassPosterior(cfg, h, extra);
        expect(pPositive.size).toBeGreaterThan(0);
        for (const [, p] of pPositive) { expect(p).toBeGreaterThanOrEqual(0); expect(p).toBeLessThanOrEqual(1); }
        for (const [, p] of pClass) { expect(p.length).toBe(N_SITE_CLASSES); expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10); }
    });
});

/**
 * Regression for issue #43: the per-column likelihood cache is invalidated by a CHANGED COLUMN SET.
 *
 * Under `--branch-site-omega-moving`, `alignBranch`/`alignNode` change the alignment's coordinate
 * keys without necessarily changing ω or any branch length. The cache signature covered only
 * `(ω0, ω2, branchLengths)`, so it went on serving a table built for the previous alignment; the
 * next lookup asked for a coordinate key that table never had and dereferenced `undefined`,
 * terminating the run right after an accepted realignment.
 */
describe('BranchSiteColumnLLCache invalidates on a column-set change (issue #43)', () => {
    /** Same taxa/tree/ω/branch lengths as `codonHistory`, but `nCodons` columns instead of 4. */
    function codonHistoryWithColumns(nCodons: number) {
        const newick = '((A:0.4,B:0.4)P:0.2,(C:0.5,D:0.5)Q:0.3)R;';
        const base: Record<string, string[]> = {
            A: ['TTT', 'AAA', 'GGG', 'CCC', 'ATG'], B: ['TTC', 'AAA', 'GGA', 'CCC', 'ATG'],
            C: ['TTG', 'AAT', 'GGG', 'CCA', 'ATG'], D: ['CTT', 'AAA', 'GGG', 'CCC', 'ATG'],
        };
        const rows = new Map<string, string>();
        for (const n of ['A', 'B', 'C', 'D']) rows.set(n, base[n].slice(0, nCodons).join(''));
        for (const n of ['P', 'Q', 'R']) rows.set(n, '*'.repeat(3 * nCodons));
        return parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined,
            (r) => tokenizeCodonRow(r)).history;
    }

    it('serves a table covering EVERY column after the column set grows', () => {
        const hFg = codonHistoryWithColumns(3);
        const fg = new Set<BranchKey>([makeBranchKey(nodeOf(hFg, 'P'), nodeOf(hFg, 'R'))]);
        const cfg = buildBranchSiteOmegaConfig({
            codonFreqs: uniform(), kappa: KAPPA, foregroundSetOverride: fg, initialOmegas: [0.2, 2.5],
        });
        // ONE cache instance, as the production term holds — this is what made the bug reachable.
        const cache = new BranchSiteColumnLLCache(
            cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);

        const h2 = codonHistoryWithColumns(2);
        const ctx2 = buildClusterContext(h2);
        const t2 = cache.get(h2, ctx2, 0.2, 2.5);
        expect(t2.size).toBe(ctx2.msa.length);

        // Same ω and same branch lengths — only the column set differs.
        const h3 = codonHistoryWithColumns(3);
        const ctx3 = buildClusterContext(h3);
        const t3 = cache.get(h3, ctx3, 0.2, 2.5);

        expect(t3.size).toBe(ctx3.msa.length);
        for (const col of ctx3.msa) {
            const key = ctx3.colHash.get(col)!;
            expect(t3.get(key)).toBeDefined();       // the crash was `undefined` here
            expect(t3.get(key)!).toHaveLength(4);    // one f_c(k) per site class
        }
    });

    it('still reuses the table when nothing changed (the cache is not disabled)', () => {
        const hFg = codonHistoryWithColumns(3);
        const fg = new Set<BranchKey>([makeBranchKey(nodeOf(hFg, 'P'), nodeOf(hFg, 'R'))]);
        const cfg = buildBranchSiteOmegaConfig({
            codonFreqs: uniform(), kappa: KAPPA, foregroundSetOverride: fg, initialOmegas: [0.2, 2.5],
        });
        const cache = new BranchSiteColumnLLCache(
            cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);
        const h = codonHistoryWithColumns(3);
        const ctx = buildClusterContext(h);
        const first = cache.get(h, ctx, 0.2, 2.5);
        const second = cache.get(h, ctx, 0.2, 2.5);
        expect(second).toBe(first);                  // same Map object ⇒ no rebuild
    });

    it('shrinking the column set also invalidates', () => {
        const hFg = codonHistoryWithColumns(3);
        const fg = new Set<BranchKey>([makeBranchKey(nodeOf(hFg, 'P'), nodeOf(hFg, 'R'))]);
        const cfg = buildBranchSiteOmegaConfig({
            codonFreqs: uniform(), kappa: KAPPA, foregroundSetOverride: fg, initialOmegas: [0.2, 2.5],
        });
        const cache = new BranchSiteColumnLLCache(
            cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf);
        const h4 = codonHistoryWithColumns(4);
        cache.get(h4, buildClusterContext(h4), 0.2, 2.5);
        const h2 = codonHistoryWithColumns(2);
        const ctx2 = buildClusterContext(h2);
        const t2 = cache.get(h2, ctx2, 0.2, 2.5);
        expect(t2.size).toBe(ctx2.msa.length);
        for (const col of ctx2.msa) expect(t2.get(ctx2.colHash.get(col)!)).toBeDefined();
    });
});
