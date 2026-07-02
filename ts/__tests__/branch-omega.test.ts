/**
 * F2.12 branch-site ω (PAML two-ratio branch model) — the per-branch GY94 generator dispatch
 * (`\secref{branchmodel}`).  Correctness backbone:
 *   - C=1 (all branches one class) ⇒ VALUE-bit-identical to Goldman-Yang M0 (computeLogSub + the GY
 *     override) — the Route-A splice with one class IS the single-generator Felsenstein;
 *   - the DEGENERATE 2-class ω_0=ω_1 ⇒ M0 — the LOAD-BEARING splice-routing guard (an off-by-one in
 *     the branch→class lookup, a dropped or double-counted branch, passes C=1 but FAILS here);
 *   - the mixed-generator column likelihood is ROOT-INDEPENDENT (every class Q is reversible w.r.t.
 *     the SAME π ⇒ the pulley principle holds branch-by-branch);
 *   - the foreground selector: stem = one edge, clade = stem ∪ subtree, singleton foreground OK,
 *     whole-tree stem THROWS.
 */
import { parseTreeAndMSA } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, goldmanYangKaKsPrior, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { computeLogSub } from '../mcmc';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { makeBranchKey, BranchKey } from '../tree';
import {
    branchOmegaPrior, computeLogSubBranchwise, foregroundBranchSet, branchMaskedPrefels,
    BRANCH_SUB_CLASS_PARAMS_SLOT,
} from '../substmodels/branch-omega';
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

describe('branch-site ω — Route-A per-branch splice (\\secref{branchmodel})', () => {
    it('C=1 (all branches one class) is VALUE-bit-identical to Goldman-Yang M0', async () => {
        const h = codonHistory();
        const omega = 0.7;
        const Q = buildGY94RateMatrix(omega, KAPPA, uniform(), true);
        const branchwise = computeLogSubBranchwise(h, () => 0, [Q]);
        expect(branchwise).toBeCloseTo(computeLogSub(h, Q), 10);
        // …and equals the shipped GY override at the same ω.
        const gy = goldmanYangKaKsPrior({ codonFreqs: uniform(), initialOmega: omega, initialKappa: KAPPA });
        const extra = new Map<string, StateSlot>([['codon.omega', { kind: 'RealArray', value: [omega] }]]);
        const gyLL = await gy.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, extra);
        expect(branchwise).toBeCloseTo(gyLL, 10);
    });

    it('DEGENERATE 2-class ω_0=ω_1 ⇒ M0 (the splice-routing guard)', () => {
        const h = codonHistory();
        const omega = 0.9;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, buildClusterContext(h).root, 'stem');
        const classOf = (b: BranchKey) => (fg.has(b) ? 1 : 0);
        // both class Qs identical ⇒ the mixture must collapse to the single-generator value.
        const Q = buildGY94RateMatrix(omega, KAPPA, uniform(), true);
        const branchwise = computeLogSubBranchwise(h, classOf, [Q, buildGY94RateMatrix(omega, KAPPA, uniform(), true)]);
        expect(branchwise).toBeCloseTo(computeLogSub(h, Q), 10);
        // sanity: the foreground actually routes SOME branch to class 1 (else the guard is vacuous).
        expect([...h.branchLength.keys()].some(b => classOf(b as BranchKey) === 1)).toBe(true);
    });

    it('a genuine 2-class split (ω_fg ≠ ω_bg) differs from M0 at either ω', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A'), nodeOf(h, 'B')]), h.tree, root, 'clade');
        const classOf = (b: BranchKey) => (fg.has(b) ? 1 : 0);
        const mixed = computeLogSubBranchwise(h, classOf, [buildGY94RateMatrix(0.2, KAPPA, uniform(), true), buildGY94RateMatrix(3.0, KAPPA, uniform(), true)]);
        expect(mixed).not.toBeCloseTo(computeLogSub(h, buildGY94RateMatrix(0.2, KAPPA, uniform(), true)), 3);
        expect(mixed).not.toBeCloseTo(computeLogSub(h, buildGY94RateMatrix(3.0, KAPPA, uniform(), true)), 3);
    });

    it('the mixed-generator column likelihood is ROOT-INDEPENDENT (shared-π reversibility)', () => {
        const h = codonHistory();
        const fg = foregroundBranchSet(new Set([nodeOf(h, 'A')]), h.tree, buildClusterContext(h).root, 'stem');
        const classOf = (b: BranchKey) => (fg.has(b) ? 1 : 0);
        const gridQ = [buildGY94RateMatrix(0.3, KAPPA, uniform(), true), buildGY94RateMatrix(2.5, KAPPA, uniform(), true)];
        const ctx = buildClusterContext(h);
        const sumAtRoot = (root: number) => {
            const pf = branchMaskedPrefels(gridQ, h, root, classOf);
            let s = 0; for (const col of ctx.msa) s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, root); return s;
        };
        // Re-root at an internal node (P) vs the canonical root; reversible ⇒ identical.
        expect(sumAtRoot(ctx.root)).toBeCloseTo(sumAtRoot(nodeOf(h, 'P')), 10);
    });
});

describe('branch-site ω — foreground selector', () => {
    it('stem = one edge; clade = stem ∪ subtree; singleton OK; whole-tree stem THROWS', () => {
        const h = codonHistory();
        const root = buildClusterContext(h).root;
        const [A, B, P, R] = ['A', 'B', 'P', 'R'].map(n => nodeOf(h, n));
        // singleton stem: the terminal branch into A.
        const stemA = foregroundBranchSet(new Set([A]), h.tree, root, 'stem');
        expect(stemA.size).toBe(1);
        expect(stemA.has(makeBranchKey(P, A))).toBe(true);
        // clade {A,B}: stem (R,P) + the two internal edges (P,A),(P,B).
        const cladeAB = foregroundBranchSet(new Set([A, B]), h.tree, root, 'clade');
        expect(cladeAB.has(makeBranchKey(R, P))).toBe(true);
        expect(cladeAB.has(makeBranchKey(P, A))).toBe(true);
        expect(cladeAB.has(makeBranchKey(P, B))).toBe(true);
        expect(cladeAB.size).toBe(3);
        // whole-tree in stem mode: MRCA is the root ⇒ no stem edge ⇒ throw.
        const all = new Set(['A', 'B', 'C', 'D'].map(n => nodeOf(h, n)));
        expect(() => foregroundBranchSet(all, h.tree, root, 'stem')).toThrow(/whole tree|stem/);
    });
});

describe('branch-site ω — term wiring', () => {
    it('owns branchSub.classParams, C per-class ω-slides, and the substitution override', async () => {
        const term = branchOmegaPrior({ codonFreqs: uniform(), foregroundTaxa: ['A'], initialOmegas: [0.4, 1.0] });
        expect(term.name).toBe('branchOmega');
        expect(term.stateSchema.map(s => s.slotName)).toEqual([BRANCH_SUB_CLASS_PARAMS_SLOT]);
        expect(term.operators.map(o => o.name)).toEqual(['omegaSlide0', 'omegaSlide1']);
        expect(term.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);
        // logProb = Σ_class logGamma(ω_c); override runs (finite) on the fixture.
        const h = codonHistory();
        const st = { history: h, extra: new Map<string, StateSlot>([[BRANCH_SUB_CLASS_PARAMS_SLOT, { kind: 'RealArray', value: [0.4, 1.0] }]]) };
        expect(Number.isFinite(term.logProb(st))).toBe(true);
        const ll = await term.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, st.extra);
        expect(Number.isFinite(ll)).toBe(true);
    });
});
