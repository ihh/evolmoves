/**
 * S1 covarion / SSRV (RASER foundation, `\secref{raser}`) — the compound (rate-class × residue)
 * generator + its reductions, the correctness backbone:
 *   - m=1 ⇒ the compound Q IS the base generator (ColumnLogProb == computeLogSub);
 *   - ν=0 ⇒ block-diagonal ⇒ the standard +Γ across-site mixture
 *     (per-column logSumExp_k[log w_k + ColumnLogProb(col | r_k·baseQ)]) to machine precision;
 *   - the leaf broadcasts residue x to all m compound copies {k·A+x} (compound state = m·A);
 *   - ν>0 genuinely differs from ν=0 (the switch couples classes → heterotachy).
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { computeLogSub } from '../mcmc';
import { yangGammaRates } from '../substmodels/gamma';
import { buildRaserCompoundQ, raserPrior } from '../substmodels/raser';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { seededRNG } from '../rng';

const DNA = ['A', 'C', 'G', 'T'];
/** A unit-rate JC69 generator over DNA. */
function jc69(): DenseRateMatrix {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), [0.25, 0.25, 0.25, 0.25]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 1 / 3);
    Q.setNegativeDiagonal();
    return Q;
}
/** r·baseQ (rate-scaled copy). */
function scaled(baseQ: DenseRateMatrix, r: number): DenseRateMatrix {
    const M = baseQ.getMatrix();
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA), baseQ.getEqmProbs());
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, r * (M.get([i, j]) as number));
    Q.setNegativeDiagonal();
    return Q;
}
function dnaHistory() {
    const newick = '((A:0.4,B:0.4)P:0.2,C:0.5)R;';
    const rows = new Map<string, string>([['A', 'ACGTAC'], ['B', 'ACCTAG'], ['C', 'AGGTTC'], ['P', '******'], ['R', '******']]);
    return parseTreeAndMSA(newick, rows, DNA, '-', undefined).history;
}
const base = (): TKF92Params => ({ sub: jc69(), indel: { lambda: 0.1, mu: 0.12, r: 0.4 } });

describe('RASER compound generator (\\secref{raser})', () => {
    it('leaf broadcast: the compound state is m·A and getSize reflects it', () => {
        const Q = buildRaserCompoundQ(jc69(), yangGammaRates(4, 1), 0.5, [0.25, 0.25, 0.25, 0.25]);
        expect(Q.getSize()).toBe(16);   // m=4 × A=4
        const pf = precomputeFelsensteinParams(Q, dnaHistory().branchLength, dnaHistory().tree, 4);
        expect(pf.maxSymIndex + 1).toBe(16);
    });

    it('the compound Q is REVERSIBLE w.r.t. π(k,x)=w_k·π_base(x) (detailed balance π_i Q_ij = π_j Q_ji)', () => {
        // The load-bearing DB claim: reversibility makes the compound Felsenstein root-independent.
        const A = 4, m = 3, w = [0.5, 0.3, 0.2];
        const Q = buildRaserCompoundQ(jc69(), yangGammaRates(m, 0.6), /*ν*/1.3, w);
        const M = Q.getMatrix(), pi = Q.getEqmProbs();
        expect(pi.length).toBe(m * A);
        // π sums to 1 and factorises as w_k·π_base(x) (π_base uniform = 1/4 for JC).
        expect(pi.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
        for (let k = 0; k < m; k++) for (let x = 0; x < A; x++) expect(pi[k * A + x]).toBeCloseTo(w[k] * 0.25, 12);
        for (let i = 0; i < m * A; i++) for (let j = 0; j < m * A; j++) if (i !== j) {
            expect(pi[i] * (M.get([i, j]) as number)).toBeCloseTo(pi[j] * (M.get([j, i]) as number), 12);
        }
    });

    it('m=1 REDUCTION: compound Q IS the base generator (ColumnLogProb == computeLogSub)', () => {
        const h = dnaHistory();
        const Q1 = buildRaserCompoundQ(jc69(), yangGammaRates(1, 1), /*ν*/2.0, [1]);
        const ctx = buildClusterContext(h);
        const pf = precomputeFelsensteinParams(Q1, h.branchLength, h.tree, ctx.root);
        let sum = 0;
        for (const col of ctx.msa) sum += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, ctx.root);
        expect(sum).toBeCloseTo(computeLogSub(h, jc69()), 9);
    });

    it('ν=0 REDUCTION: block-diagonal ⇒ +Γ mixture (per-column logSumExp over rate classes)', () => {
        const h = dnaHistory();
        const m = 4, w = 1 / m, rates = yangGammaRates(m, 0.7);
        const ctx = buildClusterContext(h);
        // compound at ν=0
        const Q0 = buildRaserCompoundQ(jc69(), rates, /*ν*/0, new Array(m).fill(w));
        const pf0 = precomputeFelsensteinParams(Q0, h.branchLength, h.tree, ctx.root);
        // reference: per-class scaled-Q prefels
        const pfk = rates.map(r => precomputeFelsensteinParams(scaled(jc69(), r), h.branchLength, h.tree, ctx.root));
        for (const col of ctx.msa) {
            const res = ColumnResidues(col, h.seqs);
            const compound = ColumnLogProb(res, col, h.tree, pf0, ctx.root);
            const perClass = pfk.map(pf => Math.log(w) + ColumnLogProb(res, col, h.tree, pf, ctx.root));
            const mx = Math.max(...perClass);
            const ref = mx + Math.log(perClass.reduce((s, x) => s + Math.exp(x - mx), 0));   // logSumExp
            expect(compound).toBeCloseTo(ref, 9);
        }
    });

    it('ν>0 genuinely differs from ν=0 (the switch couples rate classes → heterotachy)', () => {
        const h = dnaHistory();
        const m = 4, rates = yangGammaRates(m, 0.7), w = new Array(m).fill(1 / m);
        const ctx = buildClusterContext(h);
        const ll = (nu: number) => {
            const pf = precomputeFelsensteinParams(buildRaserCompoundQ(jc69(), rates, nu, w), h.branchLength, h.tree, ctx.root);
            let s = 0; for (const col of ctx.msa) s += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, ctx.root); return s;
        };
        expect(ll(1.5)).not.toBeCloseTo(ll(0), 4);
    });
});

describe('RASER term (\\secref{raser})', () => {
    it('owns raser.nu; override reduces to base at m=1; logProb is the ν Gamma prior', async () => {
        const term = raserPrior(base(), { gammaK: 1, nuPrior: { shape: 1, rate: 1 } });
        expect(term.name).toBe('raser');
        expect(term.stateSchema.map(s => s.slotName)).toEqual(['raser.nu']);
        expect(term.operators.map(o => o.name)).toEqual(['nuSlide']);
        expect(term.likelihoodFactorOverrides!.has('substitution-felsenstein')).toBe(true);
        const h = dnaHistory();
        const extra = new Map<string, StateSlot>([['raser.nu', { kind: 'RealArray', value: [1.5] }]]);
        const viaOverride = await term.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, extra);
        expect(viaOverride).toBeCloseTo(computeLogSub(h, jc69()), 9);   // m=1 ⇒ base
        // logProb = Gamma(ν; 1,1)
        const st = { history: h, extra };
        expect(term.logProb(st)).toBeCloseTo(-1.5, 9);   // log Gamma(1.5; shape1,rate1) = -1.5
    });

    it('sampleAlpha adds the α slot + slide; ν slide is multiplicative MH', () => {
        const fixed = raserPrior(base(), {});
        expect(fixed.stateSchema.map(s => s.slotName)).not.toContain('raser.gammaAlpha');
        const sampled = raserPrior(base(), { sampleAlpha: true });
        expect(sampled.stateSchema.map(s => s.slotName)).toContain('raser.gammaAlpha');
        expect(sampled.operators.map(o => o.name)).toContain('alphaSlide');
        const op = fixed.operators.find(o => o.name === 'nuSlide')!;
        const st = { history: dnaHistory(), extra: new Map<string, StateSlot>([['raser.nu', { kind: 'RealArray', value: [1.0] }]]) };
        const { proposed, logHR } = op.propose(st, seededRNG(1));
        const nuNew = (proposed.extra.get('raser.nu')!.value as number[])[0];
        expect(logHR).toBeCloseTo(Math.log(nuNew) - Math.log(1.0), 12);
    });
});
