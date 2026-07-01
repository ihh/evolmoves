/**
 * CAT (PhyloBayes-style DP site-profile mixture) — Increment 1: the F81/Poisson
 * class generator, the per-column substitution override, the CRP+Dirichlet+Gamma
 * prior, and the single-class no-op reduction (`\secref{cat}`).
 */
import { readFileSync } from 'fs';
import * as path from 'path';
import {
    buildF81PoissonQ, catPoissonPrior, readProfiles, writeProfiles, catBlockSizes,
    CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT,
} from '../cluster/cat';
import { parseTreeAndMSA } from '../history';
import { computeLogSub } from '../mcmc';
import { denseRateMatrixFromJSON } from '../submat';
import { TKF92Params } from '../tkf';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { crpLogDensity } from '../cluster/cap2-crp';
import { logDirichletDensity } from '../substmodels/gtr';
import { logGammaDensity } from '../substmodels/goldman-yang';
import { chainStateFromHistory, StateSlot } from '../priors';
import { seededRNG } from '../rng';

const DATA = path.join(__dirname, '__data__');
const proteinAlphabet = ['a', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'k', 'l', 'm', 'n', 'p', 'q', 'r', 's', 't', 'v', 'w', 'y'];
const lg = JSON.parse(readFileSync(path.join(DATA, 'lg.json'), 'utf-8'));

function baseParams(): TKF92Params {
    return { sub: denseRateMatrixFromJSON(lg), indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

// A small protein history with internal placeholder rows ('*') so ancestral nodes
// are present-but-unobserved in every column (else the Felsenstein pruning has
// nothing to propagate — see goldman-yang.test.ts).
function proteinHistory() {
    const rows = new Map<string, string>([
        ['A', 'acdef'], ['B', 'aceef'], ['C', 'adfef'], ['P', '*****'], ['R', '*****'],
    ]);
    return parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,C:0.5)R;', rows, proteinAlphabet).history;
}

describe('buildF81PoissonQ', () => {
    const base = baseParams();
    const pi = base.sub.getRepresentativeDense().getEqmProbs();

    test('is an A-state generator with rows summing to zero', () => {
        const Q = buildF81PoissonQ(pi, base.sub);
        expect(Q.getSize()).toBe(20);
        const M = Q.getMatrix();
        for (let i = 0; i < 20; i++) {
            let s = 0; for (let j = 0; j < 20; j++) s += M.get([i, j]) as number;
            expect(Math.abs(s)).toBeLessThan(1e-12);
        }
    });

    test('is reversible: π_i Q_ij == π_j Q_ji', () => {
        const Q = buildF81PoissonQ(pi, base.sub);
        const p = Q.getEqmProbs(), M = Q.getMatrix();
        for (let i = 0; i < 20; i++) for (let j = i + 1; j < 20; j++) {
            expect(Math.abs(p[i] * (M.get([i, j]) as number) - p[j] * (M.get([j, i]) as number))).toBeLessThan(1e-14);
        }
    });

    test('unnormalised Q_ij == π_j (the F81/Poisson form)', () => {
        const Q = buildF81PoissonQ(pi, base.sub, false).getMatrix();
        for (let i = 0; i < 20; i++) for (let j = 0; j < 20; j++) if (i !== j) {
            expect(Q.get([i, j]) as number).toBeCloseTo(pi[j], 12);
        }
    });

    test('unit-rate normalised: −Σ π_i Q_ii = 1', () => {
        const Q = buildF81PoissonQ(pi, base.sub, true);
        const p = Q.getEqmProbs(), M = Q.getMatrix();
        let rate = 0; for (let i = 0; i < 20; i++) rate += -p[i] * (M.get([i, i]) as number);
        expect(rate).toBeCloseTo(1, 10);
    });

    test('rejects a wrong-length profile', () => {
        expect(() => buildF81PoissonQ([0.5, 0.5], base.sub)).toThrow(/profile length/);
    });
});

describe('profile slot round-trip', () => {
    test('writeProfiles / readProfiles are inverse', () => {
        const profiles = [[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]];
        const slot = writeProfiles(profiles);
        const extra = new Map<string, StateSlot>([[CAT_PROFILES_SLOT, slot]]);
        const back = readProfiles(extra);
        expect(back).toEqual(profiles);
    });
});

describe('catPoissonPrior — increment 1 likelihood + prior', () => {
    const base = baseParams();
    const baseEqm = base.sub.getRepresentativeDense().getEqmProbs();

    test('single-class override is a no-op: equals computeLogSub under the base F81 Q', async () => {
        const term = catPoissonPrior(base);
        const h = proteinHistory();
        const init = term.sampleInitial(seededRNG(1), chainStateFromHistory(h));
        const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const viaOverride = await override(h, {} as any, init);
        const direct = computeLogSub(h, buildF81PoissonQ(baseEqm, base.sub));
        expect(viaOverride).toBeCloseTo(direct, 9);
    });

    test('logProb at the single-class start = CRP([M]) + Dirichlet(π) + Gamma(α)', () => {
        const term = catPoissonPrior(base, { alphaZ: 1.3, alphaZPrior: { shape: 2, rate: 1 }, dirichletConc: 1 });
        const h = proteinHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        const M = buildClusterContext(h).msa.length;
        const expected = crpLogDensity([M], 1.3)
            + logDirichletDensity(baseEqm, new Array(20).fill(1))
            + logGammaDensity(1.3, { shape: 2, rate: 1 });
        expect(term.logProb(st)).toBeCloseTo(expected, 9);
    });

    test('per-column dispatch: reassigning one column to a 2nd class shifts the LL by exactly that column\'s delta', async () => {
        const term = catPoissonPrior(base);
        const h = proteinHistory();
        const ctx = buildClusterContext(h);
        const col0 = ctx.msa[0];
        const key0 = ctx.colHash.get(col0)!;

        // A distinct 2nd profile (skew toward the first residue).
        const pi1 = baseEqm.map((p, i) => i === 0 ? p + 0.3 : p * 0.985);
        const z = pi1.reduce((s, x) => s + x, 0); const pi1n = pi1.map(x => x / z);

        const extra = new Map<string, StateSlot>([
            [CAT_CLASS_SLOT, { kind: 'StringMap', value: new Map([[key0, '1']]) }],   // col0 → class 1
            [CAT_PROFILES_SLOT, writeProfiles([[...baseEqm], pi1n])],
            [CAT_ALPHA_SLOT, { kind: 'RealArray', value: [1] }],
        ]);
        const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const twoClass = await override(h, {} as any, extra);

        // All-class-0 baseline (base F81 Q for every column).
        const allZero = computeLogSub(h, buildF81PoissonQ(baseEqm, base.sub));

        // The exact single-column delta: col0 rescored from Q(baseEqm) to Q(pi1).
        const Q0 = buildF81PoissonQ(baseEqm, base.sub), Q1 = buildF81PoissonQ(pi1n, base.sub);
        const pf0 = precomputeFelsensteinParams(Q0, h.branchLength, h.tree, ctx.root);
        const pf1 = precomputeFelsensteinParams(Q1, h.branchLength, h.tree, ctx.root);
        const res0 = ColumnResidues(col0, h.seqs);
        const delta = ColumnLogProb(res0, col0, h.tree, pf1, ctx.root) - ColumnLogProb(res0, col0, h.tree, pf0, ctx.root);

        expect(twoClass - allZero).toBeCloseTo(delta, 9);
        expect(Math.abs(delta)).toBeGreaterThan(1e-6);   // the reassignment genuinely changed the score
    });

    test('catBlockSizes counts class occupancies over the MSA', () => {
        const h = proteinHistory();
        const ctx = buildClusterContext(h);
        const cc = new Map<string, number>([[ctx.colHash.get(ctx.msa[0])!, 1], [ctx.colHash.get(ctx.msa[1])!, 1]]);
        const sizes = catBlockSizes(cc, ctx).sort((a, b) => a - b);
        // 2 columns in class 1, the remaining (M-2) in class 0.
        expect(sizes).toEqual([2, ctx.msa.length - 2].sort((a, b) => a - b));
    });
});
