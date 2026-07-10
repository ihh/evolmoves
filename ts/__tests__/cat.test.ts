/**
 * CAT (PhyloBayes-style DP site-profile mixture) — Increment 1: the F81/Poisson
 * class generator, the per-column substitution override, the CRP+Dirichlet+Gamma
 * prior, and the single-class no-op reduction (`\secref{cat}`).
 */
import { readFileSync } from 'fs';
import * as path from 'path';
import {
    buildF81PoissonQ, buildCatClassQ, catPoissonPrior, readProfiles, writeProfiles, catBlockSizes, readRho,
    CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT, CAT_RHO_SLOT,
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
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';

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

// A cheap 4-state (DNA) base + history for the operator tests: each auxiliary class
// is a 4×4 eigendecomposition (~µs) instead of 20×20, so many sweeps stay fast.
const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}
function dnaHistory() {
    const rows = new Map<string, string>([
        ['A', 'acgtac'], ['B', 'acctat'], ['C', 'aagtgc'], ['P', '******'], ['R', '******'],
    ]);
    return parseTreeAndMSA('((A:0.3,B:0.4)P:0.2,C:0.5)R;', rows, dna).history;
}

// A CAT state is well-formed iff every column has a class-id, the class-ids are a
// contiguous 0..K-1, and cat.profiles has exactly K profiles (one per occupied class).
function assertValidCatState(extra: Map<string, StateSlot>, h: ReturnType<typeof dnaHistory>, A: number) {
    const ctx = buildClusterContext(h);
    const catClass = new Map<string, number>();
    const raw = extra.get(CAT_CLASS_SLOT)!.value as Map<string, string>;
    for (const [k, v] of raw) catClass.set(k, parseInt(v, 10));
    const profiles = readProfiles(extra);
    const occ = new Set<number>();
    for (const col of ctx.msa) occ.add(catClass.get(ctx.colHash.get(col)!) ?? 0);
    const K = occ.size;
    expect([...occ].sort((a, b) => a - b)).toEqual(Array.from({ length: K }, (_, i) => i)); // contiguous 0..K-1
    expect(profiles.length).toBe(K);                                                        // one profile per class
    for (const p of profiles) { expect(p.length).toBe(A); expect(Math.abs(p.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-5); }
}

describe('catPoissonPrior — increment 2 operators (reassign Gibbs + α slice)', () => {
    const base = dnaBase();

    test('reassign Gibbs produces a valid contiguous state and a finite likelihood', async () => {
        const term = catPoissonPrior(base, { alphaZ: 2, auxClasses: 3 });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        const reassign = term.operators.find(o => o.name === 'cat.reassignGibbs')!;
        const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;

        let extra = st.extra;
        for (let i = 0; i < 20; i++) {
            const { proposed } = reassign.propose({ history: h, extra }, seededRNG(100 + i));
            extra = proposed.extra;
            assertValidCatState(extra, h, 4);
            const ll = await override(h, {} as any, extra);
            expect(Number.isFinite(ll)).toBe(true);
        }
    });

    test('reassign is deterministic-accept Gibbs (kind:gibbs, logHR 0) and can open >1 class', () => {
        const term = catPoissonPrior(base, { alphaZ: 50, auxClasses: 5 });   // large α ⇒ eager new classes
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        const reassign = term.operators.find(o => o.name === 'cat.reassignGibbs')!;
        expect(reassign.kind).toBe('gibbs');

        let extra = st.extra, maxK = 1;
        for (let i = 0; i < 40; i++) {
            const { proposed, logHR } = reassign.propose({ history: h, extra }, seededRNG(7 * i + 3));
            expect(logHR).toBe(0);
            extra = proposed.extra;
            maxK = Math.max(maxK, readProfiles(extra).length);
        }
        expect(maxK).toBeGreaterThan(1);   // with α=50 the DP opens extra classes over the sweep
    });

    test('profile slide (kind:mh) proposes a valid new profile + a finite Hastings ratio', () => {
        const term = catPoissonPrior(base, { alphaZ: 5, auxClasses: 3 });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        // Open a few classes first so the profile move has >1 to pick from.
        const reassign = term.operators.find(o => o.name === 'cat.reassignGibbs')!;
        let extra = st.extra;
        for (let i = 0; i < 8; i++) extra = reassign.propose({ history: h, extra }, seededRNG(11 * i + 1)).proposed.extra;

        const profile = term.operators.find(o => o.name === 'cat.profileSlide')!;
        expect(profile.kind).toBe('mh');
        const before = readProfiles(extra);
        const { proposed, logHR } = profile.propose({ history: h, extra }, seededRNG(99));
        expect(Number.isFinite(logHR)).toBe(true);
        const after = readProfiles(proposed.extra);
        expect(after.length).toBe(before.length);                       // K unchanged
        for (const p of after) expect(Math.abs(p.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-9);
        // Exactly one class's profile changed.
        const changed = before.filter((p, i) => p.some((x, j) => x !== after[i][j])).length;
        expect(changed).toBe(1);
    });

    test('α slice changes the concentration and keeps it positive', () => {
        const term = catPoissonPrior(base, { alphaZ: 1 });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        const slice = term.operators.find(o => o.name === 'cat.alphaZSlice')!;
        const { proposed } = slice.propose({ history: h, extra: st.extra }, seededRNG(42));
        const aNew = (proposed.extra.get(CAT_ALPHA_SLOT)!.value as number[])[0];
        expect(aNew).toBeGreaterThan(0);
        expect(Number.isFinite(aNew)).toBe(true);
    });
});

describe('CAT-GTR (\\secref{cat-gtr}) — shared exchangeabilities across the DP classes', () => {
    const base = dnaBase();
    const M = (4 * 3) / 2;   // A(A−1)/2 exchangeabilities for DNA

    test('buildCatClassQ(pi, undefined) is bit-identical to buildF81PoissonQ (CAT-Poisson path)', () => {
        const pi = [0.15, 0.35, 0.25, 0.25];
        const Qg = buildCatClassQ(pi, undefined, base.sub).getMatrix().toArray() as number[][];
        const Qf = buildF81PoissonQ(pi, base.sub).getMatrix().toArray() as number[][];
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(Object.is(Qg[i][j], Qf[i][j])).toBe(true);
    });

    test('REDUCTION: uniform ρ=[1,…] ⇒ buildCatClassQ bit-identical to buildF81PoissonQ (Object.is)', () => {
        const pi = [0.15, 0.35, 0.25, 0.25];
        const Qg = buildCatClassQ(pi, new Array(M).fill(1), base.sub).getMatrix().toArray() as number[][];
        const Qf = buildF81PoissonQ(pi, base.sub).getMatrix().toArray() as number[][];
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) expect(Object.is(Qg[i][j], Qf[i][j])).toBe(true);
    });

    test('gtr OFF (default): no cat.rho slot, no cat.rhoSlide operator (bit-identical CAT-Poisson pin)', () => {
        const term = catPoissonPrior(base, { alphaZ: 1 });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        const init = term.sampleInitial(seededRNG(1), st);
        expect(init.has(CAT_RHO_SLOT)).toBe(false);
        expect(readRho(init)).toBeUndefined();
        expect(term.operators.find(o => o.name === 'cat.rhoSlide')).toBeUndefined();
        expect(term.stateSchema!.some(s => s.slotName === CAT_RHO_SLOT)).toBe(false);
    });

    test('gtr ON: cat.rho seeded at uniform [1,…] + a cat.rhoSlide operator', () => {
        const term = catPoissonPrior(base, { alphaZ: 1, gtr: true });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        const init = term.sampleInitial(seededRNG(1), st);
        const rho = readRho(init);
        expect(rho).toEqual(new Array(M).fill(1));
        expect(term.operators.find(o => o.name === 'cat.rhoSlide')!.kind).toBe('mh');
    });

    test('REDUCTION: the CAT-GTR override at the uniform-ρ seed equals CAT-Poisson (Object.is)', async () => {
        const h = dnaHistory();
        const poisson = catPoissonPrior(base, { alphaZ: 1 });
        const gtr = catPoissonPrior(base, { alphaZ: 1, gtr: true });
        const stP = chainStateFromHistory(h), stG = chainStateFromHistory(h);
        const initP = poisson.sampleInitial(seededRNG(1), stP);
        const initG = gtr.sampleInitial(seededRNG(1), stG);
        const llP = await poisson.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, initP);
        const llG = await gtr.likelihoodFactorOverrides!.get('substitution-felsenstein')!(h, {} as any, initG);
        expect(llG).toBe(llP);   // bit-identical
    });

    test('a NON-uniform shared ρ genuinely changes the substitution likelihood', async () => {
        const h = dnaHistory();
        const gtr = catPoissonPrior(base, { alphaZ: 1, gtr: true });
        const st = chainStateFromHistory(h);
        const initUniform = gtr.sampleInitial(seededRNG(1), st);
        const override = gtr.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const llUniform = await override(h, {} as any, initUniform);
        const skewed = new Map(initUniform);
        skewed.set(CAT_RHO_SLOT, { kind: 'RealArray', value: [0.5, 0.02, 0.02, 0.02, 0.02, 0.42] });   // ts/tv-skewed
        const llSkewed = await override(h, {} as any, skewed);
        expect(Math.abs(llSkewed - llUniform)).toBeGreaterThan(1e-6);
    });

    test('rho slide (kind:mh) proposes a valid ρ-simplex + a finite Hastings ratio + a changed ρ', () => {
        const term = catPoissonPrior(base, { alphaZ: 1, gtr: true, rhoKappa: 50 });
        const h = dnaHistory();
        const st = chainStateFromHistory(h);
        for (const [k, v] of term.sampleInitial(seededRNG(1), st)) st.extra.set(k, v);
        const rhoSlide = term.operators.find(o => o.name === 'cat.rhoSlide')!;
        const { proposed, logHR } = rhoSlide.propose({ history: h, extra: st.extra }, seededRNG(123));
        expect(Number.isFinite(logHR)).toBe(true);
        const rhoNew = readRho(proposed.extra)!;
        expect(rhoNew.length).toBe(M);
        expect(Math.abs(rhoNew.reduce((s, x) => s + x, 0) - 1)).toBeLessThan(1e-9);   // stored as a simplex
        for (const x of rhoNew) expect(x).toBeGreaterThan(0);
        expect(rhoNew.some((x, i) => x !== new Array(M).fill(1)[i])).toBe(true);       // it moved
    });

    test('logProb includes the shared-ρ Dirichlet prior only under gtr (default bit-identical)', () => {
        const h = dnaHistory();
        const poisson = catPoissonPrior(base, { alphaZ: 1 });
        const stP = chainStateFromHistory(h);
        for (const [k, v] of poisson.sampleInitial(seededRNG(1), stP)) stP.extra.set(k, v);
        const lpP = poisson.logProb(stP);
        const gtr = catPoissonPrior(base, { alphaZ: 1, gtr: true, rhoConc: 1 });
        const stG = chainStateFromHistory(h);
        for (const [k, v] of gtr.sampleInitial(seededRNG(1), stG)) stG.extra.set(k, v);
        const lpG = gtr.logProb(stG);
        // Both add the SAME CRP + profile-Dirichlet + Gamma(α); gtr adds one extra Dirichlet(1·1) prior on
        // the normalised uniform ρ.  logDirichletDensity(uniform simplex, 1·1) = log((M-1)!) = log 120 for M=6.
        const { logDirichletDensity: ldd } = require('../substmodels/gtr');
        const rhoPrior = ldd(new Array(M).fill(1 / M), new Array(M).fill(1));
        expect(lpG - lpP).toBeCloseTo(rhoPrior, 9);
    });
});
