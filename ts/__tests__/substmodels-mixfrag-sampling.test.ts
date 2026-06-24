/**
 * Unit + integration tests for MixFrag v2 — sampling the fragtype mixture
 * (`ts/substmodels/mixfrag.ts`, LaTeX \secref{mixfragsample}).
 *
 * Verifies each slide operator's EXACT proposal Jacobian + in-bounds /
 * simplex-preserving invariants, the Dir(α0) weight prior, the initial draw, and
 * — the v2-specific piece — that the `'indel-pairhmm'` override READS the current
 * mixture from `boundExtra` (so the proposed mixture drives the indel factor) and
 * agrees with the fixed-mixture {@link mixfragIndelTarget} for the same mixture.
 * Mirrors `substmodels-indel-rates.test.ts`.
 */
import { mixfragSamplingTarget, mixfragIndelTarget, MixFragMixture } from '../substmodels/mixfrag';
import { logDirichletDensity } from '../substmodels/gtr';
import { collectLikelihoodFactorOverrides, StateSlot, ChainState, Operator } from '../priors';
import { TKF92Params, TKF92IndelParams } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { SimulateHistory } from '../simulator';
import { parseNewick } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { History } from '../history';
import { Real } from '../mathutil';

// ---- fixtures -------------------------------------------------------------
const rateMatrix = new DenseRateMatrix(createDummyAlphabetMapping(['A', 'C', 'G', 'T']));
rateMatrix.setRate(0, 1, 0.1); rateMatrix.setRate(0, 2, 0.2); rateMatrix.setRate(0, 3, 0.3);
rateMatrix.setRate(1, 0, 0.1); rateMatrix.setRate(1, 2, 0.4); rateMatrix.setRate(1, 3, 0.2);
rateMatrix.setRate(2, 0, 0.2); rateMatrix.setRate(2, 1, 0.4); rateMatrix.setRate(2, 3, 0.1);
rateMatrix.setRate(3, 0, 0.3); rateMatrix.setRate(3, 1, 0.2); rateMatrix.setRate(3, 2, 0.1);
rateMatrix.setNegativeDiagonal();
const params: TKF92Params = { sub: rateMatrix, indel: { lambda: 0.1, mu: 0.2, r: 0.5 } as TKF92IndelParams };

const MIXFRAG_SLOT = 'mixfrag.mixture';
function stateWith(mix: MixFragMixture): ChainState {
    return {
        history: null as never,
        extra: new Map<string, StateSlot>([[MIXFRAG_SLOT, { kind: 'RealArray', value: [...mix.exts, ...mix.weights] }]]),
    };
}
const readSlot = (s: ChainState): Real[] => (s.extra.get(MIXFRAG_SLOT)!.value as Real[]).slice();
function opByName(mix: MixFragMixture, name: string): Operator {
    const op = mixfragSamplingTarget({ mixture: mix }).operators!.find((o) => o.name === name);
    if (!op) throw new Error(`no operator ${name}`);
    return op;
}
function gappyHistory(p: TKF92Params, seed = 9): History {
    const { tree, branchLengths, nodeNames } = parseNewick('((A:0.5,B:0.5):0.3,(C:0.5,D:0.5):0.3)R:0;');
    const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
    nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
    return SimulateHistory(mersenneTwisterRNG(seed), tree, branchLengths, nameToNode.get('R')!, { nameToNode, nodeToName }, p, 200);
}

// ---- operator Jacobians + invariants --------------------------------------
describe('mixfragSamplingTarget: operator Jacobians + invariants', () => {
    const F2: MixFragMixture = { exts: [0.4, 0.8], weights: [0.7, 0.3] };
    const F3: MixFragMixture = { exts: [0.3, 0.6, 0.85], weights: [0.5, 0.3, 0.2] };

    test('mixfragExtSlide slides one r_f, holds the other exts + all weights, keeps r∈(0,1)', () => {
        const op = opByName(F3, 'mixfragExtSlide');
        for (let i = 0; i < 300; i++) {
            const before = readSlot(stateWith(F3));
            const { proposed, logHR } = op.propose(stateWith(F3), Math.random);
            const after = readSlot(proposed);
            // exactly one ext changed; weights (indices 3..5) untouched
            const changed = [0, 1, 2].filter((f) => after[f] !== before[f]);
            expect(changed.length).toBe(1);
            for (let k = 3; k < 6; k++) expect(after[k]).toBe(before[k]);
            const f = changed[0];
            expect(after[f]).toBeGreaterThan(0);
            expect(after[f]).toBeLessThan(1);
            const r = before[f], rN = after[f];
            expect(logHR).toBeCloseTo(Math.log((rN * (1 - rN)) / (r * (1 - r))), 12);
        }
    });

    test('mixfragWeightSlide (F=2) preserves the weight sum, holds all exts, matches the logit-p Jacobian', () => {
        const op = opByName(F2, 'mixfragWeightSlide');
        for (let i = 0; i < 300; i++) {
            const before = readSlot(stateWith(F2));
            const { proposed, logHR } = op.propose(stateWith(F2), Math.random);
            const after = readSlot(proposed);
            for (let k = 0; k < 2; k++) expect(after[k]).toBe(before[k]);          // exts held
            expect(after[2] + after[3]).toBeCloseTo(before[2] + before[3], 12);     // simplex (sum) preserved
            expect(after[2]).toBeGreaterThan(0);
            expect(after[3]).toBeGreaterThan(0);
            // Jacobian is symmetric in the i↔j labelling, so compute from w_0.
            const s = before[2] + before[3], p = before[2] / s, pN = after[2] / s;
            expect(logHR).toBeCloseTo(Math.log((pN * (1 - pN)) / (p * (1 - p))), 12);
        }
    });

    test('mixfragWeightSlide (F=3) reallocates one pair, holds the third weight + all exts', () => {
        const op = opByName(F3, 'mixfragWeightSlide');
        for (let i = 0; i < 300; i++) {
            const before = readSlot(stateWith(F3));
            const { proposed, logHR } = op.propose(stateWith(F3), Math.random);
            const after = readSlot(proposed);
            for (let k = 0; k < 3; k++) expect(after[k]).toBe(before[k]);          // exts held
            const w0 = [before[3], before[4], before[5]], w1 = [after[3], after[4], after[5]];
            const held = [0, 1, 2].filter((k) => w1[k] === w0[k]);
            expect(held.length).toBe(1);                                            // exactly one weight held
            const pair = [0, 1, 2].filter((k) => !held.includes(k));
            const s = w0[pair[0]] + w0[pair[1]];
            expect(w1[pair[0]] + w1[pair[1]]).toBeCloseTo(s, 12);                   // pair total preserved
            const p = w0[pair[0]] / s, pN = w1[pair[0]] / s;
            expect(logHR).toBeCloseTo(Math.log((pN * (1 - pN)) / (p * (1 - p))), 12);
        }
    });

    test('F=1 mixture exposes only the ext slide (no weight move possible)', () => {
        const term = mixfragSamplingTarget({ mixture: { exts: [0.5], weights: [1] } });
        const names = term.operators!.map((o) => o.name);
        expect(names).toContain('mixfragExtSlide');
        expect(names).not.toContain('mixfragWeightSlide');
    });

    test('operator weights of 0 omit the operator', () => {
        const term = mixfragSamplingTarget({ mixture: F2, extWeight: 0, weightWeight: 1 });
        expect(term.operators!.map((o) => o.name)).toEqual(['mixfragWeightSlide']);
    });
});

// ---- prior + initial draw -------------------------------------------------
describe('mixfragSamplingTarget: weight prior + sampleInitial', () => {
    const F2: MixFragMixture = { exts: [0.4, 0.8], weights: [0.6, 0.4] };

    test('logProb = logDir(w | α0) in support, −∞ outside, 0 when slot absent', () => {
        const a0 = 2.0;
        const term = mixfragSamplingTarget({ mixture: F2, weightConc: a0 });
        // The prior is the symmetric Dirichlet on the weights (exts ~ U(0,1) ⇒ 0).
        expect(term.logProb(stateWith(F2))).toBeCloseTo(logDirichletDensity(F2.weights, [a0, a0]), 12);
        // outside support
        expect(term.logProb(stateWith({ exts: [1.2, 0.4], weights: [0.6, 0.4] }))).toBe(-Infinity); // r>1
        expect(term.logProb(stateWith({ exts: [0.4, 0.8], weights: [1.0, 0.0] }))).toBe(-Infinity); // w=0
        expect(term.logProb({ history: null as never, extra: new Map() })).toBe(0);                  // slot absent
    });

    test('uniform prior (α0=1) is constant on the simplex', () => {
        const term = mixfragSamplingTarget({ mixture: F2 });   // α0 = 1
        const a = term.logProb(stateWith({ exts: [0.4, 0.8], weights: [0.6, 0.4] }));
        const b = term.logProb(stateWith({ exts: [0.4, 0.8], weights: [0.1, 0.9] }));
        expect(a).toBeCloseTo(b, 12);                          // log((F−1)!) = log 1 = 0
        expect(a).toBeCloseTo(0, 12);
    });

    test('sampleInitial: default mode returns the configured mixture flattened', () => {
        const m = mixfragSamplingTarget({ mixture: F2 }).sampleInitial!(Math.random, { history: null as never, extra: new Map() });
        expect(m.get(MIXFRAG_SLOT)!.value).toEqual([0.4, 0.8, 0.6, 0.4]);
    });

    test('sampleInitial: prior mode draws r∈(0,1) and a valid weight simplex', () => {
        const term = mixfragSamplingTarget({ mixture: F2, sampleInitialFromPrior: true });
        for (let i = 0; i < 500; i++) {
            const v = term.sampleInitial!(Math.random, { history: null as never, extra: new Map() }).get(MIXFRAG_SLOT)!.value as Real[];
            const exts = v.slice(0, 2), w = v.slice(2);
            for (const r of exts) { expect(r).toBeGreaterThan(0); expect(r).toBeLessThan(1); }
            for (const x of w) expect(x).toBeGreaterThan(0);
            expect(w[0] + w[1]).toBeCloseTo(1, 12);
            expect(v.every(Number.isFinite)).toBe(true);
        }
    });
});

// ---- override reads the slot ----------------------------------------------
describe('mixfragSamplingTarget: override reads the mixture from boundExtra', () => {
    const M: MixFragMixture = { exts: [0.41, 0.86], weights: [0.7, 0.3] };
    const M2: MixFragMixture = { exts: [0.55, 0.2], weights: [0.4, 0.6] };
    const h = gappyHistory(params);
    const ov = (term: ReturnType<typeof mixfragSamplingTarget>) =>
        collectLikelihoodFactorOverrides([term])!.get('indel-pairhmm')!;

    test('the sampled override at slot=M equals the fixed-mixture mixfragIndelTarget(M)', async () => {
        const v1 = collectLikelihoodFactorOverrides([mixfragIndelTarget({ mixture: M })])!.get('indel-pairhmm')!;
        const v2 = ov(mixfragSamplingTarget({ mixture: M }));
        const fixed = await v1(h, params, new Map());
        const sampled = await v2(h, params, stateWith(M).extra);
        expect(sampled).toBeCloseTo(fixed, 9);
    });

    test('a different slot mixture yields a different indel factor (the mixture actually drives it)', async () => {
        const v2 = ov(mixfragSamplingTarget({ mixture: M }));
        const a = await v2(h, params, stateWith(M).extra);
        const b = await v2(h, params, stateWith(M2).extra);
        expect(Number.isFinite(a)).toBe(true);
        expect(Number.isFinite(b)).toBe(true);
        expect(Math.abs(a - b)).toBeGreaterThan(1e-6);
    });
});
