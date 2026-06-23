/**
 * F2.1 — GTR substitution-model prior + Dirichlet-walk operators on
 * exchangeabilities and frequencies.  The substitution slot fold lives
 * in `tkf92ParamsFromState` (`ts/tkf.ts`); the term registers the
 * canonical slots and the operators.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import {
    sampleDirichlet, logDirichletDensity, gtrSubstitutionPrior,
} from '../substmodels/gtr';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('sampleDirichlet', () => {
    test('returns a valid simplex (positive, sums to 1)', () => {
        let prev = 0;
        const rng = () => {
            // Deterministic LCG-like stream so failures reproduce.
            prev = (prev * 1664525 + 1013904223) % 2147483647;
            return prev / 2147483647;
        };
        for (const alpha of [[1, 1, 1, 1], [0.5, 2, 0.5, 2], [10, 10, 10, 10, 10]]) {
            for (let trial = 0; trial < 50; trial++) {
                const x = sampleDirichlet(alpha, rng);
                expect(x.length).toBe(alpha.length);
                let sum = 0;
                for (const v of x) {
                    expect(v).toBeGreaterThan(0);
                    sum += v;
                }
                expect(sum).toBeCloseTo(1, 10);
            }
        }
    });

    test('large N empirical mean matches normalised α (symmetric prior)', () => {
        // For Dirichlet(α, α, …, α), E[x_i] = 1/k.  Sample many draws,
        // check the empirical means are within 3 SE of 1/k.
        let prev = 42;
        const rng = () => {
            prev = (prev * 1664525 + 1013904223) % 2147483647;
            return prev / 2147483647;
        };
        const k = 4;
        const alpha = new Array(k).fill(1);
        const N = 2000;
        const means = new Array(k).fill(0);
        for (let t = 0; t < N; t++) {
            const x = sampleDirichlet(alpha, rng);
            for (let i = 0; i < k; i++) means[i] += x[i];
        }
        for (let i = 0; i < k; i++) means[i] /= N;
        // Var(x_i) = (α_i / Σα) (1 - α_i/Σα) / (1 + Σα).  For α=(1,1,1,1):
        // Var = (1/4)(3/4) / 5 = 3/80 = 0.0375; SE = √(Var / N) ≈ 0.0043.
        for (let i = 0; i < k; i++) {
            expect(Math.abs(means[i] - 1 / k)).toBeLessThan(0.02);
        }
    });
});

describe('logDirichletDensity', () => {
    test('uniform Dirichlet(1,…,1) on the centre = ln(k-1)! (open k-1 simplex)', () => {
        // Dirichlet(1, 1, …, 1) is uniform on the simplex with density
        // = Γ(k) / Π Γ(1) = (k-1)!.  log-density = ln((k-1)!).
        for (const k of [2, 3, 4, 5, 6]) {
            const x = new Array(k).fill(1 / k);
            const alpha = new Array(k).fill(1);
            const lp = logDirichletDensity(x, alpha);
            let lnFact = 0;
            for (let i = 1; i <= k - 1; i++) lnFact += Math.log(i);
            expect(lp).toBeCloseTo(lnFact, 10);
        }
    });

    test('Dirichlet(2,2,2) at centre matches closed form', () => {
        // Dirichlet(2,2,2) at (1/3, 1/3, 1/3):
        // log p = ln Γ(6) − 3 ln Γ(2) + 3 · (2-1) · ln(1/3)
        //       = ln(120) − 0 + 3·(-ln 3)
        const expected = Math.log(120) - 3 * Math.log(3);
        const lp = logDirichletDensity([1 / 3, 1 / 3, 1 / 3], [2, 2, 2]);
        expect(lp).toBeCloseTo(expected, 10);
    });

    test('returns -Infinity for zero or negative component', () => {
        expect(logDirichletDensity([0, 1], [1, 1])).toBe(-Infinity);
        expect(logDirichletDensity([-0.1, 1.1], [1, 1])).toBe(-Infinity);
    });

    test('rejects length mismatch', () => {
        expect(() => logDirichletDensity([0.5, 0.5], [1, 1, 1])).toThrow(/length/);
    });
});

describe('gtrSubstitutionPrior: term wiring', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('sampleInitial populates both canonical slots with valid simplex vectors', () => {
        let prev = 1;
        const rng = () => {
            prev = (prev * 1664525 + 1013904223) % 2147483647;
            return prev / 2147483647;
        };
        const term = gtrSubstitutionPrior({ alphabetSize: 4 });
        const slots = term.sampleInitial(rng as any, { history: null as any, extra: new Map() });
        const exch = slots.get('gtr.exchangeabilities')!.value as number[];
        const freq = slots.get('gtr.frequencies')!.value as number[];
        expect(exch.length).toBe(6);  // 4·3/2
        expect(freq.length).toBe(4);
        const exchSum = exch.reduce((s, v) => s + v, 0);
        const freqSum = freq.reduce((s, v) => s + v, 0);
        expect(exchSum).toBeCloseTo(1, 10);
        expect(freqSum).toBeCloseTo(1, 10);
        for (const v of exch) expect(v).toBeGreaterThan(0);
        for (const v of freq) expect(v).toBeGreaterThan(0);
    });

    test('logProb correctly sums Dirichlet densities for the two vectors', () => {
        const term = gtrSubstitutionPrior({
            alphabetSize: 4,
            exchPriorAlpha: [1, 1, 1, 1, 1, 1],
            freqPriorAlpha: [1, 1, 1, 1],
        });
        const exch = [1, 1, 1, 1, 1, 1].map(_ => 1 / 6);
        const freq = [1, 1, 1, 1].map(_ => 1 / 4);
        const extra = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: exch }],
            ['gtr.frequencies',       { kind: 'RealArray', value: freq }],
        ]);
        const lp = term.logProb({ history: null as any, extra });
        // Dirichlet(1,...,1)_k uniform on simplex = ln((k-1)!)
        // For k=6: ln(5!) = ln(120); for k=4: ln(3!) = ln(6).
        const expected = Math.log(120) + Math.log(6);
        expect(lp).toBeCloseTo(expected, 10);
    });

    test('logProb returns 0 when slots absent (no contribution yet)', () => {
        const term = gtrSubstitutionPrior({ alphabetSize: 4 });
        expect(term.logProb({ history: null as any, extra: new Map() })).toBe(0);
    });

    test('exchSlide and freqSlide produce valid simplex proposals', () => {
        const term = gtrSubstitutionPrior({
            alphabetSize: 4,
            exchOpConcentration: 100,
            freqOpConcentration: 100,
        });
        expect(term.operators.length).toBe(2);
        const state = {
            history: null as any,
            extra: new Map<string, StateSlot>([
                ['gtr.exchangeabilities', { kind: 'RealArray', value: [1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6] }],
                ['gtr.frequencies',       { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] }],
            ]),
        };
        for (const op of term.operators) {
            const { proposed, logHR } = op.propose(state, Math.random);
            const slotName = op.name === 'exchSlide' ? 'gtr.exchangeabilities' : 'gtr.frequencies';
            const newVec = proposed.extra.get(slotName)!.value as number[];
            const sum = newVec.reduce((s, v) => s + v, 0);
            expect(sum).toBeCloseTo(1, 10);
            for (const v of newVec) expect(v).toBeGreaterThan(0);
            expect(Number.isFinite(logHR)).toBe(true);
            // The other vector is unchanged on each propose.
            const otherSlot = op.name === 'exchSlide' ? 'gtr.frequencies' : 'gtr.exchangeabilities';
            expect(proposed.extra.get(otherSlot)).toBe(state.extra.get(otherSlot));
        }
    });

    test('rejects invalid alphabetSize and prior vectors', () => {
        expect(() => gtrSubstitutionPrior({ alphabetSize: 1 })).toThrow();
        expect(() => gtrSubstitutionPrior({ alphabetSize: 2.5 as any })).toThrow();
        expect(() => gtrSubstitutionPrior({ alphabetSize: 4, exchPriorAlpha: [1, 1, 1] })).toThrow(/length/);
        expect(() => gtrSubstitutionPrior({ alphabetSize: 4, freqPriorAlpha: [1, 1, 1] })).toThrow(/length/);
        expect(() => gtrSubstitutionPrior({ alphabetSize: 4, exchPriorAlpha: [1, 1, 1, 1, 1, 0] })).toThrow(/> 0/);
    });
});

describe('tkf92ParamsFromState: GTR fold (existing behaviour, regression)', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('GTR slot pair builds a fresh DenseRateMatrix', () => {
        const extra = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: [0.1, 0.2, 0.1, 0.2, 0.3, 0.1] }],
            ['gtr.frequencies',       { kind: 'RealArray', value: [0.3, 0.2, 0.2, 0.3] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p).not.toBe(params);
        expect(p.sub).toBeInstanceOf(DenseRateMatrix);
        expect(p.sub).not.toBe(params.sub);
        expect(p.indel).toBe(params.indel);  // indel branch untouched
    });
});

describe('gtrSubstitutionPrior: end-to-end through runMCMC', () => {
    test('chain runs with GTR term registered; both Dirichlet operators get exercised', async () => {
        const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
            'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
        const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
        const dna01: Alphabet = ['0', '1'];
        const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
        const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
        const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
        const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
        const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
        const h0 = parseTreeAndMSA(newick,
            new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
            dna01,
        ).history;
        const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], dna01);
        // Binary alphabet → k=2; numExch = 1 (only one exchangeability).
        const term = gtrSubstitutionPrior({ alphabetSize: 2, exchOpConcentration: 50, freqOpConcentration: 50 });
        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 30, params,
            moveWeights: { alignSubtree: 0.2, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);
        expect(res.acceptanceCounts.termOperator.proposed).toBeGreaterThan(0);
        const exchStats = res.termOpAcceptanceCounts.get('gtrSubstitutionPrior.exchSlide');
        const freqStats = res.termOpAcceptanceCounts.get('gtrSubstitutionPrior.freqSlide');
        expect(exchStats).toBeDefined();
        expect(freqStats).toBeDefined();
        expect(exchStats!.proposed + freqStats!.proposed).toBe(res.acceptanceCounts.termOperator.proposed);
        // All logLikelihoods finite throughout — the GTR Q rebuild correctly
        // round-trips through the registry-based reader on every iter.
        for (const v of res.logLikelihoods) expect(Number.isFinite(v)).toBe(true);
    }, 60000);
});

// #158: opt-in unit-expected-rate normalization of the GTR Q.
describe('#158 GTR unit-rate normalization (opt-in)', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);
    const exch = [0.1, 0.2, 0.1, 0.2, 0.3, 0.1];
    const freq = [0.3, 0.2, 0.2, 0.3];
    // expected substitution rate at equilibrium: −Σ_i π_i Q_ii.
    const expectedRate = (Q: DenseRateMatrix): number => {
        const M = Q.getMatrix(), pi = Q.getEqmProbs(), k = Q.getSize();
        let r = 0;
        for (let i = 0; i < k; i++) r -= pi[i] * (M.get([i, i]) as number);
        return r;
    };
    const foldWith = (norm?: number): DenseRateMatrix => {
        const extra = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: exch }],
            ['gtr.frequencies', { kind: 'RealArray', value: freq }],
        ]);
        if (norm !== undefined) extra.set('gtr.normalize', { kind: 'RealArray', value: [norm] });
        return tkf92ParamsFromState(extra, params).sub as DenseRateMatrix;
    };

    test('default (no gtr.normalize slot) leaves Q unnormalized (used as constructed)', () => {
        expect(Math.abs(expectedRate(foldWith()) - 1)).toBeGreaterThan(1e-6);
    });
    test('gtr.normalize=[1] rescales Q to UNIT expected rate', () => {
        expect(expectedRate(foldWith(1))).toBeCloseTo(1, 10);
    });
    test('gtr.normalize=[0] is treated as off (bit-identical to no slot)', () => {
        const off = foldWith(0).getMatrix(), none = foldWith().getMatrix();
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
            expect(off.get([i, j]) as number).toBe(none.get([i, j]) as number);
        }
    });
    test('normalized Q is the unnormalized Q with off-diagonals scaled by 1/μ̄', () => {
        const Qb = foldWith().getMatrix(), Qn = foldWith(1).getMatrix();
        const mu = expectedRate(foldWith());
        expect(Qn.get([0, 1]) as number).toBeCloseTo((Qb.get([0, 1]) as number) / mu, 12);
        expect(Qn.get([2, 3]) as number).toBeCloseTo((Qb.get([2, 3]) as number) / mu, 12);
    });

    test('gtrSubstitutionPrior: normalize:true registers the gtr.normalize slot; default omits it', () => {
        let s = 12345;
        const rng = (): number => { s = (s * 1664525 + 1013904223) % 2147483647; return s / 2147483647; };
        const partial = { history: null as never, extra: new Map<string, StateSlot>() };
        const on = gtrSubstitutionPrior({ alphabetSize: 4, normalize: true });
        const off = gtrSubstitutionPrior({ alphabetSize: 4 });
        expect(on.stateSchema.some((e) => e.slotName === 'gtr.normalize')).toBe(true);
        expect(off.stateSchema.some((e) => e.slotName === 'gtr.normalize')).toBe(false);
        const onSlots = on.sampleInitial(rng, partial);
        const offSlots = off.sampleInitial(rng, partial);
        expect((onSlots.get('gtr.normalize')!.value as number[])[0]).toBe(1);
        expect(offSlots.has('gtr.normalize')).toBe(false);
    });
});
