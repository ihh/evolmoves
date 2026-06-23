/**
 * F2.1 — GTR substitution-model prior + single-component log-Gaussian moves on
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
    sampleDirichlet, logDirichletDensity, gtrSubstitutionPrior, gtrParamsFromRateMatrix,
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

    test('exchSlide and freqSlide (log-Gaussian) produce valid simplex proposals', () => {
        const term = gtrSubstitutionPrior({ alphabetSize: 4, exchOpSigma: 0.3, freqOpSigma: 0.3 });
        expect(term.operators.length).toBe(2);
        let s = 99; const rng = (): number => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
        const state = {
            history: null as any,
            extra: new Map<string, StateSlot>([
                ['gtr.exchangeabilities', { kind: 'RealArray', value: [1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6] }],
                ['gtr.frequencies',       { kind: 'RealArray', value: [0.25, 0.25, 0.25, 0.25] }],
            ]),
        };
        for (const op of term.operators) {
            // Many draws: every accepted proposal stays a positive simplex; a
            // rejected one (x_i e^s ≥ 1) returns the state with logHR = −∞.
            for (let t = 0; t < 50; t++) {
                const { proposed, logHR } = op.propose(state, rng);
                const slotName = op.name === 'exchSlide' ? 'gtr.exchangeabilities' : 'gtr.frequencies';
                const newVec = proposed.extra.get(slotName)!.value as number[];
                expect(newVec.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10);
                for (const v of newVec) expect(v).toBeGreaterThan(0);
                expect(logHR === -Infinity || Number.isFinite(logHR)).toBe(true);
                const otherSlot = op.name === 'exchSlide' ? 'gtr.frequencies' : 'gtr.exchangeabilities';
                expect(proposed.extra.get(otherSlot)).toBe(state.extra.get(otherSlot));   // other vector untouched
            }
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
    test('chain runs with GTR term registered; both log-Gaussian operators get exercised', async () => {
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
        const term = gtrSubstitutionPrior({ alphabetSize: 2, exchOpSigma: 0.3, freqOpSigma: 0.3 });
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

// #163: unit-expected-rate normalization of the GTR Q is now the DEFAULT
// (\secref{paramprior}).  The config slot carries an explicit choice (1=normalize,
// 0=disable); absent defaults to normalize.  `--no-gtr-normalize` sets it to 0.
describe('#163 GTR unit-rate normalization (default-on)', () => {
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

    test('default (no gtr.normalize slot) NOW normalizes Q to UNIT expected rate (#163)', () => {
        expect(expectedRate(foldWith())).toBeCloseTo(1, 10);
    });
    test('gtr.normalize=[1] rescales Q to UNIT expected rate', () => {
        expect(expectedRate(foldWith(1))).toBeCloseTo(1, 10);
    });
    test('gtr.normalize=[0] DISABLES normalization (Q used as constructed, rate ≠ 1)', () => {
        expect(Math.abs(expectedRate(foldWith(0)) - 1)).toBeGreaterThan(1e-6);
    });
    test('default (absent slot) is bit-identical to explicit gtr.normalize=[1]', () => {
        const def = foldWith().getMatrix(), on = foldWith(1).getMatrix();
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
            expect(def.get([i, j]) as number).toBe(on.get([i, j]) as number);
        }
    });
    test('normalized Q is the unnormalized (gtr.normalize=[0]) Q with off-diagonals scaled by 1/μ̄', () => {
        const Qb = foldWith(0).getMatrix(), Qn = foldWith(1).getMatrix();
        const mu = expectedRate(foldWith(0));
        expect(Qn.get([0, 1]) as number).toBeCloseTo((Qb.get([0, 1]) as number) / mu, 12);
        expect(Qn.get([2, 3]) as number).toBeCloseTo((Qb.get([2, 3]) as number) / mu, 12);
    });

    test('gtrParamsFromRateMatrix recovers (exch-simplex, π) from a reversible Q (seed from model)', () => {
        const pi = [0.4, 0.3, 0.2, 0.1];
        const S = [1.0, 2.0, 0.5, 1.5, 3.0, 0.8];   // 6 exchangeabilities, i<j lexicographic
        const Q = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
        let idx = 0;
        for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) {
            const e = S[idx++]; Q.setRate(i, j, e * pi[j]); Q.setRate(j, i, e * pi[i]);
        }
        Q.setNegativeDiagonal();
        const got = gtrParamsFromRateMatrix(Q);
        for (let i = 0; i < 4; i++) expect(got.frequencies[i]).toBeCloseTo(pi[i], 12);   // freq == π
        const Z = S.reduce((a, b) => a + b, 0);
        for (let i = 0; i < 6; i++) expect(got.exchangeabilities[i]).toBeCloseTo(S[i] / Z, 12);  // exch ∝ S
        expect(got.exchangeabilities.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);     // simplex
        // round-trip: the folded Q is the original up to ONE constant scale (1/Z) —
        // i.e. the seed reproduces the model's RELATIVE rates exactly.
        const seeded = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
            ['gtr.frequencies', { kind: 'RealArray', value: got.frequencies }],
        ]);
        const Qf = (tkf92ParamsFromState(seeded, params).sub as DenseRateMatrix).getMatrix();
        const r01 = (Qf.get([0, 1]) as number) / (Q.getMatrix().get([0, 1]) as number);
        expect((Qf.get([2, 3]) as number) / (Q.getMatrix().get([2, 3]) as number)).toBeCloseTo(r01, 12);
    });

    test('#163 default seed from a UNIT-RATE reversible Q reproduces it exactly', () => {
        // Build a reversible Q, normalize it to unit expected rate, then seed GTR from
        // it via gtrParamsFromRateMatrix and fold WITHOUT a normalize slot (default-on
        // normalization).  The folded Q must equal the input bit-close — the property
        // that makes seeding from LG faithful (Δ logL = 0).
        const pi = [0.4, 0.3, 0.2, 0.1];
        const S = [1.0, 2.0, 0.5, 1.5, 3.0, 0.8];
        const Q0 = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
        let idx = 0;
        for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) {
            const e = S[idx++]; Q0.setRate(i, j, e * pi[j]); Q0.setRate(j, i, e * pi[i]);
        }
        Q0.setNegativeDiagonal();
        // normalize Q0 to unit rate
        const M0 = Q0.getMatrix(); let mu = 0; for (let i = 0; i < 4; i++) mu -= pi[i] * (M0.get([i, i]) as number);
        const Qunit = new DenseRateMatrix(createDummyAlphabetMapping(alphabet), pi);
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Qunit.setRate(i, j, (M0.get([i, j]) as number) / mu);
        Qunit.setNegativeDiagonal();
        // seed from the unit-rate Q and fold with the DEFAULT (no normalize slot ⇒ normalize on)
        const got = gtrParamsFromRateMatrix(Qunit);
        const seeded = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: got.exchangeabilities }],
            ['gtr.frequencies', { kind: 'RealArray', value: got.frequencies }],
        ]);
        const Qf = (tkf92ParamsFromState(seeded, params).sub as DenseRateMatrix).getMatrix();
        const Mu = Qunit.getMatrix();
        for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
            expect(Qf.get([i, j]) as number).toBeCloseTo(Mu.get([i, j]) as number, 10);
        }
    });

    test('gtrSubstitutionPrior seeds the slots from init (not a prior draw)', () => {
        const ex = [0.1, 0.2, 0.1, 0.2, 0.3, 0.1], fr = [0.25, 0.25, 0.25, 0.25];
        const term = gtrSubstitutionPrior({ alphabetSize: 4, init: { exchangeabilities: ex, frequencies: fr } });
        let s = 7; const rng = (): number => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
        const slots = term.sampleInitial(rng, { history: null as never, extra: new Map<string, StateSlot>() });
        expect(slots.get('gtr.exchangeabilities')!.value).toEqual(ex);
        expect(slots.get('gtr.frequencies')!.value).toEqual(fr);
    });

    test('log-Gaussian simplex move samples a known (skewed) Dirichlet target — Hastings ratio is correct', () => {
        // Standalone MH on a 3-simplex: the operator's propose() + its Hastings
        // ratio, against an analytic Dirichlet(2,4,3) target (skewed, so the move
        // must do real work).  A wrong Jacobian (e.g. dropping the (n-2) term)
        // would tilt the stationary distribution ⇒ the marginal means would miss.
        const alpha = [2, 4, 3];                 // target; means α_i/Σα = .222/.444/.333
        const Z = alpha.reduce((a, b) => a + b, 0);
        const SLOT = 'gtr.exchangeabilities';     // k=3 ⇒ exch length 3
        const op = gtrSubstitutionPrior({ alphabetSize: 3, exchOpSigma: 0.45 }).operators
            .find((o) => o.name === 'exchSlide')!;
        const mkState = (v: number[]) => ({ history: null as any, extra: new Map<string, StateSlot>([[SLOT, { kind: 'RealArray', value: v }]]) });
        let s = 20260623; const rng = (): number => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; };
        let cur = [1 / 3, 1 / 3, 1 / 3];
        let curLT = logDirichletDensity(cur, alpha);
        const sums = [0, 0, 0]; let nKept = 0;
        const ITERS = 300000, BURN = 30000;
        for (let it = 0; it < ITERS; it++) {
            const { proposed, logHR } = op.propose(mkState(cur), rng);
            const prop = proposed.extra.get(SLOT)!.value as number[];
            const propLT = logDirichletDensity(prop, alpha);
            if (Math.log(rng()) < logHR + propLT - curLT) { cur = prop; curLT = propLT; }
            if (it >= BURN) { for (let i = 0; i < 3; i++) sums[i] += cur[i]; nKept++; }
        }
        const means = sums.map((m) => m / nKept);
        // eslint-disable-next-line no-console
        console.log(`log-Gaussian simplex DB: means [${means.map((m) => m.toFixed(3)).join(', ')}] vs target [${alpha.map((a) => (a / Z).toFixed(3)).join(', ')}]`);
        for (let i = 0; i < 3; i++) expect(Math.abs(means[i] - alpha[i] / Z)).toBeLessThan(0.02);
    }, 30000);

    test('gtrSubstitutionPrior: gtr.normalize slot always registered; default value 1, normalize:false ⇒ 0 (#163)', () => {
        let s = 12345;
        const rng = (): number => { s = (s * 1664525 + 1013904223) % 2147483647; return s / 2147483647; };
        const partial = { history: null as never, extra: new Map<string, StateSlot>() };
        const def = gtrSubstitutionPrior({ alphabetSize: 4 });                    // default ⇒ normalize on
        const off = gtrSubstitutionPrior({ alphabetSize: 4, normalize: false });  // --no-gtr-normalize
        expect(def.stateSchema.some((e) => e.slotName === 'gtr.normalize')).toBe(true);
        expect(off.stateSchema.some((e) => e.slotName === 'gtr.normalize')).toBe(true);
        const defSlots = def.sampleInitial(rng, partial);
        const offSlots = off.sampleInitial(rng, partial);
        expect((defSlots.get('gtr.normalize')!.value as number[])[0]).toBe(1);
        expect((offSlots.get('gtr.normalize')!.value as number[])[0]).toBe(0);
    });
});
