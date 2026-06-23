/**
 * F2.1 — GTR substitution-model parameterisation: Dirichlet helpers, the
 * model→slot decomposition (`gtrParamsFromRateMatrix`), the `tkf92ParamsFromState`
 * GTR fold (incl. #163 unit-rate normalization), and the wiring of the
 * data-informed Holmes-Rubin block-Gibbs term (`gtrBlockGibbsPrior`,
 * `\secref{subparamgibbs}`) that owns the GTR slots.  The retired single-component
 * log-Gaussian simplex moves are gone; the block-Gibbs detailed-balance is
 * covered by `_stat_hr_blockgibbs_db`.
 */
import { parseTreeAndMSA } from '../history';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import { sampleDirichlet, logDirichletDensity, gtrParamsFromRateMatrix } from '../substmodels/gtr';
import { gtrBlockGibbsPrior } from '../substmodels/gtr-blockgibbs';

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

describe('gtrBlockGibbsPrior: term wiring', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);
    const seed = { exchangeabilities: [0.1, 0.2, 0.1, 0.2, 0.3, 0.1], frequencies: [0.3, 0.2, 0.2, 0.3] };
    const mkRng = (s0: number) => { let s = s0; return () => { s = (s * 1103515245 + 12345) & 0x7fffffff; return s / 0x7fffffff; }; };

    test('sampleInitial seeds the canonical slots from init (exch, freq, normalize=[1] default-on)', () => {
        const term = gtrBlockGibbsPrior(params, { init: seed });
        const slots = term.sampleInitial!(mkRng(1), { history: null as never, extra: new Map<string, StateSlot>() });
        expect(slots.get('gtr.exchangeabilities')!.value).toEqual(seed.exchangeabilities);
        expect(slots.get('gtr.frequencies')!.value).toEqual(seed.frequencies);
        expect((slots.get('gtr.normalize')!.value as number[])[0]).toBe(1);
    });

    test('normalize:false ⇒ gtr.normalize=[0]', () => {
        const term = gtrBlockGibbsPrior(params, { init: seed, normalize: false });
        const slots = term.sampleInitial!(mkRng(2), { history: null as never, extra: new Map<string, StateSlot>() });
        expect((slots.get('gtr.normalize')!.value as number[])[0]).toBe(0);
    });

    test('two operators: frequency weight 1, exchangeability weight 0 by default (weakly identified)', () => {
        const ops = gtrBlockGibbsPrior(params, { init: seed }).operators!;
        expect(ops.length).toBe(2);
        expect(ops.find(o => o.name === 'exchBlockGibbs')!.weight).toBe(0);
        expect(ops.find(o => o.name === 'freqSlide')!.weight).toBe(1);
    });

    test('exchWeight opt-in turns exchangeability sampling on', () => {
        const ops = gtrBlockGibbsPrior(params, { init: seed, exchWeight: 2 }).operators!;
        expect(ops.find(o => o.name === 'exchBlockGibbs')!.weight).toBe(2);
    });

    test('logProb sums Gamma(exch)+Dirichlet(freq) priors (finite); 0 when slots absent', () => {
        const term = gtrBlockGibbsPrior(params, { init: seed });
        const extra = new Map<string, StateSlot>([
            ['gtr.exchangeabilities', { kind: 'RealArray', value: seed.exchangeabilities }],
            ['gtr.frequencies', { kind: 'RealArray', value: seed.frequencies }],
        ]);
        expect(Number.isFinite(term.logProb!({ history: null as never, extra }))).toBe(true);
        expect(term.logProb!({ history: null as never, extra: new Map() })).toBe(0);
    });

    test('both operators propose valid slots on a real history (freq stays a simplex, exch positive)', () => {
        const L = 12;
        const newick = '((A:0.2,B:0.3)P:0.15,C:0.25)R;';
        const history = parseTreeAndMSA(newick,
            new Map([['A', 'ACGTACGTACGT'], ['B', 'ACGTACGAACGT'], ['C', 'ACGTTCGTACGT'],
            ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any), alphabet, '-').history;
        const term = gtrBlockGibbsPrior(params, { init: seed, exchWeight: 1, blockSize: 2 });
        const rng = mkRng(7);
        const extra = term.sampleInitial!(rng, { history, extra: new Map<string, StateSlot>() });
        const state = { history, extra };
        for (const op of term.operators!) {
            const { proposed, logHR } = op.propose(state, rng);
            // exch block-Gibbs always finite; freq logit-RW returns -∞ on a boundary rejection.
            expect(logHR === -Infinity || Number.isFinite(logHR)).toBe(true);
            const fr = proposed.extra.get('gtr.frequencies')!.value as number[];
            expect(fr.reduce((a, v) => a + v, 0)).toBeCloseTo(1, 10);
            for (const v of proposed.extra.get('gtr.exchangeabilities')!.value as number[]) expect(v).toBeGreaterThan(0);
        }
    });

    test('freqSlide (logit-RW) samples a known skewed Dirichlet target — Hastings ratio correct', () => {
        // Standalone MH on a 3-simplex: the freq operator's propose() + Hastings ratio
        // against an analytic Dirichlet(2,4,3) target (skewed, so the move must work).
        // A wrong simplex Jacobian (e.g. dropping the (n-2) term) would tilt the
        // stationary distribution and the marginal means would miss.  This is the freq
        // sampler the data-informed Dirichlet move (which froze π) was replaced by.
        const alpha = [2, 4, 3];
        const Z = alpha.reduce((a, b) => a + b, 0);
        const SLOT = 'gtr.frequencies';
        const base3 = dnaParams(0.05, 0.06, 0.3, ['A', 'C', 'G']);
        const op = gtrBlockGibbsPrior(base3, { freqOpSigma: 0.45 }).operators!.find(o => o.name === 'freqSlide')!;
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
        const means = sums.map(m => m / nKept);
        for (let i = 0; i < 3; i++) expect(Math.abs(means[i] - alpha[i] / Z)).toBeLessThan(0.02);
    }, 30000);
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
});
