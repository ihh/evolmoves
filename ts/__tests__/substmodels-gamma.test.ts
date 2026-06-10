/**
 * Tests for the IID discretized-Γ rate-mixture term (Yang 1994).  The
 * Felsenstein infrastructure already supports site-class mixtures via
 * BlockyRateMatrix + partial-observation maps end-to-end across TS,
 * WASM, and WGSL — this test file exercises the term-side wiring:
 * Yang rate quantiles, the term's prior + operator, and the
 * end-to-end runner integration through `tkf92ParamsFromState`.
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseTreeAndMSA } from '../history';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params, tkf92ParamsFromState } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { StateSlot } from '../priors';
import { makeTKFLogLikelihood } from '../mcmc';
import {
    regularizedLowerIncompleteGamma,
    inverseRegularizedLowerIncompleteGamma,
    yangGammaRates,
    gammaIidRateMixture,
} from '../substmodels/gamma';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('regularizedLowerIncompleteGamma', () => {
    test('boundary values', () => {
        expect(regularizedLowerIncompleteGamma(1, 0)).toBe(0);
        // Exponential CDF: P(1, x) = 1 - e^{-x}.
        expect(regularizedLowerIncompleteGamma(1, 1)).toBeCloseTo(1 - Math.exp(-1), 10);
        expect(regularizedLowerIncompleteGamma(1, 5)).toBeCloseTo(1 - Math.exp(-5), 10);
    });

    test('a=2: P(2, x) = 1 - (1+x)e^{-x}', () => {
        for (const x of [0.1, 0.5, 1, 2, 5]) {
            const expected = 1 - (1 + x) * Math.exp(-x);
            expect(regularizedLowerIncompleteGamma(2, x)).toBeCloseTo(expected, 10);
        }
    });

    test('series and continued-fraction regimes agree at the boundary', () => {
        // For a=3, x=4 is just above a+1=4; check continuity.  Series and
        // CF expansions both converge to the true value but with different
        // residuals at the matching point; 1e-6 is well within the bound
        // for double-precision evaluations of either tail at this regime.
        const eps = 1e-6;
        const left = regularizedLowerIncompleteGamma(3, 4 - eps);
        const right = regularizedLowerIncompleteGamma(3, 4 + eps);
        expect(Math.abs(left - right)).toBeLessThan(1e-5);
    });

    test('asymptote at large x is 1', () => {
        expect(regularizedLowerIncompleteGamma(0.5, 1000)).toBeCloseTo(1, 10);
        expect(regularizedLowerIncompleteGamma(5, 1000)).toBeCloseTo(1, 10);
    });

    test('rejects invalid inputs', () => {
        expect(() => regularizedLowerIncompleteGamma(0, 1)).toThrow();
        expect(() => regularizedLowerIncompleteGamma(-1, 1)).toThrow();
        expect(() => regularizedLowerIncompleteGamma(1, -1)).toThrow();
    });
});

describe('inverseRegularizedLowerIncompleteGamma', () => {
    test('boundaries', () => {
        expect(inverseRegularizedLowerIncompleteGamma(1, 0)).toBe(0);
        expect(inverseRegularizedLowerIncompleteGamma(1, 1)).toBe(Infinity);
    });

    test('round-trip through regularizedLowerIncompleteGamma', () => {
        for (const a of [0.3, 1, 2, 5]) {
            for (const p of [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]) {
                const x = inverseRegularizedLowerIncompleteGamma(a, p);
                const pBack = regularizedLowerIncompleteGamma(a, x);
                expect(pBack).toBeCloseTo(p, 8);
            }
        }
    });
});

describe('yangGammaRates', () => {
    test('K=1 is degenerate single-rate [1.0]', () => {
        for (const alpha of [0.1, 0.5, 1, 2, 10]) {
            expect(yangGammaRates(1, alpha)).toEqual([1.0]);
        }
    });

    test('mean of K rates is exactly 1 (post-renormalisation)', () => {
        for (const K of [2, 4, 8, 16]) {
            for (const alpha of [0.1, 0.5, 1, 2, 5]) {
                const rates = yangGammaRates(K, alpha);
                expect(rates.length).toBe(K);
                const mean = rates.reduce((s, r) => s + r, 0) / K;
                expect(mean).toBeCloseTo(1.0, 12);
                for (const r of rates) expect(r).toBeGreaterThan(0);
            }
        }
    });

    test('large α concentrates rates near 1 (variance shrinks)', () => {
        const ratesSmall = yangGammaRates(4, 0.1);
        const ratesLarge = yangGammaRates(4, 100);
        const variance = (rs: number[]) => {
            const m = rs.reduce((s, r) => s + r, 0) / rs.length;
            return rs.reduce((s, r) => s + (r - m) ** 2, 0) / rs.length;
        };
        expect(variance(ratesLarge)).toBeLessThan(variance(ratesSmall) / 100);
    });

    test('rates are strictly increasing within a category set', () => {
        for (const alpha of [0.3, 1, 3]) {
            const rates = yangGammaRates(8, alpha);
            for (let k = 1; k < rates.length; k++) {
                expect(rates[k]).toBeGreaterThan(rates[k - 1]);
            }
        }
    });

    test('rejects invalid K and alpha', () => {
        expect(() => yangGammaRates(0, 1)).toThrow();
        expect(() => yangGammaRates(-1, 1)).toThrow();
        expect(() => yangGammaRates(2.5 as any, 1)).toThrow();
        expect(() => yangGammaRates(4, 0)).toThrow();
        expect(() => yangGammaRates(4, -1)).toThrow();
        expect(() => yangGammaRates(4, NaN)).toThrow();
    });
});

describe('gammaIidRateMixture: term wiring', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('sampleInitial populates both canonical slots', () => {
        const term = gammaIidRateMixture({ K: 4 });
        // Deterministic RNG for the initial draw.
        const seq = [0.5, 0.5];
        let i = 0;
        const rng = () => seq[i++ % seq.length];
        const slots = term.sampleInitial(rng as any, { history: null as any, extra: new Map() });
        expect(slots.has('rates.gammaAlpha')).toBe(true);
        expect(slots.has('rates.gammaK')).toBe(true);
        expect((slots.get('rates.gammaK')!.value as number[])[0]).toBe(4);
        const alpha = (slots.get('rates.gammaAlpha')!.value as number[])[0];
        expect(alpha).toBeGreaterThan(0);
        expect(Number.isFinite(alpha)).toBe(true);
    });

    test('logProb evaluates the prior on α correctly (Exp default)', () => {
        const term = gammaIidRateMixture({ K: 4, alphaPrior: { kind: 'exp', rate: 2 } });
        const extra = new Map<string, StateSlot>([
            ['rates.gammaAlpha', { kind: 'RealArray', value: [1.5] }],
            ['rates.gammaK', { kind: 'RealArray', value: [4] }],
        ]);
        const expected = Math.log(2) - 2 * 1.5;
        expect(term.logProb({ history: null as any, extra })).toBeCloseTo(expected, 12);
    });

    test('logProb evaluates the lognormal prior', () => {
        const term = gammaIidRateMixture({ K: 4, alphaPrior: { kind: 'lognormal', mu: 0, sigma: 1 } });
        const extra = new Map<string, StateSlot>([
            ['rates.gammaAlpha', { kind: 'RealArray', value: [Math.E] }],
            ['rates.gammaK', { kind: 'RealArray', value: [4] }],
        ]);
        // Lognormal at α = e: la = 1, density = exp(-1 - 0 - 0.5 ln(2π) - 0.5).
        const expected = -1 - 0.5 * Math.log(2 * Math.PI) - 0.5;
        expect(term.logProb({ history: null as any, extra })).toBeCloseTo(expected, 12);
    });

    test('alphaSlide produces a proposal with positive α and matching Jacobian Hastings', () => {
        const term = gammaIidRateMixture({ K: 4, alphaSlideSigma: 0.3 });
        const op = term.operators[0];
        const state = {
            history: null as any,
            extra: new Map<string, StateSlot>([
                ['rates.gammaAlpha', { kind: 'RealArray', value: [1.0] }],
                ['rates.gammaK', { kind: 'RealArray', value: [4] }],
            ]),
        };
        // Use Math.random for noise; assert structural properties only.
        const { proposed, logHR } = op.propose(state, Math.random);
        const newAlpha = (proposed.extra.get('rates.gammaAlpha')!.value as number[])[0];
        expect(newAlpha).toBeGreaterThan(0);
        expect(Number.isFinite(newAlpha)).toBe(true);
        // Hastings: log(α'/α) for the log-RW Jacobian.
        expect(logHR).toBeCloseTo(Math.log(newAlpha / 1.0), 12);
        // K slot unchanged.
        expect((proposed.extra.get('rates.gammaK')!.value as number[])[0]).toBe(4);
    });
});

describe('tkf92ParamsFromState: Γ-mixture fold', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('K=1 is identity (object identity preserved)', () => {
        const extra = new Map<string, StateSlot>([
            ['rates.gammaAlpha', { kind: 'RealArray', value: [1.0] }],
            ['rates.gammaK', { kind: 'RealArray', value: [1] }],
        ]);
        expect(tkf92ParamsFromState(extra, params)).toBe(params);
    });

    test('K=4 produces a BlockyRateMatrix with 4 connected components', () => {
        const extra = new Map<string, StateSlot>([
            ['rates.gammaAlpha', { kind: 'RealArray', value: [0.5] }],
            ['rates.gammaK', { kind: 'RealArray', value: [4] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p).not.toBe(params);
        expect(p.sub).toBeInstanceOf(BlockyRateMatrix);
        expect(p.sub.getSize()).toBe(4 * alphabet.length);  // augmented alphabet
        const components = p.sub.getConnectedComponents();
        expect(components.length).toBe(4);
        for (const c of components) expect(c.length).toBe(alphabet.length);
    });

    test('paired-slot enforcement: alpha without K throws', () => {
        expect(() => tkf92ParamsFromState(
            new Map([['rates.gammaAlpha', { kind: 'RealArray', value: [1.0] }]]),
            params,
        )).toThrow(/gammaK/);
    });

    test('paired-slot enforcement: K without alpha throws', () => {
        expect(() => tkf92ParamsFromState(
            new Map([['rates.gammaK', { kind: 'RealArray', value: [4] }]]),
            params,
        )).toThrow(/gammaAlpha/);
    });

    test('non-integer K throws', () => {
        expect(() => tkf92ParamsFromState(
            new Map([
                ['rates.gammaAlpha', { kind: 'RealArray', value: [1.0] }],
                ['rates.gammaK', { kind: 'RealArray', value: [3.5] }],
            ]),
            params,
        )).toThrow(/integer/);
    });

    test('Γ-mixture likelihood differs from single-rate likelihood', async () => {
        // Build a tiny 3-leaf history at a moderate divergence; compute logL
        // under the base (single-rate) Q vs the 4-category Γ-mixture Q with
        // moderately small α (lots of variance in the rates).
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
        const baseParams = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], dna01);
        const llSingle = await makeTKFLogLikelihood(baseParams)(h0);
        const mixtureParams = tkf92ParamsFromState(
            new Map([
                ['rates.gammaAlpha', { kind: 'RealArray', value: [0.3] }],
                ['rates.gammaK', { kind: 'RealArray', value: [4] }],
            ]),
            baseParams,
        );
        const llMixture = await makeTKFLogLikelihood(mixtureParams)(h0);
        expect(Number.isFinite(llSingle)).toBe(true);
        expect(Number.isFinite(llMixture)).toBe(true);
        // Different values prove the mixture fold is actually engaged.
        expect(Math.abs(llMixture - llSingle)).toBeGreaterThan(0.1);
    });
});

describe('gammaIidRateMixture: end-to-end through runMCMC', () => {
    test('chain runs with the Γ-mixture term registered', async () => {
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
        const term = gammaIidRateMixture({ K: 4, alphaPrior: { kind: 'exp', rate: 1 }, alphaSlideSigma: 0.5, alphaOpWeight: 1 });
        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 20, params,
            moveWeights: { alignSubtree: 0.5, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);
        // The term-op selection happens with weight 1 against alignSubtree's
        // 0.5, so the chain should have proposed at least a few term-ops.
        expect(res.acceptanceCounts.termOperator.proposed).toBeGreaterThan(0);
        expect(res.termOpAcceptanceCounts.get('gammaIidRateMixture.alphaSlide')).toBeDefined();
        // logLikelihoods finite throughout (no Felsenstein/Blocky misalignment).
        for (const v of res.logLikelihoods) expect(Number.isFinite(v)).toBe(true);
    }, 60000);
});
