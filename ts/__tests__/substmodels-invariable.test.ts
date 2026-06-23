/**
 * F2.4 +I — invariable-sites class.  Tests the term wiring + the
 * compose-with-Γ behaviour of `tkf92ParamsFromState`.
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
import { invariableSitesPrior } from '../substmodels/invariable';
import { gammaIidRateMixture } from '../substmodels/gamma';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('invariableSitesPrior: term wiring', () => {
    test('sampleInitial populates the slot with a value in (0, 1)', () => {
        let prev = 7;
        const rng = () => {
            prev = (prev * 1664525 + 1013904223) % 2147483647;
            return prev / 2147483647;
        };
        const term = invariableSitesPrior({});
        for (let trial = 0; trial < 20; trial++) {
            const slots = term.sampleInitial(rng as any, { history: null as any, extra: new Map() });
            const p = (slots.get('rates.invariantFraction')!.value as number[])[0];
            expect(p).toBeGreaterThan(0);
            expect(p).toBeLessThan(1);
        }
    });

    test('logProb evaluates Beta(1,1) = uniform: 0 on the open interval', () => {
        const term = invariableSitesPrior({ priorBetaA: 1, priorBetaB: 1 });
        // Beta(1,1) density is 1, so log density is 0.
        for (const p of [0.1, 0.5, 0.9]) {
            const extra = new Map<string, StateSlot>([
                ['rates.invariantFraction', { kind: 'RealArray', value: [p] }],
            ]);
            expect(term.logProb({ history: null as any, extra })).toBeCloseTo(0, 12);
        }
    });

    test('logProb evaluates Beta(2,3) closed form', () => {
        const term = invariableSitesPrior({ priorBetaA: 2, priorBetaB: 3 });
        const p = 0.3;
        // Beta(2,3) density: x^(2-1) (1-x)^(3-1) / B(2,3) = x (1-x)^2 / (1/12)
        //                  = 12 x (1-x)^2.
        const expected = Math.log(12 * p * (1 - p) ** 2);
        const extra = new Map<string, StateSlot>([
            ['rates.invariantFraction', { kind: 'RealArray', value: [p] }],
        ]);
        expect(term.logProb({ history: null as any, extra })).toBeCloseTo(expected, 10);
    });

    test('logProb returns -Infinity at boundary', () => {
        const term = invariableSitesPrior({});
        for (const p of [0, 1, -0.1, 1.5]) {
            const extra = new Map<string, StateSlot>([
                ['rates.invariantFraction', { kind: 'RealArray', value: [p] }],
            ]);
            expect(term.logProb({ history: null as any, extra })).toBe(-Infinity);
        }
    });

    test('pInvSlide proposes a value in (0, 1) and computes a finite logHR', () => {
        const term = invariableSitesPrior({ pInvSlideSigma: 0.5 });
        const op = term.operators[0];
        const state = {
            history: null as any,
            extra: new Map<string, StateSlot>([
                ['rates.invariantFraction', { kind: 'RealArray', value: [0.3] }],
            ]),
        };
        for (let trial = 0; trial < 20; trial++) {
            const { proposed, logHR } = op.propose(state, Math.random);
            const newP = (proposed.extra.get('rates.invariantFraction')!.value as number[])[0];
            expect(newP).toBeGreaterThan(0);
            expect(newP).toBeLessThan(1);
            expect(Number.isFinite(logHR)).toBe(true);
            // Jacobian: log[p(1-p) / (p'(1-p'))] form.  Sanity check sign:
            // moving toward the centre (p'(1-p') larger) gives negative logHR.
            const expected = Math.log(newP) + Math.log(1 - newP)
                           - Math.log(0.3) - Math.log(0.7);
            expect(logHR).toBeCloseTo(expected, 12);
        }
    });
});

describe('tkf92ParamsFromState: +I and +I+Γ composition', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);

    test('+I alone (Γ absent) produces a 2-block BlockyRateMatrix', () => {
        const extra = new Map<string, StateSlot>([
            ['rates.invariantFraction', { kind: 'RealArray', value: [0.25] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p).not.toBe(params);
        expect(p.sub).toBeInstanceOf(BlockyRateMatrix);
        expect(p.sub.getSize()).toBe(2 * alphabet.length);  // invariant + standard
        const components = p.sub.getConnectedComponents();
        expect(components.length).toBe(2);
        // Weights are [0.25, 0.75]; per-state eqm probs are
        // weights[b] · π[i].  Sum over the augmented alphabet should be 1.
        const eqm = p.sub.getEqmProbs();
        expect(eqm.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    });

    test('+I+Γ composition: K+1 blocks', () => {
        const extra = new Map<string, StateSlot>([
            ['rates.gammaAlpha', { kind: 'RealArray', value: [0.5] }],
            ['rates.gammaK',     { kind: 'RealArray', value: [4] }],
            ['rates.invariantFraction', { kind: 'RealArray', value: [0.2] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        expect(p.sub).toBeInstanceOf(BlockyRateMatrix);
        expect(p.sub.getSize()).toBe((4 + 1) * alphabet.length);
        const components = p.sub.getConnectedComponents();
        expect(components.length).toBe(5);
        const eqm = p.sub.getEqmProbs();
        expect(eqm.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    });

    test('+I with p_inv = 0 still creates a BlockyRateMatrix (degenerate but valid)', () => {
        const extra = new Map<string, StateSlot>([
            ['rates.invariantFraction', { kind: 'RealArray', value: [0] }],
        ]);
        const p = tkf92ParamsFromState(extra, params);
        // Slot is present so the fold engages; resulting Q has the invariant
        // block at weight 0, base block at weight 1.  Still a BlockyRateMatrix.
        expect(p.sub).toBeInstanceOf(BlockyRateMatrix);
    });

    test('p_inv out of [0, 1) throws', () => {
        expect(() => tkf92ParamsFromState(
            new Map([['rates.invariantFraction', { kind: 'RealArray', value: [1] }]]),
            params,
        )).toThrow(/0, 1/);
        expect(() => tkf92ParamsFromState(
            new Map([['rates.invariantFraction', { kind: 'RealArray', value: [-0.1] }]]),
            params,
        )).toThrow(/0, 1/);
    });

    test('+I likelihood differs from pure-Γ likelihood', async () => {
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
        const llBase = await makeTKFLogLikelihood(baseParams)(h0);
        const llWithI = await makeTKFLogLikelihood(tkf92ParamsFromState(
            new Map([['rates.invariantFraction', { kind: 'RealArray', value: [0.3] }]]),
            baseParams,
        ))(h0);
        expect(Number.isFinite(llBase)).toBe(true);
        expect(Number.isFinite(llWithI)).toBe(true);
        // +I should change the likelihood (proves the invariant block engages).
        expect(Math.abs(llWithI - llBase)).toBeGreaterThan(0.01);
    });
});

describe('invariableSitesPrior: end-to-end through runMCMC', () => {
    test('chain runs with +I term registered; pInvSlide gets exercised', async () => {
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
        const term = invariableSitesPrior({ priorBetaA: 1, priorBetaB: 9, pInvSlideSigma: 0.5 });
        const res = await runMCMC(h0, {
            seed: 20260610, numIterations: 30, params,
            moveWeights: { alignSubtree: 0.2, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [term],
        } as any);
        expect(res.acceptanceCounts.termOperator.proposed).toBeGreaterThan(0);
        const stats = res.termOpAcceptanceCounts.get('invariableSitesPrior.pInvSlide');
        expect(stats).toBeDefined();
        expect(stats!.proposed).toBeGreaterThan(0);
        for (const v of res.logLikelihoods) expect(Number.isFinite(v)).toBe(true);
    }, 60000);

    test('+I+Γ chain runs with both terms registered and slots non-conflicting', async () => {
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
        const iTerm = invariableSitesPrior({});
        const gTerm = gammaIidRateMixture({ K: 4 });
        const res = await runMCMC(h0, {
            seed: 20260611, numIterations: 20, params,
            moveWeights: { alignSubtree: 0.2, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            priorTerms: [iTerm, gTerm],
        } as any);
        // No ownership conflict; both terms got operators scheduled.
        const iStats = res.termOpAcceptanceCounts.get('invariableSitesPrior.pInvSlide');
        const gStats = res.termOpAcceptanceCounts.get('gammaIidRateMixture.alphaSlide');
        expect(iStats).toBeDefined();
        expect(gStats).toBeDefined();
        for (const v of res.logLikelihoods) expect(Number.isFinite(v)).toBe(true);
    }, 60000);
});

// #163: MrBayes +I convention — the variable classes are rescaled by 1/(1−pInv)
// so the rate averaged over the invariable/variable mixture is the base rate for
// EVERY pInv (was base·(1−pInv) before the fix, confounding pInv with branch length).
describe('#163 +I rescaling keeps the overall mean rate independent of pInv (MrBayes)', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const params = dnaParams(0.05, 0.06, 0.3, alphabet);   // uniform base Q (rate 0.75)
    // overall mixture mean rate = expected rate of the class-weighted-average Q.
    const mixtureRate = (extra: Map<string, StateSlot>): number => {
        const sub: any = tkf92ParamsFromState(extra, params).sub;
        const D = sub.getRepresentativeDense ? sub.getRepresentativeDense() : sub;
        const M = D.getMatrix(), pi = D.getEqmProbs();
        let r = 0; for (let i = 0; i < pi.length; i++) r -= pi[i] * (M.get([i, i]) as number);
        return r;
    };
    const baseRate = (() => {
        const M = params.sub.getMatrix(), pi = params.sub.getEqmProbs();
        let r = 0; for (let i = 0; i < pi.length; i++) r -= pi[i] * (M.get([i, i]) as number);
        return r;
    })();
    const withPInv = (p: number, withGamma: boolean): Map<string, StateSlot> => {
        const m = new Map<string, StateSlot>([['rates.invariantFraction', { kind: 'RealArray', value: [p] }]]);
        if (withGamma) { m.set('rates.gammaAlpha', { kind: 'RealArray', value: [0.7] }); m.set('rates.gammaK', { kind: 'RealArray', value: [4] }); }
        return m;
    };
    test('+I alone: mean rate constant across pInv = base rate', () => {
        for (const p of [0.1, 0.4, 0.7, 0.9]) {
            expect(mixtureRate(withPInv(p, false))).toBeCloseTo(baseRate, 10);
        }
    });
    test('+Γ+I: mean rate constant across pInv = base rate', () => {
        for (const p of [0.1, 0.5, 0.8]) {
            expect(mixtureRate(withPInv(p, true))).toBeCloseTo(baseRate, 10);
        }
    });
});
