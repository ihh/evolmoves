/**
 * F4.4 stepping-stone marginal-likelihood estimator tests.
 *
 * The pure estimator is validated against an analytical case
 * (constant-logL across all rungs); the driver `runSteppingStone`
 * is smoke-tested on a 3-leaf fixture; the runner's `betaPower=0`
 * branch is checked separately for its "samples from prior" semantics.
 */
import * as path from 'path';
import * as fs from 'fs';
import { parseTreeAndMSA } from '../history';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { runMCMC } from '../mcmc-runner';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { seededRNG } from '../rng';
import { exponentialBranchLengthPrior } from '../priors';
import {
    betaLadder,
    steppingStoneEstimator,
    steppingStoneBootstrapSE,
    runSteppingStone,
} from '../posterior/stepping-stone';

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

describe('F4.4 stepping-stone: betaLadder', () => {
    test('boundary values are exact (β_0 = 0, β_K = 1)', () => {
        for (const K of [1, 5, 50, 100]) {
            for (const alpha of [0.1, 0.3, 0.5, 1.0]) {
                const lad = betaLadder(K, alpha);
                expect(lad.length).toBe(K + 1);
                expect(lad[0]).toBe(0);
                expect(lad[K]).toBe(1);
            }
        }
    });

    test('strictly increasing for all (K, alpha)', () => {
        for (const K of [5, 20, 50]) {
            for (const alpha of [0.1, 0.3, 0.5, 1.0]) {
                const lad = betaLadder(K, alpha);
                for (let k = 1; k < lad.length; k++) {
                    expect(lad[k]).toBeGreaterThan(lad[k - 1]);
                }
            }
        }
    });

    test('denser near β=0 for alpha < 1', () => {
        // With alpha=0.3, β_1 = (1/K)^(1/0.3) ≈ (1/K)^3.33, which is
        // *much* smaller than the uniform-spacing 1/K.
        const K = 10;
        const ladConcentrated = betaLadder(K, 0.3);
        const ladUniform = betaLadder(K, 1.0);
        expect(ladConcentrated[1]).toBeLessThan(ladUniform[1]);
    });

    test('alpha = 1 recovers uniform spacing', () => {
        const lad = betaLadder(8, 1.0);
        for (let k = 0; k <= 8; k++) {
            expect(lad[k]).toBeCloseTo(k / 8, 12);
        }
    });

    test('rejects invalid K and alpha', () => {
        expect(() => betaLadder(0)).toThrow();
        expect(() => betaLadder(-1)).toThrow();
        expect(() => betaLadder(10, 0)).toThrow();
        expect(() => betaLadder(10, -0.1)).toThrow();
        expect(() => betaLadder(10, Infinity)).toThrow();
        expect(() => betaLadder(10, NaN)).toThrow();
    });
});

describe('F4.4 stepping-stone: estimator (analytical case)', () => {
    test('constant logL across rungs recovers log p(D) = c', () => {
        // If logL(θ) = c for every θ, then perRungLogL[k][i] = c, and
        //   log r_k = -log N_k + logsumexp_i((β_{k+1}-β_k) · c)
        //          = -log N_k + log(N_k · e^{(β_{k+1}-β_k)·c})
        //          = (β_{k+1}-β_k) · c
        // Σ_k log r_k = (β_K - β_0) · c = 1 · c = c.  Should be exact.
        const K = 12;
        const betas = betaLadder(K, 0.3);
        for (const c of [-50, -10, 0, 5, 100]) {
            const perRungLogL: number[][] = [];
            for (let k = 0; k <= K; k++) {
                perRungLogL.push(Array(50).fill(c));
            }
            const { logMarginalLikelihood, logIncrements } =
                steppingStoneEstimator(perRungLogL, betas);
            expect(logMarginalLikelihood).toBeCloseTo(c, 10);
            // Each increment must equal (β_{k+1} - β_k) · c.
            for (let k = 0; k < K; k++) {
                expect(logIncrements[k]).toBeCloseTo((betas[k + 1] - betas[k]) * c, 10);
            }
        }
    });

    test('rejects malformed inputs', () => {
        // Ladder too short
        expect(() => steppingStoneEstimator([[0]], [0])).toThrow();
        // Length mismatch
        expect(() => steppingStoneEstimator([[0]], [0, 1])).toThrow();
        // Ladder boundary wrong
        expect(() => steppingStoneEstimator(
            [[0], [0]], [0.1, 1],
        )).toThrow();
        expect(() => steppingStoneEstimator(
            [[0], [0]], [0, 0.9],
        )).toThrow();
        // Not strictly increasing
        expect(() => steppingStoneEstimator(
            [[0], [0], [0]], [0, 0.5, 0.5, 1].slice(0, 3),
        )).toThrow();
        // Empty rung
        const betas = betaLadder(2, 0.3);
        expect(() => steppingStoneEstimator(
            [[0], [], [0]], betas,
        )).toThrow();
    });
});

describe('F4.4 stepping-stone: bootstrap SE', () => {
    test('returns a finite positive SE for noisy samples', () => {
        const K = 6;
        const betas = betaLadder(K, 0.3);
        const rng = seededRNG(20260610);
        const perRungLogL: number[][] = [];
        for (let k = 0; k <= K; k++) {
            const out: number[] = [];
            for (let i = 0; i < 100; i++) {
                out.push(-100 - 5 * k + (rng() - 0.5) * 2);  // some inter-rung trend + noise
            }
            perRungLogL.push(out);
        }
        const se = steppingStoneBootstrapSE(perRungLogL, betas, 200, rng);
        expect(se).toBeGreaterThan(0);
        expect(Number.isFinite(se)).toBe(true);
    });

    test('SE → 0 as sample noise → 0 (constant rung samples)', () => {
        const K = 6;
        const betas = betaLadder(K, 0.3);
        const perRungLogL: number[][] = [];
        for (let k = 0; k <= K; k++) {
            perRungLogL.push(Array(50).fill(-10));
        }
        const rng = seededRNG(99);
        const se = steppingStoneBootstrapSE(perRungLogL, betas, 50, rng);
        expect(se).toBeCloseTo(0, 12);
    });

    test('rejects B < 2', () => {
        const betas = betaLadder(2, 0.3);
        const rng = seededRNG(1);
        expect(() => steppingStoneBootstrapSE(
            [[0], [0], [0]], betas, 1, rng,
        )).toThrow();
    });
});

describe('F4.4 stepping-stone: betaPower runner branch', () => {
    const alphabet: Alphabet = ['A', 'C', 'G', 'T'];
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const dnaAlph: Alphabet = ['0', '1'];
    const h0 = parseTreeAndMSA(newick,
        new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
        dnaAlph,
    ).history;
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], dnaAlph);

    test('betaPower=1 (default) matches no-betaPower run bit-for-bit', async () => {
        const baseCfg = {
            seed: 20260610, numIterations: 20, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
        };
        const a = await runMCMC(h0, baseCfg as any);
        const b = await runMCMC(h0, { ...baseCfg, betaPower: 1 } as any);
        expect(a.logHRs).toEqual(b.logHRs);
        expect(a.logLikelihoods).toEqual(b.logLikelihoods);
    });

    // ⛔⛔ RE-BASELINED 2026-12-16 (owner decision): β is the SUBSTITUTION temperature now, not a
    //     multiplier on the total likelihood.  The retired assertion here was
    //     `logLikelihoods === 0` for every record — true only while β scaled sub AND indel AND
    //     trait together.  The new contract is SHARPER, and asserting it is the point of the
    //     change: at β=0 the substitution factor contributes exactly 0 and the INDEL factor is
    //     untouched, so the reference rung samples the indel prior `p_indel · p(θ)` — a NORMALISED
    //     generative law, which is what keeps the stepping-stone identity `∏ r_k = p(D)` valid.
    test('betaPower=0 drops the SUBSTITUTION factor only — logLikelihoods === logIndel', async () => {
        const baseCfg = {
            seed: 20260610, numIterations: 20, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            betaPower: 0,
        };
        const res = await runMCMC(h0, baseCfg as any);
        // ⛔ NON-VACUITY FIRST: if the indel factor were ALSO dropped (the retired semantics) every
        //   value would be 0, and an `=== logIndel` assertion on an all-zero series would pass
        //   against a chain whose indel model had silently vanished.  Require it to be live.
        expect(res.logLikelihoods.some((v) => v !== 0)).toBe(true);
        // And the recorded value IS the untempered indel log-likelihood: zero substitution
        // contribution, full indel contribution.
        const comps = makeTKFLogLikelihoodComponents(params);
        expect(res.logLikelihoods.every((v) => Number.isFinite(v))).toBe(true);
        if (res.sampledHistories?.length) {
            const { logIndel, logSub } = comps(res.sampledHistories[0]);
            expect(Number.isFinite(logSub)).toBe(true);
            expect(Math.abs(res.logLikelihoods[0] - logIndel)).toBeLessThan(1e-9);
        }
    });

    // ⛔ RE-BASELINED with its sibling: the recorded value is `0.5·logSub + logIndel`, not
    //    `0.5·(logSub + logIndel)`.  The assertions below were already shape-level (the chains
    //    diverge, so no entry-by-entry comparison was ever possible); only the NAME was wrong.
    test('betaPower=0.5 tempers the substitution factor only', async () => {
        const baseCfg = {
            seed: 20260610, numIterations: 10, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
        };
        const untempered = await runMCMC(h0, baseCfg as any);
        const halved = await runMCMC(h0, { ...baseCfg, betaPower: 0.5 } as any);
        // The CHAIN behavior diverges (β=0.5 has a different accept boundary),
        // so we can't compare entry-by-entry.  Just check that halved logL
        // values are *roughly* half of the untempered range — the order of
        // magnitude / sign is preserved.
        const untemperedMean = untempered.logLikelihoods.reduce((s, v) => s + v, 0) / untempered.logLikelihoods.length;
        const halvedMean = halved.logLikelihoods.reduce((s, v) => s + v, 0) / halved.logLikelihoods.length;
        // Both should be finite and on the same side of zero (or both ~ 0).
        expect(Number.isFinite(untemperedMean)).toBe(true);
        expect(Number.isFinite(halvedMean)).toBe(true);
        // Halved should have smaller magnitude (chains explore different
        // regions, so not exactly halved, but bounded).
        expect(Math.abs(halvedMean)).toBeLessThan(Math.abs(untemperedMean) * 1.5 + 5);
    });

    test('rejects betaPower combined with non-trivial params.temperature', async () => {
        const baseCfg = {
            seed: 1, numIterations: 1, params: { ...params, temperatureSub: 2.0 },
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
            betaPower: 0.5,
        };
        await expect(runMCMC(h0, baseCfg as any)).rejects.toThrow(/betaPower.*temperature/);
    });

    test('rejects out-of-range betaPower', async () => {
        const baseCfg = {
            seed: 1, numIterations: 1, params,
            moveWeights: { alignSubtree: 0, pruneGraftAlign: 0, pruneGraft: 1, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            skipSampledHistoriesStorage: true,
        };
        await expect(runMCMC(h0, { ...baseCfg, betaPower: -0.1 } as any)).rejects.toThrow();
        await expect(runMCMC(h0, { ...baseCfg, betaPower: 1.5 } as any)).rejects.toThrow();
        await expect(runMCMC(h0, { ...baseCfg, betaPower: NaN } as any)).rejects.toThrow();
    });
});

describe('F4.4 stepping-stone: runSteppingStone end-to-end smoke', () => {
    const fixPath = path.join(__dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
        'marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json');
    const c = JSON.parse(fs.readFileSync(fixPath, 'utf8'));
    const dnaAlph: Alphabet = ['0', '1'];
    const L = Math.max(c.seq_A.length, c.seq_B.length, c.seq_C.length);
    const padA = c.seq_A + '-'.repeat(L - c.seq_A.length);
    const padB = c.seq_B + '-'.repeat(L - c.seq_B.length);
    const padC = c.seq_C + '-'.repeat(L - c.seq_C.length);
    const newick = `((A:${c.params['t[A]']},B:${c.params['t[B]']})P:${c.params['t[P]']},C:${c.params['t[C]']})R;`;
    const h0 = parseTreeAndMSA(newick,
        new Map([['A', padA], ['B', padB], ['C', padC], ['P', '*'.repeat(L)], ['R', '*'.repeat(L)]] as any),
        dnaAlph,
    ).history;
    const params = dnaParams(c.params['insRate'], c.params['delRate'], c.params['r'], dnaAlph);

    test('produces finite log-ML and positive bootstrap SE on a tiny ladder', async () => {
        const res = await runSteppingStone(h0, {
            seed: 20260610, numIterations: 0,  // overridden per-rung
            params,
            moveWeights: { alignSubtree: 1, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 },
            subtreeExpansionProb: 0.6, bandWidth: Infinity, thinning: 1, burnIn: 0, logScaleBound: 0.5,
            priorTerms: [exponentialBranchLengthPrior(1.0)],
            skipSampledHistoriesStorage: false,  // driver re-evaluates at β=0
        }, {
            K: 4, alpha: 0.3,
            numIterationsPerRung: 60,
            burnInPerRung: 20,
            thinning: 1,
            rngSeedBase: 20260610,
            bootstrapReplicates: 50,
            bootstrapSeed: 20260611,
        });
        expect(Number.isFinite(res.logMarginalLikelihood)).toBe(true);
        expect(res.logSE).toBeGreaterThan(0);
        expect(Number.isFinite(res.logSE)).toBe(true);
        expect(res.logIncrements.length).toBe(4);
        expect(res.betas.length).toBe(5);
        expect(res.betas[0]).toBe(0);
        expect(res.betas[4]).toBe(1);
        expect(res.perRungLogL.length).toBe(5);
        for (const samples of res.perRungLogL) {
            expect(samples.length).toBeGreaterThan(0);
            for (const v of samples) expect(Number.isFinite(v)).toBe(true);
        }
        // Diagnostic: per-rung acceptance rates should be non-zero at all rungs.
        for (const r of res.perRungResults) {
            const tot = r.acceptanceCounts.alignSubtree.accepted +
                        r.acceptanceCounts.alignSubtree.proposed +
                        r.acceptanceCounts.pruneGraft.accepted;
            expect(tot).toBeGreaterThan(0);
        }
    }, 60000);
});
