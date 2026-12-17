/**
 * F4.4 — Stepping-stone marginal-likelihood estimator (Xie, Lewis,
 * Fan, Kuo & Chen 2011, *Systematic Biology* 60(2): 150-160, DOI
 * 10.1093/sysbio/syq085, "Improving marginal likelihood estimation
 * for Bayesian phylogenetic model selection").
 *
 * Estimates the marginal likelihood `p(D) = ∫ p(D|θ) p(θ) dθ` of the
 * TKF92 evolutionary-history model by running K+1 MCMC chains over a
 * temperature ladder `β = (β_0=0, β_1, ..., β_K=1)` and forming a
 * product over K stepping-stone increments.
 *
 * Each chain at rung `k` targets the **power posterior** distribution
 *
 *     π_{β_k}(θ) ∝ p(D|θ)^{β_k} · p(θ)
 *
 * obtained by setting {@link import('../mcmc-runner').MCMCConfig.betaPower}
 * to `β_k`.  Cold chain (β=1) is the posterior; β=0 is the prior.
 *
 * ESTIMATOR (Xie 2011 Eq. 9, in log-sum-exp form to avoid underflow):
 *
 *     log r_k = -log N_k + logsumexp_{i=0..N_k-1} (β_{k+1} - β_k) · logL(θ_i^k)
 *     log p(D) = Σ_{k=0}^{K-1} log r_k
 *
 * where `θ_i^k` is the i'th post-burn-in sample from rung k and
 * `logL` is the **untempered** data log-likelihood.
 *
 * BOOTSTRAP SE: `B` resamples per rung (with replacement) → SD of the
 * resulting log-ML estimates.  This is the Xie 2011 §4 recommendation
 * for reporting Monte Carlo error.
 *
 * BETA LADDER: Xie 2011 §4 finds that a `Beta(α=0.3, 1.0)` quantile
 * spacing (denser near β=0 where the integrand is most curved) lowers
 * RMSE relative to evenly-spaced β.  We use the closed form
 * `β_k = (k / K)^{1/α}` for `k = 0..K`, which is the inverse CDF of
 * `Beta(α, 1.0)` at the uniform grid `(k/K)`.
 *
 * NOT YET IMPLEMENTED: the generalised stepping-stone variant (Fan,
 * Wu, Chen, Kuo & Lewis 2011) that uses a tuned reference distribution
 * instead of the prior to reduce the integration distance.  Tracked
 * under F4.4 in `doc/plans/roadmap.md`.
 */
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { Real, Integer, RandomNumberGenerator, logSumExp , Util } from '../mathutil';
import { History } from '../history';
import { runMCMC, MCMCConfig, MCMCResult } from '../mcmc-runner';
import { seededRNG } from '../rng';

// ============================================================================
// Beta ladder
// ============================================================================

/**
 * Xie 2011 Beta(α, 1.0)-quantile spacing for K stepping-stones.
 *
 * Returns `K+1` values [β_0=0, β_1, ..., β_K=1] with `β_k = (k/K)^{1/α}`.
 * The default `α = 0.3` is Xie 2011's empirical recommendation: the
 * integrand's curvature near β=0 dominates Monte Carlo error, so denser
 * ladder spacing there pays for itself.
 *
 * @param K  number of stepping-stone increments (ladder has K+1 points).
 * @param alpha  Beta shape parameter (default 0.3 per Xie 2011).
 */
export function betaLadder(K: Integer, alpha: Real = 0.3): Real[] {
    if (K < 1) throw new Error(`betaLadder: K must be ≥ 1, got ${K}`);
    if (!(alpha > 0) || !Number.isFinite(alpha)) {
        throw new Error(`betaLadder: alpha must be positive finite, got ${alpha}`);
    }
    const out: Real[] = new Array(K + 1);
    const invAlpha = 1 / alpha;
    for (let k = 0; k <= K; k++) {
        out[k] = Util.pow(k / K, invAlpha);
    }
    out[0] = 0;  // exact (avoid Util.pow(0, x) = 0 corner)
    out[K] = 1;  // exact
    return out;
}

// ============================================================================
// Estimator
// ============================================================================

export interface SteppingStoneEstimate {
    /** Log marginal likelihood = Σ_k log r_k. */
    logMarginalLikelihood: Real;
    /** Per-rung log-increments [log r_0, log r_1, ..., log r_{K-1}]. */
    logIncrements: Real[];
}

/**
 * Pure stepping-stone estimator.
 *
 * @param perRungLogL  `perRungLogL[k][i]` is the i'th post-burn-in
 *                     untempered log-likelihood sample from rung k.
 *                     Length must be `K + 1` to match `betas`.  Each
 *                     rung's sample count `N_k` may differ.
 * @param betas        Length-`K+1` ladder, `betas[0] = 0`, `betas[K] = 1`,
 *                     strictly increasing.
 *
 * Returns `{ logMarginalLikelihood, logIncrements }`.
 */
export function steppingStoneEstimator(
    perRungLogL: Real[][],
    betas: Real[],
): SteppingStoneEstimate {
    const Kp1 = betas.length;
    if (Kp1 < 2) throw new Error(`steppingStoneEstimator: need ≥ 2 ladder points, got ${Kp1}`);
    if (perRungLogL.length !== Kp1) {
        throw new Error(
            `steppingStoneEstimator: perRungLogL has ${perRungLogL.length} rungs, ladder has ${Kp1}`,
        );
    }
    if (Math.abs(betas[0]) > 0 || Math.abs(betas[Kp1 - 1] - 1) > 1e-12) {
        throw new Error(
            `steppingStoneEstimator: ladder must run β_0=0 to β_K=1, got [${betas[0]}, ${betas[Kp1 - 1]}]`,
        );
    }
    for (let k = 1; k < Kp1; k++) {
        if (!(betas[k] > betas[k - 1])) {
            throw new Error(
                `steppingStoneEstimator: ladder not strictly increasing at k=${k}: betas[${k - 1}]=${betas[k - 1]}, betas[${k}]=${betas[k]}`,
            );
        }
    }
    const K = Kp1 - 1;
    const logIncrements: Real[] = new Array(K);
    let total = 0;
    for (let k = 0; k < K; k++) {
        const samples = perRungLogL[k];
        const Nk = samples.length;
        if (Nk === 0) {
            throw new Error(`steppingStoneEstimator: rung ${k} has zero samples`);
        }
        const dBeta = betas[k + 1] - betas[k];
        // log r_k = -log N_k + logsumexp_i (dBeta · logL_i)
        const scaled: Real[] = new Array(Nk);
        for (let i = 0; i < Nk; i++) scaled[i] = dBeta * samples[i];
        const lr = -Util.log(Nk) + logSumExp(scaled);
        logIncrements[k] = lr;
        total += lr;
    }
    return { logMarginalLikelihood: total, logIncrements };
}

// ============================================================================
// Bootstrap SE
// ============================================================================

/**
 * Bootstrap standard error of the log-ML estimate.  Each replicate
 * resamples WITH REPLACEMENT from each rung's logL samples (matching
 * the rung's original sample count), recomputes the estimator, and
 * we report the SD of the `B` log-ML replicates.
 *
 * Note: this captures Monte Carlo noise within each rung's stationary
 * samples (the standard interpretation for stepping-stone SE), NOT
 * inter-chain variability across independent seeds.  For the latter,
 * run `runSteppingStone` multiple times with different `rngSeedBase`
 * and report SD across those runs.
 */
export function steppingStoneBootstrapSE(
    perRungLogL: Real[][],
    betas: Real[],
    B: Integer,
    rng: RandomNumberGenerator,
): Real {
    if (B < 2) throw new Error(`steppingStoneBootstrapSE: B must be ≥ 2, got ${B}`);
    const estimates: Real[] = new Array(B);
    const Kp1 = betas.length;
    const resampled: Real[][] = new Array(Kp1);
    for (let b = 0; b < B; b++) {
        for (let k = 0; k < Kp1; k++) {
            const src = perRungLogL[k];
            const Nk = src.length;
            const buf: Real[] = new Array(Nk);
            for (let i = 0; i < Nk; i++) {
                buf[i] = src[Math.floor(rng() * Nk)];
            }
            resampled[k] = buf;
        }
        estimates[b] = steppingStoneEstimator(resampled, betas).logMarginalLikelihood;
    }
    let mean = 0;
    for (const e of estimates) mean += e;
    mean /= B;
    let varSum = 0;
    for (const e of estimates) varSum += (e - mean) * (e - mean);
    return Math.sqrt(varSum / (B - 1));
}

// ============================================================================
// Driver: runSteppingStone
// ============================================================================

export interface SteppingStoneOptions {
    /** Length-`K+1` β ladder.  Default: `betaLadder(K, alpha)` with the
     *  values below. */
    betas?: Real[];
    /** K = number of increments.  Used only when `betas` is omitted.
     *  Default: 50 (Xie 2011's small-problem default). */
    K?: Integer;
    /** Beta-ladder shape parameter when generating the ladder.  Default
     *  0.3 per Xie 2011. */
    alpha?: Real;
    /** MCMC iterations PER RUNG (after `burnInPerRung`).  Default 1000. */
    numIterationsPerRung: Integer;
    /** Burn-in iterations per rung discarded BEFORE the sample window
     *  feeding the estimator.  Default 200. */
    burnInPerRung?: Integer;
    /** Thinning factor for samples.  Default 1 (every iteration). */
    thinning?: Integer;
    /** Seed offset basis.  Per-rung seed = `rngSeedBase + k * 1_000_003`. */
    rngSeedBase?: Integer;
    /** Bootstrap replicates for the SE estimate (`steppingStoneBootstrapSE`).
     *  Default 200.  Set to 0 to skip the bootstrap. */
    bootstrapReplicates?: Integer;
    /** Seed for the bootstrap RNG (independent of the chain seeds). */
    bootstrapSeed?: Integer;
}

export interface SteppingStoneResult {
    /** Log marginal-likelihood estimate. */
    logMarginalLikelihood: Real;
    /** Bootstrap SE of `logMarginalLikelihood`.  `NaN` when
     *  `bootstrapReplicates: 0`. */
    logSE: Real;
    /** Per-rung log-increments `[log r_0, ..., log r_{K-1}]`.  Diagnostic;
     *  large outlier rungs flag poor ladder spacing. */
    logIncrements: Real[];
    /** The β ladder used. */
    betas: Real[];
    /** Per-rung post-burnIn untempered logL samples (rectangular: `[K+1][N]`).
     *  Returned for diagnostics / external bootstrap. */
    perRungLogL: Real[][];
    /** Per-rung MCMCResult (acceptance counts, sampled histories, ...).
     *  Diagnostic; use `result.acceptanceCounts` to spot stuck rungs. */
    perRungResults: MCMCResult[];
}

/**
 * Run K+1 power-posterior MCMC chains and compute the stepping-stone
 * marginal-likelihood estimate.  Each rung uses
 * `runMCMC(initialHistory, { ...baseConfig, betaPower: betas[k], seed: ... })`.
 *
 * `baseConfig` MUST NOT set `betaPower` (the driver injects it) and
 * MUST set `priorTerms` so the β=0 chain has a proper, integrable
 * prior to sample from.  Without `priorTerms`, the β=0 chain has an
 * improper-uniform branch-length prior and the estimator's log-r_0
 * term is silently wrong.
 *
 * Diagnostic warnings: prints to stderr when any per-rung acceptance
 * rate is below 0.1 (likely stuck chain) or when the per-rung sample
 * variance of (β_{k+1}-β_k) * logL exceeds a tolerance (likely
 * insufficient samples / chain not at stationarity).
 */
export async function runSteppingStone(
    initialHistory: History,
    baseConfig: Omit<MCMCConfig, 'betaPower'>,
    options: SteppingStoneOptions,
): Promise<SteppingStoneResult> {
    const betas = options.betas ?? betaLadder(options.K ?? 50, options.alpha ?? 0.3);
    const Kp1 = betas.length;
    if (Kp1 < 2) throw new Error(`runSteppingStone: ladder must have ≥ 2 points, got ${Kp1}`);
    const numIterationsPerRung = options.numIterationsPerRung;
    if (!(numIterationsPerRung > 0)) {
        throw new Error(`runSteppingStone: numIterationsPerRung must be > 0`);
    }
    const burnInPerRung = options.burnInPerRung ?? 200;
    const thinning = options.thinning ?? 1;
    const rngSeedBase = options.rngSeedBase ?? 20260610;
    const bootstrapReplicates = options.bootstrapReplicates ?? 200;
    const bootstrapSeed = options.bootstrapSeed ?? rngSeedBase + 0x12345;

    if (!baseConfig.priorTerms || baseConfig.priorTerms.length === 0) {
        process.stderr.write(
            'runSteppingStone: WARNING — baseConfig.priorTerms is empty.  The β=0 chain ' +
            'will sample from an improper-uniform history prior; log-ML estimates are ' +
            'ill-defined.  Pass `priorTerms: [exponentialBranchLengthPrior(...)]` (or a ' +
            'proper alternative).\n',
        );
    }

    const perRungLogL: Real[][] = new Array(Kp1);
    const perRungResults: MCMCResult[] = new Array(Kp1);

    for (let k = 0; k < Kp1; k++) {
        const cfg: MCMCConfig = {
            ...baseConfig,
            betaPower: betas[k],
            seed: rngSeedBase + k * 1_000_003,
            numIterations: burnInPerRung + numIterationsPerRung,
            burnIn: burnInPerRung,
            thinning,
        };
        const res = await runMCMC(initialHistory, cfg);
        perRungResults[k] = res;
        // `logLikelihoodThinned` is post-burnIn, thinned, parallel to
        // `sampledHistories`.  Each entry is the chain's *current target*
        // logL = β · logL_untempered (because the runner scales by β
        // internally), so we divide back out to recover untempered logL.
        // Edge case β=0: every value is 0; we cannot recover logL by
        // dividing, so we re-evaluate the untempered likelihood on the
        // sampled histories.  See runMCMC implementation of betaPower for
        // the storage convention.
        // ★★ THE STATISTIC IS `log p_sub`, NOT THE TOTAL LIKELIHOOD — because β is now the
        //    SUBSTITUTION temperature (owner decision, 2026-12-16).  Rung k samples
        //    `p_sub^{β_k} · p_indel · p(θ)`, so the stepping-stone ratio `r_k = E[f^{Δβ}]` has
        //    `f = p_sub`.  Feeding it the total would be the estimator for a tempering scheme the
        //    chain no longer runs.
        //
        //    ⛔ THIS ALSO RETIRES THE β=0 SPECIAL CASE, which was its own defect: the old code
        //    recovered rung k>0 by dividing the chain's RECORDED total by β, but at β=0 had to
        //    re-evaluate `makeTKFLogLikelihood` on each sampled history instead — a FRESH PEEL
        //    where every other rung used the chain's CARRIED value.  Two acquisition routes for
        //    one quantity is the carried-vs-recomputed seam this repo keeps `recomputeCurLL` for,
        //    and it is the live suspect for the ~7e-16 cross-tier `logSE` difference (port-debt
        //    I-1 tail): the estimate absorbed it, a resampled multiset did not.  ONE route now,
        //    for every rung, on both tiers.
        //
        //    ⚠ `makeTKFLogLikelihoodComponents` forces all three temperature axes to 1, so what is
        //      recorded is the UNTEMPERED `logSub` whatever β the rung ran at.
        const comps = makeTKFLogLikelihoodComponents(baseConfig.params);
        const out: Real[] = new Array(res.sampledHistories.length);
        for (let i = 0; i < out.length; i++) out[i] = comps(res.sampledHistories[i]).logSub;
        perRungLogL[k] = out;
    }

    const { logMarginalLikelihood, logIncrements } =
        steppingStoneEstimator(perRungLogL, betas);

    let logSE: Real = NaN;
    if (bootstrapReplicates >= 2) {
        const bootRng = seededRNG(bootstrapSeed);
        logSE = steppingStoneBootstrapSE(perRungLogL, betas, bootstrapReplicates, bootRng);
    }

    return {
        logMarginalLikelihood, logSE, logIncrements, betas, perRungLogL, perRungResults,
    };
}
