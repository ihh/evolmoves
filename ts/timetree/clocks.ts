/**
 * F3 molecular-clock priors (\secref{clock}).
 *
 * A clock model is the prior `P({rho_n} | params)` on the per-branch clock
 * rates.  The TKF92 likelihood never reads `rho_n` directly -- only through the
 * derived branch length `B_n = rho_n * dur_n` (\eqref{eq:timetreebranchlength}),
 * so a clock term is a pure additive contribution to the log target that scores
 * the rates carried in the SYSTEM-OWNED `tree.clockRates` slot.  The clock term
 * is the rates' *semantic* owner (defines their prior, and -- from increment 3 --
 * proposes moves on them), while the slot itself stays system-managed so the
 * Mode-2 branch-length derivation can read it uniformly across clock models.
 *
 * This increment supplies the strict clock (\secref{strictclock}): a single
 * global rate `rho_n == rho`, scored once under a lognormal prior.  It is the
 * degenerate relaxed-clock special case and the validation vehicle for the
 * Mode-2 machinery before per-branch rates (UCLN, \secref{ucln}) are introduced.
 *
 * Ownership: reads the SYSTEM-OWNED `tree.clockRates` slot; owns NO slot of its
 * own (the log-mean / log-sd are fixed hyperparameters baked into the closure).
 * The shared-rate scaling move is a built-in time-tree move (\secref{clockratemoves},
 * a later increment); this term contributes the prior density only.
 */
import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { ChainState, LogTargetTerm, StateSlot } from '../priors';
import { clockRatesFromState } from '../tree-state';

const LOG_SQRT_2PI = 0.5 * Util.log(2 * Math.PI);

/**
 * Log-density of a lognormal: if `log x ~ N(M, sigma^2)` then
 *   log p(x) = -log(x * sigma * sqrt(2 pi)) - (log x - M)^2 / (2 sigma^2)
 * (matches the per-branch term of \eqref{eq:uclndensity}).  Returns `-Infinity`
 * for non-positive / non-finite `x`.
 *
 * @param x      the positive variate.
 * @param M      log-mean.
 * @param sigma  log-sd (>0).
 */
export function lognormalLogDensity(x: Real, M: Real, sigma: Real): Real {
    if (!(x > 0) || !Number.isFinite(x)) return -Infinity;
    const z = (Util.log(x) - M) / sigma;
    return -Util.log(x) - Util.log(sigma) - LOG_SQRT_2PI - 0.5 * z * z;
}

/** Read the single common rate from a strict-clock `tree.clockRates` slot,
 *  asserting the all-equal invariant the strict-clock move maintains.  Throws if
 *  the slot is absent (not Mode 2), empty, or carries unequal rates (which would
 *  mean a per-branch move was wrongly applied under a strict clock). */
function commonClockRate(extra: Map<string, StateSlot>): Real {
    const rates = clockRatesFromState(extra);
    if (rates === undefined) throw new Error('strictClock requires Mode 2 (tree.clockRates)');
    if (rates.size === 0) throw new Error('strictClock: tree.clockRates is empty');
    let common: Real | undefined;
    for (const r of rates.values()) {
        if (common === undefined) common = r;
        else if (r !== common) {
            throw new Error(`strictClock: clock rates are not all equal (${common} vs ${r}); a per-branch move was applied under a strict clock`);
        }
    }
    return common as Real;
}

/**
 * Strict-clock tree term (\secref{strictclock}): a single global rate `rho`,
 * scored once under `log rho ~ N(logMean, logSd^2)`.
 *
 * @param opts.logMean  lognormal log-mean `M` (default 0).
 * @param opts.logSd    lognormal log-sd `sigma` (default 1).
 */
export function strictClockTerm(opts: { logMean?: Real; logSd?: Real } = {}): LogTargetTerm {
    const M = opts.logMean ?? 0;
    const sigma = opts.logSd ?? 1;
    if (!(sigma > 0) || !Number.isFinite(sigma)) {
        throw new Error(`strictClockTerm: logSd must be positive finite, got ${sigma}`);
    }
    if (!Number.isFinite(M)) {
        throw new Error(`strictClockTerm: logMean must be finite, got ${M}`);
    }
    return {
        name: 'strictClock',
        stateSchema: [],
        requiredConstraints: {},
        // A proper lognormal prior on the single global rate pins the rate
        // scale -> a Mode-2 calibration source (\secref{calibration} (3)).
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const rho = commonClockRate(state.extra);
            return lognormalLogDensity(rho, M, sigma);
        },
        operators: [],
        // Owns no slot: the rate lives in the system-owned `tree.clockRates`,
        // populated by the runner / SBC harness when a Mode-2 chain is built.
        sampleInitial: (_rng: RandomNumberGenerator) => new Map<string, StateSlot>(),
    };
}

/**
 * Uncorrelated lognormal relaxed clock (UCLN, \secref{ucln}): the per-branch
 * rates are i.i.d. `log rho_n ~ N(logMean, logSd^2)`, giving the additive
 * density `sum_{n != root} lognormalLogDensity(rho_n, M, sigma)`
 * (\eqref{eq:uclndensity}).  Reads the system-owned `tree.clockRates` slot (one
 * rate per non-root branch) and scores every entry independently — the
 * exchangeable form the clock-rate swap relies on, and the per-branch form the
 * clock-rate slide and up-down operators target.
 *
 * The log-mean `M` and log-sd `sigma` are fixed hyperparameters here (their
 * sampling — the \secref{timetreehyper} `(M, sigma)` moves — is a later
 * increment).  A fixed (proper) `M` pins the rate scale, so the term is a Mode-2
 * calibration source (\secref{calibration} (3)).
 *
 * @param opts.logMean  lognormal log-mean `M` (default 0).
 * @param opts.logSd    lognormal log-sd `sigma` (default 1).
 */
export function uclnClockTerm(opts: { logMean?: Real; logSd?: Real } = {}): LogTargetTerm {
    const M = opts.logMean ?? 0;
    const sigma = opts.logSd ?? 1;
    if (!(sigma > 0) || !Number.isFinite(sigma)) {
        throw new Error(`uclnClockTerm: logSd must be positive finite, got ${sigma}`);
    }
    if (!Number.isFinite(M)) {
        throw new Error(`uclnClockTerm: logMean must be finite, got ${M}`);
    }
    return {
        name: 'uclnClock',
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true, // fixed proper M pins the rate scale
        clockHyper: { logMean: M, logSd: sigma }, // the created-rate marginal for the time-valid slide MTM
        logProb: (state: ChainState): Real => {
            const rates = clockRatesFromState(state.extra);
            if (rates === undefined) throw new Error('uclnClock requires Mode 2 (tree.clockRates)');
            let s = 0;
            // CANONICAL ascending-BranchKey order (ledger reproducibility): sum the per-branch
            // lognormal densities in a content-derived order, NOT the clockRates Map insertion order
            // (build-history-dependent ⇒ the f64 sum, hence the clock-prior logProb → logHR, would not
            // be reproducible across builds/resume/platform).
            for (const bk of [...rates.keys()].sort((a, b) => a - b)) {
                s += lognormalLogDensity(rates.get(bk)!, M, sigma);
                if (!Number.isFinite(s)) return s; // a non-positive rate ⇒ −∞
            }
            return s;
        },
        operators: [], // the per-branch rate moves are the time-tree rate-move bundle
        sampleInitial: (_rng: RandomNumberGenerator) => new Map<string, StateSlot>(),
    };
}
