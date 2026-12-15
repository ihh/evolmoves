/**
 * F3 constant-rate birth-death (crBD) tree prior (`\secref{bdpriors}`).
 *
 * A Mode-2 `LogTargetTerm` over the timed genealogy — the death-augmented sibling of
 * the Yule (`ts/timetree/yule.ts`).  It scores the internal-node ages carried in the
 * `tree.nodeTimes` slot under the origin-conditioned reconstructed-tree density
 * (`\eqref{eq:bddensity}`)
 *
 *   log P(tree, {t_n} | λ, μ, ρ)
 *      = N log ρ + (N-1) log λ + 2 log p_1(t_1) + Σ_{i=2}^{N-1} log p_1(t_i)
 *
 * with root (= oldest internal node) age t_1, and the two process functions
 * (`\eqref{eq:bdfunctions}`, for the general sampling fraction ρ via the Stadler (2009)
 * denominator substitution)
 *
 *   p_0(t) = μ(1 − e^{−rt}) / D(t),   p_1(t) = r² e^{−rt} / D(t)²,   r = λ − μ,
 *   D(t) = ρλ − ((1−ρ)λ + μ) e^{−rt}      (D(t) = λ − μ e^{−rt} when ρ = 1).
 *
 * Conditioning additionally on SURVIVAL (both root children leaving ≥1 sampled
 * descendant — the usual choice) subtracts `2 log(1 − p_0(t_1))`.  At μ = 0, ρ = 1 the
 * density collapses to the origin form of the Yule `(N-1) log λ − λ L` — a bit-checked
 * regression (`birth-death.test.ts`).
 *
 * Parameters: the term samples the IDENTIFIABLE reparameterisation net diversification
 * `d = λ − μ` (`bd.diversification`, Exp prior, multiplicative-slide MH) and turnover
 * `ε = μ/λ` (`bd.turnover`, Uniform(0,1) prior, logit-slide MH); ρ is fixed at the known
 * sampling fraction (default 1).  Neither has the Yule's closed-form conjugate under
 * μ > 0, so both are Metropolis moves (`\secref{bdpriors}`).  Root age (as in the Yule):
 * a default `t_root ~ Exp(rootAgePriorRate)` hyperprior fixes the Mode-2 time scale
 * (`providesTimeCalibration`).
 *
 * Ownership: reads the SYSTEM-OWNED `tree.nodeTimes` slot; OWNS `bd.diversification` +
 * `bd.turnover`.  Node-time / topology moves are built-in (`\secref{timetreemoves}`);
 * this term supplies the prior + the two parameter slides only.
 */
import { Tree, Node, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { rootAgeLogPrior } from './yule';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

const DIVERSIFICATION_SLOT = 'bd.diversification';   // d = λ − μ  (>0)
const TURNOVER_SLOT = 'bd.turnover';                 // ε = μ/λ    (∈ [0,1))

// ---------------------------------------------------------------------------
// The two crBD process functions (\eqref{eq:bdfunctions})
// ---------------------------------------------------------------------------

/** The shared denominator `D(t) = ρλ − ((1−ρ)λ + μ) e^{−rt}` (= `λ − μ e^{−rt}` at
 *  ρ = 1); the Stadler (2009) sampling-fraction substitution acts only here. */
function bdDenominator(age: Real, lambda: Real, mu: Real, rho: Real): Real {
    const r = lambda - mu;
    const lamD = rho * lambda;
    const muD = (1 - rho) * lambda + mu;
    return lamD - muD * Util.exp(-r * age);
}

/** `p_0(t)`: probability a lineage of age `t` leaves no sampled descendant
 *  (extinction/non-sampling by the present).  `\eqref{eq:bdfunctions}`. */
export function bdP0(age: Real, lambda: Real, mu: Real, rho = 1): Real {
    const r = lambda - mu;
    return (mu * (1 - Util.exp(-r * age))) / bdDenominator(age, lambda, mu, rho);
}

/** `p_1(t) = r² e^{−rt} / D(t)²`: the single-sampled-descendant propagator.
 *  `\eqref{eq:bdfunctions}`. */
export function bdP1(age: Real, lambda: Real, mu: Real, rho = 1): Real {
    const r = lambda - mu;
    const den = bdDenominator(age, lambda, mu, rho);
    return (r * r * Util.exp(-r * age)) / (den * den);
}

/** `log p_1(t)` computed directly in log-space (`2 log r − rt − 2 log D(t)`); returns
 *  −∞ on a non-positive denominator (an out-of-range ρ < ½ regime) or r ≤ 0. */
function bdLogP1(age: Real, lambda: Real, mu: Real, rho: Real): Real {
    const r = lambda - mu;
    if (!(r > 0)) return -Infinity;
    const den = bdDenominator(age, lambda, mu, rho);
    if (!(den > 0) || !Number.isFinite(den)) return -Infinity;
    return 2 * Util.log(r) - r * age - 2 * Util.log(den);
}

// ---------------------------------------------------------------------------
// The assembled density (\eqref{eq:bddensity})
// ---------------------------------------------------------------------------

/**
 * The origin-conditioned crBD reconstructed-tree log-density (`\eqref{eq:bddensity}`,
 * WITHOUT the parameter / root-age hyperpriors).
 *
 * @param internalAgesAsc  the N-1 internal node ages, ASCENDING (the last is the root).
 * @param N                number of sampled tips (leaves at age 0).
 * @param lambda           birth rate λ (>0).
 * @param mu               death rate μ (0 ≤ μ < λ).
 * @param rho              present-day sampling fraction ρ ∈ (0,1] (default 1).
 * @param conditionOnSurvival  additionally condition on both root children surviving
 *   (subtract `2 log(1 − p_0(t_1))`); the usual choice (default true).
 */
export function birthDeathLogDensity(
    internalAgesAsc: number[], N: number, lambda: Real, mu: Real, rho: Real,
    conditionOnSurvival: boolean,
): Real {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;
    if (!(mu >= 0) || !(mu < lambda) || !Number.isFinite(mu)) return -Infinity;
    if (!(rho > 0) || !(rho <= 1) || !Number.isFinite(rho)) return -Infinity;
    const nInternal = internalAgesAsc.length;
    if (nInternal < 1 || N < 2) return -Infinity;
    const rootAge = internalAgesAsc[nInternal - 1];

    let lp = N * Util.log(rho) + (N - 1) * Util.log(lambda);
    for (const t of internalAgesAsc) {
        if (!(t >= 0) || !Number.isFinite(t)) return -Infinity;
        lp += bdLogP1(t, lambda, mu, rho);
    }
    lp += bdLogP1(rootAge, lambda, mu, rho);   // root's extra factor (the "2·" on t_1)
    if (conditionOnSurvival) {
        const oneMinusP0 = 1 - bdP0(rootAge, lambda, mu, rho);
        if (!(oneMinusP0 > 0)) return -Infinity;
        lp -= 2 * Util.log(oneMinusP0);
    }
    return lp;
}

/** Extract `(N, internal ages ascending, root age)` from the timed tree.  The root is
 *  the oldest internal node (= last ascending age).  Exported for the move / DB tests. */
export function birthDeathTreeStats(tree: Tree, nodeTimes: Map<Node, Real>): { N: number; internalAgesAsc: number[]; rootAge: Real } {
    const internalAges: number[] = [];
    let N = 0;
    for (const n of GetTreeNodes(tree)) {
        if (degree(n, tree) <= 1) { N += 1; continue; }   // leaf
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`birthDeath: missing age for internal node ${n}`);
        internalAges.push(t);
    }
    internalAges.sort((a, b) => a - b);
    const rootAge = internalAges.length > 0 ? internalAges[internalAges.length - 1] : 0;
    return { N, internalAgesAsc: internalAges, rootAge };
}

// ---------------------------------------------------------------------------
// Reparameterisation (d, ε) ↔ (λ, μ)   [\secref{bdpriors}, Nee et al. 1994]
// ---------------------------------------------------------------------------

/** `(d, ε) → (λ, μ)`: net diversification `d = λ − μ`, turnover `ε = μ/λ`; so
 *  `λ = d/(1−ε)`, `μ = εd/(1−ε)`, and `r = λ − μ = d`.  Returns λ = μ = NaN for
 *  the out-of-range ε ≥ 1 (⇒ the density guards to −∞). */
export function lambdaMuFromDiversificationTurnover(d: Real, eps: Real): { lambda: Real; mu: Real } {
    const lambda = d / (1 - eps);
    const mu = (eps * d) / (1 - eps);
    return { lambda, mu };
}

// ---------------------------------------------------------------------------
// The parameter Metropolis slides (\secref{bdpriors}: no closed-form conjugate)
// ---------------------------------------------------------------------------

function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    if (!s) return fallback;
    return (s.value as Real[])[0];
}

/** Standard normal from two uniforms (Box–Muller).  Exported so sibling parameter-slide
 *  terms (e.g. the growth coalescent's additive growth-rate slide and multiplicative N0/K
 *  slides) reuse the SAME normal-draw stream rather than copy it (avoids RNG-stream drift). */
export function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative (log-space) random-walk MH on the positive net-diversification `d`.
 *  Proposal `d' = d·exp(σZ)`; returns the proposal Hastings ratio `log(d'/d)` (the
 *  Jacobian of the multiplicative kernel).  The runner adds the target-LL + prior
 *  deltas.  Adapts σ toward the 1-D RW optimum (0.44) during burn-in (Extension F). */
class DiversificationSlideOperator implements Move {
    readonly name = 'bd.diversificationSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;

    constructor(private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: '--weight-bd-diversification', weightKey: 'weight_bd_diversification',
            label: this.name,
            summary: 'Multiplicative log-space RW-Metropolis slide on the crBD net diversification d = λ − μ.',
            owner: 'birthDeath', specRef: '\\secref{bdpriors}',
        });
    }

    /** Explicit adaptation state (the `logSigma` RW step size) — serialized so it survives a checkpoint. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const d = readScalar(state, DIVERSIFICATION_SLOT, this.fallback);
        const dNew = d * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const patched = new Map(state.extra);
        patched.set(DIVERSIFICATION_SLOT, { kind: 'RealArray', value: [dNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(dNew) - Util.log(d) };
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Logit-space random-walk MH on the turnover `ε ∈ (0,1)`.  Proposal in `y = logit ε`
 *  space (`y' = y + σZ`, `ε' = logistic(y')`); returns the change-of-variable Hastings
 *  ratio `log(ε'(1−ε')) − log(ε(1−ε))` (the ratio of `|dy/dε|` at the two points).  The
 *  runner adds the target-LL + prior deltas.  Adapts σ during burn-in (Extension F). */
class TurnoverSlideOperator implements Move {
    readonly name = 'bd.turnoverSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;

    constructor(private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
        this.descriptor = {
            name: this.name, cliFlag: '--weight-bd-turnover', weightKey: 'weight_bd_turnover', label: this.name,
            tier: 'plugin', owner: 'birthDeath',
            summary: 'Logit-space RW-Metropolis slide on the crBD turnover ε = μ/λ ∈ (0,1).',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'logit-space random-walk Metropolis',
            cost: { total: 'N', span: '1', memory: '1', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: true, specRef: '\\secref{bdpriors}',
            modes: ['dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with the constant-rate birth-death tree prior',
            fixes: 'resamples the crBD turnover ε = μ/λ', defaultOn: true, defaultWeight: 1,
        };
    }

    /** Explicit adaptation state (the `logSigma` RW step size) — serialized so it survives a checkpoint. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const eps = readScalar(state, TURNOVER_SLOT, this.fallback);
        // Guard the boundary: an ε that has drifted to {0,1} has no finite logit; treat
        // as a self-rejecting proposal (logHR = −∞) rather than emitting a NaN.
        if (!(eps > 0) || !(eps < 1)) {
            return { proposed: { history: state.history, extra: state.extra }, logHR: -Infinity };
        }
        const y = Util.log(eps / (1 - eps));
        const yNew = y + Util.exp(this.logSigma) * stdNormal(rng);
        const epsNew = 1 / (1 + Util.exp(-yNew));
        const patched = new Map(state.extra);
        patched.set(TURNOVER_SLOT, { kind: 'RealArray', value: [epsNew] });
        const logHR = Util.log(epsNew * (1 - epsNew)) - Util.log(eps * (1 - eps));
        return { proposed: { history: state.history, extra: patched }, logHR };
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface BirthDeathOpts {
    /** Rate of the Exponential prior on net diversification `d = λ − μ` (default 1). */
    diversificationPriorRate?: Real;
    /** Present-day sampling fraction ρ ∈ (0,1] (default 1 — complete sampling). */
    samplingFraction?: Real;
    /** Condition additionally on survival of both root children (default true — the
     *  usual choice; false gives the bare origin conditioning of `\eqref{eq:bddensity}`). */
    conditionOnSurvival?: boolean;
    /** Rate of the Exponential prior on the root age (sets the time scale; default 1). */
    rootAgePriorRate?: Real;
    /** Initial net diversification `d` (default 1). */
    initialDiversification?: Real;
    /** Initial turnover `ε = μ/λ` (default 0.5). */
    initialTurnover?: Real;
    /** Move weight of the diversification slide (default 1). */
    diversificationWeight?: Real;
    /** Move weight of the turnover slide (default 1). */
    turnoverWeight?: Real;
    /** Initial RW step σ for both slides (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
}

/** crBD with KNOWN (fixed) `λ, μ` — the degenerate `birthDeathTerm` with no sampled
 *  parameters and no slides (the clean fixed-parameter target for the node-time move /
 *  DB / Yule-reduction tests, mirroring `yuleTermFixedLambda`).  Includes the root-age
 *  prior; `rho`/`conditionOnSurvival` follow the same defaults. */
export function birthDeathTermFixed(
    lambda: Real, mu: Real,
    opts: { samplingFraction?: Real; conditionOnSurvival?: boolean; rootAgePriorRate?: Real } = {},
): LogTargetTerm {
    if (!(lambda > 0) || !Number.isFinite(lambda)) throw new Error(`birthDeathTermFixed: lambda must be positive finite, got ${lambda}`);
    if (!(mu >= 0) || !(mu < lambda)) throw new Error(`birthDeathTermFixed: require 0 <= mu < lambda, got mu=${mu}, lambda=${lambda}`);
    const rho = opts.samplingFraction ?? 1;
    const survival = opts.conditionOnSurvival ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    return {
        name: 'birthDeathFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('birthDeathFixed requires Mode 2 (tree.nodeTimes)');
            const { N, internalAgesAsc, rootAge } = birthDeathTreeStats(state.history.tree, nodeTimes);
            return birthDeathLogDensity(internalAgesAsc, N, lambda, mu, rho, survival)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The constant-rate birth-death tree-prior term (`\secref{bdpriors}`). */
export function birthDeathTerm(opts: BirthDeathOpts = {}): LogTargetTerm {
    const dRate = opts.diversificationPriorRate ?? 1;
    const rho = opts.samplingFraction ?? 1;
    const survival = opts.conditionOnSurvival ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const initialD = opts.initialDiversification ?? 1;
    const initialEps = opts.initialTurnover ?? 0.5;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(dRate > 0) || !Number.isFinite(dRate)) throw new Error(`birthDeathTerm: diversificationPriorRate must be positive finite, got ${dRate}`);
    if (!(rho > 0) || !(rho <= 1)) throw new Error(`birthDeathTerm: samplingFraction must be in (0,1], got ${rho}`);
    if (!(initialD > 0)) throw new Error(`birthDeathTerm: initialDiversification must be positive, got ${initialD}`);
    if (!(initialEps >= 0) || !(initialEps < 1)) throw new Error(`birthDeathTerm: initialTurnover must be in [0,1), got ${initialEps}`);

    return {
        name: 'birthDeath',
        stateSchema: [
            { slotName: DIVERSIFICATION_SLOT, kind: 'RealArray' },
            { slotName: TURNOVER_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        // The root-age Exp prior fixes the height scale ⇒ self-contained Mode-2
        // calibration source (\secref{calibration}, \secref{bdpriors}).
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const dSlot = state.extra.get(DIVERSIFICATION_SLOT);
            const epsSlot = state.extra.get(TURNOVER_SLOT);
            if (dSlot === undefined) throw new Error('birthDeath: bd.diversification slot absent');
            if (epsSlot === undefined) throw new Error('birthDeath: bd.turnover slot absent');
            const d = (dSlot.value as number[])[0];
            const eps = (epsSlot.value as number[])[0];
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('birthDeath requires Mode 2 (tree.nodeTimes)');
            // Parameter priors: d ~ Exp(dRate), ε ~ Uniform(0,1).
            if (!(d > 0) || !Number.isFinite(d)) return -Infinity;
            if (!(eps >= 0) || !(eps < 1)) return -Infinity;
            const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
            const { N, internalAgesAsc, rootAge } = birthDeathTreeStats(state.history.tree, nodeTimes);
            return birthDeathLogDensity(internalAgesAsc, N, lambda, mu, rho, survival)
                + (Util.log(dRate) - dRate * d)          // d ~ Exp(dRate)
                + 0                                       // ε ~ Uniform(0,1) ⇒ log density 0
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [
            new DiversificationSlideOperator(initialD, opts.diversificationWeight ?? 1, initialSigma),
            new TurnoverSlideOperator(initialEps, opts.turnoverWeight ?? 1, initialSigma),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            let u = rng(); while (u <= 0) u = rng();
            const d = -Util.log(u) / dRate;          // d ~ Exp(dRate)
            // ε ~ Uniform(0,1), drawn on the OPEN interval so the logit slide always has
            // a finite starting logit (an exact 0/1 would freeze `bd.turnoverSlide`).
            let eps = rng(); while (eps <= 0 || eps >= 1) eps = rng();
            return new Map<string, StateSlot>([
                [DIVERSIFICATION_SLOT, { kind: 'RealArray', value: [d] }],
                [TURNOVER_SLOT, { kind: 'RealArray', value: [eps] }],
            ]);
        },
    };
}
