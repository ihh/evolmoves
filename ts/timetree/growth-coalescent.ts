/**
 * F3/P1b parametric growth coalescent tree priors — exponential + logistic Ne(t)
 * (`\secref{growthcoalescent}`).
 *
 * Two Mode-2 `LogTargetTerm`s over the timed genealogy, the deterministically-varying-Ne
 * siblings of the constant-size coalescent (`ts/timetree/coalescent.ts`).  Both score the
 * node ages carried in the `tree.nodeTimes` slot under the general variable-Ne coalescent
 * density
 *
 *   log P(tree, {t_n} | θ) = − Σ_i C(k_i,2)·∫_{a_i}^{b_i} dt/Ne(t) − Σ_j log Ne(age_j)
 *
 * where the sum over `i` is over the merged-coalescent intervals (`k_i` lineages over
 * `[a_i,b_i]`, from {@link coalescentIntervalList}) and the sum over `j` is over the N−1
 * INTERNAL (coalescence) node ages.
 *
 * PRESENT-ANCHORING.  Time is measured as AGE back from the most-recent tip (age 0 = the
 * present).  Ne(age) is the effective size at that age, with age 0 the PRESENT size.  This is
 * NOT the forward-time `origin − age` idiom of the birth-death family (`bdsir.ts`) — there is
 * no `origin` term here, and the interval integrals are functions of `τ = age` directly.
 *
 * Exponential:  Ne(age) = Ne0·exp(−g·age), g signed.  g > 0 ⇒ the population GREW over
 *   forward time (present Ne0 is the largest); g < 0 ⇒ decline.  The special value g = 0 is
 *   the constant-Ne coalescent, to which this term reduces BIT-IDENTICALLY (the `B(g)`
 *   accumulation walks the SAME intervals in the SAME order as the constant-Ne `S`-loop).
 *
 * Logistic:  Ne(age) = K/(1 + q·e^{−g·age}), q = (K−N0)/N0, present-anchored so
 *   Ne(0) = N0.  Both signs of (K − N0) are allowed (no N0 < K restriction imposed); as
 *   g → 0 every Ne(age) → (1+q)^{−1}·K·(1+q) … i.e. 1/Ne → (1+q)/K = 1/N0, so the g → 0 limit
 *   is the constant-N0 coalescent.  All interval integrals use the numerically-stable `expm1`
 *   form (the naive antiderivative loses precision below g ≈ 1e-6).
 *
 * Ownership: reads the SYSTEM-OWNED `tree.nodeTimes` slot; the exponential term OWNS
 * `growth.Ne0` + `growth.growthRate`, the logistic term OWNS `growth.N0` + `growth.K` +
 * `growth.growthRate`.  Node-time / topology moves are built-in (`\secref{timetreemoves}`);
 * these terms supply the prior + their parameter moves only.
 *
 * Parameter moves.  The signed growth rate `g` uses an ADDITIVE symmetric RW-Metropolis
 * slide (`g' = g + exp(logSigma)·Z`, logHR = 0 — the runner adds the target Δ) since `g` may
 * be negative.  The exponential Ne0 has a conditionally-conjugate Gibbs draw (the constant-Ne
 * Ne-Gibbs with `S → B(g)`).  The logistic N0 and K have NO closed-form conjugate, so both use
 * MULTIPLICATIVE (log-space) RW-Metropolis slides (Jacobian logHR = log(x'/x)), cloned from the
 * birth-death diversification slide.
 */
import { Tree, Node } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { coalescentIntervalList, CoalescentInterval, neHyperLogPrior } from './coalescent';
import { drawErlang } from './yule';
import { stdNormal } from './birth-death';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

// Slot names.
const NE0_SLOT = 'growth.Ne0';          // exponential present size Ne0 (>0)
const N0_SLOT = 'growth.N0';            // logistic present size N0 (>0)
const K_SLOT = 'growth.K';              // logistic carrying capacity K (>0)
const GROWTH_RATE_SLOT = 'growth.growthRate';   // signed growth rate g (∈ ℝ)

/** |g| below this uses the exact g → 0 limit (avoids catastrophic cancellation in the
 *  `(e^{gb} − e^{ga})/g` and `expm1(−g·dTau)/g` forms). */
const G_EPS = 1e-8;

// ---------------------------------------------------------------------------
// Exponential-growth coalescent (\secref{growthcoalescent})
// ---------------------------------------------------------------------------

/**
 * The exponential-growth interval integral `∫_a^b dt/Ne(t)` with `Ne(t) = Ne0·exp(−g·t)`:
 *
 *   ∫_a^b e^{g·t}/Ne0 dt = (e^{g·b} − e^{g·a}) / (g·Ne0),   g → 0 ⇒ (b − a)/Ne0.
 *
 * Uses the exact `(b − a)/Ne0` branch for `|g| < G_EPS`.
 */
export function expGrowthIntervalIntegral(a: Real, b: Real, Ne0: Real, g: Real): Real {
    if (Math.abs(g) < G_EPS) return (b - a) / Ne0;
    return (Util.exp(g * b) - Util.exp(g * a)) / (g * Ne0);
}

/**
 * The exponential-growth kernel sum `B(g) = Σ_i C(k_i,2)·(e^{g·b_i} − e^{g·a_i})/g` over the
 * merged-coalescent intervals (the `1/Ne0` factor is pulled OUT — the density multiplies by
 * `1/Ne0` and the Ne0-Gibbs conditions on `B(g)`).  At `g = 0`, `B(0) = Σ_i C(k_i,2)·(b_i−a_i)
 * = S`, the constant-Ne interval sum — accumulated over the SAME intervals in the SAME order,
 * so the `g → 0` density is BIT-IDENTICAL to the constant-Ne coalescent.
 */
export function expGrowthB(intervals: CoalescentInterval[], g: Real): Real {
    let B = 0;
    const smallG = Math.abs(g) < G_EPS;
    for (const iv of intervals) {
        const cChoose2 = iv.k * (iv.k - 1) / 2;
        const term = smallG ? iv.w : (Util.exp(g * iv.b) - Util.exp(g * iv.a)) / g;
        B += cChoose2 * term;
    }
    return B;
}

/**
 * Exponential-growth coalescent log-density (WITHOUT the parameter hyperpriors):
 *
 *   log P = −B(g)/Ne0 − (N−1)·log Ne0 + g·Σ_j age_j
 *
 * where the sum is over the N−1 INTERNAL ages (`Σ_j log Ne(age_j) = (N−1) log Ne0 − g·Σ age_j`).
 * Terminal NaN → −∞ clamp: at large g, `e^{g·b}` overflows so `−B/Ne0 = −∞` while `g·Σage`
 * stays finite ⇒ the sum is a clean `−∞` reject (never NaN), but the clamp is bulletproof.
 */
export function growthCoalescentExpLogDensity(
    intervals: CoalescentInterval[], internalAgesAsc: number[], N: number, Ne0: Real, g: Real,
): Real {
    if (!(Ne0 > 0) || !Number.isFinite(Ne0)) return -Infinity;
    if (!Number.isFinite(g)) return -Infinity;
    const B = expGrowthB(intervals, g);
    let sumInternalAges = 0;
    for (const t of internalAgesAsc) sumInternalAges += t;
    const lp = -B / Ne0 - (N - 1) * Util.log(Ne0) + g * sumInternalAges;
    if (!Number.isFinite(lp)) return -Infinity;
    return lp;
}

// ---------------------------------------------------------------------------
// Logistic-growth coalescent (\secref{growthcoalescent})
// ---------------------------------------------------------------------------

/**
 * The logistic-growth interval integral `∫_a^b dt/Ne(t)` with `Ne(t) = K/(1 + q·e^{−g·t})`,
 * `q = (K−N0)/N0`, in the numerically-STABLE `expm1` form:
 *
 *   1/Ne(t) = 1/K + (q/K)·e^{−g·t},
 *   ∫_a^b dt/Ne = (1/K)·[ dTau − q·e^{−g·a}·expm1(−g·dTau)/g ],   dTau = b − a.
 *
 * The `|g| < G_EPS` branch returns `(b − a)/N0`, the exact g → 0 constant-N0 limit (as g → 0,
 * `1/Ne(age) → (1+q)/K = 1/N0` for every age).  The naive antiderivative
 * `F(τ) = (1/K)[τ − (q/g)e^{−gτ}]` loses precision below g ≈ 1e-6 and is NOT used.
 */
export function logisticIntervalIntegral(a: Real, b: Real, N0: Real, K: Real, g: Real): Real {
    if (Math.abs(g) < G_EPS) return (b - a) / N0;
    const q = (K - N0) / N0;
    const dTau = b - a;
    // (1/K)·[ dTau − q·e^{−g·a}·expm1(−g·dTau)/g ]
    return (1 / K) * (dTau - q * Util.exp(-g * a) * Util.expm1(-g * dTau) / g);
}

/**
 * Logistic-growth coalescent log-density (WITHOUT the parameter hyperpriors):
 *
 *   log P = −Σ_i C(k_i,2)·(logistic interval integral) − Σ_j log Ne(age_j)
 *
 * over the merged-coalescent intervals `i` and the N−1 INTERNAL ages `j`
 * (`Ne(age) = K/(1 + q·e^{−g·age})`, `q = (K−N0)/N0`).  Terminal NaN → −∞ clamp.
 */
export function growthCoalescentLogisticLogDensity(
    intervals: CoalescentInterval[], internalAgesAsc: number[], N0: Real, K: Real, g: Real,
): Real {
    if (!(N0 > 0) || !Number.isFinite(N0)) return -Infinity;
    if (!(K > 0) || !Number.isFinite(K)) return -Infinity;
    if (!Number.isFinite(g)) return -Infinity;
    const q = (K - N0) / N0;
    let lp = 0;
    for (const iv of intervals) {
        const cChoose2 = iv.k * (iv.k - 1) / 2;
        lp -= cChoose2 * logisticIntervalIntegral(iv.a, iv.b, N0, K, g);
    }
    for (const age of internalAgesAsc) {
        // Ne(age) = K/(1 + q·e^{−g·age}); guard a non-positive size (would arise only for
        // q < −1, i.e. K < 0 — excluded upstream — so this is defensive).
        const denom = 1 + q * Util.exp(-g * age);
        if (!(denom > 0)) return -Infinity;
        const NeAge = K / denom;
        if (!(NeAge > 0) || !Number.isFinite(NeAge)) return -Infinity;
        lp -= Util.log(NeAge);
    }
    if (!Number.isFinite(lp)) return -Infinity;
    return lp;
}

// ---------------------------------------------------------------------------
// Parameter helpers + priors
// ---------------------------------------------------------------------------

function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    if (!s) return fallback;
    return (s.value as Real[])[0];
}

function requireNodeTimes(state: ChainState, who: string): Map<Node, Real> {
    const nodeTimes = nodeTimesFromState(state.extra);
    if (nodeTimes === undefined) throw new Error(`${who} requires Mode 2 (tree.nodeTimes)`);
    return nodeTimes;
}

/** log density of the signed growth-rate prior `g ~ Normal(0, σ_g)`. */
export function growthRateLogPrior(g: Real, sigmaG: Real): Real {
    if (!Number.isFinite(g)) return -Infinity;
    return -0.5 * Util.log(2 * Math.PI * sigmaG * sigmaG) - (g * g) / (2 * sigmaG * sigmaG);
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

/**
 * Gibbs operator on the exponential-growth present size `Ne0`: with `g` held, the full
 * conditional of `x = 1/Ne0` given the tree is `Gamma(shape=N, rate=B(g)+neHyperRate)`
 * (the constant-Ne conjugacy with `S → B(g)`; kernel `x^{N−1} e^{−(B(g)+rate)x}` with the
 * `1/Ne0 ~ Exp(neHyperRate)` prior).  Drawn as an Erlang(N) via the shared {@link drawErlang},
 * so at g = 0 (⇒ B(0) = S) the draw stream is Object.is-identical to the constant-Ne Ne-Gibbs.
 */
class Ne0GibbsOperator implements Move {
    readonly name = 'growth.Ne0Gibbs';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'gibbs' as const;
    readonly weight: Real;
    readonly descriptor: MoveDescriptor;

    constructor(private readonly neHyperRate: Real, weight: Real) {
        this.weight = weight;
        this.descriptor = {
            name: this.name, cliFlag: '--weight-growth-ne0', weightKey: 'weight_growth_ne0', label: this.name,
            tier: 'plugin', owner: 'growthCoalescentExp',
            summary: 'Conjugate Gibbs draw of the exp-growth present size: 1/Ne0 ~ Gamma(N, B(g)+rate) (Erlang).',
            samples: ['param'], preserves: [], kind: 'gibbs',
            policy: 'conjugate Gamma (Erlang) full-conditional draw',
            cost: { total: 'N', span: '1', memory: '1', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'gibbs-exact', adapts: false, specRef: '\\secref{growthcoalescent}',
            modes: ['dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with the exponential-growth coalescent tree prior',
            fixes: 'resamples the exp-growth present effective size Ne0', defaultOn: true, defaultWeight: 1,
        };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const nodeTimes = requireNodeTimes(state, 'growth.Ne0Gibbs');
        const g = readScalar(state, GROWTH_RATE_SLOT, 0);
        const { N, intervals } = coalescentIntervalList(state.history.tree, nodeTimes);
        const B = expGrowthB(intervals, g);
        const beta = B + this.neHyperRate;
        const x = drawErlang(N, beta, rng);   // x = 1/Ne0 ~ Gamma(N, B(g)+neHyperRate)
        const Ne0 = 1 / x;
        const newExtra = new Map(state.extra);
        newExtra.set(NE0_SLOT, { kind: 'RealArray', value: [Ne0] });
        return { proposed: { history: state.history, extra: newExtra }, logHR: 0 };
    }
}

/** Thin factory wrapper (keeps the call site unchanged in shape; stateless conjugate draw ⇒ no serializeState). */
export function ne0GibbsOperator(neHyperRate: Real, weight = 1): Move {
    return new Ne0GibbsOperator(neHyperRate, weight);
}

/**
 * ADDITIVE symmetric random-walk MH on the SIGNED growth rate `g`: proposal
 * `g' = g + exp(logSigma)·Z` (Z standard normal); the proposal is symmetric so the Hastings
 * ratio is 0 (the runner adds the target-LL + prior deltas).  NOT the multiplicative log-space
 * kernel — `g` may be negative.  Adapts logSigma toward the 1-D RW optimum (0.44) during
 * burn-in (Extension F), mirroring the birth-death slide's adapt hook.
 */
export class GrowthRateSlideOperator implements Move {
    readonly name = 'growth.growthRateSlide';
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
            name: this.name, cliFlag: '--weight-growth-rate', weightKey: 'weight_growth_rate', label: this.name,
            tier: 'plugin', owner: 'growthCoalescent',
            summary: 'Additive symmetric RW-Metropolis slide on the signed growth rate g of the growth coalescent.',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'additive symmetric random-walk Metropolis',
            cost: { total: 'N', span: '1', memory: '1', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: true, specRef: '\\secref{growthcoalescent}',
            modes: ['dated-time-tree'],
            chainTypes: ['single', 'replica', 'multi-family'],
            compat: [],
            whenToEnable: 'auto-enabled with a parametric growth coalescent tree prior',
            fixes: 'resamples the signed growth rate g', defaultOn: true, defaultWeight: 1,
        };
    }

    /** Explicit adaptation state (the `logSigma` RW step size) — serialized so it survives a checkpoint. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const g = readScalar(state, GROWTH_RATE_SLOT, this.fallback);
        const gNew = g + Util.exp(this.logSigma) * stdNormal(rng);
        const patched = new Map(state.extra);
        patched.set(GROWTH_RATE_SLOT, { kind: 'RealArray', value: [gNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: 0 };   // symmetric
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/**
 * MULTIPLICATIVE (log-space) random-walk MH on a POSITIVE scalar slot (logistic `N0` or `K`):
 * proposal `x' = x·exp(σZ)`; returns the multiplicative-kernel Jacobian Hastings ratio
 * `log(x'/x)` (the runner adds the target-LL + prior deltas).  Cloned from the birth-death
 * diversification slide.  Adapts σ toward 0.44 during burn-in (Extension F).
 */
export class PositiveScalarSlideOperator implements Move {
    readonly name: string;
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;

    constructor(
        private readonly slot: string, opName: string,
        private readonly fallback: Real, weight: Real, initialSigma: Real,
    ) {
        this.name = opName;
        this.weight = weight;
        this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space RW-Metropolis slide on the '${this.slot}' positive scalar.`,
            owner: 'growthCoalescentLogistic', specRef: '\\secref{growthcoalescent}',
        });
    }

    /** Explicit adaptation state (the `logSigma` RW step size) — serialized so it survives a checkpoint. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const x = readScalar(state, this.slot, this.fallback);
        const xNew = x * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const patched = new Map(state.extra);
        patched.set(this.slot, { kind: 'RealArray', value: [xNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(xNew) - Util.log(x) };
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

// ---------------------------------------------------------------------------
// Term option interfaces
// ---------------------------------------------------------------------------

export interface GrowthCoalescentExpOpts {
    /** Rate of the `1/Ne0 ~ Exp(rate)` present-size hyperprior (default 1). */
    neHyperRate?: Real;
    /** SD of the signed growth-rate prior `g ~ Normal(0, σ_g)` (default 1 — weakly informative). */
    growthRateSd?: Real;
    /** Initial present size Ne0 (default 1). */
    initialNe0?: Real;
    /** Initial growth rate g (default 0 — the constant-Ne point). */
    initialGrowthRate?: Real;
    /** Move weight of the Ne0-Gibbs (default 1). */
    ne0Weight?: Real;
    /** Move weight of the growth-rate slide (default 1). */
    growthRateWeight?: Real;
    /** Initial RW step σ for the growth-rate slide (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
}

export interface GrowthCoalescentLogisticOpts {
    /** Rate of the `1/N0 ~ Exp(rate)` present-size hyperprior (default 1). */
    n0HyperRate?: Real;
    /** Rate of the `1/K ~ Exp(rate)` carrying-capacity hyperprior (default 1).  We put the same
     *  `1/K ~ Exp` prior on K as on N0 (both are population sizes on the same scale); this is
     *  proper and scale-consistent.  Both signs of (K − N0) are permitted (no N0 < K constraint). */
    kHyperRate?: Real;
    /** SD of the signed growth-rate prior `g ~ Normal(0, σ_g)` (default 1 — weakly informative). */
    growthRateSd?: Real;
    /** Initial present size N0 (default 1). */
    initialN0?: Real;
    /** Initial carrying capacity K (default 2). */
    initialK?: Real;
    /** Initial growth rate g (default 0 — the constant-N0 point). */
    initialGrowthRate?: Real;
    /** Move weights. */
    n0Weight?: Real;
    kWeight?: Real;
    growthRateWeight?: Real;
    /** Initial RW step σ for the slides (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
}

// ---------------------------------------------------------------------------
// Exponential-growth terms
// ---------------------------------------------------------------------------

/**
 * Exponential-growth coalescent with KNOWN (fixed) `Ne0, g` — the degenerate
 * `growthCoalescentExpTerm` with no sampled parameters and no moves (the clean fixed-parameter
 * target for the node-time move / DB / g = 0 reduction tests, mirroring `birthDeathTermFixed`).
 */
export function growthCoalescentExpTermFixed(Ne0: Real, g: Real): LogTargetTerm {
    if (!(Ne0 > 0) || !Number.isFinite(Ne0)) throw new Error(`growthCoalescentExpTermFixed: Ne0 must be positive finite, got ${Ne0}`);
    if (!Number.isFinite(g)) throw new Error(`growthCoalescentExpTermFixed: g must be finite, got ${g}`);
    return {
        name: 'growthCoalescentExpFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = requireNodeTimes(state, 'growthCoalescentExpFixed');
            const { N, internalAgesAsc, intervals } = coalescentIntervalList(state.history.tree, nodeTimes);
            return growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The exponential-growth coalescent tree-prior term (`\secref{growthcoalescent}`). */
export function growthCoalescentExpTerm(opts: GrowthCoalescentExpOpts = {}): LogTargetTerm {
    const neHyperRate = opts.neHyperRate ?? 1;
    const sigmaG = opts.growthRateSd ?? 1;
    const initialNe0 = opts.initialNe0 ?? 1;
    const initialG = opts.initialGrowthRate ?? 0;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(neHyperRate > 0) || !Number.isFinite(neHyperRate)) throw new Error(`growthCoalescentExpTerm: neHyperRate must be positive finite, got ${neHyperRate}`);
    if (!(sigmaG > 0) || !Number.isFinite(sigmaG)) throw new Error(`growthCoalescentExpTerm: growthRateSd must be positive finite, got ${sigmaG}`);
    if (!(initialNe0 > 0)) throw new Error(`growthCoalescentExpTerm: initialNe0 must be positive, got ${initialNe0}`);
    if (!Number.isFinite(initialG)) throw new Error(`growthCoalescentExpTerm: initialGrowthRate must be finite, got ${initialG}`);

    return {
        name: 'growthCoalescentExp',
        stateSchema: [
            { slotName: NE0_SLOT, kind: 'RealArray' },
            { slotName: GROWTH_RATE_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        // The proper 1/Ne0 ~ Exp hyperprior ties the genealogy height to Ne0 ⇒ fixes the height
        // scale, a self-contained Mode-2 calibration source (\secref{calibration}).
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const ne0Slot = state.extra.get(NE0_SLOT);
            const gSlot = state.extra.get(GROWTH_RATE_SLOT);
            if (ne0Slot === undefined) throw new Error('growthCoalescentExp: growth.Ne0 slot absent');
            if (gSlot === undefined) throw new Error('growthCoalescentExp: growth.growthRate slot absent');
            const Ne0 = (ne0Slot.value as number[])[0];
            const g = (gSlot.value as number[])[0];
            const nodeTimes = requireNodeTimes(state, 'growthCoalescentExp');
            const { N, internalAgesAsc, intervals } = coalescentIntervalList(state.history.tree, nodeTimes);
            return growthCoalescentExpLogDensity(intervals, internalAgesAsc, N, Ne0, g)
                + neHyperLogPrior(Ne0, neHyperRate)          // 1/Ne0 ~ Exp(neHyperRate)
                + growthRateLogPrior(g, sigmaG);             // g ~ Normal(0, σ_g)
        },
        operators: [
            ne0GibbsOperator(neHyperRate, opts.ne0Weight ?? 1),
            new GrowthRateSlideOperator(initialG, opts.growthRateWeight ?? 1, initialSigma),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            // 1/Ne0 ~ Exp(neHyperRate): Ne0 = 1 / (−log u / rate);  g ~ Normal(0, σ_g).
            let u = rng(); while (u <= 0) u = rng();
            const Ne0 = 1 / (-Util.log(u) / neHyperRate);
            const g = sigmaG * stdNormal(rng);
            return new Map<string, StateSlot>([
                [NE0_SLOT, { kind: 'RealArray', value: [Ne0] }],
                [GROWTH_RATE_SLOT, { kind: 'RealArray', value: [g] }],
            ]);
        },
    };
}

// ---------------------------------------------------------------------------
// Logistic-growth terms
// ---------------------------------------------------------------------------

/**
 * Logistic-growth coalescent with KNOWN (fixed) `N0, K, g` — the degenerate
 * `growthCoalescentLogisticTerm` with no sampled parameters and no moves.
 */
export function growthCoalescentLogisticTermFixed(N0: Real, K: Real, g: Real): LogTargetTerm {
    if (!(N0 > 0) || !Number.isFinite(N0)) throw new Error(`growthCoalescentLogisticTermFixed: N0 must be positive finite, got ${N0}`);
    if (!(K > 0) || !Number.isFinite(K)) throw new Error(`growthCoalescentLogisticTermFixed: K must be positive finite, got ${K}`);
    if (!Number.isFinite(g)) throw new Error(`growthCoalescentLogisticTermFixed: g must be finite, got ${g}`);
    return {
        name: 'growthCoalescentLogisticFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = requireNodeTimes(state, 'growthCoalescentLogisticFixed');
            const { internalAgesAsc, intervals } = coalescentIntervalList(state.history.tree, nodeTimes);
            return growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, N0, K, g);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The logistic-growth coalescent tree-prior term (`\secref{growthcoalescent}`). */
export function growthCoalescentLogisticTerm(opts: GrowthCoalescentLogisticOpts = {}): LogTargetTerm {
    const n0HyperRate = opts.n0HyperRate ?? 1;
    const kHyperRate = opts.kHyperRate ?? 1;
    const sigmaG = opts.growthRateSd ?? 1;
    const initialN0 = opts.initialN0 ?? 1;
    const initialK = opts.initialK ?? 2;
    const initialG = opts.initialGrowthRate ?? 0;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(n0HyperRate > 0) || !Number.isFinite(n0HyperRate)) throw new Error(`growthCoalescentLogisticTerm: n0HyperRate must be positive finite, got ${n0HyperRate}`);
    if (!(kHyperRate > 0) || !Number.isFinite(kHyperRate)) throw new Error(`growthCoalescentLogisticTerm: kHyperRate must be positive finite, got ${kHyperRate}`);
    if (!(sigmaG > 0) || !Number.isFinite(sigmaG)) throw new Error(`growthCoalescentLogisticTerm: growthRateSd must be positive finite, got ${sigmaG}`);
    if (!(initialN0 > 0)) throw new Error(`growthCoalescentLogisticTerm: initialN0 must be positive, got ${initialN0}`);
    if (!(initialK > 0)) throw new Error(`growthCoalescentLogisticTerm: initialK must be positive, got ${initialK}`);
    if (!Number.isFinite(initialG)) throw new Error(`growthCoalescentLogisticTerm: initialGrowthRate must be finite, got ${initialG}`);

    return {
        name: 'growthCoalescentLogistic',
        stateSchema: [
            { slotName: N0_SLOT, kind: 'RealArray' },
            { slotName: K_SLOT, kind: 'RealArray' },
            { slotName: GROWTH_RATE_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const n0Slot = state.extra.get(N0_SLOT);
            const kSlot = state.extra.get(K_SLOT);
            const gSlot = state.extra.get(GROWTH_RATE_SLOT);
            if (n0Slot === undefined) throw new Error('growthCoalescentLogistic: growth.N0 slot absent');
            if (kSlot === undefined) throw new Error('growthCoalescentLogistic: growth.K slot absent');
            if (gSlot === undefined) throw new Error('growthCoalescentLogistic: growth.growthRate slot absent');
            const N0 = (n0Slot.value as number[])[0];
            const K = (kSlot.value as number[])[0];
            const g = (gSlot.value as number[])[0];
            const nodeTimes = requireNodeTimes(state, 'growthCoalescentLogistic');
            const { internalAgesAsc, intervals } = coalescentIntervalList(state.history.tree, nodeTimes);
            return growthCoalescentLogisticLogDensity(intervals, internalAgesAsc, N0, K, g)
                + neHyperLogPrior(N0, n0HyperRate)           // 1/N0 ~ Exp(n0HyperRate)
                + neHyperLogPrior(K, kHyperRate)             // 1/K  ~ Exp(kHyperRate)
                + growthRateLogPrior(g, sigmaG);             // g ~ Normal(0, σ_g)
        },
        operators: [
            new PositiveScalarSlideOperator(N0_SLOT, 'growth.N0Slide', initialN0, opts.n0Weight ?? 1, initialSigma),
            new PositiveScalarSlideOperator(K_SLOT, 'growth.KSlide', initialK, opts.kWeight ?? 1, initialSigma),
            new GrowthRateSlideOperator(initialG, opts.growthRateWeight ?? 1, initialSigma),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            let u = rng(); while (u <= 0) u = rng();
            const N0 = 1 / (-Util.log(u) / n0HyperRate);
            let v = rng(); while (v <= 0) v = rng();
            const K = 1 / (-Util.log(v) / kHyperRate);
            const g = sigmaG * stdNormal(rng);
            return new Map<string, StateSlot>([
                [N0_SLOT, { kind: 'RealArray', value: [N0] }],
                [K_SLOT, { kind: 'RealArray', value: [K] }],
                [GROWTH_RATE_SLOT, { kind: 'RealArray', value: [g] }],
            ]);
        },
    };
}
