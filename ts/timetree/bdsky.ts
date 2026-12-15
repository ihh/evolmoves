/**
 * P0 birth-death skyline (BDSKY, `\secref{bdsky}`) — the piecewise-constant-rate
 * generalisation of the FBD (`ts/timetree/fbd.ts`), the standard genomic-epidemiology
 * estimator of the effective reproduction number `R_e(t)` through time.
 *
 * Backward time is partitioned into L intervals `[α_i, α_{i+1}]`, i=0..L-1, α_0=0 (the
 * present = most recent sample) and α_L = origin (= root age); rates (λ_i, μ_i, ψ_i) are
 * constant on interval i.  The epidemiological reparameterisation (`\secref{bdsky}`,
 * Stadler et al. 2013) samples the effective reproduction number `R_e,i = λ_i/δ_i`, the
 * becoming-uninfectious rate `δ_i = μ_i+ψ_i`, and the sampling proportion `s_i = ψ_i/δ_i`
 * — inverted by λ_i = R_e,i·δ_i, μ_i = δ_i(1−s_i), ψ_i = s_i·δ_i (this removes FBD's λ>μ
 * restriction: R_e<1 is a declining epidemic).  In v1 R_e is per-interval (the skyline),
 * δ and s are SHARED, and ρ (present-day sampling) is fixed (default 0 for a serial epidemic
 * — the most recent tip is then a ψ-sample, not a ρ-sample).
 *
 * The two process functions solve `\eqref{eq:fbdfunctions}` per interval with
 * `c1_i = √((λ_i−μ_i−ψ_i)²+4λ_iψ_i)`, but `c2_i` is fixed by CONTINUITY of E across the
 * interval boundary (`\eqref{eq:bdskyrecursion}`): with E(α_0)=1−ρ and E flowing up,
 * `c2_i = ((λ_i+μ_i+ψ_i) − 2λ_i·E(α_i))/c1_i`, and E(α_{i+1}) = E_i(α_{i+1}) initialises the
 * next interval.  The log-propagator accumulates across intervals; the density is
 * `\eqref{eq:bdskydensity}` with per-interval rate lookups.  At L=1 it reduces to the FBD
 * `fbdLogDensity` (bit-checked); the multi-interval path is cross-checked against an
 * INDEPENDENT backward Gavryushkina/Stadler recursion in `bdsky.test.ts`.
 *
 * The design (parameterisation, priors, defaults) + the correctness of the E-recursion and
 * the reduction were verified by a design workflow against Stadler et al. (2013, PNAS),
 * Gavryushkina et al. (2014), and MacPherson et al. (2022).
 */
import { Tree, Node, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { rootAgeLogPrior } from './yule';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

const RE_SLOT = 'bdsky.Re';           // per-interval R_e (RealArray length L)
const DELTA_SLOT = 'bdsky.delta';     // shared becoming-uninfectious rate δ (RealArray length 1)
const S_SLOT = 'bdsky.s';             // shared sampling proportion s ∈ (0,1) (RealArray length 1)

/** A tip at an age below this is EXTANT (present-day, ρ-sampled) when ρ>0; when ρ=0 all
 *  tips (incl. age 0) are serial ψ-samples. */
const EXTANT_AGE_TOL = 1e-9;

// ---------------------------------------------------------------------------
// Reparameterisation (R_e, δ, s) → (λ, μ, ψ)
// ---------------------------------------------------------------------------

/** `(R_e, δ, s) → (λ, μ, ψ)`: λ = R_e·δ, ψ = s·δ, μ = δ(1−s) = δ − ψ.  So R_e = λ/(μ+ψ),
 *  δ = μ+ψ, s = ψ/(μ+ψ).  No positivity restriction between λ and μ (R_e<1 allowed). */
export function lambdaMuPsiFromReDeltaS(Re: Real, delta: Real, s: Real): { lambda: Real; mu: Real; psi: Real } {
    const lambda = Re * delta;
    const psi = s * delta;
    const mu = delta * (1 - s);
    return { lambda, mu, psi };
}

/** The interval (0-based, present→past) containing `age`: low-closed boundaries, so a node
 *  exactly at a change-time belongs to the UPPER interval; the root age (which never appears
 *  in `changeTimesAsc`, the L−1 INTERIOR boundaries) lands in the top interval L−1. */
export function intervalOf(age: Real, changeTimesAsc: number[]): number {
    let i = 0;
    while (i < changeTimesAsc.length && age >= changeTimesAsc[i]) i++;
    return i;
}

/** L equidistant interior change-times over [0, rootAge]: `[rootAge/L, …, (L−1)rootAge/L]`
 *  (length L−1).  The production default (BEAST2's equidistant scheme). */
export function equidistantChangeTimes(rootAge: Real, L: number): number[] {
    const ct: number[] = [];
    for (let j = 1; j < L; j++) ct.push((j * rootAge) / L);
    return ct;
}

// ---------------------------------------------------------------------------
// The per-interval E-recursion + log-propagator cache (\eqref{eq:bdskyrecursion})
// ---------------------------------------------------------------------------

interface BdskyCache {
    L: number;
    alpha: number[];       // young-edge age of each interval (alpha[0]=0)
    c1: number[];
    c2: number[];
    cumLogQ: number[];     // logQ at the young edge alpha[i] (cumLogQ[0]=0)
    lambda: number[]; mu: number[]; psi: number[];
    changeTimesAsc: number[];
}

/** Build the interval cache by the forward (present→past) E-recursion; returns null on any
 *  out-of-range interval (c1≤0, a non-positive denominator, a negative width) so the caller
 *  returns −∞.  This is where the subcritical (R_e<1) regime's guards live. */
function buildBdskyCache(
    changeTimesAsc: number[], lambda: number[], mu: number[], psi: number[], rho: Real,
): BdskyCache | null {
    const L = lambda.length;
    if (changeTimesAsc.length !== L - 1) return null;
    const alpha = new Array<number>(L);
    alpha[0] = 0;
    for (let i = 1; i < L; i++) alpha[i] = changeTimesAsc[i - 1];
    const c1 = new Array<number>(L), c2 = new Array<number>(L), cumLogQ = new Array<number>(L);
    cumLogQ[0] = 0;
    let Eyoung = 1 - rho;                       // E(α_0 = 0) = 1 − ρ
    for (let i = 0; i < L; i++) {
        const lam = lambda[i], m = mu[i], ps = psi[i];
        const sum = lam + m + ps;
        const cc1 = Math.sqrt((lam - m - ps) * (lam - m - ps) + 4 * lam * ps);
        if (!(cc1 > 0) || !Number.isFinite(cc1)) return null;   // degenerate/critical interval
        const cc2 = (sum - 2 * lam * Eyoung) / cc1;
        if (!Number.isFinite(cc2)) return null;
        c1[i] = cc1; c2[i] = cc2;
        if (i < L - 1) {
            const w = alpha[i + 1] - alpha[i];
            if (!(w >= 0) || !Number.isFinite(w)) return null;
            const e = Util.exp(-cc1 * w);
            const Dw = e * (1 - cc2) + (1 + cc2);
            if (!(Dw > 0) || !Number.isFinite(Dw)) return null;
            const Eold = (sum + cc1 * ((e * (1 - cc2) - (1 + cc2)) / Dw)) / (2 * lam);
            cumLogQ[i + 1] = cumLogQ[i] + (Util.log(4) - cc1 * w - 2 * Util.log(Dw));
            Eyoung = Eold;
        }
    }
    return { L, alpha, c1, c2, cumLogQ, lambda, mu, psi, changeTimesAsc };
}

/** `E(age)` from the cache; returns NaN on a non-positive denominator (caller treats as −∞). */
function bdskyEfromCache(cache: BdskyCache, age: Real): Real {
    const i = intervalOf(age, cache.changeTimesAsc);
    const c1 = cache.c1[i], c2 = cache.c2[i];
    const sum = cache.lambda[i] + cache.mu[i] + cache.psi[i];
    const tau = age - cache.alpha[i];
    const e = Util.exp(-c1 * tau);
    const D = e * (1 - c2) + (1 + c2);
    if (!(D > 0) || !Number.isFinite(D)) return NaN;
    return (sum + c1 * ((e * (1 - c2) - (1 + c2)) / D)) / (2 * cache.lambda[i]);
}

/** `log Q(age)` (the accumulated log-propagator) from the cache; NaN on a bad denominator. */
function bdskyLogQfromCache(cache: BdskyCache, age: Real): Real {
    const i = intervalOf(age, cache.changeTimesAsc);
    const c1 = cache.c1[i], c2 = cache.c2[i];
    const tau = age - cache.alpha[i];
    const D = Util.exp(-c1 * tau) * (1 - c2) + (1 + c2);
    if (!(D > 0) || !Number.isFinite(D)) return NaN;
    return cache.cumLogQ[i] + (Util.log(4) - c1 * tau - 2 * Util.log(D));
}

// ---------------------------------------------------------------------------
// The assembled density (\eqref{eq:bdskydensity})
// ---------------------------------------------------------------------------

/**
 * The origin-conditioned BDSKY reconstructed-tree log-density (`\eqref{eq:bdskydensity}`,
 * WITHOUT parameter / root-age hyperpriors).  At L=1 (changeTimesAsc=[]) bit-reduces to
 * `fbdLogDensity` (up to summation order in the rate terms).
 *
 * @param changeTimesAsc  the L−1 INTERIOR interval boundaries, ascending (never includes
 *   the root age); `[]` for L=1.
 * @param lambda,mu,psi   per-interval rates (length L), present→past.
 * @param rho             present-day sampling fraction ρ ∈ [0,1] (0 for a serial epidemic).
 * @param internalAgesAsc the N−1 branching-node ages, ascending (last = root).
 * @param serialTipAges   ages of serially-sampled (ψ) tips (may include 0 when ρ=0).
 * @param nExtant         number of extant (age-0, ρ-sampled) tips.
 * @param conditionOnSampling  subtract log(1 − E(root)); default true.
 */
export function bdskyLogDensity(
    changeTimesAsc: number[], lambda: number[], mu: number[], psi: number[], rho: Real,
    internalAgesAsc: number[], serialTipAges: number[], nExtant: number,
    conditionOnSampling: boolean,
): Real {
    const L = lambda.length;
    if (!(rho >= 0) || !(rho <= 1) || !Number.isFinite(rho)) return -Infinity;
    if (mu.length !== L || psi.length !== L) return -Infinity;
    if (changeTimesAsc.length !== L - 1) return -Infinity;
    const nInternal = internalAgesAsc.length;
    const nSerial = serialTipAges.length;
    const N = nExtant + nSerial;
    if (nInternal < 1 || N < 2) return -Infinity;
    if (nInternal !== N - 1) return -Infinity;
    if (rho === 0 && nExtant > 0) return -Infinity;   // extant tips impossible without present-day sampling
    for (let i = 0; i < L; i++) {
        if (!(lambda[i] > 0) || !Number.isFinite(lambda[i])) return -Infinity;
        if (!(mu[i] >= 0) || !Number.isFinite(mu[i])) return -Infinity;
        if (!(psi[i] >= 0) || !Number.isFinite(psi[i])) return -Infinity;
    }
    const cache = buildBdskyCache(changeTimesAsc, lambda, mu, psi, rho);
    if (cache === null) return -Infinity;
    const rootAge = internalAgesAsc[nInternal - 1];

    let lp = nExtant > 0 ? nExtant * Util.log(rho) : 0;
    for (const t of internalAgesAsc) {
        if (!(t >= 0) || !Number.isFinite(t)) return -Infinity;
        lp += Util.log(lambda[intervalOf(t, changeTimesAsc)]);
        const lq = bdskyLogQfromCache(cache, t);
        if (!Number.isFinite(lq)) return -Infinity;
        lp += lq;
    }
    const lqRoot = bdskyLogQfromCache(cache, rootAge);    // origin factor (doubles the root)
    if (!Number.isFinite(lqRoot)) return -Infinity;
    lp += lqRoot;
    for (const y of serialTipAges) {
        if (!(y >= 0) || !Number.isFinite(y)) return -Infinity;
        const iy = intervalOf(y, changeTimesAsc);
        if (!(psi[iy] > 0)) return -Infinity;             // a ψ-sample needs ψ>0 in its interval
        lp += Util.log(psi[iy]);
        const lq = bdskyLogQfromCache(cache, y);
        if (!Number.isFinite(lq)) return -Infinity;
        lp -= lq;
    }
    if (conditionOnSampling) {
        const oneMinusE = 1 - bdskyEfromCache(cache, rootAge);
        if (!(oneMinusE > 0) || !Number.isFinite(oneMinusE)) return -Infinity;
        lp -= Util.log(oneMinusE);
    }
    if (!Number.isFinite(lp)) return -Infinity;           // catch mid-recursion NaN
    return lp;
}

/** Extract `(N, nExtant, serialTipAges, internal ages ascending, root age)` from the timed
 *  tree with the ρ-DEPENDENT tip split: when ρ>0 an age-0 tip is EXTANT, otherwise (ρ=0) all
 *  tips — including the most-recent at age 0 — are serial ψ-samples. */
export function bdskyTreeStats(tree: Tree, nodeTimes: Map<Node, Real>, rho: Real): {
    N: number; nExtant: number; serialTipAges: number[]; internalAgesAsc: number[]; rootAge: Real;
} {
    const internalAges: number[] = [];
    const serialTipAges: number[] = [];
    let N = 0, nExtant = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`bdsky: missing age for node ${n}`);
        if (degree(n, tree) <= 1) {
            N += 1;
            if (rho > 0 && t <= EXTANT_AGE_TOL) nExtant += 1;
            else serialTipAges.push(t);
        } else {
            internalAges.push(t);
        }
    }
    internalAges.sort((a, b) => a - b);
    const rootAge = internalAges.length > 0 ? internalAges[internalAges.length - 1] : 0;
    return { N, nExtant, serialTipAges, internalAgesAsc: internalAges, rootAge };
}

// ---------------------------------------------------------------------------
// Parameter Metropolis slides
// ---------------------------------------------------------------------------

function readArray(state: ChainState, slot: string): Real[] | undefined {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[]) : undefined;
}

/** Standard normal from two uniforms (Box–Muller). */
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Per-interval multiplicative (log-space) RW MH on `R_e`: picks a uniform-random interval
 *  each proposal and slides that element (`R_e,i' = R_e,i·exp(σZ)`), so the move pool is flat
 *  regardless of L.  Returns the multiplicative Hastings ratio `log(R_e,i'/R_e,i)`. */
class ReSlideOperator implements Move {
    readonly name = 'bdsky.ReSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly L: number, private readonly initial: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: 'Per-interval multiplicative log-space random-walk Metropolis slide on the skyline R_e.',
            owner: 'bdsky', specRef: '\\secref{bdsky}',
        });
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, RE_SLOT) ?? new Array<Real>(this.L).fill(this.initial);
        const i = Math.min(arr.length - 1, Math.floor(rng() * arr.length));
        const re = arr[i];
        const reNew = re * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const next = arr.slice(); next[i] = reNew;
        const patched = new Map(state.extra);
        patched.set(RE_SLOT, { kind: 'RealArray', value: next });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(reNew) - Util.log(re) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Multiplicative log-space RW MH on the shared becoming-uninfectious rate `δ` (>0). */
class DeltaSlideOperator implements Move {
    readonly name = 'bdsky.deltaSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly initial: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: 'Multiplicative log-space random-walk Metropolis slide on the becoming-uninfectious rate δ.',
            owner: 'bdsky', specRef: '\\secref{bdsky}',
        });
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, DELTA_SLOT) ?? [this.initial];
        const d = arr[0];
        const dNew = d * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const patched = new Map(state.extra);
        patched.set(DELTA_SLOT, { kind: 'RealArray', value: [dNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(dNew) - Util.log(d) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** Logit-space RW MH on the shared sampling proportion `s ∈ (0,1)`. */
class SamplingProportionSlideOperator implements Move {
    readonly name = 'bdsky.sSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly initial: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = {
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            tier: 'plugin', owner: 'bdsky',
            summary: 'Logit-space random-walk Metropolis slide on the sampling proportion s ∈ (0,1).',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'logit-space random-walk Metropolis',
            cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: true, specRef: '\\secref{bdsky}',
            modes: ['dated-time-tree'], chainTypes: ['single', 'replica', 'multi-family'], compat: [],
            whenToEnable: 'auto-enabled with its owning tree prior',
            fixes: 'resamples the sampling-proportion s parameter', defaultOn: true, defaultWeight: 1,
        };
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const arr = readArray(state, S_SLOT) ?? [this.initial];
        const s = arr[0];
        if (!(s > 0) || !(s < 1)) return { proposed: { history: state.history, extra: state.extra }, logHR: -Infinity };
        const y = Util.log(s / (1 - s));
        const yNew = y + Util.exp(this.logSigma) * stdNormal(rng);
        const sNew = 1 / (1 + Util.exp(-yNew));
        const patched = new Map(state.extra);
        patched.set(S_SLOT, { kind: 'RealArray', value: [sNew] });
        const logHR = Util.log(sNew * (1 - sNew)) - Util.log(s * (1 - s));
        return { proposed: { history: state.history, extra: patched }, logHR };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

// ---------------------------------------------------------------------------
// Priors
// ---------------------------------------------------------------------------

/** LogNormal(logMean, logSd) log-density at x>0. */
function logNormalLogPdf(x: Real, logMean: Real, logSd: Real): Real {
    if (!(x > 0)) return -Infinity;
    const lx = Util.log(x);
    return -Util.log(x) - Util.log(logSd) - 0.5 * Util.log(2 * Math.PI) - ((lx - logMean) * (lx - logMean)) / (2 * logSd * logSd);
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface BdskyOpts {
    /** Number of equidistant skyline intervals L (default 5).  Ignored if `changeTimes` given. */
    intervals?: number;
    /** Explicit absolute interior change-times (length L−1, ascending); overrides the
     *  equidistant scheme with FIXED boundaries (L = changeTimes.length + 1). */
    changeTimes?: number[];
    /** Present-day sampling fraction ρ ∈ [0,1] (default 0 — serial epidemic). */
    samplingFraction?: Real;
    /** Condition on sampling ≥1 lineage (default true). */
    conditionOnSampling?: boolean;
    /** LogNormal prior on each per-interval `R_e`: log-mean (default 0 ⇒ median 1). */
    rePriorLogMean?: Real;
    /** LogNormal prior on each per-interval `R_e`: log-sd (default 1). */
    rePriorLogSd?: Real;
    /** Rate of the Exponential prior on δ (default 1). */
    deltaPriorRate?: Real;
    /** Rate of the Exponential prior on the root age (default 1). */
    rootAgePriorRate?: Real;
    /** Initial `R_e` for all intervals (default 1). */
    initialRe?: Real;
    /** Initial δ (default 1). */
    initialDelta?: Real;
    /** Initial s (default 0.5). */
    initialS?: Real;
    /** Move weights (default 1 each). */
    reWeight?: Real; deltaWeight?: Real; sWeight?: Real;
    /** Initial RW step σ for the slides (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
}

function resolveIntervalCount(opts: BdskyOpts): number {
    if (opts.changeTimes && opts.changeTimes.length > 0) return opts.changeTimes.length + 1;
    return opts.intervals ?? 5;
}

/** Resolve the L−1 interior change-times: fixed explicit boundaries, or equidistant over the
 *  current root age (dynamic — RECOMPUTED every call, never memoised, so the grid always
 *  reflects the live root; a stale grid would break detailed balance under time moves). */
function resolveChangeTimes(opts: BdskyOpts, L: number, rootAge: Real): number[] {
    if (opts.changeTimes && opts.changeTimes.length > 0) return opts.changeTimes;
    return equidistantChangeTimes(rootAge, L);
}

/** BDSKY with KNOWN (fixed) per-interval `R_e`, shared `δ`, `s` — the clean fixed-parameter
 *  target for the reduction / DB tests (mirrors `fbdTermFixed`). */
export function bdskyTermFixed(
    Re: number[], delta: Real, s: Real,
    opts: { changeTimes?: number[]; samplingFraction?: Real; conditionOnSampling?: boolean; rootAgePriorRate?: Real } = {},
): LogTargetTerm {
    const L = Re.length;
    const rho = opts.samplingFraction ?? 0;
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const bopts: BdskyOpts = { changeTimes: opts.changeTimes, samplingFraction: rho, conditionOnSampling: cond };
    return {
        name: 'bdskyFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('bdskyFixed requires Mode 2 (tree.nodeTimes)');
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(state.history.tree, nodeTimes, rho);
            const changeTimesAsc = resolveChangeTimes(bopts, L, rootAge);
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (let i = 0; i < L; i++) {
                const { lambda: l, mu: m, psi: p } = lambdaMuPsiFromReDeltaS(Re[i], delta, s);
                lambda.push(l); mu.push(m); psi.push(p);
            }
            return bdskyLogDensity(changeTimesAsc, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, cond)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The birth-death skyline tree-prior term (`\secref{bdsky}`). */
export function bdskyTerm(opts: BdskyOpts = {}): LogTargetTerm {
    const L = resolveIntervalCount(opts);
    const rho = opts.samplingFraction ?? 0;
    const cond = opts.conditionOnSampling ?? true;
    const reLogMean = opts.rePriorLogMean ?? 0;
    const reLogSd = opts.rePriorLogSd ?? 1;
    const deltaRate = opts.deltaPriorRate ?? 1;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const initialRe = opts.initialRe ?? 1;
    const initialDelta = opts.initialDelta ?? 1;
    const initialS = opts.initialS ?? 0.5;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(L >= 1)) throw new Error(`bdskyTerm: intervals must be >= 1, got ${L}`);
    if (!(rho >= 0) || !(rho <= 1)) throw new Error(`bdskyTerm: samplingFraction must be in [0,1], got ${rho}`);
    if (!(reLogSd > 0)) throw new Error(`bdskyTerm: rePriorLogSd must be positive, got ${reLogSd}`);
    if (!(deltaRate > 0) || !Number.isFinite(deltaRate)) throw new Error(`bdskyTerm: deltaPriorRate must be positive finite, got ${deltaRate}`);
    if (opts.changeTimes) {
        const ct = opts.changeTimes;
        for (let i = 1; i < ct.length; i++) if (!(ct[i] > ct[i - 1])) throw new Error('bdskyTerm: changeTimes must be strictly ascending positive');
        if (ct.length > 0 && !(ct[0] > 0)) throw new Error('bdskyTerm: changeTimes must be positive');
    }

    return {
        name: 'bdsky',
        stateSchema: [
            { slotName: RE_SLOT, kind: 'RealArray' },
            { slotName: DELTA_SLOT, kind: 'RealArray' },
            { slotName: S_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const reArr = readArray(state, RE_SLOT);
            const deltaArr = readArray(state, DELTA_SLOT);
            const sArr = readArray(state, S_SLOT);
            if (reArr === undefined) throw new Error('bdsky: bdsky.Re slot absent');
            if (deltaArr === undefined) throw new Error('bdsky: bdsky.delta slot absent');
            if (sArr === undefined) throw new Error('bdsky: bdsky.s slot absent');
            if (reArr.length !== L) return -Infinity;
            const delta = deltaArr[0], s = sArr[0];
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('bdsky requires Mode 2 (tree.nodeTimes)');
            if (!(delta > 0) || !Number.isFinite(delta)) return -Infinity;
            if (!(s > 0) || !(s < 1)) return -Infinity;
            let rePrior = 0;
            const lambda: number[] = [], mu: number[] = [], psi: number[] = [];
            for (let i = 0; i < L; i++) {
                const Re = reArr[i];
                if (!(Re > 0) || !Number.isFinite(Re)) return -Infinity;
                rePrior += logNormalLogPdf(Re, reLogMean, reLogSd);
                const { lambda: l, mu: m, psi: p } = lambdaMuPsiFromReDeltaS(Re, delta, s);
                lambda.push(l); mu.push(m); psi.push(p);
            }
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = bdskyTreeStats(state.history.tree, nodeTimes, rho);
            const changeTimesAsc = resolveChangeTimes(opts, L, rootAge);
            return bdskyLogDensity(changeTimesAsc, lambda, mu, psi, rho, internalAgesAsc, serialTipAges, nExtant, cond)
                + rePrior                                  // R_e ~ LogNormal (per interval)
                + (Util.log(deltaRate) - deltaRate * delta) // δ ~ Exp(deltaRate)
                + 0                                         // s ~ Uniform(0,1) ⇒ log density 0
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [
            new ReSlideOperator(L, initialRe, opts.reWeight ?? 1, initialSigma),
            new DeltaSlideOperator(initialDelta, opts.deltaWeight ?? 1, initialSigma),
            new SamplingProportionSlideOperator(initialS, opts.sWeight ?? 1, initialSigma),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            const Re: number[] = [];
            for (let i = 0; i < L; i++) Re.push(Util.exp(reLogMean + reLogSd * stdNormal(rng)));   // R_e ~ LogNormal
            let u = rng(); while (u <= 0) u = rng();
            const delta = -Util.log(u) / deltaRate;              // δ ~ Exp(deltaRate)
            let s = rng(); while (s <= 0 || s >= 1) s = rng();    // s ~ Uniform(0,1) open
            return new Map<string, StateSlot>([
                [RE_SLOT, { kind: 'RealArray', value: Re }],
                [DELTA_SLOT, { kind: 'RealArray', value: [delta] }],
                [S_SLOT, { kind: 'RealArray', value: [s] }],
            ]);
        },
    };
}
