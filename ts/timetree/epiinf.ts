/**
 * P3b EpiInf — exact stochastic-epidemic tree likelihood (`\secref{epiinf}`).
 *
 * EpiInf (Vaughan, Leventhal, Rasmussen, Drummond, Welch, Stadler 2019) treats the epidemic
 * as a STOCHASTIC jump process on the integer prevalence I(t) and computes the EXACT density of
 * the sampled transmission tree by integrating over the unobserved (hidden) prevalence
 * trajectory — the stochastic-trajectory counterpart of the DETERMINISTIC-SIR mechanistic priors
 * BDSIR (`ts/timetree/bdsir.ts`) and PhyDyn (`ts/timetree/phydyn.ts`), which pin the per-lineage
 * rates to a mean-field trajectory.
 *
 * v1 SCOPE — the analytically tractable LINEAR birth-death-sampling limit.  When the per-lineage
 * rates are density-INDEPENDENT (birth λ·I, becoming-uninfectious δ·I, sampling ψ·I), the hidden
 * lineages decouple, the master equation is exactly solvable, and the reconstructed-tree density
 * is ANALYTIC — it is exactly the serially-sampled birth-death density of `\secref{fbd}`.  The two
 * carrier functions solve the EpiInf master-equation ODEs (`\eqref{eq:epiinfode}`):
 *
 *   dE/dτ      = μ − (λ+μ+ψ)·E + λ·E²,          E(0) = 1−ρ   (no-sampled-descendant prob)
 *   d(logQ)/dτ = 2λ·E(τ) − (λ+μ+ψ),             Q(0) = 1     (branch propagator)
 *
 * which v1 integrates NUMERICALLY (classic RK4, recomputed every logProb, NEVER memoised — a
 * stale E/Q would break detailed balance under the parameter slides), rather than via the FBD
 * closed form `\eqref{eq:fbdfunctions}`.  Assembling the density `\eqref{eq:fbddensity}` with these
 * numerically-integrated E, Q therefore REDUCES to `fbdLogDensity` to integration accuracy — the
 * correctness anchor (`epiinf.test.ts`, `_stat_db_epiinf`).
 *
 * Identifiable reparameterisation (the skyline one, `\secref{bdsky}`): effective reproduction
 * number R_e = λ/δ (LogNormal prior), becoming-uninfectious rate δ = μ+ψ (Exp prior), sampling
 * proportion s = ψ/δ (Uniform), present-day sampling fraction ρ (default 0 = ongoing serial
 * epidemic).  Origin = root age.  All three sampled scalars use log-space / logit-space RW-MH
 * slides — the SAME kernels already DB-proven for BDSKY/BDSIR, so DB inherits (the reduction +
 * the numerical cross-check are the proof of the density itself).
 *
 * DEFERRED (named): the genuinely stochastic, density-DEPENDENT case — finite N with nonlinear
 * incidence λ(I)=β·S·I/N (SIS: S=N−I; SIR: S tracked) — where the shared depleting susceptible
 * pool COUPLES the lineages, the master equation no longer decouples, and there is no closed form.
 * Vaughan et al. (2019) handle it with a PARTICLE FILTER (a Monte-Carlo, pseudo-marginal estimate
 * of the tree density) — incompatible with this project's deterministic exact-logProb / detailed-
 * balance kernel without a pseudo-marginal MCMC treatment (a distinct construction, out of scope).
 * v1 lands the term + numerical master-equation integrator (the scaffold for those rates) + the
 * reparameterisation + slides + CLI + registry + DB gate.
 */
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { rootAgeLogPrior } from './yule';
import { bdskyTreeStats } from './bdsky';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

const RE_SLOT = 'epiinf.Re';       // effective reproduction number R_e = λ/δ (>0)
const DELTA_SLOT = 'epiinf.delta'; // becoming-uninfectious rate δ = μ+ψ (>0)
const S_SLOT = 'epiinf.s';         // sampling proportion s = ψ/δ ∈ (0,1)

const E_TOL = 1e-9;                 // allowed overshoot of E beyond [0,1] before rejecting

// ---------------------------------------------------------------------------
// (λ, μ, ψ) from the identifiable (R_e, δ, s) reparameterisation (\secref{bdsky})
// ---------------------------------------------------------------------------

/** `λ = R_e·δ`, `ψ = s·δ`, `μ = (1−s)·δ` — the skyline reparameterisation (`\secref{bdsky}`). */
export function lambdaMuPsiFromReDeltaS(Re: Real, delta: Real, s: Real): { lambda: Real; mu: Real; psi: Real } {
    return { lambda: Re * delta, mu: (1 - s) * delta, psi: s * delta };
}

// ---------------------------------------------------------------------------
// The EpiInf master-equation ODE integrator (\eqref{eq:epiinfode})
// ---------------------------------------------------------------------------

/**
 * Numerically integrate the EpiInf carrier functions `E(τ)` and `logQ(τ)` (`\eqref{eq:epiinfode}`)
 * from age 0 up through the (ascending, strictly positive) `requiredAgesAsc`, returning their
 * values AT those ages.  Classic RK4; between consecutive required ages it takes `subSteps` steps
 * (so a value read at a required age is 4th-order accurate).  The autonomous `E`-ODE drives the
 * `logQ`-ODE.  Pure function — the caller recomputes it every logProb (never memoised).
 *
 * Returns null on an invalid trajectory (E leaving [0,1] beyond `E_TOL`, or a non-finite value),
 * so the density returns −∞.
 *
 * @param requiredAgesAsc  ascending, DISTINCT, strictly-positive ages at which E, logQ are read.
 */
export function integrateEpiinfEQ(
    lambda: Real, mu: Real, psi: Real, rho: Real, requiredAgesAsc: number[], subSteps?: number,
): { E: number[]; logQ: number[] } | null {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return null;
    if (!(mu >= 0) || !Number.isFinite(mu)) return null;
    if (!(psi >= 0) || !Number.isFinite(psi)) return null;
    if (!(rho >= 0) || !(rho <= 1) || !Number.isFinite(rho)) return null;
    const tot = lambda + mu + psi;
    const dE = (E: number) => mu - tot * E + lambda * E * E;
    const dL = (E: number) => 2 * lambda * E - tot;
    const sub = Math.max(1, subSteps ?? 100);

    let tau = 0;
    let E = 1 - rho;   // E(0) = 1 − ρ
    let L = 0;         // logQ(0) = 0
    const Eout: number[] = [];
    const Lout: number[] = [];
    const step = (h: number) => {
        // RK4 on the coupled (E, logQ) system; logQ's derivative depends on E only.
        const k1e = dE(E), k1l = dL(E);
        const k2e = dE(E + h / 2 * k1e), k2l = dL(E + h / 2 * k1e);
        const k3e = dE(E + h / 2 * k2e), k3l = dL(E + h / 2 * k2e);
        const k4e = dE(E + h * k3e), k4l = dL(E + h * k3e);
        E += h / 6 * (k1e + 2 * k2e + 2 * k3e + k4e);
        L += h / 6 * (k1l + 2 * k2l + 2 * k3l + k4l);
    };
    for (let i = 0; i < requiredAgesAsc.length; i++) {
        const target = requiredAgesAsc[i];
        if (!(target >= tau) || !Number.isFinite(target)) return null;
        const h = (target - tau) / sub;
        for (let k = 0; k < sub; k++) {
            step(h);
            if (!Number.isFinite(E) || !Number.isFinite(L)) return null;
            if (E < -E_TOL || E > 1 + E_TOL) return null;   // E is a probability
        }
        tau = target;
        Eout.push(E);
        Lout.push(L);
    }
    return { E: Eout, logQ: Lout };
}

// ---------------------------------------------------------------------------
// The assembled density (\eqref{eq:fbddensity} with the numerically-integrated E, logQ)
// ---------------------------------------------------------------------------

/**
 * The EpiInf reconstructed-tree log-density (`\secref{epiinf}`, v1 linear-BD limit): the serially-
 * sampled birth-death density `\eqref{eq:fbddensity}` assembled from the EpiInf master-equation
 * ODE integration (`integrateEpiinfEQ`) rather than the FBD closed form.  origin = root age (the
 * oldest internal node).  Returns −∞ on an invalid trajectory / degenerate tree.
 *
 * @param Re  effective reproduction number R_e = λ/δ.
 * @param delta  becoming-uninfectious rate δ = μ+ψ.
 * @param s  sampling proportion s = ψ/δ ∈ (0,1).
 */
export function epiinfLogDensity(
    Re: Real, delta: Real, s: Real, rho: Real,
    internalAgesAsc: number[], serialTipAges: number[], nExtant: number,
    conditionOnSampling: boolean, subSteps?: number,
): Real {
    if (!(Re > 0) || !Number.isFinite(Re)) return -Infinity;
    if (!(delta > 0) || !Number.isFinite(delta)) return -Infinity;
    if (!(s > 0) || !(s < 1)) return -Infinity;
    if (!(rho >= 0) || !(rho <= 1) || !Number.isFinite(rho)) return -Infinity;
    const { lambda, mu, psi } = lambdaMuPsiFromReDeltaS(Re, delta, s);
    if (!(psi > 0)) return -Infinity;   // a serial-sampling model needs ψ>0

    const nInternal = internalAgesAsc.length;
    const nSerial = serialTipAges.length;
    const N = nExtant + nSerial;
    if (nInternal < 1 || N < 2) return -Infinity;
    if (nInternal !== N - 1) return -Infinity;
    if (rho === 0 && nExtant > 0) return -Infinity;
    const rootAge = internalAgesAsc[nInternal - 1];
    if (!(rootAge > 0)) return -Infinity;

    // Collect the distinct ages at which E / logQ are needed (all branching ages incl. root, all
    // serial-tip ages, root for the survival conditioning), sorted ascending.
    const ageSet = new Set<number>();
    for (const t of internalAgesAsc) {
        if (!(t >= 0) || !Number.isFinite(t)) return -Infinity;
        if (t > 0) ageSet.add(t);
    }
    for (const y of serialTipAges) {
        // rho=0 ⇒ nExtant=0 and the most-recent tip is a ψ-sample at age 0 (`bdskyTreeStats`);
        // logQ(0)=0 so an age-0 serial tip contributes nothing to the propagator product.
        if (!(y >= 0) || !Number.isFinite(y)) return -Infinity;
        if (y > 0) ageSet.add(y);
    }
    ageSet.add(rootAge);
    const agesAsc = [...ageSet].sort((a, b) => a - b);
    const eq = integrateEpiinfEQ(lambda, mu, psi, rho, agesAsc, subSteps);
    if (eq === null) return -Infinity;
    const idxOf = new Map<number, number>();
    for (let i = 0; i < agesAsc.length; i++) idxOf.set(agesAsc[i], i);
    const logQat = (age: number) => age === 0 ? 0 : eq.logQ[idxOf.get(age)!];   // logQ(0)=0

    let lp = (nExtant > 0 ? nExtant * Util.log(rho) : 0)
        + (N - 1) * Util.log(lambda)
        + (nSerial > 0 ? nSerial * Util.log(psi) : 0);
    // Branching nodes: Σ log q(t_i), plus the extra origin factor q(t_root) (the "doubled root").
    for (const t of internalAgesAsc) lp += logQat(t);
    lp += logQat(rootAge);
    // Serial (dated) tips: − Σ log q(y_j).
    for (const y of serialTipAges) lp -= logQat(y);
    if (conditionOnSampling) {
        const oneMinusE = 1 - eq.E[idxOf.get(rootAge)!];
        if (!(oneMinusE > 0) || !Number.isFinite(oneMinusE)) return -Infinity;
        lp -= Util.log(oneMinusE);
    }
    if (!Number.isFinite(lp)) return -Infinity;
    return lp;
}

// ---------------------------------------------------------------------------
// Parameter Metropolis slides (the BDSKY/BDSIR kernels; DB inherits)
// ---------------------------------------------------------------------------

function readScalar(state: ChainState, slot: string): Real | undefined {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[])[0] : undefined;
}
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative (log-space) RW MH on a positive scalar slot (R_e or δ). */
class LogSlideOperator implements Move {
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(readonly name: string, private readonly slot: string, private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: `Multiplicative log-space random-walk Metropolis slide on the '${this.slot}' scalar.`,
            owner: 'epiinf', specRef: '\\secref{epiinf}',
        });
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const x = readScalar(state, this.slot) ?? this.fallback;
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

/** Logit-space RW MH on the sampling proportion s ∈ (0,1). */
class SamplingProportionSlideOperator implements Move {
    readonly name = 'epiinf.sSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    private logSigma: Real;
    private readonly targetRate = 0.44;
    constructor(private readonly fallback: Real, weight: Real, initialSigma: Real) {
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = {
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            tier: 'plugin', owner: 'epiinf',
            summary: 'Logit-space random-walk Metropolis slide on the sampling proportion s ∈ (0,1).',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'logit-space random-walk Metropolis',
            cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: true, specRef: '\\secref{epiinf}',
            modes: ['dated-time-tree'], chainTypes: ['single', 'replica', 'multi-family'], compat: [],
            whenToEnable: 'auto-enabled with its owning tree prior',
            fixes: 'resamples the sampling-proportion s parameter', defaultOn: true, defaultWeight: 1,
        };
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const s = readScalar(state, S_SLOT) ?? this.fallback;
        if (!(s > 0) || !(s < 1)) return { proposed: { history: state.history, extra: state.extra }, logHR: -Infinity };
        const y = Util.log(s / (1 - s));
        const sNew = 1 / (1 + Util.exp(-(y + Util.exp(this.logSigma) * stdNormal(rng))));
        const patched = new Map(state.extra);
        patched.set(S_SLOT, { kind: 'RealArray', value: [sNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(sNew * (1 - sNew)) - Util.log(s * (1 - s)) };
    }
    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

/** LogNormal(logMean, logSd) log-density at x>0. */
function logNormalLogPdf(x: Real, logMean: Real, logSd: Real): Real {
    if (!(x > 0)) return -Infinity;
    const lx = Util.log(x);
    return -Util.log(x) - Util.log(logSd) - 0.5 * Util.log(2 * Math.PI) - ((lx - logMean) * (lx - logMean)) / (2 * logSd * logSd);
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface EpiinfOpts {
    /** Present-day sampling fraction ρ ∈ [0,1] (default 0 — ongoing serial epidemic). */
    samplingFraction?: Real;
    /** Condition on sampling ≥1 lineage (default true). */
    conditionOnSampling?: boolean;
    /** RK4 sub-steps between consecutive tree-event ages (default 100). */
    subSteps?: number;
    /** LogNormal prior on R_e: log-mean (default log 2 ⇒ median 2, a growing epidemic). */
    rePriorLogMean?: Real;
    /** LogNormal prior on R_e: log-sd (default 0.5). */
    rePriorLogSd?: Real;
    /** Rate of the Exponential prior on δ (default 1). */
    deltaPriorRate?: Real;
    /** Rate of the Exponential prior on the root age (default 1). */
    rootAgePriorRate?: Real;
    initialRe?: Real; initialDelta?: Real; initialS?: Real;
    reWeight?: Real; deltaWeight?: Real; sWeight?: Real;
    initialSigma?: Real;
}

/** EpiInf with KNOWN (fixed) `R_e, δ, s` — the clean fixed-parameter target for the reduction /
 *  DB tests (mirrors `bdsirTermFixed`).  Includes the root-age prior. */
export function epiinfTermFixed(
    Re: Real, delta: Real, s: Real,
    opts: { samplingFraction?: Real; conditionOnSampling?: boolean; rootAgePriorRate?: Real; subSteps?: number } = {},
): LogTargetTerm {
    const rho = opts.samplingFraction ?? 0;
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    return {
        name: 'epiinfFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('epiinfFixed requires Mode 2 (tree.nodeTimes)');
            const { serialTipAges, internalAgesAsc, rootAge, nExtant } = bdskyTreeStats(state.history.tree, nodeTimes, rho);
            return epiinfLogDensity(Re, delta, s, rho, internalAgesAsc, serialTipAges, nExtant, cond, opts.subSteps)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The EpiInf (exact stochastic-epidemic, linear-BD-limit) tree-prior term (`\secref{epiinf}`). */
export function epiinfTerm(opts: EpiinfOpts = {}): LogTargetTerm {
    const rho = opts.samplingFraction ?? 0;
    const cond = opts.conditionOnSampling ?? true;
    const reLogMean = opts.rePriorLogMean ?? Util.log(2);
    const reLogSd = opts.rePriorLogSd ?? 0.5;
    const deltaRate = opts.deltaPriorRate ?? 1;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const initialRe = opts.initialRe ?? 2;
    const initialDelta = opts.initialDelta ?? 1;
    const initialS = opts.initialS ?? 0.5;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(rho >= 0) || !(rho <= 1)) throw new Error(`epiinfTerm: samplingFraction must be in [0,1], got ${rho}`);
    if (!(reLogSd > 0)) throw new Error(`epiinfTerm: rePriorLogSd must be positive, got ${reLogSd}`);
    if (!(deltaRate > 0) || !Number.isFinite(deltaRate)) throw new Error(`epiinfTerm: deltaPriorRate must be positive finite, got ${deltaRate}`);

    const operators: Operator[] = [
        new LogSlideOperator('epiinf.ReSlide', RE_SLOT, initialRe, opts.reWeight ?? 1, initialSigma),
        new LogSlideOperator('epiinf.deltaSlide', DELTA_SLOT, initialDelta, opts.deltaWeight ?? 1, initialSigma),
        new SamplingProportionSlideOperator(initialS, opts.sWeight ?? 1, initialSigma),
    ];

    return {
        name: 'epiinf',
        stateSchema: [
            { slotName: RE_SLOT, kind: 'RealArray' },
            { slotName: DELTA_SLOT, kind: 'RealArray' },
            { slotName: S_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const Re = readScalar(state, RE_SLOT);
            const delta = readScalar(state, DELTA_SLOT);
            const s = readScalar(state, S_SLOT);
            if (Re === undefined) throw new Error('epiinf: epiinf.Re slot absent');
            if (delta === undefined) throw new Error('epiinf: epiinf.delta slot absent');
            if (s === undefined) throw new Error('epiinf: epiinf.s slot absent');
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('epiinf requires Mode 2 (tree.nodeTimes)');
            if (!(Re > 0) || !Number.isFinite(Re)) return -Infinity;
            if (!(delta > 0) || !Number.isFinite(delta)) return -Infinity;
            if (!(s > 0) || !(s < 1)) return -Infinity;
            const { serialTipAges, internalAgesAsc, rootAge, nExtant } = bdskyTreeStats(state.history.tree, nodeTimes, rho);
            const density = epiinfLogDensity(Re, delta, s, rho, internalAgesAsc, serialTipAges, nExtant, cond, opts.subSteps);
            return density
                + logNormalLogPdf(Re, reLogMean, reLogSd)      // R_e ~ LogNormal
                + (Util.log(deltaRate) - deltaRate * delta)     // δ ~ Exp
                + 0                                              // s ~ Uniform(0,1)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators,
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            const Re = Util.exp(reLogMean + reLogSd * stdNormal(rng));
            let u = rng(); while (u <= 0) u = rng();
            const delta = -Util.log(u) / deltaRate;
            let s = rng(); while (s <= 0 || s >= 1) s = rng();
            return new Map<string, StateSlot>([
                [RE_SLOT, { kind: 'RealArray', value: [Re] }],
                [DELTA_SLOT, { kind: 'RealArray', value: [delta] }],
                [S_SLOT, { kind: 'RealArray', value: [s] }],
            ]);
        },
    };
}
