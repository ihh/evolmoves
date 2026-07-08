/**
 * F3 fossilised birth-death (FBD), serially-sampled increment (`\secref{fbd}`).
 *
 * A Mode-2 `LogTargetTerm` over the timed genealogy — the serially-sampled sibling of
 * the constant-rate birth-death (`ts/timetree/birth-death.ts`).  Alongside present-day
 * sampling with probability ρ, each lineage is sampled at Poisson rate ψ through time,
 * producing DATED tips (fossils, or serially-sampled pathogen genomes) at ages > 0 — the
 * forward-time counterpart of the serial coalescent's heterochronous tips
 * (`\secref{coalescent}`).  Each sample is TERMINAL (removal on sampling; no sampled
 * ancestors — the `r = 1` case; the `r < 1` sampled-ancestor generalisation of
 * Gavryushkina et al. 2014 is a later increment).
 *
 * Two functions of a lineage age carry the process (`\eqref{eq:fbdfunctions}`; Stadler
 * (2010), MacPherson et al. (2022)):
 *
 *   c1 = sqrt((λ−μ−ψ)² + 4λψ),   c2 = −(λ−μ−2λρ−ψ)/c1,
 *   E(τ) = [(λ+μ+ψ) + c1·(e^{−c1τ}(1−c2) − (1+c2)) / (e^{−c1τ}(1−c2) + (1+c2))] / (2λ),
 *   q(τ) = 4 e^{−c1τ} / (e^{−c1τ}(1−c2) + (1+c2))²,
 *
 * E(τ) the probability a lineage of age τ leaves no sampled descendant (E(0)=1−ρ), q the
 * branch propagator (q(0)=1).  At ψ=0, ρ=1 they reduce EXACTLY to the crBD p_0, p_1
 * (`\eqref{eq:bdfunctions}`) — a bit-checked reduction (FBD → crBD → Yule).
 *
 * The reconstructed-tree density (`\eqref{eq:fbddensity}`, origin = root):
 *
 *   log P = N0 log ρ + (N−1) log λ + Nψ log ψ
 *         + log q(t_root) + Σ_internal log q(t_i) − Σ_serialtips log q(y_j)
 *
 * with N0 extant tips (age 0), Nψ serial tips (age > 0), N = N0 + Nψ, and the root
 * carrying the doubled q(t_root) (as crBD carries 2·p_1).  Optional conditioning on
 * sampling ≥1 subtracts log(1 − E(t_root)).
 *
 * Parameters: the term reuses the crBD IDENTIFIABLE reparameterisation net diversification
 * `d = λ − μ` (`bd.diversification`, Exp prior, log-slide MH) and turnover `ε = μ/λ`
 * (`bd.turnover`, Uniform(0,1) prior, logit-slide MH) — so λ > μ (the fossil-calibration
 * regime) — PLUS the serial sampling rate `fbd.serialRate` (ψ, Exp prior, log-slide MH).
 * The declining/subcritical epidemic regime (R_e = λ/(μ+ψ) < 1) is the job of the
 * birth-death skyline (a later increment), whose (R_e, δ, s) reparameterisation removes the
 * λ > μ restriction.  ρ is fixed (default 1).  Serial tip ages are INPUT DATA
 * (`\secref{calibration}`), not sampled.
 *
 * Ownership: reads the SYSTEM-OWNED `tree.nodeTimes` slot; OWNS `bd.diversification`,
 * `bd.turnover`, `fbd.serialRate`.
 */
import { Tree, Node, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { rootAgeLogPrior } from './yule';
import { lambdaMuFromDiversificationTurnover } from './birth-death';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

const DIVERSIFICATION_SLOT = 'bd.diversification';   // d = λ − μ  (>0)
const TURNOVER_SLOT = 'bd.turnover';                 // ε = μ/λ    (∈ [0,1))
const SERIAL_RATE_SLOT = 'fbd.serialRate';           // ψ          (>0)

/** A tip at an age below this is treated as EXTANT (present-day, ρ-sampled); above it,
 *  SERIAL (ψ-sampled).  The Mode-2 seeder pins the most-recent tip to age 0 exactly. */
const EXTANT_AGE_TOL = 1e-9;

// ---------------------------------------------------------------------------
// The two FBD process functions (\eqref{eq:fbdfunctions})
// ---------------------------------------------------------------------------

/** The FBD helper constants `c1 = sqrt((λ−μ−ψ)²+4λψ)`, `c2 = −(λ−μ−2λρ−ψ)/c1`.  `c1 > 0`
 *  whenever `λψ > 0`; the ψ = 0 limit gives `c1 = |λ−μ|`. */
export function fbdC1C2(lambda: Real, mu: Real, psi: Real, rho: Real): { c1: Real; c2: Real } {
    const c1 = Math.sqrt((lambda - mu - psi) * (lambda - mu - psi) + 4 * lambda * psi);
    const c2 = -(lambda - mu - 2 * lambda * rho - psi) / c1;
    return { c1, c2 };
}

/** `E(τ)`: probability a lineage of age `τ` leaves no sampled descendant (`E(0)=1−ρ`).
 *  `\eqref{eq:fbdfunctions}`. */
export function fbdE(age: Real, lambda: Real, mu: Real, psi: Real, rho: Real): Real {
    const { c1, c2 } = fbdC1C2(lambda, mu, psi, rho);
    const e = Util.exp(-c1 * age);
    const num = e * (1 - c2) - (1 + c2);
    const den = e * (1 - c2) + (1 + c2);
    return ((lambda + mu + psi) + c1 * (num / den)) / (2 * lambda);
}

/** `log q(τ) = log 4 − c1 τ − 2 log D(τ)`, `D(τ) = e^{−c1τ}(1−c2)+(1+c2)`, the branch
 *  propagator in log-space (`q(0)=1`).  Returns −∞ on a non-positive `D` (out-of-range
 *  regime) or `c1 ≤ 0`. */
export function fbdLogQ(age: Real, lambda: Real, mu: Real, psi: Real, rho: Real): Real {
    const { c1, c2 } = fbdC1C2(lambda, mu, psi, rho);
    if (!(c1 > 0)) return -Infinity;
    const den = Util.exp(-c1 * age) * (1 - c2) + (1 + c2);
    if (!(den > 0) || !Number.isFinite(den)) return -Infinity;
    return Util.log(4) - c1 * age - 2 * Util.log(den);
}

// ---------------------------------------------------------------------------
// The assembled density (\eqref{eq:fbddensity})
// ---------------------------------------------------------------------------

/**
 * The origin-conditioned serially-sampled FBD reconstructed-tree log-density
 * (`\eqref{eq:fbddensity}`, WITHOUT the parameter / root-age hyperpriors).
 *
 * @param internalAgesAsc  the N-1 internal branching-node ages, ASCENDING (last = root).
 * @param serialTipAges    ages of the Nψ serially-sampled (dated, age>0) tips.
 * @param nExtant          number of extant tips (age 0, ρ-sampled).
 * @param lambda           birth rate λ (>0).
 * @param mu               death rate μ (≥0); the (d,ε) sampler enforces μ<λ.
 * @param psi              serial sampling rate ψ (≥0; ψ=0 recovers crBD).
 * @param rho              present-day sampling fraction ρ ∈ (0,1].
 * @param conditionOnSampling  additionally condition on sampling ≥1 lineage
 *   (subtract log(1 − E(t_root))); default true.
 */
export function fbdLogDensity(
    internalAgesAsc: number[], serialTipAges: number[], nExtant: number,
    lambda: Real, mu: Real, psi: Real, rho: Real, conditionOnSampling: boolean,
): Real {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;
    if (!(mu >= 0) || !Number.isFinite(mu)) return -Infinity;
    if (!(psi >= 0) || !Number.isFinite(psi)) return -Infinity;
    if (!(rho > 0) || !(rho <= 1) || !Number.isFinite(rho)) return -Infinity;
    const nInternal = internalAgesAsc.length;
    const nSerial = serialTipAges.length;
    const N = nExtant + nSerial;
    if (nInternal < 1 || N < 2) return -Infinity;
    // A binary reconstructed tree with N tips (origin = root) has N−1 branching nodes.
    if (nInternal !== N - 1) return -Infinity;
    const rootAge = internalAgesAsc[nInternal - 1];

    let lp = (nExtant > 0 ? nExtant * Util.log(rho) : 0)
        + (N - 1) * Util.log(lambda)
        + (nSerial > 0 ? nSerial * Util.log(psi) : 0);
    // Branching nodes: Σ log q(t_i), plus the extra origin q(t_root) (the "doubled root").
    for (const t of internalAgesAsc) {
        if (!(t >= 0) || !Number.isFinite(t)) return -Infinity;
        const lq = fbdLogQ(t, lambda, mu, psi, rho);
        if (lq === -Infinity) return -Infinity;
        lp += lq;
    }
    lp += fbdLogQ(rootAge, lambda, mu, psi, rho);
    // Serial (dated) tips: − Σ log q(y_j).
    for (const y of serialTipAges) {
        if (!(y > 0) || !Number.isFinite(y)) return -Infinity;
        const lq = fbdLogQ(y, lambda, mu, psi, rho);
        if (lq === -Infinity) return -Infinity;
        lp -= lq;
    }
    if (conditionOnSampling) {
        const oneMinusE = 1 - fbdE(rootAge, lambda, mu, psi, rho);
        if (!(oneMinusE > 0)) return -Infinity;
        lp -= Util.log(oneMinusE);
    }
    return lp;
}

/** Extract `(N, nExtant, serialTipAges, internal ages ascending, root age)` from the timed
 *  tree.  Tips (degree ≤ 1) split into EXTANT (age ≤ tol) and SERIAL (age > tol); the root
 *  is the oldest internal node.  Exported for the move / DB / reduction tests. */
export function fbdTreeStats(tree: Tree, nodeTimes: Map<Node, Real>): {
    N: number; nExtant: number; serialTipAges: number[]; internalAgesAsc: number[]; rootAge: Real;
} {
    const internalAges: number[] = [];
    const serialTipAges: number[] = [];
    let N = 0, nExtant = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`fbd: missing age for node ${n}`);
        if (degree(n, tree) <= 1) {                    // leaf (tip)
            N += 1;
            if (t <= EXTANT_AGE_TOL) nExtant += 1;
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
// The serial-rate Metropolis slide (\secref{fbd}: no closed-form conjugate under ψ>0)
// ---------------------------------------------------------------------------

function readScalar(state: ChainState, slot: string, fallback: Real): Real {
    const s = state.extra.get(slot);
    if (!s) return fallback;
    return (s.value as Real[])[0];
}

/** Standard normal from two uniforms (Box–Muller). */
function stdNormal(rng: RandomNumberGenerator): Real {
    const u1 = Math.max(rng(), 1e-300), u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

/** Multiplicative (log-space) random-walk MH on the positive serial sampling rate ψ
 *  (a clone of `birth-death.ts:DiversificationSlideOperator`).  Proposal `ψ' = ψ·exp(σZ)`;
 *  returns the multiplicative Hastings ratio `log(ψ'/ψ)`.  The runner adds the target-LL +
 *  prior deltas.  Adapts σ toward the 1-D RW optimum (0.44) during burn-in (Extension F). */
class SerialRateSlideOperator implements Move {
    readonly name = 'fbd.serialRateSlide';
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
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: 'Multiplicative log-space random-walk Metropolis slide on the FBD serial sampling rate ψ.',
            owner: 'fbd', specRef: '\\secref{fbd}',
        });
    }

    /** Adaptation state (the `logSigma` RW step) — serialized so it survives a checkpoint resume. */
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const psi = readScalar(state, SERIAL_RATE_SLOT, this.fallback);
        const psiNew = psi * Util.exp(Util.exp(this.logSigma) * stdNormal(rng));
        const patched = new Map(state.extra);
        patched.set(SERIAL_RATE_SLOT, { kind: 'RealArray', value: [psiNew] });
        return { proposed: { history: state.history, extra: patched }, logHR: Util.log(psiNew) - Util.log(psi) };
    }

    adapt(args: OperatorAdaptArgs): void {
        if (!args.isBurnIn) return;
        this.logSigma += (1 / Math.sqrt(args.iter + 1)) * (args.acceptanceRate - this.targetRate);
    }
}

// Re-implement the (d, ε) slides here to avoid exporting the crBD private classes; they are
// byte-identical to birth-death.ts (the crBD reparameterisation is shared, \secref{fbd}).

/** Multiplicative log-space RW MH on net diversification `d = λ − μ` (>0). */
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
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            summary: 'Multiplicative log-space random-walk Metropolis slide on net diversification d = λ − μ.',
            owner: 'fbd', specRef: '\\secref{fbd}',
        });
    }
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

/** Logit-space RW MH on turnover `ε = μ/λ` (∈ (0,1)). */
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
        this.weight = weight; this.logSigma = Util.log(initialSigma);
        this.descriptor = {
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            tier: 'plugin', owner: 'fbd',
            summary: 'Logit-space random-walk Metropolis slide on turnover ε = μ/λ ∈ (0,1).',
            samples: ['param'], preserves: [], kind: 'mh',
            policy: 'logit-space random-walk Metropolis',
            cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'moderate' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: true, specRef: '\\secref{fbd}',
            modes: ['dated-time-tree'], chainTypes: ['single', 'replica', 'multi-family'], compat: [],
            whenToEnable: 'auto-enabled with its owning tree prior',
            fixes: 'resamples the turnover ε parameter', defaultOn: true, defaultWeight: 1,
        };
    }
    serializeState(): { logSigma: number } { return { logSigma: this.logSigma }; }
    restoreState(state: unknown): void { this.logSigma = (state as { logSigma: number }).logSigma; }
    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const eps = readScalar(state, TURNOVER_SLOT, this.fallback);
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

export interface FbdOpts {
    /** Rate of the Exponential prior on net diversification `d = λ − μ` (default 1). */
    diversificationPriorRate?: Real;
    /** Rate of the Exponential prior on the serial sampling rate `ψ` (default 1). */
    serialRatePriorRate?: Real;
    /** Present-day sampling fraction ρ ∈ (0,1] (default 1). */
    samplingFraction?: Real;
    /** Condition on sampling ≥1 lineage (subtract log(1 − E(t_root))); default true. */
    conditionOnSampling?: boolean;
    /** Rate of the Exponential prior on the root age (sets the time scale; default 1). */
    rootAgePriorRate?: Real;
    /** Initial net diversification `d` (default 1). */
    initialDiversification?: Real;
    /** Initial turnover `ε = μ/λ` (default 0.5). */
    initialTurnover?: Real;
    /** Initial serial sampling rate `ψ` (default 0.5). */
    initialSerialRate?: Real;
    /** Move weight of the diversification slide (default 1). */
    diversificationWeight?: Real;
    /** Move weight of the turnover slide (default 1). */
    turnoverWeight?: Real;
    /** Move weight of the serial-rate slide (default 1). */
    serialRateWeight?: Real;
    /** Initial RW step σ for the slides (default 0.3; adapted during burn-in). */
    initialSigma?: Real;
}

/** FBD with KNOWN (fixed) `λ, μ, ψ` — the degenerate `fbdTerm` with no sampled parameters
 *  and no slides (the clean fixed-parameter target for the node-time move / DB / crBD- and
 *  Yule-reduction tests, mirroring `birthDeathTermFixed`).  Includes the root-age prior. */
export function fbdTermFixed(
    lambda: Real, mu: Real, psi: Real,
    opts: { samplingFraction?: Real; conditionOnSampling?: boolean; rootAgePriorRate?: Real } = {},
): LogTargetTerm {
    if (!(lambda > 0) || !Number.isFinite(lambda)) throw new Error(`fbdTermFixed: lambda must be positive finite, got ${lambda}`);
    if (!(mu >= 0) || !Number.isFinite(mu)) throw new Error(`fbdTermFixed: mu must be >= 0, got ${mu}`);
    if (!(psi >= 0) || !Number.isFinite(psi)) throw new Error(`fbdTermFixed: psi must be >= 0, got ${psi}`);
    const rho = opts.samplingFraction ?? 1;
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    return {
        name: 'fbdFixed',
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('fbdFixed requires Mode 2 (tree.nodeTimes)');
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = fbdTreeStats(state.history.tree, nodeTimes);
            return fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, rho, cond)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The serially-sampled fossilised birth-death tree-prior term (`\secref{fbd}`). */
export function fbdTerm(opts: FbdOpts = {}): LogTargetTerm {
    const dRate = opts.diversificationPriorRate ?? 1;
    const psiRate = opts.serialRatePriorRate ?? 1;
    const rho = opts.samplingFraction ?? 1;
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const initialD = opts.initialDiversification ?? 1;
    const initialEps = opts.initialTurnover ?? 0.5;
    const initialPsi = opts.initialSerialRate ?? 0.5;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(dRate > 0) || !Number.isFinite(dRate)) throw new Error(`fbdTerm: diversificationPriorRate must be positive finite, got ${dRate}`);
    if (!(psiRate > 0) || !Number.isFinite(psiRate)) throw new Error(`fbdTerm: serialRatePriorRate must be positive finite, got ${psiRate}`);
    if (!(rho > 0) || !(rho <= 1)) throw new Error(`fbdTerm: samplingFraction must be in (0,1], got ${rho}`);
    if (!(initialD > 0)) throw new Error(`fbdTerm: initialDiversification must be positive, got ${initialD}`);
    if (!(initialEps >= 0) || !(initialEps < 1)) throw new Error(`fbdTerm: initialTurnover must be in [0,1), got ${initialEps}`);
    if (!(initialPsi > 0)) throw new Error(`fbdTerm: initialSerialRate must be positive, got ${initialPsi}`);

    return {
        name: 'fbd',
        stateSchema: [
            { slotName: DIVERSIFICATION_SLOT, kind: 'RealArray' },
            { slotName: TURNOVER_SLOT, kind: 'RealArray' },
            { slotName: SERIAL_RATE_SLOT, kind: 'RealArray' },
        ],
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const dSlot = state.extra.get(DIVERSIFICATION_SLOT);
            const epsSlot = state.extra.get(TURNOVER_SLOT);
            const psiSlot = state.extra.get(SERIAL_RATE_SLOT);
            if (dSlot === undefined) throw new Error('fbd: bd.diversification slot absent');
            if (epsSlot === undefined) throw new Error('fbd: bd.turnover slot absent');
            if (psiSlot === undefined) throw new Error('fbd: fbd.serialRate slot absent');
            const d = (dSlot.value as number[])[0];
            const eps = (epsSlot.value as number[])[0];
            const psi = (psiSlot.value as number[])[0];
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('fbd requires Mode 2 (tree.nodeTimes)');
            if (!(d > 0) || !Number.isFinite(d)) return -Infinity;
            if (!(eps >= 0) || !(eps < 1)) return -Infinity;
            if (!(psi > 0) || !Number.isFinite(psi)) return -Infinity;
            const { lambda, mu } = lambdaMuFromDiversificationTurnover(d, eps);
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = fbdTreeStats(state.history.tree, nodeTimes);
            return fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, rho, cond)
                + (Util.log(dRate) - dRate * d)          // d ~ Exp(dRate)
                + 0                                       // ε ~ Uniform(0,1) ⇒ log density 0
                + (Util.log(psiRate) - psiRate * psi)     // ψ ~ Exp(psiRate)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [
            new DiversificationSlideOperator(initialD, opts.diversificationWeight ?? 1, initialSigma),
            new TurnoverSlideOperator(initialEps, opts.turnoverWeight ?? 1, initialSigma),
            new SerialRateSlideOperator(initialPsi, opts.serialRateWeight ?? 1, initialSigma),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            let u = rng(); while (u <= 0) u = rng();
            const d = -Util.log(u) / dRate;          // d ~ Exp(dRate)
            let eps = rng(); while (eps <= 0 || eps >= 1) eps = rng();   // ε ~ Uniform(0,1) open
            let up = rng(); while (up <= 0) up = rng();
            const psi = -Util.log(up) / psiRate;     // ψ ~ Exp(psiRate)
            return new Map<string, StateSlot>([
                [DIVERSIFICATION_SLOT, { kind: 'RealArray', value: [d] }],
                [TURNOVER_SLOT, { kind: 'RealArray', value: [eps] }],
                [SERIAL_RATE_SLOT, { kind: 'RealArray', value: [psi] }],
            ]);
        },
    };
}
