/**
 * P3a PhyDyn — the Volz ODE-structured single-population SIR coalescent tree prior
 * (`\secref{phydyn}`).
 *
 * The COALESCENT analog of BDSIR (`ts/timetree/bdsir.ts`): a deterministic SIR epidemic
 * generates an effective-population-size trajectory Ne(t), and the timed genealogy is scored
 * under the STANDARD heterochronous variable-Ne coalescent density (`\eqref{eq:growthcoaldensity}`,
 * the same master integral the parametric growth coalescent uses) with Ne PINNED to the SIR
 * solve rather than given a closed demographic form.
 *
 * Volz coalescent rate (Volz 2009; Volz 2012).  In a well-mixed population the pairwise
 * coalescence rate at forward time t is
 *
 *   λ_pair(t) = 2 f(t) / I(t)²,   f(t) = β S(t) I(t) / N   (incidence),  I(t) = prevalence,
 *
 * (each transmission with two sampled lineages in the I pool coalesces them with probability
 * 2/I², and there are f transmissions per unit time).  Equating to the Kingman pairwise rate
 * 1/Ne(t) gives the effective size (`\eqref{eq:phydynne}`)
 *
 *   Ne(t) = I(t)² / (2 f(t)) = N·I(t) / (2 β S(t)).
 *
 * The SIR ODEs are those of BDSIR (`\eqref{eq:bdsirode}`) with ONE key difference (locked by
 * the model author): because PhyDyn is COALESCENT-based, sampling is a tip process that does
 * NOT remove a lineage from the infected pool, so the removal rate is the PURE recovery rate γ
 * (the R-compartment flux) — there is NO ψ sampling-removal term and NO sampling-proportion s.
 * (BDSIR instead uses δ = μ + ψ because in a birth-death process sampling removes lineages.)
 *
 *   β = R0·γ,   dS/dt = −β S I / N,   dI/dt = β S I / N − γ I,   S(0) = N − I0, I(0) = I0=1,
 *
 * ORIGIN ABOVE THE ROOT (locked by the model author).  Unlike the parametric growth coalescent
 * (`ts/timetree/growth-coalescent.ts`), which is PRESENT-anchored with NO origin, PhyDyn carries
 * a sampled `phydyn.origin` = the epidemic start time, strictly ABOVE the tree root
 * (rootAge < origin).  The SIR is solved FORWARD from the origin (t_fwd=0 ⇒ I=I0, S=N−I0) to the
 * present (t_fwd=origin ⇒ the most-recent tip, age 0).  The coalescent lives in AGE coordinates
 * (age = time back from the most-recent tip), so Ne is read with the forward↔backward flip
 * t_fwd = origin − age (the BDSIR flip — but here it is REQUIRED, not a category error, because
 * the model is EXPLICITLY origin-anchored, unlike the growth coalescent).  This is the natural
 * home for the pre-MRCA epidemic tail (the epidemic almost always started before the sample MRCA).
 *
 * Reductions (the correctness backbone, `\eqref{eq:phydynreductions}`):
 *   R1 (frozen S ≡ N, e.g. I0→0 or N→∞):  I(t_fwd)=I0 e^{(β−γ)t_fwd} ⇒
 *       Ne(age) = Ne0 e^{−g·age} with g = β−γ = γ(R0−1) and Ne0 = I0 e^{(β−γ)·origin}/(2β)
 *       — the exponential-growth coalescent (`\eqref{eq:growthcoalexp}`).  Ne0 MUST be read from
 *       the frozen trajectory at t_fwd=origin, NOT hardcoded as I0/(2β) (anchoring landmine).
 *   R2 (R0=1 ⇒ g=0 in the R1 regime):  Ne constant ⇒ the constant-Ne serial coalescent.
 *
 * Free parameters: (R0, γ, origin, N).  R0 ~ LogNormal (median >1), γ ~ Exp, origin ~ Exp above
 * the root.  N is FIXED by default (weakly identified — the R0/N confound, exactly like BDSIR),
 * sampled only opt-in with an informative prior.  I0=1 fixed.
 *
 * Design + math workflow-verified; the adversarial pass fixed: the anchoring (origin above root,
 * the forward↔backward flip), the I≥k time-local modeling guard (the tiny-epidemic root
 * pathology, not just I>0), the Ne0-computed-not-hardcoded R1 discipline, and the shared
 * A-accumulator interpolation (route-A grid-difference vs route-B independent quadrature must
 * share the interpolation order).
 */
import { Tree, Node, degree, GetTreeNodes } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, Operator, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState } from '../tree-state';
import { coalescentIntervalList, CoalescentInterval } from './coalescent';
import { rootAgeLogPrior } from './yule';
import { stdNormal } from './birth-death';
import { Real, RandomNumberGenerator , Util } from '../mathutil';

const R0_SLOT = 'phydyn.R0';         // basic reproduction number R_0 (>0)
const GAMMA_SLOT = 'phydyn.gamma';   // recovery/removal rate γ (>0) — PURE recovery (no ψ)
const ORIGIN_SLOT = 'phydyn.origin'; // epidemic start time above the root (>rootAge)
const NPOP_SLOT = 'phydyn.N';        // total population N (>0), sampled only when sampleN

const EPS_S = 1e-12;                 // strict susceptible floor (relative to N)

// ---------------------------------------------------------------------------
// The deterministic SIR RK4 solve + the coalescent-hazard accumulator
// ---------------------------------------------------------------------------

/** The RK4 SIR trajectory on a uniform forward-time grid `[0, origin]` (`\eqref{eq:bdsirode}`
 *  with δ→γ), augmented with the coalescent-hazard accumulator
 *
 *    A(t_fwd) = ∫_0^{t_fwd} dt/Ne(t) = ∫_0^{t_fwd} 2βS/(N·I) dt,
 *
 *  the forward-time cumulative of the pairwise coalescence rate (`\eqref{eq:phydynne}`).  Pure
 *  function, recomputed every call, NEVER memoised (a stale trajectory would break detailed
 *  balance under R0/γ/origin/N moves).  Returns null on any invalid trajectory (S∉[0,N], I<0,
 *  I≤EPS·N so 1/I would blow up, or non-finite). */
export function sirTrajectory(
    R0: Real, gamma: Real, N: Real, I0: Real, origin: Real, subSteps: number,
): { SGrid: number[]; IGrid: number[]; AGrid: number[]; h: number; M: number } | null {
    if (!(R0 > 0) || !(gamma > 0) || !(N > 0) || !(I0 >= 0) || !(N - I0 > 0) || !(origin > 0)) return null;
    const beta = R0 * gamma;
    if (!Number.isFinite(beta)) return null;
    const M = Math.max(2, Math.floor(subSteps));
    const h = origin / M;
    const SGrid = new Array<number>(M + 1), IGrid = new Array<number>(M + 1), AGrid = new Array<number>(M + 1);
    let S = N - I0, I = I0, A = 0;
    SGrid[0] = S; IGrid[0] = I; AGrid[0] = 0;
    const dS = (s: number, i: number) => -beta * s * i / N;
    const dI = (s: number, i: number) => beta * s * i / N - gamma * i;
    // dA/dt = 2βS/(N·I) = 1/Ne(t); guarded so the RK4 stages never divide by a non-positive I.
    const dA = (s: number, i: number) => (i > EPS_S * N ? 2 * beta * s / (N * i) : NaN);
    for (let k = 0; k < M; k++) {
        const k1s = dS(S, I), k1i = dI(S, I), k1a = dA(S, I);
        const s2 = S + h / 2 * k1s, i2 = I + h / 2 * k1i;
        const k2s = dS(s2, i2), k2i = dI(s2, i2), k2a = dA(s2, i2);
        const s3 = S + h / 2 * k2s, i3 = I + h / 2 * k2i;
        const k3s = dS(s3, i3), k3i = dI(s3, i3), k3a = dA(s3, i3);
        const s4 = S + h * k3s, i4 = I + h * k3i;
        const k4s = dS(s4, i4), k4i = dI(s4, i4), k4a = dA(s4, i4);
        S += h / 6 * (k1s + 2 * k2s + 2 * k3s + k4s);
        I += h / 6 * (k1i + 2 * k2i + 2 * k3i + k4i);
        A += h / 6 * (k1a + 2 * k2a + 2 * k3a + k4a);
        if (!(S >= 0) || !(S <= N) || !(I > EPS_S * N) || !Number.isFinite(S) || !Number.isFinite(I) || !Number.isFinite(A)) return null;
        SGrid[k + 1] = S; IGrid[k + 1] = I; AGrid[k + 1] = A;
    }
    return { SGrid, IGrid, AGrid, h, M };
}

/** Linear interpolation of a grid value at forward time `f = t_fwd ∈ [0, origin]` (the SAME
 *  interpolation route A and route B must both use, so the interval integral and any Ne readout
 *  agree to the interpolation order). */
function interpGrid(grid: number[], f: number, h: number, M: number): number {
    const x = f / h;
    let kk = Math.floor(x);
    if (kk >= M) return grid[M];
    if (kk < 0) return grid[0];
    const frac = x - kk;
    return grid[kk] * (1 - frac) + grid[kk + 1] * frac;
}

/** The effective population size at AGE (time back from the most-recent tip) under the SIR solve:
 *  `Ne(age) = N·I(origin−age)/(2β·S(origin−age))` (`\eqref{eq:phydynne}`).  Reads the trajectory
 *  with the forward↔backward flip t_fwd = origin − age.  Exported for spot checks / rendering. */
export function phydynNeAt(
    traj: { SGrid: number[]; IGrid: number[]; h: number; M: number }, R0: Real, gamma: Real, N: Real, origin: Real, age: Real,
): number {
    const beta = R0 * gamma;
    const f = origin - age;
    const S = interpGrid(traj.SGrid, f, traj.h, traj.M);
    const I = interpGrid(traj.IGrid, f, traj.h, traj.M);
    return N * I / (2 * beta * S);
}

/**
 * The PhyDyn SIR coalescent log-density (`\eqref{eq:growthcoaldensity}` with Ne pinned by
 * `\eqref{eq:phydynne}`), WITHOUT the parameter hyperpriors:
 *
 *   log P = − Σ_i C(k_i,2)·∫_{a_i}^{b_i} dage/Ne(age)  −  Σ_j log Ne(age_j),
 *
 * over the merged serial intervals `i` (from {@link coalescentIntervalList}) and the N−1 internal
 * coalescence ages `j`.  The interval integral is the accumulator difference (route A):
 * ∫_a^b dage/Ne = A(origin−a) − A(origin−b) (dage = −dt_fwd, older age = smaller t_fwd).  Returns
 * −∞ on an invalid SIR trajectory OR when the epidemic is incompatible with the sample (I(age) < k
 * at any interval, the tiny-epidemic modeling guard — more sampled lineages than infecteds is not
 * representable by the Volz rate).  `origin` MUST exceed the oldest interval's age (rootAge).
 */
export function phydynLogDensity(
    R0: Real, gamma: Real, N: Real, I0: Real, origin: Real,
    intervals: CoalescentInterval[], internalAgesAsc: number[], nLeaves: number, subSteps: number,
): Real {
    if (!(origin > 0) || !Number.isFinite(origin)) return -Infinity;
    // origin must sit strictly above the oldest coalescence (the root) — else t_fwd<0 near the root.
    const rootAge = internalAgesAsc.length ? internalAgesAsc[internalAgesAsc.length - 1] : 0;
    if (!(origin > rootAge)) return -Infinity;
    const traj = sirTrajectory(R0, gamma, N, I0, origin, subSteps);
    if (traj === null) return -Infinity;
    const { SGrid, IGrid, AGrid, h, M } = traj;
    const beta = R0 * gamma;

    let lp = 0;
    // Interval integrals via the accumulator difference (route A), with the time-local I≥k guard.
    for (const iv of intervals) {
        const cChoose2 = iv.k * (iv.k - 1) / 2;
        if (cChoose2 === 0) continue;                       // k<2: no pairwise hazard
        // Modeling guard: over [a,b] the prevalence must support k sampled lineages.  Check at the
        // OLDER edge b (smallest I on a growing epidemic ⇒ tightest bound); reject the whole
        // incompatible-origin region (correct) instead of assigning it spurious high density.
        const Iold = interpGrid(IGrid, origin - iv.b, h, M);
        if (!(Iold >= iv.k)) return -Infinity;
        const Anew = interpGrid(AGrid, origin - iv.a, h, M);   // A at younger edge a (larger t_fwd)
        const Aold = interpGrid(AGrid, origin - iv.b, h, M);   // A at older   edge b (smaller t_fwd)
        const integral = Anew - Aold;                          // ∫_a^b dage/Ne(age) ≥ 0
        if (!(integral >= 0) || !Number.isFinite(integral)) return -Infinity;
        lp -= cChoose2 * integral;
    }
    // Per-coalescence factor − Σ_j log Ne(age_j), Ne(age)=N·I(origin−age)/(2β·S(origin−age)).
    for (const age of internalAgesAsc) {
        const f = origin - age;
        const S = interpGrid(SGrid, f, h, M);
        const I = interpGrid(IGrid, f, h, M);
        if (!(S > 0) || !(I > 0)) return -Infinity;
        const NeAge = N * I / (2 * beta * S);
        if (!(NeAge > 0) || !Number.isFinite(NeAge)) return -Infinity;
        lp -= Util.log(NeAge);
    }
    if (!Number.isFinite(lp)) return -Infinity;
    return lp;
}

/** Extract `(N leaves, internal ages ascending, merged intervals, root age)` from the timed tree.
 *  Thin wrapper over {@link coalescentIntervalList} that also reports the root (oldest coalescence)
 *  age — the lower bound the sampled origin must exceed. */
export function phydynTreeStats(tree: Tree, nodeTimes: Map<Node, Real>): {
    N: number; internalAgesAsc: number[]; intervals: CoalescentInterval[]; rootAge: number;
} {
    const { N, internalAgesAsc, intervals } = coalescentIntervalList(tree, nodeTimes);
    const rootAge = internalAgesAsc.length ? internalAgesAsc[internalAgesAsc.length - 1] : 0;
    return { N, internalAgesAsc, intervals, rootAge };
}

// ---------------------------------------------------------------------------
// Parameter Metropolis slides + priors
// ---------------------------------------------------------------------------

function readScalar(state: ChainState, slot: string): Real | undefined {
    const s = state.extra.get(slot);
    return s ? (s.value as Real[])[0] : undefined;
}

/** Multiplicative (log-space) RW MH on a positive scalar slot (R_0, γ, origin, or N).  Proposal
 *  `x' = x·exp(σZ)`; Jacobian Hastings ratio `log(x'/x)` (the runner adds the target Δ). */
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
            name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name,
            summary: `Multiplicative log-space random-walk Metropolis slide on the '${slot}' scalar.`,
            owner: 'phydyn', specRef: '\\secref{phydyn}',
        });
    }
    /** Explicit adaptation state (the `logSigma` step size) — checkpoint-serializable, not buried in a closure. */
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

/** LogNormal(logMean, logSd) log-density at x>0. */
function logNormalLogPdf(x: Real, logMean: Real, logSd: Real): Real {
    if (!(x > 0)) return -Infinity;
    const lx = Util.log(x);
    return -Util.log(x) - Util.log(logSd) - 0.5 * Util.log(2 * Math.PI) - ((lx - logMean) * (lx - logMean)) / (2 * logSd * logSd);
}

// ---------------------------------------------------------------------------
// The terms
// ---------------------------------------------------------------------------

export interface PhydynOpts {
    /** RK4 sub-steps for the SIR solve (default max(400, 200·L-effective); see `subStepsFor`). */
    subSteps?: number;
    /** Total population N.  FIXED at this value unless `sampleN` (default 1000). */
    populationSize?: Real;
    /** Sample N (opt-in — weakly identified; needs an informative prior).  Default false. */
    sampleN?: boolean;
    /** LogNormal prior on R_0: log-mean (default log 2 ⇒ median 2, a growing epidemic). */
    r0PriorLogMean?: Real;
    /** LogNormal prior on R_0: log-sd (default 0.5). */
    r0PriorLogSd?: Real;
    /** Rate of the Exponential prior on γ (default 1). */
    gammaPriorRate?: Real;
    /** Rate of the Exponential prior on the origin above the root (default 1). */
    originPriorRate?: Real;
    /** LogNormal prior on N when sampled: log-mean (default log populationSize). */
    nPriorLogMean?: Real;
    /** LogNormal prior on N when sampled: log-sd (default 1). */
    nPriorLogSd?: Real;
    initialR0?: Real; initialGamma?: Real; initialOrigin?: Real;
    r0Weight?: Real; gammaWeight?: Real; originWeight?: Real; nWeight?: Real;
    initialSigma?: Real;
}

/** Default RK4 sub-step count.  Resolution must track the DYNAMIC RANGE of the trajectory (how
 *  many e-foldings I(t) traverses over [0,origin]), NOT the node count — the `1/I` integrand
 *  concentrates near the origin where I is small.  We scale with origin·β (≈ e-foldings) with a
 *  generous floor, mirroring BDSIR's `max(200, 20·L)` but keyed on the trajectory not intervals. */
export function subStepsFor(R0: Real, gamma: Real, origin: Real): number {
    const efoldings = Math.abs((R0 - 1) * gamma * origin);   // |β−γ|·origin = |g|·origin
    return Math.max(400, Math.ceil(200 * Math.max(1, efoldings)));
}

/** PhyDyn with KNOWN (fixed) `R_0, γ, N, origin` — the clean fixed-parameter target for the
 *  reduction / DB tests.  `I0` is exposed (default 1) so the frozen-S (I0→0) exact reduction to
 *  the exponential-growth coalescent can be checked, and `subSteps` is exposed for convergence
 *  tests.  The origin is FIXED here (not read from the tree), so the tree's root age must sit
 *  below it. */
export function phydynTermFixed(
    R0: Real, gamma: Real, N: Real, origin: Real,
    opts: { originPriorRate?: Real; subSteps?: number; I0?: Real } = {},
): LogTargetTerm {
    const originRate = opts.originPriorRate ?? 1;
    const I0 = opts.I0 ?? 1;
    return {
        name: 'phydynFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('phydynFixed requires Mode 2 (tree.nodeTimes)');
            const { N: nLeaves, internalAgesAsc, intervals } = phydynTreeStats(state.history.tree, nodeTimes);
            const sub = opts.subSteps ?? subStepsFor(R0, gamma, origin);
            return phydynLogDensity(R0, gamma, N, I0, origin, intervals, internalAgesAsc, nLeaves, sub)
                + rootAgeLogPrior(origin, originRate);
        },
        operators: [],
        sampleInitial: (): Map<string, StateSlot> => new Map<string, StateSlot>(),
    };
}

/** The PhyDyn SIR-coalescent tree-prior term (`\secref{phydyn}`). */
export function phydynTerm(opts: PhydynOpts = {}): LogTargetTerm {
    const fixedN = opts.populationSize ?? 1000;
    const sampleN = opts.sampleN ?? false;
    const r0LogMean = opts.r0PriorLogMean ?? Util.log(2);
    const r0LogSd = opts.r0PriorLogSd ?? 0.5;
    const gammaRate = opts.gammaPriorRate ?? 1;
    const originRate = opts.originPriorRate ?? 1;
    const nLogMean = opts.nPriorLogMean ?? Util.log(fixedN);
    const nLogSd = opts.nPriorLogSd ?? 1;
    const initialR0 = opts.initialR0 ?? 2;
    const initialGamma = opts.initialGamma ?? 1;
    const initialOrigin = opts.initialOrigin ?? 1;
    const initialSigma = opts.initialSigma ?? 0.3;
    if (!(fixedN > 0)) throw new Error(`phydynTerm: populationSize must be positive, got ${fixedN}`);
    if (!(r0LogSd > 0)) throw new Error(`phydynTerm: r0PriorLogSd must be positive, got ${r0LogSd}`);
    if (!(gammaRate > 0) || !Number.isFinite(gammaRate)) throw new Error(`phydynTerm: gammaPriorRate must be positive finite, got ${gammaRate}`);
    if (!(originRate > 0) || !Number.isFinite(originRate)) throw new Error(`phydynTerm: originPriorRate must be positive finite, got ${originRate}`);

    const schema: { slotName: string; kind: 'RealArray' }[] = [
        { slotName: R0_SLOT, kind: 'RealArray' },
        { slotName: GAMMA_SLOT, kind: 'RealArray' },
        { slotName: ORIGIN_SLOT, kind: 'RealArray' },
    ];
    if (sampleN) schema.push({ slotName: NPOP_SLOT, kind: 'RealArray' });

    const operators: Operator[] = [
        new LogSlideOperator('phydyn.R0Slide', R0_SLOT, initialR0, opts.r0Weight ?? 1, initialSigma),
        new LogSlideOperator('phydyn.gammaSlide', GAMMA_SLOT, initialGamma, opts.gammaWeight ?? 1, initialSigma),
        new LogSlideOperator('phydyn.originSlide', ORIGIN_SLOT, initialOrigin, opts.originWeight ?? 1, initialSigma),
    ];
    if (sampleN) operators.push(new LogSlideOperator('phydyn.NSlide', NPOP_SLOT, fixedN, opts.nWeight ?? 1, initialSigma));

    return {
        name: 'phydyn',
        stateSchema: schema,
        requiredConstraints: {},
        providesTimeCalibration: true,
        ownsTreePrior: true,
        logProb: (state: ChainState): Real => {
            const R0 = readScalar(state, R0_SLOT);
            const gamma = readScalar(state, GAMMA_SLOT);
            const origin = readScalar(state, ORIGIN_SLOT);
            if (R0 === undefined) throw new Error('phydyn: phydyn.R0 slot absent');
            if (gamma === undefined) throw new Error('phydyn: phydyn.gamma slot absent');
            if (origin === undefined) throw new Error('phydyn: phydyn.origin slot absent');
            const N = sampleN ? readScalar(state, NPOP_SLOT) : fixedN;
            if (N === undefined) throw new Error('phydyn: phydyn.N slot absent');
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('phydyn requires Mode 2 (tree.nodeTimes)');
            if (!(R0 > 0) || !Number.isFinite(R0)) return -Infinity;
            if (!(gamma > 0) || !Number.isFinite(gamma)) return -Infinity;
            if (!(origin > 0) || !Number.isFinite(origin)) return -Infinity;
            if (!(N > 0) || !Number.isFinite(N)) return -Infinity;
            const { N: nLeaves, internalAgesAsc, intervals } = phydynTreeStats(state.history.tree, nodeTimes);
            if (!(N > nLeaves)) return -Infinity;   // population must exceed the number of sampled infecteds
            const sub = opts.subSteps ?? subStepsFor(R0, gamma, origin);
            const density = phydynLogDensity(R0, gamma, N, 1, origin, intervals, internalAgesAsc, nLeaves, sub);
            return density
                + logNormalLogPdf(R0, r0LogMean, r0LogSd)                     // R_0 ~ LogNormal
                + (Util.log(gammaRate) - gammaRate * gamma)                   // γ ~ Exp
                + rootAgeLogPrior(origin, originRate)                         // origin ~ Exp (>0)
                + (sampleN ? logNormalLogPdf(N, nLogMean, nLogSd) : 0);       // N ~ LogNormal (only if sampled)
        },
        operators,
        sampleInitial: (rng: RandomNumberGenerator, partial: ChainState): Map<string, StateSlot> => {
            // Seed R_0 above 1 (a GROWING epidemic): the tree density is −∞ for a non-growing
            // epidemic (I(t) starting from I0=1 never reaches #leaves), so R_0>1 is a support
            // constraint given multi-tip data, not a bias — R0Slide explores from here.
            const R0 = Math.max(1.5, Util.exp(r0LogMean + r0LogSd * stdNormal(rng)));
            let u = rng(); while (u <= 0) u = rng();
            const gamma = -Util.log(u) / gammaRate;
            let v = rng(); while (v <= 0) v = rng();
            const N0 = sampleN ? Util.exp(nLogMean + nLogSd * stdNormal(rng)) : fixedN;
            // The origin MUST sit strictly above the root AND be large enough that the SIR
            // prevalence supports the sampled lineages (I(origin) ≥ #leaves) — else the density is
            // −∞ and every move's target ratio is NaN.  Seed it valid-BY-CONSTRUCTION from the tree
            // carried in `partial`: a rootAge + frozen-S growth-time floor, an Exp(originRate) jitter
            // on top, then a geometric bump until phydynLogDensity is finite.  (The isolated
            // phydynTermFixed DB/reduction tests set the origin by hand and never hit this path.)
            let origin = -Util.log(v) / originRate;   // fallback (no Mode-2 tree in partial)
            const nodeTimes = nodeTimesFromState(partial.extra);
            if (nodeTimes) {
                const { N: nLeaves, internalAgesAsc, intervals } = phydynTreeStats(partial.history.tree, nodeTimes);
                const rootAge = internalAgesAsc.length ? internalAgesAsc[internalAgesAsc.length - 1] : 0;
                const g = gamma * (R0 - 1);                                  // frozen-S growth rate β−γ
                const growthFloor = g > 1e-9 ? Util.log(Math.max(2, nLeaves)) / g : Math.max(rootAge, 1) * 4;
                origin = Math.max(rootAge * 1.5, growthFloor) + (-Util.log(v) / originRate) + 1e-6;
                for (let tries = 0; tries < 60 && !Number.isFinite(
                        phydynLogDensity(R0, gamma, N0, 1, origin, intervals, internalAgesAsc, nLeaves,
                            opts.subSteps ?? subStepsFor(R0, gamma, origin))); tries++) {
                    origin = Math.max(origin * 1.5, rootAge + origin);       // grow until the density is finite
                }
            }
            const m = new Map<string, StateSlot>([
                [R0_SLOT, { kind: 'RealArray', value: [R0] }],
                [GAMMA_SLOT, { kind: 'RealArray', value: [gamma] }],
                [ORIGIN_SLOT, { kind: 'RealArray', value: [origin] }],
            ]);
            if (sampleN) m.set(NPOP_SLOT, { kind: 'RealArray', value: [N0] });
            return m;
        },
    };
}
