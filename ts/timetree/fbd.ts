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
import { Tree, Node, degree, GetTreeNodes, BranchKey, makeBranchKey, parseBranch, getDirectedTopology } from '../tree';
import { ChainState, StateSlot, LogTargetTerm, OperatorAdaptArgs, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { nodeTimesFromState, rootFromState, deriveBranchLengths, isTimeTreeMode } from '../tree-state';
import { History } from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { rootAgeLogPrior } from './yule';
import { lambdaMuFromDiversificationTurnover } from './birth-death';
import { Real, RandomNumberGenerator, Util } from '../mathutil';

const DIVERSIFICATION_SLOT = 'bd.diversification';   // d = λ − μ  (>0)
const TURNOVER_SLOT = 'bd.turnover';                 // ε = μ/λ    (∈ [0,1))
const SERIAL_RATE_SLOT = 'fbd.serialRate';           // ψ          (>0)
/** Sampled-ancestor node ids (degree-2 serial samples that were NOT removed on sampling;
 *  the `\secref{fbdsa}` r<1 generalisation).  IntegerArray of Node ids; absent/empty ⇒ the
 *  removal FBD (`\secref{fbd}`). */
const SAMPLED_ANCESTOR_SLOT = 'fbd.sampledAncestors';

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

/**
 * The sampled-ancestor FBD reconstructed-tree log-density (`\eqref{eq:fbdsadensity}`,
 * Gavryushkina et al. 2014), the removal-probability `r < 1` generalisation of
 * `fbdLogDensity`.  Serial samples split into terminal fossils (degree-1 tips) with ages
 * `serialTipAges` and SAMPLED ANCESTORS (degree-2 nodes) with ages `sampledAncestorAges`.
 *
 * Relative to `\eqref{eq:fbddensity}`:
 *   - a terminal fossil at age z contributes `log(ψ(r + (1−r)E(z))) − log q(z)`
 *     (removal `ψr` OR non-removal-then-no-sampled-descendant `ψ(1−r)E(z)`);
 *   - a sampled ancestor at age a contributes `log(ψ(1−r))` — its propagator telescopes to 1
 *     (one incident edge above, one below).
 * At `r = 1` the fossil term is `log ψ` (matching `fbdLogDensity`) and the SA term is
 * `log 0 = −∞`, so any sampled ancestor is forbidden and — with `sampledAncestorAges = []` —
 * the density equals `fbdLogDensity` to machine precision (the load-bearing reduction).
 *
 * @param internalAgesAsc  the `N−1` branching-node ages ASCENDING (last = root); SAs excluded.
 * @param serialTipAges    ages of the degree-1 terminal fossils (age>0).
 * @param sampledAncestorAges  ages of the degree-2 sampled ancestors (age>0).
 * @param nExtant          number of extant tips (age 0, ρ-sampled).
 * @param removalProb      r ∈ [0,1]; r=1 recovers the removal FBD (`fbdLogDensity`).
 */
export function fbdLogDensitySA(
    internalAgesAsc: number[], serialTipAges: number[], sampledAncestorAges: number[],
    nExtant: number, lambda: Real, mu: Real, psi: Real, rho: Real, removalProb: Real,
    conditionOnSampling: boolean,
): Real {
    if (!(lambda > 0) || !Number.isFinite(lambda)) return -Infinity;
    if (!(mu >= 0) || !Number.isFinite(mu)) return -Infinity;
    if (!(psi >= 0) || !Number.isFinite(psi)) return -Infinity;
    if (!(rho > 0) || !(rho <= 1) || !Number.isFinite(rho)) return -Infinity;
    if (!(removalProb >= 0) || !(removalProb <= 1) || !Number.isFinite(removalProb)) return -Infinity;
    const nInternal = internalAgesAsc.length;
    const nSerial = serialTipAges.length;
    const nSA = sampledAncestorAges.length;
    const N = nExtant + nSerial;                     // TIPS only (SAs are not tips)
    if (nInternal < 1 || N < 2) return -Infinity;
    // A binary reconstructed tree with N tips (origin = root) has N−1 branching nodes;
    // sampled ancestors are degree-2 and do NOT add branching nodes.
    if (nInternal !== N - 1) return -Infinity;
    const rootAge = internalAgesAsc[nInternal - 1];

    let lp = (nExtant > 0 ? nExtant * Util.log(rho) : 0)
        + (N - 1) * Util.log(lambda);
    // Branching nodes: Σ log q(t_i), plus the extra origin q(t_root) (the "doubled root").
    for (const t of internalAgesAsc) {
        if (!(t >= 0) || !Number.isFinite(t)) return -Infinity;
        const lq = fbdLogQ(t, lambda, mu, psi, rho);
        if (lq === -Infinity) return -Infinity;
        lp += lq;
    }
    lp += fbdLogQ(rootAge, lambda, mu, psi, rho);
    // Terminal fossils: log(ψ (r + (1−r)E(z))) − log q(z).
    for (const z of serialTipAges) {
        if (!(z > 0) || !Number.isFinite(z)) return -Infinity;
        const lq = fbdLogQ(z, lambda, mu, psi, rho);
        if (lq === -Infinity) return -Infinity;
        const weight = psi * (removalProb + (1 - removalProb) * fbdE(z, lambda, mu, psi, rho));
        if (!(weight > 0)) return -Infinity;
        lp += Util.log(weight) - lq;
    }
    // Sampled ancestors: log(ψ (1−r)) each (propagator telescopes to 1).
    if (nSA > 0) {
        const saWeight = psi * (1 - removalProb);
        if (!(saWeight > 0)) return -Infinity;        // r=1 ⇒ no sampled ancestors
        for (const a of sampledAncestorAges) {
            if (!(a > 0) || !Number.isFinite(a)) return -Infinity;
            lp += Util.log(saWeight);
        }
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

/** Sampled-ancestor generalisation of `fbdTreeStats` (`\secref{fbdsa}`).  Nodes in `saSet`
 *  are DEGREE-2 sampled ancestors (classified by membership, NOT degree); every other node
 *  is a tip (degree ≤ 1, split extant/serial) or a branching node (else).  The root (degree
 *  2 but NOT in `saSet`) stays a branching node. */
export function fbdTreeStatsSA(tree: Tree, nodeTimes: Map<Node, Real>, saSet: Set<Node>): {
    N: number; nExtant: number; serialTipAges: number[]; sampledAncestorAges: number[];
    internalAgesAsc: number[]; rootAge: Real;
} {
    const internalAges: number[] = [];
    const serialTipAges: number[] = [];
    const sampledAncestorAges: number[] = [];
    let N = 0, nExtant = 0;
    for (const n of GetTreeNodes(tree)) {
        const t = nodeTimes.get(n);
        if (t === undefined) throw new Error(`fbd: missing age for node ${n}`);
        if (saSet.has(n)) {                            // sampled ancestor (degree 2, marked)
            sampledAncestorAges.push(t);
        } else if (degree(n, tree) <= 1) {             // leaf (tip)
            N += 1;
            if (t <= EXTANT_AGE_TOL) nExtant += 1;
            else serialTipAges.push(t);
        } else {                                       // branching node (incl. the root)
            internalAges.push(t);
        }
    }
    internalAges.sort((a, b) => a - b);
    const rootAge = internalAges.length > 0 ? internalAges[internalAges.length - 1] : 0;
    return { N, nExtant, serialTipAges, sampledAncestorAges, internalAgesAsc: internalAges, rootAge };
}

/** Read the sampled-ancestor node set from the `fbd.sampledAncestors` slot (empty if absent). */
export function sampledAncestorSet(state: ChainState): Set<Node> {
    const slot = state.extra.get(SAMPLED_ANCESTOR_SLOT);
    if (!slot) return new Set<Node>();
    return new Set<Node>(slot.value as number[]);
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
// The sampled-ancestor toggle move (\secref{fbdsa}; Gavryushkina et al. 2014)
// ---------------------------------------------------------------------------

/** Uniform integer in [0, n). */
function randInt(rng: RandomNumberGenerator, n: number): number {
    return Math.min(n - 1, Math.floor(rng() * n));
}

// ---------------------------------------------------------------------------
// Degree-2 sampled-ancestor history bookkeeping (`\secref{fbdsa}`, the degree-2
// likelihood integration).  The toggle changes the ALIGNMENT structure, not just
// the tree, so the SA node's sequence participates correctly in the substitution
// (observed-internal Felsenstein) + indel (two-edge) likelihood.
//
//   leaf→SA (drop the parent branching node p, form g—f—c): DETERMINISTIC — compose
//     the alignments through p (a_gf = a_gp∘a_pf, a_fc = a_pf^T∘a_pc); p's residues
//     that were homologous to neither side demote to indels (the MergeBranches rule).
//   SA→leaf (reinsert p between g and c, hang f off p): p is inserted as a COPY of f
//     (a_gp = a_gf, a_pf = identity, a_pc = a_fc, L_p = L_f) — the exact inverse of the
//     compose.  For single-column / length-1 histories this is the whole story (no
//     indel DOF), so the toggle is a Jacobian-1 deterministic INVOLUTION and the
//     existing ∓log(t_g−t_f) proposal factor is DB-exact (validated by
//     `_stat_db_fbd_sa`).  For multi-residue histories with genuine indel DOF the
//     p=copy reinsertion reaches only the a_pf=identity slice of leaf mode, so full
//     detailed balance additionally relies on the companion realign moves to explore
//     p's alignment (a proper RJMCMC alignment integral for the toggle itself is the
//     named deferred increment).
// ---------------------------------------------------------------------------

/** Clone a `PairwiseAlignmentMap`, omitting the branches in `drop`. */
function clonePairwiseExcept(src: PairwiseAlignmentMap, drop: [Node, Node][]): PairwiseAlignmentMap {
    const dropKeys = new Set(drop.map(([a, b]) => makeBranchKey(a, b)));
    const out = new PairwiseAlignmentMap();
    for (const bk of src.keys()) {
        if (dropKeys.has(bk)) continue;
        const [m, n] = parseBranch(bk);
        out.set(m, n, src.get(m, n)!);
    }
    return out;
}

/** An all-match (identity) pairwise alignment between two length-`L` sequences. */
function identityAlignment(L: number): PairwiseAlignment {
    const pairs: [number, number][] = [];
    for (let i = 0; i < L; i++) pairs.push([i, i]);
    return new PairwiseAlignment(pairs, L, L);
}

/**
 * The reversible-jump sampled-ancestor toggle (`\secref{fbdsa}`).  Picks one serial sample
 * uniformly among the `nSerial + nSA` serial samples (a flip-invariant total ⇒ the 1/count
 * cancels) and flips its state:
 *
 *   - a TERMINAL fossil `f` (degree-1, age t_f) whose parent `p` is a branching node with a
 *     grandparent `g` (age t_g) and sibling-subtree root `c` (age t_c < t_f) is converted to
 *     a SAMPLED ANCESTOR on the edge g→c by DELETING `p` (and its age coordinate t_p);
 *     `logHR = −log(t_g − t_f)` (the density of the uniform draw the reverse would use).
 *   - a SAMPLED ANCESTOR `f` (age t_f) with parent `g` and child `c` is converted back to a
 *     terminal fossil by REINSERTING a branching node `p` at an age drawn uniformly on
 *     (t_f, t_g); `logHR = +log(t_g − t_f)`.
 *
 * The map is the identity on every shared coordinate (Jacobian 1); the operator returns ONLY
 * this proposal factor — the runner adds the target-density ratio from `fbdLogDensitySA`.
 * Self-rejects (returns the current state with `logHR = −∞`) when the flipped node is the
 * origin (no `g`) or the fossil cannot lie on the grandparent edge (t_f ≤ t_c).
 */
class SampledAncestorToggleOperator implements Move {
    readonly name = 'fbd.sampledAncestorToggle';
    // Re-keys node-times/clock-rates + re-derives branch lengths (rebuildExtra → deriveBranchLengths), so it
    // PRESERVES the Mode-2 derived-branch-length invariant — like every Mode-2-native mover (nodeHeightSlide
    // etc.).  Without this, runMCMC's validateTermOpModeCompatibility rejects it in Mode-2 (it was previously
    // exercised only via the DB harness, which bypasses that setup guard).
    readonly constraints = { preserves: ['derivedBranchLengths' as const] };
    readonly effectClass: EffectClass[] = ['topology'];
    readonly weight: Real;
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;

    constructor(weight: Real) {
        this.weight = weight;
        this.descriptor = {
            name: this.name, cliFlag: `--weight-${this.name}`, weightKey: `weight_${this.name}`, label: this.name,
            tier: 'plugin', owner: 'fbd',
            summary: 'Reversible-jump add/remove of an FBD sampled ancestor (a serial sample that was not removed on sampling).',
            samples: ['topology'], preserves: [], kind: 'mh', // (the load-bearing derived-BL preservation is on `constraints.preserves`; the descriptor's `preserves` is EffectClass[])
            policy: 'reversible-jump: flip a serial sample between terminal tip and degree-2 sampled ancestor',
            cost: { total: 'N', span: 'log N', memory: 'N', class: 'cheap' },
            gpuKernel: false, batchable: false,
            db: 'db-validated', adapts: false, specRef: '\\secref{fbdsa}',
            modes: ['dated-time-tree'], chainTypes: ['single'], compat: [],
            whenToEnable: 'enabled with the FBD tree prior when the removal probability r < 1',
            fixes: 'adds/removes sampled-ancestor status', defaultOn: false, defaultWeight: 0,
        };
    }

    private reject(state: ChainState): { proposed: ChainState; logHR: Real } {
        return { proposed: state, logHR: -Infinity };
    }

    propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
        const tree = state.history.tree;
        const nodeTimes = nodeTimesFromState(state.extra);
        const root = rootFromState(state.extra);
        if (nodeTimes === undefined || root === undefined) return this.reject(state);
        const saSet = sampledAncestorSet(state);

        // Enumerate all serial samples: degree-1 fossils (age>0, NOT an SA) ∪ sampled ancestors.
        const fossils: Node[] = [];
        for (const n of GetTreeNodes(tree)) {
            if (saSet.has(n)) { fossils.push(n); continue; }
            const t = nodeTimes.get(n);
            if (t === undefined) return this.reject(state);
            if (degree(n, tree) <= 1 && t > EXTANT_AGE_TOL) fossils.push(n);
        }
        if (fossils.length === 0) return this.reject(state);
        const f = fossils[randInt(rng, fossils.length)];   // 1/|fossils| cancels (flip-invariant)
        const { parent } = getDirectedTopology(tree, root);

        if (saSet.has(f)) {
            return this.saToLeaf(state, tree, nodeTimes, saSet, f, parent, rng);
        }
        return this.leafToSA(state, tree, nodeTimes, saSet, f, parent, rng);
    }

    /** Terminal fossil f → sampled ancestor (delete the parent branching node p). */
    private leafToSA(
        state: ChainState, tree: Tree, nodeTimes: Map<Node, Real>, saSet: Set<Node>,
        f: Node, parent: Map<Node, Node>, _rng: RandomNumberGenerator,
    ): { proposed: ChainState; logHR: Real } {
        const p = parent.get(f);
        if (p === undefined) return this.reject(state);        // f is the origin — not flippable
        const g = parent.get(p);
        if (g === undefined) return this.reject(state);        // p is the origin — exclude (v1)
        // p's two neighbours besides g: f and the sibling subtree root c.
        const neigh = neighbours(p, tree);
        const others = neigh.filter(n => n !== g && n !== f);
        if (others.length !== 1) return this.reject(state);    // p not a clean binary branching node
        const c = others[0];
        const tf = nodeTimes.get(f)!, tg = nodeTimes.get(g)!, tc = nodeTimes.get(c)!;
        if (!(tf > tc)) return this.reject(state);             // fossil must lie ABOVE the subtree root
        if (!(tg > tf)) return this.reject(state);             // and BELOW the grandparent
        // Rewire: {g-p, p-f, p-c} → {g-f, f-c}; f becomes a degree-2 sampled ancestor; drop p.
        const newTree = new Set<BranchKey>(tree);
        newTree.delete(makeBranchKey(g, p));
        newTree.delete(makeBranchKey(p, f));
        newTree.delete(makeBranchKey(p, c));
        newTree.add(makeBranchKey(g, f));
        newTree.add(makeBranchKey(f, c));
        const newTimes = new Map(nodeTimes); newTimes.delete(p);
        const newSA = new Set(saSet); newSA.add(f);
        const extra = rebuildExtra(state.extra, newTimes, newSA, removeBranchKeys([makeBranchKey(g, p), makeBranchKey(p, f), makeBranchKey(p, c)], addBranchKeys([makeBranchKey(g, f), makeBranchKey(f, c)])));
        // Alignment / seqLen / branch-length bookkeeping so `f` is a valid observed-internal
        // (degree-2) node in the substitution + indel likelihood.  Compose through p (drop it).
        const base = state.history;
        const agp = base.pairwise.get(g, p);
        let newHistory: History;
        if (agp !== undefined) {
            const apf = base.pairwise.get(p, f)!;
            const apc = base.pairwise.get(p, c)!;
            const agf = agp.compose(apf);                      // g→f  (p dropped)
            const afc = apf.transpose().compose(apc);          // f→c  (through p, p demoted to indels)
            const pairwise = clonePairwiseExcept(base.pairwise, [[g, p], [p, f], [p, c]]);
            pairwise.set(g, f, agf);
            pairwise.set(f, c, afc);
            const seqLen = new Map(base.seqLen); seqLen.delete(p);
            const branchLength = isTimeTreeMode(extra) ? deriveBranchLengths(extra, newTree) : base.branchLength;
            newHistory = { ...base, tree: newTree, pairwise, seqLen, branchLength };
        } else {
            newHistory = { ...base, tree: newTree };            // tree-prior-only (no alignments)
        }
        const proposed: ChainState = { history: newHistory, extra };
        return { proposed, logHR: -Util.log(tg - tf) };        // reverse would draw t_p ~ U(t_f,t_g)
    }

    /** Sampled ancestor f → terminal fossil (reinsert a branching node p on the g→c edge). */
    private saToLeaf(
        state: ChainState, tree: Tree, nodeTimes: Map<Node, Real>, saSet: Set<Node>,
        f: Node, parent: Map<Node, Node>, rng: RandomNumberGenerator,
    ): { proposed: ChainState; logHR: Real } {
        const g = parent.get(f);
        if (g === undefined) return this.reject(state);        // f is the origin — not flippable
        // f is degree-2: its single child c.
        const neigh = neighbours(f, tree);
        const others = neigh.filter(n => n !== g);
        if (others.length !== 1) return this.reject(state);
        const c = others[0];
        const tf = nodeTimes.get(f)!, tg = nodeTimes.get(g)!;
        if (!(tg > tf)) return this.reject(state);
        const width = tg - tf;
        const tp = tf + rng() * width;                         // t_p ~ Uniform(t_f, t_g)
        const p = maxNode(tree) + 1;                           // fresh branching-node id
        // Rewire: {g-f, f-c} → {g-p, p-f, p-c}; f becomes a degree-1 leaf; add p at t_p.
        const newTree = new Set<BranchKey>(tree);
        newTree.delete(makeBranchKey(g, f));
        newTree.delete(makeBranchKey(f, c));
        newTree.add(makeBranchKey(g, p));
        newTree.add(makeBranchKey(p, f));
        newTree.add(makeBranchKey(p, c));
        const newTimes = new Map(nodeTimes); newTimes.set(p, tp);
        const newSA = new Set(saSet); newSA.delete(f);
        const extra = rebuildExtra(state.extra, newTimes, newSA, removeBranchKeys([makeBranchKey(g, f), makeBranchKey(f, c)], addBranchKeys([makeBranchKey(g, p), makeBranchKey(p, f), makeBranchKey(p, c)])));
        // Alignment / seqLen / branch-length bookkeeping.  Reinsert p as a COPY of f (the
        // exact inverse of the leaf→SA compose): a_gp = a_gf, a_pf = identity, a_pc = a_fc.
        const base = state.history;
        const agf = base.pairwise.get(g, f);
        let newHistory: History;
        if (agf !== undefined) {
            const afc = base.pairwise.get(f, c)!;
            const Lf = base.seqLen.get(f)!;
            const pairwise = clonePairwiseExcept(base.pairwise, [[g, f], [f, c]]);
            pairwise.set(g, p, agf);                            // g→p  = g→f
            pairwise.set(p, f, identityAlignment(Lf));          // p→f  = identity (p copies f)
            pairwise.set(p, c, afc);                            // p→c  = f→c
            const seqLen = new Map(base.seqLen); seqLen.set(p, Lf);
            const branchLength = isTimeTreeMode(extra) ? deriveBranchLengths(extra, newTree) : base.branchLength;
            newHistory = { ...base, tree: newTree, pairwise, seqLen, branchLength };
        } else {
            newHistory = { ...base, tree: newTree };            // tree-prior-only (no alignments)
        }
        const proposed: ChainState = { history: newHistory, extra };
        return { proposed, logHR: Util.log(width) };
    }
}

/** Neighbours of a node in the (unrooted) branch set. */
function neighbours(n: Node, tree: Tree): Node[] {
    const out: Node[] = [];
    for (const b of tree) {
        const [i, j] = parseBranch(b);
        if (i === n) out.push(j);
        else if (j === n) out.push(i);
    }
    return out;
}

/** Largest node id in the tree (for minting a fresh branching-node id). */
function maxNode(tree: Tree): Node {
    let m = -1;
    for (const b of tree) {
        const [i, j] = parseBranch(b);
        if (i > m) m = i;
        if (j > m) m = j;
    }
    return m;
}

type BranchEdit = { add: BranchKey[]; remove: BranchKey[] };
function addBranchKeys(add: BranchKey[]): BranchEdit { return { add, remove: [] }; }
function removeBranchKeys(remove: BranchKey[], edit: BranchEdit): BranchEdit { return { add: edit.add, remove }; }

/** Rebuild the `extra` map with a new nodeTimes / SA-set, and the clock-rate slot patched for
 *  the added / removed branches (added branches get rate 1 — irrelevant to the FBD density,
 *  which depends only on topology + ages, but keeps the Mode-2 slot well-formed). */
function rebuildExtra(
    extra: Map<string, StateSlot>, newTimes: Map<Node, Real>, newSA: Set<Node>, edit: BranchEdit,
): Map<string, StateSlot> {
    const out = new Map(extra);
    out.set('tree.nodeTimes', { kind: 'RealMap', value: new Map(newTimes) });
    // CANONICAL ascending node-id order (ledger reproducibility): the serialized IntegerArray must be a
    // pure function of the sampled-ancestor node SET, not its insertion order.
    out.set(SAMPLED_ANCESTOR_SLOT, { kind: 'IntegerArray', value: [...newSA].sort((a, b) => a - b) });
    const clockSlot = extra.get('tree.clockRates');
    if (clockSlot) {
        const rates = new Map(clockSlot.value as Map<BranchKey, Real>);
        for (const bk of edit.remove) rates.delete(bk);
        for (const bk of edit.add) if (!rates.has(bk)) rates.set(bk, 1);
        out.set('tree.clockRates', { kind: 'RealMap', value: rates });
    }
    return out;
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
    /** Removal probability `r ∈ [0,1]` — the `\secref{fbdsa}` sampled-ancestor generalisation.
     *  `r = 1` (default) is the removal FBD (`\secref{fbd}`), byte-identical to today (uses
     *  `fbdLogDensity`); `r < 1` allows sampled ancestors and enables the SA toggle move. */
    removalProb?: Real;
    /** Move weight of the sampled-ancestor add/remove toggle (default 0 = off; only meaningful
     *  when `removalProb < 1`). */
    sampledAncestorWeight?: Real;
}

/** Build the sampled-ancestor add/remove toggle (`\secref{fbdsa}`) as a standalone `Move`
 *  (exported for the DB / reduction tests). */
export function makeSampledAncestorToggle(weight: Real): Move {
    return new SampledAncestorToggleOperator(weight);
}

/** FBD with KNOWN (fixed) `λ, μ, ψ` — the degenerate `fbdTerm` with no sampled parameters
 *  and no slides (the clean fixed-parameter target for the node-time move / DB / crBD- and
 *  Yule-reduction tests, mirroring `birthDeathTermFixed`).  Includes the root-age prior. */
export function fbdTermFixed(
    lambda: Real, mu: Real, psi: Real,
    opts: { samplingFraction?: Real; conditionOnSampling?: boolean; rootAgePriorRate?: Real;
        removalProb?: Real; sampledAncestorWeight?: Real } = {},
): LogTargetTerm {
    if (!(lambda > 0) || !Number.isFinite(lambda)) throw new Error(`fbdTermFixed: lambda must be positive finite, got ${lambda}`);
    if (!(mu >= 0) || !Number.isFinite(mu)) throw new Error(`fbdTermFixed: mu must be >= 0, got ${mu}`);
    if (!(psi >= 0) || !Number.isFinite(psi)) throw new Error(`fbdTermFixed: psi must be >= 0, got ${psi}`);
    const rho = opts.samplingFraction ?? 1;
    const cond = opts.conditionOnSampling ?? true;
    const rootRate = opts.rootAgePriorRate ?? 1;
    const r = opts.removalProb ?? 1;
    if (!(r >= 0) || !(r <= 1) || !Number.isFinite(r)) throw new Error(`fbdTermFixed: removalProb must be in [0,1], got ${r}`);
    const saWeight = opts.sampledAncestorWeight ?? 0;
    return {
        name: 'fbdFixed',
        // ⛔ A tree-prior variant must declare ownership like its non-fixed sibling: the CLI
        // registers THIS one (constantCoalescentFixedNe et al.) when the hyperparameter is seeded,
        // so `validateTreePriorOwnership` was blind to the default Mode-2 prior without it.
        ownsTreePrior: true,
        stateSchema: r < 1 ? [{ slotName: SAMPLED_ANCESTOR_SLOT, kind: 'IntegerArray' }] : [],
        requiredConstraints: {},
        providesTimeCalibration: true,
        logProb: (state: ChainState): Real => {
            const nodeTimes = nodeTimesFromState(state.extra);
            if (nodeTimes === undefined) throw new Error('fbdFixed requires Mode 2 (tree.nodeTimes)');
            if (r < 1) {
                const saSet = sampledAncestorSet(state);
                const { nExtant, serialTipAges, sampledAncestorAges, internalAgesAsc, rootAge } =
                    fbdTreeStatsSA(state.history.tree, nodeTimes, saSet);
                return fbdLogDensitySA(internalAgesAsc, serialTipAges, sampledAncestorAges, nExtant, lambda, mu, psi, rho, r, cond)
                    + rootAgeLogPrior(rootAge, rootRate);
            }
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = fbdTreeStats(state.history.tree, nodeTimes);
            return fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, rho, cond)
                + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: r < 1 && saWeight > 0 ? [new SampledAncestorToggleOperator(saWeight)] : [],
        sampleInitial: (): Map<string, StateSlot> =>
            r < 1 ? new Map<string, StateSlot>([[SAMPLED_ANCESTOR_SLOT, { kind: 'IntegerArray', value: [] }]])
                  : new Map<string, StateSlot>(),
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
    const r = opts.removalProb ?? 1;
    const saWeight = opts.sampledAncestorWeight ?? 0;
    if (!(dRate > 0) || !Number.isFinite(dRate)) throw new Error(`fbdTerm: diversificationPriorRate must be positive finite, got ${dRate}`);
    if (!(psiRate > 0) || !Number.isFinite(psiRate)) throw new Error(`fbdTerm: serialRatePriorRate must be positive finite, got ${psiRate}`);
    if (!(rho > 0) || !(rho <= 1)) throw new Error(`fbdTerm: samplingFraction must be in (0,1], got ${rho}`);
    if (!(initialD > 0)) throw new Error(`fbdTerm: initialDiversification must be positive, got ${initialD}`);
    if (!(initialEps >= 0) || !(initialEps < 1)) throw new Error(`fbdTerm: initialTurnover must be in [0,1), got ${initialEps}`);
    if (!(initialPsi > 0)) throw new Error(`fbdTerm: initialSerialRate must be positive, got ${initialPsi}`);
    if (!(r >= 0) || !(r <= 1) || !Number.isFinite(r)) throw new Error(`fbdTerm: removalProb must be in [0,1], got ${r}`);
    const saOn = r < 1;   // sampled ancestors only exist below full removal

    return {
        name: 'fbd',
        stateSchema: [
            { slotName: DIVERSIFICATION_SLOT, kind: 'RealArray' },
            { slotName: TURNOVER_SLOT, kind: 'RealArray' },
            { slotName: SERIAL_RATE_SLOT, kind: 'RealArray' },
            ...(saOn ? [{ slotName: SAMPLED_ANCESTOR_SLOT, kind: 'IntegerArray' }] : []),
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
            const paramPrior = (Util.log(dRate) - dRate * d)   // d ~ Exp(dRate)
                + 0                                             // ε ~ Uniform(0,1) ⇒ log density 0
                + (Util.log(psiRate) - psiRate * psi);          // ψ ~ Exp(psiRate)
            if (saOn) {
                const saSet = sampledAncestorSet(state);
                const { nExtant, serialTipAges, sampledAncestorAges, internalAgesAsc, rootAge } =
                    fbdTreeStatsSA(state.history.tree, nodeTimes, saSet);
                return fbdLogDensitySA(internalAgesAsc, serialTipAges, sampledAncestorAges, nExtant, lambda, mu, psi, rho, r, cond)
                    + paramPrior + rootAgeLogPrior(rootAge, rootRate);
            }
            const { nExtant, serialTipAges, internalAgesAsc, rootAge } = fbdTreeStats(state.history.tree, nodeTimes);
            return fbdLogDensity(internalAgesAsc, serialTipAges, nExtant, lambda, mu, psi, rho, cond)
                + paramPrior + rootAgeLogPrior(rootAge, rootRate);
        },
        operators: [
            new DiversificationSlideOperator(initialD, opts.diversificationWeight ?? 1, initialSigma),
            new TurnoverSlideOperator(initialEps, opts.turnoverWeight ?? 1, initialSigma),
            new SerialRateSlideOperator(initialPsi, opts.serialRateWeight ?? 1, initialSigma),
            ...(saOn && saWeight > 0 ? [new SampledAncestorToggleOperator(saWeight)] : []),
        ],
        sampleInitial: (rng: RandomNumberGenerator): Map<string, StateSlot> => {
            let u = rng(); while (u <= 0) u = rng();
            const d = -Util.log(u) / dRate;          // d ~ Exp(dRate)
            let eps = rng(); while (eps <= 0 || eps >= 1) eps = rng();   // ε ~ Uniform(0,1) open
            let up = rng(); while (up <= 0) up = rng();
            const psi = -Util.log(up) / psiRate;     // ψ ~ Exp(psiRate)
            const slots: [string, StateSlot][] = [
                [DIVERSIFICATION_SLOT, { kind: 'RealArray', value: [d] }],
                [TURNOVER_SLOT, { kind: 'RealArray', value: [eps] }],
                [SERIAL_RATE_SLOT, { kind: 'RealArray', value: [psi] }],
            ];
            if (saOn) slots.push([SAMPLED_ANCESTOR_SLOT, { kind: 'IntegerArray', value: [] }]);  // no SAs at start
            return new Map<string, StateSlot>(slots);
        },
    };
}
