/**
 * TKF92 indel-parameter resampling term (LaTeX \secref{indelparam}).
 *
 * Resamples the three indel parameters (λ insertion rate, μ deletion rate,
 * r fragment-extension) under the priors of \secref{paramprior}
 * (λ ~ Exp(h), λ/μ ~ U(0,1), r ~ U(0,1)), via three scalar Metropolis moves
 * along DECORRELATED, in-bounds-by-construction axes:
 *
 *   • `indelKappaSlide` — resample κ = λ/μ (the equilibrium-length ratio) holding
 *     μ fixed (⇒ slides λ).  logit-Gaussian; κ ∈ (0,1) ⇒ λ < μ always.
 *   • `indelRateScale`  — scale λ and μ together (preserving κ): the overall indel
 *     clock.  log-Gaussian; 2-parameter scaling Jacobian s².
 *   • `indelRSlide`     — resample r.  logit-Gaussian; r ∈ (0,1) always.
 *
 * State lives in ONE canonical slot, `indel.rates` = `[λ, μ, r]` in natural form
 * (NOT a reparameterized representation; the (κ, rate, r) decomposition is purely
 * move-local).  `tkf92ParamsFromState` (ts/tkf.ts) folds the slot into
 * `params.indel`.  Mirrors `gammaIidRateMixture` (ts/substmodels/gamma.ts).
 *
 * The operator `logHR` is the PROPOSAL Hastings ratio (the transform Jacobian)
 * only; the runner adds the target ratio (this term's `logProb` delta + the
 * likelihood delta).  The prior `logProb` is the spec prior expressed in the
 * stored (λ,μ,r) coordinates, which carry a λ/μ² Jacobian from the change of
 * variables (λ, λ/μ, r) → (λ, μ, r): `log h − h·λ + log λ − 2·log μ`.
 */
import { Real , Util, kappaLogitSlideLogHR } from '../mathutil';
import { LogTargetTerm, ChainState, StateSlot, Operator, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';

const SLOT = 'indel.rates';

export interface IndelRatesPriorOpts {
    /** Exp rate `h` of the λ prior (λ ~ Exp(h); the spec's `\treehyper`).  Default 1. */
    lambdaPriorRate?: Real;
    /** Fixed starting (λ, μ, r) for a real chain (typically the model's configured
     *  indel params).  When omitted, `sampleInitial` draws from the prior (the SBC
     *  use-case).  μ > λ is required (else the prior is −∞). */
    init?: { lambda: Real; mu: Real; r: Real };
    /** Support of the κ=λ/μ prior, `[lo, hi] ⊆ (0,1)`.  Default `[0, 1]` — the
     *  spec's U(0,1).  NOTE the spec prior has INFINITE-mean equilibrium length
     *  (E[L]=∫κ/(1−κ)dκ diverges as κ→1), so SIMULATING from it can ask for a
     *  near-infinite sequence; clip `hi` (e.g. `[0, 0.9]` ⇒ E[L] ≤ 9) when drawing
     *  truth from the prior (SBC).  On real data the likelihood pins κ, so the
     *  default is fine. */
    kappaRange?: [Real, Real];
    /** Initial log-space slide widths (adapted during burn-in).  Defaults 0.3. */
    kappaSigma?: Real;
    rateSigma?: Real;
    rSigma?: Real;
    /** Per-operator selection weights (default 1; 0 omits the operator). */
    kappaWeight?: Real;
    rateWeight?: Real;
    rWeight?: Real;
}

/** Standard-normal variate (Box-Muller), as in `ts/substmodels/gamma.ts`. */
function sampleNormal(rng: () => number): Real {
    const u1 = Math.max(1e-300, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

const logit = (x: Real): Real => Util.log(x / (1 - x));
const expit = (y: Real): Real => 1 / (1 + Util.exp(-y));
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

/** One scalar Metropolis slide on the `[λ,μ,r]` slot along a decorrelated axis.
 *  A `Move` so the adaptive slide width `sigma` is an explicit instance field, not
 *  state hidden in a closure (doc/archive/worker-term-serialization.md Phase 2), and
 *  the adaptation state is EXPLICITLY checkpoint-serializable (serializeState).  The
 *  per-axis math is a pure `step` strategy; propose/adapt are byte-identical to the
 *  prior closure form (one `sampleNormal(rng)` draw per propose; `adapt` retunes
 *  `sigma` toward the 0.44 scalar-slide acceptance target). */
class IndelSlideOperator implements Move {
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    constructor(
        readonly name: string,
        readonly weight: Real,
        private sigma: Real,
        private readonly step: (cur: [Real, Real, Real], z: Real, sigma: Real) => { next: [Real, Real, Real]; logHR: Real },
    ) {
        this.descriptor = paramSlideDescriptor({
            name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name,
            summary: `Scalar Metropolis slide resampling the '${name}' decorrelated indel-parameter axis.`,
            owner: 'sampleIndel', specRef: '\\secref{indelparam}',
        });
    }
    /** Explicit adaptation state (the slide width `sigma`) — checkpoint-serializable so it
     *  cannot silently escape a resume.  This is the whole point of the Move contract. */
    serializeState(): { sigma: number } { return { sigma: this.sigma }; }
    restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
    propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
        const slot = state.extra.get(SLOT);
        if (!slot) throw new Error(`indelRatesPrior: '${SLOT}' slot not in state.extra`);
        const v = slot.value as Real[];
        const { next, logHR } = this.step([v[0], v[1], v[2]], sampleNormal(rng), this.sigma);
        const extra = new Map(state.extra);
        extra.set(SLOT, { kind: 'RealArray', value: next });
        return { proposed: { history: state.history, extra }, logHR };
    }
    adapt(a: { acceptanceRate: number }): void {
        this.sigma = clampSigma(this.sigma * Util.exp(a.acceptanceRate - 0.44));
    }
}

/** Build the indel-parameter resampling `LogTargetTerm`. */
export function indelRatesPrior(opts: IndelRatesPriorOpts = {}): LogTargetTerm {
    const h = opts.lambdaPriorRate ?? 1;
    if (!(h > 0)) throw new Error(`indelRatesPrior: lambdaPriorRate must be > 0, got ${h}`);
    const wKappa = opts.kappaWeight ?? 1;
    const wRate = opts.rateWeight ?? 1;
    const wR = opts.rWeight ?? 1;

    const [kLo, kHi] = opts.kappaRange ?? [0, 1];
    if (!(kLo >= 0 && kHi <= 1 && kLo < kHi)) {
        throw new Error(`indelRatesPrior: kappaRange must be [lo,hi] with 0≤lo<hi≤1, got [${kLo},${kHi}]`);
    }
    const logKNorm = Util.log(kHi - kLo);   // U(kLo,kHi) density = 1/(kHi−kLo); 0 for [0,1]

    /** Prior log-density in stored (λ,μ,r) coords (incl. the λ/μ² Jacobian). */
    const logPrior = (lam: Real, mu: Real, r: Real): Real => {
        const kappa = mu > 0 ? lam / mu : -1;
        if (!(lam > 0 && mu > 0 && kappa > kLo && kappa < kHi && r > 0 && r < 1)) return -Infinity;
        return Util.log(h) - h * lam + Util.log(lam) - 2 * Util.log(mu) - logKNorm;
    };

    // Three scalar slides, each a class instance whose adaptive width is an explicit
    // field (not a closure `let`).  The per-axis math is the pure `step` strategy.
    // κ-move: resample κ=λ/μ holding μ (slides λ).  logit-Gaussian; Jacobian κ'(1−κ')/[κ(1−κ)].
    const kappaOp = new IndelSlideOperator('indelKappaSlide', wKappa, opts.kappaSigma ?? 0.3,
        ([lam, mu, r], z, sigma) => {
            const kappa = lam / mu;
            const kappaN = expit(logit(kappa) + sigma * z);
            // W6.A-13 (#198): the HR in LOGIT space — `1 − κ` is never materialised. See
            // `kappaLogitSlideLogHR` for the identity and the measured table.
            return { next: [kappaN * mu, mu, r], logHR: kappaLogitSlideLogHR(kappa, sigma * z) };
        });
    // rate-move: scale λ,μ by s=e^{σ·z} (κ preserved).  2-param scaling ⇒ s².
    const rateOp = new IndelSlideOperator('indelRateScale', wRate, opts.rateSigma ?? 0.3,
        ([lam, mu, r], z, sigma) => {
            const s = Util.exp(sigma * z);
            return { next: [lam * s, mu * s, r], logHR: 2 * Util.log(s) };
        });
    // r-move: resample r.  logit-Gaussian; Jacobian r'(1−r')/[r(1−r)].
    const rOp = new IndelSlideOperator('indelRSlide', wR, opts.rSigma ?? 0.3,
        ([lam, mu, r], z, sigma) => {
            const rN = expit(logit(r) + sigma * z);
            return { next: [lam, mu, rN], logHR: Util.log((rN * (1 - rN)) / (r * (1 - r))) };
        });

    return {
        name: 'indelRatesPrior',
        stateSchema: [{ slotName: SLOT, kind: 'RealArray' }],
        requiredConstraints: {},
        sampleInitial: (rng) => {
            let lam: Real, mu: Real, r: Real;
            if (opts.init) {
                ({ lambda: lam, mu, r } = opts.init);
                if (!(lam < mu)) throw new Error(`indelRatesPrior.init: need λ < μ, got λ=${lam} μ=${mu}`);
            } else {
                // Prior: λ ~ Exp(h), κ=λ/μ ~ U(kLo,kHi) ⇒ μ = λ/κ > λ, r ~ U(0,1).
                lam = -Util.log(Math.max(1e-300, rng())) / h;
                mu = lam / (kLo + (kHi - kLo) * rng());
                r = rng();
            }
            const m = new Map<string, StateSlot>();
            m.set(SLOT, { kind: 'RealArray', value: [lam, mu, r] });
            return m;
        },
        logProb: (state: ChainState) => {
            const slot = state.extra.get(SLOT);
            if (!slot) return 0;
            const v = slot.value as Real[];
            return logPrior(v[0], v[1], v[2]);
        },
        operators: [kappaOp, rateOp, rOp].filter((op) => (op.weight ?? 0) > 0),
    };
}
