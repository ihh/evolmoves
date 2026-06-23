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
import { Real } from '../mathutil';
import { LogTargetTerm, ChainState, StateSlot, Operator } from '../priors';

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
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

const logit = (x: Real): Real => Math.log(x / (1 - x));
const expit = (y: Real): Real => 1 / (1 + Math.exp(-y));
const clampSigma = (s: Real): Real => Math.min(5, Math.max(1e-3, s));

/** Build the indel-parameter resampling `LogTargetTerm`. */
export function indelRatesPrior(opts: IndelRatesPriorOpts = {}): LogTargetTerm {
    const h = opts.lambdaPriorRate ?? 1;
    if (!(h > 0)) throw new Error(`indelRatesPrior: lambdaPriorRate must be > 0, got ${h}`);
    // Mutable slide widths (burn-in `adapt` tunes them toward ~0.44 acceptance).
    let sigKappa = opts.kappaSigma ?? 0.3;
    let sigRate = opts.rateSigma ?? 0.3;
    let sigR = opts.rSigma ?? 0.3;
    const wKappa = opts.kappaWeight ?? 1;
    const wRate = opts.rateWeight ?? 1;
    const wR = opts.rWeight ?? 1;

    const [kLo, kHi] = opts.kappaRange ?? [0, 1];
    if (!(kLo >= 0 && kHi <= 1 && kLo < kHi)) {
        throw new Error(`indelRatesPrior: kappaRange must be [lo,hi] with 0≤lo<hi≤1, got [${kLo},${kHi}]`);
    }
    const logKNorm = Math.log(kHi - kLo);   // U(kLo,kHi) density = 1/(kHi−kLo); 0 for [0,1]

    /** Prior log-density in stored (λ,μ,r) coords (incl. the λ/μ² Jacobian). */
    const logPrior = (lam: Real, mu: Real, r: Real): Real => {
        const kappa = mu > 0 ? lam / mu : -1;
        if (!(lam > 0 && mu > 0 && kappa > kLo && kappa < kHi && r > 0 && r < 1)) return -Infinity;
        return Math.log(h) - h * lam + Math.log(lam) - 2 * Math.log(mu) - logKNorm;
    };

    const read = (state: ChainState): [Real, Real, Real] => {
        const slot = state.extra.get(SLOT);
        if (!slot) throw new Error(`indelRatesPrior: '${SLOT}' slot not in state.extra`);
        const v = slot.value as Real[];
        return [v[0], v[1], v[2]];
    };
    const patch = (state: ChainState, v: Real[]): ChainState => {
        const extra = new Map(state.extra);
        extra.set(SLOT, { kind: 'RealArray', value: v });
        return { history: state.history, extra };
    };

    // κ-move: resample κ = λ/μ holding μ (slides λ).  logit-Gaussian; Jacobian
    // κ'(1−κ')/[κ(1−κ)] (the logit-transform proposal density ratio in λ).
    const kappaOp: Operator = {
        name: 'indelKappaSlide',
        constraints: { preserves: [] },
        weight: wKappa,
        propose: (state, rng) => {
            const [lam, mu, r] = read(state);
            const kappa = lam / mu;
            const kappaN = expit(logit(kappa) + sigKappa * sampleNormal(rng));
            return {
                proposed: patch(state, [kappaN * mu, mu, r]),
                logHR: Math.log((kappaN * (1 - kappaN)) / (kappa * (1 - kappa))),
            };
        },
        adapt: (a) => { sigKappa = clampSigma(sigKappa * Math.exp(a.acceptanceRate - 0.44)); },
    };

    // rate-move: scale λ,μ by s = e^{σ·z} (κ preserved).  2-param scaling ⇒ s².
    const rateOp: Operator = {
        name: 'indelRateScale',
        constraints: { preserves: [] },
        weight: wRate,
        propose: (state, rng) => {
            const [lam, mu, r] = read(state);
            const s = Math.exp(sigRate * sampleNormal(rng));
            return {
                proposed: patch(state, [lam * s, mu * s, r]),
                logHR: 2 * Math.log(s),
            };
        },
        adapt: (a) => { sigRate = clampSigma(sigRate * Math.exp(a.acceptanceRate - 0.44)); },
    };

    // r-move: resample r.  logit-Gaussian; Jacobian r'(1−r')/[r(1−r)].
    const rOp: Operator = {
        name: 'indelRSlide',
        constraints: { preserves: [] },
        weight: wR,
        propose: (state, rng) => {
            const [lam, mu, r] = read(state);
            const rN = expit(logit(r) + sigR * sampleNormal(rng));
            return {
                proposed: patch(state, [lam, mu, rN]),
                logHR: Math.log((rN * (1 - rN)) / (r * (1 - r))),
            };
        },
        adapt: (a) => { sigR = clampSigma(sigR * Math.exp(a.acceptanceRate - 0.44)); },
    };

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
                lam = -Math.log(Math.max(1e-300, rng())) / h;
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
