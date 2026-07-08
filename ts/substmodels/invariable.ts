/**
 * F2.4 — +I (invariable-sites) class.
 *
 * A fraction `p_inv ∈ [0, 1)` of columns are "invariable" — they
 * evolve under a zero-rate substitution matrix (no transitions over
 * any branch length).  The remaining `1 − p_inv` columns evolve
 * under the standard rate Q (optionally further mixed by a Γ rate
 * distribution: `+I+Γ`).
 *
 * Architecturally identical to the Γ-mixture: the column likelihood
 * marginalises over the rate-class assignment via a `BlockyRateMatrix`
 * on an augmented alphabet, where one block has rate 0 (the invariant
 * class).  The Felsenstein column DP under the zero-rate block gives
 * `π_x` at the root when all leaves share residue `x`, or `-∞` if any
 * leaf differs — the standard invariant-site marginal contribution.
 *
 * The block-assembly logic lives in `ts/tkf.ts: tkf92ParamsFromState`;
 * this term registers the canonical slot `'rates.invariantFraction'`,
 * provides a Beta prior on `p_inv`, and a logit-space random-walk
 * operator.  Combines cleanly with `gammaIidRateMixture` — the two
 * terms own disjoint slots and `tkf92ParamsFromState` composes them
 * into the standard `+I+Γ` mixture.
 */
import { Real , Util } from '../mathutil';
import { LogTargetTerm, ChainState, StateSlot, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { logGamma } from './gamma';

// ============================================================================
// Beta prior helpers
// ============================================================================

/** Log density of `Beta(a, b)` at `x ∈ (0, 1)`.  Boundary returns
 *  `-Infinity` (matches Dirichlet boundary convention). */
function logBetaDensity(x: Real, a: Real, b: Real): Real {
    if (!(x > 0) || !(x < 1)) return -Infinity;
    const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
    return -logB + (a - 1) * Util.log(x) + (b - 1) * Util.log(1 - x);
}

/** Sample from `Beta(a, b)` via the standard X/(X+Y) construction
 *  with X ~ Γ(a, 1), Y ~ Γ(b, 1). */
function sampleBeta(a: Real, b: Real, rng: () => number): Real {
    // Marsaglia-Tsang sampleGamma (inlined for module isolation; same
    // implementation as ts/substmodels/gtr.ts).
    const X = sampleGammaShape1(a, rng);
    const Y = sampleGammaShape1(b, rng);
    return X / (X + Y);
}

function sampleGammaShape1(shape: Real, rng: () => number): Real {
    if (shape < 1) {
        const u = Math.max(1e-300, rng());
        return sampleGammaShape1(shape + 1, rng) * Util.pow(u, 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    while (true) {
        let x: Real;
        let v: Real;
        do {
            const u1 = Math.max(1e-300, rng());
            const u2 = rng();
            x = Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
            v = 1 + c * x;
        } while (v <= 0);
        v = v * v * v;
        const u = rng();
        if (u < 1 - 0.0331 * x * x * x * x) return d * v;
        if (Util.log(u) < 0.5 * x * x + d * (1 - v + Util.log(v))) return d * v;
    }
}

// ============================================================================
// invariableSitesPrior LogTargetTerm
// ============================================================================

export interface InvariableSitesPriorOpts {
    /** Beta prior shape parameter `a` on `p_inv`.  Default 1
     *  (uniform-on-[0,1] when paired with b=1; symmetric Dirichlet). */
    priorBetaA?: Real;
    /** Beta prior shape parameter `b` on `p_inv`.  Default 1.  Set
     *  `(a, b) = (1, 9)` for a sceptical prior concentrated near 0
     *  (no invariant sites unless the data demands it). */
    priorBetaB?: Real;
    /** Std-dev of the symmetric Gaussian random walk on `logit(p_inv) =
     *  ln(p_inv / (1 − p_inv))` used by the `pInvSlide` operator.
     *  Default 0.5; tune via acceptance rate. */
    pInvSlideSigma?: Real;
    /** Selection weight of `pInvSlide` in the runner's move pool. */
    pInvOpWeight?: Real;
}

/** Standard-normal random variate via Box-Muller. */
function sampleNormal(rng: () => number): Real {
    const u1 = Math.max(1e-300, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2);
}

const SLOT_NAME = 'rates.invariantFraction';

/** Logit-space symmetric Gaussian random-walk Metropolis slide on the invariant
 *  fraction `p_inv`.  A `Move` (not a factory closure) so the captured slide width
 *  `sigma` is an inspectable `readonly` field, not opaque closure state.  Non-adapting
 *  (fixed `sigma`), so it carries no serializeState.  `propose` is byte-identical to
 *  the prior closure form (one `sampleNormal(rng)` draw; logit-transform Jacobian). */
class PInvSlideOperator implements Move {
    readonly name = 'pInvSlide';
    readonly constraints = { preserves: [] };
    readonly effectClass: EffectClass[] = ['param'];
    readonly kind = 'mh' as const;
    readonly descriptor: MoveDescriptor;
    constructor(private readonly sigma: Real, readonly weight: Real) {
        this.descriptor = paramSlideDescriptor({
            name: this.name, cliFlag: '--weight-invariable-pinv', weightKey: 'weightInvariablePinv',
            label: 'invariant fraction p_inv',
            summary: 'Logit-space symmetric Gaussian random-walk Metropolis slide on the +I invariant-sites fraction p_inv.',
            owner: 'invariable', adapts: false,
        });
    }
    propose(state: ChainState, rng: () => number): { proposed: ChainState; logHR: Real } {
        const slot = state.extra.get(SLOT_NAME);
        if (!slot) {
            throw new Error(
                `invariableSitesPrior.pInvSlide: '${SLOT_NAME}' slot not in state.extra`,
            );
        }
        const cur = (slot.value as Real[])[0];
        // Logit-space symmetric RW: logit(p') = logit(p) + σ · z.
        // Equivalent to p' = sigmoid(logit(p) + σ · z).
        if (!(cur > 0 && cur < 1)) {
            throw new Error(
                `invariableSitesPrior.pInvSlide: current p_inv must be in (0, 1), got ${cur}`,
            );
        }
        const u = Util.log(cur / (1 - cur)) + this.sigma * sampleNormal(rng);
        const newP = 1 / (1 + Util.exp(-u));
        const patched = new Map(state.extra);
        patched.set(SLOT_NAME, { kind: 'RealArray', value: [newP] });
        // Jacobian of the logit transform: dp/du = p · (1 − p).
        // The symmetric Gaussian RW on logit has q(u'|u) = q(u|u'),
        // so the proposal-density ratio on p-space is the Jacobian
        // ratio: log q(p|p') − log q(p'|p) = log[p'(1−p') / (p(1−p))].
        const logHR = Util.log(newP) + Util.log(1 - newP)
                    - Util.log(cur) - Util.log(1 - cur);
        return {
            proposed: { history: state.history, extra: patched },
            logHR,
        };
    }
}

/**
 * Build a `LogTargetTerm` for the +I (invariable-sites) class.  Owns
 * the canonical slot `'rates.invariantFraction'`; the
 * `tkf92ParamsFromState` reader (in `ts/tkf.ts`) detects the slot and
 * prepends a zero-rate `DenseRateMatrix` block at weight `p_inv` to
 * the rate-mixture, with the remaining `1 − p_inv` distributed across
 * the Γ rate classes if `gammaIidRateMixture` is also registered, or
 * assigned to a single base-rate block otherwise.
 *
 * Prior: `Beta(a, b)` on `p_inv` (default uniform `Beta(1, 1)`).
 * Operator: symmetric Gaussian RW on `logit(p_inv)` (default
 * `σ = 0.5`); the Jacobian of the logit transform produces a
 * Hastings ratio of `log[p'(1−p') / (p(1−p))]` (the standard simplex-
 * scalar transform correction).
 */
export function invariableSitesPrior(opts: InvariableSitesPriorOpts = {}): LogTargetTerm {
    const a = opts.priorBetaA ?? 1;
    const b = opts.priorBetaB ?? 1;
    const sigma = opts.pInvSlideSigma ?? 0.5;
    const weight = opts.pInvOpWeight ?? 1;
    if (!(a > 0)) throw new Error(`invariableSitesPrior: priorBetaA must be > 0`);
    if (!(b > 0)) throw new Error(`invariableSitesPrior: priorBetaB must be > 0`);
    if (!(sigma > 0)) throw new Error(`invariableSitesPrior: pInvSlideSigma must be > 0`);
    return {
        name: 'invariableSitesPrior',
        stateSchema: [{ slotName: SLOT_NAME, kind: 'RealArray' }],
        requiredConstraints: {},
        sampleInitial: (rng) => {
            const p = sampleBeta(a, b, rng);
            const m = new Map<string, StateSlot>();
            m.set(SLOT_NAME, { kind: 'RealArray', value: [p] });
            return m;
        },
        logProb: (state: ChainState) => {
            const slot = state.extra.get(SLOT_NAME);
            if (!slot) return 0;
            return logBetaDensity((slot.value as Real[])[0], a, b);
        },
        operators: [new PInvSlideOperator(sigma, weight)],
    };
}
