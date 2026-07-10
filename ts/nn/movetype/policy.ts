/**
 * Axis-A move-type proposal policy (`doc/plans/nn-movetype-policy.md`) — the CLASS-head selection residual
 * and the pure helpers the runner uses to (a) sample a move type from `p(m|x)` and (b) compute the acceptance
 * correction `log p(m|x') − log p(m|x)`.
 *
 * The policy is a state-dependent reweighting of the runner's effective move weights `w_i = C_class · m_i`:
 *
 *     p(m | x)  ∝  w_m · exp( g_θ(class(m); x) )                         (CLASS head, `h_θ≡0`)
 *
 * i.e. only the CLASS log-weight is shifted; the within-class mix `m_i` (the ESJD-adapted split) is untouched.
 * A single flat inverse-CDF over `W_i = w_i·exp(g_θ(class_i))` is exactly the factored `p(class|x)·p(m|class)`
 * (the class marginal picks up `exp(g)·Ĉ_class`, the within-class conditional stays `m_i/Σm`).  `g_θ≡0` ⇒
 * `W_i = w_i` ⇒ the runner's ordinary `selectMove` distribution, sampled bit-identically (same cumulative
 * scan, one `rng()` draw scaled by `Σw = totalWeight`).
 *
 * CORRECTNESS: a state-dependent move-type choice is the OUTER kernel selection, so — UNLIKE the axis-C
 * within-proposal firewall — the selection ratio does NOT cancel and MUST enter the acceptance:
 * `logA = logHR_move + [log p(m|x') − log p(m|x)]` (see {@link import('../../mcmc-runner').kernelAccept}).
 */
import { Util, logSumExp, type Real } from '../../mathutil';
import type { History } from '../../history';
import type { StateSlot } from '../../priors';
import type { MoveClass } from '../../moves/move-descriptor';

/** What the class residual `g_θ` sees — a canonical (relabel-invariant) view of the chain state. */
export interface MoveTypePolicyCtx {
    history: History;
    extra: Map<string, StateSlot>;
}

/** The axis-A move-type policy (config-supplied; `f_θ≡0` ⇒ bit-identical to the fixed-weight runner). */
export interface MoveTypePolicy {
    /** The class-head residual `g_θ(class; state)` added to the class log-weight.  MUST be a canonical
     *  (relabel-invariant, deterministic) function of the state — the axis-A DB-safety obligation.  A move
     *  whose class is `undefined` (unclassified) gets no residual.  `g_θ≡0` ⇒ bit-identical. */
    classResidual: (cls: MoveClass, ctx: MoveTypePolicyCtx) => Real;
    /** DB-gate NEGATIVE CONTROL ONLY: select via the policy but OMIT the required
     *  `log p(m|x') − log p(m|x)` acceptance correction.  DB-BREAKING by construction (proves the
     *  correction is load-bearing).  NEVER set in production. */
    omitSelectionCorrection?: boolean;
}

/** One active move as the policy sees it: its effective weight `w_i` and its {@link MoveClass}. */
export interface ActiveMove {
    weight: number;
    cls: MoveClass | undefined;
}

/** Per-move exp-weight `W_i = w_i · exp(g_θ(class_i, ctx))`.  A zero weight is kept 0 (preserving the active-set
 *  mask and dodging `0·∞`); an unclassified move gets `W_i = w_i` (no residual); a non-finite product ⇒ 0. */
export function policyWeights(
    active: ActiveMove[], policy: MoveTypePolicy, ctx: MoveTypePolicyCtx,
): number[] {
    // g_θ per active move (0 for a zero-weight or unclassified move — no residual).
    const g = active.map(a => (a.weight > 0 && a.cls !== undefined) ? policy.classResidual(a.cls, ctx) : 0);
    // Subtract max g_θ before exp() for NUMERICAL STABILITY: the common factor exp(−maxG) cancels in the
    // normalised selection AND in the shift-invariant logProbOf, so the distribution is identical (and
    // bit-identical at g≡0, where maxG=0). Without it a trained/large g_θ overflows exp → Inf → every active
    // weight collapses to 0 → a degenerate/invalid selection.
    let maxG = -Infinity;
    for (let i = 0; i < active.length; i++) if (active[i].weight > 0 && g[i] > maxG) maxG = g[i];
    if (!Number.isFinite(maxG)) maxG = 0;
    return active.map((a, i) => {
        if (!(a.weight > 0)) return 0;
        const w = a.weight * Util.exp(g[i] - maxG);
        return Number.isFinite(w) && w > 0 ? w : 0;
    });
}

/** Cumulative-scan sample over `weights`, mirroring the runner's `selectMove`: pass `u = rng()·Σweights` so
 *  that at `g_θ≡0` (`weights == effective w`) it draws the SAME index as `selectMove(rng()·totalWeight)`. */
export function sampleByCumulative(weights: number[], u: number): number {
    let acc = 0;
    for (let i = 0; i < weights.length; i++) { acc += weights[i]; if (u < acc) return i; }
    // Numerical right-edge (`u ≥ Σweights` from float accumulation): return the LAST NON-ZERO-weight index — a
    // zero-weight (inactive/disabled, e.g. a Mode-2 move in a Mode-1 chain) move must NEVER be selectable.
    for (let i = weights.length - 1; i >= 0; i--) if (weights[i] > 0) return i;
    return weights.length - 1;   // all-zero (cannot happen for a live selection)
}

/** `Σ weights` (the inverse-CDF scale + the log-normaliser base). */
export function sumWeights(weights: number[]): number {
    let s = 0; for (const w of weights) s += w; return s;
}

/** `log p(chosen | state) = log W_chosen − log Σ_i W_i`, computed in log space for stability. */
export function logProbOf(weights: number[], chosenIdx: number): Real {
    const logW = weights.map(w => (w > 0 ? Util.log(w) : -Infinity));
    return logW[chosenIdx] - logSumExp(logW);
}
