/**
 * Axis-A move-type CLASS HEAD (`doc/plans/nn-movetype-policy.md`, M-A2) — the learned residual `g_θ(class; x)`
 * wired as a {@link import('./policy').MoveTypePolicy} `classResidual`.
 *
 * v1 (this file) is a LINEAR head on the canonical graph-level state features
 * ({@link import('./features').extractMoveTypeStateFeatures}): `g_θ(class; x) = w_class · features(x)`, one
 * weight vector per {@link MoveClass}.  This is the class-head analog of the axis-C linear residual — the
 * simplest deployable, trainable head; the Mamba/GCN per-node featurizer (richer inputs, same head shape) is
 * the M-A2(b) refinement.  **All-zero (or an empty weight map) ⇒ `g_θ≡0` ⇒ bit-identical to the fixed-weight
 * runner** (the selection distribution is `p ∝ w`, the `Δsel` correction is 0).
 *
 * DB-safety: the head is a deterministic, canonical function of the STATE (the featurizer is invariance-gated),
 * so `p(m|x)` is well-defined and the move-type selection ratio is exact — `train == deploy`.
 */
import type { Real } from '../../mathutil';
import type { History } from '../../history';
import type { MoveClass } from '../../moves/move-descriptor';
import type { MoveTypePolicy } from './policy';
import { extractMoveTypeFeatures, moveTypeFeatureDim } from './features';

/** Options selecting the feature set the head consumes (must match at train + deploy). */
export interface ClassHeadOpts {
    omitSelectionCorrection?: boolean;
    /** When set, append the compositional sequence embedding (the dataset descriptor) to the features. */
    alphabetSize?: number;
}

/** Per-class linear weights over the feature vector (length {@link moveTypeFeatureDim}). */
export type ClassHeadWeights = Map<MoveClass, Float32Array>;

/** `g_θ(class; x) = w_class · features(x)`; 0 for a class with no weight vector.  `features` is the caller's
 *  (memoised) state vector, so this is a pure dot product. */
export function classLogit(cls: MoveClass, features: Float32Array, weights: ClassHeadWeights): Real {
    const w = weights.get(cls);
    if (w === undefined) return 0;
    let s = 0;
    const n = Math.min(w.length, features.length);
    for (let i = 0; i < n; i++) s += w[i] * features[i];
    return s;
}

/**
 * Build a deployable {@link MoveTypePolicy} from linear class-head weights.  The state features are memoised by
 * history identity, so the featurizer runs ONCE per state even though the runner calls `classResidual` once per
 * active class (all at the same history) + once at the proposed state (the `Δsel` correction).  Empty / all-zero
 * weights ⇒ `classResidual≡0` ⇒ bit-identical.
 */
export function makeLinearClassHead(
    weights: ClassHeadWeights, opts?: ClassHeadOpts,
): MoveTypePolicy {
    let cacheH: History | undefined;
    let cacheF: Float32Array | undefined;
    const feat = (h: History): Float32Array => {
        if (h !== cacheH) { cacheH = h; cacheF = extractMoveTypeFeatures(h, { alphabetSize: opts?.alphabetSize }); }
        return cacheF!;
    };
    return {
        classResidual: (cls, ctx) => (weights.has(cls) ? classLogit(cls, feat(ctx.history), weights) : 0),
        omitSelectionCorrection: opts?.omitSelectionCorrection,
    };
}

/** Convenience: a zeroed weight vector matching the featurizer's dim (trainable-from-scratch ⇒ bit-identical). */
export function zeroClassWeights(opts?: { alphabetSize?: number }): Float32Array {
    return new Float32Array(moveTypeFeatureDim(opts));
}
