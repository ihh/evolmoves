/**
 * Axis-A move-type COMPOSITE class head (`doc/plans/nn-movetype-policy.md`, training T5) — the trained
 * selectssm-Mamba composite deployed as a {@link MoveTypePolicy}.  `g_θ(class; x)` = the composite's per-class
 * logit for the class (the Mamba forward on the canonical PSWM-rows of `x`), read from FLAT (trained) weights.
 *
 * The logits are MEMOISED by history identity: the runner calls `classResidual` once per active class at the
 * SAME state (+ once at the proposed state for the `Δsel` acceptance correction), so the (expensive) Mamba
 * forward runs ONCE per state.  `g_θ` is a canonical function of the state (the composite forward is bit-
 * identical under reorder + relabel — `nn-movetype-msa-embedding`), the axis-A DB obligation.
 *
 * DB-correctness is inherited from the existing policy machinery: the runner composes the REQUIRED
 * `log p(m|x') − log p(m|x)` into `kernelAccept` regardless of where `g_θ` comes from (target-law-gated by
 * `_stat_db_movetype_selection`); this only swaps the linear scalar head for the composite.
 */
import type { History } from '../../history';
import type { RateMatrix } from '../../submat';
import type { MoveClass } from '../../moves/move-descriptor';
import type { MoveTypePolicy } from './policy';
import { moveTypeClassLogitsFromFlat } from './msa-embedding';
import type { BidirMambaConfig, CompositeDims } from '../../wasm/mamba-wasm';

export interface CompositeHeadOpts {
    /** Flat composite weights (seeded or trained) — the deploy weights. */
    flat: Float32Array;
    dims: CompositeDims;
    /** The substitution model, for the Felsenstein PSWM-rows assembly. */
    sub: RateMatrix;
    /** Maps composite logit index → {@link MoveClass} (length `dims.nClasses`). */
    classOrder: MoveClass[];
    config?: BidirMambaConfig;
    /** DB-gate NEGATIVE CONTROL only (omit the `Δsel` acceptance correction). */
    omitSelectionCorrection?: boolean;
}

/**
 * A FIXED (state-INDEPENDENT) class head — the control for "does the Mamba's state-dependence earn its keep?".
 * `g_θ(class) = classLogits[class]`, a constant per class (no featurizer, no Mamba).  Because it does not depend
 * on the state, the acceptance correction `log p(m|x') − log p(m|x)` is EXACTLY 0 (not an approximation), so we
 * set `omitSelectionCorrection` — which also skips the (202 ms) featurizer query entirely.  The 3 logits are
 * trained by the SAME REINFORCE gradient `Σ_move A·(π(c) − 1[c==chosen])` accumulated directly into `classLogits`.
 * At `classLogits ≡ 0` this reduces to the uniform baseline (`p ∝ w`).
 */
export function makeFixedClassHead(classLogits: Float32Array, classOrder: MoveClass[]): MoveTypePolicy {
    const idxOf = new Map<MoveClass, number>(classOrder.map((c, i) => [c, i]));
    return {
        classResidual: (cls) => { const i = idxOf.get(cls); return i === undefined ? 0 : classLogits[i]; },
        omitSelectionCorrection: true,
    };
}

/** Deploy the composite as a {@link MoveTypePolicy} — `g_θ(class;x)` = the class's composite logit. */
export function makeCompositeClassHead(opts: CompositeHeadOpts): MoveTypePolicy {
    const idxOf = new Map<MoveClass, number>(opts.classOrder.map((c, i) => [c, i]));
    // TWO-slot cache (LRU-2).  Each MCMC iteration queries `current` (to select the move) THEN `proposed`
    // (for the `Δsel` acceptance correction) — two ALTERNATING histories.  A single slot evicts one with the
    // other every iteration, so the (202 ms Felsenstein-marginal + Mamba) forward recomputes for BOTH every
    // iter.  With two slots, `current` always hits (it equals the previous iter's `current` on a reject, or its
    // `proposed` on an accept — both retained), so only the fresh `proposed` is computed: ~2× fewer forwards.
    const cacheH: (History | undefined)[] = [undefined, undefined];
    const cacheL: (Float32Array | undefined)[] = [undefined, undefined];
    let mru = 0; // index of the most-recently-used slot
    const logits = (h: History): Float32Array => {
        if (h === cacheH[0]) { mru = 0; return cacheL[0]!; }
        if (h === cacheH[1]) { mru = 1; return cacheL[1]!; }
        const slot = mru ^ 1; // evict the LEAST-recently-used slot
        cacheH[slot] = h;
        cacheL[slot] = moveTypeClassLogitsFromFlat(h, opts.sub, opts.flat, opts.dims, opts.config);
        mru = slot;
        return cacheL[slot]!;
    };
    return {
        classResidual: (cls, ctx) => {
            const i = idxOf.get(cls);
            return i === undefined ? 0 : logits(ctx.history)[i];
        },
        omitSelectionCorrection: opts.omitSelectionCorrection,
    };
}
