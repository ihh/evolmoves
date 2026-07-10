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

/** Deploy the composite as a {@link MoveTypePolicy} — `g_θ(class;x)` = the class's composite logit. */
export function makeCompositeClassHead(opts: CompositeHeadOpts): MoveTypePolicy {
    const idxOf = new Map<MoveClass, number>(opts.classOrder.map((c, i) => [c, i]));
    let cacheH: History | undefined;
    let cacheLogits: Float32Array | undefined;
    const logits = (h: History): Float32Array => {
        if (h !== cacheH) {
            cacheH = h;
            cacheLogits = moveTypeClassLogitsFromFlat(h, opts.sub, opts.flat, opts.dims, opts.config);
        }
        return cacheLogits!;
    };
    return {
        classResidual: (cls, ctx) => {
            const i = idxOf.get(cls);
            return i === undefined ? 0 : logits(ctx.history)[i];
        },
        omitSelectionCorrection: opts.omitSelectionCorrection,
    };
}
