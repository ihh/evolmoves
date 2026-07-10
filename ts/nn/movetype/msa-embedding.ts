/**
 * Axis-A move-type MSA embedding (`doc/plans/nn-movetype-policy.md`) — the TS entry point that ties the
 * canonical input-assembly (`msa-embedding-input.ts`, det seam) to the burn composite forward (selectssm
 * Mamba via `rust-mamba`).  Skeleton composite: `input_embed(featDim→dModel) → BidirectionalMamba(dModel) →
 * mean-pool` → a `dModel`-vector, weights init'd from a seed (deploy will load trained weights).  The readout
 * MLP + class head are the training-milestone additions on top of this embedding.
 */
import { History } from '../../history';
import { RateMatrix } from '../../submat';
import { assembleMoveTypeMambaInput } from './msa-embedding-input';
import { mambaMsaEmbedding, mambaCompositeLogits, mambaCompositeForwardFlat, BidirMambaConfig, CompositeDims } from '../../wasm/mamba-wasm';

export interface MoveTypeEmbeddingOpts {
    /** The composite model width the input is projected to (the embedding dim). */
    dModel: number;
    /** Deterministic weight-init seed (fixed per run; the deploy path loads trained weights instead). */
    seed: number;
    /** Optional block-config overrides (merged over the default). */
    config?: Partial<BidirMambaConfig>;
}

/** The default `dModel`-width block config (`chunk_size:null` ⇒ the JAX auto-default divides any `cols`). */
export function defaultMoveTypeBlockConfig(): BidirMambaConfig {
    return {
        hidden_features: 8, expansion_factor: 2, dt_rank: 2, chunk_size: null,
        complement: false, tie_in_proj: false, tie_gate: false, concatenate_fwd_rev: true,
        activation: 'silu', norm_type: 'rms', mlp_layer: false, use_complex_ssm: false,
        n_channel_groups: 1, dt_proj: true, shift_conv_size: 3,
    };
}

/**
 * The move-type MSA embedding for a history: assemble the canonical PSWM-rows tensor, then run the burn
 * composite.  Deterministic (canonical input + seeded init + deterministic ndarray→wasm forward) ⇒ a
 * canonical function of the history, the DB obligation for the (later) policy.
 */
export function moveTypeMsaEmbedding(history: History, sub: RateMatrix, opts: MoveTypeEmbeddingOpts): Float32Array {
    const mi = assembleMoveTypeMambaInput(history, sub);
    const config: BidirMambaConfig = { ...defaultMoveTypeBlockConfig(), ...(opts.config ?? {}) };
    return mambaMsaEmbedding(mi.data, mi.nodes, mi.cols, mi.featDim, opts.dModel, config, opts.seed);
}

export interface MoveTypeLogitsOpts extends MoveTypeEmbeddingOpts {
    /** readout-MLP hidden width. */
    hidden: number;
    /** the g_θ output dim = number of MoveClasses. */
    nClasses: number;
}

/** The move-type composite class logits `g_θ` (T1): assemble the canonical input, run the full composite
 *  (`input_embed → Mamba → mean-pool → readout MLP → class head`).  Deterministic + canonical (like the
 *  embedding).  Weights seeded for now; trained weights arrive with the backward (T3). */
export function moveTypeClassLogits(history: History, sub: RateMatrix, opts: MoveTypeLogitsOpts): Float32Array {
    const mi = assembleMoveTypeMambaInput(history, sub);
    const config: BidirMambaConfig = { ...defaultMoveTypeBlockConfig(), ...(opts.config ?? {}) };
    return mambaCompositeLogits(mi.data, mi.nodes, mi.cols, mi.featDim, opts.dModel, opts.hidden, opts.nClasses, config, opts.seed);
}

/** The move-type composite class logits g_θ from FLAT (deployable/trained) weights — the deploy path (T5). */
export function moveTypeClassLogitsFromFlat(
    history: History, sub: RateMatrix, flat: Float32Array, dims: CompositeDims, config?: BidirMambaConfig,
): Float32Array {
    const mi = assembleMoveTypeMambaInput(history, sub);
    const cfg: BidirMambaConfig = { ...defaultMoveTypeBlockConfig(), ...(config ?? {}) };
    return mambaCompositeForwardFlat(flat, mi.data, mi.nodes, mi.cols, dims, cfg);
}
