/**
 * Host-agnostic loader for the isolated selectssm `BidirectionalMamba` wasm module
 * (`rust-mamba/`), the Mamba half of the axis-A move-type MSA-embedding featurizer.
 *
 * Kept SEPARATE from the core kernel wasm (`ts/wasm/wasm-loader.ts` → `rust/pkg`) so burn's heavy
 * dependency tree never bloats the everywhere-loaded kernel binary — this module is pulled in only
 * when the move-type policy featurizer runs.  Deterministic (ndarray → software libm on wasm32);
 * `wgpu` is deliberately not built.
 *
 * v1: Node only (`require` the wasm-pack `--target nodejs` build).  A browser (`--target web`)
 * variant loads via `initBrowserWasm`-style async instantiation — a named follow-up, mirroring the
 * core loader's Node/browser split.
 */

/** The bidirectional-Mamba config the wasm forward deserializes (mirrors selectssm's
 *  `BidirectionalMambaConfig`). */
export interface BidirMambaConfig {
    hidden_features: number;
    expansion_factor: number;
    dt_rank: number;
    /** `null` ⇒ the JAX auto-default `largest_factor_up_to(sqrt(K·L), L)` (divides any sequence length). */
    chunk_size: number | null;
    complement?: boolean;
    tie_in_proj?: boolean;
    tie_gate?: boolean;
    concatenate_fwd_rev?: boolean;
    activation?: string;
    norm_type?: string;
    mlp_layer?: boolean;
    use_complex_ssm?: boolean;
    n_channel_groups?: number;
    dt_proj?: boolean;
    shift_conv_size?: number;
}

interface MambaWasm {
    bidir_forward(
        weights: Uint8Array, prefix: string, config_json: string,
        input: Float32Array, b: number, l: number, d: number,
    ): Float32Array;
    msa_embedding(
        input: Float32Array, nodes: number, cols: number, featDim: number, dModel: number,
        config_json: string, seed: number,
    ): Float32Array;
    composite_forward_seed(
        input: Float32Array, nodes: number, cols: number, featDim: number, dModel: number,
        hidden: number, nClasses: number, config_json: string, seed: number,
    ): Float32Array;
    composite_input_grad_seed(
        input: Float32Array, nodes: number, cols: number, featDim: number, dModel: number,
        hidden: number, nClasses: number, config_json: string, seed: number, dLogits: Float32Array,
    ): Float32Array;
}

let mod: MambaWasm | undefined;

/** Lazily load the Node wasm module (memoised).  Throws in a browser (v1). */
function getMambaWasm(): MambaWasm {
    if (mod) return mod;
    if (typeof window !== 'undefined') throw new Error('mamba-wasm: browser loading is a v1 follow-up (Node only)');
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const { createRequire } = require('module');
    const req = createRequire(__filename);
    mod = req('../../rust-mamba/pkg/evolmoves_mamba.js') as MambaWasm;
    return mod;
}

/**
 * Bidirectional Mamba forward: `input` row-major `(b, l, d)` (rows = nodes, l = columns, d = input
 * features) → row-major `(b, l, dOut)`.  `weights` = safetensors bytes; `prefix` = param-name
 * prefix (`''` for a top-level export).
 */
export function bidirMambaForward(
    weights: Uint8Array, config: BidirMambaConfig, input: Float32Array,
    b: number, l: number, d: number, prefix = '',
): Float32Array {
    return getMambaWasm().bidir_forward(weights, prefix, JSON.stringify(config), input, b, l, d);
}

/**
 * The move-type MSA-embedding composite: the canonical `(nodes, cols, featDim)` PSWM-rows tensor →
 * `input_embed(featDim→dModel) → BidirectionalMamba(dModel) → mean-pool` → a `dModel`-vector.  Weights
 * are init'd from `seed` (deterministic; the DEPLOY path will load trained weights).  `config` is a
 * `dModel`-width `BidirMambaConfig` (use `chunk_size:null` for the auto-default).
 */
export function mambaMsaEmbedding(
    input: Float32Array, nodes: number, cols: number, featDim: number, dModel: number,
    config: BidirMambaConfig, seed: number,
): Float32Array {
    return getMambaWasm().msa_embedding(input, nodes, cols, featDim, dModel, JSON.stringify(config), seed);
}

/**
 * The full move-type composite forward (T1): the canonical PSWM-rows tensor → `nClasses` class logits `g_θ`,
 * via `input_embed → BidirectionalMamba → mean-pool → readout MLP → class head`.  Weights seeded (deterministic);
 * safetensors weights + the backward come in T2/T3.
 */
export function mambaCompositeLogits(
    input: Float32Array, nodes: number, cols: number, featDim: number,
    dModel: number, hidden: number, nClasses: number, config: BidirMambaConfig, seed: number,
): Float32Array {
    return getMambaWasm().composite_forward_seed(
        input, nodes, cols, featDim, dModel, hidden, nClasses, JSON.stringify(config), seed);
}

/** The composite BACKWARD (T3): `∂(Σ dLogits·logits)/∂input` via burn autodiff-in-wasm — the autodiff-pipeline
 *  correctness gate (FD-checkable by perturbing the input). Returns the `(nodes,cols,featDim)` input gradient. */
export function mambaCompositeInputGrad(
    input: Float32Array, nodes: number, cols: number, featDim: number,
    dModel: number, hidden: number, nClasses: number, config: BidirMambaConfig, seed: number, dLogits: Float32Array,
): Float32Array {
    return getMambaWasm().composite_input_grad_seed(
        input, nodes, cols, featDim, dModel, hidden, nClasses, JSON.stringify(config), seed, dLogits);
}
