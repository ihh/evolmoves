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
import { createRequire } from 'module';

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
    composite_init_flat(
        featDim: number, dModel: number, hidden: number, nClasses: number, config_json: string, seed: number,
        zeroHead: boolean,
    ): Float32Array;
    composite_forward_flat(
        flat: Float32Array, input: Float32Array, nodes: number, cols: number, featDim: number,
        dModel: number, hidden: number, nClasses: number, config_json: string,
    ): Float32Array;
    composite_grad_flat(
        flat: Float32Array, input: Float32Array, nodes: number, cols: number, featDim: number,
        dModel: number, hidden: number, nClasses: number, config_json: string, dLogits: Float32Array,
    ): Float32Array;
}

/** Composite shape hyperparameters (must match at init/forward/grad). */
export interface CompositeDims { featDim: number; dModel: number; hidden: number; nClasses: number; }

let mod: MambaWasm | undefined;

/** Lazily load the Node wasm module (memoised).  Throws in a browser (v1).  Works under BOTH CommonJS (jest)
 *  and ES modules (`tsx`/node) — the wasm-pack `--target nodejs` pkg is CommonJS, so we build a `require`
 *  anchored at the repo root (`process.cwd()`, which is the package root under both jest and `tsx` run from
 *  root).  This deliberately avoids `import.meta` (a syntax error under the CJS transpiler) and a runtime
 *  `require` (undefined under ESM). */
function getMambaWasm(): MambaWasm {
    if (mod) return mod;
    if (typeof window !== 'undefined') throw new Error('mamba-wasm: browser loading is a v1 follow-up (Node only)');
    const req = createRequire(process.cwd() + '/package.json');
    mod = req('./rust-mamba/pkg/evolmoves_mamba.js') as MambaWasm;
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

// ---- flat-weight interchange (T2): TS holds the flat weight vector; burn does forward + weight-grad ----

/** The initial FLAT weight vector (seeded init).  TS holds + updates it (element-wise optimizer).
 *  `zeroHead` zeros the class head (mlp2) ⇒ `g_θ≡0` at init ⇒ the policy starts at the fixed-weight baseline. */
export function mambaCompositeInitFlat(
    d: CompositeDims, config: BidirMambaConfig, seed: number, zeroHead = false,
): Float32Array {
    return getMambaWasm().composite_init_flat(d.featDim, d.dModel, d.hidden, d.nClasses, JSON.stringify(config), seed, zeroHead);
}

/** The composite forward from flat weights (deploy) → `nClasses` logits g_θ. */
export function mambaCompositeForwardFlat(
    flat: Float32Array, input: Float32Array, nodes: number, cols: number, d: CompositeDims, config: BidirMambaConfig,
): Float32Array {
    return getMambaWasm().composite_forward_flat(
        flat, input, nodes, cols, d.featDim, d.dModel, d.hidden, d.nClasses, JSON.stringify(config));
}

/** The composite WEIGHT gradient `∂(Σ dLogits·logits)/∂weights` (same flat layout).  TS steps the optimizer. */
export function mambaCompositeGradFlat(
    flat: Float32Array, input: Float32Array, nodes: number, cols: number, d: CompositeDims,
    config: BidirMambaConfig, dLogits: Float32Array,
): Float32Array {
    return getMambaWasm().composite_grad_flat(
        flat, input, nodes, cols, d.featDim, d.dModel, d.hidden, d.nClasses, JSON.stringify(config), dLogits);
}
