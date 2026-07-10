//! Isolated wasm-bindgen surface for the selectssm `BidirectionalMamba` forward — the Mamba half
//! of the axis-A move-type MSA-embedding featurizer (`doc/plans/nn-movetype-policy.md`).
//!
//! TS orchestrates (Ian, 2026-07-10): EvolMoves assembles the per-node aligned marginal-PSWM rows
//! in TS (`felsenstein-marginals.ts:computeColumnNodeMarginals`, already on the det seam) and mean-
//! pools in TS; this crate is called for the Mamba forward ONLY.  It lives in a SEPARATE crate from
//! the core `evolmoves` kernel so burn's dependency tree never bloats the everywhere-loaded kernel
//! wasm.
//!
//! DETERMINISM: the deterministic path is the `ndarray` backend compiled to wasm32, where burn's
//! elementwise transcendentals resolve to the software `libm` (the same mechanism as EvolMoves'
//! `Util.*` seam) ⇒ bit-identical across engines.  selectssm's forward is RNG-free and pure given
//! loaded weights; pin `scan_algo = Hillis` (the config default) for a run-to-run-stable reduction
//! order.  `wgpu` is deliberately NOT built here — that is the fast/non-bit-exact tier (like WGSL).
use burn::backend::ndarray::NdArrayDevice;
use burn::backend::{Autodiff, NdArray};
use burn::tensor::{Tensor, TensorData};
use selectssm::config::BidirectionalMambaConfig;
use selectssm::loader::{Linear, Store};
use selectssm::rng::Rng;
use selectssm::BidirectionalMamba;
use wasm_bindgen::prelude::*;

mod composite;
use composite::{CompositeDims, MoveTypeComposite};

/// Deterministic CPU backend (ndarray → software libm on wasm32).
type B = NdArray<f32>;
/// Autodiff wrapper for the training backward (the crux: burn autodiff compiled to wasm).
type AB = Autodiff<NdArray<f32>>;

/// Run the bidirectional Mamba forward.
///
/// * `weights` — safetensors bytes (the JAX/burn param export).
/// * `prefix` — param-name prefix inside the store (`""` for a top-level export).
/// * `config_json` — a serialized [`BidirectionalMambaConfig`].
/// * `input` — row-major `(b, l, d)` f32 (rows = nodes, l = alignment columns, d = input features).
///
/// Returns the row-major `(b, l, d_out)` output.  Panics (a loud bug signal, per the project rule)
/// on a malformed config / missing param / shape mismatch.
#[wasm_bindgen]
pub fn bidir_forward(
    weights: &[u8],
    prefix: &str,
    config_json: &str,
    input: &[f32],
    b: usize,
    l: usize,
    d: usize,
) -> Vec<f32> {
    assert_eq!(input.len(), b * l * d, "input length {} != b*l*d = {}", input.len(), b * l * d);
    let device = NdArrayDevice::Cpu;
    let store = Store::<B>::from_bytes(weights, device);
    let cfg: BidirectionalMambaConfig =
        serde_json::from_str(config_json).expect("parse BidirectionalMambaConfig");
    let model = BidirectionalMamba::<B>::load(&store, prefix, cfg);
    let x = Tensor::<B, 3>::from_data(TensorData::new(input.to_vec(), [b, l, d]), &device);
    let y = model.forward(x);
    y.into_data().to_vec::<f32>().expect("f32 output")
}

/// The axis-A move-type MSA-embedding composite (skeleton): `input_embed (featDim→dModel) →
/// BidirectionalMamba(dModel) → mean-pool over (rows, cols) → a `dModel`-vector`.
///
/// `input` = row-major `(nodes, cols, featDim)` (the canonical PSWM-rows tensor from
/// `ts/nn/movetype/msa-embedding-input.ts`).  Weights are init'd from `seed` (deterministic — same
/// `input`+`seed`+`config` ⇒ bit-identical embedding); the DEPLOY path will load TRAINED weights
/// instead, but the seeded-init forward is what the skeleton's determinism/invariance gates exercise.
/// `config_json` is a `BidirectionalMambaConfig` at width `d_model` (pass `chunk_size:null` for the
/// JAX auto-default so it divides any `cols`).  Mean-pool is symmetric ⇒ node/row order is immaterial.
#[wasm_bindgen]
pub fn msa_embedding(
    input: &[f32],
    nodes: usize,
    cols: usize,
    feat_dim: usize,
    d_model: usize,
    config_json: &str,
    seed: u32,
) -> Vec<f32> {
    assert_eq!(input.len(), nodes * cols * feat_dim, "input length mismatch");
    let device = NdArrayDevice::Cpu;
    let mut rng = Rng::new(seed as u64);
    let input_embed = Linear::<B>::init(feat_dim, d_model, &mut rng, &device);
    let cfg: BidirectionalMambaConfig =
        serde_json::from_str(config_json).expect("parse BidirectionalMambaConfig");
    let block = BidirectionalMamba::<B>::init(d_model, cfg, &mut rng, &device);
    let x = Tensor::<B, 3>::from_data(TensorData::new(input.to_vec(), [nodes, cols, feat_dim]), &device);
    let h = input_embed.forward(x); // (nodes, cols, d_model)
    let y = block.forward(h); // (nodes, cols, d_model)
    // Mean-pool over rows (dim 0) then cols (dim 1) → (1, 1, d_model), symmetric over both axes.
    let pooled = y.mean_dim(0).mean_dim(1);
    pooled.into_data().to_vec::<f32>().expect("f32 embedding")
}

/// The full move-type composite forward (T1): `(nodes,cols,featDim)` canonical PSWM-rows → `(n_classes,)`
/// class logits `g_θ`, via `input_embed → BidirectionalMamba → mean-pool → readout MLP → class head`.  Weights
/// init'd from `seed` (deterministic); the safetensors-weight + backward wasm entries come in T2/T3.
#[wasm_bindgen]
pub fn composite_forward_seed(
    input: &[f32],
    nodes: usize,
    cols: usize,
    feat_dim: usize,
    d_model: usize,
    hidden: usize,
    n_classes: usize,
    config_json: &str,
    seed: u32,
) -> Vec<f32> {
    assert_eq!(input.len(), nodes * cols * feat_dim, "input length mismatch");
    let device = NdArrayDevice::Cpu;
    let mut rng = Rng::new(seed as u64);
    let cfg: BidirectionalMambaConfig =
        serde_json::from_str(config_json).expect("parse BidirectionalMambaConfig");
    let dims = CompositeDims { feat_dim, d_model, hidden, n_classes };
    let model = MoveTypeComposite::<B>::init(&dims, cfg, &mut rng, &device);
    let x = Tensor::<B, 3>::from_data(TensorData::new(input.to_vec(), [nodes, cols, feat_dim]), &device);
    model.forward(x).into_data().to_vec::<f32>().expect("f32 logits")
}

/// The composite BACKWARD (T3 crux): `∂(Σ d_logits·logits)/∂input`, via burn autodiff compiled to wasm.
/// This proves the autodiff pipeline (forward→backward→grad extraction in wasm) is correct — FD-gated in TS by
/// perturbing the input.  The training path (T4) reuses the SAME engine for the WEIGHT gradients (params are
/// leaves like the input), so a correct input-grad validates the pipeline the trainer depends on.  Returns the
/// row-major `(nodes,cols,feat_dim)` input gradient.
#[wasm_bindgen]
pub fn composite_input_grad_seed(
    input: &[f32],
    nodes: usize,
    cols: usize,
    feat_dim: usize,
    d_model: usize,
    hidden: usize,
    n_classes: usize,
    config_json: &str,
    seed: u32,
    d_logits: &[f32],
) -> Vec<f32> {
    assert_eq!(input.len(), nodes * cols * feat_dim, "input length mismatch");
    assert_eq!(d_logits.len(), n_classes, "d_logits length must be n_classes");
    let device = NdArrayDevice::Cpu;
    let mut rng = Rng::new(seed as u64);
    let cfg: BidirectionalMambaConfig =
        serde_json::from_str(config_json).expect("parse BidirectionalMambaConfig");
    let dims = CompositeDims { feat_dim, d_model, hidden, n_classes };
    let model = MoveTypeComposite::<AB>::init(&dims, cfg, &mut rng, &device);
    let x = Tensor::<AB, 3>::from_data(TensorData::new(input.to_vec(), [nodes, cols, feat_dim]), &device)
        .require_grad();
    let logits = model.forward(x.clone()); // (n_classes,)
    let dl = Tensor::<AB, 1>::from_data(TensorData::new(d_logits.to_vec(), [n_classes]), &device);
    let loss = (logits * dl).sum();
    let grads = loss.backward();
    x.grad(&grads).expect("input gradient").into_data().to_vec::<f32>().expect("f32 grad")
}
