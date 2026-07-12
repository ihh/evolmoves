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
use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use selectssm::config::BidirectionalMambaConfig;
use selectssm::loader::{Linear, Store, P};
use selectssm::rng::Rng;
use selectssm::BidirectionalMamba;
use wasm_bindgen::prelude::*;

pub mod composite;
use composite::{CompositeDims, MoveTypeComposite};

/// Deterministic CPU backend (ndarray → software libm on wasm32).
type B = NdArray<f32>;
/// Autodiff wrapper for the training backward (the crux: burn autodiff compiled to wasm).
type AB = Autodiff<NdArray<f32>>;

// ---- flat-weight interchange (T2): a flat f32 vector ↔ the composite, via a synthetic safetensors Store ----

/// A parameter's flat row-major values.
fn p_values<Bk: Backend>(p: &P<Bk>) -> Vec<f32> {
    match p {
        P::R1(t) => t.clone().into_data().to_vec::<f32>().unwrap(),
        P::R2(t) => t.clone().into_data().to_vec::<f32>().unwrap(),
        P::R3(t) => t.clone().into_data().to_vec::<f32>().unwrap(),
    }
}
/// A parameter's shape.
fn p_shape<Bk: Backend>(p: &P<Bk>) -> Vec<usize> {
    match p {
        P::R1(t) => t.dims().to_vec(),
        P::R2(t) => t.dims().to_vec(),
        P::R3(t) => t.dims().to_vec(),
    }
}

/// The (name, shape) layout of the flat weight vector — from a throwaway NdArray template (shapes are
/// backend/seed-independent).  The flat vector concatenates params in this `named()` order.
fn flat_layout(dims: &CompositeDims, cfg: &BidirectionalMambaConfig) -> Vec<(String, Vec<usize>)> {
    let device = NdArrayDevice::Cpu;
    let mut rng = Rng::new(0);
    let template = MoveTypeComposite::<B>::init(dims, cfg.clone(), &mut rng, &device);
    let mut named: Vec<(String, P<B>)> = Vec::new();
    template.named(&mut named);
    named.iter().map(|(n, p)| (n.clone(), p_shape(p))).collect()
}

/// Build a `Store<Bk>` from the flat weight vector + layout by serializing to safetensors (names carry the
/// `param/` prefix the loader reads) and parsing it back — reuses `Store::from_bytes`, no selectssm change.
fn store_from_flat<Bk: Backend>(flat: &[f32], layout: &[(String, Vec<usize>)], device: Bk::Device) -> Store<Bk> {
    use safetensors::tensor::{Dtype, TensorView};
    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(layout.len());
    let mut off = 0usize;
    for (_n, shape) in layout {
        let count: usize = shape.iter().product();
        let mut b = Vec::with_capacity(count * 4);
        for &f in &flat[off..off + count] {
            b.extend_from_slice(&f.to_le_bytes());
        }
        bufs.push(b);
        off += count;
    }
    let views: Vec<(String, TensorView)> = layout
        .iter()
        .zip(bufs.iter())
        .map(|((name, shape), buf)| {
            (format!("param/{name}"), TensorView::new(Dtype::F32, shape.clone(), buf).unwrap())
        })
        .collect();
    let bytes = safetensors::serialize(views, None).expect("serialize flat weights");
    Store::from_bytes(&bytes, device)
}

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
    // Fused host forward (falls back to the generic forward for any out-of-envelope config).
    let y = model.forward_fused(x);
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
    let y = block.forward_fused(h); // (nodes, cols, d_model) — fused host forward on NdArray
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
    model.forward_fused(x).into_data().to_vec::<f32>().expect("f32 logits")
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

/// T2: the initial FLAT weight vector for the composite (seeded init → `named()`-ordered concatenation).  TS
/// holds this vector and updates it (element-wise Adam); the layout is stable for the given dims+config.
#[wasm_bindgen]
pub fn composite_init_flat(
    feat_dim: usize,
    d_model: usize,
    hidden: usize,
    n_classes: usize,
    config_json: &str,
    seed: u32,
    zero_head: bool,
) -> Vec<f32> {
    let device = NdArrayDevice::Cpu;
    let mut rng = Rng::new(seed as u64);
    let cfg: BidirectionalMambaConfig = serde_json::from_str(config_json).expect("config");
    let dims = CompositeDims { feat_dim, d_model, hidden, n_classes };
    let model = MoveTypeComposite::<B>::init(&dims, cfg, &mut rng, &device);
    let mut named: Vec<(String, P<B>)> = Vec::new();
    model.named(&mut named);
    let mut flat = Vec::new();
    for (name, p) in &named {
        let vals = p_values(p);
        // `zero_head` zeros the class head (mlp2 kernel+bias) ⇒ g_θ ≡ 0 at init ⇒ the policy STARTS at the
        // fixed-weight baseline (a clean on-policy training start), the rest of the net random-init'd.
        if zero_head && name.starts_with("mlp2") {
            flat.extend(std::iter::repeat(0.0f32).take(vals.len()));
        } else {
            flat.extend(vals);
        }
    }
    flat
}

/// T2: the composite forward from FLAT weights (deploy) → `(n_classes,)` logits.
#[wasm_bindgen]
pub fn composite_forward_flat(
    flat: &[f32],
    input: &[f32],
    nodes: usize,
    cols: usize,
    feat_dim: usize,
    d_model: usize,
    hidden: usize,
    n_classes: usize,
    config_json: &str,
) -> Vec<f32> {
    assert_eq!(input.len(), nodes * cols * feat_dim, "input length mismatch");
    let device = NdArrayDevice::Cpu;
    let cfg: BidirectionalMambaConfig = serde_json::from_str(config_json).expect("config");
    let dims = CompositeDims { feat_dim, d_model, hidden, n_classes };
    let layout = flat_layout(&dims, &cfg);
    let store = store_from_flat::<B>(flat, &layout, device);
    let model = MoveTypeComposite::<B>::load(&store, cfg);
    let x = Tensor::<B, 3>::from_data(TensorData::new(input.to_vec(), [nodes, cols, feat_dim]), &device);
    model.forward_fused(x).into_data().to_vec::<f32>().expect("f32 logits")
}

/// T2/T4: the composite WEIGHT gradient from FLAT weights — `∂(Σ dLogits·logits)/∂weights`, same flat layout as
/// the weights.  Params `require_grad` via `load`, so autodiff yields their gradients (the same engine T3
/// FD-validated on the input).  TS applies the optimizer step to `flat` using this gradient.
#[wasm_bindgen]
pub fn composite_grad_flat(
    flat: &[f32],
    input: &[f32],
    nodes: usize,
    cols: usize,
    feat_dim: usize,
    d_model: usize,
    hidden: usize,
    n_classes: usize,
    config_json: &str,
    d_logits: &[f32],
) -> Vec<f32> {
    assert_eq!(input.len(), nodes * cols * feat_dim, "input length mismatch");
    assert_eq!(d_logits.len(), n_classes, "d_logits length must be n_classes");
    let device = NdArrayDevice::Cpu;
    let cfg: BidirectionalMambaConfig = serde_json::from_str(config_json).expect("config");
    let dims = CompositeDims { feat_dim, d_model, hidden, n_classes };
    let layout = flat_layout(&dims, &cfg);
    let store = store_from_flat::<AB>(flat, &layout, device);
    let model = MoveTypeComposite::<AB>::load(&store, cfg);
    let x = Tensor::<AB, 3>::from_data(TensorData::new(input.to_vec(), [nodes, cols, feat_dim]), &device);
    let logits = model.forward(x);
    let dl = Tensor::<AB, 1>::from_data(TensorData::new(d_logits.to_vec(), [n_classes]), &device);
    let loss = (logits * dl).sum();
    let grads = loss.backward();
    let mut named: Vec<(String, P<AB>)> = Vec::new();
    model.named(&mut named);
    let mut g = Vec::new();
    for (_n, p) in &named {
        g.extend(p.grad_flat(&grads));
    }
    g
}
