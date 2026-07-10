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
use burn::backend::NdArray;
use burn::tensor::{Tensor, TensorData};
use selectssm::config::BidirectionalMambaConfig;
use selectssm::loader::Store;
use selectssm::BidirectionalMamba;
use wasm_bindgen::prelude::*;

/// Deterministic CPU backend (ndarray → software libm on wasm32).
type B = NdArray<f32>;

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
