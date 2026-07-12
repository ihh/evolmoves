//! BATCHED GPU throughput de-risk: time ONE batched forward+backward on `Autodiff<Wgpu>` for B
//! independent move-type items sharing the same (nodes=15, cols=369, feat_dim=21) shape.  The
//! question: does folding B moves into one dispatch amortize the ~144 ms single fwd+bwd down to a
//! few ms/item?  Reports ms/call and ms/ITEM at B ∈ {1,8,32,64,128,256} (skipping any that OOM).
//!
//!   cargo run --release --example bench_batched_gpu --features gpu
//!
//! Also sanity-checks that forward_batched(B=1) matches the single forward on CPU ndarray.
use burn::backend::ndarray::NdArrayDevice;
use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, NdArray, Wgpu};
use burn::tensor::{Tensor, TensorData};
use evolmoves_mamba::composite::{CompositeDims, MoveTypeComposite};
use selectssm::config::BidirectionalMambaConfig;
use selectssm::rng::Rng;
use std::panic::AssertUnwindSafe;
use std::time::Instant;

type ADW = Autodiff<Wgpu>;

fn cfg_json() -> &'static str {
    // Shrunk model (exp=1, N=4) + the actual GPU scan kernel (cubecl) — the GPU-training config.
    r#"{"hidden_features":4,"expansion_factor":1,"dt_rank":2,"chunk_size":null,
        "complement":false,"tie_in_proj":false,"tie_gate":false,"concatenate_fwd_rev":true,
        "activation":"silu","norm_type":"rms","mlp_layer":false,"use_complex_ssm":false,
        "n_channel_groups":1,"dt_proj":true,"shift_conv_size":3,"scan_algo":"cubecl"}"#
}

fn dims() -> CompositeDims {
    CompositeDims { feat_dim: 21, d_model: 32, hidden: 16, n_classes: 3 }
}

/// Deterministic pseudo-random f32 sequence (avoid an RNG dep for input data).
fn pseudo(n: usize, phase: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.12345 + phase).sin() * 0.5 + 0.5).collect()
}

fn sanity_b1_matches() {
    // On CPU ndarray (no wgpu needed): forward_batched(B=1) must equal the single forward.
    let cfg: BidirectionalMambaConfig = serde_json::from_str(cfg_json()).expect("cfg");
    let d = dims();
    let dev = NdArrayDevice::default();
    let (nodes, cols) = (15usize, 369usize);
    let mut rng = Rng::new(5);
    let model = MoveTypeComposite::<NdArray<f32>>::init(&d, cfg, &mut rng, &dev);

    let n = nodes * cols * d.feat_dim;
    let data = pseudo(n, 0.0);
    let x3 = Tensor::<NdArray<f32>, 3>::from_data(
        TensorData::new(data.clone(), [nodes, cols, d.feat_dim]),
        &dev,
    );
    let single = model.forward(x3).into_data().to_vec::<f32>().expect("f32");

    let x4 = Tensor::<NdArray<f32>, 4>::from_data(
        TensorData::new(data, [1, nodes, cols, d.feat_dim]),
        &dev,
    );
    let batched = model.forward_batched(x4).into_data().to_vec::<f32>().expect("f32");

    assert_eq!(single.len(), batched.len());
    let mut max_rel = 0.0f32;
    for (a, b) in single.iter().zip(batched.iter()) {
        let rel = (a - b).abs() / a.abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!(
        "SANITY forward_batched(B=1) vs forward: single={single:?} batched={batched:?} max_rel={max_rel:.2e}"
    );
    assert!(max_rel < 1e-4, "forward_batched(B=1) diverges from forward: max_rel={max_rel:.2e}");
}

fn main() {
    sanity_b1_matches();

    let device = WgpuDevice::default();
    let cfg: BidirectionalMambaConfig = serde_json::from_str(cfg_json()).expect("cfg");
    let d = dims();
    let (nodes, cols) = (15usize, 369usize);

    let mut rng = Rng::new(5);
    let model = MoveTypeComposite::<ADW>::init(&d, cfg, &mut rng, &device);

    println!(
        "\nBATCHED GPU fwd+bwd @ (nodes={nodes}, cols={cols}, feat={}, d_model={}) [single baseline ~144 ms]:",
        d.feat_dim, d.d_model
    );
    println!("{:>6}  {:>10}  {:>10}  {:>10}", "B", "ms/call", "ms/item", "speedup");

    // Grad sumabs-per-item baseline — DERIVED from the B=1 run (which always fits), so the OOM-
    // corruption gate is config-agnostic (a partial/failed backward returns garbage or all-zeros
    // that breaks the linear sumabs∝B scaling; a stale hardcoded value would false-flag every row
    // under a different model config).
    let mut ref_sumabs_per_item: Option<f64> = None;
    let mut baseline_ms_item: Option<f64> = None;

    for &bsz in &[1usize, 8, 32, 64, 80, 96, 112, 128, 256] {
        eprintln!("=== BEGIN B={bsz} ===");
        // Build B items of pseudo-random input, each with a distinct phase.
        let per = nodes * cols * d.feat_dim;
        let mut data = Vec::with_capacity(bsz * per);
        for b in 0..bsz {
            data.extend(pseudo(per, b as f32 * 0.777));
        }
        // Per-item upstream grad d_logits (B, n_classes).
        let dl: Vec<f32> = (0..bsz * d.n_classes)
            .map(|i| [0.5f32, -0.3, -0.2][i % d.n_classes])
            .collect();

        // Returns (elapsed_s, grad_sumabs, all_finite).
        let run = |warmup: bool| -> (f64, f64, bool) {
            let x = Tensor::<ADW, 4>::from_data(
                TensorData::new(data.clone(), [bsz, nodes, cols, d.feat_dim]),
                &device,
            )
            .require_grad();
            let t = Instant::now();
            let logits = model.forward_batched(x.clone()); // (B, n_classes)
            let dlt = Tensor::<ADW, 2>::from_data(
                TensorData::new(dl.clone(), [bsz, d.n_classes]),
                &device,
            );
            let loss = (logits * dlt).sum();
            let grads = loss.backward();
            // Force GPU sync by materializing the input grad (blocks until the backward runs).
            let g = x.grad(&grads).expect("input grad");
            let gv = g.into_data().to_vec::<f32>().expect("f32");
            let s = t.elapsed().as_secs_f64();
            let sumabs: f64 = gv.iter().map(|&v| v.abs() as f64).sum();
            let finite = gv.iter().all(|v| v.is_finite());
            if warmup {
                (0.0, sumabs, finite)
            } else {
                (s, sumabs, finite)
            }
        };

        // Catch OOM / device errors so one big batch doesn't abort the sweep.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            for _ in 0..3 {
                let _ = run(true);
            }
            let iters = 10;
            let mut tot = 0.0;
            let mut last_sumabs = 0.0;
            let mut all_finite = true;
            for _ in 0..iters {
                let (s, sa, fin) = run(false);
                tot += s;
                last_sumabs = sa;
                all_finite &= fin;
            }
            (tot / iters as f64, last_sumabs, all_finite)
        }));

        match result {
            Ok((mean_s, sumabs, finite)) => {
                let ms_call = mean_s * 1000.0;
                let ms_item = ms_call / bsz as f64;
                // B=1 always fits: adopt it as the per-item baseline (both for validity and speedup).
                if bsz == 1 {
                    if finite {
                        ref_sumabs_per_item = Some(sumabs);
                        baseline_ms_item = Some(ms_item);
                    }
                }
                // Validity: the grad must match the expected linear scaling (no OOM corruption).
                let expected = ref_sumabs_per_item.unwrap_or(sumabs) * bsz as f64;
                let rel = (sumabs - expected).abs() / expected.max(1e-9);
                let valid = finite && rel < 0.05;
                let flag = if valid { "" } else { "  <-- OOM-CORRUPTED (grad mismatch)" };
                let speedup = baseline_ms_item.map(|b| b / ms_item).unwrap_or(1.0);
                eprintln!("    B={bsz} grad sumabs={sumabs:.2} expected~{expected:.2} valid={valid}");
                println!("{bsz:>6}  {ms_call:>10.1}  {ms_item:>10.2}  {speedup:>9.1}x{flag}");
            }
            Err(_) => {
                println!("{bsz:>6}  {:>10}  {:>10}  {:>10}", "OOM/ERR", "-", "-");
            }
        }
    }
}
