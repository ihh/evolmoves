//! GPU de-risk bench: time ONE composite forward+backward on `Autodiff<Wgpu>` at the real move-type shape
//! (nodes=15, cols=369, feat_dim=21, d_model=32) — the training backprop cost that is ~1.09 s on the CPU
//! ndarray autodiff.  This tells us whether the wgpu associative-scan path is the ~50-100x we need.
//!
//!   cargo run --release --example bench_gpu --features cubecl
//!
//! (Requires a working wgpu adapter — this box's 2x RTX 2080 Ti via Vulkan.)
use burn::backend::wgpu::WgpuDevice;
use burn::backend::{Autodiff, Wgpu};
use burn::tensor::{Tensor, TensorData};
use evolmoves_mamba::composite::{CompositeDims, MoveTypeComposite};
use selectssm::config::BidirectionalMambaConfig;
use selectssm::rng::Rng;
use std::time::Instant;

type ADW = Autodiff<Wgpu>;

fn main() {
    let device = WgpuDevice::default();
    let cfg_json = r#"{"hidden_features":8,"expansion_factor":2,"dt_rank":2,"chunk_size":null,
        "complement":false,"tie_in_proj":false,"tie_gate":false,"concatenate_fwd_rev":true,
        "activation":"silu","norm_type":"rms","mlp_layer":false,"use_complex_ssm":false,
        "n_channel_groups":1,"dt_proj":true,"shift_conv_size":3}"#;
    let cfg: BidirectionalMambaConfig = serde_json::from_str(cfg_json).expect("cfg");
    let dims = CompositeDims { feat_dim: 21, d_model: 32, hidden: 16, n_classes: 3 };
    let (nodes, cols) = (15usize, 369usize);

    let mut rng = Rng::new(5);
    let model = MoveTypeComposite::<ADW>::init(&dims, cfg, &mut rng, &device);

    // Deterministic pseudo-random input (avoid an RNG dep); (nodes,cols,feat_dim).
    let n = nodes * cols * dims.feat_dim;
    let input: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.12345).sin() * 0.5 + 0.5)).collect();
    let dl = vec![0.5f32, -0.3, -0.2];

    let one_bwd = |warmup: bool| -> f64 {
        let x = Tensor::<ADW, 3>::from_data(TensorData::new(input.clone(), [nodes, cols, dims.feat_dim]), &device)
            .require_grad();
        let t = Instant::now();
        let logits = model.forward(x.clone());
        let dlt = Tensor::<ADW, 1>::from_data(TensorData::new(dl.clone(), [dims.n_classes]), &device);
        let loss = (logits * dlt).sum();
        let grads = loss.backward();
        // Force GPU sync by materialising the input grad (blocks until the backward actually runs).
        let g = x.grad(&grads).expect("input grad");
        let _ = g.into_data().to_vec::<f32>().expect("f32");
        let s = t.elapsed().as_secs_f64();
        if warmup { 0.0 } else { s }
    };

    // Warmup (kernel compilation / pipeline cache).
    for _ in 0..3 { let _ = one_bwd(true); }
    let iters = 20;
    let mut tot = 0.0;
    let mut worst = 0.0f64;
    for _ in 0..iters {
        let s = one_bwd(false);
        tot += s;
        if s > worst { worst = s; }
    }
    println!(
        "GPU fwd+bwd @ (nodes={nodes}, cols={cols}, feat={}, d_model={}): {:.1} ms/call (mean over {iters}), worst {:.1} ms  [CPU ndarray ref = 1090 ms]",
        dims.feat_dim, dims.d_model, tot / iters as f64 * 1000.0, worst * 1000.0
    );
}
