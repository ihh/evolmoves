//! The axis-A move-type policy COMPOSITE (`doc/plans/nn-movetype-policy.md`, training milestone) — ONE
//! differentiable burn module: `input_embed(featDim→dModel) → BidirectionalMamba(dModel) → mean-pool →
//! readout MLP → class head → per-MoveClass logits g_θ`.
//!
//! Single-source burn (Ian): the SAME module's forward compiles to wasm for DETERMINISTIC deploy (ndarray →
//! software libm on wasm32) and, under `Autodiff<NdArray>`, gives the backward for native/wasm training.  The
//! module is generic over `B: Backend` so the two share one definition; `forward` needs `B: ScanBackend` (the
//! selectssm scan).  TS owns the RL: it hands `∂loss/∂logits` to the backward; this module never sees rewards.
use burn::tensor::activation::relu;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;
use selectssm::config::BidirectionalMambaConfig;
use selectssm::loader::{Linear, Store, P};
use selectssm::remat::ScanBackend;
use selectssm::rng::Rng;
use selectssm::BidirectionalMamba;

/// The composite's shape hyperparameters (fixed per run; must match at init/load/forward/backward).
#[derive(Clone)]
pub struct CompositeDims {
    pub feat_dim: usize,   // PSWM-rows feature dim = sub.getSize() + 1
    pub d_model: usize,    // the Mamba width the input is projected to
    pub hidden: usize,     // readout-MLP hidden width
    pub n_classes: usize,  // number of MoveClasses (the g_θ output dim)
}

pub struct MoveTypeComposite<B: Backend> {
    input_embed: Linear<B>, // feat_dim → d_model
    block: BidirectionalMamba<B>,
    mlp1: Linear<B>, // d_model → hidden
    mlp2: Linear<B>, // hidden → n_classes
}

impl<B: Backend> MoveTypeComposite<B> {
    /// From-scratch seeded init (all sub-modules via the selectssm Flax-correct initializers).
    pub fn init(dims: &CompositeDims, cfg: BidirectionalMambaConfig, rng: &mut Rng, dev: &B::Device) -> Self {
        let input_embed = Linear::init(dims.feat_dim, dims.d_model, rng, dev);
        let block = BidirectionalMamba::init(dims.d_model, cfg, rng, dev);
        let mlp1 = Linear::init(dims.d_model, dims.hidden, rng, dev);
        let mlp2 = Linear::init(dims.hidden, dims.n_classes, rng, dev);
        Self { input_embed, block, mlp1, mlp2 }
    }

    /// Load from a `Store` (built from the flat weight vector — see `lib.rs`).  `Linear::load`/
    /// `BidirectionalMamba::load` `require_grad` every param, so a loaded model trains under `Autodiff`.
    pub fn load(store: &Store<B>, cfg: BidirectionalMambaConfig) -> Self {
        let input_embed = Linear::load(store, "input_embed", true);
        let block = BidirectionalMamba::load(store, "block", cfg);
        let mlp1 = Linear::load(store, "mlp1", true);
        let mlp2 = Linear::load(store, "mlp2", true);
        Self { input_embed, block, mlp1, mlp2 }
    }

    /// Collect every parameter as `(name, P)` in a FIXED order (the flat-weight layout).  Names carry NO
    /// `param/` prefix (the `load` path adds it) — matching selectssm's `named` convention.
    pub fn named(&self, out: &mut Vec<(String, P<B>)>) {
        self.input_embed.named("input_embed", out);
        self.block.named("block", out);
        self.mlp1.named("mlp1", out);
        self.mlp2.named("mlp2", out);
    }

    /// `msa_input` = `(nodes, cols, feat_dim)` canonical PSWM-rows tensor → `(n_classes,)` logits g_θ.
    /// Mean-pool over rows(0) then cols(1) is symmetric ⇒ node/row order is immaterial (canonical).
    pub fn forward(&self, msa_input: Tensor<B, 3>) -> Tensor<B, 1>
    where
        B: ScanBackend,
    {
        let h = self.input_embed.forward(msa_input); // (nodes, cols, d_model)
        let y = self.block.forward(h); // (nodes, cols, d_model)
        let pooled = y.mean_dim(0).mean_dim(1); // (1, 1, d_model)
        let z = relu(self.mlp1.forward(pooled)); // (1, 1, hidden)
        let logits = self.mlp2.forward(z); // (1, 1, n_classes)
        let n = logits.dims()[2];
        logits.reshape([n]) // (n_classes,)
    }
}
