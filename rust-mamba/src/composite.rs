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
        self.head(y)
    }

    /// BATCHED forward for GPU training throughput: `x = (B, nodes, cols, feat_dim)` → `(B, n_classes)`
    /// logits, ONE per batch item.  Folds `B` into the block's leading (nodes) batch axis — exact because
    /// every Mamba/Linear op is per-(batch-row) independent — then regroups by `B` before pooling so each
    /// item's mean-pool stays PER-MOVE (never mixing items).  All `B` items share the same (nodes, cols).
    /// At `B=1` this is algebraically identical to [`Self::forward`] on the single `(nodes,cols,feat)`.
    pub fn forward_batched(&self, x: Tensor<B, 4>) -> Tensor<B, 2>
    where
        B: ScanBackend,
    {
        let [bsz, nodes, cols, feat] = x.dims();
        // (B, nodes, cols, feat) -> (B*nodes, cols, feat): fold B into the block's batch axis.
        let x3 = x.reshape([bsz * nodes, cols, feat]);
        let h = self.input_embed.forward(x3); // (B*nodes, cols, d_model)
        let y = self.block.forward(h); // (B*nodes, cols, d_model)
        let d_model = y.dims()[2];
        // Regroup by B, then mean-pool over (nodes, cols) per item.
        let y4 = y.reshape([bsz, nodes, cols, d_model]);
        // mean over nodes(1) then cols(2) -> (B, 1, 1, d_model) -> (B, 1, d_model).
        // Keep a length-1 middle axis so the readout Linears (which take (B, L, in)) apply per item.
        let pooled = y4.mean_dim(1).mean_dim(2).reshape([bsz, 1, d_model]); // (B, 1, d_model)
        let z = relu(self.mlp1.forward(pooled)); // (B, 1, hidden)
        let logits = self.mlp2.forward(z); // (B, 1, n_classes)
        let n_classes = logits.dims()[2];
        logits.reshape([bsz, n_classes]) // (B, n_classes)
    }

    /// The tail shared by [`Self::forward`] and the NdArray fast path: mean-pool → readout MLP →
    /// class head.  (Factored out so the fused inference forward can reuse it verbatim.)
    fn head(&self, y: Tensor<B, 3>) -> Tensor<B, 1> {
        let pooled = y.mean_dim(0).mean_dim(1); // (1, 1, d_model)
        let z = relu(self.mlp1.forward(pooled)); // (1, 1, hidden)
        let logits = self.mlp2.forward(z); // (1, 1, n_classes)
        let n = logits.dims()[2];
        logits.reshape([n]) // (n_classes,)
    }
}

impl MoveTypeComposite<burn::backend::NdArray<f32>> {
    /// Fused inference forward on the concrete `NdArray<f32>` backend: the Mamba block runs
    /// through selectssm's fused host loop (`BidirectionalMamba::forward_fused`), eliminating the
    /// generic block's per-op tensor allocations on CPU/wasm.  The `input_embed` linear and the
    /// readout head are cheap per-op work already, so only the block is fused.  Algebraically
    /// identical to [`Self::forward`] (fused block matches the generic block to f32 tolerance);
    /// used only by the deterministic deploy entries, never by the Autodiff training path.
    pub fn forward_fused(
        &self,
        msa_input: Tensor<burn::backend::NdArray<f32>, 3>,
    ) -> Tensor<burn::backend::NdArray<f32>, 1> {
        let h = self.input_embed.forward(msa_input); // (nodes, cols, d_model)
        let y = self.block.forward_fused(h); // (nodes, cols, d_model)
        self.head(y)
    }
}
