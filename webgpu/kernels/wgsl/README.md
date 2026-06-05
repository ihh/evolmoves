# WGSL shaders for EvolMoves WebGPU port

Shader source files consumed by all three hosts (browser
`navigator.gpu`, Node `webgpu` npm wrapping Dawn, and Rust `wgpu`
crate).  See `doc/plans/webgpu-port.md` for the host architecture and
dispatching plan.

| File                              | Kernel                                                | Adapted from                                                            |
|-----------------------------------|-------------------------------------------------------|-------------------------------------------------------------------------|
| `logmath.wgsl`                    | `logaddexp` + `NEG_INF` constants                     | `~/machineboss/js/webgpu/shaders/logmath.wgsl`                          |
| `felsenstein_upward.wgsl`         | One step of upward Felsenstein pruning (per child)    | `~/subby/subby/webgpu/shaders/upward_step.wgsl`                         |
| `felsenstein_root_pswm.wgsl`      | Root PSWM + log-column-prob extraction                | New (small companion to `felsenstein_upward.wgsl`)                      |
| `smide_forward_wavefront.wgsl`    | SMIDE 5-state Pair-HMM Forward (Pattern A wavefront)  | `~/machineboss/js/webgpu/shaders/wavefront-forward.wgsl`                |
| `triad_gap_block_wavefront.wgsl`  | Triad gap-block 2D Forward (Pattern A wavefront, smaller K, dummy alphabet) | adapted from `smide_forward_wavefront.wgsl` per webgpu-port.md §2.4 |

## Out of scope for this build

- Triad 1D Forward (`triad_prefix_scan.wgsl` per webgpu-port §2.3) —
  deferred until the TKF92 / Triad transition construction is ported
  to Rust (rust-port §13 step 2).
- Pattern B (cooperative row-scan) variants for SMIDE / gap-block —
  webgpu-port §2.2 recommends starting with Pattern A and migrating
  only after profiling.
- Host dispatchers (browser / Node / Rust) — webgpu-port §3.  The
  shaders are usable from any of the three hosts via standard `wgpu` /
  `webgpu` APIs; integration is the follow-on task.

## Conventions

- All log-space arithmetic uses `f32` with `NEG_INF =
  -3.402823466e+38f` as the saturating sentinel.  Match the host's
  f64 reference values within `atol ≈ 1e-3` per webgpu-port §4.
- Per-row max rescaling (Felsenstein) and `NEG_INF` guards in
  logaddexp (SMIDE) are the two precision-tiering patterns; both
  are proven in machineboss and subby production.
- The DB-sensitive M-H acceptance ratio should NOT route through the
  f32 GPU path.  Use the Rust+WASM f64 path for those sites.  See
  webgpu-port §5.
