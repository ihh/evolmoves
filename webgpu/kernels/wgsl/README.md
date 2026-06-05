# WGSL shaders for EvolMoves WebGPU port

Shader source files consumed by all three hosts (browser
`navigator.gpu`, Node `webgpu` npm wrapping Dawn, and Rust `wgpu`
crate).  See `doc/plans/webgpu-port.md` for the host architecture and
dispatching plan.

| File                              | Kernel                                                                       | Adapted from                                                            |
|-----------------------------------|------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| `logmath.wgsl`                    | `logaddexp` + `NEG_INF` constants                                            | `~/machineboss/js/webgpu/shaders/logmath.wgsl`                          |
| `felsenstein_upward.wgsl`         | One step of upward Felsenstein pruning (per child)                           | `~/subby/subby/webgpu/shaders/upward_step.wgsl`                         |
| `felsenstein_root_pswm.wgsl`      | Root PSWM + log-column-prob extraction                                       | New (small companion to `felsenstein_upward.wgsl`)                      |
| `smide_forward_rowscan.wgsl`      | SMIDE 5-state Pair-HMM Forward (Pattern B cooperative row-scan + Hillis-Steele intra-row scan) | machineboss-adapted; benchmark-validated faster than wavefront |
| `gapblock_forward_rowscan.wgsl`   | Triad gap-block 2D Forward (Pattern B; dummy alphabet)                       | dummy-alphabet variant of `smide_forward_rowscan.wgsl`                  |
| `triad_prefix_scan.wgsl`          | Triad 1D Hillis-Steele log-semiring matrix prefix scan                       | machineboss-adapted                                                     |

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

## History

Pattern A wavefront SMIDE / gap-block shaders existed previously
(`smide_forward_wavefront.wgsl`, `triad_gap_block_wavefront.wgsl`).
Benchmark evidence showed Pattern B (cooperative row-scan with
intra-row Hillis-Steele scan of the affine I-recurrence) is faster
on the SMIDE workload sizes we care about (max(Lx, Ly) ≥ 64), so the
wavefront variants were deleted before any production wiring.  See
`doc/plans/webgpu-port.md` §2.2.
