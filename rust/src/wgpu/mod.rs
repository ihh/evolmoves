//! WebGPU dispatchers — one module per kernel.  See `webgpu-port.md`.
//!
//! Feature-gated under `gpu` along with `wgpu_host`.

pub mod felsenstein;
pub mod smide;
pub mod triad_gap_block;
pub mod triad_prefix_scan;
