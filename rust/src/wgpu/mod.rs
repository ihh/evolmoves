//! WebGPU dispatchers — one module per kernel.  See `webgpu-port.md`.
//!
//! Feature-gated under `gpu` along with `wgpu_host`.

pub mod dynfield;
pub mod felsenstein;
pub mod mixdom;
pub mod smide;
pub mod triad_prefix_scan;
