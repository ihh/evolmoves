//! WebGPU host harness for the WGSL kernels in `../webgpu/kernels/wgsl/`.
//!
//! Loads each shader as a string (via `include_str!` from the workspace
//! root), instantiates a `wgpu::Device`, caches `ComputePipeline`s, and
//! exposes helpers for buffer creation + dispatch + readback.
//!
//! Skip-on-no-GPU policy: `WgpuHost::try_new()` returns `None` when no
//! GPU adapter is available; callers (parity tests) skip the test
//! gracefully instead of failing CI on agents without a GPU.
//!
//! Feature-gated under `gpu`.  Wasm-pack builds exclude this module.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Owns the WebGPU device + queue.  One per process; create with
/// `WgpuHost::try_new()` and then reuse across kernel calls.
pub struct WgpuHost {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    // Keep the Instance alive for the whole process.  wgpu's Device/Queue reference the Vulkan ICD through
    // the Instance; dropping the Instance while the Device outlives it (as the OnceLock singleton does) leaves
    // the NVIDIA Vulkan loader's process-exit teardown pointing at freed instance state → SIGSEGV-on-exit even
    // though all compute + readback completed correctly.  Retaining it fixes the teardown ordering.
    pub _instance: wgpu::Instance,
}

impl WgpuHost {
    /// Attempt to request a GPU adapter.  Returns `None` if no adapter
    /// is available (typical in CI without GPU passthrough); callers
    /// should `match` on `None` and `return` to skip the test.
    pub fn try_new() -> Option<Self> {
        pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await?;
            // Raise the storage-buffer-per-stage cap to what the adapter supports (default is 8;
            // the MixDom block-DP kernel binds 11).  Only RAISES the cap — other kernels (≤3
            // buffers) are unaffected.
            let mut limits = wgpu::Limits::default();
            let supported = adapter.limits();
            limits.max_storage_buffers_per_shader_stage = supported
                .max_storage_buffers_per_shader_stage
                .max(limits.max_storage_buffers_per_shader_stage);
            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("evolmoves-wgpu"),
                        required_features: wgpu::Features::empty(),
                        required_limits: limits,
                        memory_hints: wgpu::MemoryHints::default(),
                    },
                    None,
                )
                .await
                .ok()?;
            Some(WgpuHost { device, queue, _instance: instance })
        })
    }

    /// Build a `ShaderModule` from a `&str` WGSL source.  Caller chooses
    /// the label for debugging.
    pub fn create_shader(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
    }

    /// Build a storage buffer pre-loaded with `data`, with USAGE
    /// = STORAGE | COPY_SRC | COPY_DST so callers can read back.
    pub fn storage_buffer<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Build a uniform buffer holding `data`.  USAGE = UNIFORM | COPY_DST.
    pub fn uniform_buffer<T: Pod>(&self, label: &str, data: &T) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Build an empty storage buffer of `n` `T` elements zero-initialised.
    pub fn empty_storage_buffer<T: Pod + Zeroable>(&self, label: &str, n: usize) -> wgpu::Buffer {
        let zeroed: Vec<T> = vec![T::zeroed(); n];
        self.storage_buffer(label, &zeroed)
    }

    /// Read back a storage buffer to host memory.  Blocks the calling
    /// thread on `pollster::block_on(map_async)`.
    pub fn read_buffer<T: Pod>(&self, buf: &wgpu::Buffer, n: usize) -> Vec<T> {
        let size = (n * std::mem::size_of::<T>()) as wgpu::BufferAddress;
        // Need a staging buffer with MAP_READ.
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit(Some(encoder.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).expect("readback channel send")
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .expect("readback channel recv")
            .expect("buffer map_async failed");
        let data = slice.get_mapped_range();
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        out
    }
}

/// Process-wide singleton.  The first parity test that needs a GPU
/// calls `wgpu_host()`; subsequent ones reuse it.  Returns `None` once
/// and caches that — no per-test retry.
pub fn wgpu_host() -> Option<&'static WgpuHost> {
    static HOST: OnceLock<Option<WgpuHost>> = OnceLock::new();
    HOST.get_or_init(WgpuHost::try_new).as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test: confirm we can stand up a wgpu device and execute a
    /// trivial copy kernel.  Skips silently when no GPU is present.
    #[test]
    fn wgpu_host_can_run_an_identity_kernel() {
        let host = match wgpu_host() {
            Some(h) => h,
            None => {
                eprintln!("No GPU adapter available; skipping wgpu identity test.");
                return;
            }
        };

        // Trivial identity shader: copy input[gid] to output[gid].
        let source = r#"
            @group(0) @binding(0) var<storage, read>       input:  array<f32>;
            @group(0) @binding(1) var<storage, read_write> output: array<f32>;

            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) gid: vec3u) {
                let n = arrayLength(&input);
                let i = gid.x;
                if (i >= n) { return; }
                output[i] = input[i] * 2.0;
            }
        "#;

        let input: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let in_buf = host.storage_buffer::<f32>("identity-in", &input);
        let out_buf = host.empty_storage_buffer::<f32>("identity-out", input.len());

        let shader = host.create_shader("identity", source);
        let pipeline = host
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("identity-pipeline"),
                layout: None,
                module: &shader,
                entry_point: "main",
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        let bind_group_layout = pipeline.get_bind_group_layout(0);
        let bind_group = host.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("identity-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = host
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("identity-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("identity-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(((input.len() + 63) / 64) as u32, 1, 1);
        }
        host.queue.submit(Some(encoder.finish()));

        let out: Vec<f32> = host.read_buffer(&out_buf, input.len());
        for i in 0..input.len() {
            assert!(
                (out[i] - input[i] * 2.0).abs() < 1e-6,
                "identity kernel mismatch at {}: got {}, expected {}",
                i, out[i], input[i] * 2.0,
            );
        }
    }
}
