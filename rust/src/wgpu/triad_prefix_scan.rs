//! Hillis-Steele log-semiring matrix prefix-scan dispatcher.
//!
//! Composes `L` S×S log-semiring matrices into `L` cumulative products
//! `prefix[p] = M[0] @ M[1] @ ... @ M[p]` in `O(log L)` parallel
//! passes.  See `webgpu/kernels/wgsl/triad_prefix_scan.wgsl`.
//!
//! The dispatcher is matrix-source-agnostic.  EvolMoves's triad
//! 1D Forward consumes the result by reading the last matrix's
//! Start-state row at the End column; that step lives on the host
//! and is independent of this kernel.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_host::WgpuHost;

const SHADER: &str =
    include_str!("../../../webgpu/kernels/wgsl/triad_prefix_scan.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct ScanParams {
    pub l: u32,
    pub stride: u32,
}

/// Run the prefix scan on `mats_in` (flat `L × S × S` row-major).
/// Returns `prefix` (same shape): `prefix[p]` = `M[0] @ ... @ M[p]`.
///
/// `s` is the matrix dimension; passed as a compile-time override at
/// pipeline-create time.  `mats_in.len()` must equal `l * s * s`.
pub fn matrix_prefix_scan_log(
    host: &WgpuHost,
    mats_in: &[f32],
    l: u32,
    s: u32,
) -> Result<Vec<f32>, String> {
    let ss = (s as usize) * (s as usize);
    let expected = (l as usize) * ss;
    if mats_in.len() != expected {
        return Err(format!(
            "mats_in.len() != l*s*s ({} != {})",
            mats_in.len(),
            expected
        ));
    }
    if l == 0 {
        return Ok(Vec::new());
    }

    let device = &host.device;
    let buf_a = host.storage_buffer::<f32>("scan-A", mats_in);
    let buf_b = host.storage_buffer::<f32>("scan-B", mats_in); // initialise B = A so the first pass's `copy` branch works

    let shader = host.create_shader("triad-prefix-scan", SHADER);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("triad-prefix-scan-pipeline"),
        layout: None,
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[("S".to_string(), s as f64)]
                .iter()
                .cloned()
                .collect(),
            zero_initialize_workgroup_memory: true,
            vertex_pulling_transform: false,
        },
        cache: None,
    });
    let bind_group_layout = pipeline.get_bind_group_layout(0);

    // Ping-pong: at pass k (stride = 2^k), read from src, write to dst.
    // After log2(l) passes, the result is in whichever buffer was last
    // the write-dest.
    let n_passes = {
        let mut k = 0;
        let mut p = 1u32;
        while p < l {
            p *= 2;
            k += 1;
        }
        k.max(1)
    };

    let mut src_is_a = true;
    let mut stride: u32 = 1;
    for _ in 0..n_passes {
        let (src, dst) = if src_is_a { (&buf_a, &buf_b) } else { (&buf_b, &buf_a) };
        let params = ScanParams { l, stride };
        let params_buf = host.uniform_buffer("scan-params", &params);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scan-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: src.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: dst.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params_buf.as_entire_binding() },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scan-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scan-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(l, 1, 1);
        }
        host.queue.submit(Some(encoder.finish()));

        src_is_a = !src_is_a;
        stride *= 2;
    }

    let final_buf = if src_is_a { &buf_a } else { &buf_b };
    Ok(host.read_buffer::<f32>(final_buf, expected))
}

#[allow(dead_code)]
fn _device_ext_in_use(d: &wgpu::Device) {
    let _ = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8],
        usage: wgpu::BufferUsages::STORAGE,
    });
}
