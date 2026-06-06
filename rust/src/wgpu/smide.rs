//! SMIDE 2D Forward DP dispatcher — Pattern B (cooperative row-scan
//! with intra-row Hillis-Steele scan for the affine I-recurrence).
//!
//! One workgroup per row, dispatched LX times.  Workgroup size 256
//! (hard-coded — webgpu-port.md §6 lists this as the typical
//! `maxComputeInvocationsPerWorkgroup` cap; supports sequences up to
//! LY = 255).  Longer sequences require multi-workgroup row partitioning
//! (deferred — see webgpu-port.md §2.2 trade-offs).
//!
//! Implements the odds-ratio emission convention: `log_match[i, j]` is
//! supplied by the host (= log Σ_k x_odds[i, k] + y[j, k]), and the
//! host adds `log_del_total + log_ins_total` to the final internal
//! forward to recover the total log Forward.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_host::WgpuHost;

const SHADER_ROWSCAN: &str =
    include_str!("../../../webgpu/kernels/wgsl/smide_forward_rowscan.wgsl");

const WORKGROUP_SIZE: u32 = 256;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct RowParams {
    pub i: u32,
    /// #158: 0 ⇒ full envelope (the kernel skips all mask reads); 1 ⇒ gate on
    /// the envmask buffer.  The native path runs full-envelope only, so 0.
    pub use_mask: u32,
}

/// Per-call inputs to `smide_log_forward_internal`.
pub struct SmideJob<'a> {
    /// Ancestor sequence length.
    pub lx: u32,
    /// Descendant sequence length.
    pub ly: u32,
    /// Flat 5×5 SMIDE log-transition matrix (row-major).
    pub log_trans: &'a [f32],
    /// Flat `lx × ly` log-match emissions: entry `[i * ly + j]` =
    /// `log Σ_k x_odds[i, k] + y[j, k]`.  Host-precomputed.
    pub log_match: &'a [f32],
}

/// Run the Pattern B SMIDE Forward DP on the GPU and return the
/// per-state internal log-forward at the final cell:
/// `(F[LX, LY, M], F[LX, LY, I], F[LX, LY, D])`.  Caller adds the
/// `M/I/D → E` transitions + `log_del_total + log_ins_total` to recover
/// the total log Forward.
///
/// Errors: returns `Err(...)` on buffer-size mismatch or if `ly + 1 >
/// 256` (the Pattern B hard cap).
pub fn smide_log_forward_internal(
    host: &WgpuHost,
    job: &SmideJob<'_>,
) -> Result<(f32, f32, f32), String> {
    if job.log_trans.len() != 25 {
        return Err(format!("log_trans.len() != 25 ({})", job.log_trans.len()));
    }
    // log_match has shape Lx × Ly; when either is 0, the kernel never
    // reads it and the buffer can be any size ≥ 1 (wgpu rejects
    // zero-sized buffers).  When both are positive, exact match
    // required.
    let log_match_expected = (job.lx as usize) * (job.ly as usize);
    if log_match_expected > 0 && job.log_match.len() != log_match_expected {
        return Err(format!(
            "log_match.len() != lx*ly ({} != {})",
            job.log_match.len(),
            log_match_expected
        ));
    }
    if log_match_expected == 0 && job.log_match.is_empty() {
        return Err("log_match must be ≥ 1 element (wgpu rejects zero-sized buffers)".to_string());
    }
    if job.ly + 1 > WORKGROUP_SIZE {
        return Err(format!(
            "Pattern B caps LY at {} (got {}); use Pattern A for longer sequences",
            WORKGROUP_SIZE - 1,
            job.ly
        ));
    }

    let device = &host.device;

    // DP buffer initialised to NEG_INF.  Layout: (LX+1) * (LY+1) * 3.
    let neg_inf = f32::from_bits(0xFF7FFFFF); // -3.4028235e+38, same as the WGSL NEG_INF
    let dp_size = (job.lx as usize + 1) * (job.ly as usize + 1) * 3;
    let dp_init: Vec<f32> = vec![neg_inf; dp_size];
    let dp_buf = host.storage_buffer::<f32>("smide-dp", &dp_init);

    let log_trans_buf = host.storage_buffer::<f32>("smide-log-trans", job.log_trans);
    let log_match_buf = host.storage_buffer::<f32>("smide-log-match", job.log_match);
    // #158: full-envelope native path ⇒ use_mask=0; a 3-elem dummy envmask
    // the kernel never reads (wgpu rejects zero-sized buffers).
    let envmask_buf = host.storage_buffer::<u32>("smide-envmask", &[0u32, 0u32, 0u32]);

    // Compile the kernel with override constants LX, LY, LY_PADDED.
    // LY_PADDED = next pow2 ≥ LY+1, capped at 256.
    let mut ly_padded: u32 = 1;
    while ly_padded < job.ly + 1 {
        ly_padded *= 2;
    }
    if ly_padded < 1 {
        ly_padded = 1;
    }
    let shader = host.create_shader("smide-rowscan", SHADER_ROWSCAN);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("smide-rowscan-pipeline"),
        layout: None,
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[
                ("LX".to_string(), job.lx as f64),
                ("LY".to_string(), job.ly as f64),
                ("LY_PADDED".to_string(), ly_padded as f64),
            ]
            .iter()
            .cloned()
            .collect(),
            zero_initialize_workgroup_memory: true,
            vertex_pulling_transform: false,
        },
        cache: None,
    });

    let bind_group_layout = pipeline.get_bind_group_layout(0);

    // Dispatch one workgroup per row.  Start at i=0 so the kernel
    // can populate row-0 I states (F[0, j, I] = S→I cascading via the
    // scan); rows i >= 1 then have valid F[0, j-1, I] reads when the
    // M state at (i, j) traverses I → M from row i-1.
    for i in 0..=job.lx {
        let params = RowParams { i, use_mask: 0 };
        let params_buf = host.uniform_buffer("smide-row-params", &params);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smide-row-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: log_trans_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: log_match_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: envmask_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("smide-row-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smide-row-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // One workgroup of WORKGROUP_SIZE threads — covers j ∈ [0, LY] (≤ 255).
            pass.dispatch_workgroups(1, 1, 1);
        }
        host.queue.submit(Some(encoder.finish()));
    }

    let dp = host.read_buffer::<f32>(&dp_buf, dp_size);
    let last = (job.lx as usize) * (job.ly as usize + 1) * 3 + (job.ly as usize) * 3;
    Ok((dp[last], dp[last + 1], dp[last + 2]))
}

// Silence unused-import lint on DeviceExt; the wgpu_host helpers used
// here re-export it transitively.
#[allow(dead_code)]
fn _device_ext_in_use(d: &wgpu::Device) {
    let _ = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8],
        usage: wgpu::BufferUsages::STORAGE,
    });
}
