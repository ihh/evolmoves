//! Triad gap-block 2D Forward DP dispatcher — cooperative kernel with
//! K-way state parallelism + sequential within-row scan.  See
//! `webgpu/kernels/wgsl/gapblock_forward_rowscan.wgsl` for the design
//! rationale (Pattern B-lite per `webgpu-port.md §2.4`).
//!
//! One workgroup per d-row; one dispatch per d.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::triad_gap_block::GapStateType;
use crate::wgpu_host::WgpuHost;

const SHADER: &str =
    include_str!("../../../webgpu/kernels/wgsl/gapblock_forward_rowscan.wgsl");

const WORKGROUP_SIZE: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct DRowParams {
    pub d: u32,
}

pub struct TriadGapBlockJob<'a> {
    pub d_max: u32,
    pub s_max: u32,
    pub log_t: &'a [f32],
    pub state_type_codes: &'a [u32],
}

pub fn triad_gap_block_log_dp(
    host: &WgpuHost,
    job: &TriadGapBlockJob<'_>,
) -> Result<Vec<f32>, String> {
    let k = job.state_type_codes.len();
    if k < 2 {
        return Err("need K >= 2 (Start + End)".to_string());
    }
    if job.log_t.len() != k * k {
        return Err(format!("log_t.len() != K*K ({} != {})", job.log_t.len(), k * k));
    }
    if k as u32 > WORKGROUP_SIZE {
        return Err(format!("Pattern B caps K at {} (got {})", WORKGROUP_SIZE, k));
    }

    let device = &host.device;
    let s_max_plus_1 = job.s_max + 1;
    let dp_total = (job.d_max as usize + 1) * (s_max_plus_1 as usize) * k;
    let mut dp_init = vec![f32::from_bits(0xFF7FFFFF); dp_total];
    dp_init[0] = 0.0; // S^gap at (0, 0, 0) (state 0 = Start)
    let dp_buf = host.storage_buffer::<f32>("gap-dp", &dp_init);

    let log_t_buf = host.storage_buffer::<f32>("gap-log-t", job.log_t);
    let state_types_buf = host.storage_buffer::<u32>("gap-state-types", job.state_type_codes);

    let mut k_padded: u32 = 1;
    while k_padded < k as u32 {
        k_padded *= 2;
    }

    let shader = host.create_shader("gap-rowscan", SHADER);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gap-rowscan-pipeline"),
        layout: None,
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[
                ("K".to_string(), k as f64),
                ("K_PADDED".to_string(), k_padded as f64),
                ("S_MAX_PLUS_1".to_string(), s_max_plus_1 as f64),
                ("D_INIT".to_string(), 1.0),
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

    for d in 0..=job.d_max {
        let params = DRowParams { d };
        let params_buf = host.uniform_buffer("gap-d-params", &params);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gap-d-bg"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: log_t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: state_types_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dp_buf.as_entire_binding() },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gap-d-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gap-d-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        host.queue.submit(Some(encoder.finish()));
    }

    Ok(host.read_buffer::<f32>(&dp_buf, dp_total))
}

pub fn state_type_code(t: GapStateType) -> u32 {
    match t {
        GapStateType::Start => 0,
        GapStateType::End => 1,
        GapStateType::D => 2,
        GapStateType::I => 3,
        GapStateType::M => 4,
        GapStateType::N => 5,
    }
}

#[allow(dead_code)]
fn _device_ext_in_use(d: &wgpu::Device) {
    let _ = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8],
        usage: wgpu::BufferUsages::STORAGE,
    });
}
