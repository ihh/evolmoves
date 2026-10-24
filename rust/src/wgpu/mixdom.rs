//! MixDom block-likelihood sweep G[k][l][d] on the GPU (#239 WGSL tier).
//!
//! Dispatches `mixdom_block_forward.wgsl` (one thread per (domain, block-start) pair) and returns the
//! block-DP `G` upcast to f64.  The cheap inter-block Forward (`crate::models::mixdom::mixdom_inter_block_log_z`)
//! runs on the host afterwards — same GPU-does-the-DP / host-finalizes split as the SMIDE dispatcher.
//!
//! f32 on the GPU; inputs are downcast from the f64 precompute and the result upcast back.  Validated
//! against the f64 `crate::models::mixdom::mixdom_block_dp` reference by `tests/wgpu_mixdom_parity.rs` (1e-3,
//! the repo's f32 WGSL tolerance).

use crate::wgpu_host::WgpuHost;

const SHADER: &str = include_str!("../../../webgpu/kernels/wgsl/mixdom_block_forward.wgsl");

const WORKGROUP_SIZE: u32 = 64;
/// Must match `MAX_F` in the shader (the function-local `fintra`/`nf` array size).
const MAX_F: usize = 8;

/// Per-call inputs (the f64 MixDom precompute; see `crate::models::mixdom` for the flat layouts).
pub struct MixdomBlockJob<'a> {
    pub l: usize,
    pub ndom: usize,
    pub nb: usize,
    pub f_frag: usize,
    pub log_u: &'a [f64],
    pub log_breal: &'a [f64],
    pub log_broot: &'a [f64],
    pub log_ext: &'a [f64],
    pub log_notext: &'a [f64],
    pub log_frag: &'a [f64],
    pub type_real: &'a [i32],
    pub type_root: &'a [i32],
    pub profile_id: &'a [i32],
}

fn to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Run the MixDom block-DP on the GPU and return `G` (flat `(k*L+l)*ndom+d`) as f64.  `Err` on a
/// fragtype count above `MAX_F` (the shader's per-thread array bound).
pub fn mixdom_block_dp_gpu(host: &WgpuHost, job: &MixdomBlockJob<'_>) -> Result<Vec<f64>, String> {
    if job.f_frag > MAX_F {
        return Err(format!("f_frag {} exceeds shader MAX_F {}", job.f_frag, MAX_F));
    }
    let l = job.l;
    let ndom = job.ndom;
    let nb = job.nb;
    if l == 0 {
        return Ok(Vec::new());
    }
    let device = &host.device;

    let log_u = host.storage_buffer::<f32>("mixdom-logU", &to_f32(job.log_u));
    let log_breal = host.storage_buffer::<f32>("mixdom-logBreal", &to_f32(job.log_breal));
    let log_broot = host.storage_buffer::<f32>("mixdom-logBroot", &to_f32(job.log_broot));
    let log_ext = host.storage_buffer::<f32>("mixdom-logExt", &to_f32(job.log_ext));
    let log_notext = host.storage_buffer::<f32>("mixdom-logNotext", &to_f32(job.log_notext));
    let log_frag = host.storage_buffer::<f32>("mixdom-logFrag", &to_f32(job.log_frag));
    let type_real = host.storage_buffer::<i32>("mixdom-typeReal", job.type_real);
    let type_root = host.storage_buffer::<i32>("mixdom-typeRoot", job.type_root);
    let profile_id = host.storage_buffer::<i32>("mixdom-profileId", job.profile_id);
    let last_real_ws = host.empty_storage_buffer::<i32>("mixdom-lastRealWs", ndom * l * nb.max(1));
    let g_size = l * l * ndom;
    // Init G to -inf: the kernel only writes the in-range (l>=k) entries; the unwritten l<k entries
    // must read back as -inf to match the f64 reference (vec![NEG_INF]).  (They are never read by the
    // inter-block Forward, which only touches l>=k, but the element-wise parity check covers them.)
    let g_buf = host.storage_buffer::<f32>("mixdom-G", &vec![f32::NEG_INFINITY; g_size]);

    let shader = host.create_shader("mixdom-block", SHADER);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("mixdom-block-pipeline"),
        layout: None,
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[
                ("L".to_string(), l as f64),
                ("NDOM".to_string(), ndom as f64),
                ("NB".to_string(), nb as f64),
                ("F".to_string(), job.f_frag as f64),
            ]
            .iter()
            .cloned()
            .collect(),
            zero_initialize_workgroup_memory: true,
            vertex_pulling_transform: false,
        },
        cache: None,
    });

    let bgl = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mixdom-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: log_u.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: log_breal.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: log_broot.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: log_ext.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: log_notext.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: log_frag.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: type_real.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: type_root.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: profile_id.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: last_real_ws.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: g_buf.as_entire_binding() },
        ],
    });

    let n_threads = (ndom * l) as u32;
    let n_workgroups = n_threads.div_ceil(WORKGROUP_SIZE);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("mixdom-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mixdom-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(n_workgroups, 1, 1);
    }
    host.queue.submit(Some(encoder.finish()));

    let g_f32 = host.read_buffer::<f32>(&g_buf, g_size);
    Ok(g_f32.iter().map(|&v| v as f64).collect())
}
