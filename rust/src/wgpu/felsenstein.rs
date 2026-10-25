//! Felsenstein pruning WGSL dispatcher.
//!
//! Loads `webgpu/kernels/wgsl/felsenstein_upward.wgsl` and
//! `felsenstein_root_pswm.wgsl` and dispatches them in tree-postorder.
//! Produces an `f32` per-column log-prob.  Caller compares against the
//! f64 reference at `atol ≈ 1e-3` per `webgpu-port.md §4`.
//!
//! Linear-space arithmetic with per-row rescaling (matches subby's
//! `upward_step.wgsl`); the log of the accumulated rescale factor is
//! tracked in a separate `logNormU` buffer and combined with the
//! equilibrium-weighted root profile in the final pass.
//!
//! Pattern note: Felsenstein is embarrassingly parallel across MSA
//! columns; one workgroup of 64 threads per column, dispatched
//! `ceil(C / 64)` times.  No cooperative scan needed.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::wgpu_host::WgpuHost;

std::thread_local! {
    /// INC-O6g probe (OFF by default ⇒ production path byte-identical): when set, the next
    /// `felsenstein_log_col_prob` call records `[upload_ms, compute_ms, readback_ms]` — isolating the
    /// irreducible GPU COMPUTE (the resident-engine ceiling: a resident design eliminates the per-call
    /// upload, so if compute alone already loses to the CPU peel, no resident architecture can win).
    /// Enabling it adds ONE extra `device.poll(Wait)` to separate compute from readback.
    static FELS_TIMING_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FELS_TIMING_OUT: std::cell::Cell<[f64; 3]> = const { std::cell::Cell::new([0.0; 3]) };
}

/// INC-O6g probe: enable/disable per-call phase timing on this thread.  Probe-only (see `FELS_TIMING_ON`).
pub fn set_fels_phase_timing(on: bool) {
    FELS_TIMING_ON.with(|c| c.set(on));
}

/// INC-O6g probe: read the last recorded `[upload_ms, compute_ms, readback_ms]`.
pub fn fels_phase_timing() -> [f64; 3] {
    FELS_TIMING_OUT.with(|c| c.get())
}

const SHADER_UPWARD: &str = include_str!("../../../webgpu/kernels/wgsl/felsenstein_upward.wgsl");
const SHADER_ROOT_PSWM: &str =
    include_str!("../../../webgpu/kernels/wgsl/felsenstein_root_pswm.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct UpwardParams {
    pub c: u32,
    pub a: u32,
    pub child: u32,
    pub parent: u32,
    /// Site-class block size; must match the WGSL kernel's Params.  The
    /// native path is single-class, so this is always `a` (one block); the
    /// mixture-capable WGSL path is the TS dispatcher (ts/webgpu/dispatchers).
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct RootPswmParams {
    pub c: u32,
    pub a: u32,
}

/// Per-call inputs for `felsenstein_log_col_prob`.
pub struct FelsensteinJob<'a> {
    /// Alphabet size (e.g. 4 for DNA).
    pub alphabet_size: u32,
    /// Number of nodes; node indices in `[0, n_nodes)`.
    pub n_nodes: u32,
    /// Number of MSA columns.
    pub n_columns: u32,
    /// Root node id.  Used by the dispatcher to verify the postorder
    /// puts the root last; the WGSL root-pswm shader reads at the
    /// per-column subtree root from `col_subtree_roots[]` instead.
    pub root: u32,
    /// Per-column subtree root.  `col_subtree_roots[c]` is the node at
    /// which the column's log-prob should be read out — typically the
    /// chain root, but for MSA columns missing the root this is the
    /// highest node whose subtree contains the column's present nodes
    /// (see `ts/tree.ts:SubtreeRoot`).  Length `n_columns`.
    pub col_subtree_roots: &'a [u32],
    /// Equilibrium prior, length `alphabet_size`.
    pub log_pi: &'a [f32],
    /// Postorder traversal: `postorder[k]` is the k-th node to visit.
    /// Must include the root LAST.  Length ≤ n_nodes.
    pub postorder: &'a [u32],
    /// `parent_of[c]` is the parent of node c, or u32::MAX if c is the
    /// root.  Length n_nodes.
    pub parent_of: &'a [u32],
    /// Branch sub-matrices, ROW-MAJOR `n_nodes × A × A`: entry
    /// `[c * A * A + b * A + j]` = `exp(Q · ℓ)[b, j]` for the branch
    /// from `parent_of[c]` to `c`.  Root entry ignored.  LINEAR space.
    pub sub_matrix_per_child: &'a [f32],
    /// Initial per-node likelihood, ROW-MAJOR `n_nodes × n_columns × A`:
    /// leaves with observation get one-hot at the observed symbol;
    /// every other cell = 1.0 (multiplicative identity for the
    /// linear-space accumulator).  Length `n_nodes * n_columns * A`.
    pub init_likelihood: &'a [f32],
}

/// Run the Felsenstein DP on the GPU and return the per-column log
/// probability `logProb[c] = logNormU[root, c] + log Σ_b π_b ·
/// likelihood[root, c, b]`.
///
/// Returns `Err(...)` if any buffer-size check fails.  The caller is
/// responsible for catching no-GPU via `wgpu_host()` returning `None`.
pub fn felsenstein_log_col_prob(
    host: &WgpuHost,
    job: &FelsensteinJob<'_>,
) -> Result<Vec<f32>, String> {
    let a = job.alphabet_size as usize;
    let r = job.n_nodes as usize;
    let c = job.n_columns as usize;

    if job.log_pi.len() != a {
        return Err(format!("log_pi.len() != A ({} != {})", job.log_pi.len(), a));
    }
    if job.parent_of.len() != r {
        return Err(format!(
            "parent_of.len() != n_nodes ({} != {})",
            job.parent_of.len(),
            r
        ));
    }
    if job.sub_matrix_per_child.len() != r * a * a {
        return Err(format!(
            "sub_matrix_per_child.len() != n_nodes*A*A ({} != {})",
            job.sub_matrix_per_child.len(),
            r * a * a
        ));
    }
    if job.init_likelihood.len() != r * c * a {
        return Err(format!(
            "init_likelihood.len() != n_nodes*n_columns*A ({} != {})",
            job.init_likelihood.len(),
            r * c * a
        ));
    }
    if job.col_subtree_roots.len() != c {
        return Err(format!(
            "col_subtree_roots.len() != n_columns ({} != {})",
            job.col_subtree_roots.len(),
            c
        ));
    }

    // GPU resources -------------------------------------------------
    let device = &host.device;

    let timing_on = FELS_TIMING_ON.with(|c| c.get());
    let t0 = timing_on.then(std::time::Instant::now);

    // Robustness guard: the largest buffer (init_likelihood = n_nodes·n_columns·A f32) is bound as a storage
    // buffer, so it must fit BOTH the device's max_buffer_size (creation) AND the (smaller)
    // max_storage_buffer_binding_size (bind-group creation — 128 MB default, the one that actually fires
    // first).  A big alignment can exceed either — return Err so the caller (`log_sub_history`) falls back to
    // the CPU peel instead of letting wgpu PANIC.
    let init_bytes = (job.init_likelihood.len() as u64).saturating_mul(4);
    let lim = device.limits();
    let max_buf = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size as u64);
    if init_bytes > max_buf {
        return Err(format!(
            "fels init buffer {init_bytes} B > device buffer/binding limit {max_buf} B — CPU fallback"
        ));
    }

    let likelihood_buf = host.storage_buffer::<f32>("fels-likelihood", job.init_likelihood);
    let log_norm_u_buf = host.empty_storage_buffer::<f32>("fels-logNormU", r * c);
    let log_pi_buf = host.storage_buffer::<f32>("fels-logPi", job.log_pi);
    let col_sr_buf = host.storage_buffer::<u32>("fels-col-sr", job.col_subtree_roots);

    // Per-child sub-matrix uploads.  One buffer per child node.
    // (A single big buffer + dynamic offsets would require 256-byte
    // alignment per WebGPU spec; cleaner to just upload separate
    // A*A buffers.)  Root entry is uploaded but unused.
    let mut sub_matrix_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(r);
    for child in 0..r {
        let slice = &job.sub_matrix_per_child[child * a * a..(child + 1) * a * a];
        sub_matrix_bufs.push(host.storage_buffer::<f32>(
            "fels-subMatrix",
            slice,
        ));
    }

    // O6b: the compute pipelines (WGSL shaders) are compiled ONCE per process and cached, not recompiled
    // every call (shader compile + pipeline creation is ~ms; the old per-call recompile dominated the
    // dispatch cost).  The static OnceLock is never dropped (teardown-safe, like the host singleton).
    let pipes = felsenstein_pipelines(host);
    let workgroups = (c as u32 + 63) / 64;

    // The shader expects subMatrix to be A*A (one branch's worth), bound per-node below.
    // Build every upward pass's params buffer + bind group UP FRONT (kept alive through the single submit).
    let upward_bgl = pipes.upward.get_bind_group_layout(0);
    let mut upward_params_bufs: Vec<wgpu::Buffer> = Vec::new();
    let mut upward_bgs: Vec<wgpu::BindGroup> = Vec::new();
    for &node in job.postorder {
        if job.parent_of[node as usize] == u32::MAX {
            continue; // root has no incoming branch
        }
        let parent = job.parent_of[node as usize];
        let params = UpwardParams {
            c: job.n_columns,
            a: job.alphabet_size,
            child: node,
            parent,
            block_size: job.alphabet_size, // native path is single-class (one block)
        };
        let params_buf = host.uniform_buffer("fels-upward-params", &params);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fels-upward-bg"),
            layout: &upward_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sub_matrix_bufs[node as usize].as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 2, resource: likelihood_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: log_norm_u_buf.as_entire_binding() },
            ],
        });
        upward_params_bufs.push(params_buf);
        upward_bgs.push(bind_group);
    }

    // Root PSWM outputs + bind group.
    let log_col_prob_buf = host.empty_storage_buffer::<f32>("fels-logColProb", c);
    let log_root_pswm_buf = host.empty_storage_buffer::<f32>("fels-logRootPSWM", c * a);
    let root_params = RootPswmParams { c: job.n_columns, a: job.alphabet_size };
    let root_params_buf = host.uniform_buffer("fels-root-pswm-params", &root_params);
    let root_bgl = pipes.root.get_bind_group_layout(0);
    let root_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fels-root-pswm-bg"),
        layout: &root_bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: root_params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: likelihood_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: log_norm_u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: log_pi_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: col_sr_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: log_col_prob_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: log_root_pswm_buf.as_entire_binding() },
        ],
    });

    // O6b: record ALL upward passes (postorder) + the root pass into ONE command encoder → ONE submit
    // (was one submit per node).  Consecutive compute passes in a single submission carry an implicit
    // memory barrier, so each node's pass sees its children's writes to `likelihood_buf`/`log_norm_u_buf`
    // — the postorder child→parent data dependency is preserved exactly (same result as the old N-submit
    // path; re-gated by o6a_gpu_log_sub_matches_cpu_and_is_deterministic).
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("fels-batched-encoder"),
    });
    for bg in &upward_bgs {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fels-upward-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.upward);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("fels-root-pswm-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.root);
        pass.set_bind_group(0, &root_bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
    let t_setup = timing_on.then(std::time::Instant::now);
    host.queue.submit(Some(encoder.finish()));
    // INC-O6g probe: an extra poll to isolate compute from readback (OFF ⇒ not added ⇒ production path
    // unchanged; the single sync then happens inside read_buffer as before).
    let t_compute = if timing_on {
        host.device.poll(wgpu::Maintain::Wait);
        Some(std::time::Instant::now())
    } else {
        None
    };

    let out = host.read_buffer::<f32>(&log_col_prob_buf, c);

    if timing_on {
        let t0 = t0.unwrap();
        let ts = t_setup.unwrap();
        let tc = t_compute.unwrap();
        let upload = (ts - t0).as_secs_f64() * 1e3;
        let compute = (tc - ts).as_secs_f64() * 1e3;
        let readback = (std::time::Instant::now() - tc).as_secs_f64() * 1e3;
        FELS_TIMING_OUT.with(|c| c.set([upload, compute, readback]));
    }

    Ok(out)
}

/// INC-O6b: process-wide cache of the two Felsenstein compute pipelines.  The WGSL shaders are static, so
/// they are compiled + the pipelines built ONCE (on the first dispatch) and reused — avoiding a per-call
/// shader recompile.  Never dropped (a `static` OnceLock), which is also teardown-safe (cf. the host).
struct FelsensteinPipelines {
    upward: wgpu::ComputePipeline,
    root: wgpu::ComputePipeline,
}

fn felsenstein_pipelines(host: &WgpuHost) -> &'static FelsensteinPipelines {
    static PIPES: std::sync::OnceLock<FelsensteinPipelines> = std::sync::OnceLock::new();
    PIPES.get_or_init(|| {
        let device = &host.device;
        let upward_shader = host.create_shader("fels-upward", SHADER_UPWARD);
        let upward = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fels-upward-pipeline"),
            layout: None,
            module: &upward_shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let root_shader = host.create_shader("fels-root-pswm", SHADER_ROOT_PSWM);
        let root = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fels-root-pswm-pipeline"),
            layout: None,
            module: &root_shader,
            entry_point: "main",
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        FelsensteinPipelines { upward, root }
    })
}

// Silence the unused-import warning when bytemuck::Pod is imported
// only at module level (clippy false-positive in some rustc versions).
#[allow(dead_code)]
const _: () = {
    let _: Option<UpwardParams> = None;
    let _: Option<RootPswmParams> = None;
};

// We need DeviceExt for create_buffer_init via wgpu_host helpers but
// don't import it here directly.  Suppress the unused-import lint at
// crate level instead.
const _: fn() = || {
    let _: Option<&dyn Fn(&wgpu::Device)> = None;
    // Reference DeviceExt to keep the use line live in tests below.
    let _ = wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[],
        usage: wgpu::BufferUsages::STORAGE,
    };
};
// Reference DeviceExt to avoid the unused-import lint on the bare
// `use wgpu::util::DeviceExt;` above.
#[allow(dead_code)]
fn _device_ext_in_use(d: &wgpu::Device) {
    let _ = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8],
        usage: wgpu::BufferUsages::STORAGE,
    });
}
