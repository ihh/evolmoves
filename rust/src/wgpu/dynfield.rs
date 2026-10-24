//! Dynfield moment-matching field-pruning WGSL dispatcher (LF-6 WGSL f32 tier;
//! `\secref{tkfdp-dynfield}`).
//!
//! Loads `webgpu/kernels/wgsl/dynfield_mm_prune.wgsl` and runs it on the GPU via wgpu, returning the
//! single f32 block log-likelihood upcast to f64.  The per-(class,field) matrix exponentials
//! `branch_p` are precomputed host-side (TS mathjs `expm` / the Rust f64 precompute in tests); this
//! kernel is pure arithmetic over the flat tables — the same `DynfieldInputs` layout the f64
//! `crate::models::dynfield::dynfield_mm_kernel` consumes (see `crate::models::dynfield` / `dynfield-kernel.ts`).
//!
//! Single-invocation kernel (`@workgroup_size(1)`): the node loop is inherently sequential (children
//! before parents) and the per-block work is tiny, so one thread does the whole prune.  The kernel's
//! compile-time caps (MAX_L=MAX_A=MAX_M=8, MAX_NODES=64) bound the on-chip scratch; the dispatcher
//! checks the job stays within them.
//!
//! f32 on the GPU, inputs downcast from the f64 precompute, result upcast back.  Validated against the
//! f64 `crate::models::dynfield::dynfield_mm_kernel` reference by `tests/wgpu_dynfield_parity.rs` (atol 1e-3,
//! the repo's f32 WGSL tolerance after the per-node Felsenstein log-rescale).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::models::dynfield::DynfieldInputs;
use crate::wgpu_host::WgpuHost;

const SHADER: &str = include_str!("../../../webgpu/kernels/wgsl/dynfield_mm_prune.wgsl");

// Mirror the WGSL compile-time caps (`dynfield_mm_prune.wgsl`).
const MAX_L: usize = 8;
const MAX_A: usize = 8;
const MAX_M: usize = 8;
const MAX_NODES: usize = 64;

/// The uniform `Dims` block — must match the WGSL `struct Dims` field order exactly.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
struct Dims {
    l: u32,
    a: u32,
    m: u32,
    n_nodes: u32,
    root_node: u32,
    n_edges: u32,
}

fn to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Run the dynfield MM field-pruning kernel on the GPU and return the block `log P(block)` (f32 upcast
/// to f64).  `Err` if the job exceeds a WGSL compile-time cap (L/A/M ≤ 8, n_nodes ≤ 64).
pub fn dynfield_mm_block_log_lik_gpu(host: &WgpuHost, inp: &DynfieldInputs<'_>) -> Result<f64, String> {
    let (l, a, m, n_nodes) = (inp.l, inp.a, inp.m, inp.n_nodes);
    let n_edges = inp.child_edge.len();
    if l > MAX_L { return Err(format!("L {l} > MAX_L {MAX_L}")); }
    if a > MAX_A { return Err(format!("A {a} > MAX_A {MAX_A}")); }
    if m > MAX_M { return Err(format!("M {m} > MAX_M {MAX_M}")); }
    if n_nodes > MAX_NODES { return Err(format!("n_nodes {n_nodes} > MAX_NODES {MAX_NODES}")); }
    if m * l * a > MAX_M * MAX_L * MAX_A {
        return Err(format!("M·L·A {} > MAX_AXES {}", m * l * a, MAX_M * MAX_L * MAX_A));
    }

    let device = &host.device;

    let dims = Dims {
        l: l as u32,
        a: a as u32,
        m: m as u32,
        n_nodes: n_nodes as u32,
        root_node: inp.root_node as u32,
        n_edges: n_edges as u32,
    };
    let dims_buf = host.uniform_buffer("dynfield-dims", &dims);

    // Storage inputs.  i32 / u8 / f32 mirror the WGSL binding element types.  WGSL `array<u32>` for
    // is_leaf: widen the u8 flags to u32.  wgpu rejects zero-sized buffers, so empty edge tables
    // (single-node prune) are padded to one element (never read: the root has cnt=0).
    let is_leaf_u32: Vec<u32> = inp.is_leaf.iter().map(|&b| b as u32).collect();
    let is_leaf_buf = host.storage_buffer::<u32>("dynfield-isLeaf", &pad1_u32(&is_leaf_u32));
    let residue_buf = host.storage_buffer::<i32>("dynfield-residue", &pad1_i32(inp.residue));
    let child_offsets_buf = host.storage_buffer::<i32>("dynfield-childOffsets", &pad1_i32(inp.child_offsets));
    let child_count_buf = host.storage_buffer::<i32>("dynfield-childCount", &pad1_i32(inp.child_count));
    let child_ids_buf = host.storage_buffer::<i32>("dynfield-childIds", &pad1_i32(inp.child_ids));
    let child_edge_buf = host.storage_buffer::<i32>("dynfield-childEdge", &pad1_i32(inp.child_edge));
    let branch_p_buf = host.storage_buffer::<f32>("dynfield-branchP", &pad1_f32(&to_f32(inp.branch_p)));
    let beta_buf = host.storage_buffer::<f32>("dynfield-beta", &pad1_f32(&to_f32(inp.beta)));
    let pf_row_buf = host.storage_buffer::<f32>("dynfield-pfRow", &pad1_f32(&to_f32(inp.pf_row)));
    let rho_buf = host.storage_buffer::<f32>("dynfield-rho", &to_f32(inp.rho));
    let pi_field_buf = host.storage_buffer::<f32>("dynfield-piField", &to_f32(inp.pi_field));
    let classes_buf = host.storage_buffer::<i32>("dynfield-classes", &pad1_i32(inp.classes));

    let out_buf = host.storage_buffer::<f32>("dynfield-out", &[0.0_f32]);

    // Per-node persisted CLV scratch: node_stride = 2L + 1 + M·L·A floats per node.
    let node_stride = 2 * l + 1 + m * l * a;
    let clv_ws_buf = host.empty_storage_buffer::<f32>("dynfield-clvWs", (n_nodes * node_stride).max(1));

    let shader = host.create_shader("dynfield-mm-prune", SHADER);
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("dynfield-mm-prune-pipeline"),
        layout: None,
        module: &shader,
        entry_point: "main",
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let bgl = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dynfield-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: is_leaf_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: residue_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: child_offsets_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: child_count_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: child_ids_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 6, resource: child_edge_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 7, resource: branch_p_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 8, resource: beta_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 9, resource: pf_row_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 10, resource: rho_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 11, resource: pi_field_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 12, resource: classes_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 13, resource: out_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 14, resource: clv_ws_buf.as_entire_binding() },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("dynfield-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dynfield-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    host.queue.submit(Some(encoder.finish()));

    let out = host.read_buffer::<f32>(&out_buf, 1);
    Ok(out[0] as f64)
}

// wgpu rejects zero-sized buffers; pad an empty slice to one (never-read) element.
fn pad1_i32(x: &[i32]) -> Vec<i32> { if x.is_empty() { vec![0] } else { x.to_vec() } }
fn pad1_u32(x: &[u32]) -> Vec<u32> { if x.is_empty() { vec![0] } else { x.to_vec() } }
fn pad1_f32(x: &[f32]) -> Vec<f32> { if x.is_empty() { vec![0.0] } else { x.to_vec() } }

// Keep the bare `use wgpu::util::DeviceExt;` live (storage_buffer uses create_buffer_init via the host
// helpers, which re-export DeviceExt transitively).
#[allow(dead_code)]
fn _device_ext_in_use(d: &wgpu::Device) {
    let _ = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: &[0u8],
        usage: wgpu::BufferUsages::STORAGE,
    });
}
