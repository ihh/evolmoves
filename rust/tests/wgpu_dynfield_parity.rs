//! Parity for the dynfield MM field-pruning wgpu dispatcher (LF-6 WGSL f32 tier):
//! Rust f64 reference (`dynfield_mm_kernel`) ↔ Rust+wgpu (f32, `dynfield_mm_block_log_lik_gpu`).
//!
//! The TS↔Rust-f64 arrow is the WASM parity test (`ts/wasm/__test__/dynfield-wasm.test.ts`, atol
//! 1e-9); this checks Rust f64 ↔ wgpu f32 at atol 1e-3 per webgpu-port.md §4 (f32 + the kernel's
//! per-node Felsenstein log-rescale).  The fixtures are generated in-process: random latent-field
//! models (π_field, S, ρ) + random tree shapes (cherries, caterpillars, balanced) spanning block size
//! m∈{1,2,3}, site-classes Kc∈{1,2,3}, field size L∈{2,3,4}, alphabet A∈{2..4}, with partial-presence
//! (`-1`) axes and a single-node (zero-edge) prune — the same inputs the f64/WASM kernel sees.
//!
//! Skips silently when `wgpu_host()` returns None (no GPU).  Feature-gated under `gpu`.

#![cfg(feature = "gpu")]

use evolmoves::models::dynfield::{dynfield_mm_kernel, DynfieldInputs};
use evolmoves::wgpu::dynfield::dynfield_mm_block_log_lik_gpu;
use evolmoves::wgpu_host::wgpu_host;
use nalgebra::DMatrix;

/// Tiny deterministic LCG (Numerical-Recipes-style), so the fixtures are reproducible without an RNG
/// dependency.
struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_f64() * n as f64) as usize % n.max(1)
    }
}

/// A simple flat tree builder (postorder: children before parents, root last) mirroring
/// `dynfieldTreePrecompute`'s flatten.
struct TreeBuild {
    is_leaf: Vec<u8>,
    residue: Vec<i32>,       // n_nodes * m
    child_ids: Vec<Vec<i32>>, // per node, in order
    edge_len: Vec<f64>,       // per edge id
    child_edge: Vec<Vec<i32>>,
}

/// Build a random rooted tree of `n_leaves` leaves (m residues each, alphabet A, with ~20% absent
/// columns → residue -1).  Postorder ids; the root is last.
fn random_tree(n_leaves: usize, m: usize, a: usize, rng: &mut Lcg) -> TreeBuild {
    // Each "node" is (is_leaf, residues, children:[(childId, edgeLen)]).
    struct N { is_leaf: bool, residues: Vec<i32>, kids: Vec<(usize, f64)> }
    let mut stack: Vec<N> = Vec::new();
    for _ in 0..n_leaves {
        let res: Vec<i32> = (0..m).map(|_| if rng.next_f64() < 0.2 { -1 } else { rng.below(a) as i32 }).collect();
        stack.push(N { is_leaf: true, residues: res, kids: Vec::new() });
    }
    // Combine into a binary tree.  We assemble a flat postorder as we go.
    let mut nodes: Vec<N> = Vec::new();
    let mut flat_of: Vec<usize> = Vec::new(); // index into `nodes` for each item we push
    // Helper: push a leaf node, return its flat id.
    let push_node = |nodes: &mut Vec<N>, n: N| -> usize { let id = nodes.len(); nodes.push(n); id };
    // Convert the leaf stack into flat ids first.
    let mut work: Vec<(usize, bool)> = Vec::new(); // (flatId, isLeaf placeholder)
    for n in stack.drain(..) { let id = push_node(&mut nodes, n); work.push((id, true)); flat_of.push(id); }
    // Now combine pairs until one root.
    let mut items: Vec<usize> = work.iter().map(|(id, _)| *id).collect();
    while items.len() > 1 {
        let a_id = items.remove(0);
        let b_id = items.remove(0);
        let ta = rng.next_f64() * 0.8 + 0.05;
        let tb = rng.next_f64() * 0.8 + 0.05;
        let parent = N { is_leaf: false, residues: vec![-1; m], kids: vec![(a_id, ta), (b_id, tb)] };
        let pid = push_node(&mut nodes, parent);
        items.push(pid);
        // occasionally rotate to vary shapes (caterpillar vs balanced).
        if rng.next_f64() < 0.3 && items.len() > 1 { let x = items.remove(0); items.push(x); }
    }
    let root_old = items[0];

    // The `nodes` vec is already in creation order = children-before-parents (we always push a parent
    // after its kids).  But ids reference `nodes` indices; we need them to also be the postorder ids.
    // Creation order IS a valid postorder here, so flat id = nodes index.  Root must be last: it is
    // (created last).  Assert.
    assert_eq!(root_old, nodes.len() - 1, "root must be the last-created (postorder-last) node");

    let n_nodes = nodes.len();
    let mut is_leaf = vec![0u8; n_nodes];
    let mut residue = vec![-1i32; n_nodes * m];
    let mut child_ids: Vec<Vec<i32>> = vec![Vec::new(); n_nodes];
    let mut child_edge: Vec<Vec<i32>> = vec![Vec::new(); n_nodes];
    let mut edge_len: Vec<f64> = Vec::new();
    for (id, n) in nodes.iter().enumerate() {
        is_leaf[id] = if n.is_leaf { 1 } else { 0 };
        for si in 0..m { residue[id * m + si] = n.residues[si]; }
        for &(cid, t) in &n.kids {
            let eid = edge_len.len();
            edge_len.push(t);
            child_ids[id].push(cid as i32);
            child_edge[id].push(eid as i32);
        }
    }
    TreeBuild { is_leaf, residue, child_ids, edge_len, child_edge }
}

/// Per-(class,field) generator `Q^{(c,θ)} = S_off · π[None,:]`, diagonal = -rowsum (mirrors
/// `perClassFieldQ`).
fn per_class_field_q(pi_field: &[Vec<Vec<f64>>], s: &[Vec<f64>]) -> Vec<Vec<DMatrix<f64>>> {
    let kc = pi_field.len();
    let l = pi_field[0].len();
    let a = pi_field[0][0].len();
    let mut out = Vec::with_capacity(kc);
    for c in 0..kc {
        let mut per_l = Vec::with_capacity(l);
        for th in 0..l {
            let pi = &pi_field[c][th];
            let mut q = DMatrix::<f64>::zeros(a, a);
            for i in 0..a {
                let mut rs = 0.0;
                for j in 0..a {
                    if i != j { let v = s[i][j] * pi[j]; q[(i, j)] = v; rs += v; }
                }
                q[(i, i)] = -rs;
            }
            per_l.push(q);
        }
        out.push(per_l);
    }
    out
}

#[allow(clippy::too_many_arguments)]
struct Fixture {
    l: usize, a: usize, m: usize,
    is_leaf: Vec<u8>, residue: Vec<i32>,
    child_offsets: Vec<i32>, child_count: Vec<i32>, child_ids: Vec<i32>, child_edge: Vec<i32>,
    branch_p: Vec<f64>, beta: Vec<f64>, pf_row: Vec<f64>,
    rho: Vec<f64>, pi_field: Vec<f64>, classes: Vec<i32>,
    n_nodes: usize, root_node: usize,
}

impl Fixture {
    fn inputs(&self) -> DynfieldInputs<'_> {
        DynfieldInputs {
            l: self.l, a: self.a, m: self.m, n_nodes: self.n_nodes, root_node: self.root_node,
            is_leaf: &self.is_leaf, residue: &self.residue,
            child_offsets: &self.child_offsets, child_count: &self.child_count,
            child_ids: &self.child_ids, child_edge: &self.child_edge,
            branch_p: &self.branch_p, beta: &self.beta, pf_row: &self.pf_row,
            rho: &self.rho, pi_field: &self.pi_field, classes: &self.classes,
        }
    }
}

fn build_fixture(rng: &mut Lcg, n_leaves: usize, kc: usize, l: usize, a: usize, m: usize, eta: f64, rho_chain: f64) -> Fixture {
    // π_field[c][θ][a] (rows summing to 1), S symmetric, ρ (sum 1).
    let mut pi_field: Vec<Vec<Vec<f64>>> = Vec::with_capacity(kc);
    for _ in 0..kc {
        let mut per_l = Vec::with_capacity(l);
        for _ in 0..l {
            let raw: Vec<f64> = (0..a).map(|_| rng.next_f64() + 0.05).collect();
            let s: f64 = raw.iter().sum();
            per_l.push(raw.iter().map(|v| v / s).collect());
        }
        pi_field.push(per_l);
    }
    let mut s_mat = vec![vec![0.0_f64; a]; a];
    for i in 0..a { for j in (i + 1)..a { let v = rng.next_f64() * 2.0 + 0.1; s_mat[i][j] = v; s_mat[j][i] = v; } }
    let rho: Vec<f64> = {
        let raw: Vec<f64> = (0..l).map(|_| rng.next_f64() + 0.05).collect();
        let s: f64 = raw.iter().sum();
        raw.iter().map(|v| v / s).collect()
    };
    let classes: Vec<i32> = (0..m).map(|_| rng.below(kc) as i32).collect();

    let tree = if n_leaves == 1 {
        // Single-node (zero-edge) prune.
        let res: Vec<i32> = (0..m).map(|_| rng.below(a) as i32).collect();
        TreeBuild { is_leaf: vec![1], residue: res, child_ids: vec![Vec::new()], edge_len: Vec::new(), child_edge: vec![Vec::new()] }
    } else {
        random_tree(n_leaves, m, a, rng)
    };
    let n_nodes = tree.is_leaf.len();
    let root_node = n_nodes - 1;

    // Flatten child arrays + edge precompute.
    let mut child_offsets = vec![0i32; n_nodes];
    let mut child_count = vec![0i32; n_nodes];
    let mut child_ids: Vec<i32> = Vec::new();
    let mut child_edge: Vec<i32> = Vec::new();
    let mut cursor = 0i32;
    for n in 0..n_nodes {
        child_offsets[n] = cursor;
        child_count[n] = tree.child_ids[n].len() as i32;
        for k in 0..tree.child_ids[n].len() { child_ids.push(tree.child_ids[n][k]); child_edge.push(tree.child_edge[n][k]); cursor += 1; }
    }

    let n_edges = tree.edge_len.len();
    let qcf = per_class_field_q(&pi_field, &s_mat);
    let mut branch_p = vec![0.0_f64; n_edges * m * l * a * a];
    let mut beta = vec![0.0_f64; n_edges * l];
    let mut pf_row = vec![0.0_f64; n_edges * l * l];
    for e in 0..n_edges {
        let t = tree.edge_len[e];
        let decay = (-rho_chain * t).exp();
        for th in 0..l {
            beta[e * l + th] = (-rho_chain * (1.0 - rho[th]) * t).exp();
            let rb = (e * l + th) * l;
            for thu in 0..l { pf_row[rb + thu] = rho[thu] + ((if th == thu { 1.0 } else { 0.0 }) - rho[thu]) * decay; }
        }
        for si in 0..m {
            let c = classes[si] as usize;
            for th in 0..l {
                let p = (&qcf[c][th] * (t * eta)).exp(); // exp(Q·t·η), nalgebra Padé
                let base = ((e * m + si) * l + th) * a * a;
                for i in 0..a { for j in 0..a { branch_p[base + i * a + j] = p[(i, j)]; } }
            }
        }
    }

    let mut pi_flat = vec![0.0_f64; kc * l * a];
    for c in 0..kc { for th in 0..l { for x in 0..a { pi_flat[(c * l + th) * a + x] = pi_field[c][th][x]; } } }

    Fixture {
        l, a, m, is_leaf: tree.is_leaf, residue: tree.residue,
        child_offsets, child_count, child_ids, child_edge,
        branch_p, beta, pf_row, rho, pi_field: pi_flat, classes,
        n_nodes, root_node,
    }
}

#[test]
fn dynfield_mm_wgpu_matches_cpu_f64_within_1e_3() {
    let host = match wgpu_host() {
        Some(h) => h,
        None => {
            eprintln!("No GPU adapter; skipping dynfield MM wgpu parity test.");
            return;
        }
    };

    const ATOL: f64 = 1e-3;
    let mut rng = Lcg(0xDF1E1Du64 ^ 0x9E3779B97F4A7C15);
    let mut max_dev = 0.0_f64;
    let mut n = 0usize;

    for trial in 0..120 {
        let kc = 1 + rng.below(3);
        let l = 2 + rng.below(3);   // 2..4
        let a = 2 + rng.below(3);   // 2..4
        let m = 1 + rng.below(3);   // 1..3
        // mix in a single-node (zero-edge) fixture every few trials; else 2..5 leaves.
        let n_leaves = if trial % 11 == 0 { 1 } else { 2 + rng.below(4) };
        let eta = rng.next_f64() * 1.5 + 0.3;
        let rho_chain = rng.next_f64() * 1.5 + 0.1;

        let fx = build_fixture(&mut rng, n_leaves, kc, l, a, m, eta, rho_chain);
        let inp = fx.inputs();
        let cpu = dynfield_mm_kernel(&inp);
        let gpu = dynfield_mm_block_log_lik_gpu(host, &inp).expect("gpu dynfield kernel");

        assert!(cpu.is_finite(), "[trial {trial}] cpu f64 not finite: {cpu}");
        assert!(gpu.is_finite(), "[trial {trial}] gpu f32 not finite: {gpu}");
        let dev = (cpu - gpu).abs();
        if dev > max_dev { max_dev = dev; }
        n += 1;
        assert!(dev < ATOL, "[trial {trial}] dynfield MM cpu={cpu} gpu={gpu} |Δ|={dev} ≥ {ATOL} (L={l} A={a} M={m} leaves={n_leaves})");
    }
    eprintln!("[dynfield wgpu parity] {n} fixtures OK, max |Δ(f64,f32)| = {max_dev:.3e}");
    assert!(n > 100);
}
