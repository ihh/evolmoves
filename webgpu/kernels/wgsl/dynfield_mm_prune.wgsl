// Dynfield moment-matching field-pruning block log-likelihood (LF-6 WGSL f32 tier;
// `\secref{tkfdp-dynfield}`).  f32 port of `ts/cluster/dynfield-kernel.ts:dynfieldMMKernel` (= the
// production `dynfieldTreeBlockLogLikMM` / `dynfieldHistoryBlockLogLikMM` recursion).
//
// The per-(class,field) matrix exponentials `branch_p = exp(Q^{(c,θ)}·t·η)` are precomputed
// host-side (TS mathjs `expm`); this kernel is pure arithmetic over the flat tables.  The CLV per
// node, per field θ, is `(rho1, {A_si}, s)`:
//   clv(θ)[r_1..r_m] = rho1·∏_si A_si[r_si] + s,   each A_si normalised so ⟨π^{c,θ}, A_si⟩ = 1.
//
// f32 stability: the `rho1`/`s` amplitudes use the SAME per-node Felsenstein RESCALE as the TS
// reference (factor max(rho1,s) into a running log_scale), keeping amplitudes O(1) on deep trees;
// the normalised axes are O(1) by construction.  The final answer is `log(mass) + log_scale`.  The
// recursion is a shallow tree pruning (not a long DP chain), so f32 holds to the audit-chain 1e-3
// tolerance after the optimal-rescore the host applies.
//
// Single-invocation kernel (workgroup_size(1)): the node loop is inherently sequential (children
// before parents) and the per-block work is tiny, so one thread does the whole prune and writes one
// f32 result, mirroring how the MixDom block kernel keeps small per-thread state.  Fixed compile-time
// caps bound the on-chip scratch.
//
// Bindings (all flat row-major; see rust/src/dynfield.rs / dynfield-kernel.ts for layouts):
//   0 dims (u32: L,A,M,N_NODES,ROOT_NODE,N_EDGES)   1 is_leaf (N,u32)  2 residue (N*M,i32)
//   3 child_offsets (N,i32)  4 child_count (N,i32)  5 child_ids (sumChildren,i32)
//   6 child_edge (sumChildren,i32)
//   7 branch_p (N_EDGES*M*L*A*A,f32)  8 beta (N_EDGES*L,f32)  9 pf_row (N_EDGES*L*L,f32)
//   10 rho (L,f32)  11 pi_field (Kc*L*A,f32)  12 classes (M,i32)
//   13 out (1,f32)

const MAX_L: u32 = 8u;
const MAX_A: u32 = 8u;
const MAX_M: u32 = 8u;
const MAX_NODES: u32 = 64u;
// Per-CLV axis scratch size = MAX_M·MAX_L·MAX_A (WGSL array sizes must be a single const, no
// arithmetic in the type, so this is precomputed: 8·8·8 = 512).
const MAX_AXES: u32 = 512u;

struct Dims {
    L: u32,
    A: u32,
    M: u32,
    N_NODES: u32,
    ROOT_NODE: u32,
    N_EDGES: u32,
}

@group(0) @binding(0)  var<uniform> dims: Dims;
@group(0) @binding(1)  var<storage, read>       is_leaf: array<u32>;
@group(0) @binding(2)  var<storage, read>       residue: array<i32>;
@group(0) @binding(3)  var<storage, read>       child_offsets: array<i32>;
@group(0) @binding(4)  var<storage, read>       child_count: array<i32>;
@group(0) @binding(5)  var<storage, read>       child_ids: array<i32>;
@group(0) @binding(6)  var<storage, read>       child_edge: array<i32>;
@group(0) @binding(7)  var<storage, read>       branch_p: array<f32>;
@group(0) @binding(8)  var<storage, read>       beta: array<f32>;
@group(0) @binding(9)  var<storage, read>       pf_row: array<f32>;
@group(0) @binding(10) var<storage, read>       rho: array<f32>;
@group(0) @binding(11) var<storage, read>       pi_field: array<f32>;
@group(0) @binding(12) var<storage, read>       classes: array<i32>;
@group(0) @binding(13) var<storage, read_write> out: array<f32>;
// Per-node CLV scratch (read_write).  Persisting a whole CLV per node in PRIVATE memory would need
// MAX_NODES·MAX_AXES f32 (128 KB) — far past a GPU register file — so the per-node persisted CLVs
// live here, packed at a runtime stride `node_stride() = 2L + 1 + M·L·A` per node:
//   [ rho1(L) | s(L) | logscale(1) | axes(M·L·A) ].  Sized MAX_NODES·node_stride by the host.
@group(0) @binding(14) var<storage, read_write> clv_ws: array<f32>;

// Working messages (an edge message / a combine accumulator) stay private — each is ≤ MAX_AXES f32
// (2 KB), comfortably register/stack-resident for the single invocation.
var<private> w_rho1: array<f32, MAX_L>;
var<private> w_s: array<f32, MAX_L>;
var<private> w_axes: array<f32, MAX_AXES>;
var<private> w_logscale: f32;

var<private> acc_rho1: array<f32, MAX_L>;
var<private> acc_s: array<f32, MAX_L>;
var<private> acc_axes: array<f32, MAX_AXES>;
var<private> acc_logscale: f32;

fn pi_at(c: u32, th: u32, idx: u32) -> f32 {
    let L = dims.L;
    let A = dims.A;
    return pi_field[(c * L + th) * A + idx];
}

fn axis_idx(si: u32, th: u32, a: u32) -> u32 {
    return (si * dims.L + th) * dims.A + a;
}

// Per-node CLV stride + base into clv_ws, and field accessors.
fn node_stride() -> u32 { return 2u * dims.L + 1u + dims.M * dims.L * dims.A; }
fn clv_base(node: u32) -> u32 { return node * node_stride(); }
fn clv_rho1_at(node: u32, th: u32) -> f32 { return clv_ws[clv_base(node) + th]; }
fn clv_s_at(node: u32, th: u32) -> f32 { return clv_ws[clv_base(node) + dims.L + th]; }
fn clv_logscale_at(node: u32) -> f32 { return clv_ws[clv_base(node) + 2u * dims.L]; }
fn clv_axes_at(node: u32, idx: u32) -> f32 { return clv_ws[clv_base(node) + 2u * dims.L + 1u + idx]; }
fn set_clv_rho1(node: u32, th: u32, v: f32) { clv_ws[clv_base(node) + th] = v; }
fn set_clv_s(node: u32, th: u32, v: f32) { clv_ws[clv_base(node) + dims.L + th] = v; }
fn set_clv_logscale(node: u32, v: f32) { clv_ws[clv_base(node) + 2u * dims.L] = v; }
fn set_clv_axes(node: u32, idx: u32, v: f32) { clv_ws[clv_base(node) + 2u * dims.L + 1u + idx] = v; }

// Build the leaf CLV for `node` into clv_*[node].
fn leaf_clv(node: u32) {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    for (var th = 0u; th < L; th = th + 1u) {
        set_clv_rho1(node, th, 1.0);
        set_clv_s(node, th, 0.0);
    }
    for (var si = 0u; si < M; si = si + 1u) {
        let c = u32(classes[si]);
        let x = residue[node * M + si];
        for (var th = 0u; th < L; th = th + 1u) {
            // zero the axis
            for (var a = 0u; a < A; a = a + 1u) { set_clv_axes(node, axis_idx(si, th, a), 0.0); }
            if (x < 0) {
                for (var a = 0u; a < A; a = a + 1u) { set_clv_axes(node, axis_idx(si, th, a), 1.0); }
            } else {
                let xu = u32(x);
                let px = pi_at(c, th, xu);
                set_clv_axes(node, axis_idx(si, th, xu), 1.0 / px);
                set_clv_rho1(node, th, clv_rho1_at(node, th) * px);
            }
        }
    }
    set_clv_logscale(node, 0.0);
}

// Edge message: propagate clv_*[child] up edge `e` into w_* .
fn mm_edge(child: u32, e: u32) {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    var marg_child: array<f32, MAX_L>;
    for (var thu = 0u; thu < L; thu = thu + 1u) {
        marg_child[thu] = clv_rho1_at(child, thu) + clv_s_at(child, thu);
    }
    for (var thv = 0u; thv < L; thv = thv + 1u) {
        let b = beta[e * L + thv];
        w_rho1[thv] = b * clv_rho1_at(child, thv);
        for (var si = 0u; si < M; si = si + 1u) {
            let p_base = ((e * M + si) * L + thv) * A * A;
            for (var ai = 0u; ai < A; ai = ai + 1u) {
                var s: f32 = 0.0;
                let row = p_base + ai * A;
                for (var bb = 0u; bb < A; bb = bb + 1u) {
                    s = s + branch_p[row + bb] * clv_axes_at(child, axis_idx(si, thv, bb));
                }
                w_axes[axis_idx(si, thv, ai)] = s;
            }
        }
        var jump: f32 = 0.0;
        let pf_base = (e * L + thv) * L;
        for (var thu = 0u; thu < L; thu = thu + 1u) {
            var w: f32 = pf_row[pf_base + thu];
            if (thu == thv) { w = w - b; }
            jump = jump + w * marg_child[thu];
        }
        w_s[thv] = b * clv_s_at(child, thv) + jump;
    }
    w_logscale = clv_logscale_at(child);
}

// Combine acc_* (X) with w_* (Y) → projected (rank-1 + scalar) into acc_* .
fn mm_combine_acc_w() {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    var out_rho1: array<f32, MAX_L>;
    var out_s: array<f32, MAX_L>;
    var out_axes: array<f32, MAX_AXES>;
    var dot_ab: array<f32, MAX_M>;
    for (var th = 0u; th < L; th = th + 1u) {
        var prod_dot: f32 = 1.0;
        for (var si = 0u; si < M; si = si + 1u) {
            let c = u32(classes[si]);
            var d: f32 = 0.0;
            for (var a = 0u; a < A; a = a + 1u) {
                d = d + pi_at(c, th, a) * acc_axes[axis_idx(si, th, a)] * w_axes[axis_idx(si, th, a)];
            }
            dot_ab[si] = d;
            prod_dot = prod_dot * d;
        }
        let ra = acc_rho1[th];
        let rb = w_rho1[th];
        let sa = acc_s[th];
        let sb = w_s[th];
        let m_total = ra * rb * prod_dot + ra * sb + sa * rb + sa * sb;
        let sv = sa * sb;
        let r1 = m_total - sv;
        out_s[th] = sv;
        out_rho1[th] = r1;
        for (var si = 0u; si < M; si = si + 1u) {
            var rest_dot: f32 = 0.0;
            if (dot_ab[si] > 0.0) { rest_dot = prod_dot / dot_ab[si]; }
            for (var a = 0u; a < A; a = a + 1u) {
                let xa = acc_axes[axis_idx(si, th, a)];
                let ya = w_axes[axis_idx(si, th, a)];
                let ma = ra * rb * rest_dot * (xa * ya) + ra * sb * xa + sa * rb * ya + sa * sb;
                var v: f32 = 0.0;
                if (r1 > 0.0) { v = (ma - sv) / r1; }
                out_axes[axis_idx(si, th, a)] = v;
            }
        }
    }
    for (var th = 0u; th < L; th = th + 1u) { acc_rho1[th] = out_rho1[th]; acc_s[th] = out_s[th]; }
    for (var i = 0u; i < M * L * A; i = i + 1u) { acc_axes[i] = out_axes[i]; }
    acc_logscale = acc_logscale + w_logscale;
}

// Rescale acc_* in place (factor max(rho1,s) into acc_logscale).
fn mm_rescale_acc() {
    let L = dims.L;
    var mx: f32 = 0.0;
    for (var th = 0u; th < L; th = th + 1u) {
        if (acc_rho1[th] > mx) { mx = acc_rho1[th]; }
        if (acc_s[th] > mx) { mx = acc_s[th]; }
    }
    if (!(mx > 0.0)) { return; }
    for (var th = 0u; th < L; th = th + 1u) { acc_rho1[th] = acc_rho1[th] / mx; acc_s[th] = acc_s[th] / mx; }
    acc_logscale = acc_logscale + log(mx);
}

// Rescale w_* in place.
fn mm_rescale_w() {
    let L = dims.L;
    var mx: f32 = 0.0;
    for (var th = 0u; th < L; th = th + 1u) {
        if (w_rho1[th] > mx) { mx = w_rho1[th]; }
        if (w_s[th] > mx) { mx = w_s[th]; }
    }
    if (!(mx > 0.0)) { return; }
    for (var th = 0u; th < L; th = th + 1u) { w_rho1[th] = w_rho1[th] / mx; w_s[th] = w_s[th] / mx; }
    w_logscale = w_logscale + log(mx);
}

// Copy w_* into acc_* (used to seed the combine accumulator).
fn copy_w_to_acc() {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    for (var th = 0u; th < L; th = th + 1u) { acc_rho1[th] = w_rho1[th]; acc_s[th] = w_s[th]; }
    for (var i = 0u; i < M * L * A; i = i + 1u) { acc_axes[i] = w_axes[i]; }
    acc_logscale = w_logscale;
}

// Copy clv_*[node] into acc_* (used to seed combine from a leaf — the root-observed case).
fn copy_clv_to_acc(node: u32) {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    for (var th = 0u; th < L; th = th + 1u) { acc_rho1[th] = clv_rho1_at(node, th); acc_s[th] = clv_s_at(node, th); }
    for (var i = 0u; i < M * L * A; i = i + 1u) { acc_axes[i] = clv_axes_at(node, i); }
    acc_logscale = clv_logscale_at(node);
}

// Copy acc_* into clv_*[node] (store a finished internal node).
fn store_acc_to_clv(node: u32) {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    for (var th = 0u; th < L; th = th + 1u) { set_clv_rho1(node, th, acc_rho1[th]); set_clv_s(node, th, acc_s[th]); }
    for (var i = 0u; i < M * L * A; i = i + 1u) { set_clv_axes(node, i, acc_axes[i]); }
    set_clv_logscale(node, acc_logscale);
}

// Mass of acc_* (X) × w_* (Y) against ρ·∏π (EXACT root combine).  Returns log(mass)+combined logscale.
fn mm_mass_two_acc_w() -> f32 {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    var total: f32 = 0.0;
    for (var th = 0u; th < L; th = th + 1u) {
        var prod_dot: f32 = 1.0;
        for (var si = 0u; si < M; si = si + 1u) {
            let c = u32(classes[si]);
            var d: f32 = 0.0;
            for (var a = 0u; a < A; a = a + 1u) {
                d = d + pi_at(c, th, a) * acc_axes[axis_idx(si, th, a)] * w_axes[axis_idx(si, th, a)];
            }
            prod_dot = prod_dot * d;
        }
        total = total + rho[th] * (acc_rho1[th] * w_rho1[th] * prod_dot + acc_rho1[th] * w_s[th] + acc_s[th] * w_rho1[th] + acc_s[th] * w_s[th]);
    }
    return log(max(total, 1e-38)) + acc_logscale + w_logscale;
}

// Mass of acc_* alone against ρ·∏π (single-child root).
fn mm_mass_one_acc() -> f32 {
    let L = dims.L;
    let A = dims.A;
    let M = dims.M;
    var total: f32 = 0.0;
    for (var th = 0u; th < L; th = th + 1u) {
        var prod: f32 = 1.0;
        for (var si = 0u; si < M; si = si + 1u) {
            let c = u32(classes[si]);
            var d: f32 = 0.0;
            for (var a = 0u; a < A; a = a + 1u) {
                d = d + pi_at(c, th, a) * acc_axes[axis_idx(si, th, a)];
            }
            prod = prod * d;
        }
        total = total + rho[th] * (acc_rho1[th] * prod + acc_s[th]);
    }
    return log(max(total, 1e-38)) + acc_logscale;
}

@compute @workgroup_size(1)
fn main() {
    let N = dims.N_NODES;
    let ROOT = dims.ROOT_NODE;
    var answer: f32 = 0.0;

    for (var node = 0u; node < N; node = node + 1u) {
        let off = u32(child_offsets[node]);
        let cnt = u32(child_count[node]);

        if (node == ROOT) {
            // Gather messages: optional root observation, then each child's edge message.
            // n_msgs counts how many messages we have so far; we fold them into acc_* .
            var n_msgs: u32 = 0u;
            // We need the LAST message held separately for mm_mass_two; emulate the TS order:
            //   msgs = [leafObs?] + [edge(child0), edge(child1), ...]
            //   acc = msgs[0]; combine msgs[1..len-1]; mass_two(acc, msgs[len-1]).
            // Build a count first.
            var total_msgs: u32 = cnt;
            if (is_leaf[node] != 0u) { total_msgs = total_msgs + 1u; }

            if (total_msgs == 1u) {
                // Single message: it is either the leaf obs or one edge.
                if (is_leaf[node] != 0u) {
                    leaf_clv(node);          // writes clv_*[node]
                    copy_clv_to_acc(node);
                } else {
                    let child = u32(child_ids[off]);
                    let e = u32(child_edge[off]);
                    mm_edge(child, e);
                    mm_rescale_w();
                    copy_w_to_acc();
                }
                answer = mm_mass_one_acc();
                break;
            }

            // total_msgs >= 2.  Seed acc with msgs[0]; combine msgs[1..len-2]; hold msgs[len-1] in w
            // for the final mass_two.  We iterate the message list explicitly.
            // Message i: i==0 may be the leaf-obs (if present) else edge index i (offset by leaf).
            var has_obs: bool = is_leaf[node] != 0u;
            // index of the LAST message:
            let last_idx = total_msgs - 1u;

            // produce message m_idx into w_* (rescaled), and either seed acc (idx 0), combine
            // (0<idx<last), or leave in w for the final mass (idx==last).
            var midx: u32 = 0u;
            loop {
                if (midx >= total_msgs) { break; }
                // resolve message midx to either leaf-obs or an edge.
                var is_obs_msg: bool = false;
                var edge_slot: u32 = 0u;   // child slot index (0..cnt)
                if (has_obs) {
                    if (midx == 0u) { is_obs_msg = true; }
                    else { edge_slot = midx - 1u; }
                } else {
                    edge_slot = midx;
                }

                // build message into w_* (rescaled)
                if (is_obs_msg) {
                    leaf_clv(node);
                    // move clv_*[node] (a leaf CLV, logscale 0) into w_* WITHOUT rescale (matches TS:
                    // the root leaf-obs message is NOT mmRescale'd — only edge messages are).
                    let L = dims.L; let A = dims.A; let M = dims.M;
                    for (var th = 0u; th < L; th = th + 1u) { w_rho1[th] = clv_rho1_at(node, th); w_s[th] = clv_s_at(node, th); }
                    for (var i = 0u; i < M * L * A; i = i + 1u) { w_axes[i] = clv_axes_at(node, i); }
                    w_logscale = clv_logscale_at(node);
                } else {
                    let child = u32(child_ids[off + edge_slot]);
                    let e = u32(child_edge[off + edge_slot]);
                    mm_edge(child, e);
                    mm_rescale_w();
                }

                if (midx == 0u) {
                    copy_w_to_acc();
                } else if (midx < last_idx) {
                    mm_combine_acc_w();
                    mm_rescale_acc();
                }
                // midx == last_idx: leave the message in w_* for mm_mass_two_acc_w below.
                midx = midx + 1u;
            }
            answer = mm_mass_two_acc_w();
            break;
        }

        // Non-root node.
        if (cnt == 0u) {
            leaf_clv(node);   // observed leaf
            continue;
        }
        // internal: combine children edge-messages, project, store in clv_*[node].
        var ci: u32 = 0u;
        loop {
            if (ci >= cnt) { break; }
            let child = u32(child_ids[off + ci]);
            let e = u32(child_edge[off + ci]);
            mm_edge(child, e);
            mm_rescale_w();
            if (ci == 0u) {
                copy_w_to_acc();
            } else {
                mm_combine_acc_w();
                mm_rescale_acc();
            }
            ci = ci + 1u;
        }
        store_acc_to_clv(node);
    }

    out[0] = answer;
}
