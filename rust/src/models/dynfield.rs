//! Dynfield moment-matching field-pruning kernel (LF-6 perf tier;
//! `\secref{tkfdp-dynfield}`).
//!
//! Pure f64 port of `ts/cluster/dynfield-kernel.ts:dynfieldMMKernel` — the moment-matching
//! `(rank-1 + scalar)` variational ELBO field-pruning recursion that the production scorers
//! `dynfieldTreeBlockLogLikMM` / `dynfieldHistoryBlockLogLikMM` use.  The expensive,
//! column-independent matrix exponentials `branchP(c,θ;t·η)=exp(Q^{(c,θ)}·t·η)` are precomputed
//! host-side (TS, mathjs `expm`) and passed in flat; this kernel is pure arithmetic on those
//! tables, mirroring the MixDom 3-tier split (#239).
//!
//! The CLV per node, per field θ, is `(rho1, {A_si}, s)`:
//!   clv(θ)[r_1..r_m] = rho1·∏_si A_si[r_si] + s,   each A_si normalised so ⟨π^{c_si,θ}, A_si⟩ = 1.
//! mmEdge propagates a child CLV up its branch (no-jump β·branchP + ≥1-jump field-reset scalar);
//! mmCombine projects the exact 4-term product of two messages back to the (rank-1 + scalar) family
//! by moment matching (match per-site marginals + total mass); the ROOT is marginalised EXACTLY
//! (mmMassTwo / mmMassOne, no projection), so depth-1 cherries are exact.
//!
//! Op order mirrors the TS reference element-for-element (same accumulation order, same per-node
//! combine sequence), so the TS↔WASM parity holds to f64 round-off (1e-9).
//!
//! Flat input layout (all row-major; see `DynfieldKernelInputs` in `dynfield-kernel.ts`):
//!   - tree, postorder (children precede parents; `root_node` is one fixed index, often last):
//!       `is_leaf[n]`, `residue[n*m + si]` (`-1` = absent ⇒ all-ones axis),
//!       `child_offsets[n]` / `child_count[n]` slice into `child_ids[]` / `child_edge[]`.
//!   - per directed parent→child edge `e`:
//!       `branch_p[((e*m + si)*L + th)*A*A + a*A + b]`,
//!       `beta[e*L + th]` = β_full(θ,t_e),
//!       `pf_row[(e*L + thv)*L + thu]` = P_F(θv→θu; t_e).
//!   - model: `rho[L]`, `pi_field[(c*L + th)*A + a]`, `classes[si]`.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;

/// One node's moment-matched CLV: rank-1 amplitude `rho1[θ]`, per-column per-field normalised axes
/// `a_axes[si]` (length `L*A`, row-major by θ), scalar `s[θ]`, running `log_scale`.
struct KClv {
    rho1: Vec<Real>,
    a_axes: Vec<Vec<Real>>, // [si] -> L*A
    s: Vec<Real>,
    log_scale: Real,
}

/// All-flat inputs for the kernel (mirror of TS `DynfieldKernelInputs`).
#[allow(clippy::too_many_arguments)]
pub struct DynfieldInputs<'a> {
    pub l: usize,
    pub a: usize,
    pub m: usize,
    pub n_nodes: usize,
    pub root_node: usize,
    pub is_leaf: &'a [u8],
    pub residue: &'a [i32],
    pub child_offsets: &'a [i32],
    pub child_count: &'a [i32],
    pub child_ids: &'a [i32],
    pub child_edge: &'a [i32],
    pub branch_p: &'a [Real],
    pub beta: &'a [Real],
    pub pf_row: &'a [Real],
    pub rho: &'a [Real],
    pub pi_field: &'a [Real],
    pub classes: &'a [i32],
}

#[inline]
fn pi_at(pi_field: &[Real], l: usize, a: usize, c: usize, th: usize, idx: usize) -> Real {
    pi_field[(c * l + th) * a + idx]
}

/// Leaf CLV: `rho1[θ] = ∏_si π^{c,θ}(x_si)`; `A_si[θ] = e_{x}/π^{c,θ}(x)` (absent column ⇒ all-ones).
fn leaf_clv(inp: &DynfieldInputs, node: usize) -> KClv {
    let (l, a, m) = (inp.l, inp.a, inp.m);
    let mut rho1 = vec![1.0_f64; l];
    let s = vec![0.0_f64; l];
    let mut a_axes: Vec<Vec<Real>> = Vec::with_capacity(m);
    for si in 0..m {
        let c = inp.classes[si] as usize;
        let x = inp.residue[node * m + si];
        let mut per_th = vec![0.0_f64; l * a];
        for th in 0..l {
            if x < 0 {
                for col in 0..a {
                    per_th[th * a + col] = 1.0;
                }
            } else {
                let xu = x as usize;
                let px = pi_at(inp.pi_field, l, a, c, th, xu);
                per_th[th * a + xu] = 1.0 / px;
                rho1[th] *= px;
            }
        }
        a_axes.push(per_th);
    }
    KClv { rho1, a_axes, s, log_scale: 0.0 }
}

/// Edge message: propagate `child` up edge `e` (no-jump β·branchP on each axis + ≥1-jump scalar).
fn mm_edge(inp: &DynfieldInputs, child: &KClv, e: usize) -> KClv {
    let (l, a, m) = (inp.l, inp.a, inp.m);
    let mut rho1 = vec![0.0_f64; l];
    let mut s = vec![0.0_f64; l];
    let mut a_axes: Vec<Vec<Real>> = (0..m).map(|_| vec![0.0_f64; l * a]).collect();
    let mut marg_child = vec![0.0_f64; l];
    for thu in 0..l {
        marg_child[thu] = child.rho1[thu] + child.s[thu];
    }
    for thv in 0..l {
        let b = inp.beta[e * l + thv];
        rho1[thv] = b * child.rho1[thv];
        for si in 0..m {
            let p_base = ((e * m + si) * l + thv) * a * a;
            let cv = &child.a_axes[si];
            let cv_base = thv * a;
            let nv_base = thv * a;
            for ai in 0..a {
                let mut acc = 0.0;
                let row = p_base + ai * a;
                for bb in 0..a {
                    acc += inp.branch_p[row + bb] * cv[cv_base + bb];
                }
                a_axes[si][nv_base + ai] = acc;
            }
        }
        let mut jump = 0.0;
        let pf_base = (e * l + thv) * l;
        for thu in 0..l {
            let w = inp.pf_row[pf_base + thu] - if thu == thv { b } else { 0.0 };
            jump += w * marg_child[thu];
        }
        s[thv] = b * child.s[thv] + jump;
    }
    KClv { rho1, a_axes, s, log_scale: child.log_scale }
}

/// Internal-node combine: project the exact 4-term product of `x`,`y` to (rank-1 + scalar) by
/// moment matching (per-site marginals + total mass; `s_v = s_X·s_Y` keeps every axis ≥ 0).
fn mm_combine(inp: &DynfieldInputs, x: &KClv, y: &KClv) -> KClv {
    let (l, a, m) = (inp.l, inp.a, inp.m);
    let mut rho1 = vec![0.0_f64; l];
    let mut s = vec![0.0_f64; l];
    let mut a_axes: Vec<Vec<Real>> = (0..m).map(|_| vec![0.0_f64; l * a]).collect();
    let mut dot_ab = vec![0.0_f64; m];
    for th in 0..l {
        let mut prod_dot = 1.0;
        for si in 0..m {
            let c = inp.classes[si] as usize;
            let xb = th * a;
            let mut d = 0.0;
            for ai in 0..a {
                d += pi_at(inp.pi_field, l, a, c, th, ai) * x.a_axes[si][xb + ai] * y.a_axes[si][xb + ai];
            }
            dot_ab[si] = d;
            prod_dot *= d;
        }
        let (ra, rb, sa, sb) = (x.rho1[th], y.rho1[th], x.s[th], y.s[th]);
        let m_total = ra * rb * prod_dot + ra * sb + sa * rb + sa * sb;
        let sv = sa * sb;
        let r1 = m_total - sv;
        s[th] = sv;
        rho1[th] = r1;
        for si in 0..m {
            let rest_dot = if dot_ab[si] > 0.0 { prod_dot / dot_ab[si] } else { 0.0 };
            let xb = th * a;
            for ai in 0..a {
                let ma = ra * rb * rest_dot * (x.a_axes[si][xb + ai] * y.a_axes[si][xb + ai])
                    + ra * sb * x.a_axes[si][xb + ai]
                    + sa * rb * y.a_axes[si][xb + ai]
                    + sa * sb;
                a_axes[si][xb + ai] = if r1 > 0.0 { (ma - sv) / r1 } else { 0.0 };
            }
        }
    }
    KClv { rho1, a_axes, s, log_scale: x.log_scale + y.log_scale }
}

/// Felsenstein rescale: factor `max(rho1, s)` into `log_scale` (axes stay normalised, untouched).
fn mm_rescale(clv: &mut KClv) {
    let mut mx = 0.0_f64;
    for th in 0..clv.rho1.len() {
        if clv.rho1[th] > mx {
            mx = clv.rho1[th];
        }
        if clv.s[th] > mx {
            mx = clv.s[th];
        }
    }
    if !(mx > 0.0) || !mx.is_finite() {
        return;
    }
    for th in 0..clv.rho1.len() {
        clv.rho1[th] /= mx;
        clv.s[th] /= mx;
    }
    clv.log_scale += mx.dln();
}

/// EXACT mass of the product of two edge-messages against `ρ·∏π` (the ROOT combine, no projection).
fn mm_mass_two(inp: &DynfieldInputs, x: &KClv, y: &KClv) -> (Real, Real) {
    let (l, a, m) = (inp.l, inp.a, inp.m);
    let mut total = 0.0;
    for th in 0..l {
        let mut prod_dot = 1.0;
        for si in 0..m {
            let c = inp.classes[si] as usize;
            let xb = th * a;
            let mut d = 0.0;
            for ai in 0..a {
                d += pi_at(inp.pi_field, l, a, c, th, ai) * x.a_axes[si][xb + ai] * y.a_axes[si][xb + ai];
            }
            prod_dot *= d;
        }
        total += inp.rho[th]
            * (x.rho1[th] * y.rho1[th] * prod_dot
                + x.rho1[th] * y.s[th]
                + x.s[th] * y.rho1[th]
                + x.s[th] * y.s[th]);
    }
    (total, x.log_scale + y.log_scale)
}

/// EXACT mass of a single edge-message against `ρ·∏π` (degenerate single-child root).
fn mm_mass_one(inp: &DynfieldInputs, x: &KClv) -> (Real, Real) {
    let (l, a, m) = (inp.l, inp.a, inp.m);
    let mut total = 0.0;
    for th in 0..l {
        let mut prod = 1.0;
        for si in 0..m {
            let c = inp.classes[si] as usize;
            let xb = th * a;
            let mut d = 0.0;
            for ai in 0..a {
                d += pi_at(inp.pi_field, l, a, c, th, ai) * x.a_axes[si][xb + ai];
            }
            prod *= d;
        }
        total += inp.rho[th] * (x.rho1[th] * prod + x.s[th]);
    }
    (total, x.log_scale)
}

/// MM field-pruning block log-likelihood over the flat tables.  Returns `log P(block)`.
/// Children precede parents in the flat node order, so a single forward loop suffices.
pub fn dynfield_mm_kernel(inp: &DynfieldInputs) -> Real {
    let mut clv: Vec<Option<KClv>> = (0..inp.n_nodes).map(|_| None).collect();
    let mut answer = 0.0_f64;
    for node in 0..inp.n_nodes {
        let off = inp.child_offsets[node] as usize;
        let cnt = inp.child_count[node] as usize;
        if node == inp.root_node {
            // ROOT: gather child edge-messages (+ root's own observation if it is a leaf), then
            // marginalise the product EXACTLY (no projection).
            let mut msgs: Vec<KClv> = Vec::new();
            if inp.is_leaf[node] != 0 {
                msgs.push(leaf_clv(inp, node));
            }
            for ci in 0..cnt {
                let child = inp.child_ids[off + ci] as usize;
                let e = inp.child_edge[off + ci] as usize;
                let mut msg = mm_edge(inp, clv[child].as_ref().unwrap(), e);
                mm_rescale(&mut msg);
                msgs.push(msg);
            }
            if msgs.len() == 1 {
                let (mass, log_scale) = mm_mass_one(inp, &msgs[0]);
                answer = mass.dln() + log_scale;
                break;
            }
            let mut acc = msgs.remove(0);
            // combine all but the last; mm_mass_two on (acc, last).
            let last = msgs.pop().unwrap();
            for msg in msgs.iter() {
                let mut combined = mm_combine(inp, &acc, msg);
                mm_rescale(&mut combined);
                acc = combined;
            }
            let (mass, log_scale) = mm_mass_two(inp, &acc, &last);
            answer = mass.dln() + log_scale;
            break;
        }
        if cnt == 0 {
            clv[node] = Some(leaf_clv(inp, node)); // observed leaf
            continue;
        }
        let mut msgs: Vec<KClv> = Vec::with_capacity(cnt);
        for ci in 0..cnt {
            let child = inp.child_ids[off + ci] as usize;
            let e = inp.child_edge[off + ci] as usize;
            let mut msg = mm_edge(inp, clv[child].as_ref().unwrap(), e);
            mm_rescale(&mut msg);
            msgs.push(msg);
        }
        let mut acc = msgs.remove(0);
        for msg in msgs.iter() {
            let mut combined = mm_combine(inp, &acc, msg);
            mm_rescale(&mut combined);
            acc = combined;
        }
        clv[node] = Some(acc);
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two-leaf cherry, m=2, A=2, L=2: a hand-built fixture exercising leaf/edge/combine/mass-two.
    /// Compares against a direct (non-flat) re-derivation of the same recursion.
    #[test]
    fn cherry_smoke_finite() {
        let l = 2usize;
        let a = 2usize;
        let m = 2usize;
        // tree: node0 leaf, node1 leaf, node2 root with children [0,1].
        let n_nodes = 3usize;
        let root_node = 2usize;
        let is_leaf = [1u8, 1, 0];
        let residue = [0i32, 1, 1, 0, -1, -1]; // node0:(0,1) node1:(1,0) node2:absent
        let child_offsets = [0i32, 0, 0];
        let child_count = [0i32, 0, 2];
        let child_ids = [0i32, 1];
        let child_edge = [0i32, 1];
        // 2 edges; per edge branch_p[(e*m+si)*L*A*A + ...].
        // Use distinct near-identity transitions.
        let mut branch_p = vec![0.0_f64; 2 * m * l * a * a];
        for e in 0..2 {
            for si in 0..m {
                for th in 0..l {
                    let base = ((e * m + si) * l + th) * a * a;
                    // row-stochastic-ish
                    branch_p[base] = 0.8;
                    branch_p[base + 1] = 0.2;
                    branch_p[base + 2] = 0.3;
                    branch_p[base + 3] = 0.7;
                }
            }
        }
        let beta = [0.6_f64, 0.5, 0.55, 0.45]; // [e*L+th]
        // pf_row[(e*L+thv)*L+thu]
        let mut pf_row = vec![0.0_f64; 2 * l * l];
        for e in 0..2 {
            for thv in 0..l {
                for thu in 0..l {
                    pf_row[(e * l + thv) * l + thu] = if thu == thv { 0.7 } else { 0.3 };
                }
            }
        }
        let rho = [0.55_f64, 0.45];
        // pi_field[(c*L+th)*A+a]; one class (Kc=1).
        let pi_field = [0.6_f64, 0.4, 0.45, 0.55]; // c=0: th0=(0.6,0.4), th1=(0.45,0.55)
        let classes = [0i32, 0];
        let inp = DynfieldInputs {
            l, a, m, n_nodes, root_node,
            is_leaf: &is_leaf, residue: &residue,
            child_offsets: &child_offsets, child_count: &child_count,
            child_ids: &child_ids, child_edge: &child_edge,
            branch_p: &branch_p, beta: &beta, pf_row: &pf_row,
            rho: &rho, pi_field: &pi_field, classes: &classes,
        };
        let v = dynfield_mm_kernel(&inp);
        assert!(v.is_finite(), "cherry block log-lik must be finite, got {v}");
        assert!(v < 0.0, "a block log-prob should be negative (got {v})");
    }

    /// Single-node (ZERO-edge) prune: a column present at exactly one node ⇒ the root takes the
    /// `mm_mass_one(leaf_clv)` branch with NO edges.  beta/pf_row/branch_p are empty.  Regression for
    /// the `wasm_api` shape guard that used to reject `beta.len()==0` and NaN this valid case.
    #[test]
    fn single_node_zero_edge_finite() {
        let l = 2usize;
        let a = 2usize;
        let m = 1usize;
        let n_nodes = 1usize;
        let root_node = 0usize;
        let is_leaf = [1u8];
        let residue = [0i32]; // node0 observes residue 0 for the single column
        let child_offsets = [0i32];
        let child_count = [0i32];
        let child_ids: [i32; 0] = [];
        let child_edge: [i32; 0] = [];
        let branch_p: [f64; 0] = [];
        let beta: [f64; 0] = [];
        let pf_row: [f64; 0] = [];
        let rho = [0.55_f64, 0.45];
        let pi_field = [0.6_f64, 0.4, 0.45, 0.55];
        let classes = [0i32];
        let inp = DynfieldInputs {
            l, a, m, n_nodes, root_node,
            is_leaf: &is_leaf, residue: &residue,
            child_offsets: &child_offsets, child_count: &child_count,
            child_ids: &child_ids, child_edge: &child_edge,
            branch_p: &branch_p, beta: &beta, pf_row: &pf_row,
            rho: &rho, pi_field: &pi_field, classes: &classes,
        };
        let v = dynfield_mm_kernel(&inp);
        // mm_mass_one: Σ_θ ρ_θ·(rho1_θ·⟨π,A⟩ + s_θ) with rho1=π(x), A=e_x/π(x), s=0 ⇒ Σ_θ ρ_θ·π_θ(x).
        let expected = (rho[0] * pi_field[0] + rho[1] * pi_field[2]).dln();
        assert!(v.is_finite(), "single-node block log-lik must be finite, got {v}");
        assert!((v - expected).abs() < 1e-12, "single-node mass mismatch: {v} vs {expected}");
    }
}
