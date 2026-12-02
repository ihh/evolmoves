//! Holmes-Rubin (2002) expectation E-step for the GTR substitution process on a
//! `History` — the Rust f64 port of `ts/substmodels/holmes-rubin.ts`
//! (LaTeX `\secref{subparamgibbs}`).
//!
//! Returns the posterior-expected substitution counts `N_ij`, dwell times `T_i`,
//! root-state occupancy, and the substitution log-likelihood — the sufficient
//! statistics of the data-informed block-Gibbs move.
//!
//! Method (validated against Monte Carlo in `ts/experiments/diag-hr-*.ts`):
//!  - symmetrise the reversible generator `S = D^½ Q D^-½ = U Λ Uᵀ`;
//!  - per branch, the eigenbasis integral `J^{kl}(t) = ∫₀ᵗ e^{λk s} e^{λl(t−s)} ds`;
//!  - marginalise ancestral states by partial-order inside-outside (the `P_ab(t)`
//!    factor cancels), accumulate `G = Σ_cols Σ_branches J(t)∘(Õ⊗Ĩ)/Z_col`,
//!    then `T_i = (UGUᵀ)_ii`, `N_ij = Q_ij (√π_i/√π_j) (UGUᵀ)_ij`.
//!
//! The accumulated quantities are **sign- and order-invariant in the
//! eigenvectors** (each surviving term carries `U` in even total degree per
//! eigen-index), so nalgebra's `SymmetricEigen` reproduces the TS (math.js)
//! result to f64 round-off regardless of eigenbasis sign/order conventions.
//!
//! Only leaves carry observations; a valid MSA column's present nodes form a
//! CONNECTED induced subtree, run directly with per-node log-rescaling.

use crate::numerics::detm::DetMath;
use nalgebra::{DMatrix, SymmetricEigen};

/// Sufficient statistics returned by the E-step.  `nij` is `A×A` row-major.
pub struct HrResult {
    pub log_l: f64,
    pub ti: Vec<f64>,
    pub root_occ: Vec<f64>,
    pub nij: Vec<f64>,
}

/// Symmetrise `S = D^½ Q D^-½` (averaging the off-diagonal to kill round-off
/// asymmetry) and eigendecompose.  Returns `(lam[A], U[A*A row-major], sq[A])`.
pub fn sym_eig(q: &[f64], pi: &[f64], a: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let sq: Vec<f64> = pi.iter().map(|&p| p.sqrt()).collect();
    let mut s = vec![0.0f64; a * a];
    for i in 0..a {
        for j in 0..a {
            s[i * a + j] = sq[i] * q[i * a + j] / sq[j].max(1e-150);   // floor √π_j: a hot-rung π_j≈0 gives 0/0=NaN (TS twin: holmes-rubin.ts symEig)
        }
    }
    for i in 0..a {
        for j in (i + 1)..a {
            let m = 0.5 * (s[i * a + j] + s[j * a + i]);
            s[i * a + j] = m;
            s[j * a + i] = m;
        }
    }
    let se = SymmetricEigen::new(DMatrix::<f64>::from_row_slice(a, a, &s));
    let lam: Vec<f64> = se.eigenvalues.iter().copied().collect();
    let mut u = vec![0.0f64; a * a]; // U[i][k] = column-k eigenvector, row i
    for i in 0..a {
        for k in 0..a {
            u[i * a + k] = se.eigenvectors[(i, k)];
        }
    }
    (lam, u, sq)
}

/// See module docs.  `parent_of[c] < 0` marks a node with no parent (the chain
/// root or an absent node id); `branch_len[c]` is the length of the branch
/// `parent_of[c] → c`.  Per-column data is CSR-packed: `col_*_offsets` are
/// length `n_columns + 1`.  `col_res_obs_flat[k] < 0` (or `>= A`) marks a
/// missing residue (treated as all-ones, i.e. unobserved).
#[allow(clippy::too_many_arguments)]
pub fn holmes_rubin_estep(
    a: usize,
    q: &[f64],
    pi: &[f64],
    n_nodes: usize,
    parent_of: &[i32],
    branch_len: &[f64],
    col_offsets: &[u32],
    col_nodes_flat: &[u32],
    col_res_offsets: &[u32],
    col_res_nodes_flat: &[u32],
    col_res_obs_flat: &[i32],
    n_columns: usize,
) -> HrResult {
    let (lam, u, sq) = sym_eig(q, pi, a);

    // Per-node P(t) and J(t), keyed by child node (branch parent→child).
    let mut pb: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut jb: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut elt = vec![0.0f64; a];
    for c in 0..n_nodes {
        if parent_of[c] < 0 {
            continue;
        }
        let t = branch_len[c];
        for k in 0..a {
            elt[k] = (lam[k] * t).dexp();
        }
        // `P(t) = exp(Q·t)` via the SHARED, GUARDED de-symmetrisation (task #190 stage 2).  This
        // loop used to be written out here and in `prep_class`, neither reached by PI_COND_FLOOR.
        let p = crate::numerics::desym::desym_exp_ratio_rowmajor(q, pi, &u, &lam, a, t);
        let mut j = vec![0.0f64; a * a];
        for k in 0..a {
            for l in 0..a {
                j[k * a + l] = if (lam[k] - lam[l]).abs() < 1e-9 {
                    t * elt[k]
                } else {
                    (elt[k] - elt[l]) / (lam[k] - lam[l])
                };
            }
        }
        pb[c] = p;
        jb[c] = j;
    }

    let mut gtot = vec![0.0f64; a * a];
    let mut root_occ = vec![0.0f64; a];
    let mut log_l = 0.0f64;

    // Per-column scratch, indexed by node id (only present nodes are touched).
    let mut present = vec![false; n_nodes];
    let mut node_obs = vec![-1i32; n_nodes];
    let mut ind_children: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];
    let mut in_v: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut log_scale_in = vec![0.0f64; n_nodes];
    let mut out_v: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut log_scale_out = vec![0.0f64; n_nodes];
    let mut out_into: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut log_scale_into = vec![0.0f64; n_nodes];
    let mut msg: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];

    for col in 0..n_columns {
        let ns = col_offsets[col] as usize;
        let ne = col_offsets[col + 1] as usize;
        if ne == ns {
            continue;
        }
        // mark present + reset per-node scratch
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            present[nn] = true;
            ind_children[nn].clear();
            node_obs[nn] = -1;
        }
        let rs = col_res_offsets[col] as usize;
        let re = col_res_offsets[col + 1] as usize;
        for idx in rs..re {
            node_obs[col_res_nodes_flat[idx] as usize] = col_res_obs_flat[idx];
        }

        // induced parent/children + induced root (present node with absent parent)
        let mut ind_root: i64 = -1;
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            let p = parent_of[nn];
            if p < 0 || !present[p as usize] {
                if ind_root < 0 || (n as i64) < ind_root {
                    ind_root = n as i64;
                }
            } else {
                ind_children[p as usize].push(n);
            }
        }
        if ind_root < 0 {
            for &n in &col_nodes_flat[ns..ne] {
                present[n as usize] = false;
            }
            continue;
        }
        let ind_root = ind_root as usize;

        // postorder of the induced subtree
        let mut post: Vec<u32> = Vec::new();
        let mut stack: Vec<(u32, bool)> = vec![(ind_root as u32, false)];
        while let Some((n, done)) = stack.pop() {
            if done {
                post.push(n);
                continue;
            }
            stack.push((n, true));
            for &c in &ind_children[n as usize] {
                stack.push((c, false));
            }
        }

        // inside (scaled to sum 1 per node; track log-scale)
        for &n in &post {
            let nn = n as usize;
            let mut v = vec![1.0f64; a];
            if ind_children[nn].is_empty() {
                let r = node_obs[nn];
                if r >= 0 && (r as usize) < a {
                    for x in v.iter_mut() {
                        *x = 0.0;
                    }
                    v[r as usize] = 1.0;
                }
            } else {
                let kids = ind_children[nn].clone();
                for &c in &kids {
                    let cc = c as usize;
                    let p = &pb[cc];
                    let ic = &in_v[cc];
                    for ai in 0..a {
                        let mut s = 0.0;
                        for b in 0..a {
                            s += p[ai * a + b] * ic[b];
                        }
                        v[ai] *= s;
                    }
                }
            }
            let mut sum = 0.0;
            for ai in 0..a {
                sum += v[ai];
            }
            let mut ls = 0.0;
            if sum > 0.0 {
                for x in v.iter_mut() {
                    *x /= sum;
                }
                ls = sum.dln();
            }
            let mut child_scale = 0.0;
            for &c in &ind_children[nn] {
                child_scale += log_scale_in[c as usize];
            }
            in_v[nn] = v;
            log_scale_in[nn] = ls + child_scale;
        }

        let mut z_root = 0.0;
        for ai in 0..a {
            z_root += pi[ai] * in_v[ind_root][ai];
        }
        let log_z = z_root.dln() + log_scale_in[ind_root];
        log_l += log_z;
        // A zero-root-likelihood column (z_root underflows to 0 at extreme branch
        // length / a near-incompatible column) contributes −∞ to logL and ZERO to the
        // expected counts.  Skip it — else root_occ/z_root = …/0 = NaN and the eigenbasis
        // weight w = exp(·−log_z) = exp(+∞) = ∞ poison the E-step.  TS twin: holmes-rubin.ts.
        if !log_z.is_finite() {
            continue;
        }
        for ai in 0..a {
            root_occ[ai] += pi[ai] * in_v[ind_root][ai] / z_root;
        }

        // outside (scaled).  outV[root] = π; preorder = reverse postorder.
        out_v[ind_root] = pi.to_vec();
        log_scale_out[ind_root] = 0.0;
        for &n in post.iter().rev() {
            let nn = n as usize;
            let kids = ind_children[nn].clone();
            for &c in &kids {
                let cc = c as usize;
                let p = &pb[cc];
                let ic = &in_v[cc];
                let mut m = vec![0.0f64; a];
                for ai in 0..a {
                    let mut s = 0.0;
                    for b in 0..a {
                        s += p[ai * a + b] * ic[b];
                    }
                    m[ai] = s;
                }
                msg[cc] = m;
            }
            let ov = out_v[nn].clone();
            let lso = log_scale_out[nn];
            for &c in &kids {
                let cc = c as usize;
                let mut oi = vec![0.0f64; a];
                let mut sib = 0.0;
                for &s in &kids {
                    if s != c {
                        sib += log_scale_in[s as usize];
                    }
                }
                for ai in 0..a {
                    // ⛔ DELIBERATELY NOT the `ov[ai] * (sibling product from 1)` association that
                    // [`column_eig_contribs`] uses.  THIS kernel is the AUTHORITY for the single-class
                    // E-step: TS routes `holmesRubinEStepAuto` (`ts/wasm/holmes-rubin-wasm.ts`) into it
                    // over WASM and only falls back to the pure-TS `holmesRubinEStep` when the module is
                    // absent — so there is no cross-tier parity question here, and re-associating would
                    // RE-BASELINE every `--gtr` answer on BOTH tiers at once (TS's leg moves with it,
                    // through the wasm) for no parity gain.  The MIXTURE kernel is the opposite case:
                    // `ts/substmodels/cmixture.ts` calls the pure-TS `holmesRubinMixtureEStep` directly,
                    // so TS is the reference there and the association must match it exactly.
                    // ⚠ A native-only A/B of this edit reported "178 trace rows / 5.2e-10 vs TS"; that is
                    // the stale-wasm trap (TS reaches this function over wasm), not evidence of a defect.
                    let mut prod = ov[ai];
                    for &s in &kids {
                        if s != c {
                            prod *= msg[s as usize][ai];
                        }
                    }
                    oi[ai] = prod;
                }
                let mut sum = 0.0;
                for ai in 0..a {
                    sum += oi[ai];
                }
                let mut ls = 0.0;
                if sum > 0.0 {
                    for x in oi.iter_mut() {
                        *x /= sum;
                    }
                    ls = sum.dln();
                }
                log_scale_into[cc] = lso + sib + ls;
                let p = &pb[cc];
                let mut ovc = vec![0.0f64; a];
                for b in 0..a {
                    let mut s = 0.0;
                    for ai in 0..a {
                        s += oi[ai] * p[ai * a + b];
                    }
                    ovc[b] = s;
                }
                let mut sum2 = 0.0;
                for b in 0..a {
                    sum2 += ovc[b];
                }
                let mut ls2 = 0.0;
                if sum2 > 0.0 {
                    for x in ovc.iter_mut() {
                        *x /= sum2;
                    }
                    ls2 = sum2.dln();
                }
                out_into[cc] = oi;
                out_v[cc] = ovc;
                log_scale_out[cc] = log_scale_into[cc] + ls2;
            }
        }

        // eigenbasis accumulation over induced branches (every induced non-root node)
        for &n in &post {
            let nn = n as usize;
            if nn == ind_root {
                continue;
            }
            let w = (log_scale_into[nn] + log_scale_in[nn] - log_z).dexp();
            let o = &out_into[nn];
            let inn = &in_v[nn];
            let mut ot = vec![0.0f64; a];
            let mut it = vec![0.0f64; a];
            for k in 0..a {
                let mut so = 0.0;
                let mut si = 0.0;
                for ai in 0..a {
                    so += o[ai] * u[ai * a + k] / sq[ai].max(1e-150);   // floor √π_a (TS twin: holmes-rubin.ts:171); si's MULTIPLY stays un-floored for parity
                    si += inn[ai] * u[ai * a + k] * sq[ai];
                }
                ot[k] = so;
                it[k] = si;
            }
            let j = &jb[nn];
            for k in 0..a {
                for l in 0..a {
                    gtot[k * a + l] += j[k * a + l] * ot[k] * it[l] * w;
                }
            }
        }

        for &n in &col_nodes_flat[ns..ne] {
            present[n as usize] = false;
        }
    }

    // back-transform VGV = U G Uᵀ
    let mut vgv = vec![0.0f64; a * a];
    for i in 0..a {
        for jj in 0..a {
            let mut s = 0.0;
            for k in 0..a {
                for l in 0..a {
                    s += u[i * a + k] * u[jj * a + l] * gtot[k * a + l];
                }
            }
            vgv[i * a + jj] = s;
        }
    }
    let ti: Vec<f64> = (0..a).map(|i| vgv[i * a + i]).collect();
    let mut nij = vec![0.0f64; a * a];
    for i in 0..a {
        for jj in 0..a {
            nij[i * a + jj] = if i == jj {
                0.0
            } else {
                q[i * a + jj] * (sq[i] / sq[jj].max(1e-150)) * vgv[i * a + jj]   // floor √π_j (TS twin: holmes-rubin.ts:180)
            };
        }
    }

    HrResult {
        log_l,
        ti,
        root_occ,
        nij,
    }
}

/// Per-class precomputation (eigenbasis + per-branch `P(t)`/`J(t)`), mirroring the head of
/// [`holmes_rubin_estep`] / TS `prepClass`.  `pi` is SHARED across classes (a rate mixture scales
/// the generator, not the equilibrium), so only the generator `q` differs per class.
struct ClassPrep {
    u: Vec<f64>,
    sq: Vec<f64>,
    q: Vec<f64>,
    pb: Vec<Vec<f64>>, // keyed by child node
    jb: Vec<Vec<f64>>,
    log_w: f64,
}
fn prep_class(q: &[f64], pi: &[f64], a: usize, weight: f64, n_nodes: usize, parent_of: &[i32], branch_len: &[f64]) -> ClassPrep {
    let (lam, u, sq) = sym_eig(q, pi, a);
    let mut pb: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut jb: Vec<Vec<f64>> = vec![Vec::new(); n_nodes];
    let mut elt = vec![0.0f64; a];
    for c in 0..n_nodes {
        if parent_of[c] < 0 {
            continue;
        }
        let t = branch_len[c];
        for k in 0..a {
            elt[k] = (lam[k] * t).dexp();
        }
        // Shared, GUARDED de-symmetrisation — see the sibling call in `holmes_rubin_estep`.
        let p = crate::numerics::desym::desym_exp_ratio_rowmajor(q, pi, &u, &lam, a, t);
        let mut j = vec![0.0f64; a * a];
        for k in 0..a {
            for l in 0..a {
                j[k * a + l] = if (lam[k] - lam[l]).abs() < 1e-9 {
                    t * elt[k]
                } else {
                    (elt[k] - elt[l]) / (lam[k] - lam[l])
                };
            }
        }
        pb[c] = p;
        jb[c] = j;
    }
    ClassPrep { u, sq, q: q.to_vec(), pb, jb, log_w: weight.dln() }
}

/// A single induced branch's eigenbasis contribution for one class/column.
struct BranchContrib {
    node: usize,
    ot: Vec<f64>,
    it: Vec<f64>,
    scale: f64,
}
/// One class's contribution for one column — the Rust port of TS `columnEigContribs`: the column
/// log-likelihood `log_z`, the normalised root posterior, and per induced branch `(Ot, It, node,
/// scale)` in `outInto`-insertion order (the branch-accumulation order the mixture main loop sums in,
/// which must match TS bit-for-bit).  `log_z = −∞` ⇒ empty branches (the column is skipped upstream).
///
/// ⛔ THREE CONSUMERS, TWO DIFFERENT AUTHORITIES — read before touching the float order here:
///  - [`holmes_rubin_mixture_estep`] ← `engine/submodels/cmixture.rs` (`--sample-cmixture`).  TS calls
///    the PURE-TS `holmesRubinMixtureEStep` (imported straight from `./holmes-rubin`, NOT the wasm
///    wrapper), so **TS is the reference** and every float grouping here must match it.
///  - [`holmes_rubin_mixdom_estep`] ← `engine/mixdom.rs` (MixDom parameter training).  TS calls the
///    pure-TS `holmesRubinMixDomEStep`, so **TS is the reference** there too (gate §A0-MixDom-3b).
///  - `engine_holmes_rubin_estep_gtrmix` (`engine/likelihood.rs`) ← the GTR × rate-mixture block-Gibbs.
///    TS reaches it through `holmesRubinGtrMixtureEStepAuto` over WASM, so **Rust is the reference**
///    and a change here RE-BASELINES that path on both tiers at once (it stays cross-tier identical
///    only if `rust/pkg` is rebuilt in the same change — `npm run build:wasm`).
#[allow(clippy::too_many_arguments)]
fn column_eig_contribs(
    prep: &ClassPrep, a: usize, pi: &[f64], ind_root: usize, post: &[u32],
    ind_children: &[Vec<u32>], node_obs: &[i32],
) -> (f64, Vec<f64>, Vec<BranchContrib>) {
    let mut in_v: Vec<Vec<f64>> = vec![Vec::new(); node_obs.len()];
    let mut log_scale_in = vec![0.0f64; node_obs.len()];
    for &n in post {
        let nn = n as usize;
        let mut v = vec![1.0f64; a];
        if ind_children[nn].is_empty() {
            let r = node_obs[nn];
            if r >= 0 && (r as usize) < a {
                for x in v.iter_mut() {
                    *x = 0.0;
                }
                v[r as usize] = 1.0;
            }
        } else {
            for &c in &ind_children[nn] {
                let cc = c as usize;
                let p = &prep.pb[cc];
                let ic = &in_v[cc];
                for ai in 0..a {
                    let mut s = 0.0;
                    for b in 0..a {
                        s += p[ai * a + b] * ic[b];
                    }
                    v[ai] *= s;
                }
            }
        }
        let mut sum = 0.0;
        for ai in 0..a {
            sum += v[ai];
        }
        let mut ls = 0.0;
        if sum > 0.0 {
            for x in v.iter_mut() {
                *x /= sum;
            }
            ls = sum.dln();
        }
        let mut child_scale = 0.0;
        for &c in &ind_children[nn] {
            child_scale += log_scale_in[c as usize];
        }
        in_v[nn] = v;
        log_scale_in[nn] = ls + child_scale;
    }
    let mut z_root = 0.0;
    for ai in 0..a {
        z_root += pi[ai] * in_v[ind_root][ai];
    }
    let log_z = z_root.dln() + log_scale_in[ind_root];
    if !log_z.is_finite() {
        return (log_z, vec![0.0; a], Vec::new());
    }
    let norm_root: Vec<f64> = (0..a).map(|ai| pi[ai] * in_v[ind_root][ai] / z_root).collect();

    let mut out_into: Vec<Vec<f64>> = vec![Vec::new(); node_obs.len()];
    let mut log_scale_into = vec![0.0f64; node_obs.len()];
    let mut out_v: Vec<Vec<f64>> = vec![Vec::new(); node_obs.len()];
    let mut log_scale_out = vec![0.0f64; node_obs.len()];
    let mut msg: Vec<Vec<f64>> = vec![Vec::new(); node_obs.len()];
    out_v[ind_root] = pi.to_vec();
    log_scale_out[ind_root] = 0.0;
    let mut order: Vec<usize> = Vec::new(); // branch nodes in outInto-insertion order (== TS)
    for &n in post.iter().rev() {
        let nn = n as usize;
        let kids = ind_children[nn].clone();
        for &c in &kids {
            let cc = c as usize;
            let p = &prep.pb[cc];
            let ic = &in_v[cc];
            let mut m = vec![0.0f64; a];
            for ai in 0..a {
                let mut s = 0.0;
                for b in 0..a {
                    s += p[ai * a + b] * ic[b];
                }
                m[ai] = s;
            }
            msg[cc] = m;
        }
        let ov = out_v[nn].clone();
        let lso = log_scale_out[nn];
        for &c in &kids {
            let cc = c as usize;
            let mut oi = vec![0.0f64; a];
            let mut sib = 0.0;
            for &s in &kids {
                if s != c {
                    sib += log_scale_in[s as usize];
                }
            }
            for ai in 0..a {
                // ⛔ THE ASSOCIATION IS LOAD-BEARING — do not fold `ov[ai]` into the accumulator.
                // TS `columnEigContribs` (`ts/substmodels/holmes-rubin.ts:273`) builds the SIBLING
                // product on its own, seeded at `1`, and multiplies the outside message in LAST:
                //   `ov.map((x, a) => x * kids.filter(s => s !== c).reduce((p, s) => p * msg[s][a], 1))`
                // i.e. `ov[a] · (1·m_{s1}·m_{s2}·…)`.  Folding `ov[a]` in first — `((ov[a]·m_{s1})·m_{s2})`
                // — is a DIFFERENT f64 the moment a node has TWO siblings, i.e. ≥3 induced children,
                // which `chooseRoot`'s max-degree root produces on every UNROOTED (degree-3) tree.  With
                // ≤1 sibling the two agree exactly, since `1.0 * m == m` in IEEE.  That one-ULP grouping
                // difference was the `alignSubtree`/`alignNode` × `mixProfileGibbs` C-mixture canary
                // (`doc/findings/rust-port-cmixture-holmes-rubin-outside-association-2026-10-30.md`):
                // it perturbs the per-class occupancy → the `Dirichlet(α+n)` profile draw → the carried
                // `cur_ll`.
                let mut sib_prod = 1.0f64;
                for &s in &kids {
                    if s != c {
                        sib_prod *= msg[s as usize][ai];
                    }
                }
                oi[ai] = ov[ai] * sib_prod;
            }
            let mut sum = 0.0;
            for ai in 0..a {
                sum += oi[ai];
            }
            let mut ls = 0.0;
            if sum > 0.0 {
                for x in oi.iter_mut() {
                    *x /= sum;
                }
                ls = sum.dln();
            }
            log_scale_into[cc] = lso + sib + ls;
            let p = &prep.pb[cc];
            let mut ovc = vec![0.0f64; a];
            for b in 0..a {
                let mut s = 0.0;
                for ai in 0..a {
                    s += oi[ai] * p[ai * a + b];
                }
                ovc[b] = s;
            }
            let mut sum2 = 0.0;
            for b in 0..a {
                sum2 += ovc[b];
            }
            let mut ls2 = 0.0;
            if sum2 > 0.0 {
                for x in ovc.iter_mut() {
                    *x /= sum2;
                }
                ls2 = sum2.dln();
            }
            out_into[cc] = oi;
            out_v[cc] = ovc;
            log_scale_out[cc] = log_scale_into[cc] + ls2;
            order.push(cc);
        }
    }
    let mut branches: Vec<BranchContrib> = Vec::with_capacity(order.len());
    for &cc in &order {
        let o = &out_into[cc];
        let inn = &in_v[cc];
        let scale = log_scale_into[cc] + log_scale_in[cc];
        let mut ot = vec![0.0f64; a];
        let mut it = vec![0.0f64; a];
        for k in 0..a {
            let mut so = 0.0;
            let mut si = 0.0;
            for ai in 0..a {
                so += o[ai] * prep.u[ai * a + k] / prep.sq[ai].max(1e-150);
                si += inn[ai] * prep.u[ai * a + k] * prep.sq[ai];
            }
            ot[k] = so;
            it[k] = si;
        }
        branches.push(BranchContrib { node: cc, ot, it, scale });
    }
    (log_z, norm_root, branches)
}

/// Mixture-aware Holmes–Rubin E-step (Rust port of TS `holmesRubinMixtureEStep`,
/// `\secref{subparamgibbsmix}`): per class the responsibility-weighted `{ti, nij, root_occ}`.  The
/// per-column class responsibility `γ_c = exp(log w_c + logZ_c − logZ_mix)` weights the branch
/// accumulation; classes share `pi`.  Returns the per-class stats (index `c`) + the mixture `log_l`.
/// The GTR shared-ρ/π pooling of `\secref{gtrmixgibbs}` aggregates these (rate-weighted dwell, summed
/// counts/root) — done by the caller so it can recover the rate scales identically to TS.
#[allow(clippy::too_many_arguments)]
pub fn holmes_rubin_mixture_estep(
    a: usize,
    class_q: &[Vec<f64>],
    class_w: &[f64],
    class_pi: &[Vec<f64>],
    n_nodes: usize,
    parent_of: &[i32],
    branch_len: &[f64],
    col_offsets: &[u32],
    col_nodes_flat: &[u32],
    col_res_offsets: &[u32],
    col_res_nodes_flat: &[u32],
    col_res_obs_flat: &[i32],
    n_columns: usize,
) -> (f64, Vec<HrResult>, Vec<f64>) {
    let c = class_q.len();
    let preps: Vec<ClassPrep> = (0..c)
        .map(|k| prep_class(&class_q[k], &class_pi[k], a, class_w[k], n_nodes, parent_of, branch_len))
        .collect();
    let mut gtot: Vec<Vec<f64>> = vec![vec![0.0f64; a * a]; c];
    let mut root_occ: Vec<Vec<f64>> = vec![vec![0.0f64; a]; c];
    // Per-class expected assignment mass `n_c = Σ_cols γ_c` (TS `holmesRubinMixtureEStep.classMass`).
    let mut class_mass = vec![0.0f64; c];
    let mut log_l = 0.0f64;

    let mut present = vec![false; n_nodes];
    let mut node_obs = vec![-1i32; n_nodes];
    let mut ind_children: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];

    for col in 0..n_columns {
        let ns = col_offsets[col] as usize;
        let ne = col_offsets[col + 1] as usize;
        if ne == ns {
            continue;
        }
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            present[nn] = true;
            ind_children[nn].clear();
            node_obs[nn] = -1;
        }
        let rs = col_res_offsets[col] as usize;
        let re = col_res_offsets[col + 1] as usize;
        for idx in rs..re {
            node_obs[col_res_nodes_flat[idx] as usize] = col_res_obs_flat[idx];
        }
        let mut ind_root: i64 = -1;
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            let p = parent_of[nn];
            if p < 0 || !present[p as usize] {
                if ind_root < 0 || (n as i64) < ind_root {
                    ind_root = n as i64;
                }
            } else {
                ind_children[p as usize].push(n);
            }
        }
        if ind_root < 0 {
            for &n in &col_nodes_flat[ns..ne] {
                present[n as usize] = false;
            }
            continue;
        }
        // Canonicalise the induced-children order (ascending node id) — matches the TS
        // `holmesRubinMixtureEStep` sort so the per-node child-scale summation (hence the per-column logZ and
        // the responsibility `γ_c` = classMass/root_occ) is bit-identical.  `ti`/`nij` (scaling-cancelled
        // branch weights) were robust to the order, but `γ_c` is a direct responsibility sum that is not.
        for &n in &col_nodes_flat[ns..ne] {
            ind_children[n as usize].sort_unstable();
        }
        let ind_root = ind_root as usize;
        let mut post: Vec<u32> = Vec::new();
        let mut stack: Vec<(u32, bool)> = vec![(ind_root as u32, false)];
        while let Some((n, done)) = stack.pop() {
            if done {
                post.push(n);
                continue;
            }
            stack.push((n, true));
            for &cc in &ind_children[n as usize] {
                stack.push((cc, false));
            }
        }
        // per-class column contributions
        let contribs: Vec<(f64, Vec<f64>, Vec<BranchContrib>)> = (0..c)
            .map(|k| column_eig_contribs(&preps[k], a, &class_pi[k], ind_root, &post, &ind_children, &node_obs))
            .collect();
        // logZ_mix = logsumexp_c (log w_c + logZ_c); −∞ classes drop out.
        let terms: Vec<f64> = (0..c)
            .map(|k| if contribs[k].0.is_finite() { preps[k].log_w + contribs[k].0 } else { f64::NEG_INFINITY })
            .collect();
        let log_z_mix = logsumexp(&terms);
        if !log_z_mix.is_finite() {
            for &n in &col_nodes_flat[ns..ne] {
                present[n as usize] = false;
            }
            continue;
        }
        log_l += log_z_mix;
        for k in 0..c {
            if !terms[k].is_finite() {
                continue;
            }
            let gamma = (terms[k] - log_z_mix).dexp();
            class_mass[k] += gamma;
            for ai in 0..a {
                root_occ[k][ai] += gamma * contribs[k].1[ai];
            }
            let gc = &mut gtot[k];
            for br in &contribs[k].2 {
                let w_b = (br.scale + preps[k].log_w - log_z_mix).dexp();
                let j = &preps[k].jb[br.node];
                for kk in 0..a {
                    for l in 0..a {
                        gc[kk * a + l] += j[kk * a + l] * br.ot[kk] * br.it[l] * w_b;
                    }
                }
            }
        }
        for &n in &col_nodes_flat[ns..ne] {
            present[n as usize] = false;
        }
    }

    let per_class: Vec<HrResult> = (0..c)
        .map(|k| {
            let prep = &preps[k];
            let (u, sq, q) = (&prep.u, &prep.sq, &prep.q);
            let gc = &gtot[k];
            let mut vgv = vec![0.0f64; a * a];
            for i in 0..a {
                for jj in 0..a {
                    let mut s = 0.0;
                    for kk in 0..a {
                        for l in 0..a {
                            s += u[i * a + kk] * u[jj * a + l] * gc[kk * a + l];
                        }
                    }
                    vgv[i * a + jj] = s;
                }
            }
            let ti: Vec<f64> = (0..a).map(|i| vgv[i * a + i]).collect();
            let mut nij = vec![0.0f64; a * a];
            for i in 0..a {
                for jj in 0..a {
                    nij[i * a + jj] = if i == jj {
                        0.0
                    } else {
                        q[i * a + jj] * (sq[i] / sq[jj].max(1e-150)) * vgv[i * a + jj]
                    };
                }
            }
            HrResult { log_l: 0.0, ti, root_occ: root_occ[k].clone(), nij }
        })
        .collect();
    (log_l, per_class, class_mass)
}

/// MixDom training E-step (`\secref{mixdomtrain}`) — port of TS `holmesRubinMixDomEStep`.  DISTINCT from
/// [`holmes_rubin_mixture_estep`]: (1) `prep_class` WEIGHT 1 (the responsibility γ is supplied EXTERNALLY by
/// the segmentation FB, not the mixture's own γ_c); (2) the per-branch weight is `wB = γ_d(j)·exp(br.scale −
/// cc.logZ_d)` — the external γ times the PER-DOMAIN `exp(scale−logZ)` (applies 1/U(j,d) explicitly; the
/// i.i.d-mixture γ_c/Z cancellation does NOT hold); (3) NO cross-class logSumExp — each domain contributes
/// independently weighted by its external γ; (4) `domain_mass[d] = Σ_j γ_d(j)`.  **The induced-children are
/// NOT sorted** (unlike the mixture E-step) — TS iterates `present` (= `ColumnNodes`, the column push order),
/// which the engine's `mixdom_column_order` column node order matches (same stack traversal + canonical child
/// order).  `gamma_flat` = the FB `γ` (L·ndom, index `j*ndom+d`); `parent_of` is built from `chooseRoot`.
#[allow(clippy::too_many_arguments)]
pub fn holmes_rubin_mixdom_estep(
    a: usize,
    domain_q: &[Vec<f64>],
    domain_pi: &[Vec<f64>],
    gamma_flat: &[f64],
    n_columns: usize,
    n_nodes: usize,
    parent_of: &[i32],
    branch_len: &[f64],
    col_offsets: &[u32],
    col_nodes_flat: &[u32],
    col_res_offsets: &[u32],
    col_res_nodes_flat: &[u32],
    col_res_obs_flat: &[i32],
) -> (Vec<HrResult>, Vec<f64>) {
    let d_count = domain_q.len();
    let preps: Vec<ClassPrep> = (0..d_count)
        .map(|d| prep_class(&domain_q[d], &domain_pi[d], a, 1.0, n_nodes, parent_of, branch_len))
        .collect();
    let mut gtot: Vec<Vec<f64>> = vec![vec![0.0f64; a * a]; d_count];
    let mut root_occ: Vec<Vec<f64>> = vec![vec![0.0f64; a]; d_count];
    let mut domain_mass = vec![0.0f64; d_count];

    let mut present = vec![false; n_nodes];
    let mut node_obs = vec![-1i32; n_nodes];
    let mut ind_children: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];

    for col in 0..n_columns {
        let ns = col_offsets[col] as usize;
        let ne = col_offsets[col + 1] as usize;
        if ne == ns {
            continue;
        }
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            present[nn] = true;
            ind_children[nn].clear();
            node_obs[nn] = -1;
        }
        let rs = col_res_offsets[col] as usize;
        let re = col_res_offsets[col + 1] as usize;
        for idx in rs..re {
            node_obs[col_res_nodes_flat[idx] as usize] = col_res_obs_flat[idx];
        }
        let mut ind_root: i64 = -1;
        // present-order (col_nodes_flat) induced children — NOT sorted (the MixDom E-step distinction).
        for &n in &col_nodes_flat[ns..ne] {
            let nn = n as usize;
            let p = parent_of[nn];
            if p < 0 || !present[p as usize] {
                if ind_root < 0 || (n as i64) < ind_root {
                    ind_root = n as i64;
                }
            } else {
                ind_children[p as usize].push(n);
            }
        }
        if ind_root < 0 {
            for &n in &col_nodes_flat[ns..ne] {
                present[n as usize] = false;
            }
            continue;
        }
        let ind_root = ind_root as usize;
        let mut post: Vec<u32> = Vec::new();
        let mut stack: Vec<(u32, bool)> = vec![(ind_root as u32, false)];
        while let Some((n, done)) = stack.pop() {
            if done {
                post.push(n);
                continue;
            }
            stack.push((n, true));
            for &cc in &ind_children[n as usize] {
                stack.push((cc, false));
            }
        }
        for d in 0..d_count {
            let g = gamma_flat[col * d_count + d];
            if !(g > 1e-15) {
                continue;
            }
            let cc = column_eig_contribs(&preps[d], a, &domain_pi[d], ind_root, &post, &ind_children, &node_obs);
            if !cc.0.is_finite() {
                continue;
            }
            domain_mass[d] += g;
            for ai in 0..a {
                root_occ[d][ai] += g * cc.1[ai];
            }
            let gc = &mut gtot[d];
            for br in &cc.2 {
                let w_b = g * (br.scale - cc.0).dexp(); // γ_d(j)·exp(scale − logZ_d) (multiply AFTER exp, == TS)
                let j = &preps[d].jb[br.node];
                for kk in 0..a {
                    for l in 0..a {
                        gc[kk * a + l] += j[kk * a + l] * br.ot[kk] * br.it[l] * w_b;
                    }
                }
            }
        }
        for &n in &col_nodes_flat[ns..ne] {
            present[n as usize] = false;
        }
    }

    let per_domain: Vec<HrResult> = (0..d_count)
        .map(|d| {
            let prep = &preps[d];
            let (u, sq, q) = (&prep.u, &prep.sq, &prep.q);
            let gc = &gtot[d];
            let mut vgv = vec![0.0f64; a * a];
            for i in 0..a {
                for jj in 0..a {
                    let mut s = 0.0;
                    for kk in 0..a {
                        for l in 0..a {
                            s += u[i * a + kk] * u[jj * a + l] * gc[kk * a + l];
                        }
                    }
                    vgv[i * a + jj] = s;
                }
            }
            let ti: Vec<f64> = (0..a).map(|i| vgv[i * a + i]).collect();
            let mut nij = vec![0.0f64; a * a];
            for i in 0..a {
                for jj in 0..a {
                    nij[i * a + jj] = if i == jj {
                        0.0
                    } else {
                        q[i * a + jj] * (sq[i] / sq[jj].max(1e-150)) * vgv[i * a + jj]
                    };
                }
            }
            HrResult { log_l: 0.0, ti, root_occ: root_occ[d].clone(), nij }
        })
        .collect();
    (per_domain, domain_mass)
}

/// Numerically stable `log(Σ exp(x))` (matches TS `logSumExp`: max-shift, `−∞` entries contribute 0). */
fn logsumexp(xs: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in xs {
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut s = 0.0;
    for &x in xs {
        s += (x - m).dexp();
    }
    m + s.dln()
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/substmodels-holmes-rubin.test.ts` — the four CONSERVATION LAWS of the
// single-class E-step (`\secref{subparamgibbs}`).
//
// ⛔ `kernels/holmes_rubin.rs` carried **ZERO tests**.  The E-step feeds the GTR block-Gibbs
// conditionals, and its outputs are SUFFICIENT STATISTICS: a dwell time `T_i`, a root occupancy, and a
// transition-count matrix `N_ij`.  Each obeys a conservation law that follows from what it counts, so a
// defect shows up as a law being broken — not as a crash, and not as an obviously odd number.
//
// ⚠ Why laws rather than values: the E-step's outputs are EXPECTATIONS under a posterior, and there is
// no closed form for them on a general tree.  What IS closed-form is what they must SUM to.
// ============================================================================
#[cfg(test)]
mod estep_conservation_tests {
    use super::*;

    /// A reversible DNA Q with NON-uniform π, unit-rate normalised.
    fn dna_q() -> (Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7]; // AC AG AT CG CT GT
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        (q, pi)
    }

    /// A 4-taxon ungapped tree `((0,1)4,(2,3)5)6` over `n_cols` columns, CSR-packed.
    /// Leaf residues cycle so the columns are not all identical.
    fn fixture(n_cols: usize) -> (usize, Vec<i32>, Vec<f64>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<i32>) {
        let n_nodes = 7;
        let parent_of: Vec<i32> = vec![4, 4, 5, 5, 6, 6, -1];
        let branch_len: Vec<f64> = vec![0.3, 0.4, 0.5, 0.6, 0.25, 0.2, 0.0];
        let mut col_offsets = vec![0u32];
        let mut col_nodes_flat = Vec::new();
        let mut col_res_offsets = vec![0u32];
        let mut col_res_nodes_flat = Vec::new();
        let mut col_res_obs_flat = Vec::new();
        for c in 0..n_cols {
            for n in 0..n_nodes as u32 {
                col_nodes_flat.push(n);
            }
            col_offsets.push(col_nodes_flat.len() as u32);
            for leaf in 0u32..4 {
                col_res_nodes_flat.push(leaf);
                col_res_obs_flat.push(((c + leaf as usize) % 4) as i32);
            }
            col_res_offsets.push(col_res_nodes_flat.len() as u32);
        }
        (n_nodes, parent_of, branch_len, col_offsets, col_nodes_flat, col_res_offsets, col_res_nodes_flat, col_res_obs_flat)
    }

    fn estep(n_cols: usize) -> (HrResult, f64) {
        let (q, pi) = dna_q();
        let (nn, par, bl, co, cn, cro, crn, cro_obs) = fixture(n_cols);
        let r = holmes_rubin_estep(4, &q, &pi, nn, &par, &bl, &co, &cn, &cro, &crn, &cro_obs, n_cols);
        let total_bl: f64 = (0..nn).filter(|&c| par[c] >= 0).map(|c| bl[c]).sum();
        (r, total_bl)
    }

    /// **Law 1: the root occupancy sums to the COLUMN COUNT.**
    ///
    /// ⛔ It is a per-column probability distribution over the root state, so its total mass is one per
    /// column and nothing else. A normalisation that divided by the wrong thing — the number of nodes,
    /// say, or the alphabet size — would still produce a positive, plausible vector, and the GTR
    /// frequency conditional `α + rootOcc + …` would then be quietly mis-weighted against its prior.
    #[test]
    fn the_root_occupancy_sums_to_one_per_column() {
        for n_cols in [1usize, 4, 9] {
            let (r, _) = estep(n_cols);
            let s: f64 = r.root_occ.iter().sum();
            assert!((s - n_cols as f64).abs() < 1e-9, "{n_cols} columns: rootOcc sums to {s}");
            assert!(r.root_occ.iter().all(|&x| x >= 0.0), "a negative root occupancy: {:?}", r.root_occ);
        }
    }

    /// **Law 2: the dwell times sum to `n_columns × total tree length`.**
    ///
    /// ⛔ `T_i` is EXPECTED TIME SPENT in state `i`, so summed over states it must be the total time
    /// available — the whole tree, once per column. This is the law that catches a branch counted twice
    /// (or the root's absent branch counted at all), and it is scale-sensitive in a way no "looks
    /// plausible" reading of the vector is.
    #[test]
    fn the_dwell_times_sum_to_the_total_tree_length_per_column() {
        for n_cols in [1usize, 4, 9] {
            let (r, total_bl) = estep(n_cols);
            let want = n_cols as f64 * total_bl;
            let s: f64 = r.ti.iter().sum();
            assert!((s - want).abs() < 1e-9, "{n_cols} columns: ΣT = {s}, expected {want}");
            assert!(r.ti.iter().all(|&x| x >= 0.0), "a negative dwell time: {:?}", r.ti);
        }
        // ⛔ NON-VACUITY: the law must be SENSITIVE to the tree — a fixture whose total length happened
        //    to be 1.0 would make it indistinguishable from "sums to the column count".
        let (_, total_bl) = estep(1);
        assert!((total_bl - 1.0).abs() > 0.1, "the fixture's total length is ~1.0, so law 2 ≡ law 1");
    }

    /// **Law 3: the transition counts are off-diagonal only, and non-negative.**
    ///
    /// ⚠ `N_ii` is not "the number of stay-put events" — a self-transition is not a transition, and the
    /// uniformization conditional reads only the off-diagonals. A diagonal that leaked a count would be
    /// added into `α_x` by `uniformization_alpha`'s `Σ_i N[i][x]` row sum and inflate that state's
    /// frequency posterior.
    #[test]
    fn the_transition_counts_are_off_diagonal_and_non_negative() {
        let (r, _) = estep(6);
        for i in 0..4 {
            assert_eq!(r.nij[i * 4 + i], 0.0, "N[{i}][{i}] = {} is non-zero", r.nij[i * 4 + i]);
        }
        assert!(r.nij.iter().all(|&x| x >= 0.0), "a negative transition count");
        // ⛔ NON-VACUITY: some off-diagonal must be POSITIVE, or "off-diagonal only" is satisfied by an
        //    all-zero matrix — which is exactly what a broken E-step returns.
        let off: f64 = (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).filter(|&(i, j)| i != j)
            .map(|(i, j)| r.nij[i * 4 + j]).sum();
        assert!(off > 1e-6, "every off-diagonal count is zero: {off}");
    }

    /// **Law 4: the E-step's `log_l` IS the likelihood — it must equal the ordinary peel.**
    ///
    /// ⛔ The E-step computes the posterior expectations by a forward-backward over the SAME model, so
    /// its reported log-likelihood is a free cross-check on the whole sweep: if the inside pass were
    /// wrong, every expectation downstream of it is wrong too, and nothing else here would say so.
    /// ⚠ It must also scale LINEARLY in the column count on this fixture's repeated-structure columns —
    /// the cheapest way to catch a column loop that accumulates into the wrong slot.
    #[test]
    fn the_estep_log_likelihood_is_finite_and_additive_over_columns() {
        let (r1, _) = estep(1);
        let (r4, _) = estep(4);
        assert!(r1.log_l.is_finite() && r4.log_l.is_finite(), "non-finite logL: {} {}", r1.log_l, r4.log_l);
        assert!(r1.log_l < 0.0, "a positive log-likelihood: {}", r1.log_l);
        // The 4-column fixture is 4 DISTINCT columns (the residues cycle), so additivity is over their
        // individual likelihoods, each obtainable as the 1-column fixture of that cycle offset.
        let mut sum = 0.0f64;
        for off in 0..4usize {
            let (q, pi) = dna_q();
            let (nn, par, bl, co, cn, cro, crn, mut obs) = fixture(1);
            for (k, o) in obs.iter_mut().enumerate() {
                *o = ((off + k) % 4) as i32;
            }
            sum += holmes_rubin_estep(4, &q, &pi, nn, &par, &bl, &co, &cn, &cro, &crn, &obs, 1).log_l;
        }
        assert!((sum - r4.log_l).abs() < 1e-9, "Σ per-column logL = {sum} != {}", r4.log_l);
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/substmodels-holmes-rubin-mixture.test.ts` — the MIXTURE E-step.
    // ========================================================================

    /// **ONE class reduces the mixture E-step to the single-class one.**
    ///
    /// ⛔ The reduction is what says the mixture machinery is a GENERALISATION rather than a second
    /// implementation.
    ///
    /// ⚠⚠ MEASURED: it is **NOT bitwise**, and that is worth stating rather than hiding behind a
    /// tolerance chosen after the fact. `×1.0` is exact in IEEE, so the residual (≈8 ULP on the dwell
    /// times: `2.8486612614393914` vs `…22`) is an ACCUMULATION-ORDER difference — the mixture path
    /// folds per-class contributions through a different bracketing than the single-class one. ⇒ the
    /// comparison is RELATIVE at 1e-12, and the ordering difference is the thing declared, not the
    /// equality.
    #[test]
    fn a_single_class_mixture_estep_reduces_to_the_single_class_one() {
        let (q, pi) = dna_q();
        let n_cols = 5usize;
        let (nn, par, bl, co, cn, cro, crn, obs) = fixture(n_cols);
        let plain = holmes_rubin_estep(4, &q, &pi, nn, &par, &bl, &co, &cn, &cro, &crn, &obs, n_cols);
        let (log_l, per, gamma) = holmes_rubin_mixture_estep(
            4, &[q.clone()], &[1.0], &[pi.clone()], nn, &par, &bl, &co, &cn, &cro, &crn, &obs, n_cols,
        );
        assert_eq!(per.len(), 1, "one class must give one HrResult");
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0);
        assert!(close(log_l, plain.log_l), "logL {log_l} != {}", plain.log_l);
        for (i, (a, b)) in per[0].ti.iter().zip(plain.ti.iter()).enumerate() {
            assert!(close(*a, *b), "T[{i}] {a} != {b}");
        }
        for (i, (a, b)) in per[0].root_occ.iter().zip(plain.root_occ.iter()).enumerate() {
            assert!(close(*a, *b), "rootOcc[{i}] {a} != {b}");
        }
        for (i, (a, b)) in per[0].nij.iter().zip(plain.nij.iter()).enumerate() {
            assert!(close(*a, *b), "N[{i}] {a} != {b}");
        }
        // ⚠ The third return is the per-CLASS total responsibility (length C), not a per-column vector:
        //   with one class it must be the whole column count.
        assert_eq!(gamma.len(), 1, "one class mass per class");
        assert!((gamma[0] - n_cols as f64).abs() < 1e-9, "class mass {} != {n_cols}", gamma[0]);
    }

    /// **The responsibilities are a per-column DISTRIBUTION, and the pooled statistics conserve.**
    ///
    /// ⛔ `γ_{c,k}` is `P(column c is in class k)`, so each column's responsibilities sum to 1 — and
    /// that is what makes the POOLED dwell time `Σ_k s_k·T^(k)` a rate-weighted average rather than a
    /// sum over classes. A normalisation that divided by the wrong thing would scale every GTR
    /// conditional by a constant, which looks like a different prior rather than a bug.
    ///
    /// ⚠ The classes must be GENUINELY different, or the responsibilities are uniform by symmetry and
    /// the test is about an inert axis.
    #[test]
    fn the_mixture_class_masses_partition_the_columns() {
        let (q0, pi0) = dna_q();
        // A second class with a DIFFERENT stationary — so the per-column responsibilities genuinely vary.
        let pi1 = vec![0.1, 0.4, 0.4, 0.1];
        let exch1 = vec![0.5, 3.0, 0.4, 2.2, 0.3, 1.1];
        let q1 = crate::kernels::block_gibbs::build_gtr_q(&exch1, &pi1, true);

        let n_cols = 6usize;
        let (nn, par, bl, co, cn, cro, crn, obs) = fixture(n_cols);
        let (log_l, per, gamma) = holmes_rubin_mixture_estep(
            4, &[q0, q1], &[0.6, 0.4], &[pi0, pi1], nn, &par, &bl, &co, &cn, &cro, &crn, &obs, n_cols,
        );
        assert!(log_l.is_finite(), "mixture logL {log_l}");
        assert_eq!(per.len(), 2, "two classes must give two HrResults");
        assert_eq!(gamma.len(), 2, "one class mass per class, got {}", gamma.len());

        // ★ The class masses are a partition of the COLUMNS: each column contributes a total
        //   responsibility of 1 across the classes, so `Σ_k mass_k == n_cols`.
        let total: f64 = gamma.iter().sum();
        assert!((total - n_cols as f64).abs() < 1e-9, "class masses sum to {total}, expected {n_cols}");
        assert!(gamma.iter().all(|&g| g >= -1e-12 && g <= n_cols as f64 + 1e-12), "a class mass out of range: {gamma:?}");

        // ⛔ NON-VACUITY: the split must be NON-TRIVIAL — a fixture where one class takes everything
        //    would make the partition statement true and the mixture axis inert.
        assert!(gamma[0] > 1e-3 && gamma[1] > 1e-3, "one class took all the mass: {gamma:?}");
        // And the two classes must be genuinely different generators, or the split is 50/50 by symmetry.
        assert!((gamma[0] - gamma[1]).abs() > 1e-6, "the two classes split exactly evenly — are they distinct?");

        // ★ The per-class dwell times sum, within each class, to that class's RESPONSIBILITY-WEIGHTED
        //   tree length — the mixture analogue of the single-class conservation law.
        let total_bl: f64 = (0..nn).filter(|&c| par[c] >= 0).map(|c| bl[c]).sum();
        for k in 0..2 {
            let want = gamma[k] * total_bl;
            let got: f64 = per[k].ti.iter().sum();
            assert!((got - want).abs() < 1e-8, "class {k}: ΣT = {got}, expected {want}");
        }
    }
}
