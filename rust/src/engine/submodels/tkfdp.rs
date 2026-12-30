//! TKF-DP cap-2 (Potts column clustering) likelihood, prior, reassignment.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ============================================================================
// §A1 TKF-DP cap-2 (Potts column-clustering) — Inc 1: the RNG-FREE likelihood + prior VALUE kernels.
// Port of ts/felsenstein-paired.ts `pairColumnLogProbPartial` (the union-set partial-presence pair kernel),
// ts/cluster/pair-marginal.ts `pPmarg` (C² class-pair marginal), ts/cluster/cluster-likelihood.ts
// `clusterAwareSubstitutionLogL` (= fSub + fCoupExcess), and ts/cluster/column-crp.ts
// `columnCRPCap2Prior.logProb` (crpLogDensity + Σ normalLogPdf(H;0,σ_H) + optional logGammaPdf(α_z)).
// Reuses build_pair_rate_matrix (felsenstein_paired), build_felsenstein_params(_profile_mixture),
// column_log_prob_probspace, crp_log_density, block_gibbs::log_gamma_pdf, and the CMixtureResident base
// (C≥1 profile mixture; getClassWeight = Σ_i w_c·π_c[i]).  The reassign/pottsSlide/alphaZSlice MOVES +
// the SubFactor::TkfDp + engine_move_chain wiring + T_coup are Inc 2-5 (DEFERRED-BY-NAME).
// ============================================================================

/// Row-major flatten of a DenseRateMatrix's rate matrix (to feed build_felsenstein_params).
pub(crate) fn dense_q_row_major(m: &crate::models::submat::DenseRateMatrix) -> Vec<f64> {
    let n = crate::models::submat::RateMatrix::size(m);
    let mat = m.matrix();
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            q[i * n + j] = mat[(i, j)];
        }
    }
    q
}

/// One single-class column log-prob — the no-overlap leg of the partial kernel (== TS `ColumnLogProb`).
pub(crate) fn tkfdp_col_log_prob_one(
    params: &FelsensteinParams, branch: &ProbspaceBranchMatrices, col: &[(Node, usize)], h: &History, root: Node, dir: &Directed,
) -> f64 {
    let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, dir);
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, params.alphabet_size);
    column_log_prob_probspace(params, branch, &column_nodes, &leaf_residues, sroot, &mut scratch)
}

/// Port of TS `pairColumnLogProbPartial` (ts/felsenstein-paired.ts:179-292): the union-set
/// partial-presence pair log-likelihood.  Peels over U = P_i ∪ P_j with per-node CLV of length k² (both
/// present) or k (one present), the coupled Q_pair transition on doubly-matched branches, else a
/// per-column factorised birth transition (matched⇒Q_x, inserted⇒pair-stationary conditional/joint,
/// deleted⇒no-op).  LOG-space peel, bit-identical to TS; the root prior is read at SubtreeRoot(U) (L6).
/// `col_i`/`col_j` are the two columns' (node, pos) lists; `h_full` = the symmetric k×k Potts H (flat).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_column_log_prob_partial(
    h: &History, root: Node, dir: &Directed, col_i: &[(Node, usize)], col_j: &[(Node, usize)],
    q1: &[f64], pi1: &[f64], q2: &[f64], pi2: &[f64], h_full: &[f64], k: usize,
) -> f64 {
    let empty = ObsTable::default();
    let k2 = k * k;
    let p_i: FxHashSet<Node> = col_i.iter().map(|&(n, _)| n).collect();
    let p_j: FxHashSet<Node> = col_j.iter().map(|&(n, _)| n).collect();
    let res_of = |col: &[(Node, usize)]| -> FxHashMap<Node, usize> {
        let mut m = FxHashMap::default();
        for &(n, pos) in col {
            if let Some(s) = h.seqs.get(&n) {
                if pos < s.len() {
                    m.insert(n, s[pos] as usize);
                }
            }
        }
        m
    };
    let res_i = res_of(col_i);
    let res_j = res_of(col_j);
    let (p1, b1) = build_felsenstein_params(h, root, q1, pi1, &empty);
    let (p2, b2) = build_felsenstein_params(h, root, q2, pi2, &empty);
    // No shared present node ⇒ no doubly-matched branch ⇒ independent (== TS fast path).
    let overlap = p_i.iter().any(|n| p_j.contains(n));
    if !overlap {
        return tkfdp_col_log_prob_one(&p1, &b1, col_i, h, root, dir)
            + tkfdp_col_log_prob_one(&p2, &b2, col_j, h, root, dir);
    }
    let qpair = crate::kernels::felsenstein_paired::build_pair_rate_matrix(q1, pi1, q2, pi2, h_full, k);
    let qpair_q = dense_q_row_major(&qpair);
    let qpair_pi = crate::models::submat::RateMatrix::eqm(&qpair);
    let (pp, _bp) = build_felsenstein_params(h, root, &qpair_q, &qpair_pi, &empty);
    let log_pi1 = &p1.log_pi;
    let log_pi2 = &p2.log_pi;
    let log_pi_pair = &pp.log_pi;
    let mut u: FxHashSet<Node> = p_i.clone();
    for &n in &p_j {
        u.insert(n);
    }
    let pair_root = subtree_root(&u, root, dir);
    let mut clv: FxHashMap<Node, Vec<f64>> = FxHashMap::default();
    for &node in &pp.postorder {
        if !u.contains(&node) {
            continue;
        }
        let bi = p_i.contains(&node);
        let bj = p_j.contains(&node);
        let dim = if bi && bj { k2 } else { k };
        let mut vec = vec![0.0f64; dim];
        let ri = res_i.get(&node).copied();
        let rj = res_j.get(&node).copied();
        if ri.is_some() || rj.is_some() {
            for x in vec.iter_mut() {
                *x = f64::NEG_INFINITY;
            }
            if bi && bj {
                vec[ri.unwrap() * k + rj.unwrap()] = 0.0;
            } else if bi {
                vec[ri.unwrap()] = 0.0;
            } else {
                vec[rj.unwrap()] = 0.0;
            }
        }
        for &child in &pp.children_of[node as usize] {
            if !u.contains(&child) {
                continue;
            }
            let ci = p_i.contains(&child);
            let cj = p_j.contains(&child);
            let child_vec = clv.get(&child).unwrap();
            let mut contrib = vec![f64::NEG_INFINITY; dim];
            if bi && bj && ci && cj {
                let log_qp = &pp.log_branch_matrix_per_child[child as usize]; // k²×k² flat
                let mut terms = vec![0.0f64; k2];
                for s in 0..dim {
                    for t in 0..k2 {
                        terms[t] = log_qp[s * k2 + t] + child_vec[t];
                    }
                    contrib[s] = crate::numerics::math::log_sum_exp(&terms);
                }
            } else {
                let i_matched = bi && ci;
                let j_matched = bj && cj;
                let i_inserted = !bi && ci;
                let j_inserted = !bj && cj;
                let log_q1b = if i_matched { Some(&p1.log_branch_matrix_per_child[child as usize]) } else { None };
                let log_q2b = if j_matched { Some(&p2.log_branch_matrix_per_child[child as usize]) } else { None };
                let c_dim_j = if cj { k } else { 1 };
                let ac_n = if ci { k } else { 1 };
                let bc_n = if cj { k } else { 1 };
                for s in 0..dim {
                    // i/j states at `node` (−1 ⇒ absent; only read when the matching column is present ⇒ ≥0).
                    let an = if bi && bj { s / k } else { s }; // valid iff bi
                    let bn = if bi && bj { s % k } else { s }; // valid iff bj
                    let mut terms: Vec<f64> = Vec::with_capacity(ac_n * bc_n);
                    for ac in 0..ac_n {
                        for bc in 0..bc_n {
                            let birth: f64 = if ci && cj {
                                let log_j = log_pi_pair[ac * k + bc];
                                if i_inserted && j_inserted {
                                    log_j
                                } else if i_inserted {
                                    (log_j - log_pi2[bc]) + log_q2b.unwrap()[bn * k + bc]
                                } else if j_inserted {
                                    log_q1b.unwrap()[an * k + ac] + (log_j - log_pi1[ac])
                                } else {
                                    log_q1b.unwrap()[an * k + ac] + log_q2b.unwrap()[bn * k + bc]
                                }
                            } else if ci {
                                if i_matched {
                                    log_q1b.unwrap()[an * k + ac]
                                } else if i_inserted {
                                    log_pi1[ac]
                                } else {
                                    0.0
                                }
                            } else if cj {
                                if j_matched {
                                    log_q2b.unwrap()[bn * k + bc]
                                } else if j_inserted {
                                    log_pi2[bc]
                                } else {
                                    0.0
                                }
                            } else {
                                0.0
                            };
                            terms.push(birth + child_vec[ac * c_dim_j + bc]);
                        }
                    }
                    contrib[s] = crate::numerics::math::log_sum_exp(&terms);
                }
            }
            for s in 0..dim {
                vec[s] += contrib[s];
            }
        }
        clv.insert(node, vec);
    }
    let root_vec = clv.get(&pair_root).unwrap();
    let ri = p_i.contains(&pair_root);
    let rj = p_j.contains(&pair_root);
    let terms: Vec<f64> = if ri && rj {
        (0..k2).map(|s| log_pi_pair[s] + root_vec[s]).collect()
    } else if ri {
        (0..k).map(|a| log_pi1[a] + root_vec[a]).collect()
    } else {
        (0..k).map(|b| log_pi2[b] + root_vec[b]).collect()
    };
    crate::numerics::math::log_sum_exp(&terms)
}

/// getClassWeight recompute, via the single-source [`class_weight`] fold.
///
/// ⛔ TKF-DP's wire weights are the RAW model-file weights, BY DESIGN: TS `columnCRPCap2Prior` reads
/// `params.sub` — the blocky as loaded from `-m lg-cN.json` — and never seeds a `mix.weights` slot, so TS
/// applies `getClassWeight` exactly once, HERE.  Do NOT feed this path the pre-folded
/// `CMixtureLoaded::seed_weights()` used by `--sample-cmixture`: that would apply the `Σπ≠1` factor twice.
pub(crate) fn tkfdp_class_weight(rs: &CMixtureResident, c: usize) -> f64 {
    crate::engine::class_weight(rs.sampled.weights[c], &rs.sampled.frequencies[c][..rs.cfg.a])
}

/// Port of TS `pPmarg`: `logSumExp_{n1,n2} [logW[n1] + logW[n2] + pair_column_log_prob(...)]`,
/// n1-major (L4).  `logW[c] = ln(getClassWeight(c))` (L3).  `class_q[n]` = the n-th class dense Q.
///
/// Per-column-pair kernel dispatch mirrors TS's TWO pair-scoring paths (covariation-model.ts):
///  - the REASSIGN SWEEP precomputes a `pPmargTable` with `w = useWasm ? pairColumnLogProbWasm(PRUNE) : null;
///    p = w ?? partial` (line 150) — the joint 400-state coupled PRUNE `felsenstein_paired::pair_column_log_prob`
///    (the SAME Rust fn the TS WASM calls) for SAME-presence pairs;
///  - the TARGET likelihood (`pairLogLik` → empty table → `pair-marginal.ts pPmarg`, line 164/168) ALWAYS uses
///    the general `pairColumnLogProbPartial`.
/// The two kernels are the same math but differ ~1e-14 in summation order, so the caller MUST pick the one its
/// TS counterpart uses: `use_prune=true` for the sweep's seat-weight scorer, `false` for `tkfdp_sub_logl` (the
/// accept-decision target).  Cross-presence pairs always route to partial (TS's prune returns null).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tkfdp_ppmarg(
    h: &History, root: Node, dir: &Directed, col_i: &[(Node, usize)], col_j: &[(Node, usize)],
    rs: &CMixtureResident, class_q: &[Vec<f64>], log_w: &[f64], h_full: &[f64], use_prune: bool,
) -> f64 {
    let c = rs.c();
    let k = rs.cfg.a;
    // Same-presence gate (symmetric, mirrors ts/wasm/felsenstein-paired-wasm.ts `pairColumnLogProbWasm`):
    // identical present-node sets AND every present node observed in BOTH columns.
    let p_i: FxHashSet<Node> = col_i.iter().map(|&(n, _)| n).collect();
    let p_j: FxHashSet<Node> = col_j.iter().map(|&(n, _)| n).collect();
    let res_of = |col: &[(Node, usize)]| -> FxHashMap<Node, usize> {
        let mut m = FxHashMap::default();
        for &(n, pos) in col {
            if let Some(s) = h.seqs.get(&n) {
                if pos < s.len() {
                    m.insert(n, s[pos] as usize);
                }
            }
        }
        m
    };
    let res_i = res_of(col_i);
    let res_j = res_of(col_j);
    let same_presence = use_prune
        && p_i.len() == p_j.len()
        && p_i.iter().all(|n| p_j.contains(n))
        && res_i.keys().all(|n| res_j.contains_key(n));
    let mut terms: Vec<f64> = Vec::with_capacity(c * c);
    if same_presence {
        // Marshal the prune's tree arrays ONCE (tree-only; shared across class-pairs), exactly as TS
        // `marshalTree`: whole-tree postorder rooted at `root`, canonical `children_of` from the directed
        // topology, per-node `branch_lengths[n]` = ℓ(n, parent(n)), `column_nodes` = the present set,
        // `leaf_joint_obs[n]` = res_i(n)·k + res_j(n), and the read is at the per-column SubtreeRoot.
        let n_nodes = get_tree_nodes(&h.tree).into_iter().max().map(|m| m as usize + 1).unwrap_or(0);
        let postorder = crate::tree::postorder(&h.tree, root);
        let mut children_of: Vec<Vec<Node>> = vec![Vec::new(); n_nodes];
        for (&p, kids) in dir.children.iter() {
            children_of[p as usize] = kids.clone();
        }
        let mut branch_lengths = vec![0.0f64; n_nodes];
        for (&cn, &pn) in dir.parent.iter() {
            let bk = make_branch_key(pn, cn);
            branch_lengths[cn as usize] = *h.branch_length.get(&bk).unwrap_or(&0.0);
        }
        let column_nodes: Vec<Node> = col_i.iter().map(|&(n, _)| n).collect();
        let mut leaf_joint_obs: Vec<(Node, usize)> = Vec::with_capacity(col_i.len());
        for &(n, _) in col_i {
            if let (Some(&ri), Some(&rj)) = (res_i.get(&n), res_j.get(&n)) {
                leaf_joint_obs.push((n, ri * k + rj));
            }
        }
        let pair_root = subtree_root(&p_i, root, dir);
        for n1 in 0..c {
            for n2 in 0..c {
                let p = crate::kernels::felsenstein_paired::pair_column_log_prob(
                    &class_q[n1], &rs.sampled.frequencies[n1], &class_q[n2], &rs.sampled.frequencies[n2], h_full, k,
                    n_nodes, &postorder, &children_of, &branch_lengths, &column_nodes, &leaf_joint_obs, pair_root,
                );
                terms.push(log_w[n1] + log_w[n2] + p);
            }
        }
    } else {
        for n1 in 0..c {
            for n2 in 0..c {
                let p = pair_column_log_prob_partial(
                    h, root, dir, col_i, col_j, &class_q[n1], &rs.sampled.frequencies[n1], &class_q[n2], &rs.sampled.frequencies[n2], h_full, k,
                );
                terms.push(log_w[n1] + log_w[n2] + p);
            }
        }
    }
    crate::numerics::math::log_sum_exp(&terms)
}

/// Unpack the `cluster.pottsMatrix` slot (upper-tri incl diagonal, row-major, len k(k+1)/2) to a symmetric
/// k×k H (flat row-major) — port of TS `slotToPotts`.
/// Bundled trained K_c8 K_H1 Potts coupling matrix (github.com/ihh/tkf-dp, K8-KH1-top16000-2026-05-22),
/// PAML order "arndcqeghilkmfpstwyv".  Byte-copied from ts/io/potts-model.data.ts POTTS_KC8_KH1_RAW.H
/// (correctly-rounded decimal→f64 is identical in JS and Rust).  Seeded as initH when the C-mixture
/// alphabet is the 20 amino acids (kDp==20), matching TS run-analysis.ts --sample-tkfdp.
#[rustfmt::skip]
pub const POTTS_KC8_H: [[f64; 20]; 20] = [
    [-1.9721125837079816, 0.6126634562353105, 0.33754728714520094, 0.8952662957405602, 0.545664497883961, 0.09982270424310347, 0.6203813242780254, 0.40800522412667256, 0.0797331944625351, -1.1668077256193634, -0.49103857310663873, 0.8096948612729417, -0.888530888406286, 0.2483870517413532, -1.650378016536405, -1.1953730595273806, -1.0413580926903632, 1.4146209537367695, 1.3136032628205172, -1.5823899563428172],
    [0.6126634562353105, 1.773966319274307, 0.8836418730727391, 1.7944375945625541, 1.6188362366450604, 1.1220321437188923, 2.1338761838057723, -1.645312013180764, 1.3590911690054932, -0.6434291768886493, -0.9945957395226813, 2.3548898211520894, -1.7849898949846446, -1.4138342836993214, 3.3074343381650544, 1.2965602225725434, 1.4461320274827651, -2.3206940366435527, 0.43936696031975087, -0.3244292822474508],
    [0.33754728714520094, 0.8836418730727391, -2.8519683933457785, -1.596236908624988, 0.562500425102132, -0.4259287449948637, 0.30146087637510144, 1.1824393039362187, -1.6286951848763827, -2.4466658101191725, -0.9255356862322671, 0.2955133188119353, -1.3304038283615112, -0.6096648353168681, 2.5444452279888767, -0.5881319808773751, -0.16973035069963174, 1.005856038182091, -0.02091997787359247, -1.4861135844249573],
    [0.8952662957405602, 1.7944375945625541, -1.596236908624988, -2.5071976434745604, 1.6670159307387484, 0.6796074053870785, -0.35014122498608435, 1.9439413428814372, 0.20316585868662693, -1.4638917647484075, -0.6148789194022152, 1.339534217728665, -0.6035128151248984, 0.7737838615557704, 2.6965746550108647, 0.39074118223776316, 0.77432177568647, 2.465344286617942, 1.708403237710922, -0.7149830381896893],
    [0.545664497883961, 1.6188362366450604, 0.562500425102132, 1.6670159307387484, -4.526169201204143, 1.1283317646703037, 1.4567525388831013, 1.4523602092428025, -1.5868833879001125, 0.6825124781670985, 1.899915122185338, 1.3760008638743468, 1.0883425895389496, 1.8536634149496307, -0.3517327531217348, -0.08325665048939558, 0.2146012137630503, 2.398957012021771, 1.5114978406204223, 0.5509958881788167],
    [0.09982270424310347, 1.1220321437188923, -0.4259287449948637, 0.6796074053870785, 1.1283317646703037, -2.0934605008901657, 0.5899351132739846, 1.0534440419287447, 0.19750097454024412, -1.7961256352437525, -1.8502937017755594, 0.9811476883289239, -2.707846801020336, -0.7718569470816194, 2.495530182760324, 0.37545959361271786, 0.1634232354748768, -0.042426351302101664, 0.6558718784710137, -1.079163542531436],
    [0.6203813242780254, 2.1338761838057723, 0.30146087637510144, -0.35014122498608435, 1.4567525388831013, 0.5899351132739846, 1.182578892598725, 2.6826092212912225, 1.3728734691060946, -2.2543772524046557, -1.8705020084867368, 1.862979661103973, -1.8294946049087475, -0.03360957921751812, 3.1411761755972916, 1.4811885269703577, 1.0079162675623121, 1.681371383193227, 1.500350123208398, -1.2691277975029518],
    [0.40800522412667256, -1.645312013180764, 1.1824393039362187, 1.9439413428814372, 1.4523602092428025, 1.0534440419287447, 2.6826092212912225, 2.7980056527445485, -0.9607343775033053, -1.0117603938686084, 0.7288638152926552, 0.13894189587498706, 0.2920405436003221, 1.4025955876650038, 0.6534289102060334, 0.9358743850881021, 0.7888570637899546, 2.045573627701209, 1.9862069015693082, -1.3374849690330228],
    [0.0797331944625351, 1.3590911690054932, -1.6286951848763827, 0.20316585868662693, -1.5868833879001125, 0.19750097454024412, 1.3728734691060946, -0.9607343775033053, -2.9196156454409805, -0.3409968464274358, 0.11395519599873753, 1.1697790134738677, -0.5639104446573971, -0.1537976483435642, 2.9403848297936865, 0.1432346450195535, 1.0618256322028023, 0.3653329150767219, -0.45313050324201976, -0.046959437121676224],
    [-1.1668077256193634, -0.6434291768886493, -2.4466658101191725, -1.4638917647484075, 0.6825124781670985, -1.7961256352437525, -2.2543772524046557, -1.0117603938686084, -0.3409968464274358, 0.7944169985168569, 1.7479185168134248, -1.4227543481865286, 0.4826327445557906, 1.5026221681587553, 0.7884773461555841, -2.6520052020149425, -2.351751348005496, 2.0598776150499547, 0.8558395008418346, 0.28349816497641006],
    [-0.49103857310663873, -0.9945957395226813, -0.9255356862322671, -0.6148789194022152, 1.899915122185338, -1.8502937017755594, -1.8705020084867368, 0.7288638152926552, 0.11395519599873753, 1.7479185168134248, 2.074236221846346, -0.844020185586713, 1.0253390414902948, 2.1585602355164624, 1.8999058704201854, -1.1998369694915576, -0.5155688749604125, 2.2680942009437546, 1.5563433628746555, 1.2594201418927913],
    [0.8096948612729417, 2.3548898211520894, 0.2955133188119353, 1.339534217728665, 1.3760008638743468, 0.9811476883289239, 1.862979661103973, 0.13894189587498706, 1.1697790134738677, -1.4227543481865286, -0.844020185586713, 1.4381474770501927, -2.4013887021585862, -2.2605520593840387, 3.3264280418441534, 0.8916241233482646, 1.1721529303707179, -1.0180086528117802, -0.669629846594492, -0.3986789582195963],
    [-0.888530888406286, -1.7849898949846446, -1.3304038283615112, -0.6035128151248984, 1.0883425895389496, -2.707846801020336, -1.8294946049087475, 0.2920405436003221, -0.5639104446573971, 0.4826327445557906, 1.0253390414902948, -2.4013887021585862, -0.8348423259487816, 1.1116764870275728, 1.1497055469705453, -1.3719348634892181, -0.9117305678323558, 1.419832869383648, 0.7514495321624528, 0.24380595184055842],
    [0.2483870517413532, -1.4138342836993214, -0.6096648353168681, 0.7737838615557704, 1.8536634149496307, -0.7718569470816194, -0.03360957921751812, 1.4025955876650038, -0.1537976483435642, 1.5026221681587553, 2.1585602355164624, -2.2605520593840387, 1.1116764870275728, -0.4997258846265326, 2.303588260345724, -0.5254084803343161, 0.3549572649658777, 0.9699146185340564, -1.7640204498165688, 1.4046116295594617],
    [-1.650378016536405, 3.3074343381650544, 2.5444452279888767, 2.6965746550108647, -0.3517327531217348, 2.495530182760324, 3.1411761755972916, 0.6534289102060334, 2.9403848297936865, 0.7884773461555841, 1.8999058704201854, 3.3264280418441534, 1.1497055469705453, 2.303588260345724, 2.465853691694276, -0.743221780355334, 1.1406678820703107, 2.718056696250501, 3.1580431685236148, -0.05298681349297053],
    [-1.1953730595273806, 1.2965602225725434, -0.5881319808773751, 0.39074118223776316, -0.08325665048939558, 0.37545959361271786, 1.4811885269703577, 0.9358743850881021, 0.1432346450195535, -2.6520052020149425, -1.1998369694915576, 0.8916241233482646, -1.3719348634892181, -0.5254084803343161, -0.743221780355334, -0.8649688348482528, -0.7334085784442957, 0.9404719594917498, 0.6117816135203322, -2.657351286990017],
    [-1.0413580926903632, 1.4461320274827651, -0.16973035069963174, 0.77432177568647, 0.2146012137630503, 0.1634232354748768, 1.0079162675623121, 0.7888570637899546, 1.0618256322028023, -2.351751348005496, -0.5155688749604125, 1.1721529303707179, -0.9117305678323558, 0.3549572649658777, 1.1406678820703107, -0.7334085784442957, -1.7027942934632196, 1.5126724395072852, 1.226013567881272, -2.5667661660820973],
    [1.4146209537367695, -2.3206940366435527, 1.005856038182091, 2.465344286617942, 2.398957012021771, -0.042426351302101664, 1.681371383193227, 2.045573627701209, 0.3653329150767219, 2.0598776150499547, 2.2680942009437546, -1.0180086528117802, 1.419832869383648, 0.9699146185340564, 2.718056696250501, 0.9404719594917498, 1.5126724395072852, -2.3891096259438025, -0.3185631873019175, 1.978162212958675],
    [1.3136032628205172, 0.43936696031975087, -0.02091997787359247, 1.708403237710922, 1.5114978406204223, 0.6558718784710137, 1.500350123208398, 1.9862069015693082, -0.45313050324201976, 0.8558395008418346, 1.5563433628746555, -0.669629846594492, 0.7514495321624528, -1.7640204498165688, 3.1580431685236148, 0.6117816135203322, 1.226013567881272, -0.3185631873019175, -2.9850124209291664, 1.199459909009401],
    [-1.5823899563428172, -0.3244292822474508, -1.4861135844249573, -0.7149830381896893, 0.5509958881788167, -1.079163542531436, -1.2691277975029518, -1.3374849690330228, -0.046959437121676224, 0.28349816497641006, 1.2594201418927913, -0.3986789582195963, 0.24380595184055842, 1.4046116295594617, -0.05298681349297053, -2.657351286990017, -2.5667661660820973, 1.978162212958675, 1.199459909009401, -0.4772736136533136],
];

/// Flatten a symmetric k×k Potts matrix into the engine's slot packing (TS `cluster-likelihood.ts
/// pottsToSlot`): upper triangle including the diagonal, row-major — length k(k+1)/2.  The exact inverse of
/// `tkfdp_slot_to_potts` above.  Used by the native `--sample-tkfdp` path to seed the `potts_slot` field.
pub fn potts_to_slot(h: &[[f64; 20]; 20], k: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in i..k {
            out.push(h[i][j]);
        }
    }
    out
}

pub(crate) fn tkfdp_slot_to_potts(slot: &[f64], k: usize) -> Vec<f64> {
    let mut h_full = vec![0.0f64; k * k];
    let mut idx = 0usize;
    for i in 0..k {
        for j in i..k {
            h_full[i * k + j] = slot[idx];
            h_full[j * k + i] = slot[idx];
            idx += 1;
        }
    }
    h_full
}

/// Split a block cluster id `sorted(h_1…h_n).join(':')` into member coord-keys (TS `blockMembersOf`).
pub(crate) fn tkfdp_block_members(cluster_id: &str) -> Vec<&str> {
    cluster_id.split(':').collect()
}

/// Port of TS `clusterAwareSubstitutionLogL` (= `fSub + fCoupExcess`): fSub = Σ_col pSmarg (the profile-
/// mixture per-column Felsenstein, == the engine's cmixture per-column sum, msa-order left-fold); for each
/// PAIR {i,j} (cap-2), fCoupExcess += pPmarg(i,j) − pSmarg(i) − pSmarg(j) (current-first, L5).  `partition`
/// = coord-key→cluster-id (singletons absent ⇒ their own key); `h_slot` = the packed Potts slot.
pub(crate) fn tkfdp_sub_logl(
    h: &History, rs: &CMixtureResident, partition: &FxHashMap<String, String>, h_slot: &[f64],
    leaf_names: Option<&FxHashMap<Node, String>>,
) -> f64 {
    if h.tree.is_empty() || rs.sampled.weights.is_empty() {
        return 0.0;
    }
    let k = rs.cfg.a;
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(&h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    let empty = ObsTable::default();
    let class_q = rs.class_qs();
    let h_full = tkfdp_slot_to_potts(h_slot, k);
    let log_w: Vec<f64> = (0..rs.c()).map(|c| tkfdp_class_weight(rs, c).dln()).collect();
    // fSub + per-column pSmarg (profile-mixture per-column Felsenstein; identical to cmixture_log_sub_h).
    let (params, branch) = build_felsenstein_params_profile_mixture(&h, root, &class_q, &rs.sampled.frequencies, &rs.sampled.weights, &empty);
    let aug = rs.c() * rs.cfg.a;
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, aug);
    let mut p_smarg = vec![0.0f64; msa.len()];
    let mut f_sub = 0.0f64;
    let mut col_key: Vec<String> = Vec::with_capacity(msa.len());
    for (ci, col) in msa.iter().enumerate() {
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        let v = column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        p_smarg[ci] = v;
        f_sub += v;
        col_key.push(column_coords_key(col, &canon));
    }
    let key_to_idx: FxHashMap<&str, usize> = col_key.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    // fCoupExcess over pairs: msa-first-encounter, current-first subtraction (L5).
    let mut f_coup = 0.0f64;
    let mut done: Vec<bool> = vec![false; msa.len()];
    for ci in 0..msa.len() {
        if done[ci] {
            continue;
        }
        let h_key = &col_key[ci];
        let cid = partition.get(h_key).map(|s| s.as_str()).unwrap_or(h_key.as_str());
        if cid == h_key.as_str() {
            done[ci] = true;
            continue; // singleton
        }
        // cap-2 pair: cluster id = sorted(key_i, key_j).  Current col first, then the other members.
        let members = tkfdp_block_members(cid);
        let mut block_idx: Vec<usize> = vec![ci];
        for mh in &members {
            if *mh == h_key.as_str() {
                continue;
            }
            match key_to_idx.get(mh) {
                Some(&j) => block_idx.push(j),
                None => panic!("tkfdp_sub_logl: block member {mh} (block {cid}) absent from the current MSA"),
            }
        }
        // ⛔⛔ THE CAP IS A CONSUMER-SIDE GUARD, and its absence was a SILENT WRONG ANSWER rather
        // than a missing assertion.  `ppm` below is a PAIR marginal over `block_idx[0..2]`, but the
        // subtraction loop a few lines down runs over ALL of `block_idx` — so a 3-member block scores
        // `pPmarg(c0,c1) − pSmarg(c0) − pSmarg(c1) − pSmarg(c2)`, one subtraction with no term in the
        // marginal to match it.  Meanwhile `tkfdp_log_prior` scores the same block through the
        // GENERAL `crp_log_density`, which accepts size 3 happily: **the prior admits n-ary while the
        // likelihood truncates**, and the two then disagree about the same state.
        //
        // ⚠ LATENT, not live, and the distinction is the reason this is a throw and not an n-ary
        // implementation: ✔ the cap-2 sampler only ever builds two-key cluster ids, and the cap>2
        // dynfield family is refused at the CLI by standing directive.  What was missing is a guard on
        // the CONSUMER — `the_reassign_sweep_keeps_the_partition_well_formed_within_the_cap` tests the
        // PRODUCER, so a block arriving from anywhere else (a resumed checkpoint, a hand-built wire, a
        // future sampler) was unguarded.  The reference throws here; the port silently truncated.
        assert!(
            block_idx.len() == 2,
            "potts-cap2 blockLogLik: block size {} > maxBlockSize 2 (block {cid}) — the pair marginal \
             reads two columns while the excess subtracts every member, so an n-ary block would score \
             a number the prior does not agree with.  Use the n-ary decomposition, do not widen this.",
            block_idx.len()
        );
        let col0 = &msa[block_idx[0]];
        let col1 = &msa[block_idx[1]];
        let ppm = tkfdp_ppmarg(&h, root, &dir, col0, col1, rs, &class_q, &log_w, &h_full, false); // TARGET (tkfdp_sub_logl) → TS lazy pair-marginal pPmarg (PARTIAL kernel)
        let mut e = ppm;
        for &bi in &block_idx {
            e -= p_smarg[bi];
        }
        f_coup += e;
        for &bi in &block_idx {
            done[bi] = true;
        }
    }
    f_sub + f_coup
}

/// Port of TS `columnCRPCap2Prior.logProb` = `crpLogDensity(blockSizes, α_z) + Σ_slot normalLogPdf(x;0,σ_H)
/// + (α_z_weight>0 ? logGammaPdf(α_z;shape,rate) : 0)`.  `partition` = coord-key→cluster; `h_slot` = the
/// packed Potts slot.  blockSizes in msa-first-encounter order (L13); singletons ⇒ 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tkfdp_log_prior(
    h: &History, partition: &FxHashMap<String, String>, h_slot: &[f64],
    alpha_z: f64, sigma_h: f64, alphaz_weight: f64, alphaz_shape: f64, alphaz_rate: f64,
    leaf_names: Option<&FxHashMap<Node, String>>,
) -> f64 {
    if h.tree.is_empty() {
        return 0.0;
    }
    // ★ PORT-DEBT **A-2 CLOSED (2026-12-21)**: this was a verbatim inline copy of
    // `tkfdp_block_sizes`, so the PRIOR scored block sizes that function never produced — ✔ MEASURED
    // in W12-45, where the first perturbation hit the copy and left the real one green.
    // ★ Merging also moves the panic message TOWARD the reference rather than away: TS raises it as
    // `blockSizesFromSlot: …`, naming the shared derivation, where the retired copy said
    // `tkfdp_log_prior:`, naming the caller.  ✔ No test pins either spelling.
    let block_sizes = tkfdp_block_sizes(h, partition, leaf_names);
    let crp = crp_log_density(&block_sizes, alpha_z);
    let mut potts = 0.0f64;
    let ln_2pi = (2.0 * std::f64::consts::PI).dln();
    for &x in h_slot {
        let z = (x - 0.0) / sigma_h;
        potts += -0.5 * ln_2pi - sigma_h.dln() - 0.5 * z * z;
    }
    let az = if alphaz_weight > 0.0 {
        crate::kernels::block_gibbs::log_gamma_pdf(alpha_z, alphaz_shape, alphaz_rate)
    } else {
        0.0
    };
    // ★ #106 fix — match TS `columnCRPCap2Prior.logProb` ASSOCIATION EXACTLY: TS is
    // `crpDensity + pottsAlphaZPrior` with `pottsAlphaZPrior = pottsHPrior + alphaZGammaPrior`, i.e.
    // `crp + (potts + az)`.  f64 `+` is NON-associative, and BOTH crp(α_z) and az(α_z) are α_z-dependent,
    // so `(crp + potts) + az` vs `crp + (potts + az)` rounds differently per α_z — the ~3.55e-15 the
    // alphaZSlice diagnostic logHR exposed (it happened to coincide at α_z=1.3, diverge at 5.2887).  The
    // associated form makes the owner prior bit-identical to TS at EVERY α_z (no floor — a real fold bug).
    crp + (potts + az)
}

pub(crate) fn tkfdp_one() -> f64 {
    1.0
}

/// Cap-2/n-ary block cluster-id = `sorted(member coord-keys).join(':')` (TS `blockClusterId` / `pairClusterId`).
pub(crate) fn tkfdp_block_cluster_id(members: &[String]) -> String {
    let mut m: Vec<&str> = members.iter().map(|s| s.as_str()).collect();
    m.sort_unstable();
    m.join(":")
}

/// §A1 Inc-4 reassign-Gibbs sweep (port of TS `ReassignColumnsOperator.propose` + `seatColumn`/
/// `freeAndWeighColumn`, cap-2).  MUTATES `partition` in place.  For each swept column (the subsample
/// filter: ALL at `subsample>=1` with ZERO rng draws — L9; `flagged` is empty under fixed alignment and
/// omitted, rng-identically since the `||` short-circuit evaluates the always-false disjunct for free),
/// free the column (re-singleton its cap-2 partner), weigh `⊥=logα_z+pSmarg(i)` + each OPEN singleton
/// `j` (first-encounter BuildMSA order, L10) at `log|B|+pPmarg(i,j)−pSmarg(j)` (cold, L11; `log|B|=log 1=0`
/// at cap-2), draw via `draw_categorical_log` (TS `drawCategoricalLog` convention, L8), and seat.
/// `p_smarg` + `pPmarg` are partition-INVARIANT (precomputed once / on demand).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tkfdp_reassign_sweep(
    h: &History, cmix: &CMixtureResident, partition: &mut FxHashMap<String, String>, potts_slot: &[f64],
    alpha_z: f64, leaf_names: Option<&FxHashMap<Node, String>>, subsample: f64, rng: &mut MersenneTwister,
) {
    if h.tree.is_empty() || cmix.sampled.weights.is_empty() {
        return;
    }
    let k = cmix.cfg.a;
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    let class_q = cmix.class_qs();
    let h_full = tkfdp_slot_to_potts(potts_slot, k);
    let log_w: Vec<f64> = (0..cmix.c()).map(|c| tkfdp_class_weight(cmix, c).dln()).collect();
    // Precompute per-column pSmarg (profile-mixture per-column Felsenstein) + the lossless coord-keys.
    let empty = ObsTable::default();
    let (params, branch) = build_felsenstein_params_profile_mixture(h, root, &class_q, &cmix.sampled.frequencies, &cmix.sampled.weights, &empty);
    let aug = cmix.c() * cmix.cfg.a;
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, aug);
    let mut p_smarg: Vec<f64> = Vec::with_capacity(msa.len());
    let mut col_key: Vec<String> = Vec::with_capacity(msa.len());
    for col in &msa {
        let (column_nodes, leaf_residues, sroot) = column_peel_inputs(h, col, root, &dir);
        p_smarg.push(column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch));
        col_key.push(column_coords_key(col, &canon));
    }
    // Sweep set (the ONLY rng before the seating loop): subsample filter, zero draws at subsample>=1.
    let mut sweep: Vec<usize> = Vec::new();
    for ci in 0..msa.len() {
        if subsample >= 1.0 || rng.random() < subsample {
            sweep.push(ci);
        }
    }
    let log_alpha_z = alpha_z.dln();
    for &ci in &sweep {
        let h_i = col_key[ci].clone();
        // FREE colI: its cap-2 partner (if any) becomes a singleton; colI becomes a singleton.
        let cid_i = partition.get(&h_i).cloned().unwrap_or_else(|| h_i.clone());
        if cid_i != h_i {
            let remaining: Vec<String> = tkfdp_block_members(&cid_i).into_iter().filter(|m| *m != h_i.as_str()).map(|s| s.to_string()).collect();
            if remaining.len() == 1 {
                partition.insert(remaining[0].clone(), remaining[0].clone());
            } else {
                let nc = tkfdp_block_cluster_id(&remaining); // n-ary (cap-2 never reaches this)
                for m in &remaining {
                    partition.insert(m.clone(), nc.clone());
                }
            }
            partition.insert(h_i.clone(), h_i.clone());
        }
        // WEIGH: ⊥ (open a new block) then each distinct OPEN singleton block (first-encounter msa order).
        let p_si = p_smarg[ci];
        let mut logw: Vec<f64> = vec![log_alpha_z + p_si];
        let mut cand: Vec<Option<Vec<String>>> = vec![None];
        let mut seen: FxHashSet<String> = FxHashSet::default();
        for cj in 0..msa.len() {
            if cj == ci {
                continue;
            }
            let h_j = &col_key[cj];
            let cid_j = partition.get(h_j).cloned().unwrap_or_else(|| h_j.clone());
            if seen.contains(&cid_j) {
                continue;
            }
            seen.insert(cid_j.clone());
            let members: Vec<String> = tkfdp_block_members(&cid_j).into_iter().map(|s| s.to_string()).collect();
            if members.len() >= 2 {
                continue; // block already at cap-2 ⇒ cannot grow
            }
            let blk_b = p_smarg[cj]; // |B|=1 ⇒ pSmarg(j)
            let blk_bi = tkfdp_ppmarg(h, root, &dir, &msa[ci], &msa[cj], cmix, &class_q, &log_w, &h_full, true); // SWEEP seat-weight → TS pPmargTable (PRUNE for same-presence)
            let log_size = (members.len() as f64).dln(); // log 1 = 0 at cap-2
            logw.push(log_size + blk_bi - blk_b);
            cand.push(Some(members));
        }
        let idx = draw_categorical_log(&logw, rng);
        if let Some(members) = &cand[idx] {
            let mut new_members: Vec<String> = members.clone();
            new_members.push(h_i.clone());
            let nc = tkfdp_block_cluster_id(&new_members);
            for m in &new_members {
                partition.insert(m.clone(), nc.clone());
            }
        }
    }
}

/// Wasm wire for the TKF-DP cap-2 value gate (§A1 Inc 1).  `partition` = (coord-key → cluster-id) pairs
/// (pairs list BOTH member keys → the sorted `"a:b"` id; singletons omitted); `potts_slot` = the packed
/// upper-tri-incl-diag Potts slot (len k(k+1)/2); `leaf_names` = node→name for the canonical coord-key
/// (empty ⇒ id-order canonicalization).
#[derive(serde::Deserialize)]
pub struct TkfDpWire {
    pub partition: Vec<(String, String)>,
    pub potts_slot: Vec<f64>,
    #[serde(default = "tkfdp_one")]
    pub alpha_z: f64,
    #[serde(default = "tkfdp_one")]
    pub sigma_h: f64,
    #[serde(default)]
    pub alphaz_weight: f64,
    #[serde(default = "tkfdp_one")]
    pub alphaz_shape: f64,
    #[serde(default = "tkfdp_one")]
    pub alphaz_rate: f64,
    #[serde(default)]
    pub leaf_names: Vec<(Node, String)>,
}

/// §A1 value-gate entry: the cluster-aware substitution log-likelihood (== TS `clusterAwareSubstitutionLogL`)
/// for a serialized HistoryData + the C-mixture base (CMixtureResident) + the TKF-DP partition/Potts wire.
pub fn tkfdp_sub_logl_from_data(d: &HistoryData, cmix: &CMixtureResident, w: &TkfDpWire) -> f64 {
    let partition: FxHashMap<String, String> = w.partition.iter().cloned().collect();
    let leaf_names: Option<FxHashMap<Node, String>> =
        if w.leaf_names.is_empty() { None } else { Some(w.leaf_names.iter().cloned().collect()) };
    tkfdp_sub_logl(&History::from_data(d), cmix, &partition, &w.potts_slot, leaf_names.as_ref())
}

/// §A1 value-gate entry: the cap-2 CRP + Potts + α_z prior (== TS `columnCRPCap2Prior.logProb`).
pub fn tkfdp_log_prior_from_data(d: &HistoryData, w: &TkfDpWire) -> f64 {
    let partition: FxHashMap<String, String> = w.partition.iter().cloned().collect();
    let leaf_names: Option<FxHashMap<Node, String>> =
        if w.leaf_names.is_empty() { None } else { Some(w.leaf_names.iter().cloned().collect()) };
    tkfdp_log_prior(&History::from_data(d), &partition, &w.potts_slot, w.alpha_z, w.sigma_h, w.alphaz_weight, w.alphaz_shape, w.alphaz_rate, leaf_names.as_ref())
}

/// §A1 Inc-2 resident: the cap-2 TKF-DP state the `SubFactor::TkfDp` + owner-prior read — the C-mixture base
/// (reused `CMixtureResident`), the FIXED partition (coord-key→cluster-id), the packed Potts slot, α_z +
/// its Gamma hyperparams + σ_H, and the canonical leaf-names (L16).  `w_reassign`/`w_potts`/`w_alphaz` are
/// parsed but UNUSED in Inc 2 (the reassign/pottsSlide/alphaZSlice MOVES are Inc 3-5 — DEFERRED-BY-NAME).
pub struct TkfDpResident {
    /// ★ A NESTED RESIDENT, not a field class: it has its own sampled/adapt/prior/cfg.
    pub cmix: CMixtureResident,
    /// This term's sampler state — the fields this term's moves MUTATE.
    pub sampled: TkfDpSampled,
    /// This term's adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
    pub adapt: TkfDpAdapt,
    /// This term's prior hyperparameters — fixed for a run.
    pub prior: TkfDpPrior,
    /// This term's fixed configuration, including move WEIGHTS (a weight is not in the density).
    pub cfg: TkfDpCfg,
}

/// `TkfDpResident`'s sampler state — the fields this term's moves MUTATE.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct TkfDpSampled {
    #[serde(with = "crate::engine::checkpoint::canonical_map")]
    pub partition: FxHashMap<String, String>,
    pub potts_slot: Vec<f64>,
    pub alpha_z: f64,
}

/// `TkfDpResident`'s adaptation state — kernel tuning, outside π, correct by *diminishing adaptation* (`doc/tex/main.tex:3923` et seq).  ⛔ NOT an auxiliary variable: an auxiliary is drawn per-proposal and marginalized out, these persist across iterations and enter no Hastings ratio.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct TkfDpAdapt {
    pub potts_sigma: f64,
    pub potts_win: (usize, usize),
}

/// `TkfDpResident`'s prior hyperparameters — fixed for a run.
#[derive(Clone)]
pub struct TkfDpPrior {
    pub alphaz_shape: f64,
    pub alphaz_rate: f64,
}

/// `TkfDpResident`'s fixed configuration, including move WEIGHTS (a weight is not in the density).
#[derive(Clone)]
pub struct TkfDpCfg {
    /// `--tkfdp-realign`: keep `alignBranch` live under the pinned-pair span (see `X5TkfDp::pinned_realign`).
    pub pinned_realign: bool,
    pub leaf_names: Option<FxHashMap<Node, String>>,
    pub sigma_h: f64,
    pub alphaz_weight: f64,
    pub w_reassign: f64,
    pub w_potts: f64,
    pub w_alphaz: f64,
    pub subsample_fraction: f64,
    pub alphaz_slice_width: f64,
}

/// ⛔ The SAMPLED/FIXED split for TKF-DP, and the resident that forced a FOURTH `TraceRendering`.
/// The TypeScript stateSchema (`ts/cluster/column-crp.ts`) declares three slots —
/// `column.partition` (StringMap), `cluster.pottsMatrix` and `cluster.alphaZ` — and the Rust trace
/// writer emits them under a DIFFERENT prefix entirely: `tkfdp.alphaZ`, `tkfdp.potts{i}`.  That is a
/// RENAME, not the abbreviation GTR needed nor a flattening, so `SameName` and `Indexed` could not
/// express it and `Renamed` had to exist.  ⚠ Three shapes have now been met (abbreviate, flatten,
/// rename); a fourth may exist and would be a visible edit to that enum, not a string invented here.
///
/// The other thirteen fields are FIXED configuration: `cmix` is the profile VOCABULARY this chain
/// combines with the partition and Potts field (NOT a substitution generator here — see
/// `profile_mixture_owner`), `sigma_h` / `alphaz_shape` / `alphaz_rate` / `alphaz_slice_width` /
/// `potts_sigma` are prior and proposal parameters, and the rest are move weights and bookkeeping.
/// ⚠ `potts_win` is operator ADAPTATION state and is deliberately NOT a slot: TypeScript carries
/// adaptation in `Operator.serializeState()`, a separate channel, and conflating the two is what
/// would make a shared-parameter decision under `--families` silently wrong.
impl crate::engine::slots::SampledSlots for TkfDpResident {
    fn slot_names(&self) -> Vec<String> {
        ["column.partition", "cluster.pottsMatrix", "cluster.alphaZ"].iter().map(|s| s.to_string()).collect()
    }
    fn sampled_slots(&self) -> crate::engine::slots::SlotList {
        use crate::engine::slots::SlotValue;
        // ⛔ SORTED: a slot that is serialised, resumed or compared must have a canonical order, or a
        // float sum / rng draw downstream becomes build-history dependent
        // ([[canonical-enumeration-ledger-reproducibility]]).
        let part: Vec<(String, String)> =
            self.sampled.partition.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        // ⚠ ordered by `sort_js_object_keys` at construction — see its doc.
        vec![
            ("column.partition".to_string(), SlotValue::string_map(part)),
            ("cluster.pottsMatrix".to_string(), SlotValue::RealArray(self.sampled.potts_slot.clone())),
            ("cluster.alphaZ".to_string(), SlotValue::scalar(self.sampled.alpha_z)),
        ]
    }

    fn restore_slots(&mut self, slots: &crate::engine::slots::SlotList) -> Result<(), String> {
        use crate::engine::slots::{reals, scalar, string_map};
        self.sampled.partition =
            string_map(slots, "column.partition")?.iter().cloned().collect();
        self.sampled.potts_slot = reals(slots, "cluster.pottsMatrix")?.to_vec();
        self.sampled.alpha_z = scalar(slots, "cluster.alphaZ")?;
        Ok(())
    }
    /// ⚠ The slot prefix (`cluster.` / `column.`) is RENAMED to `tkfdp.` by the writer, and the
    /// per-column partition — a StringMap — has no scalar column at all.
    fn trace_entries(&self) -> Vec<(String, f64)> {
        let mut out = vec![("tkfdp.alphaZ".to_string(), self.sampled.alpha_z)];
        out.extend(
            self.sampled.potts_slot.iter().enumerate().map(|(i, v)| (format!("tkfdp.potts{i}"), *v)),
        );
        out
    }
}
impl TkfDpResident {
    /// The cluster-aware substitution log-likelihood (the Inc-1 kernel) on the CURRENT history — so
    /// treeScale/branchSlide re-score through the cap-2 factor as the branch lengths change.
    pub(crate) fn log_sub(&self, h: &History) -> f64 {
        tkfdp_sub_logl(h, &self.cmix, &self.sampled.partition, &self.sampled.potts_slot, self.cfg.leaf_names.as_ref())
    }
    /// The owner prior (crp + Potts-normal + α_z-Gamma = TS `columnCRPCap2Prior.logProb`).
    pub(crate) fn owner_log_prior(&self, h: &History) -> f64 {
        tkfdp_log_prior(h, &self.sampled.partition, &self.sampled.potts_slot, self.sampled.alpha_z, self.cfg.sigma_h, self.cfg.alphaz_weight, self.prior.alphaz_shape, self.prior.alphaz_rate, self.cfg.leaf_names.as_ref())
    }
}

/// x5_json `tkfdp` sub-object (Inc 2): the C-mixture base as a nested JSON string (parsed by
/// `parse_cmixture_json`) + the TkfDpWire fields + the move weights.  Absent ⇒ no TkfDp resident ⇒
/// byte-identical to the current engine.
#[derive(serde::Deserialize)]
pub(crate) struct X5TkfDp {
    pub(crate) cmixture_json: String,
    pub(crate) partition: Vec<(String, String)>,
    pub(crate) potts_slot: Vec<f64>,
    #[serde(default = "tkfdp_one")]
    pub(crate) alpha_z: f64,
    #[serde(default = "tkfdp_one")]
    pub(crate) sigma_h: f64,
    #[serde(default)]
    pub(crate) alphaz_weight: f64,
    #[serde(default = "tkfdp_one")]
    pub(crate) alphaz_shape: f64,
    #[serde(default = "tkfdp_one")]
    pub(crate) alphaz_rate: f64,
    #[serde(default)]
    pub(crate) leaf_names: Vec<(Node, String)>,
    #[serde(default)]
    pub(crate) w_reassign: f64,
    #[serde(default)]
    pub(crate) w_potts: f64,
    #[serde(default)]
    pub(crate) w_alphaz: f64,
    #[serde(default = "tkfdp_potts_sigma")]
    pub(crate) potts_sigma: f64,
    #[serde(default = "tkfdp_subsample")]
    pub(crate) subsample_fraction: f64,
    #[serde(default = "tkfdp_one")]
    pub(crate) alphaz_slice_width: f64,
    /// ★ F2.5b "real S-1" PINNED-PAIR REALIGN — opt-in, the port of TS `opts.pinnedRealign`
    /// (`run-analysis.ts:1075`, `columnCRPCap2Prior`'s `proposeRealignAnchors` registration).
    ///
    /// ⛔⛔ IT KEEPS **`alignBranch` ONLY** LIVE, and that is measured from the reference rather than
    /// chosen: `run-analysis.ts:286-287` reads
    /// `const keepAlignBranch = !!opts.tkfdpRealign;` and then filters the disable list with
    /// `!(keepAlignBranch && k === 'alignBranch')`.  alignNode and alignSubtree stay disabled.
    /// ⇒ a branch-only port is EXACTLY FAITHFUL, not a narrowing — and it is also why the
    /// seqpos-shift re-key (`relabelCoupledPartitionByDelta`) is NOT needed: the reference's own note
    /// says a single-branch realign changes no node length, so δ ≡ 0 and the re-key is the identity.
    #[serde(default)]
    pub(crate) pinned_realign: bool,
}
pub(crate) fn tkfdp_potts_sigma() -> f64 { 0.3 } // TS `opts.pottsSlideSigma ?? 0.3`
pub(crate) fn tkfdp_subsample() -> f64 { 0.01 } // TS `ReassignConfig.subsampleFraction ?? 0.01`
pub(crate) fn build_tkfdp_resident(t: X5TkfDp) -> Option<TkfDpResident> {
    let cmix = parse_cmixture_json(&t.cmixture_json)?;
    Some(TkfDpResident {
             cmix: cmix,
             sampled: TkfDpSampled { partition: t.partition.into_iter().collect(), potts_slot: t.potts_slot, alpha_z: t.alpha_z },
             adapt: TkfDpAdapt { potts_sigma: t.potts_sigma, potts_win: (0, 0) },
             prior: TkfDpPrior { alphaz_shape: t.alphaz_shape, alphaz_rate: t.alphaz_rate },
             cfg: TkfDpCfg { pinned_realign: t.pinned_realign, leaf_names: if t.leaf_names.is_empty() { None } else { Some(t.leaf_names.into_iter().collect()) }, sigma_h: t.sigma_h, alphaz_weight: t.alphaz_weight, w_reassign: t.w_reassign, w_potts: t.w_potts, w_alphaz: t.w_alphaz, subsample_fraction: t.subsample_fraction, alphaz_slice_width: t.alphaz_slice_width },
         })
}

/// §A1 Inc-5 block sizes in msa-first-encounter order (EXACTLY TS `blockSizesFromSlot` as used by both
/// `tkfdp_log_prior` and `alphaZSlice` — same order ⇒ same `crp_log_density` float-sum).  Each distinct
/// block once; a member absent from the current MSA panics (L15).
// ═══════════════════════════════════════════════════════════════════════════════════════════════
// ★★★ I-31 SLICE 1 — POST-MOVE PARTITION BOOKKEEPING, the RELABEL branch.
//
// Port of TS `reassignBookkeeping` (`ts/cluster/reassign.ts:350`) and its `treesEqual` guard.
// Specified by `\secref{tkfdp-column-changing}`'s **"Pinned-pair realign (the partition-preserving
// special case)"**: when the realigned span is bounded by covariant columns that are MATCHES on the
// branch, the composite collapses to a single ordinary alignment move — `C' = C`, **no unpairing and
// no repair**, and *"no key is redrawn, so the cap-2 cap is never tested and no draw is declined"*.
// That is exactly `logHR = 0`.
//
// ⛔⛔ **THIS IS THE CHEAP BRANCH OF A HOOK WHOSE EXPENSIVE BRANCH IS NOT PORTED**, and the split is
// the reference's own: `repairBookkeeping`'s doc reads *"absent/empty ⇒ a key-preserving relabel only
// (`reassignBookkeeping`, logHR 0), **the path the S-1 pinned realign and reattachMTM use**; present ⇒
// the born-only repair"*.  ⇒ shipping this branch is what `--tkfdp-realign` needs; it does NOT supply
// `--weight-tkfdp-topology` (the born-only repair) or `--tkfdp-anneal-rungs` (the ladder).
//
// ★ WHY THIS SLICE WAS SMALL WHILE I-31 SIZED THE CLUSTER AT ~606 LINES: that inventory counted the
// FOURTEEN named functions and not the infrastructure under them.  ✔ MEASURED 2026-12-29 — the pieces
// this branch needs were ALL already here: `column_coords_key`, `build_msa`, `canonicalize_tree`,
// `tkfdp_block_members`, `tkfdp_block_cluster_id`, and the partition as `FxHashMap<String, String>`.
// The "does the port already have the pieces?" question has a different answer per BRANCH.
// ═══════════════════════════════════════════════════════════════════════════════════════════════

// ⚠⚠ **DELIBERATE `dead_code` ALLOW, WITH ITS RETIREMENT NAMED.**  These three have NO production
// caller yet: the consumer is the `proposeRealignAnchors` hook that `--tkfdp-realign` needs, which is
// the NEXT slice (it wires `ts/cluster/pinned-realign.ts`'s anchor selection into the realign movers'
// existing `pin_cols` seam at `topology/regraft.rs:723`, and carries its own detailed-balance
// obligation — the env-proposal Hastings that `\secref{tkfdp-column-changing}` argues cancels).
// ⛔ The allow is NOT "this might be useful later": the functions are pinned by the REFERENCE'S OWN
// TEST CASE (see `reassign_bookkeeping_tests`), so they are verified code waiting for a call site, and
// the allow comes off the moment that site lands.  Port-debt I-31 tracks it.
#[allow(dead_code)]
/// Same branch-key set ⇒ same tree.  Port of TS `treesEqual`.
///
/// ⚠ Load-bearing for the repair's born-only early return, not a tidiness check: a topology move that
/// happens to reproduce the same COLUMNS still shifts every coupled pair's `pPmarg` (the tree changed),
/// so "no columns changed" may only short-circuit when the tree is also unchanged.
pub(crate) fn tkfdp_trees_equal(a: &crate::tree::Tree, b: &crate::tree::Tree) -> bool {
    a.len() == b.len() && a.iter().all(|k| b.contains(k))
}

/// The proposed history's column coord-keys, in MSA (BuildMSA) order — the `hashToCol` key order the
/// reference's `buildClusterContext` produces.
///
/// ⛔ KEYED ON THE LOSSLESS COORD KEY, never on the residue digest.  The reference's own note states the
/// constraint: two columns with identical RESIDUE content but different homology have DIFFERENT coord
/// keys, so diffing by `columnDataHash` (the FNV residue digest used only for the `pPmarg` cache) would
/// conflate duplicate-content columns and misclassify created/destroyed/persisting.
/// A history's MSA **and** its parallel column coord-keys, in BuildMSA order — the pair the pinned-span
/// selector consumes (the reference's `ClusterContext.msa` / `colHash`).
///
/// ⛔ ONE derivation, TWO consumers: returning both from one call is what keeps the MSA and the keys in
/// step.  Deriving them separately would be two `build_msa` calls whose orders are only ACCIDENTALLY equal,
/// and the selector's entire notion of adjacency is that order.
pub(crate) fn tkfdp_msa_and_column_keys(
    h: &History,
    leaf_names: Option<&FxHashMap<Node, String>>,
) -> (Vec<Vec<(Node, usize)>>, Vec<String>) {
    if h.tree.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    let keys: Vec<String> = msa.iter().map(|col| column_coords_key(col, &canon)).collect();
    (msa, keys)
}

#[allow(dead_code)]
fn tkfdp_column_keys(h: &History, leaf_names: Option<&FxHashMap<Node, String>>) -> Vec<String> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    msa.iter().map(|col| column_coords_key(col, &canon)).collect()
}

/// Re-key the auxiliary partition onto a proposed history's columns, returning the columns FLAGGED for
/// the next reassign sweep.  MUTATES `partition` in place.  `logHR` is **0 by construction** — this is a
/// deterministic relabel of auxiliary state, not a proposal — which
/// `the_relabel_branch_is_a_deterministic_zero_hastings_relabel` asserts rather than assumes.
///
/// The three steps are the reference's, in its order:
///   (a) drop entries for columns the move destroyed;
///   (b) SHRINK each block to its surviving members — ≥2 survivors stay a re-keyed block, exactly 1
///       survivor becomes a flagged orphan singleton (at cap-2: a pair losing a member re-singletons
///       the other), 0 survivors means the block died with step (a);
///   (c) add columns the move created as flagged singletons.
///
/// ⚠⚠ **THE FLAGGED SET IS CANONICAL (SORTED) HERE AND INSERTION-ORDERED IN THE REFERENCE — a
/// DELIBERATE divergence, inert today, and it must be re-settled when the realign path ships.**
/// The reference's order is `origBlocks` insertion order (itself the JS `Map` insertion order of the
/// PARTITION) followed by MSA order; `FxHashMap` has no insertion order, so reproducing it would mean
/// changing the partition's representation.  ✔ MEASURED 2026-12-29 that the divergence is currently
/// UNOBSERVABLE: `cluster.toReassign` appears in `engine/slots.rs`'s vocabulary and is read by NOTHING
/// in `rust/src/`, and the shipped sweep's own doc records that `flagged` *"is empty under fixed
/// alignment and omitted, rng-identically"*.  ⇒ no draw depends on this order today.
/// ⛔ It becomes observable the moment a realign can create columns, because the sweep would then
/// consume the flagged set — so `--tkfdp-realign` owes this question an answer, and sorted is the side
/// the project's own canonical-enumeration rule is on.
// ═══════════════════════════════════════════════════════════════════════════════════════════════
// ★★★ I-31 SLICE 2 — PINNED-PAIR REALIGN ANCHOR SELECTION.
//
// Port of TS `ts/cluster/pinned-realign.ts`'s selector, specified by the **"Pinned-pair realign"**
// paragraph of `\secref{tkfdp-column-changing}`: realign ONLY a span bounded by two coevolved columns
// that are MATCHES on the realigned region, so *"every column strictly inside the span is a singleton,
// and the realignment — which never moves the pins — maps singletons to singletons"*, hence
// `C' = C`, no unpair, no repair, no key redrawn, no cap-2 decline.
//
// ⛔⛔ **WHAT THIS SLICE DOES NOT DO, said plainly: it is not wired, and the remaining piece is the
// larger one.**  ✔ MEASURED 2026-12-29: the ENV-COORD PLUMBING the pinned span would feed already
// exists — `align/moves.rs:1522 uniform_admissible_log_env_coords_prob(msa, nodeset, env_coords)` takes
// exactly this `[colL, colR]` shape and the movers already fold `log_env_rev − log_env_fwd` — but there
// is **NO TKF-DP ARM**: `MoveCtx.sub_owner` *"forces `tkfdp` to `None` when the ctx is built"*
// (`moves.rs:451`), because tkfdp *"declares no move restrictions at all, so routing it here would
// change which factor a `--sample-tkfdp` realign scores"*.  ⇒ wiring needs a `tkfdp_realign_fold`
// analogous to `cat_realign_fold` plus a `tkfdp_arm: Option<&mut TkfDpResident>` threaded through the
// align movers — a DB-bearing change to byte-gated movers, which is its own increment.
// ★ That correction matters: an hour earlier I read *"179 lines and the Rust seam exists"* and
// concluded the wiring was small.  The PLUMBING exists; the OWNER ARM does not.  The
// "does the port already have the pieces?" question has to be asked of the ARM, not just the socket.
// ═══════════════════════════════════════════════════════════════════════════════════════════════

/// A chosen pinned-realign span: the two match-pin column INDICES bounding a singleton-only interior,
/// the log-probability of having selected it (uniform over the region's realignable spans), and the
/// span count.  Indices into the MSA the selector was given, so the caller resolves them to columns.
// ⚠ SAME DELIBERATE `dead_code` ALLOW AS THE RELABEL BRANCH ABOVE, same retirement: the consumer is
// the `tkfdp_realign_fold` + `tkfdp_arm` wiring named in this slice's header.  These are REFERENCE-PINNED
// (every cell below is a port of `ts/__tests__/pinned-realign.test.ts`), i.e. verified code awaiting a
// call site — not speculative API.  Port-debt I-31 tracks it.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PinnedRealignSpan {
    pub(crate) anchors: [usize; 2],
    pub(crate) log_prob: f64,
    pub(crate) n_spans: usize,
}

/// Is `col` a PIN for `region` — present at EVERY node of the realigned region?  Only such a column
/// supplies a two-sided coordinate on every pairwise alignment the realign touches.
#[allow(dead_code)]
fn tkfdp_is_pin_for_region(col: &[(Node, usize)], region: &FxHashSet<Node>) -> bool {
    region.iter().all(|n| col.iter().any(|&(c, _)| c == *n))
}

/// Does `col` TOUCH `region`?  A coupled column that touches but does not pin is a WALL: it bounds the
/// realignable spans without anchoring them, because moving it would change a paired column.
#[allow(dead_code)]
fn tkfdp_touches_region(col: &[(Node, usize)], region: &FxHashSet<Node>) -> bool {
    region.iter().any(|n| col.iter().any(|&(c, _)| c == *n))
}

/// Enumerate the realignable spans for a realign of `region`: the interior between two ADJACENT coupled
/// columns (in MSA order) that are BOTH pins.  Returns `[left_idx, right_idx]` pairs.
///
/// ⚠ **ADJACENCY IS WHAT MAKES A WALL BLOCK AUTOMATICALLY** and is the whole reason the partition is
/// invariant: ordering the region's COUPLED columns by MSA position and taking adjacent pin pairs means
/// a coupled indel column between two matches makes them non-adjacent, so no span ever spans a wall.
/// A span therefore contains no coupled column in its interior ⇒ every interior column is a singleton.
///
/// ⛔ `msa` and `col_keys` are PARALLEL and must be in BuildMSA order — the reference's
/// `ClusterContext.msa` / `colHash` pair.  Order is the selector's only notion of adjacency, so a
/// caller that sorted either would silently change which spans exist.
#[allow(dead_code)]
pub(crate) fn tkfdp_pinned_realign_spans(
    msa: &[Vec<(Node, usize)>],
    col_keys: &[String],
    partition: &FxHashMap<String, String>,
    region: &FxHashSet<Node>,
) -> Vec<[usize; 2]> {
    assert_eq!(msa.len(), col_keys.len(), "msa and col_keys must be parallel");
    // Coupled columns TOUCHING the region, in MSA order, tagged pin vs wall.
    let coupled: Vec<(usize, bool)> = msa
        .iter()
        .enumerate()
        .filter(|(i, col)| {
            tkfdp_touches_region(col, region)
                && partition.get(&col_keys[*i]).map(|cid| cid != &col_keys[*i]).unwrap_or(false)
        })
        .map(|(i, col)| (i, tkfdp_is_pin_for_region(col, region)))
        .collect();
    let mut spans = Vec::new();
    for w in coupled.windows(2) {
        if w[0].1 && w[1].1 {
            spans.push([w[0].0, w[1].0]);
        }
    }
    spans
}

/// Select one pinned-realign span uniformly, or `None` if the region has fewer than two adjacent coupled
/// pins.  ⛔ The draw is the reference's exactly: `min(n-1, floor(u * n))`, so a `u` of exactly 1.0
/// clamps to the last span rather than indexing out of range.
///
/// ★ **THE SELECTION IS SYMMETRIC UNDER THE MOVE, and that is the detailed-balance content** rather
/// than an optimisation: the partition is invariant across a pinned realign, hence so are the
/// coupled-column set and each one's pin status, hence `n_spans` — so `log_prob` is the same forward and
/// reverse and the anchor-choice term cancels exactly.  ⚠ It is RETURNED anyway, not dropped: the
/// cancellation is a property of this move, and a caller that later folds a different anchor policy
/// needs the term to be visible rather than assumed away.
#[allow(dead_code)]
pub(crate) fn tkfdp_select_pinned_realign_span(
    msa: &[Vec<(Node, usize)>],
    col_keys: &[String],
    partition: &FxHashMap<String, String>,
    region: &FxHashSet<Node>,
    u: f64,
) -> Option<PinnedRealignSpan> {
    let spans = tkfdp_pinned_realign_spans(msa, col_keys, partition, region);
    if spans.is_empty() {
        return None;
    }
    let n = spans.len();
    let pick = ((u * n as f64).floor() as usize).min(n - 1);
    Some(PinnedRealignSpan { anchors: spans[pick], log_prob: -(n as f64).dln(), n_spans: n })
}

#[allow(dead_code)]
pub(crate) fn tkfdp_reassign_bookkeeping(
    proposed: &History,
    partition: &mut FxHashMap<String, String>,
    leaf_names: Option<&FxHashMap<Node, String>>,
) -> (Vec<String>, f64) {
    let keys_now = tkfdp_column_keys(proposed, leaf_names);
    let now: FxHashSet<&str> = keys_now.iter().map(|s| s.as_str()).collect();
    let mut flagged: Vec<String> = Vec::new();

    // Snapshot each block's members from the ORIGINAL partition, BEFORE any re-keying.  ⛔ The order of
    // this collection cannot matter: `tkfdp_block_members` is a pure function of the cluster id, and the
    // blocks are DISJOINT, so step (b) writes to non-overlapping keys whatever order they come in.
    let mut orig_blocks: Vec<String> = partition
        .iter()
        .filter(|(h, cid)| cid.as_str() != h.as_str())
        .map(|(_, cid)| cid.clone())
        .collect();
    orig_blocks.sort_unstable();
    orig_blocks.dedup();

    // (a) drop dead columns.
    partition.retain(|h, _| now.contains(h.as_str()));

    // (b) shrink each block to its survivors.
    for cid in &orig_blocks {
        let members: Vec<String> = tkfdp_block_members(cid).iter().map(|s| s.to_string()).collect();
        let survivors: Vec<String> = members
            .iter()
            .filter(|m| {
                now.contains(m.as_str())
                    && partition.get(m.as_str()).map(|s| s.as_str()).unwrap_or(m.as_str()) == cid.as_str()
            })
            .cloned()
            .collect();
        if survivors.len() == members.len() {
            continue; // block intact
        }
        if survivors.len() >= 2 {
            let nc = tkfdp_block_cluster_id(&survivors);
            for m in &survivors {
                partition.insert(m.clone(), nc.clone());
            }
        } else if survivors.len() == 1 {
            partition.insert(survivors[0].clone(), survivors[0].clone());
            flagged.push(survivors[0].clone());
        }
    }

    // (c) new columns → flagged singletons.
    for h in &keys_now {
        if !partition.contains_key(h.as_str()) {
            partition.insert(h.clone(), h.clone());
            flagged.push(h.clone());
        }
    }

    flagged.sort_unstable();
    flagged.dedup();
    (flagged, 0.0)
}

pub(crate) fn tkfdp_block_sizes(h: &History, partition: &FxHashMap<String, String>, leaf_names: Option<&FxHashMap<Node, String>>) -> Vec<usize> {
    if h.tree.is_empty() {
        return Vec::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    let col_key: Vec<String> = msa.iter().map(|col| column_coords_key(col, &canon)).collect();
    let key_set: FxHashSet<&str> = col_key.iter().map(|s| s.as_str()).collect();
    let mut block_sizes: Vec<usize> = Vec::new();
    let mut done: FxHashSet<&str> = FxHashSet::default();
    for key in &col_key {
        if done.contains(key.as_str()) {
            continue;
        }
        let cid = partition.get(key).map(|s| s.as_str()).unwrap_or(key.as_str());
        let members = tkfdp_block_members(cid);
        for mh in &members {
            if !key_set.contains(mh) {
                panic!("tkfdp_block_sizes: block member {mh} (block {cid}) absent from the current MSA");
            }
            done.insert(mh);
        }
        block_sizes.push(members.len());
    }
    block_sizes
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/column-crp-moves.test.ts` (the TKF-DP cap-2 Potts moves).
//
// ✔ MEASURED 2026-12-01: `tkfdp.rs` has **no `#[cfg(test)]` module at all**, and `tkfdp_log_prior`,
// `tkfdp_sub_logl`, `potts_to_slot`, `tkfdp_slot_to_potts` and `tkfdp_reassign_sweep` each have
// **ZERO test callers** — every caller is production. The only test references anywhere are a wasm
// NAME census and a CLI refusal cell, neither of which evaluates anything.
//
// ⚠ **SCOPE, stated rather than implied.** The two TS blocks are about the OPERATORS
// (`cluster.pottsSlide`, `cluster.alphaZSlice`), which in Rust are inline `match` arms 110/111 inside
// `EngineState::run_move` — not functions, and reachable only by driving a chain. What IS reachable
// at unit level, and is what those operators MUTATE and SCORE, is the packed Potts slot codec and the
// prior they are accepted against. ⇒ this ports the state they move and the density they move
// against; the arms' rng/accept bookkeeping is NOT covered here and should not be read as such.
// ============================================================================
#[cfg(test)]
mod tkfdp_prior_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};

    /// A 3-leaf, 4-column history.
    fn fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, 0.3), (1, 3, 0.5), (2, 3, 0.7)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4)],
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 3, 3]), (2, vec![1, 1, 2, 3])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 3, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 3, pairs: ung },
            ],
        }
    }

    /// **The state `cluster.pottsSlide` mutates: the packed Potts slot.**
    ///
    /// ⛔ The slide picks ONE packed index and perturbs it. The pack/unpack pair is what turns that
    /// single scalar into a SYMMETRIC `k×k` coupling matrix — so a codec that lost the symmetry, or
    /// mis-ordered the upper triangle, would make the slide perturb a different coupling than the one
    /// its Hastings ratio and adaptation were computed for.
    #[test]
    fn the_packed_potts_codec_round_trips_and_stays_symmetric() {
        for k in 1..=20usize {
            // A distinct value per upper-triangular cell, so a transposition or a mis-order is visible.
            let mut h = [[0.0f64; 20]; 20];
            let mut v = 0.5f64;
            for i in 0..k {
                for j in i..k {
                    h[i][j] = v;
                    h[j][i] = v;
                    v += 1.25;
                }
            }
            let slot = potts_to_slot(&h, k);
            assert_eq!(slot.len(), k * (k + 1) / 2, "k={k}: packed length is wrong");

            let full = tkfdp_slot_to_potts(&slot, k);
            assert_eq!(full.len(), k * k);
            for i in 0..k {
                for j in 0..k {
                    assert_eq!(full[i * k + j].to_bits(), h[i][j].to_bits(), "k={k}: entry ({i},{j})");
                    assert_eq!(
                        full[i * k + j].to_bits(),
                        full[j * k + i].to_bits(),
                        "k={k}: the unpacked matrix is NOT symmetric at ({i},{j})"
                    );
                }
            }
            // ⛔ NON-VACUITY: the values must be DISTINCT, or a codec that returned a constant matrix
            //    would satisfy every assertion above.
            let mut seen: Vec<u64> = slot.iter().map(|x| x.to_bits()).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), slot.len(), "k={k}: the fixture has repeated values");
        }
        // ⚠ **A DECLARED NON-ASSERTION.** Whether `potts_to_slot` reads the UPPER or the LOWER
        //    triangle is UNOBSERVABLE: ✔ measured, swapping `h[i][j]` for `h[j][i]` leaves both tests
        //    green, and correctly so — the function is defined on SYMMETRIC matrices, where the two
        //    triangles are identical by definition. Feeding an asymmetric matrix is outside its
        //    contract, so no test here can pin the choice. (Same shape as the coalescent tie
        //    convention: a property with no observable consequence cannot be asserted.)
        //
        // ⛔ What IS observable, and is asserted: perturbing ONE packed entry must move exactly TWO
        //    matrix entries (the symmetric pair), or the slide is not perturbing a coupling.
        let k = 4usize;
        let base = tkfdp_slot_to_potts(&vec![0.0f64; k * (k + 1) / 2], k);
        let mut slot = vec![0.0f64; k * (k + 1) / 2];
        slot[1] = 3.0; // the (0,1) coupling
        let moved = tkfdp_slot_to_potts(&slot, k);
        let n_moved = (0..k * k).filter(|&i| moved[i] != base[i]).count();
        assert_eq!(n_moved, 2, "one packed entry moved {n_moved} matrix entries, not the symmetric pair");
    }

    /// **The density `cluster.pottsSlide` and `cluster.alphaZSlice` are accepted against.**
    ///
    /// ⚠ The TS blocks assert "finite logProb after" and "α_z moves"; the accept ratio is what makes
    /// those meaningful, so the properties worth pinning are that the prior is FINITE on an ordinary
    /// state, RESPONDS to both quantities the operators move, and refuses out-of-support α_z.
    #[test]
    fn the_tkfdp_prior_is_finite_and_responds_to_both_quantities_the_operators_move() {
        let h = History::from_data(&fixture());
        let k = 20usize;
        let slot = vec![0.0f64; k * (k + 1) / 2];
        let partition: FxHashMap<String, String> = FxHashMap::default(); // all singletons

        let at = |alpha_z: f64, s: &[f64], w: f64| {
            tkfdp_log_prior(&h, &partition, s, alpha_z, 1.0, w, 2.0, 1.0, None)
        };

        let base = at(1.0, &slot, 0.0);
        assert!(base.is_finite(), "the all-singleton prior is {base}");

        // ⛔ RESPONDS TO α_z: the CRP density depends on it, so two values must score differently.
        let hi = at(5.0, &slot, 0.0);
        assert!(hi.is_finite() && (hi - base).abs() > 1e-6, "α_z does not reach the prior: {base} vs {hi}");

        // ⛔ RESPONDS TO THE POTTS SLOT: the Gaussian term is Σ N(x; 0, σ_H), so a perturbed entry must
        //    LOWER the density (it moves away from the mode at 0).
        let mut perturbed = slot.clone();
        perturbed[3] = 1.7;
        let moved = at(1.0, &perturbed, 0.0);
        assert!(moved.is_finite(), "the perturbed prior is {moved}");
        assert!(moved < base, "moving a coupling off 0 did not lower the Gaussian prior: {moved} vs {base}");
        // …and symmetrically: the same magnitude the other way must give the SAME density.
        let mut mirrored = slot.clone();
        mirrored[3] = -1.7;
        assert!(
            (at(1.0, &mirrored, 0.0) - moved).abs() < 1e-12,
            "the Potts prior is not symmetric about 0 — the slide's logHR of 0 would then be wrong"
        );

        // **TS block: α_z is held FIXED by default (weight 0 ⇒ no Gamma term).**
        // ⛔ With weight 0 the α_z Gamma prior must be ABSENT, not merely small: a run that is not
        //    sampling α_z must not pay a density for it.
        let with_gamma = at(1.0, &slot, 1.0);
        assert!(with_gamma.is_finite());
        assert!(
            (with_gamma - base).abs() > 1e-9,
            "the α_z Gamma term is not switched by alphaz_weight ({with_gamma} vs {base})"
        );

        // Out-of-support α_z must refuse rather than return a plausible number.
        for bad in [0.0f64, -1.0] {
            let v = at(bad, &slot, 1.0);
            assert!(!v.is_finite(), "α_z = {bad} scored a finite {v}");
        }
        // ⛔ NON-VACUITY: an empty tree is the one case that legitimately returns 0.0, and it must not
        //    be what the assertions above are measuring.
        assert!(base.abs() > 1e-9, "the fixture's prior is 0.0 — the empty-tree early return fired");
    }

    /// A single-class C-mixture over a reversible DNA Q — so the profile-mixture peel inside
    /// `tkfdp_sub_logl` has exactly ONE class and must collapse onto the ordinary folded logSub.
    fn one_class_cmix() -> (CMixtureResident, Vec<f64>, Vec<f64>) {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);
        let rs = CMixtureResident {
                     sampled: CMixtureSampled { weights: vec![1.0], frequencies: vec![pi.clone()], exchangeabilities: exch },
                     adapt: CMixtureAdapt { profile_k: 1, profile_s: 8.0, profile_n_adapt: 0, profile_last_tput: 0.0, profile_k_dir: 1, exch_k: 1, profile_win: (0, 0), exch_win: (0, 0) },
                     prior: CMixturePrior { alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0 },
                     cfg: CMixtureCfg { normalize: true, a: 4, w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, class_q_raw: Vec::new() },
                 };
        (rs, q, pi)
    }

    /// The MSA column coord-keys of `fixture()`, in msa order — the keys a partition is written over.
    fn col_keys() -> Vec<String> {
        crate::engine::coord_keys::column_coords_keys_from_data(&fixture(), None)
    }

    /// **THE REDUCTION: at the all-singleton partition, installing the cap-2 term is a NO-OP on the
    /// likelihood.**
    ///
    /// ⛔ This is the load-bearing cell, and it is why a golden freeze would not do: a frozen cell
    /// records whatever `tkfdp_sub_logl` currently says, whereas this says what it MUST say. With every
    /// column its own cluster there is no pair, so `f_coup` is empty and the result is the ordinary
    /// per-column Felsenstein sum — which at ONE class is exactly `engine_log_sub`.
    ///
    /// ⚠ The single-class collapse is the half that makes the comparison possible at all: the override
    /// peels over the `C × A` augmented alphabet, and only at `C = 1` is that the same question the
    /// plain peel asks.
    #[test]
    fn the_cap2_override_is_a_no_op_on_the_likelihood_at_the_all_singleton_partition() {
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, q, pi) = one_class_cmix();
        let keys = col_keys();
        assert_eq!(keys.len(), 4, "the fixture must have 4 columns, got {}", keys.len());

        // An EMPTY partition map ⇒ every key maps to itself ⇒ all singletons.
        let empty_part: FxHashMap<String, String> = FxHashMap::default();
        let h_slot = vec![0.0f64; 4 * 5 / 2];
        let got = tkfdp_sub_logl(&h, &rs, &empty_part, &h_slot, None);
        let want = crate::engine::engine_log_sub(&d, &q, &pi, &ObsTable::default());
        assert!(want.is_finite(), "the ORACLE is not finite — the fixture is degenerate");
        assert!((got - want).abs() < 1e-9, "all-singleton override {got} != folded logSub {want}");

        // An EXPLICIT all-singleton map (key → itself) must agree with the empty one bit-for-bit — the
        // two spellings of "no clusters" reach different branches of the `cid == h_key` test.
        let explicit: FxHashMap<String, String> = keys.iter().map(|k| (k.clone(), k.clone())).collect();
        let got2 = tkfdp_sub_logl(&h, &rs, &explicit, &h_slot, None);
        assert_eq!(got2.to_bits(), got.to_bits(), "the explicit singleton map disagreed with the empty one");
    }

    /// ⛔⛔ A BLOCK ABOVE THE CAP IS REFUSED, not silently truncated.  ✔ MEASURED before the guard
    /// existed: `tkfdp_sub_logl` read `block_idx[0..2]` into the pair marginal and then subtracted
    /// `p_smarg` for EVERY member, so a 3-member block scored one subtraction with no matching term —
    /// while `tkfdp_log_prior` routes the same block through the general `crp_log_density`, which
    /// accepts size 3.  The prior admitted n-ary; the likelihood truncated; neither said so.
    ///
    /// ⚠ The reference throws here (`potts-cap2 blockLogLik: block size N > maxBlockSize 2`) and the
    /// port did not.  The sibling test `the_reassign_sweep_keeps_the_partition_well_formed_within_the_cap`
    /// guards the PRODUCER, which is why this went unnoticed: it says the sampler never builds such a
    /// block, not that the consumer would survive one.
    #[test]
    #[should_panic(expected = "maxBlockSize 2")]
    fn a_block_above_the_cap_is_refused_rather_than_silently_truncated() {
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, _q, _pi) = one_class_cmix();
        let keys = col_keys();
        assert!(keys.len() >= 3, "the fixture must have at least 3 columns to build an over-cap block");
        // the cluster id is the `:`-joined member keys (`tkfdp_block_members` splits on it)
        let mut m: Vec<String> = keys[..3].to_vec();
        m.sort();
        let cid = m.join(":");
        let part: FxHashMap<String, String> = m.iter().map(|k| (k.clone(), cid.clone())).collect();
        let _ = tkfdp_sub_logl(&h, &rs, &part, &vec![0.0f64; 4 * 5 / 2], None);
    }

    /// ⛔ THE CONTROL, without which the guard above could be refusing everything: a guard written
    /// `!= 2` rather than `> 2` passes the panic test while breaking every real cap-2 run.
    ///
    /// ⛔⛔ AND MY FIRST VERSION OF IT WAS VACUOUS, caught by its own non-vacuity leg.  ✔ MEASURED: at
    /// an ALL-ZERO Potts slot a two-member block scores **bit-identically** to all-singletons
    /// (−13.534917932275313 both), because zero coupling makes `pPmarg(c0,c1)` exactly
    /// `pSmarg(c0) + pSmarg(c1)` and the excess vanishes.  ⇒ a "the pair path works" test driven at a
    /// zero slot asserts nothing about the pair path.
    ///
    /// ⚠ **AND EVERY `h_slot` IN THIS MODULE IS ALL-ZERO** (three sites).  That is correct for the
    /// tests that are ABOUT singletons, but it means no test here exercised the pair-coupling path at
    /// a coupling that does anything — the path is covered only where it is provably the identity.
    /// This test is the first that drives it with a live coupling.
    #[test]
    fn a_two_member_block_scores_its_coupling_and_reduces_at_zero() {
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, _q, _pi) = one_class_cmix();
        let keys = col_keys();
        let mut m: Vec<String> = keys[..2].to_vec();
        m.sort();
        let cid = m.join(":");
        let part: FxHashMap<String, String> = m.iter().map(|k| (k.clone(), cid.clone())).collect();
        let singles = tkfdp_sub_logl(&h, &rs, &FxHashMap::default(), &vec![0.0f64; 4 * 5 / 2], None);

        // (a) THE EXACT REDUCTION: zero coupling ⇒ the pair factorises ⇒ bit-identical to singletons.
        // This is an equality, not a tolerance — the excess is `ppm − pSmarg(c0) − pSmarg(c1)` and at
        // zero coupling the three cancel exactly.
        let flat = tkfdp_sub_logl(&h, &rs, &part, &vec![0.0f64; 4 * 5 / 2], None);
        assert_eq!(
            flat.to_bits(), singles.to_bits(),
            "at zero coupling a pair must reduce to singletons exactly, got {flat} vs {singles}"
        );

        // (b) THE LIVE PATH: a real coupling must score finitely AND differ.  Without (b) the guard
        // could be refusing every pair and (a) would still pass.
        //
        // ⛔⛔ AND THE COUPLING MUST BE NON-UNIFORM.  ✔ MEASURED: a CONSTANT H (`vec![0.75; 10]`)
        // moves the score by 2 ULP — the slot is the packed Potts matrix over the ALPHABET
        // (A(A+1)/2 = 10 for DNA), and a constant H adds the same amount to every residue pairing, so
        // it is GAUGE-EQUIVALENT to zero coupling and cancels in the normalised pair marginal.  ⇒ a
        // test driven at a uniform H is exactly as vacuous as one driven at zeros, which is the trap
        // the all-zero slots in this module already fall into.
        let h_coupled: Vec<f64> = (0..(4 * 5 / 2)).map(|k| 0.4 * (k as f64) - 0.9).collect();
        let coupled = tkfdp_sub_logl(&h, &rs, &part, &h_coupled, None);
        assert!(coupled.is_finite(), "a coupled cap-2 pair must score finitely, got {coupled}");
        assert!(
            (coupled - singles).abs() > 1e-12,
            "a live coupling changed nothing ({coupled} vs {singles}) — the pair path is not being reached"
        );
    }

    /// ★★ W12 port of `ts/__tests__/reassign-nary.test.ts`'s cap-2 half — `tkfdp_reassign_sweep`.
    ///
    /// ⛔ MEASURED: Rust ports the free + weigh + seat logic INLINE, and `crp_log_density` /
    /// `tkfdp_block_cluster_id` all exist — but NOTHING in cargo exercised the sweep itself.  The only
    /// cap-2 coverage was the §A1 value gate on `tkfdp_sub_logl`, which never moves a partition.
    ///
    /// ⚠ The dynfield (cap > 2) half of the TS suite DROPS by directive and is not ported.
    fn swept(alpha_z: f64, seed: u32, rounds: usize) -> FxHashMap<String, String> {
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, _, _) = one_class_cmix();
        let mut part: FxHashMap<String, String> = FxHashMap::default();
        let h_slot = vec![0.0f64; 4 * 5 / 2];
        let mut rng = MersenneTwister::new(seed);
        for _ in 0..rounds {
            tkfdp_reassign_sweep(&h, &rs, &mut part, &h_slot, alpha_z, None, 1.0, &mut rng);
        }
        part
    }

    /// Every block in `part`, as a sorted member list.
    fn blocks(part: &FxHashMap<String, String>, keys: &[String]) -> Vec<Vec<String>> {
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut out = Vec::new();
        for k in keys {
            let cid = part.get(k).cloned().unwrap_or_else(|| k.clone());
            if seen.insert(cid.clone()) {
                let mut m: Vec<String> = tkfdp_block_members(&cid).into_iter().map(|s| s.to_string()).collect();
                m.sort();
                out.push(m);
            }
        }
        out
    }

    /// **The sweep keeps the partition WELL-FORMED and never exceeds the cap of 2.**
    ///
    /// ⛔ The partition is a key→cluster-id MAP with no type-level invariant, so "every member of a
    /// block maps to that block" and "no block has three members" are exactly the properties a
    /// mis-seated column breaks — silently, since every downstream call still runs and every
    /// likelihood is still finite.
    #[test]
    fn the_reassign_sweep_keeps_the_partition_well_formed_within_the_cap() {
        let keys = col_keys();
        let mut saw_pair = false;
        for seed in 1u32..12 {
            let part = swept(1.0, seed, 3);
            for b in blocks(&part, &keys) {
                assert!(b.len() <= 2, "a block of {} members exceeds the cap-2: {b:?}", b.len());
                if b.len() == 2 {
                    saw_pair = true;
                }
                for m in &b {
                    let cid = part.get(m).cloned().unwrap_or_else(|| m.clone());
                    let back: Vec<String> = tkfdp_block_members(&cid).into_iter().map(|s| s.to_string()).collect();
                    assert!(back.contains(m), "member {m} maps to a block {cid} that does not contain it");
                    let mut sorted = back.clone();
                    sorted.sort();
                    assert_eq!(sorted, b, "two members of one block disagree about its composition");
                }
            }
            // Every key is accounted for exactly once.
            let total: usize = blocks(&part, &keys).iter().map(|b| b.len()).sum();
            assert_eq!(total, keys.len(), "the partition covers {total} of {} columns", keys.len());
        }
        // ⛔ NON-VACUITY: the sweep must actually SEAT something, or "no block exceeds 2" is a claim
        //    about the all-singleton partition it started from.
        assert!(saw_pair, "no pair was ever formed across 11 seeds — the sweep never seats");
    }

    /// **α_z drives the sweep in the DIRECTION the CRP says it should: large α favours SINGLETONS,
    /// small α favours PAIRS.**
    ///
    /// ★ This is the test that says `log_alpha_z` is read AND that its sign is right.  The ⊥ (open a
    /// new block) weight carries `log α_z`, so raising α must raise the singleton count — a
    /// derived direction, not a recorded number.  ⛔ A sign error leaves every partition well-formed
    /// and every likelihood finite while inverting the concentration parameter's meaning.
    #[test]
    fn a_large_concentration_favours_singletons_and_a_small_one_favours_pairs() {
        let keys = col_keys();
        let count_pairs = |alpha: f64| -> usize {
            (1u32..40).map(|seed| blocks(&swept(alpha, seed, 3), &keys).iter().filter(|b| b.len() == 2).count()).sum()
        };
        let big = count_pairs(1.0e3);
        let small = count_pairs(1.0e-3);
        assert!(
            big < small,
            "α_z = 1e3 formed {big} pairs and α_z = 1e-3 formed {small} — the concentration is \
             inverted or unread"
        );
        // ⛔ Both ends must be NON-DEGENERATE in the informative direction: a huge α must give
        //    essentially no pairs, a tiny α must give some.
        assert_eq!(big, 0, "α_z = 1e3 still formed {big} pair(s)");
        assert!(small > 10, "α_z = 1e-3 formed only {small} pairs across 39 seeds");
    }

    /// **The sweep is DETERMINISTIC at a fixed seed, and the subsample filter is the ONLY rng before
    /// the seating loop.**
    ///
    /// ⚠ The second half is the ledger claim: at `subsample >= 1` the filter draws NOTHING, so two
    /// runs that differ only in that parameter must consume the same stream.  ⛔ A filter that drew
    /// unconditionally would leave every partition valid while desynchronising the chain.
    #[test]
    fn the_sweep_is_deterministic_and_draws_nothing_for_a_full_subsample() {
        let a = swept(1.0, 99, 2);
        let b = swept(1.0, 99, 2);
        let keys = col_keys();
        assert_eq!(blocks(&a, &keys), blocks(&b, &keys), "the sweep is not deterministic at a fixed seed");

        // ⛔ Full-subsample ⇒ ZERO filter draws, asserted as an exact DRAW COUNT.  ⚠ MEASURED
        //    NECESSARY: an earlier version compared `subsample = 1.0` against `2.0` and against
        //    `0.5` — and making the filter draw UNCONDITIONALLY left it GREEN, because both of the
        //    first two then drew the same (larger) amount.  Only counting bites.
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, _, _) = one_class_cmix();
        let h_slot = vec![0.0f64; 4 * 5 / 2];
        let n_cols = col_keys().len();
        assert_eq!(n_cols, 4, "the fixture must have 4 columns");

        let mut part: FxHashMap<String, String> = FxHashMap::default();
        let mut rng = MersenneTwister::new(7);
        tkfdp_reassign_sweep(&h, &rs, &mut part, &h_slot, 1.0, None, 1.0, &mut rng);
        let next_after_sweep = rng.random();

        // ONE seating draw per column and nothing else ⇒ the sweep advanced exactly `n_cols`.
        let mut replay = MersenneTwister::new(7);
        for _ in 0..n_cols {
            let _ = replay.random();
        }
        assert_eq!(
            next_after_sweep.to_bits(), replay.random().to_bits(),
            "at subsample 1.0 the sweep did not consume EXACTLY one draw per column — the filter is \
             drawing when it should short-circuit"
        );

    }

    /// **ZERO COUPLING FACTORISES: a declared cap-2 pair with `H ≡ 0` must leave the likelihood
    /// UNCHANGED.**
    ///
    /// ⛔ The sharpest available identity, and it tests the pair-marginal kernel rather than the
    /// bookkeeping around it: the excess `pPmarg − pSmarg_i − pSmarg_j` is zero exactly when the two
    /// columns are independent, which is what `H ≡ 0` means. A pair kernel that double-counted a
    /// column, or peeled the pair against the wrong generator, would break this while still returning a
    /// finite, plausible number — and the all-singleton test above could never see it, because it never
    /// enters the pair branch at all.
    ///
    /// ★ And with a NON-zero coupling the value must MOVE, which is what makes the zero case evidence
    /// rather than a statement about an inert code path.
    #[test]
    fn a_declared_pair_at_zero_coupling_factorises_and_at_non_zero_coupling_does_not() {
        let d = fixture();
        let h = History::from_data(&d);
        let (rs, _q, _pi) = one_class_cmix();
        let keys = col_keys();

        // Cluster columns 0 and 1 as a cap-2 pair. The cluster id is the SORTED key pair, joined the
        // way `tkfdp_block_members` splits it.
        let (a, b) = if keys[0] <= keys[1] { (&keys[0], &keys[1]) } else { (&keys[1], &keys[0]) };
        let cid = format!("{a}:{b}");
        assert_eq!(tkfdp_block_members(&cid), vec![a.as_str(), b.as_str()], "the cluster-id encoding is not what block_members splits");
        let mut part: FxHashMap<String, String> = FxHashMap::default();
        part.insert(keys[0].clone(), cid.clone());
        part.insert(keys[1].clone(), cid);

        let singles = tkfdp_sub_logl(&h, &rs, &FxHashMap::default(), &vec![0.0f64; 10], None);
        let paired_zero = tkfdp_sub_logl(&h, &rs, &part, &vec![0.0f64; 10], None);
        assert!(
            (paired_zero - singles).abs() < 1e-9,
            "zero coupling did not factorise: paired {paired_zero} vs singles {singles}"
        );

        // ⛔ NON-VACUITY: with a real coupling the pair branch must CHANGE the answer, or the test above
        //    is proving that an unreachable branch is harmless.
        let mut slot = vec![0.0f64; 10];
        slot[0] = 2.5;
        let paired_coupled = tkfdp_sub_logl(&h, &rs, &part, &slot, None);
        assert!(
            (paired_coupled - singles).abs() > 1e-6,
            "a coupling of 2.5 moved nothing — the pair branch is inert"
        );
    }

    /// **`tkfdp_block_sizes` is the CRP's input, in msa-first-encounter order — and it is DUPLICATED.**
    ///
    /// ⛔⛔ FOUND BY PERTURBING: `tkfdp_log_prior` does NOT call `tkfdp_block_sizes`. It carries its own
    /// verbatim copy of the same derivation (the two `block_sizes.push(members.len())` sites), so the
    /// prior scores sizes this function never produced. ✔ Measured: a perturbation to one leaves the
    /// other green — the [[hand-maintained-list-drift-class]] shape applied to a DERIVATION rather than
    /// a list. ⇒ the last assertion below turns the duplication into a CHECKED fact: the prior's CRP
    /// term must equal `crp_log_density` over THIS function's sizes. Merging the two is a
    /// behaviour-risk refactor and is deliberately NOT done here.
    ///
    /// ⛔ The sizes ARE the CRP density's argument, so a wrong count is a wrong prior — and the ORDER
    /// matters because the Ewens density is written over the first-encounter sequence. Singletons must
    /// report 1 rather than being omitted, since the CRP normalises over every column.
    /// **GLOBAL (the Potts field H) and PER-FAMILY (the column partition and α_z) separate ADDITIVELY
    /// in the TKF-DP prior** — port of `ts/__tests__/multifamily-tkfdp-sharing.test.ts`, the MIXED-scope
    /// sharing case.
    ///
    /// ⛔ THE MECHANISM DOES NOT TRANSLITERATE, and that row's `destination` says so: the reference
    /// probes `prepareOverrideSharing` splitting `columnCRPCap2Prior` into a `globalTerm` and a
    /// `latentTerm` and asserts (i) `globalTerm.logProb + latentTerm.logProb == term.logProb` and
    /// (ii) the global half is UNMOVED by a different partition or α_z.  Rust has no `LogTargetTerm`
    /// to split (✔ `prepare_override_sharing` / `split_override_term` measured ABSENT), so what ports
    /// is the ALGEBRA those two assertions encode, which needs no seam at all.
    ///
    /// ★ Both collapse into ONE statement: the MIXED SECOND DIFFERENCE over (H, partition) vanishes.
    /// `prior` is `crp(partition, α_z) + (potts(H) + az(α_z))`, so moving H must shift every partition's
    /// prior by the SAME amount — which is exactly "the global half is additive and independent of the
    /// per-family latents".  If a future TKF-DP prior coupled H to the partition (a per-block field, say)
    /// this fails, and a `--families` run sharing H across families would then be scoring a term its
    /// per-family blocks do not own.
    ///
    /// ⚠ The bound is DERIVED, not chosen: the three addends are common to both legs, so the only
    /// thing between the second difference and an exact zero is the rounding of those common sums —
    /// a few ULP of the largest term, which is what is asserted.  ⚠ And the existing CRP-difference
    /// pin below is NOT this: it holds the slot FIXED at zeros, so it never varies the global half.
    #[test]
    fn the_global_potts_half_separates_additively_from_the_per_family_latents() {
        let h = History::from_data(&fixture());
        let keys = col_keys();
        let (a, b) = if keys[0] <= keys[1] { (&keys[0], &keys[1]) } else { (&keys[1], &keys[0]) };
        let cid = format!("{a}:{b}");
        let mut paired: FxHashMap<String, String> = FxHashMap::default();
        paired.insert(keys[0].clone(), cid.clone());
        paired.insert(keys[1].clone(), cid);
        let singles: FxHashMap<String, String> = FxHashMap::default();

        let (sigma_h, w, shape, rate) = (0.7f64, 1.0f64, 2.0f64, 1.0f64);
        let k = 4usize;
        let n = k * (k + 1) / 2;
        let h0 = vec![0.0f64; n];
        let mut h1 = vec![0.0f64; n];
        // A NON-UNIFORM field: a constant H is gauge-equivalent to zero coupling for the likelihood,
        // and a uniform slot would make this a weaker probe than it looks.
        for (i, v) in h1.iter_mut().enumerate() {
            *v = 0.25 * (i as f64) - 0.4;
        }

        let at = |slot: &[f64], part: &FxHashMap<String, String>, alpha_z: f64| {
            tkfdp_log_prior(&h, part, slot, alpha_z, sigma_h, w, shape, rate, None)
        };

        // ⛔ NON-VACUITY FIRST — both axes must genuinely move the prior, or the separability below is
        //    a statement about two numbers that were equal anyway.
        let base = at(&h0, &singles, 1.3);
        let moved_h = at(&h1, &singles, 1.3);
        let moved_p = at(&h0, &paired, 1.3);
        let moved_a = at(&h0, &singles, 5.2887);
        assert!(base.is_finite() && moved_h.is_finite(), "prior not finite: {base}, {moved_h}");
        assert!((moved_h - base).abs() > 1e-6, "the Potts field does not reach the prior: {base} vs {moved_h}");
        assert!((moved_p - base).abs() > 1e-6, "the partition does not reach the prior: {base} vs {moved_p}");
        assert!((moved_a - base).abs() > 1e-6, "alpha_z does not reach the prior: {base} vs {moved_a}");

        // (1) THE MIXED SECOND DIFFERENCE over (H, partition), and again over (H, alpha_z).
        let scale = [base, moved_h, moved_p, moved_a].iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let tol = 8.0 * f64::EPSILON * scale.max(1.0);
        for (name, d_other) in [
            ("partition", at(&h1, &paired, 1.3) - at(&h0, &paired, 1.3)),
            ("alpha_z", at(&h1, &singles, 5.2887) - at(&h0, &singles, 5.2887)),
        ] {
            let d_base = moved_h - base;
            assert!(
                (d_other - d_base).abs() <= tol,
                "the Potts field's contribution changed when the {name} changed                  ({d_base} vs {d_other}, tol {tol}) — the global half is NOT independent of the                  per-family latents, so a shared-H --families run would score a term its per-family                  blocks do not own"
            );
        }

        // (2) THE GLOBAL HALF IS THE POTTS NORMAL PRIOR AND NOTHING ELSE — recomputed here from the
        //     definition, sharing no code with the production loop, so (1) cannot pass by both halves
        //     being wrong in the same way.
        let potts = |slot: &[f64]| -> f64 {
            let ln_2pi = (2.0 * std::f64::consts::PI).dln();
            slot.iter().map(|&x| {
                let z = x / sigma_h;
                -0.5 * ln_2pi - sigma_h.dln() - 0.5 * z * z
            }).sum::<f64>()
        };
        let want = potts(&h1) - potts(&h0);
        assert!(
            (moved_h - base - want).abs() <= tol,
            "the prior's H-dependence is {} but the Potts normal prior's own difference is {want}              (tol {tol}) — the global half is not the term it is documented to be",
            moved_h - base
        );
    }

    #[test]
    fn the_block_sizes_count_every_column_and_report_singletons_as_one() {
        let d = fixture();
        let h = History::from_data(&d);
        let keys = col_keys();

        let all_singleton = tkfdp_block_sizes(&h, &FxHashMap::default(), None);
        assert_eq!(all_singleton, vec![1, 1, 1, 1], "all-singleton sizes {all_singleton:?}");

        let (a, b) = if keys[0] <= keys[1] { (&keys[0], &keys[1]) } else { (&keys[1], &keys[0]) };
        let cid = format!("{a}:{b}");
        let mut part: FxHashMap<String, String> = FxHashMap::default();
        part.insert(keys[0].clone(), cid.clone());
        part.insert(keys[1].clone(), cid);
        let paired = tkfdp_block_sizes(&h, &part, None);
        assert_eq!(paired.iter().sum::<usize>(), 4, "the sizes do not account for all 4 columns: {paired:?}");
        assert_eq!(paired.iter().filter(|&&x| x == 2).count(), 1, "expected exactly one pair: {paired:?}");
        assert_eq!(paired.iter().filter(|&&x| x == 1).count(), 2, "expected two singletons: {paired:?}");

        // ★ The DUPLICATION pin. `tkfdp_log_prior`'s CRP term is the only part of it that depends on
        //   the partition (the Potts slot and the α_z gamma are held fixed), so the DIFFERENCE between
        //   two partitions' priors must be exactly the difference of the CRP densities over the sizes
        //   THIS function reports. A drift between the two copies breaks it.
        let (alpha_z, sigma_h) = (1.3f64, 0.7f64);
        let slot = vec![0.0f64; 10];
        let p_single = tkfdp_log_prior(&h, &FxHashMap::default(), &slot, alpha_z, sigma_h, 0.0, 1.0, 1.0, None);
        let p_paired = tkfdp_log_prior(&h, &part, &slot, alpha_z, sigma_h, 0.0, 1.0, 1.0, None);
        let want = crate::engine::submodels::cat::crp_log_density(&paired, alpha_z)
            - crate::engine::submodels::cat::crp_log_density(&all_singleton, alpha_z);
        assert!(
            (p_paired - p_single - want).abs() < 1e-9,
            "the prior's CRP term disagrees with tkfdp_block_sizes: Δprior {} vs Δcrp {want}", p_paired - p_single
        );
        // ⛔ NON-VACUITY: the two partitions must give DIFFERENT CRP densities, or the pin is 0 == 0.
        assert!(want.abs() > 1e-6, "the two partitions have the same CRP density ({want}) — nothing is pinned");
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/felsenstein-paired-partial.test.ts` — the PARTIAL-presence pair CTMC
    // (`\secref{tkfdp-pair-ctmc}` "Partial presence").
    //
    // ⛔ `pair_column_log_prob_partial` is the kernel the cap-2 coupling excess is built from, and it is
    // the one that must handle columns whose present-node sets DIFFER — the ordinary case once the
    // alignment has gaps. Its only test callers were none.
    // ========================================================================

    /// `((0,1)3)` as a 3-leaf star with a 4-column alignment; `drop` removes that node from column j so
    /// the two columns have DIFFERENT presence.
    fn partial_cols(drop_i: Option<Node>, drop_j: Option<Node>)
        -> (History, Node, Directed, Vec<(Node, usize)>, Vec<(Node, usize)>)
    {
        let d = fixture();
        let h = History::from_data(&d);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        let mut col_i = msa[0].clone();
        let mut col_j = msa[1].clone();
        if let Some(n) = drop_i {
            col_i.retain(|&(m, _)| m != n);
        }
        if let Some(n) = drop_j {
            col_j.retain(|&(m, _)| m != n);
        }
        (h, root, dir, col_i, col_j)
    }

    /// A symmetric `A×A` Potts coupling over the RESIDUE alphabet (`scale == 0` ⇒ no coupling).
    ///
    /// ⚠ Over RESIDUES, not over cap-2 classes: `pair_column_log_prob_partial`'s `k` is the alphabet
    /// size (it asserts `q1` is `k×k`), and `h_full` is the residue-level Potts the pair CTMC couples
    /// with. ✔ Learned from the kernel's own assertion after passing a 2×2 by mistake.
    fn potts4(scale: f64) -> Vec<f64> {
        let mut h = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                h[i * 4 + j] = if i == j { scale } else { -scale / 3.0 };
            }
        }
        h
    }

    /// **ZERO COUPLING FACTORISES even under PARTIAL presence.**
    ///
    /// ⛔ The identity the whole cap-2 construction rests on, here at the kernel level and with the two
    /// columns present on DIFFERENT node sets — which is the case the partial kernel exists for and the
    /// one a same-presence test cannot reach. With `H ≡ 0` the pair CTMC decouples, so the union peel
    /// must return exactly the sum of the two single-column peels.
    ///
    /// ⚠ A kernel that mis-handled a node present in one column and absent in the other would still
    /// return a finite, plausible number — and the `--sample-tkfdp` chain would score every gapped
    /// column pair slightly wrong, with no crash.
    #[test]
    fn the_partial_pair_kernel_factorises_at_zero_coupling() {
        let (q, pi) = {
            let pi = vec![0.3, 0.2, 0.25, 0.25];
            let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
            (crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true), pi)
        };
        let empty = ObsTable::default();

        // ⚠⚠ The LAST case is the one the UNION matters for: dropping from BOTH columns at different
        //   nodes makes neither presence set a SUBSET of the other. ✔ MEASURED — with only
        //   `p_j ⊂ p_i` cases, replacing `P_i ∪ P_j` by `P_i` leaves every assertion green, because the
        //   union and `P_i` coincide. The four-case list is what makes the union observable.
        for drop in [(None, None), (None, Some(0u32)), (None, Some(1u32)), (Some(1u32), Some(0u32))] {
            let (h, root, dir, col_i, col_j) = partial_cols(drop.0, drop.1);
            let (p, b) = build_felsenstein_params(&h, root, &q, &pi, &empty);
            let s_i = tkfdp_col_log_prob_one(&p, &b, &col_i, &h, root, &dir);
            let s_j = tkfdp_col_log_prob_one(&p, &b, &col_j, &h, root, &dir);
            let joint = pair_column_log_prob_partial(
                &h, root, &dir, &col_i, &col_j, &q, &pi, &q, &pi, &potts4(0.0), 4,
            );
            assert!(s_i.is_finite() && s_j.is_finite(), "a single-column peel is not finite");
            assert!(
                (joint - (s_i + s_j)).abs() < 1e-9,
                "drop={drop:?}: zero-coupling pair {joint} != singles {} + {} = {}", s_i, s_j, s_i + s_j
            );
        }

        // ⛔ NON-VACUITY, two ways. A REAL coupling must move the answer, and the partial cases must
        //    genuinely have DIFFERENT presence sets — otherwise every case above is the same test.
        let (h, root, dir, col_i, col_j) = partial_cols(Some(1), Some(0));
        let p_i: FxHashSet<Node> = col_i.iter().map(|&(n, _)| n).collect();
        let p_j: FxHashSet<Node> = col_j.iter().map(|&(n, _)| n).collect();
        assert_ne!(p_i, p_j, "the dropped node did not change the presence set");
        assert!(p_i.iter().any(|n| p_j.contains(n)), "the two columns no longer OVERLAP — the partial path is bypassed");
        assert!(!p_j.is_subset(&p_i) && !p_i.is_subset(&p_j), "one presence set contains the other — the UNION is unexercised");
        let coupled = pair_column_log_prob_partial(
            &h, root, &dir, &col_i, &col_j, &q, &pi, &q, &pi, &potts4(1.5), 4,
        );
        let free = pair_column_log_prob_partial(
            &h, root, &dir, &col_i, &col_j, &q, &pi, &q, &pi, &potts4(0.0), 4,
        );
        assert!(coupled.is_finite() && (coupled - free).abs() > 1e-6, "a coupling of 1.5 moved nothing");
    }

    /// **DISJOINT columns take the independent fast path, and it AGREES with the coupled kernel.**
    ///
    /// ⛔ With no shared present node there is no doubly-matched branch, so the pair CTMC never couples
    /// anything and the answer cannot depend on `H`. ⚠ That is a stronger statement than the fast
    /// path's existence: it says the EARLY RETURN is not a shortcut that disagrees with the general
    /// case, which is exactly the hazard a fast path introduces.
    #[test]
    fn disjoint_columns_are_independent_of_the_coupling_matrix() {
        let pi = vec![0.3, 0.2, 0.25, 0.25];
        let exch = vec![1.0, 2.0, 0.8, 1.3, 0.9, 1.7];
        let q = crate::kernels::block_gibbs::build_gtr_q(&exch, &pi, true);

        let d = fixture();
        let h = History::from_data(&d);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        // Two columns restricted to DISJOINT leaves.
        let col_i: Vec<(Node, usize)> = msa[0].iter().copied().filter(|&(n, _)| n == 0).collect();
        let col_j: Vec<(Node, usize)> = msa[1].iter().copied().filter(|&(n, _)| n == 1).collect();
        assert!(!col_i.is_empty() && !col_j.is_empty(), "the disjoint fixture is empty");
        let p_i: FxHashSet<Node> = col_i.iter().map(|&(n, _)| n).collect();
        let p_j: FxHashSet<Node> = col_j.iter().map(|&(n, _)| n).collect();
        assert!(p_i.is_disjoint(&p_j), "the two columns are not disjoint");

        let a = pair_column_log_prob_partial(&h, root, &dir, &col_i, &col_j, &q, &pi, &q, &pi, &potts4(0.0), 4);
        for scale in [0.5f64, 1.5, -2.0] {
            let b = pair_column_log_prob_partial(&h, root, &dir, &col_i, &col_j, &q, &pi, &q, &pi, &potts4(scale), 4);
            assert_eq!(b.to_bits(), a.to_bits(), "scale={scale}: a disjoint pair depends on the coupling");
        }
        assert!(a.is_finite(), "the disjoint pair is not finite");
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/cluster-likelihood-nary.test.ts` — the cluster CODEC and the
// partition densities.
//
// ⛔ The cluster id is a STRING (`sorted(member coord-keys).join(':')`), so the codec is the only
// thing standing between a partition and its members.  A round trip that is not an involution
// silently re-partitions the columns: every downstream call still runs, every likelihood is still
// finite, and the chain samples a different latent space.
// ============================================================================
#[cfg(test)]
mod cluster_codec_tests {
    use super::*;

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// **`block_members(block_cluster_id(m)) == sorted(m)` — the codec ROUND-TRIPS, and it CANONICALISES.**
    ///
    /// ★ Two claims in one, and the second is the load-bearing one: the id is built from the SORTED
    /// members, so two call sites that happened to enumerate the same block in different orders must
    /// produce the SAME id.  ⛔ Without that, a cap-2 pair seated as `{b, a}` and looked up as
    /// `{a, b}` would be two different clusters — the partition would silently fragment and the Potts
    /// coupling term would score pairs that are not there.
    #[test]
    fn the_cluster_id_round_trips_and_is_order_canonical() {
        let cases: &[&[&str]] = &[
            &["c7"],
            &["c3", "c1"],
            &["c9", "c2", "c5"],
            &["z", "a", "m", "b"],
        ];
        for &m in cases {
            let id = tkfdp_block_cluster_id(&ids(m));
            let back = tkfdp_block_members(&id);
            let mut want: Vec<&str> = m.to_vec();
            want.sort_unstable();
            assert_eq!(back, want, "round trip of {m:?} gave {back:?}");
        }
        // CANONICALISATION: every permutation of a block maps to ONE id.
        let a = tkfdp_block_cluster_id(&ids(&["c1", "c2", "c3"]));
        let b = tkfdp_block_cluster_id(&ids(&["c3", "c1", "c2"]));
        let c = tkfdp_block_cluster_id(&ids(&["c2", "c3", "c1"]));
        assert_eq!(a, b, "two orderings of one block gave different ids");
        assert_eq!(a, c, "two orderings of one block gave different ids");
        // ⛔ NON-VACUITY: DIFFERENT blocks must give DIFFERENT ids, or canonicalisation is collapse.
        assert_ne!(a, tkfdp_block_cluster_id(&ids(&["c1", "c2"])), "a 2-block and a 3-block share an id");
        assert_ne!(a, tkfdp_block_cluster_id(&ids(&["c1", "c2", "c4"])), "two distinct blocks share an id");
    }

    /// **A SINGLETON id is the member itself, so a singleton costs no encoding.**
    ///
    /// ⚠ Load-bearing for the cap-2 reassign sweep, which represents an unseated column by its own
    /// coord key and relies on `partition.get(key).unwrap_or(key)` being consistent with the encoded
    /// form.  ⛔ If a singleton encoded as `"key:"` or `"key"`-with-a-separator the two spellings
    /// would denote the same block while comparing unequal.
    #[test]
    fn a_singleton_block_encodes_to_its_own_key() {
        let k = "col42";
        assert_eq!(tkfdp_block_cluster_id(&ids(&[k])), k);
        assert_eq!(tkfdp_block_members(k), vec![k]);
    }

    /// **The CRP density is a function of the block-size MULTISET, not of the labelling or the order.**
    ///
    /// ★ `logΓ(α) + K·ln α + Σ_c logΓ(s_c) − logΓ(α+M)` is symmetric in the sizes, which is what makes
    /// the sorted-ascending convention a FORMATTING choice rather than a modelling one — but the sum
    /// is still f64, so "symmetric in exact arithmetic" and "bitwise equal" are different claims.
    /// ⚠ Both are asserted here, and the fixture is checked to have DISTINCT sizes so a permutation is
    /// a real permutation.
    #[test]
    fn the_crp_density_depends_only_on_the_block_size_multiset() {
        let alpha = 1.7_f64;
        let sizes = [1usize, 2, 3, 5];
        let a = crp_log_density(&sizes, alpha);
        let mut perm = sizes;
        perm.reverse();
        let b = crp_log_density(&perm, alpha);
        assert!(a.is_finite(), "the CRP density is {a}");
        assert!((a - b).abs() < 1e-12, "permuting the sizes moved the density: {a} vs {b}");
        // ⛔ NON-VACUITY: a DIFFERENT multiset must give a different density.
        let c = crp_log_density(&[1usize, 1, 4, 5], alpha);
        assert!((a - c).abs() > 1e-6, "two different partitions give the same CRP density");
        // And the α-dependence must be real (a density that ignored α would pass everything above).
        assert!((a - crp_log_density(&sizes, 0.3)).abs() > 1e-6, "the CRP density ignores α");
    }

    /// **All-singletons and one-big-block are the two CRP extremes, and the formula places them
    /// correctly relative to α.**
    ///
    /// ★ A closed-form check that does not re-spell the implementation: with `M` items, the
    /// all-singleton partition has `K = M` and every `logΓ(1) = 0`, so its density is
    /// `logΓ(α) + M·ln α − logΓ(α+M)`; the single-block partition has `K = 1` and one `logΓ(M)` term.
    /// ⛔ At α < 1 the CRP favours FEWER blocks and at α > 1 MORE — asserted in both directions, which
    /// is the sign the concentration parameter is wired the right way round.
    #[test]
    fn the_crp_extremes_move_the_right_way_with_the_concentration() {
        let m = 6usize;
        let singles = vec![1usize; m];
        let one_block = vec![m];
        for &(alpha, singles_should_win) in &[(0.2_f64, false), (5.0, true)] {
            let s = crp_log_density(&singles, alpha);
            let o = crp_log_density(&one_block, alpha);
            // Closed forms, assembled independently.
            let lg = crate::numerics::gamma::log_gamma;
            let want_s = lg(alpha) + (m as f64) * alpha.ln() - lg(alpha + m as f64);
            let want_o = lg(alpha) + alpha.ln() + lg(m as f64) - lg(alpha + m as f64);
            assert!((s - want_s).abs() < 1e-10, "all-singleton: {s} vs the closed form {want_s}");
            assert!((o - want_o).abs() < 1e-10, "single-block: {o} vs the closed form {want_o}");
            assert_eq!(
                s > o, singles_should_win,
                "at α={alpha} the all-singleton partition scores {s} against the single block's {o}"
            );
        }
    }
}

/// ★★ **W5-42 — `_stat_cluster_moves`: TKF-DP's two auxiliary movers, `cluster.alphaZSlice`
/// (op 111) and `cluster.pottsSlide` (op 110), each against its OWN kind of reference.**
///
/// ⛔ **TWO DIFFERENT REFERENCES, DELIBERATELY — and the reference suite's header is emphatic that
/// the obvious choice is wrong for the second one.**  Quoted, because it saves a wrong decision:
/// *"the cap-2 likelihood depends on H only through DIFFERENCES of entries … the per-entry posterior
/// has a flat, prior-controlled ridge along (1,1,1).  A uniform 3-D Riemann grid mis-integrates that
/// ridge: its per-entry mean is resolution-unstable (−0.33 at G=31 vs ~0 at G=41) while two
/// independent MCMC samplers agree to ~0.01."*  ⇒ **do not "improve" the Potts gate into a grid.**
///
/// - **α_z** is one scalar with no ridge, so an EXACT 1-D grid over `ln α` is the right reference.
/// - **Potts** is checked by INDEPENDENT-SAMPLER AGREEMENT: the production component-wise slide and
///   a hand-written all-3-entry Gaussian random walk are two MH samplers of the SAME target, so
///   their binned marginals and moments must agree iff the move is unbiased.
///
/// # ★ Both arms drive the PRODUCTION chain, which the reference cannot
///
/// The reference reaches into the term object and calls `operator.propose` directly.  Here both
/// movers run inside `run_mcmc_native` and the sampled values are read off the `sampled_scalar_params`
/// channel (`tkfdp.alphaZ`, `tkfdp.potts{i}` — added for this cell, additive and rng-free).  That
/// matters: a hand-copied target is the weakness this estate has been correcting elsewhere, and here
/// it would have meant re-spelling op 111's slice density in the test.
#[cfg(test)]
mod cluster_moves_stat_tests {
    use super::*;
    use crate::engine::submodels::cap2_crp::{cap2_key, crp_cap2_log_density, enumerate_cap2_partitions, partition_summary};
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};

    /// The reference's α_z fixture: 4 DNA leaves on `((A,B)X,(C,D)Y)Z`, 5 ungapped columns.
    /// Node ids follow the Newick TOKEN STREAM: A=0, B=1, X=2, C=3, D=4, Y=5, Z=6.
    fn alphaz_fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 5], [4, 5], [2, 6], [5, 6]],
            branch_length: vec![(0, 2, 0.2), (1, 2, 0.3), (3, 5, 0.25), (4, 5, 0.35), (2, 6, 0.15), (5, 6, 0.2)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5)],
            // A ACGTA  B ACGAA  C ACGTT  D AGGTA   (0=A 1=C 2=G 3=T)
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0]),
                (1, vec![0, 1, 2, 0, 0]),
                (3, vec![0, 1, 2, 3, 3]),
                (4, vec![0, 2, 2, 3, 0]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    /// The reference's Potts fixture: the same tree on a BINARY alphabet, 4 columns.
    fn potts_fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..4).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 5], [4, 5], [2, 6], [5, 6]],
            branch_length: vec![(0, 2, 0.2), (1, 2, 0.3), (3, 5, 0.25), (4, 5, 0.35), (2, 6, 0.15), (5, 6, 0.2)],
            seq_len: vec![(0, 4), (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4)],
            // A 0101  B 0100  C 0110  D 1101
            seqs: vec![
                (0, vec![0, 1, 0, 1]),
                (1, vec![0, 1, 0, 0]),
                (3, vec![0, 1, 1, 0]),
                (4, vec![1, 1, 0, 1]),
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    /// A ONE-CLASS C-mixture over the given generator — the reference's `BlockyRateMatrix([Q],[1])`.
    /// ⚠ `a` is the ALPHABET size, not the class count (the class count is `weights.len()`); getting
    /// that backwards silently sizes the Potts slot wrong, since the slot is `a(a+1)/2`.
    fn one_class_cmix(a: usize, q: Vec<f64>, pi: Vec<f64>) -> String {
        let w = CMixtureWire {
            weights: vec![1.0], frequencies: vec![pi], exchangeabilities: vec![],
            normalize: true, a, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
            w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, profile_k: 4, profile_s: 80.0, exch_k: 8,
            class_q: vec![q],
        };
        serde_json::to_string(&w).expect("serialize the one-class cmixture wire")
    }

    /// JC69 on a 4-letter alphabet, the reference's α_z generator.
    fn jc69_dna() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -0.75 } else { 0.25 };
            }
        }
        (q, vec![0.25; 4])
    }

    /// ★ **The α_z arm: the production slice sampler against an EXACT 1-D grid.**
    ///
    /// α_z is PRIOR-ONLY (it does not enter the cap-2 substitution likelihood), so on a FIXED
    /// partition its conditional is exactly `Ewens(C|α_z)·Gamma(α_z;1,1)` and a 70-point grid over
    /// `ln α ∈ [−5,4]` integrates it to machine accuracy — no Monte Carlo on the reference side at all.
    /// ⚠ That is why a grid is right HERE and wrong for the Potts arm below: one scalar, no ridge.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_alpha_z_slice_samples_its_exact_conditional() {
        let d = alphaz_fixture();
        let (q, pi) = jc69_dna();
        // The reference pairs columns 0 and 2.
        let trace = tkfdp_scalar_trace(&d, 4, q, pi, (0, 2), &[0.0; 10], 70_701, 120_000, 0.0, 1.0, "tkfdp.alphaZ");

        // The EXACT reference, over the SAME density op 111 slice-samples: the Ewens crp term, the
        // Gamma(1,1) prior and the log-α Jacobian.  ⚠ `crp_log_density` is the function the op reads
        // (not `crp_cap2_log_density`), so the two differ by `S·logΓ(1)` = `S·(−2⁻⁵⁰)` per singleton —
        // negligible here, and named so the next reader does not "fix" it into a disagreement.
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        let cid = pair_cluster_id(&keys[0], &keys[2]);
        let partition: FxHashMap<String, String> =
            [(keys[0].clone(), cid.clone()), (keys[2].clone(), cid)].into_iter().collect();
        let block_sizes = tkfdp_block_sizes(&History::from_data(&d), &partition, None);
        const G: usize = 70;
        let (lo, hi) = (-5.0f64, 4.0f64);
        let dt = (hi - lo) / (G as f64 - 1.0);
        let log_t: Vec<f64> = (0..G)
            .map(|g| {
                let t = lo + g as f64 * dt;
                crp_log_density(&block_sizes, t.exp()) - t.exp() + t
            })
            .collect();
        let z = crate::numerics::math::log_sum_exp(&log_t);
        let exact: Vec<f64> = log_t.iter().map(|l| (l - z).exp()).collect();

        let mut emp = vec![0.0f64; G];
        for v in &trace {
            let g = ((v.ln() - lo) / dt).round();
            if g >= 0.0 && (g as usize) < G {
                emp[g as usize] += 1.0;
            }
        }
        let n = trace.len() as f64;
        for e in emp.iter_mut() { *e /= n; }
        let dev = emp.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        let distinct = {
            let mut v: Vec<u64> = trace.iter().map(|x| x.to_bits()).collect();
            v.sort_unstable();
            v.dedup();
            v.len()
        };
        println!("alphaZ: {} samples, {distinct} distinct, maxDev {dev:.4}", trace.len());

        // ⛔ NON-VACUITY: the weights live in the WIRE, so a mis-built wire runs a chain in which the
        //    slice never fires and `trace` is one value repeated — which would give maxDev ≈ the
        //    exact density's own peak and could pass a loose bound for entirely the wrong reason.
        assert!(trace.len() > 100_000, "only {} samples", trace.len());
        assert!(distinct > 10_000, "only {distinct} distinct α_z values — the slice did not move");
        // The reference's own bound, and it is INHERITED legitimately: the reference side here is a
        // deterministic quadrature of an exact conditional, so the bound is a statement about the
        // CHAIN's Monte-Carlo error alone and carries over with the fixture, which is transcribed.
        // ✔ PROVEN TO BITE: dropping the log-α Jacobian (`+ t`) from op 111's slice density — the one
        //   term that makes the sampler target the density in `ln α` rather than in α — gives
        //   maxDev **0.0351** against this 0.02 bound, with the clean run at 0.0012.
        assert!(dev < 0.02, "α_z binned marginal deviates from its exact conditional by {dev:.4}");
    }

    /// ★★ **The Potts arm: INDEPENDENT-SAMPLER AGREEMENT, not a grid — and the reference suite is
    /// emphatic about why.**
    ///
    /// ⛔ Quoted, because it would otherwise be "improved" into a grid: *"the cap-2 likelihood depends
    /// on H only through DIFFERENCES of entries … the per-entry posterior has a flat,
    /// prior-controlled ridge along (1,1,1).  A uniform 3-D Riemann grid mis-integrates that ridge:
    /// its per-entry mean is resolution-unstable (−0.33 at G=31 vs ~0 at G=41) while two independent
    /// MCMC samplers agree to ~0.01."*  ⇒ **the GRID is the unreliable reference here, not the chain.**
    ///
    /// So the reference is a second MH sampler with a DIFFERENT proposal: the production mover is
    /// COMPONENT-WISE (one entry per move, op 110), the reference perturbs ALL THREE jointly.  Two
    /// samplers of the same target must share a stationary law, so their per-entry binned marginals
    /// and moments agree iff the move is unbiased.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_potts_slide_agrees_with_an_independent_joint_sampler() {
        let d = potts_fixture();
        // The reference's binary generator: π = (0.4, 0.6), rate 2.0.
        let (pi, rate) = (vec![0.4f64, 0.6], 2.0f64);
        let q = vec![-(rate * pi[1]), rate * pi[1], rate * pi[0], -(rate * pi[0])];
        const K: usize = 2;
        const SLOT: usize = K * (K + 1) / 2; // 3 free entries
        const SIGMA_H: f64 = 1.0;
        const N: usize = 300_000;

        // (a) the PRODUCTION chain, read off the scalar channel.
        let mut prod: Vec<Vec<f64>> = Vec::with_capacity(SLOT);
        for e in 0..SLOT {
            prod.push(tkfdp_scalar_trace(
                &d, K, q.clone(), pi.clone(), (0, 1), &[0.0; SLOT], 31_337, N, 1.0, 0.0,
                &format!("tkfdp.potts{e}"),
            ));
        }

        // (b) the INDEPENDENT reference: an all-3-entry joint Gaussian RW over the SAME target.
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        let cid = pair_cluster_id(&keys[0], &keys[1]);
        let partition: FxHashMap<String, String> =
            [(keys[0].clone(), cid.clone()), (keys[1].clone(), cid)].into_iter().collect();
        let h = History::from_data(&d);
        let cmix = parse_cmixture_json(&one_class_cmix(K, q.clone(), pi.clone()))
            .expect("the one-class cmixture wire must parse");
        let log_normal = |x: f64| -0.5 * (2.0 * std::f64::consts::PI).ln() - SIGMA_H.ln() - 0.5 * (x / SIGMA_H).powi(2);
        let score = |slot: &[f64]| -> f64 {
            tkfdp_sub_logl(&h, &cmix, &partition, slot, None)
                + slot.iter().map(|&x| log_normal(x)).sum::<f64>()
        };
        let mut rng = crate::numerics::rng::MersenneTwister::new(424_242);
        let mut cur = vec![0.0f64; SLOT];
        let mut cur_s = score(&cur);
        let mut refs: Vec<Vec<f64>> = vec![Vec::with_capacity(N); SLOT];
        let mut accepted = 0usize;
        for _ in 0..N {
            let prop: Vec<f64> = {
                let mut draw = || rng.random();
                cur.iter().map(|&x| x + 0.6 * standard_normal(&mut draw)).collect()
            };
            let ns = score(&prop);
            if rng.random().ln() < ns - cur_s {
                cur = prop;
                cur_s = ns;
                accepted += 1;
            }
            for e in 0..SLOT { refs[e].push(cur[e]); }
        }

        // Compare: binned marginals over [−3.5, 3.5] in 24 bins, plus means and sds.
        const B: usize = 24;
        let (blo, bhi) = (-3.5f64, 3.5f64);
        let dx = (bhi - blo) / B as f64;
        let hist = |v: &[f64]| -> Vec<f64> {
            let mut hb = vec![0.0f64; B];
            for &x in v {
                let b = ((x - blo) / dx).floor();
                if b >= 0.0 && (b as usize) < B { hb[b as usize] += 1.0; }
            }
            for c in hb.iter_mut() { *c /= v.len() as f64; }
            hb
        };
        let moments = |v: &[f64]| -> (f64, f64) {
            let n = v.len() as f64;
            let m = v.iter().sum::<f64>() / n;
            (m, (v.iter().map(|x| x * x).sum::<f64>() / n - m * m).max(0.0).sqrt())
        };
        let (mut worst_bin, mut worst_mean, mut worst_sd) = (0.0f64, 0.0f64, 0.0f64);
        for e in 0..SLOT {
            let (ha, hr) = (hist(&prod[e]), hist(&refs[e]));
            let bd = ha.iter().zip(&hr).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            let ((ma, sa), (mr, sr)) = (moments(&prod[e]), moments(&refs[e]));
            println!(
                "  potts{e}: binDev {bd:.4}  mean {ma:.4} vs {mr:.4}  sd {sa:.4} vs {sr:.4}"
            );
            worst_bin = worst_bin.max(bd);
            worst_mean = worst_mean.max((ma - mr).abs());
            worst_sd = worst_sd.max((sa - sr).abs());
        }
        println!(
            "potts: worst binDev {worst_bin:.4}, meanDev {worst_mean:.4}, sdDev {worst_sd:.4}; \
             reference accept {:.3}",
            accepted as f64 / N as f64
        );

        // ⛔ NON-VACUITY, three ways.  ★ The sd floor is the load-bearing one: if either sampler
        //    FROZE, its marginal would be a spike at 0 and the two could still "agree" on a mean of
        //    ~0 while agreeing about nothing.
        assert!(accepted > N / 100, "the reference RW accepted {accepted} of {N} — it is frozen");
        for e in 0..SLOT {
            let ((_, sa), (_, sr)) = (moments(&prod[e]), moments(&refs[e]));
            assert!(sa > 0.2 && sr > 0.2, "entry {e}: a marginal is degenerate (sd {sa:.4} / {sr:.4})");
        }

        // The reference's own bounds (0.025 / 0.03 / 0.03), inherited legitimately: the fixture, the
        // chain lengths, the bin grid and both proposals are transcribed, so the numbers are measured
        // on the same ground they were derived on.
        // ✔ PROVEN TO BITE, and the failure mode is worth recording because it is not a small shift:
        //   dropping the PRIOR delta from op 110's accept (`0.0 * (new_prior − cur_prior)`) leaves the
        //   Potts entries with nothing pulling them back, so the chain random-walks away —
        //   mean **659.0 / −52.2 / −51.5** against the reference's 0.28 / −0.58 / 0.30 and sd
        //   **309 / 158 / 158** against ~0.9.  binDev 0.1347 (5.4× the bound); the clean run is 0.0048.
        //   ⚠ The RUNTIME is the other tell — 708 s perturbed against 73 s clean, because a wandering
        //   H makes every cap-2 peel expensive.
        assert!(worst_bin < 0.025, "binned marginals disagree by {worst_bin:.4}");
        assert!(worst_mean < 0.03, "means disagree by {worst_mean:.4}");
        assert!(worst_sd < 0.03, "sds disagree by {worst_sd:.4}");
    }

    /// A cap-2 PAIR cluster id over two column coord-keys.  ⚠ `tkfdp_block_members` splits on `:`,
    /// so the id IS the two keys joined — and they are sorted, because the id is a set and a chain
    /// that produced them in the other order must land in the same block.
    fn pair_cluster_id(a: &str, b: &str) -> String {
        if a <= b { format!("{a}:{b}") } else { format!("{b}:{a}") }
    }

    /// Build + run a TKF-DP chain, returning the per-sample values of one scalar channel.
    ///
    /// ⚠ The two move weights live in the TKF-DP WIRE, not in `NativeRunConfig` — getting that wrong
    /// silently runs a chain in which neither mover is ever selected, and the gate would then be
    /// measuring the initial value.  The non-vacuity floors below are what catch that.
    #[allow(clippy::too_many_arguments)]
    fn tkfdp_scalar_trace(
        d: &HistoryData, a: usize, q: Vec<f64>, pi: Vec<f64>, pair_cols: (usize, usize),
        potts_slot: &[f64], seed: u32, n: usize, w_potts: f64, w_alphaz: f64, want: &str,
    ) -> Vec<f64> {
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(d, None);
        let cid = pair_cluster_id(&keys[pair_cols.0], &keys[pair_cols.1]);
        let partition = serde_json::json!([[&keys[pair_cols.0], &cid], [&keys[pair_cols.1], &cid]]);
        let cmix = one_class_cmix(a, q.clone(), pi.clone());
        let tkfdp = serde_json::json!({
            "cmixture_json": cmix,
            "partition": partition,
            "potts_slot": potts_slot,
            "alpha_z": 1.0,
            "sigma_h": 1.0,
            "alphaz_weight": 1.0,
            "alphaz_shape": 1.0,
            "alphaz_rate": 1.0,
            "w_reassign": 0.0,
            "w_potts": w_potts,
            "w_alphaz": w_alphaz,
            "potts_sigma": 1.2,
            "alphaz_slice_width": 1.0,
        })
        .to_string();
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = 0.05;
        c.mu = 0.06;
        c.r = 0.3;
        c.seed = seed;
        c.n = n;
        c.thinning = 1;
        c.burn_in = n / 20;
        c.scale_bound = 0.3;
        c.max_internal_seq_len_ratio = 2.0;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0;
        c.temperature_sub = 1.0;
        c.temperature_indel = 1.0;
        c.tkfdp_json = Some(tkfdp);
        c.record_trace = true;
        let out = run_mcmc_native(d, &q, &pi, c);
        let idx = out
            .scalar_param_names
            .iter()
            .position(|s| s == want)
            .unwrap_or_else(|| panic!(
                "no `{want}` in the scalar channel; it carries {:?}", out.scalar_param_names
            ));
        out.sampled_scalar_params.iter().map(|row| row[idx]).collect()
    }

    // ========================================================================
    // ★★ W5 port of `_stat_column_crp_gibbs_invariance.test.ts` (2026-12-15).
    //
    // ⛔ The register listed this row as blocked on "✔ MEASURED: grep for
    // `enumerate_cap2_partitions`/`partition_summary`/`cap2_key` across rust/src returns NOTHING,
    // so this is the one row in my batch whose REFERENCE is genuinely TS-only".  ✔ All four named
    // items (including the hedged `crpCap2LogDensity`) are in `cap2_crp.rs` at :46/:58/:218/:252.
    //
    // ⚠ The row's blocker was also INCOMPLETE in the other direction: the TS experiment additionally
    // uses `buildClusterContext`/`colHash`, `partnerOf` and `makePottsCap2Model`, none of which it
    // mentions.  ✔ But Rust needs none of that machinery -- `tkfdp_reassign_sweep` computes its own
    // `column_coords_key` (the colHash twin) and keys the partition as `FxHashMap<String,String>`,
    // the same shape.  Only the `partner_of` inverse was missing, and it is four lines below.
    //
    // ★ The subject is NOT the 51-line jest file -- that is a thin wrapper that shells out.  It is
    // `ts/experiments/stat-column-crp-gibbs-invariance.ts`, whose three claims are ported here.
    // ========================================================================

    /// The reference's 5-column gapless DNA fixture: `((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z`
    /// over A=ACGTA B=ACGAA C=ACGTT D=AGGTA, encoded a=0 c=1 g=2 t=3.  Node ids follow the Newick
    /// TOKEN STREAM (A=0 B=1 X=2 C=3 D=4 Y=5 Z=6), which is what `parse_newick` produces.
    fn crp_invariance_fixture() -> HistoryData {
        let ung: Vec<[usize; 2]> = (0..5).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 2], [1, 2], [3, 5], [4, 5], [2, 6], [5, 6]],
            branch_length: vec![(0, 2, 0.2), (1, 2, 0.3), (3, 5, 0.25), (4, 5, 0.35), (2, 6, 0.15), (5, 6, 0.2)],
            seq_len: vec![(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5)],
            seqs: vec![
                (0, vec![0, 1, 2, 3, 0]), // A ACGTA
                (1, vec![0, 1, 2, 0, 0]), // B ACGAA
                (3, vec![0, 1, 2, 3, 3]), // C ACGTT
                (4, vec![0, 2, 2, 3, 0]), // D AGGTA
            ],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    /// `reversibleDNA(pi, rho)`: `Q_ij = rho_ij * pi_j` off-diagonal, negative diagonal.  ⚠ The
    /// reference does NOT unit-rate-normalise, and neither does this -- the Q is handed to the
    /// resident as `class_q_raw`, which `class_qs()` returns VERBATIM, so `normalize` is never
    /// consulted on this path and the two tiers' generators agree by construction.
    fn reversible_dna(pi: &[f64; 4], rho: &[[f64; 4]; 4]) -> Vec<f64> {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            let mut off = 0.0;
            for j in 0..4 {
                if i != j { q[i * 4 + j] = rho[i][j] * pi[j]; off += q[i * 4 + j]; }
            }
            q[i * 4 + i] = -off;
        }
        q
    }

    /// The reference's TWO-class blocky base: Q0 at weight 0.4, Q1 at weight 0.6.
    fn two_class_cmix_dna() -> CMixtureResident {
        let pi0 = [0.15, 0.30, 0.35, 0.20];
        let rho0 = [[0.0, 2.5, 0.6, 0.9], [2.5, 0.0, 1.1, 4.0], [0.6, 1.1, 0.0, 0.7], [0.9, 4.0, 0.7, 0.0]];
        let pi1 = [0.30, 0.20, 0.25, 0.25];
        let rho1 = [[0.0, 1.0, 3.0, 0.5], [1.0, 0.0, 0.8, 2.2], [3.0, 0.8, 0.0, 1.4], [0.5, 2.2, 1.4, 0.0]];
        let w = CMixtureWire {
            weights: vec![0.4, 0.6],
            frequencies: vec![pi0.to_vec(), pi1.to_vec()],
            exchangeabilities: vec![],
            normalize: true, a: 4, alpha_w: 1.0, a_pi: 1.0, a_rho: 1.0, b_rho: 1.0,
            w_weight: 0.0, w_profile: 0.0, w_exch: 0.0, profile_k: 4, profile_s: 80.0, exch_k: 8,
            class_q: vec![reversible_dna(&pi0, &rho0), reversible_dna(&pi1, &rho1)],
        };
        w.to_resident()
    }

    /// The reference's 4x4 cap-2 Potts H, packed into the slot the sweep reads: the UPPER TRIANGLE
    /// INCLUDING the diagonal, row-major, in `tkfdp_slot_to_potts`'s own `for i { for j in i.. }` order.
    fn potts_slot_4x4(h: &[[f64; 4]; 4]) -> Vec<f64> {
        let mut slot = Vec::with_capacity(10);
        for i in 0..4 { for j in i..4 { slot.push(h[i][j]); } }
        slot
    }

    /// The `partnerOf` inverse the TS context supplies and Rust does not: a partner array over the M
    /// column keys -> the `colKey -> clusterId` map the sweep and `tkfdp_sub_logl` consume.
    fn partner_to_partition(partner: &[usize], keys: &[String]) -> FxHashMap<String, String> {
        let mut m = FxHashMap::default();
        for (i, &j) in partner.iter().enumerate() {
            if j > i {
                let cid = pair_cluster_id(&keys[i], &keys[j]);
                m.insert(keys[i].clone(), cid.clone());
                m.insert(keys[j].clone(), cid);
            }
        }
        m
    }

    /// The inverse direction: the sweep's partition map -> a partner array, for `cap2_key`.
    fn partition_to_partner(pm: &FxHashMap<String, String>, keys: &[String]) -> Vec<usize> {
        let idx: FxHashMap<&str, usize> = keys.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
        let mut partner: Vec<usize> = (0..keys.len()).collect();
        for (i, k) in keys.iter().enumerate() {
            if let Some(cid) = pm.get(k) {
                // `pair_cluster_id` is symmetric in its two keys, so the partner is whichever OTHER
                // key maps to the same cluster id.
                if let Some((j, _)) = keys.iter().enumerate().find(|(j, k2)| *j != i && pm.get(*k2) == Some(cid)) {
                    partner[i] = idx[keys[j].as_str()];
                }
            }
        }
        partner
    }

    fn renorm(log_w: &[f64]) -> Vec<f64> {
        let mx = log_w.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = log_w.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = w.iter().sum();
        w.into_iter().map(|x| x / z).collect()
    }

    /// The reference's GOLD coupling matrix (H != 0) and its concentration.
    const H_GOLD: [[f64; 4]; 4] = [
        [0.0, -1.5, 0.4, 0.0], [-1.5, 0.0, 0.0, 0.9], [0.4, 0.0, 0.0, -0.7], [0.0, 0.9, -0.7, 0.0],
    ];
    const ALPHA_Z: f64 = 1.4;

    /// The EXACT enumerable cap-2 posterior: for every partition, the Ewens cap-2 prior times the
    /// cluster-aware substitution likelihood, renormalised over the 26 partitions of M=5.
    fn exact_posterior(h_slot: &[f64], keys: &[String], hist: &History, rs: &CMixtureResident)
        -> FxHashMap<String, f64>
    {
        let parts = enumerate_cap2_partitions(keys.len());
        let log_w: Vec<f64> = parts.iter().map(|p| {
            crp_cap2_log_density(&partition_summary(p), ALPHA_Z)
                + tkfdp_sub_logl(hist, rs, &partner_to_partition(p, keys), h_slot, None)
        }).collect();
        let probs = renorm(&log_w);
        parts.iter().zip(probs).map(|(p, pr)| (cap2_key(p), pr)).collect()
    }

    /// N sweeps of the production reassign kernel, counting the partition it occupies.
    fn run_sweeps(h_slot: &[f64], keys: &[String], hist: &History, rs: &CMixtureResident,
                  n: usize, seed: u32) -> FxHashMap<String, usize>
    {
        let mut rng = MersenneTwister::new(seed);
        let mut partition: FxHashMap<String, String> = FxHashMap::default();
        let mut count: FxHashMap<String, usize> = FxHashMap::default();
        for _ in 0..n {
            tkfdp_reassign_sweep(hist, rs, &mut partition, h_slot, ALPHA_Z, None, 1.0, &mut rng);
            *count.entry(cap2_key(&partition_to_partner(&partition, keys))).or_insert(0) += 1;
        }
        count
    }

    /// max |empirical - exact| over the exact support, plus any key the chain visited that the
    /// enumeration does NOT contain -- a non-cap-2 state would be a kernel defect, not a deviation.
    fn max_dev(exact: &FxHashMap<String, f64>, count: &FxHashMap<String, usize>, n: usize) -> (f64, usize) {
        let invalid = count.keys().filter(|k| !exact.contains_key(*k)).count();
        let md = exact.iter().fold(0.0f64, |acc, (k, p)| {
            acc.max(((*count.get(k).unwrap_or(&0) as f64) / n as f64 - p).abs())
        });
        (md, invalid)
    }

    /// ★ DP-3, the gold arm: repeated sweeps reproduce the EXACTLY ENUMERATED cap-2 posterior.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_reassign_sweep_reproduces_the_exact_cap2_posterior() {
        let d = crp_invariance_fixture();
        let hist = History::from_data(&d);
        let rs = two_class_cmix_dna();
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        assert_eq!(keys.len(), 5, "the fixture must present 5 columns, got {}", keys.len());
        let slot = potts_slot_4x4(&H_GOLD);

        let exact = exact_posterior(&slot, &keys, &hist, &rs);
        assert_eq!(exact.len(), 26, "M=5 has 26 cap-2 partitions, enumerated {}", exact.len());
        const N: usize = 80_000;
        let count = run_sweeps(&slot, &keys, &hist, &rs, N, 20_260_625);
        let (md, invalid) = max_dev(&exact, &count, N);
        assert_eq!(invalid, 0, "the chain visited {invalid} partition(s) outside the cap-2 enumeration");
        assert!(md < 0.015, "max |empirical - exact| = {md} over the 26 cap-2 partitions");
        // ⛔ NON-VACUITY: a chain pinned to one partition would also show a small deviation on the
        // 25 it never visits.  The posterior must actually be explored.
        assert!(count.len() >= 10, "only {} distinct partitions visited in {N} sweeps", count.len());
    }

    /// ★ The INVARIANCE arm: at H == 0 the cluster-aware likelihood cannot depend on the partition.
    /// This is an EXACT identity (no tolerance is owed), and it is what makes the prior arm below a
    /// test of the CRP sampler rather than of the likelihood.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_cluster_likelihood_is_partition_invariant_at_zero_coupling() {
        let d = crp_invariance_fixture();
        let hist = History::from_data(&d);
        let rs = two_class_cmix_dna();
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        let zeros = vec![0.0f64; 10];
        let all_singletons = tkfdp_sub_logl(&hist, &rs, &FxHashMap::default(), &zeros, None);
        for partner in [[1usize, 0, 2, 3, 4], [1, 0, 3, 2, 4]] {
            let v = tkfdp_sub_logl(&hist, &rs, &partner_to_partition(&partner, &keys), &zeros, None);
            assert!(
                (v - all_singletons).abs() < 1e-9,
                "at H=0 the partition {partner:?} scores {v}, the all-singleton state {all_singletons}"
            );
        }
        // ⛔ NON-VACUITY: the fixture must be one where coupling CAN matter, or invariance is empty.
        let coupled = tkfdp_sub_logl(&hist, &rs, &partner_to_partition(&[1, 0, 2, 3, 4], &keys),
                                     &potts_slot_4x4(&H_GOLD), None);
        assert!((coupled - all_singletons).abs() > 1e-6,
                "H_GOLD moves the likelihood by only {}; the invariance test is vacuous",
                (coupled - all_singletons).abs());
    }

    /// ★ The PRIOR arm: with the likelihood partition-invariant (above), the sweep must reproduce the
    /// pure cap-2 CRP prior -- isolating the sampler from the substitution model entirely.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_reassign_sweep_reproduces_the_crp_prior_at_zero_coupling() {
        let d = crp_invariance_fixture();
        let hist = History::from_data(&d);
        let rs = two_class_cmix_dna();
        let keys = crate::engine::coord_keys::column_coords_keys_from_data(&d, None);
        let zeros = vec![0.0f64; 10];
        let parts = enumerate_cap2_partitions(keys.len());
        let prior: FxHashMap<String, f64> = {
            let lw: Vec<f64> = parts.iter()
                .map(|p| crp_cap2_log_density(&partition_summary(p), ALPHA_Z)).collect();
            parts.iter().zip(renorm(&lw)).map(|(p, pr)| (cap2_key(p), pr)).collect()
        };
        const N: usize = 60_000;
        let count = run_sweeps(&zeros, &keys, &hist, &rs, N, 4242);
        let (md, invalid) = max_dev(&prior, &count, N);
        assert_eq!(invalid, 0, "the chain visited {invalid} partition(s) outside the enumeration");
        assert!(md < 0.015, "max |empirical - CRP prior| = {md}");
        assert!(count.len() >= 10, "only {} distinct partitions visited in {N} sweeps", count.len());
    }
}

// ★ The CHECKPOINT pair for this file's residents, generated from ONE field list each so the
// capture and the restore cannot disagree about which groups travel.  See
// `engine::checkpoint` for the rule and `engine::residents` for the census that checks it.
crate::impl_resident_state!(TkfDpResident, sampled, adapt);

#[cfg(test)]
mod reassign_bookkeeping_tests {
    //! ★★ THE EXPECTED VALUES ARE THE **REFERENCE'S OWN TEST'S**, not re-derived from this port.
    //! `ts/__tests__/column-crp-reassign.test.ts` :: "drops dead columns, re-singletons orphans, adds
    //! new singletons, flags new+orphaned" builds exactly this fixture — the 4-taxon DNA tree
    //! `((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;` over `ACGTA / ACGAA / ACGTT / AGGTA` — stocks the
    //! partition with one STALE pair (a real column paired with a column that no longer exists), one
    //! SURVIVING real pair, one wholly dead singleton, and two columns absent from the partition
    //! altogether, then asserts the post-move state entry by entry.  Porting that case means the
    //! oracle is the reference's, which is the only oracle that can certify a faithfulness port.
    use super::*;

    /// The reference's fixture, and its five column coord-keys in MSA order (its `hashes`).
    fn fixture() -> (History, Vec<String>) {
        let alphabet: Vec<String> = ["A", "C", "G", "T"].iter().map(|s| s.to_string()).collect();
        // ⚠⚠ THE INTERNAL NODES' SEQUENCES ARE PART OF THE FIXTURE, and omitting them is why the first
        //    version of this test read the MSA as 20 single-residue columns instead of 5.  The
        //    reference's own fixture passes `['X','*****'],['Y','*****'],['Z','*****']` alongside the
        //    four leaves: without an ancestral row there is no homology path between the leaves, so
        //    `build_msa` makes every residue its own column.  ★ Caught by the `real.len() == 5`
        //    non-vacuity assert, which is the only thing standing between that and a test that "passes"
        //    while the fixture cannot express what it is testing.
        let rows: Vec<(String, String)> = [
            ("A", "ACGTA"), ("B", "ACGAA"), ("C", "ACGTT"), ("D", "AGGTA"),
            ("X", "ACGTA"), ("Y", "ACGTA"), ("Z", "ACGTA"),
        ]
        .iter()
        .map(|(n, s)| (n.to_string(), s.to_string()))
        .collect();
        let h = crate::io::parse_tree_and_msa(
            "((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;", &rows, &alphabet, '-',
        )
        .expect("parse_tree_and_msa")
        .history;
        let h = History::from_data(&h);
        let keys = tkfdp_column_keys(&h, None);
        (h, keys)
    }

    #[test]
    fn the_relabel_drops_dead_columns_resingletons_orphans_and_flags_new_ones() {
        let (h, real) = fixture();
        // ⛔ NON-VACUITY: the reference's case needs FIVE columns — two of them deliberately absent from
        //    the partition so step (c) has something to do.  A fixture that produced fewer would make
        //    the "new singleton" assertions unreachable while the test still passed.
        assert_eq!(real.len(), 5, "the reference's fixture is a 5-column MSA; got {real:?}");

        let cid_stale = tkfdp_block_cluster_id(&[real[0].clone(), "cafef00d".to_string()]);
        let cid_real = tkfdp_block_cluster_id(&[real[1].clone(), real[2].clone()]);
        let mut partition: FxHashMap<String, String> = FxHashMap::default();
        partition.insert("deadbeef".into(), "deadbeef".into());
        partition.insert(real[0].clone(), cid_stale.clone());
        partition.insert("cafef00d".into(), cid_stale.clone());
        partition.insert(real[1].clone(), cid_real.clone());
        partition.insert(real[2].clone(), cid_real.clone());

        let (flagged, log_hr) = tkfdp_reassign_bookkeeping(&h, &mut partition, None);

        // ★ `logHR` is 0 BY CONSTRUCTION — the spec's pinned-pair case redraws no key — and the
        //   reference's test asserts it explicitly, so this port does too rather than leaving it implied.
        assert_eq!(log_hr, 0.0, "the relabel branch is a deterministic relabel, not a proposal");

        assert!(!partition.contains_key("deadbeef"), "(a) a wholly dead singleton must be dropped");
        assert!(!partition.contains_key("cafef00d"), "(a) a dead pair member must be dropped");
        assert_eq!(partition.get(&real[0]).map(String::as_str), Some(real[0].as_str()),
                   "(b) the orphan of the stale pair must be re-singletoned");
        assert_eq!(partition.get(&real[1]).map(String::as_str), Some(cid_real.as_str()),
                   "(b) a pair whose members BOTH survive must be left untouched");
        assert_eq!(partition.get(&real[2]).map(String::as_str), Some(cid_real.as_str()));
        assert_eq!(partition.get(&real[3]).map(String::as_str), Some(real[3].as_str()),
                   "(c) a column absent from the partition becomes a singleton");
        assert_eq!(partition.get(&real[4]).map(String::as_str), Some(real[4].as_str()));

        let mut want = vec![real[0].clone(), real[3].clone(), real[4].clone()];
        want.sort_unstable();
        assert_eq!(flagged, want, "the orphan and the two new columns are flagged; nothing else is");
        assert_eq!(partition.len(), 5, "exactly the five live columns remain");
    }

    /// ⛔ THE DEGENERATE CASE THE EARLY-RETURN DEPENDS ON: re-keying a partition that is ALREADY correct
    /// for the history must be the identity and must flag nothing.  Without this the function could
    /// "work" on the reference's case while churning every intact run.
    #[test]
    fn the_relabel_is_the_identity_on_an_already_consistent_partition() {
        let (h, real) = fixture();
        let cid = tkfdp_block_cluster_id(&[real[1].clone(), real[2].clone()]);
        let mut partition: FxHashMap<String, String> = FxHashMap::default();
        for (i, k) in real.iter().enumerate() {
            partition.insert(k.clone(), if i == 1 || i == 2 { cid.clone() } else { k.clone() });
        }
        let before = partition.clone();
        let (flagged, log_hr) = tkfdp_reassign_bookkeeping(&h, &mut partition, None);
        assert_eq!(log_hr, 0.0);
        assert!(flagged.is_empty(), "an intact partition flags nothing, got {flagged:?}");
        assert_eq!(partition, before, "an intact partition must be left byte-identical");
    }

    /// ★ LF-5 n-ary shrink: a block of THREE losing one member stays a re-keyed block of two rather than
    /// collapsing to singletons.  Unreachable at cap-2 (all blocks are size ≤ 2) and asserted anyway,
    /// because the reference's step (b) is written n-ary and a cap-2-only port would silently diverge the
    /// day the cap lifts — the shape this estate calls a reduction that is never exercised.
    #[test]
    fn a_block_of_three_losing_one_member_shrinks_to_a_rekeyed_block_of_two() {
        let (h, real) = fixture();
        let cid3 = tkfdp_block_cluster_id(&[real[0].clone(), real[1].clone(), "cafef00d".to_string()]);
        let mut partition: FxHashMap<String, String> = FxHashMap::default();
        partition.insert(real[0].clone(), cid3.clone());
        partition.insert(real[1].clone(), cid3.clone());
        partition.insert("cafef00d".into(), cid3.clone());
        let (flagged, _) = tkfdp_reassign_bookkeeping(&h, &mut partition, None);
        let want = tkfdp_block_cluster_id(&[real[0].clone(), real[1].clone()]);
        assert_eq!(partition.get(&real[0]).map(String::as_str), Some(want.as_str()));
        assert_eq!(partition.get(&real[1]).map(String::as_str), Some(want.as_str()));
        assert!(!flagged.contains(&real[0]), "a surviving block member is NOT flagged");
        assert!(flagged.contains(&real[3]), "the columns absent from the partition still are");
    }

    #[test]
    fn trees_equal_separates_an_alignment_move_from_a_topology_move() {
        let (h, _) = fixture();
        assert!(tkfdp_trees_equal(&h.tree, &h.tree.clone()));
        let mut other = h.tree.clone();
        let k = *other.iter().next().expect("a branch");
        other.remove(&k);
        assert!(!tkfdp_trees_equal(&h.tree, &other), "a different branch-key SET is a different tree");
    }
}

#[cfg(test)]
mod pinned_realign_span_tests {
    //! ★★ EVERY CELL IS A PORT OF `ts/__tests__/pinned-realign.test.ts`'s "pinned-realign span
    //! selection" describe, including its MOCK-CONTEXT construction — the reference builds the selector's
    //! input as a bare ordered column list plus per-column hashes, which is exactly what the Rust
    //! selector takes, so the two tiers are given the SAME input and the expected values are the
    //! reference's.
    //!
    //! ⛔ The reference's own helper couples each listed column to an OFF-REGION partner (`ext{i}`), so
    //! the only thing the selector can see is `cid != hash`.  Reproduced rather than simplified: coupling
    //! two listed columns to EACH OTHER would also make them adjacent pins and would pass a selector that
    //! ignored the wall rule entirely.
    use super::*;

    const U: Node = 1;
    const V: Node = 2;
    const EXT: Node = 9;

    /// A column present at the given nodes (positions are irrelevant to the selector).
    fn col(nodes: &[Node]) -> Vec<(Node, usize)> {
        nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect()
    }
    fn keys(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("h{i}")).collect()
    }
    /// Couple each listed column index to an off-region partner, as the reference's helper does.
    fn coupling(idxs: &[usize]) -> FxHashMap<String, String> {
        let mut p = FxHashMap::default();
        for (i, &ix) in idxs.iter().enumerate() {
            let h = format!("h{ix}");
            let partner = format!("ext{i}");
            p.insert(h.clone(), tkfdp_block_cluster_id(&[h, partner]));
        }
        p
    }
    fn region() -> FxHashSet<Node> {
        [U, V].into_iter().collect()
    }

    #[test]
    fn no_coupled_columns_on_the_region_means_no_realignable_span() {
        let msa = vec![col(&[U, V]), col(&[U]), col(&[U, V])];
        let k = keys(msa.len());
        let empty = FxHashMap::default();
        assert!(tkfdp_pinned_realign_spans(&msa, &k, &empty, &region()).is_empty());
        assert!(tkfdp_select_pinned_realign_span(&msa, &k, &empty, &region(), 0.5).is_none());
    }

    #[test]
    fn one_coupled_column_means_no_span_two_adjacent_pins_are_needed() {
        let msa = vec![col(&[U, V]), col(&[U]), col(&[U, V])];
        let k = keys(msa.len());
        assert!(tkfdp_pinned_realign_spans(&msa, &k, &coupling(&[0]), &region()).is_empty());
    }

    #[test]
    fn two_adjacent_coupled_matches_give_exactly_one_span() {
        // c0, c3 matched; c1, c2 are singleton indels in the interior.
        let msa = vec![col(&[U, V]), col(&[U]), col(&[V]), col(&[U, V])];
        let k = keys(msa.len());
        let p = coupling(&[0, 3]);
        assert_eq!(tkfdp_pinned_realign_spans(&msa, &k, &p, &region()), vec![[0usize, 3usize]]);
        let sel = tkfdp_select_pinned_realign_span(&msa, &k, &p, &region(), 0.5).expect("a span");
        assert_eq!(sel.anchors, [0, 3]);
        assert_eq!(sel.n_spans, 1);
        assert!(sel.log_prob.abs() < 1e-12, "-log(1) = 0, got {}", sel.log_prob);
    }

    #[test]
    fn three_adjacent_coupled_matches_give_two_spans_with_a_uniform_log_prob() {
        let msa = vec![col(&[U, V]), col(&[U]), col(&[U, V]), col(&[V]), col(&[U, V])];
        let k = keys(msa.len());
        let p = coupling(&[0, 2, 4]);
        assert_eq!(tkfdp_pinned_realign_spans(&msa, &k, &p, &region()), vec![[0, 2], [2, 4]]);
        let sel = tkfdp_select_pinned_realign_span(&msa, &k, &p, &region(), 0.5).expect("a span");
        assert!((sel.log_prob - -(2.0f64).ln()).abs() < 1e-12, "got {}", sel.log_prob);
        assert_eq!(sel.n_spans, 2);
    }

    #[test]
    fn a_coupled_indel_wall_between_two_matches_blocks_the_span() {
        // c0 match, c1 coupled-indel (present only at U) = WALL, c2 match.  c0 and c2 are not ADJACENT
        // coupled columns, so no span crosses the wall.  ⛔ This is the cell that separates a correct
        // selector from one that merely filters for pins: drop the wall from `coupled` and c0/c2 become
        // adjacent, yielding a span that would realign across a paired column.
        let msa = vec![col(&[U, V]), col(&[U]), col(&[U, V])];
        let k = keys(msa.len());
        assert!(tkfdp_pinned_realign_spans(&msa, &k, &coupling(&[0, 1, 2]), &region()).is_empty());
    }

    #[test]
    fn off_region_coupled_columns_are_ignored_entirely() {
        // c1 is coupled but present only at EXT ⇒ neither pin nor wall, so c0 and c2 stay adjacent.
        let msa = vec![col(&[U, V]), col(&[EXT]), col(&[U, V])];
        let k = keys(msa.len());
        assert_eq!(
            tkfdp_pinned_realign_spans(&msa, &k, &coupling(&[0, 1, 2]), &region()),
            vec![[0usize, 2usize]]
        );
    }

    /// ⛔ THE CLAMP, which the reference writes as `min(spans.length - 1, floor(rng() * spans.length))`.
    /// A `u` of exactly 1.0 must select the LAST span, not index out of range — and `u = 0` the first.
    /// Not in the reference's suite; added because an off-by-one here picks a different envelope on a
    /// measure-zero draw, which no byte gate on ordinary seeds would ever reach.
    #[test]
    fn the_uniform_pick_clamps_at_both_ends_of_the_span_list() {
        let msa = vec![col(&[U, V]), col(&[U]), col(&[U, V]), col(&[V]), col(&[U, V])];
        let k = keys(msa.len());
        let p = coupling(&[0, 2, 4]);
        let first = tkfdp_select_pinned_realign_span(&msa, &k, &p, &region(), 0.0).expect("a span");
        let last = tkfdp_select_pinned_realign_span(&msa, &k, &p, &region(), 1.0).expect("a span");
        assert_eq!(first.anchors, [0, 2]);
        assert_eq!(last.anchors, [2, 4], "u = 1.0 must clamp to the last span");
    }
}
