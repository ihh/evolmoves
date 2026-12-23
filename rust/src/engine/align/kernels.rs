//! Alignment kernels: root PSWM, edge peel, SMIDE emission tables + traceback, AlignNodes, SamplePaths, gap traceback, indel-ordering reconcile.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Port of `ts/felsenstein.ts logHistoryRootPSWM` (via `logRootProfile` /
/// `felsensteinMSALogProfile`): the "profile of a sequence in an MSA" — the un-priored
/// per-symbol log-profile (PSWM) at `root`, one row per position of `root`'s sequence.
/// The emission profile `AlignNodes`/`SplitAndAlign` feed to the SMIDE Forward.
///
/// Two cases, mirroring the TS:
///  - **Single-node** (empty tree, `root` in `seqs`; e.g. a leaf after `DeleteBranch`):
///    a one-hot per residue (single class ⇒ `row[sym]=0`, else `−∞`).
///  - **General**: `build_msa` at the CANONICAL root (= TS `BuildMSA`'s `max` node, so the
///    columns + order match), Felsenstein params ROOTED AT `root`, then for each column
///    where `root` is present (in MSA order ⇒ `root`'s sequence order) the probspace column
///    profile at `root` — the SAME `column_log_profile_probspace_into` the WASM
///    `felsenstein_batch_columns_log_profile` calls, with the SAME per-column inputs
///    (all column nodes, all present residues incl. `root`, subtree_root = `root`).
pub(crate) fn log_history_root_pswm(h: &History, root: Node, space: SubSpace) -> Vec<Vec<f64>> {
    let table = space.table();
    let a = space.block_a();
    // Mixture (+I/+Γ, or ★ B3 step 3 a PROFILE mixture): the profile is over the C·A AUGMENTED alphabet
    // (matching TS `logHistoryRootPSWM` on a BlockyRateMatrix — `ColumnLogProfile` returns the C·A CLV).
    // Reduces to the single-class path when the space is single-class (byte-identical — that path is
    // validated by the gap-B gate).
    let aug = space.aug();
    let spec = space.peel_spec();
    if h.tree.is_empty() {
        // Single-node history: the leaf CLV = one-hot per observed residue, expanded to the augmented
        // states via the CSR observation table (IUPAC/gaps-as-missing) and BROADCAST to every class block
        // (matching TS ColumnLogProfile on a single-node Blocky).  Empty table ⇒ legacy `row[c·A+s]=0`.
        return match h.seqs.get(&root) {
            Some(seq) => seq
                .iter()
                .map(|&s| {
                    let mut row = vec![f64::NEG_INFINITY; aug];
                    light_up(s as u8, aug, a, table, |k| row[k] = 0.0); // log(1)
                    row
                })
                .collect(),
            None => vec![],
        };
    }
    // MSA at the canonical (max-node) root — matches TS BuildMSA columns + order.
    let msa_root = canonical_root(&h.tree);
    let dir_msa = directed_topology(&h.tree, msa_root);
    let post_msa = postorder(&h.tree, msa_root);
    let msa = build_msa(h, msa_root, &dir_msa, &post_msa);
    // Felsenstein params rooted at the PROFILE node `root`, from the space's ONE peel recipe (the SAME
    // `build_felsenstein_params_spec` the likelihood uses; the leaf-broadcast kernel handles the
    // observed→augmented mapping).
    let (params, _branch) = build_felsenstein_params_spec(h, root, &spec, a, table);
    let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, aug);
    let mut out: Vec<Vec<f64>> = Vec::new();
    for col in &msa {
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        if !column_nodes.contains(&root) {
            continue; // profile only over columns where `root` is present (its seq order)
        }
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8)); // OBSERVED symbol; the kernel broadcasts to all blocks
                }
            }
        }
        let mut row = vec![0.0f64; aug];
        column_log_profile_probspace_into(&params, &_branch, &column_nodes, &leaf_residues, root, &mut scratch, &mut row);
        out.push(row);
    }
    out
}

/// WASM/native entry: the per-position log-profile (PSWM) at `root` for a serialized
/// History, as a `Vec<Vec<f64>>` (row per `root` position, `A` symbols each).
pub fn engine_log_history_root_pswm(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64]) -> Vec<Vec<f64>> {
    log_history_root_pswm(&History::from_data(d), root, SubSpace::new(q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default()))
}

/// WASM/test entry: the C·A AUGMENTED per-position log-profile (PSWM) at `root` under a +Γ/+I mixture —
/// isolates `log_history_root_pswm` at an arbitrary (incl. internal/midpoint) node vs TS
/// `logHistoryRootPSWM(h, node, blockySub)`.
pub fn engine_log_history_root_pswm_mix(d: &HistoryData, root: Node, q_row_major: &[f64], pi: &[f64], alpha: f64, k: usize, p_inv: f64) -> Vec<Vec<f64>> {
    let mix = MixtureCfg { p_inv, gamma_alpha: alpha, gamma_k: k, t_sub: 1.0, t_indel: 1.0 };
    log_history_root_pswm(&History::from_data(d), root, SubSpace::new(q_row_major, pi, mix, &ObsTable::default()))
}

/// The observed-residue content key of a column, over the OBSERVED (`h.seqs`) nodes only — the
/// engine analogue of ts/reattach-marginal.ts `leafKey` (internal/midpoint nodes auto-excluded,
/// since they are not in `seqs`).  Two columns with the same present-leaf residues share the key,
/// so an m-column of `h_m` (m internal ⇒ absent from the key) indexes the SAME edge-peel messages
/// as its mapped contracted column.  Sorted ⇒ canonical / order-independent.
pub(crate) fn column_content_key(col: &[(Node, usize)], h: &History) -> Vec<(Node, u8)> {
    // OBSERVED-LEAF-ONLY key (Class D fix, rust-port-residual-elimination-2026-09-27.md): the edge-peel
    // maps an h_m column to a CONTRACTED column, and h_m ≠ contracted are DIFFERENT trees (m spliced on
    // (l,n)), so their INTERNAL-node sets differ — a key that includes present-no-residue internal nodes
    // cannot map between them (the internal-node annotation is a per-tree build artifact).  The edge-peel
    // MESSAGE is a pure function of the column's OBSERVED-LEAF residues (the tree + branch lengths are
    // fixed; internal nodes are always in the tree and summed out identically), so keying on the observed
    // leaves is the CORRECT, tree-independent grouping — matching the documented TS `leafKey` intent.
    // (The Class-A lossless key is for the felsenstein ColumnLogProb dedup, a DIFFERENT, single-tree use.)
    let mut key: Vec<(Node, u8)> = Vec::new();
    for &(nn, pos) in col {
        if let Some(seq) = h.seqs.get(&nn) {
            if pos < seq.len() {
                key.push((nn, seq[pos] as u8)); // observed leaf residue only; internals / gaps dropped
            }
        }
    }
    key.sort_unstable();
    key
}

/// Port of ts/reattach-marginal.ts `{contentKeyedEdgePeel, midpointColumnPSWMForSplitFromPeel}` —
/// the reattach `usePeel` fast path.  m's per-column PSWM `seqm` computed by PEELING edge `(l,n)` of
/// the CONTRACTED history `contracted` ROOTED AT `l` (l's own observation folded via the outside
/// root mask) — giving per-content `(lSide = restAtP@n, nSide = down@n)` in log space — then, per
/// m-column of `h_m`:
///   `seqm[col][s] = pull_up_log_via_prob(logExp(u·ℓ), lSide)[s] + pull_up_log_via_prob(logExp((1−u)·ℓ), nSide)[s]`
/// WITHOUT the root prior `logπ` (exactly as `log_history_root_pswm`), where `u = l_lm/ℓ_ln`.
///
/// BIT-IDENTICAL to TS's `SplitAndAlign(...,edgePeel,u)` midpoint (the ~1e-12 difference from the
/// exact `log_history_root_pswm(h_m, m)` is the peel-vs-repeel summation-ORDER residual — precisely
/// the residual this closes vs runMCMC).  SINGLE-CLASS ONLY (the `use_fast`/usePeel gate requires
/// `mix.is_trivial()`); a mixture never reaches here.  Returns `None` on a degenerate frame (edge
/// absent) ⇒ the caller falls back to the exact `log_history_root_pswm` (matching TS's re-peel).
/// #115: the whole-tree outside-sweep root for BMTR's `forEdge` peel — the MAX-id degree≥2 node (an
/// internal, UNOBSERVED node where the `aOut[root] = all-ones` seed is correct).  The max-id node itself
/// can be an observed LEAF (a BMTR contracted tree where a leaf is the highest id), and the all-ones seed
/// would then DROP that leaf's observation from every non-incident edge's outside message (the forEdge
/// root-invariance bug: `seqm` ≠ `logHistoryRootPSWM`).  MAX-id (not min-id) degree≥2 ⇒ bit-identical where
/// the max-id node is already internal (the common case: max-id-degree≥2 == max-id ⇒ root unchanged).
/// Mirrors TS `contentKeyedWholeTreePeel` (doc/plans/rust-port-phase2-cleanup-debt.md #1).  Falls back to
/// `canonical_root` for a degenerate ≤2-node tree with no degree≥2 node.
pub(crate) fn whole_tree_peel_root(t: &Tree) -> Node {
    let mut deg: FxHashMap<Node, u32> = FxHashMap::default();
    for &b in t {
        let (lo, hi) = parse_branch(b);
        *deg.entry(lo).or_insert(0) += 1;
        *deg.entry(hi).or_insert(0) += 1;
    }
    let mut best: Option<Node> = None;
    for (&node, &d) in &deg {
        if d >= 2 {
            best = Some(best.map_or(node, |r| r.max(node)));
        }
    }
    best.unwrap_or_else(|| canonical_root(t))
}

/// The per-column up-down edge-peel map (content key → (lSide, nSide) directional messages) — the
/// INC-O2c-measured ~80% of a reattach move.  Memoised across a reattach direction's K tries via the
/// caller's `peel_cache` (invariant: the sweep depends only on (contracted, l, n, q, pi), not the split u).
// INC-O3b-2: (l_prob, l_scale, n_prob, n_scale) — the l-side and n-side messages as rescaled prob + scale,
// so the per-m-column pull-up (`pull_up_prob`) takes them directly (no `ln` read-out / re-`exp`).
pub(crate) type EdgePeelByContent = FxHashMap<Vec<(Node, u8)>, (Vec<f64>, f64, Vec<f64>, f64)>;

/// One built `by_content` entry: (content key, (lSide prob, lSide scale, nSide prob, nSide scale)).
pub(crate) type PeelPair = (Vec<(Node, u8)>, (Vec<f64>, f64, Vec<f64>, f64));

/// INC-O3c: whether to build `midpoint_seqm_edge_peel`'s per-column up-down sweeps in PARALLEL.  The sweep
/// (`updown_column_probspace_prob_into`) over the contracted tree is the dominant single-class reattach cost
/// (callgrind inclusive ≈483M Ir in this peel vs ≈112M for the whole selection scorer), each column is an
/// INDEPENDENT pure function keyed by content, and the per-direction `by_content` is built ONCE (O2d reuse)
/// — so parallelising across columns is BIT-NEUTRAL (native-parallel == sequential == wasm == 0.00e+0; no
/// ExecMode gate).  NATIVE-ONLY (rayon); wasm always sequential.  Mode override (test/bench via
/// `set_prefill_par_mode`): 1 force-par, 2 force-seq, else a threshold on the contracted-column count.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn edge_peel_use_par(ncols: usize, a: usize) -> bool {
    match EDGE_PEEL_PAR_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => ncols.saturating_mul(a) >= EDGE_PEEL_PAR_MIN_WORK,
    }
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn edge_peel_use_par(_ncols: usize, _a: usize) -> bool {
    false
}

/// Map each contracted column through `build` — in parallel (rayon) when `par`, else sequentially.  The
/// result (hence the de-duplicated map built from it in c_msa order) is identical regardless of `par`: each
/// `build(col)` is a pure function of the column, and duplicate content keys carry the same value.
/// NATIVE-ONLY parallel arm; wasm always sequential.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn collect_peel<F>(cols: &[Vec<(Node, usize)>], par: bool, build: F) -> Vec<PeelPair>
where
    F: Fn(&Vec<(Node, usize)>) -> PeelPair + Sync + Send,
{
    use rayon::prelude::*;
    if par {
        cols.par_iter().map(|c| build(c)).collect()
    } else {
        cols.iter().map(|c| build(c)).collect()
    }
}
#[cfg(target_arch = "wasm32")]
pub(crate) fn collect_peel<F>(cols: &[Vec<(Node, usize)>], _par: bool, build: F) -> Vec<PeelPair>
where
    F: Fn(&Vec<(Node, usize)>) -> PeelPair,
{
    cols.iter().map(|c| build(c)).collect()
}

pub(crate) fn midpoint_seqm_edge_peel(
    contracted: &History, l: Node, n: Node, m: Node, h_m: &History, u: f64,
    // ★ B3 step 3 — the PROPOSAL peel space (was a loose `(q, pi, table, mix)`).
    space: SubSpace,
    // INC-O2d reuse: `&mut None` ⇒ build the sweep here (byte-identical to the pre-cache path); the two
    // reattach K-loops pass ONE cell per direction so the (invariant) sweep is built once, not K times.
    peel_cache: &mut Option<EdgePeelByContent>,
) -> Option<Vec<Vec<f64>>> {
    // INC-O2 forward-peel C·A: under a rate mixture the edge-peel is over the C·A AUGMENTED (block-diagonal)
    // alphabet, mirroring `log_history_root_pswm`.  `a` = augmented CLV dim (C·A, or A single-class);
    // `block_a` = per-class residue alphabet.  Single-class (mix.is_trivial): a==block_a, revs==[Some(raw-q)],
    // mixture_logexp_blockdiag == flatten_amat(rev.log_exp_at) ⇒ BYTE-IDENTICAL to the pre-port code.
    let (table, block_a, a) = (space.table(), space.block_a(), space.aug());
    let spec = space.peel_spec();
    let ell = *contracted.branch_length.get(&make_branch_key(l, n))?;
    // The two u-dependent half-edge BLOCK-DIAGONAL log-transition matrices (l→m over u·ℓ, m→n over (1−u)·ℓ).
    let revs = build_scorer_revs(&spec, block_a);
    let half_l = mixture_logexp_blockdiag(&revs, u * ell, block_a, a); // l-side propagation
    let half_n = mixture_logexp_blockdiag(&revs, (1.0 - u) * ell, block_a, a); // n-side propagation
    let half_l_prob = exp_mat(&half_l, a); // INC-O2e: loop-invariant ⇒ exp ONCE (was C exps each per m-column)
    let half_n_prob = exp_mat(&half_n, a);

    // INC-O2d: build the per-column `by_content` sweep ONCE into `peel_cache` (invariant across a reattach
    // direction's K tries — only `u` varies, feeding the half-matrices/combine below, NOT the sweep).
    if peel_cache.is_none() {
    // Build content → (lSide, nSide) over EVERY contracted column (as TS iterates BuildMSA(contracted)).
    // The MSA is built at the canonical (max) root in both branches below.
    let c_root = canonical_root(&contracted.tree);
    let c_dir = directed_topology(&contracted.tree, c_root);
    let c_post = postorder(&contracted.tree, c_root);
    let c_msa = build_msa(contracted, c_root, &c_dir, &c_post);
    let mut by_content: EdgePeelByContent = FxHashMap::default();
    // INC-O3c: parallelise the per-column up-down sweeps (the dominant reattach cost) on native when the
    // alignment is large enough to amortise the thread-pool handoff; bit-neutral (see `collect_peel`/
    // `edge_peel_use_par`).
    let use_par = edge_peel_use_par(c_msa.len(), a);
    // ★ #114: BMTR's exhaustive usePeelBatch uses the MAX-rooted whole-tree `forEdge` peel; reattachMtm /
    // SPRA / nni / slideNodeAlign use the l-rooted per-edge `contentKeyedEdgePeel`.  The two are
    // root-INVARIANT (~1e-12) when the column's present-node set CONTAINS the root (every reattachMtm /
    // subsampled-BMTR case) but DIVERGE by ~5.8e-4 on a GAPPED column whose induced subtree EXCLUDES the
    // max-node root (only BMTR's EXHAUSTIVE evaluation of such a candidate reaches it — the #114 canary).
    // The `WHOLE_TREE_PEEL` thread-local (RAII-set by `batch_reattach_move` only) selects the branch.
    if WHOLE_TREE_PEEL.with(|c| c.get()) {
        // === Internal-rooted forEdge (BMTR, = TS contentKeyedWholeTreePeel, reattach-marginal.ts:265/344-366) ===
        // #115: root at the MAX-id degree≥2 (internal, UNOBSERVED) node, NOT the max-id node — the max-id
        // node can be an observed leaf whose `all-ones` seed would drop its emission (see
        // `whole_tree_peel_root`).  Bit-identical where max-id is already internal.  c_msa above stays at
        // c_root (its column CONTENT is root-invariant); only the peel's rooting + orientation change here.
        let wt_root = whole_tree_peel_root(&contracted.tree);
        let wt_dir = directed_topology(&contracted.tree, wt_root);
        let (params, branch) = build_felsenstein_params_spec(contracted, wt_root, &spec, block_a, table);
        let n_nodes = params.n_nodes;
        // The parent/child of edge (l,n) under the wt_root rooting: p = anc(l,n) toward wt_root; c = the other.
        let (e_lo, e_hi) = parse_branch(make_branch_key(l, n));
        let p_node = anc(e_lo, e_hi, &wt_dir);
        let c_node = if p_node == l { n } else { l };
        let cb = (c_node as usize) * a;
        // INC-O3c: per-column sweep + combine as a PURE closure, mapped (rayon on native) by collect_peel.
        // Scratch is per-call so each parallel task owns it; the shared inputs (params/branch/contracted/
        // table) are read-only (Sync).  Byte-identical to the former sequential loop.
        let build = |col: &Vec<(Node, usize)>| -> PeelPair {
            let mut ud = crate::kernels::felsenstein_probspace::FelsensteinUpDownScratch::new(n_nodes, a);
            let mut down_prob = vec![0.0f64; n_nodes * a];
            let mut down_scale = vec![0.0f64; n_nodes];
            let mut restatp_prob = vec![0.0f64; n_nodes * a];
            let mut restatp_scale = vec![0.0f64; n_nodes];
            let col_nodes: Vec<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut leaf_res: Vec<(Node, u8)> = Vec::new();
            let mut p_obs: Option<u8> = None;
            for &(nn, pos) in col {
                if let Some(seq) = contracted.seqs.get(&nn) {
                    if pos < seq.len() {
                        let s = seq[pos] as u8;
                        leaf_res.push((nn, s));
                        if nn == p_node { p_obs = Some(s); }
                    }
                }
            }
            // All-ones root mask (None) — contentKeyedWholeTreePeel convention; CORRECT because wt_root is
            // unobserved (no emission to fold).  The per-edge parent emission is folded below (forEdge pMask).
            // INC-O3b-2: probspace read-out (prob + scale); the TS twin's `felsenstein_batch_updown` wasm
            // export now emits prob+scale too, and both consume via pull_up_prob / pullUpScaledVec.
            updown_column_probspace_prob_into(
                &params, &branch, &col_nodes, &leaf_res, wt_root, &mut ud,
                &mut down_prob, &mut down_scale, &mut restatp_prob, &mut restatp_scale, None,
            );
            let child_prob = down_prob[cb..cb + a].to_vec(); // down(c): inside at the max-child (incl c's emission)
            let child_sc = down_scale[c_node as usize];
            let mut parent_prob = restatp_prob[cb..cb + a].to_vec(); // restAtP(c): outside at p (EXCL p's emission)
            let parent_sc = restatp_scale[c_node as usize];
            if let Some(po) = p_obs {
                let mut allowed = vec![false; a];
                light_up(po, a, block_a, table, |k| allowed[k] = true); // IUPAC-expand p's observed symbol, broadcast to each class block
                for s in 0..a { if !allowed[s] { parent_prob[s] = 0.0; } } // fold p's emission (prob-mask: 0 ⇔ log −∞)
            }
            // lSide/nSide by orientation (forEdge :364-365): the child endpoint gets childMsg.
            let ((l_prob, l_sc), (n_prob, n_sc)) = if l == c_node {
                ((child_prob, child_sc), (parent_prob, parent_sc))
            } else {
                ((parent_prob, parent_sc), (child_prob, child_sc))
            };
            (column_content_key(col, contracted), (l_prob, l_sc, n_prob, n_sc))
        };
        for (k, v) in collect_peel(&c_msa, use_par, build) {
            by_content.insert(k, v);
        }
    } else {
        // === l-rooted contentKeyedEdgePeel (reattachMtm / SPRA / nni / slideNodeAlign) ===
        let (params, branch) = build_felsenstein_params_spec(contracted, l, &spec, block_a, table);
        let n_nodes = params.n_nodes;
        let l_observed = contracted.seqs.contains_key(&l);
        let nb = (n as usize) * a;
        // INC-O3c: pure per-column closure, mapped (rayon on native) by collect_peel — byte-identical to the
        // former sequential loop (own scratch per call; read-only shared params/branch/contracted/table).
        let build = |col: &Vec<(Node, usize)>| -> PeelPair {
            let mut ud = crate::kernels::felsenstein_probspace::FelsensteinUpDownScratch::new(n_nodes, a);
            let mut down_prob = vec![0.0f64; n_nodes * a];
            let mut down_scale = vec![0.0f64; n_nodes];
            let mut restatp_prob = vec![0.0f64; n_nodes * a];
            let mut restatp_scale = vec![0.0f64; n_nodes];
            let col_nodes: Vec<Node> = col.iter().map(|&(nn, _)| nn).collect();
            let mut leaf_res: Vec<(Node, u8)> = Vec::new();
            let mut l_obs: Option<u8> = None;
            for &(nn, pos) in col {
                if let Some(seq) = contracted.seqs.get(&nn) {
                    if pos < seq.len() {
                        let s = seq[pos] as u8;
                        leaf_res.push((nn, s));
                        if nn == l { l_obs = Some(s); }
                    }
                }
            }
            // Root mask = l's one-hot observation, ONLY when l is an observed leaf present in this column.
            let mask_vec: Option<Vec<f64>> = if l_observed && l_obs.is_some() {
                let mut mk = vec![0.0f64; a];
                light_up(l_obs.unwrap(), a, block_a, table, |k| mk[k] = 1.0); // broadcast l's obs to each class block
                Some(mk)
            } else {
                None
            };
            updown_column_probspace_prob_into(
                &params, &branch, &col_nodes, &leaf_res, l, &mut ud,
                &mut down_prob, &mut down_scale, &mut restatp_prob, &mut restatp_scale,
                mask_vec.as_deref(),
            );
            let l_prob = restatp_prob[nb..nb + a].to_vec(); // l-side message at n (incl. l's obs via mask)
            let l_sc = restatp_scale[n as usize];
            let n_prob = down_prob[nb..nb + a].to_vec(); // n-side inside CLV at n
            let n_sc = down_scale[n as usize];
            (column_content_key(col, contracted), (l_prob, l_sc, n_prob, n_sc))
        };
        for (k, v) in collect_peel(&c_msa, use_par, build) {
            by_content.insert(k, v);
        }
    }
        *peel_cache = Some(by_content);
    }
    let by_content = peel_cache.as_ref().unwrap();

    // Apply per m-column of h_m (m present) — the mapped contracted column shares the content key.
    let m_root = canonical_root(&h_m.tree);
    let m_dir = directed_topology(&h_m.tree, m_root);
    let m_post = postorder(&h_m.tree, m_root);
    let m_msa = build_msa(h_m, m_root, &m_dir, &m_post);
    let ones_prob = vec![1.0f64; a]; // prob-space neutral: all-ones (⇔ log all-zeros) with scale 0
    let mut out: Vec<Vec<f64>> = Vec::new();
    for col in &m_msa {
        if !col.iter().any(|&(nn, _)| nn == m) {
            continue; // logRootProfile skips columns without the root (=m)
        }
        let key = column_content_key(col, h_m);
        let (l_prob, l_sc, n_prob, n_sc) = match by_content.get(&key) {
            Some((lp, ls, np, ns)) => (lp.as_slice(), *ls, np.as_slice(), *ns),
            None => (ones_prob.as_slice(), 0.0, ones_prob.as_slice(), 0.0), // pure m-insertion (both absent) ⇒ neutral
        };
        let l_at_m = pull_up_prob_mat(&half_l_prob, l_prob, l_sc, a);
        let n_at_m = pull_up_prob_mat(&half_n_prob, n_prob, n_sc, a);
        let mut prof = vec![0.0f64; a];
        for s in 0..a {
            prof[s] = l_at_m[s] + n_at_m[s]; // WITHOUT the root prior logπ (as log_history_root_pswm)
        }
        out.push(prof);
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// AlignNodes — the SMIDE Forward + stochastic traceback atom of every pairwise
// realign move (ts/mcmc.ts AlignNodes).  Reuses the existing Rust SMIDE Forward
// (`SmideForwardMatrix`) + tkf92 joint transition + the gap-B profile assembler.
// ---------------------------------------------------------------------------

/// Build the SMIDE Forward emission tables for a branch of length `ell`, matching the
/// TKF92 joint pair HMM (`ts/tkf.ts` TKF92JointPairHMM, `T_sub=T_ind=1`):
///  - M-emission `log_sub[i][j] = logπ_i + ln(exp(Q·ell)_ij)` (the ancestor equilibrium
///    times the substitution transition — the odds-emission convention's M block);
///  - `log_ins[i] = log_del[i] = logπ_i` (insert/delete emit the equilibrium).
/// `log_sub` is row-major `A×A` (single class ⇒ one block).
pub(crate) fn build_smide_emission_tables(space: SubSpace, ell: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mix = space.mix();
    let a = space.block_a();
    let (mut log_sub, mut log_ins, mut log_del) = if space.is_single_class() {
        let rev = reversible_exp_cached(space.q(), a, space.pi());
        let le = rev.log_exp_at(ell); // ln(max(exp(Q·ell), 0)), A×A
        let log_pi: Vec<f64> = space.pi().iter().map(|&p| if p > 0.0 { p.dln() } else { NEG_INF }).collect();
        let mut log_sub = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                let v = le[(i, j)];
                log_sub[i * a + j] = if log_pi[i] == NEG_INF || v == NEG_INF { NEG_INF } else { log_pi[i] + v };
            }
        }
        (log_sub, log_pi.clone(), log_pi)
    } else {
        // Mixture: block-packed `log_sub` (C blocks of A×A ⇒ len = aug·A, the `new_blocky` layout) with the
        // AUGMENTED ancestor eqm `ln(w_c·π^(c)_i)`; `log_ins = log_del =` the augmented `log_pi` (len aug).
        // The per-block exp + per-block π come from the space's [`PeelSpec`] — the SAME recipe
        // `build_felsenstein_params_spec` peels the TARGET with ⇒ byte-identical to the validated mixture
        // likelihood's blocks, and (★ B3 step 3) now expressive enough for a PROFILE mixture, whose block
        // `c` carries its OWN generator `Q_c` AND its OWN stationary `π^(c)`.  That per-class π is the piece
        // a `MixtureCfg` could not supply, and the reason this emission used to read one shared `pi`.
        let spec = space.peel_spec();
        let aug = spec.blocks.len() * a;
        let mut log_sub = vec![NEG_INF; aug * a];
        let mut log_ins = vec![NEG_INF; aug];
        for (bi, (blk, w)) in spec.blocks.iter().enumerate() {
            let le = spec.block_log_exp_flat(blk, a, ell); // a×a row-major
            let bpi = spec.block_pi(blk);
            for i in 0..a {
                let lpi = (w * bpi[i]).dln();
                log_ins[bi * a + i] = lpi;
                for j in 0..a {
                    let v = le[i * a + j];
                    log_sub[bi * a * a + i * a + j] = if lpi == NEG_INF || v == NEG_INF { NEG_INF } else { lpi + v };
                }
            }
        }
        (log_sub, log_ins.clone(), log_ins)
    };
    // Substitution-side tempering on emissions: logE → logE / T_sub (NEG_INF-safe) — EXACTLY `ts/tkf.ts`
    // TKF92JointPairHMM lines 1111-1124 (M-emission logMatch + the I/D emission logPi).  The align PROPOSAL
    // Forward DPs read these tempered tables under MC³; `mix.t_sub == 1` ⇒ byte-identical no-op.
    if mix.t_sub != 1.0 {
        // TS `ts/tkf.ts` line 1113 tempers emissions by DIVISION (`x / T_sub`), NOT multiply-by-reciprocal
        // (the joint transition at line 1095 multiplies by a precomputed `invT`; the asymmetry is load-bearing
        // for bit-identity — divide vs multiply-recip differ by a ULP).
        let t = mix.t_sub;
        for v in log_sub.iter_mut() { if *v != NEG_INF { *v /= t; } }
        for v in log_ins.iter_mut() { if *v != NEG_INF { *v /= t; } }
        for v in log_del.iter_mut() { if *v != NEG_INF { *v /= t; } }
    }
    (log_sub, log_ins, log_del)
}

// ★ B3 step 3 — `block_log_exp_at` (the SECOND, independent per-block log-transition builder, which knew
// only `Invariant`/`Scaled` and therefore could not express a per-class generator) is DELETED in favour of
// the one mechanism, `PeelSpec::block_log_exp_flat` — the same `block_rev` the TARGET peel uses.

/// Stochastic Forward traceback over a full SMIDE matrix — the Rust port of
/// `ts/smide.ts smideTraceback` (the walk `SmideForwardMatrix.traceback(rng)` runs at the
/// default `forwardMemoryBudget = Infinity`, i.e. the production CPU/WASM AlignNodes path).
/// Matrix-agnostic via a `get_log_f(i,j,state)` closure: production passes the PROBSPACE
/// matrix's `get_log_f` (matching TS's `smideProbspaceForwardFull` walk to the bit); a
/// log-space `SmideForwardMatrix::get_log_f` closure would sample the same path to ~1e-13.
/// Bit-parity rules reproduced EXACTLY: predecessor order `[M, I, D, S]`; `S` only at the
/// origin `(0,0)`; the feasibility filter drops candidates with `logF = −∞` or `logTrans =
/// −∞` (shifting indices); one `rng()` draw per step; selection `r <= acc` (INCLUSIVE),
/// first match wins, `acc` accumulated via `exp` in candidate order; `chosen` defaults to 0.
/// Returns `(path, logProb)`; an empty candidate set (no traceback path) ⇒ `logProb = −∞`.
pub(crate) fn smide_traceback<R: FnMut() -> f64, F: Fn(usize, usize, u8) -> f64>(
    get_log_f: F, lx: usize, ly: usize, log_trans: &[[f64; 5]; 5], rng: &mut R,
) -> (Vec<u8>, f64) {
    // (prev, di, dj) predecessors of a state, in the canonical order [M, I, D, S].
    let prev_states = |state: u8| -> [(u8, isize, isize); 4] {
        match state {
            s if s == STATE_M => [(STATE_M, -1, -1), (STATE_I, -1, -1), (STATE_D, -1, -1), (STATE_S, -1, -1)],
            s if s == STATE_I => [(STATE_M, 0, -1), (STATE_I, 0, -1), (STATE_D, 0, -1), (STATE_S, 0, -1)],
            s if s == STATE_D => [(STATE_M, -1, 0), (STATE_I, -1, 0), (STATE_D, -1, 0), (STATE_S, -1, 0)],
            s if s == STATE_E => [(STATE_M, 0, 0), (STATE_I, 0, 0), (STATE_D, 0, 0), (STATE_S, 0, 0)],
            _ => [(0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
        }
    };
    let mut path: Vec<u8> = vec![STATE_E];
    let mut i = lx as isize;
    let mut j = ly as isize;
    let mut k = STATE_E;
    let mut log_path_prob = 0.0f64;
    while k != STATE_S {
        // (prev, di, dj, logF, logTrans)
        let mut cand: Vec<(u8, isize, isize, f64, f64)> = Vec::with_capacity(4);
        for &(prev, di, dj) in prev_states(k).iter() {
            let ni = i + di;
            let nj = j + dj;
            if ni < 0 || nj < 0 {
                continue;
            }
            let log_f = if prev == STATE_S {
                if ni != 0 || nj != 0 {
                    continue;
                }
                0.0
            } else {
                get_log_f(ni as usize, nj as usize, prev)
            };
            let lt = log_trans[prev as usize][k as usize];
            if log_f > NEG_INF && lt > NEG_INF {
                cand.push((prev, di, dj, log_f, lt));
            }
        }
        if cand.is_empty() {
            // `path` is built back-to-front (push + reverse at the normal exit), so this early
            // exit must reverse too or it returns a DIFFERENT Vec than it did before that change.
            path.reverse();
            return (path, f64::NEG_INFINITY); // NoTracebackPathError ⇒ caller rejects
        }
        let log_probs: Vec<f64> = cand.iter().map(|c| c.3 + c.4).collect();
        let log_sum = log_sum_exp(&log_probs);
        let r = rng();
        let mut acc = 0.0f64;
        let mut chosen = 0usize;
        for (idx, &lp) in log_probs.iter().enumerate() {
            acc += (lp - log_sum).dexp();
            if r <= acc {
                chosen = idx;
                break;
            }
        }
        log_path_prob += log_probs[chosen] - log_sum;
        i += cand[chosen].1;
        j += cand[chosen].2;
        k = cand[chosen].0;
        // push + one `reverse` below (was `insert(0, …)`, O(n) per step ⇒ O(n²) overall)
        path.push(k);
    }
    path.reverse();
    (path, log_path_prob)
}

/// Port of `ts/mcmc.ts AlignNodes` (the forward sampler; CPU/WASM full-matrix tier): given
/// the ancestor sub-history `hm` rooted at `m` and the pendant sub-history `hx` rooted at
/// `x`, a new branch length `ell`, and the model, build the m-side + x-side emission profiles
/// (gap-B `log_history_root_pswm`), the TKF92 joint transition + emission tables at `ell`, run
/// the SMIDE Forward (FULL envelope) and stochastically traceback a new m–x state path.
/// Returns `(state_path, logProb = sampler density, logFwdMarginal = Forward total)`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
/// §X1 banded envelope: `Some(CoordEnvelope)` when `band_width` is finite (the AlignmentBandedEnvelope
/// centered on the `guide_pairs` m→x alignment), `None` at `Infinity` (⇒ the FULL forward, byte-identical
/// to the pre-§X1 engine).  Mirrors `ts/history.ts MakeEnvelope`'s `K !== Infinity` branch.  The guide
/// pairs are `[mPos, xPos]` with m on the x-axis (Lx = seqm.len) and x on the y-axis (Ly = seqx.len), so
/// `pair_xs = m-positions`, `pair_ys = x-positions` (the axis-orientation landmine).
pub(crate) fn band_env(seqm_len: usize, seqx_len: usize, guide_pairs: Option<&[[usize; 2]]>, band_width: f64, pins: Option<&[[usize; 2]]>, box_coords: Option<[usize; 4]>) -> Option<Box<dyn Envelope>> {
    // §X3 local envelope (the F2.10 --local-envelope 2-anchor box): a LocalAlignmentEnvelope — an INNER
    // AlignmentBandedEnvelope on the sub-box `[x1,x2) × [y1,y2)` + an OUTER StatePathEnvelope over the
    // guide's most-probable state path (ts/history.ts MakeEnvelope's `[c1,c2]` branch → ts/envelope.ts
    // LocalAlignmentEnvelope).  Built EVEN at band_width=Infinity (the default --local-envelope combo: the
    // inner band is then free, confinement is the OUTER MPSP), so this arm PRECEDES the `Infinity ⇒ None`
    // guard.  Box axis = `[x1 = m-cell, y1 = x-cell, x2, y2]` (the §X1 axis orientation, +1-bridged by the
    // caller's per-frame resolution).
    if let Some([x1, y1, x2, y2]) = box_coords {
        let guide = guide_pairs.expect("local-envelope realign forward requires a guide pair (band center)");
        let pair_xs: Vec<u32> = guide.iter().map(|p| p[0] as u32).collect();
        let pair_ys: Vec<u32> = guide.iter().map(|p| p[1] as u32).collect();
        // Inner band on the SUB-dims `(x2−x1, y2−y1)` with the SAME full guide pairs (ts/envelope.ts:223).
        // Infinity ⇒ u32::MAX ⇒ a full inner band (begin=0, end=sub+1), matching TS ceil(−∞)/floor(+∞)→clamp.
        // `saturating_sub` keeps a degenerate box (x1≥x2 / y1≥y2) panic-free — its inner band is then never
        // queried (LocalAlignmentEnvelope.visits delegates everything to the MPSP), exactly as TS.
        let bw_u32 = if band_width.is_finite() { band_width.round() as u32 } else { u32::MAX };
        let inner = make_alignment_banded_envelope(
            x2.saturating_sub(x1) as u32, y2.saturating_sub(y1) as u32, 5, STATE_D, &pair_xs, &pair_ys, bw_u32,
        );
        // Outer MPSP state-path envelope over the FULL (seqm_len, seqx_len) guide (ts/envelope.ts:224).  The
        // SMIDE per-state masks: M = index 1, I = index 2, D = index 3 (ts/smide.ts state ids).
        let sp = most_probable_state_path(guide, seqm_len, seqx_len);
        let outer = StatePathEnvelope::new(
            seqm_len as u32, seqx_len as u32, 5, &sp,
            &[false, true, false, false, false],
            &[false, false, true, false, false],
            &[false, false, false, true, false],
        );
        return Some(Box::new(LocalAlignmentEnvelope::new(
            seqm_len as u32, seqx_len as u32, 5,
            x1 as u32, y1 as u32, x2 as u32, y2 as u32, inner, outer,
        )));
    }
    // §X2 minimal-pins (the F2.10 minimalRealignEnvelope): when present they REPLACE the band — and confine
    // EVEN at band_width=Infinity (the default F2.10 combo).  make_minimal_realign_band falls back to the
    // §X1 banded/full envelope when the pin set is empty/invalid ⇒ byte-identical.
    if let Some(p) = pins {
        if !p.is_empty() {
            let guide_u32: Option<Vec<[u32; 2]>> =
                guide_pairs.map(|g| g.iter().map(|q| [q[0] as u32, q[1] as u32]).collect());
            let pins_u32: Vec<[u32; 2]> = p.iter().map(|q| [q[0] as u32, q[1] as u32]).collect();
            return make_minimal_realign_band(
                seqm_len as u32, seqx_len as u32, 5, STATE_D, guide_u32.as_deref(), band_width, &pins_u32,
            ).map(|c| Box::new(c) as Box<dyn Envelope>);
        }
    }
    // §X1 banded (finite) / full (Infinity ⇒ None).
    if !band_width.is_finite() {
        return None;
    }
    let guide = guide_pairs.expect("banded realign forward requires a guide pair (band center)");
    let pair_xs: Vec<u32> = guide.iter().map(|p| p[0] as u32).collect();
    let pair_ys: Vec<u32> = guide.iter().map(|p| p[1] as u32).collect();
    Some(Box::new(make_alignment_banded_envelope(
        seqm_len as u32, seqx_len as u32, 5, STATE_D, &pair_xs, &pair_ys, band_width.round() as u32,
    )))
}

/// Build the SMIDE probspace Forward matrix, banded when `band_env` is `Some` (§X1) else full.  One place
/// so the `_enveloped` vs full dispatch (and the arg order) can't drift between the sampler and the
/// reverse-density scorer.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::ptr_arg)]
pub(crate) fn build_fwd_matrix(
    log_trans: &[[f64; 5]; 5], log_sub: &[f64], log_ins: &[f64], log_del: &[f64],
    seqm: &Vec<Vec<f64>>, seqx: &Vec<Vec<f64>>, aug: usize, a: usize, env: Option<&dyn Envelope>,
) -> ProbspaceForwardMatrix {
    match env {
        Some(e) => build_probspace_forward_matrix_enveloped(log_trans, log_sub, log_ins, log_del, seqm, seqx, aug, a, e),
        None => build_probspace_forward_matrix(log_trans, log_sub, log_ins, log_del, seqm, seqx, aug, a),
    }
}

/// §X1 reverse-path membership guard (port of `ts/mcmc.ts logAlignNodesProb` L704-714): when a confining
/// band is active, a matched-reverse path `phi_mx` that EXITS the band must score density 0 (`−∞`) or
/// detailed balance breaks.  Walk the path advancing (gx,gy) per state (M⇒both, I⇒gy, D⇒gx; S/E skip) and
/// check `env.visits` AFTER each increment.  Returns `true` iff every visited cell is in-band.  No-op (true)
/// when `env` is `None` (`band_width = Infinity`) — which is why the full-envelope engine needs no guard.
pub(crate) fn reverse_path_in_band(env: Option<&dyn Envelope>, phi_mx: &[u8]) -> bool {
    let e = match env {
        Some(e) => e,
        None => return true,
    };
    let (mut gx, mut gy): (u32, u32) = (0, 0);
    for &st in phi_mx {
        match st {
            ST_M => { gx += 1; gy += 1; }
            ST_I => { gy += 1; }
            ST_D => { gx += 1; }
            _ => continue, // S / E carry no cell
        }
        if !e.visits(gx, gy, st) {
            return false;
        }
    }
    true
}

/// ★★ THE REALIGN FORWARD'S MEMORY BUDGET — RUN-SCOPED, because that is the REFERENCE'S OWN SHAPE.
///
/// `ts/mcmc-runner.ts` sets `setForwardMemoryBudget(config.forwardMemoryBudget ?? Infinity)` once per
/// run and restores it in a `finally`; `ts/wasm/smide-wasm.ts` holds it as a module-level value that
/// `makeSmideForward` reads.  ⇒ threading it as a 15th parameter through `align_nodes` and its
/// fourteen call sites would be a DIFFERENT design from the one being ported, and churn besides.
///
/// ⚠ It is a MODE SWITCH, which is the hazardous class `global_state.rs` enumerates — so it is
/// declared there, and it has an RAII guard (the thing I11 measured only ONE of sixteen globals had).
///
/// ⛔ `∞` (the default) materialises the full forward matrix and is BYTE-IDENTICAL to the
/// pre-budget engine; a FINITE value selects a genuinely different forward OBJECT, because the
/// reference's `LinearSpaceBackedForward` throws on any interior (M/I/D) read.
thread_local! {
    static FORWARD_MEMORY_BUDGET: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::INFINITY) };
}

/// Read the run's budget.  `∞` ⇒ the full-matrix path.
pub(crate) fn forward_memory_budget() -> f64 { FORWARD_MEMORY_BUDGET.with(|c| c.get()) }

/// RAII: set the budget for a region and RESTORE the previous value on drop — the reference's
/// `try { set } finally { restore }`, which a bare setter would not reproduce if a move panicked.
pub(crate) struct ForwardMemoryBudgetGuard(f64);
impl ForwardMemoryBudgetGuard {
    pub(crate) fn new(b: f64) -> Self {
        let prev = FORWARD_MEMORY_BUDGET.with(|c| c.replace(b));
        ForwardMemoryBudgetGuard(prev)
    }
}
impl Drop for ForwardMemoryBudgetGuard {
    fn drop(&mut self) { FORWARD_MEMORY_BUDGET.with(|c| c.set(self.0)); }
}

pub(crate) fn align_nodes<R: FnMut() -> f64>(
    hm: &History, m: Node, hx: &History, x: Node, ell: f64,
    // ★ B3 step 3 — the PROPOSAL peel space (generator + its table + its mixture/profile), not a loose
    // `(q, pi, mix, table)`: the realign emission must be able to express a PROFILE mixture's per-class
    // `(Q_c, π^(c))`, which a `MixtureCfg` cannot.
    space: SubSpace,
    lambda: f64, mu: f64, r_frag: f64,
    // The reattach usePeel fast path: m's precomputed edge-peel `seqm` (SINGLE-CLASS only).  `Some`
    // ⇒ use it instead of the exact `log_history_root_pswm(hm, m)` — bit-identical to TS
    // `AlignNodes(...,edgePeel,u)`.  `None` ⇒ the exact peel (every non-reattach caller ⇒ byte-identical).
    seqm_override: Option<&[Vec<f64>]>,
    // §X1: the band center (m→x guide alignment, `[mPos,xPos]`) + `band_width` (Infinity ⇒ full envelope ⇒
    // byte-identical to pre-§X1).  `guide_pairs` must be `Some` whenever `band_width` is finite.
    guide_pairs: Option<&[[usize; 2]]>,
    band_width: f64,
    // §X2: the F2.10 minimal-realign pin cells (`[mPos,xPos]`, already per-frame-resolved); `Some(non-empty)`
    // ⇒ the minimal-pins envelope (confines even at band_width=Infinity).  `None`/empty ⇒ §X1 banded/full.
    pins: Option<&[[usize; 2]]>,
    // §X3: the F2.10 local-envelope 2-anchor box `[x1,y1,x2,y2]` (already per-frame-resolved + 1-bridged);
    // `Some` ⇒ a LocalAlignmentEnvelope (confines even at band_width=Infinity).  `None` ⇒ §X2/§X1.
    box_coords: Option<[usize; 4]>,
    rng: &mut R,
) -> (Vec<u8>, f64, f64) {
    let (a, aug, mix) = (space.block_a(), space.aug(), space.mix());
    // Under a mixture the profiles + emission tables are over the C·A AUGMENTED alphabet, run through the
    // block-diagonal `new_blocky` Forward (block_size=A); single-class ⇒ aug=A ⇒ `new_blocky` == `new`
    // (single block) ⇒ byte-identical to the pre-mixture align path.
    let seqm = match seqm_override {
        Some(s) => s.to_vec(),
        None => log_history_root_pswm(hm, m, space), // Lm × aug
    };
    let seqx = log_history_root_pswm(hx, x, space); // Lx × aug
    let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, ell, mix.t_indel);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(space, ell);
    let lm = seqm.len();
    let lxx = seqx.len();
    // PROBSPACE Forward (rescaled, no per-cell logSumExp) — the production TS default
    // (`smideProbspaceForwardFull`).  The traceback walks it via `get_log_f`, so the sampled
    // path AND its conditional density are bit-identical to TS (was the log-space `new_blocky`,
    // ~1.8e-15 off).  FULL envelope (no `env` needed).  bs=A (single) / bs=A per class (mix).
    let env = band_env(lm, lxx, guide_pairs, band_width, pins, box_coords);
    // ★ THE BUDGET SELECTS A DIFFERENT FORWARD OBJECT, not a different traceback.  ✔ MEASURED on the
    //   reference: at a finite budget `makeSmideForward` returns a `LinearSpaceBackedForward` whose
    //   `getLogF` THROWS on any interior (M/I/D) cell — so the full matrix is never built, and the
    //   two things this function needs (the forward likelihood and a sampled path) come from the
    //   linear-space pair instead.  ⚠ The reverse density is unaffected: `logAlignNodesProb` passes
    //   `scalarOnly: true` and reads ONLY `getLogF(Lx, Ly, E)`, the normaliser.
    // ⛔ ORDER IS NOT AN RNG QUESTION: the likelihood pass is deterministic, so computing it before
    //   or after the traceback cannot move the stream.  It is computed FIRST here to mirror the
    //   reference's `getLogForward()`-then-`traceback()` call order in `AlignNodes`.
    let budget = forward_memory_budget();
    if budget.is_finite() {
        let full;
        let env_ref: &dyn Envelope = match env.as_deref() {
            Some(e) => e,
            None => { full = crate::kernels::envelope::FullEnvelope::new(lm as u32, lxx as u32, 5); &full }
        };
        let log_fwd = crate::kernels::smide::smide_forward_likelihood_linear_space(
            // `internal: false` ⇒ `log_forward + log_del_total + log_ins_total`, which IS what
            // `SmideForwardMatrix::get_log_forward()` returns — the quantity this function must hand back.
            &log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, env_ref, aug, false);
        let (path, log_prob) = crate::kernels::smide::smide_forward_traceback_linear_space(
            &log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, env_ref, aug, budget, rng);
        return (path, log_prob, log_fwd);
    }
    let matrix = build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, aug, a, env.as_deref());
    let (path, log_prob) = smide_traceback(|i, j, s| matrix.get_log_f(i, j, s), lm, lxx, &log_trans, rng);
    let log_fwd = matrix.get_log_forward();
    (path, log_prob, log_fwd)
}

/// `logPathTransProb` — Σ over path transitions `logT[path[i]][path[i+1]]`, `−∞` if any is
/// `−∞` (early return).  Port of `ts/hmm.ts logPathTransProb`.
pub(crate) fn log_path_trans_prob(log_trans: &[[f64; 5]; 5], path: &[u8]) -> f64 {
    let mut s = 0.0f64;
    for w in path.windows(2) {
        let t = log_trans[w[0] as usize][w[1] as usize];
        if t == NEG_INF {
            return NEG_INF;
        }
        s += t;
    }
    s
}

/// `safeLogSub(a,b)` — `a − b`, but `−∞` when BOTH are `−∞` (avoids `(−∞)−(−∞)=NaN`);
/// a genuine NaN still surfaces.  Port of `ts/mathutil.ts safeLogSub`.
pub(crate) fn safe_log_sub(a: f64, b: f64) -> f64 {
    if a == NEG_INF && b == NEG_INF {
        NEG_INF
    } else {
        a - b
    }
}

/// Port of `ts/mcmc.ts logAlignNodesProb` (the reverse-density scorer for `align_nodes`; the
/// FULL-envelope path ⇒ no membership guard).  Rebuilds the SAME profiles + emission tables +
/// SMIDE Forward as `align_nodes` (the DB firewall: proposal density == sampler density to the
/// last bit), then scores a GIVEN path `phi_mx` as `safeLogSub(logTransProb + logOddsEmit,
/// internalLogForward)`, where `internalLogForward = getLogF(Lm,Lx,E)` (the odds-convention
/// internal cell, NOT `getLogForward`) and `logOddsEmit` is the profile-level odds
/// decomposition per M state (`logSumExp_k(xOdds[ix][k]+seqx[iy][k]) − logExD[ix] − logEyI[iy]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn log_align_nodes_prob(
    hm: &History, m: Node, hx: &History, x: Node, ell: f64, phi_mx: &[u8],
    // ★ B3 step 3 — the SAME `SubSpace` the `align_nodes` sampler is given (the DB firewall: the reverse
    // density's per-M emission must equal the sampler's to the bit, so they must read ONE space).
    space: SubSpace,
    lambda: f64, mu: f64, r_frag: f64,
    // The reattach usePeel fast path (reverse direction): m's precomputed edge-peel `seqm`
    // (SINGLE-CLASS only); `Some` ⇒ use it instead of the exact peel (bit-identical to TS
    // `logAlignNodesProb(...,edgePeel,u)`); `None` ⇒ exact peel (byte-identical).
    seqm_override: Option<&[Vec<f64>]>,
    // §X1: SAME band center + band_width as the `align_nodes` sampler (the DB firewall) — Infinity ⇒ full.
    guide_pairs: Option<&[[usize; 2]]>,
    band_width: f64,
    // §X2: SAME per-frame-resolved minimal-pins as the sampler (the DB firewall).
    pins: Option<&[[usize; 2]]>,
    // §X3: SAME per-frame-resolved local-envelope box as the sampler (the DB firewall).
    box_coords: Option<[usize; 4]>,
) -> f64 {
    let (a, aug, mix) = (space.block_a(), space.aug(), space.mix());
    // Aug alphabet + block size (single-class ⇒ aug=A, bs=A ⇒ the dense path).  The x_odds decomposition
    // below is the BLOCK-CONFINED form of `SmideForwardMatrix::new_blocky` (smide.rs) — the DB firewall:
    // this reverse-density scorer's per-M emission must equal the sampler's to the bit.
    let bs = a;
    let seqm = match seqm_override {
        Some(s) => s.to_vec(),
        None => log_history_root_pswm(hm, m, space),
    };
    let seqx = log_history_root_pswm(hx, x, space);
    let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, ell, mix.t_indel);
    let (log_sub, log_ins, log_del) = build_smide_emission_tables(space, ell);
    let lm = seqm.len();
    let lxx = seqx.len();
    let env = band_env(lm, lxx, guide_pairs, band_width, pins, box_coords);
    // §X1 reverse membership guard (ts/mcmc.ts logAlignNodesProb L704-714): a matched-reverse path that
    // EXITS a confining band scores density 0 (`−∞`) or DB breaks.  No-op at Infinity (env None).  Also
    // fires for the §X3 local envelope (a path exiting the MPSP outer / banded inner).
    if !reverse_path_in_band(env.as_deref(), phi_mx) {
        return NEG_INF;
    }
    // PROBSPACE internal Forward (`get_log_f(Lm,Lx,E)` = log_forward_internal) — matches TS's
    // probspace `getLogF(Lm,Lx,E)` bit-for-bit, keeping this reverse-density scorer == the
    // `align_nodes` sampler (the DB firewall) now that BOTH read the probspace matrix.
    let matrix = build_fwd_matrix(&log_trans, &log_sub, &log_ins, &log_del, &seqm, &seqx, aug, bs, env.as_deref());
    let internal_log_fwd = matrix.get_log_f(lm, lxx, STATE_E);

    let log_trans_prob = log_path_trans_prob(&log_trans, phi_mx);
    // xOdds[i][j] = log Σ_{κ in j's block} (seqm[i][anc_off+κ] + log_sub[block-packed κ→j]); logExD[i] =
    // logSumExp over aug of (seqm[i][k]+log_del[k]); logEyI[j] = logSumExp over aug of (seqx[j][k]+log_ins[k]).
    // Block-confined (matches new_blocky exactly); at bs==aug this reduces to the dense single-class sum.
    let mut x_odds = vec![vec![NEG_INF; aug]; lm];
    let mut log_exd = vec![0.0f64; lm];
    let mut tmp = vec![0.0f64; aug];
    let mut row = vec![NEG_INF; bs];
    for i in 0..lm {
        for j in 0..aug {
            let c = j / bs;
            let bbase = c * bs * bs + (j - c * bs);
            let anc_off = c * bs;
            for kk in 0..bs {
                row[kk] = seqm[i][anc_off + kk] + log_sub[bbase + kk * bs];
            }
            x_odds[i][j] = log_sum_exp(&row);
        }
        for k in 0..aug {
            tmp[k] = seqm[i][k] + log_del[k];
        }
        log_exd[i] = log_sum_exp(&tmp);
    }
    let mut log_eyi = vec![0.0f64; lxx];
    for (j, le) in log_eyi.iter_mut().enumerate() {
        for k in 0..aug {
            tmp[k] = seqx[j][k] + log_ins[k];
        }
        *le = log_sum_exp(&tmp);
    }
    let mut log_odds_emit = 0.0f64;
    let (mut ix, mut iy) = (0usize, 0usize);
    for &st in phi_mx {
        if st == STATE_M {
            for k in 0..aug {
                tmp[k] = x_odds[ix][k] + seqx[iy][k];
            }
            log_odds_emit += log_sum_exp(&tmp) - log_exd[ix] - log_eyi[iy];
            ix += 1;
            iy += 1;
        } else if st == STATE_I {
            iy += 1;
        } else if st == STATE_D {
            ix += 1;
        }
    }
    safe_log_sub(log_trans_prob + log_odds_emit, internal_log_fwd)
}

// ---------------------------------------------------------------------------
// SamplePaths — the peel-time path sampler (ts/mcmc.ts SamplePaths / hmm.ts
// AlignTraceback / GapTraceback): re-sample the I/D interleaving of each branch's
// FIXED pairwise alignment (the match columns are fixed).  Its OWN rng convention.
// ---------------------------------------------------------------------------

/// Orient the canonical `(lo,hi)` pairwise pairs to `(ancestor → descendant)` for the
/// branch — the same transpose+re-sort `build_msa` inlines (ts PairwiseAlignment.get(anc,desc)).
pub(crate) fn oriented_pairs(h: &(impl HistoryRead + ?Sized), bk: BranchKey, anc_node: Node) -> Vec<[usize; 2]> {
    let (lo, _hi) = parse_branch(bk);
    let canon: &[[usize; 2]] = h.pairwise(bk).unwrap_or(&[]);
    if anc_node == lo {
        canon.to_vec()
    } else {
        let mut t: Vec<[usize; 2]> = canon.iter().map(|p| [p[1], p[0]]).collect();
        t.sort_unstable_by_key(|p| p[0]);
        t
    }
}

/// Backward-sample the I/D interleaving of ONE gap block — port of `ts/hmm.ts GapTraceback`
/// + `initGapTracebackState`.  `x_st`/`i_st`/`d_st` are SMIDE state indices; `i` deletes, `j`
/// inserts remain; `current` starts at `y_st`.  ONE `rng()` draw per while-iteration (even on
/// the deterministic `i==0`/`j==0` legs); STRICT `rng() < pDelete ? D : I`.  The transition
/// factor is the exp-THEN-ln round-trip `ln(exp(logT[·][current]))` the TS uses (bit-parity).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gap_traceback<R: FnMut() -> f64>(
    rng: &mut R, logt: &[[f64; 5]; 5], x_st: u8, i_st: u8, d_st: u8, mut i: usize, mut j: usize,
) -> Vec<u8> {
    let mut current = x_st; // y_st == x_st (== M) for every AlignTraceback gap block
    let mut path: Vec<u8> = Vec::new();
    while !(i == 0 && j == 0) {
        let p_delete = if i == 0 {
            0.0
        } else if j == 0 {
            1.0
        } else {
            // Fall back to the log matrix when the linear transition underflowed (issue #48 / PR #61):
            // ln(exp(logT)) round-trips a normal value but gives −∞ if exp(logT) underflowed to 0.
            let ln_or_logt = |st: usize| -> f64 {
                let lin = logt[st][current as usize].dexp();
                if lin > 0.0 { lin.dln() } else { logt[st][current as usize] }
            };
            let lqd = log_gap_prob(logt, x_st as usize, d_st as usize, i_st as usize, d_st as usize, i - 1, j)
                + ln_or_logt(d_st as usize);
            let lqi = log_gap_prob(logt, x_st as usize, i_st as usize, i_st as usize, d_st as usize, i, j - 1)
                + ln_or_logt(i_st as usize);
            (lqd - log_sum_exp(&[lqd, lqi])).dexp()
        };
        let prev = if rng() < p_delete { d_st } else { i_st };
        if prev == d_st {
            i -= 1;
        } else {
            j -= 1;
        }
        current = prev;
        // push + one `reverse` below (was `insert(0, …)`, O(n) per step ⇒ O(n²) overall)
        path.push(prev);
    }
    path.reverse();
    path
}

/// Port of `ts/hmm.ts AlignTraceback`: walk the stored (oriented) pairs, sampling each gap
/// block's I/D interleaving via `gap_traceback` and pushing an M per matched pair, then the
/// trailing gap block + E.  `S M … E`.
pub(crate) fn align_traceback<R: FnMut() -> f64>(
    rng: &mut R, logt: &[[f64; 5]; 5], len_x: usize, len_y: usize, pairs: &[[usize; 2]],
) -> Vec<u8> {
    let mut path: Vec<u8> = vec![ST_S];
    let mut prev_x: isize = -1;
    let mut prev_y: isize = -1;
    for &[x, y] in pairs {
        let gap_x = (x as isize - (prev_x + 1)) as usize;
        let gap_y = (y as isize - (prev_y + 1)) as usize;
        path.extend(gap_traceback(rng, logt, ST_M, ST_I, ST_D, gap_x, gap_y));
        path.push(ST_M);
        prev_x = x as isize;
        prev_y = y as isize;
    }
    let fgx = (len_x as isize - (prev_x + 1)) as usize;
    let fgy = (len_y as isize - (prev_y + 1)) as usize;
    path.extend(gap_traceback(rng, logt, ST_M, ST_I, ST_D, fgx, fgy));
    path.push(ST_E);
    path
}

/// Port of `ts/mcmc.ts SamplePaths`: for each branch in `subtree` (iterated in the given
/// order — CANONICAL sorted for rng-stream parity), orient (anc,desc), sample a state path
/// on the branch's FIXED alignment, and accumulate the density `safeLogSub(logPathTransProb,
/// logPairAlignGapProb)`.  Returns `[(branchKey, path)]` + the total log-density.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_paths<R: FnMut() -> f64>(
    rng: &mut R, subtree: &[BranchKey], root: Node, h: &History, lambda: f64, mu: f64, r_frag: f64,
    temp_indel: f64, // C2a: per-transition indel tempering (1.0 ⇒ untempered); no mix here ⇒ explicit param
) -> (Vec<(BranchKey, Vec<u8>)>, f64) {
    let dir = directed_topology(&h.tree, root);
    let mut paths = Vec::with_capacity(subtree.len());
    let mut log_prob = 0.0f64;
    for &bk in subtree {
        let (lo, hi) = parse_branch(bk);
        let anc_node = anc(lo, hi, &dir);
        let desc_node = desc(lo, hi, &dir);
        let ell = *h.branch_length.get(&bk).unwrap_or(&0.0);
        let logt = tkf92_joint_log_transition(lambda, mu, r_frag, ell, temp_indel);
        let pairs = oriented_pairs(h, bk, anc_node);
        let len_anc = *h.seq_len.get(&anc_node).unwrap_or(&0);
        let len_desc = *h.seq_len.get(&desc_node).unwrap_or(&0);
        let path = align_traceback(rng, &logt, len_anc, len_desc, &pairs);
        let density = safe_log_sub(
            log_path_trans_prob(&logt, &path),
            log_pair_align_gap_prob(&logt, &pairs, len_anc, len_desc),
        );
        paths.push((bk, path));
        log_prob += density;
    }
    (paths, log_prob)
}

/// Port of `ts/mcmc.ts logSampledPathsProb`: the reverse density of a given path set (no rng).
pub(crate) fn log_sampled_paths_prob(
    subtree: &[BranchKey], root: Node, h: &(impl HistoryRead + ?Sized), paths: &[(BranchKey, Vec<u8>)],
    lambda: f64, mu: f64, r_frag: f64,
    temp_indel: f64, // C2a: per-transition indel tempering (1.0 ⇒ untempered)
) -> f64 {
    let dir = directed_topology(&h.edges(), root);
    // Index the paths by branch ONCE (O(|paths|)) — the old `paths.iter().find` per subtree branch
    // was O(|subtree|²) (asymptotic regression vs TS's `statePaths.get` Map O(1); §18 fix 5).
    let path_map: FxHashMap<BranchKey, &Vec<u8>> = paths.iter().map(|(b, p)| (*b, p)).collect();
    let mut log_prob = 0.0f64;
    for &bk in subtree {
        let (lo, hi) = parse_branch(bk);
        let anc_node = anc(lo, hi, &dir);
        let desc_node = desc(lo, hi, &dir);
        let ell = h.branch_length(bk);
        let logt = tkf92_joint_log_transition(lambda, mu, r_frag, ell, temp_indel);
        // A missing branch path is a malformed-input invariant violation (TS `logSampledPathsProb`
        // hits `statePaths.get(...)!` and throws → runner catches → reject).  Return NaN gracefully
        // (propagates to the move's logHR ⇒ error-reject; NO wasm abort) rather than panicking.
        let path = match path_map.get(&bk) {
            Some(p) => *p,
            None => return f64::NAN,
        };
        let pairs = oriented_pairs(h, bk, anc_node);
        let len_anc = h.seq_len(anc_node);
        let len_desc = h.seq_len(desc_node);
        log_prob += safe_log_sub(
            log_path_trans_prob(&logt, path),
            log_pair_align_gap_prob(&logt, &pairs, len_anc, len_desc),
        );
    }
    log_prob
}

/// The tree's branch keys in CANONICAL sorted order (ascending u64 = (lo,hi) lexicographic =
/// TS `[...tree].sort((a,b)=>a-b)`), the rng-stream-stable subtree iteration order.
/// How a realign move CHOOSES which branch to work on.
///
/// ⛔⛔ **WHY THIS IS DB-SAFE WITH NO HASTINGS TERM, and the argument is the whole design.**  A
/// non-uniform selection density normally enters the acceptance ratio: the forward picks branch `b`
/// with probability `q(b | H)` and the reverse with `q(b | H')`, and the move owes `log q(b|H') −
/// log q(b|H)`.  ✔ MEASURED: **no realign move assigns `history.branch_length`** — `align/moves.rs`
/// reads it only for the length cap, and `grep` finds no write anywhere under `align/`.  The weight
/// below is a function of the branch lengths ALONE, so `q(b|H') == q(b|H)` exactly and the term
/// cancels to the bit.  ⇒ this is the support-restriction lemma's sibling: an ARBITRARY weighting
/// over an invariant quantity changes mixing, never the stationary law.
///
/// ⚠ **THAT PROPERTY IS LOAD-BEARING AND NARROW.**  Weighting by anything a realign DOES change —
/// the alignment, a column count, a sequence length — would need the Hastings term, and the
/// cancellation argument above would silently stop applying.  A future weight must be a function of
/// branch lengths and topology only.
///
/// ⚠ **AND IT IS OFF BY DEFAULT.**  `Uniform` reproduces the previous behaviour BIT-IDENTICALLY
/// (same single rng draw, same index arithmetic), so a default chain is byte-neutral by
/// construction rather than by measurement.  This estate's rule is that a move-proposal change is
/// judged on **ESS/sec or RFdist/sec, never moves/sec**
/// ([[minimal-envelope-topology-mixing-loss]]), and that measurement has NOT been taken — so the
/// non-uniform modes are opt-in until it has.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum BranchPick {
    /// Uniform over the canonical-sorted branch list — the historical behaviour, and the
    /// reference's (*"Sample a random branch uniformly from the tree"*, `ts/mcmc.ts SampleSubtree`).
    #[default]
    Uniform,
    /// `w(b) ∝ exp(−μ·t_b)`.
    ///
    /// ⚠ **THIS DECREASES WITH BRANCH LENGTH**, i.e. it proposes realignment LESS often on long
    /// branches.  Recorded plainly because it is the opposite of the usual intuition: `exp(−μt)` is
    /// the TKF92 survival probability of a residue across the branch, so this up-weights the
    /// branches whose alignment is most nearly determined.  It is implemented because it was asked
    /// for by name; [`BranchPick::IndelOpportunity`] is its complement.
    SurvivalWeighted,
    /// `w(b) ∝ 1 − exp(−μ·t_b)` — the per-residue DELETION probability, which RISES with branch
    /// length and is the natural measure of how much alignment uncertainty a branch carries.  A
    /// branch at `t → 0` has a near-deterministic alignment, so a Gibbs realign there returns what
    /// it was given; this spends the draws where there is something to resample.
    IndelOpportunity,
}

impl BranchPick {
    /// Parse the wire spelling.  ⛔ An UNKNOWN value is a hard error, never a silent fall-back to
    /// uniform: a typo'd mode that quietly ran the default is the silent-no-op class this estate
    /// keeps paying for (`--gpu` ran as a complete no-op for months on exactly that shape).
    pub fn from_wire(s: &str) -> Result<Self, String> {
        match s {
            "" | "uniform" => Ok(BranchPick::Uniform),
            "survival" => Ok(BranchPick::SurvivalWeighted),
            "opportunity" => Ok(BranchPick::IndelOpportunity),
            other => Err(format!(
                "unknown realign branch-pick mode '{other}' — expected uniform, survival or opportunity"
            )),
        }
    }
}

/// The per-branch weights for `pick`, or `None` for the uniform case (so the caller keeps the exact
/// historical draw).  ⛔ Returns `None` ALSO when every weight underflows to zero — a weight vector
/// that sums to 0 would make the pick undefined, and falling back to uniform is the only choice
/// that neither panics nor silently freezes the move.
pub(crate) fn branch_pick_weights(
    pick: BranchPick, branches: &[BranchKey], h: &History, mu: f64,
) -> Option<Vec<f64>> {
    if pick == BranchPick::Uniform {
        return None;
    }
    let w: Vec<f64> = branches
        .iter()
        .map(|bk| {
            let t = h.branch_length.get(bk).copied().unwrap_or(0.0).max(0.0);
            // ⚠ `dexp`/`dexp_m1` are the det-math seam, not bare `f64::exp` — a bare call is
            // clippy-banned here because native⇔wasm bit-identity depends on one libm.
            match pick {
                BranchPick::Uniform => 1.0,
                BranchPick::SurvivalWeighted => crate::numerics::detm::DetMath::dexp(-mu * t),
                // ⚠ `-expm1(-x)`, not `1 - exp(-x)`: at small `μt` the latter cancels to zero and
                // the shortest branches would all get weight 0 rather than weight ~μt.
                BranchPick::IndelOpportunity => -crate::numerics::detm::DetMath::dexp_m1(-mu * t),
            }
        })
        .collect();
    let total: f64 = w.iter().sum();
    if !(total > 0.0) || !total.is_finite() {
        return None;
    }
    Some(w)
}

/// Draw an index from `weights` with ONE rng draw — the same single draw the uniform pick uses, so
/// the rng stream advances identically whichever mode is active.
pub(crate) fn pick_weighted_index(u: f64, weights: &[f64]) -> usize {
    let total: f64 = weights.iter().sum();
    let mut acc = 0.0;
    let target = u * total;
    for (i, w) in weights.iter().enumerate() {
        acc += *w;
        if target < acc {
            return i;
        }
    }
    weights.len() - 1 // float round-off at the top end
}

pub(crate) fn canonical_sorted_branches(h: &History) -> Vec<BranchKey> {
    let mut bks: Vec<BranchKey> = h.tree.iter().copied().collect();
    bks.sort_unstable();
    bks
}

/// Re-orient a SMIDE state path between CANONICAL (lo→hi) storage and the anc→desc orientation a given
/// `anc_node` implies — the engine analogue of TS `BranchPaths.get/set` (transpose when `anc_node != lo`,
/// i.e. the ancestor is `hi`).  `transpose_smide_state_path` is its own inverse, so one fn serves both
/// directions (canonical→anc-desc AND anc-desc→canonical).  `(lo,hi)` = `parse_branch(bk)`, `lo < hi`.
pub(crate) fn orient_psi_path(path: &[u8], lo: Node, anc_node: Node) -> Vec<u8> {
    if anc_node == lo {
        path.to_vec()
    } else {
        transpose_smide_state_path(path)
    }
}

/// Port of TS `ts/indel-ordering.ts sameBranchAlignment`: true iff branch `(lo,hi)` has the SAME endpoint
/// sequence lengths AND the SAME canonical (lo→hi) pairwise alignment in both histories — i.e. its ordering
/// ψ can be carried unchanged.  (The alignBranch MixDom arm used the shortcut `old == &new_pairs`, valid only
/// because a single-branch realign cannot change any seqLen; this general predicate — seqLen on BOTH
/// endpoints + identical pairs — is required for the multi-branch alignNode/alignSubtree reconcile, where a
/// midpoint node's sequence length CAN change.)
pub(crate) fn same_branch_alignment(old_h: &History, new_h: &History, lo: Node, hi: Node) -> bool {
    if old_h.seq_len.get(&lo) != new_h.seq_len.get(&lo) {
        return false;
    }
    if old_h.seq_len.get(&hi) != new_h.seq_len.get(&hi) {
        return false;
    }
    let bk = make_branch_key(lo, hi);
    match (old_h.pairwise.get(&bk), new_h.pairwise.get(&bk)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// §A2 INC-2: reconcile the within-gap ordering ψ when a realign move proposes `h_prime` (the
/// `withIndelOrdering` `onHistoryProposed` carry/resample/drop + rjMCMC dimension-matching; port of TS
/// `reconcileOrdering`).  For EACH branch of `h_prime` (CANONICAL sorted-BranchKey order — the forward loop
/// CONSUMES `child` rng, so the order must be content-derived, not FxHashSet order; cf. the TS fix in
/// `ts/indel-ordering.ts`): CARRY ψ_b if the branch survives with an unchanged alignment+endpoint-lengths
/// (`same_branch_alignment`; no rng, no logHR), else FRESH-sample ψ'_b via `SamplePaths` (subtract its
/// forward density).  For each OLD branch not carried: add the REVERSE density of its old ordering (no rng).
/// ψ is stored CANONICAL lo→hi (`md.psi` convention, consumed by `mixdom_forward_logz_ordered`); the fresh
/// draw (anc→desc per the new root) is oriented to canonical, and the reverse density re-orients the stored
/// canonical ψ to anc→desc per the old root.  Returns `(new_psi, logHR)` with
///   `logHR = Σ_{old not carried} log q(ψ_b | H) − Σ_{proposed not carried} log q(ψ'_b | H')`.
/// (alignBranch realigns ONE branch ⇒ exactly one non-carried proposed + one non-carried old ⇒ this
/// reduces to the former inline reconcile bit-for-bit — the sort is a no-op on a singleton.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconcile_ordering(
    old_history: &History, old_psi: &FxHashMap<BranchKey, Vec<u8>>, h_prime: &History,
    child: &mut MersenneTwister, lambda: f64, mu: f64, r_frag: f64,
    temp_indel: f64, // C2a: per-transition indel tempering for the ψ-reconcile SamplePaths draws (1.0 ⇒ untempered)
) -> (FxHashMap<BranchKey, Vec<u8>>, f64) {
    let old_root = canonical_root(&old_history.tree);
    let new_root = canonical_root(&h_prime.tree);
    let old_dir = directed_topology(&old_history.tree, old_root);
    let new_dir = directed_topology(&h_prime.tree, new_root);
    let carried = |bk: BranchKey| -> bool {
        if !old_history.tree.contains(&bk) {
            return false;
        }
        let (lo, hi) = parse_branch(bk);
        same_branch_alignment(old_history, h_prime, lo, hi)
    };
    let mut new_psi: FxHashMap<BranchKey, Vec<u8>> = FxHashMap::default();
    let mut log_hr = 0.0f64;
    // Proposed branches: carry (free) or fresh-sample (subtract forward density).  CANONICAL order.
    for bk in canonical_sorted_branches(h_prime) {
        let (lo, hi) = parse_branch(bk);
        if carried(bk) {
            new_psi.insert(bk, old_psi.get(&bk).cloned().unwrap_or_default());
        } else {
            let (drawn, log_q_new) = sample_paths(&mut || child.random(), &[bk], new_root, h_prime, lambda, mu, r_frag, temp_indel);
            let new_canon = orient_psi_path(&drawn[0].1, lo, anc(lo, hi, &new_dir));
            new_psi.insert(bk, new_canon);
            log_hr -= log_q_new;
        }
    }
    // Old branches not carried (destroyed / realigned survivors): add reverse density.  CANONICAL order.
    for bk in canonical_sorted_branches(old_history) {
        if !carried(bk) {
            let (lo, hi) = parse_branch(bk);
            let old_anc_desc =
                orient_psi_path(old_psi.get(&bk).map(|v| v.as_slice()).unwrap_or(&[]), lo, anc(lo, hi, &old_dir));
            log_hr += log_sampled_paths_prob(&[bk], old_root, old_history, &[(bk, old_anc_desc)], lambda, mu, r_frag, temp_indel);
        }
    }
    (new_psi, log_hr)
}

// ── Attachment machinery (\secref{prunegraftalign}) — the uniform prune/graft attachment
//    proposal shared by pruneGraft / pruneGraftAlign / reattachMtm.  Ports of
//    `ts/mcmc-runner.ts` neighboursOf / reachableFromExcludingEdge / orientGibbsTarget /
//    enumerateAttachmentCandidates / proposeAttachmentPoint (the `nniOnly` branch was removed
//    upstream — NNI uses nnAttachmentProposal — so it is absent here too).


/// WASM/native entry: `logSampledPathsProb` over the WHOLE tree for a given path set, JSON
/// `[{lo,hi,path:[u8]}]`.  Scores the paths (no rng); returns the total log-density (NaN on a
/// malformed payload).
pub fn engine_log_sampled_paths_prob(d: &HistoryData, root: Node, paths_json: &str, lambda: f64, mu: f64, r_frag: f64) -> f64 {
    #[derive(serde::Deserialize)]
    struct P {
        lo: Node,
        hi: Node,
        path: Vec<u8>,
    }
    let raw: Vec<P> = match serde_json::from_str(paths_json) {
        Ok(v) => v,
        Err(_) => return f64::NAN,
    };
    let h = History::from_data(d);
    let paths: Vec<(BranchKey, Vec<u8>)> = raw.into_iter().map(|p| (make_branch_key(p.lo, p.hi), p.path)).collect();
    let subtree = canonical_sorted_branches(&h);
    log_sampled_paths_prob(&subtree, root, &h, &paths, lambda, mu, r_frag, 1.0)
}

/// WASM/native entry: score a given m–x path under `log_align_nodes_prob`.
#[allow(clippy::too_many_arguments)]
pub fn engine_log_align_nodes_prob(
    hm_json: &str, m: Node, hx_json: &str, x: Node, ell: f64, phi_mx: &[u8],
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64,
) -> f64 {
    let hm = match serde_json::from_str::<HistoryData>(hm_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return f64::NAN,
    };
    let hx = match serde_json::from_str::<HistoryData>(hx_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return f64::NAN,
    };
    log_align_nodes_prob(&hm, m, &hx, x, ell, phi_mx, SubSpace::new(q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default()), lambda, mu, r_frag, None, None, f64::INFINITY, None, None)
}

/// WASM/native entry: run `align_nodes` on two serialized sub-histories with a fresh
/// MT19937 seeded by `seed`.  Returns JSON `{path:[u8], logProb, logFwdMarginal}` (empty
/// string on a malformed payload).
#[allow(clippy::too_many_arguments)]
pub fn engine_align_nodes(
    hm_json: &str, m: Node, hx_json: &str, x: Node, ell: f64,
    q_row_major: &[f64], pi: &[f64], lambda: f64, mu: f64, r_frag: f64, seed: u32,
) -> String {
    let hm = match serde_json::from_str::<HistoryData>(hm_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return String::new(),
    };
    let hx = match serde_json::from_str::<HistoryData>(hx_json) {
        Ok(d) => History::from_data(&d),
        Err(_) => return String::new(),
    };
    let mut rng = MersenneTwister::new(seed);
    let (path, log_prob, log_fwd) =
        align_nodes(&hm, m, &hx, x, ell, SubSpace::new(q_row_major, pi, MixtureCfg::trivial(), &ObsTable::default()), lambda, mu, r_frag, None, None, f64::INFINITY, None, None, &mut || rng.random());
    #[derive(Serialize)]
    struct Out {
        path: Vec<u8>,
        #[serde(rename = "logProb")]
        log_prob: f64,
        #[serde(rename = "logFwdMarginal")]
        log_fwd_marginal: f64,
    }
    serde_json::to_string(&Out { path, log_prob, log_fwd_marginal: log_fwd }).unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Indel likelihood — port of ts/hmm.ts logGapProb/logPairAlignGapProb +
// ts/mcmc.ts computeLogIndel (base TKF92, T_indel = 1).
// ---------------------------------------------------------------------------

// ============================================================================
// ★★ W12 port of `ts/__tests__/reattach-wholetree-peel.test.ts` — the #115 whole-tree peel root.
//
// ⛔ The defect this pins is SUBTLE and its symptom is a wrong number, not a crash: the outside sweep
// seeds `aOut[root] = all-ones`, which is correct only at an UNOBSERVED node. On a BMTR contracted
// tree the max-id node can be an observed LEAF, and seeding all-ones there DROPS that leaf's
// observation from every non-incident edge's outside message — so `seqm` silently stops equalling
// `logHistoryRootPSWM` and every batched candidate is mis-weighted.
// ============================================================================
#[cfg(test)]
mod whole_tree_peel_root_tests {
    use super::*;

    fn tree_of(edges: &[(Node, Node)]) -> Tree {
        edges.iter().map(|&(a, b)| make_branch_key(a, b)).collect()
    }

    /// **The root is the MAX-ID node of degree ≥ 2 — never a leaf, even when a leaf holds the max id.**
    ///
    /// ⛔ The leaf case is the whole point. ⚠ And MAX-id rather than MIN-id is deliberate: where the
    /// max-id node is ALREADY internal (the common case) the two coincide, so choosing max keeps the
    /// result bit-identical to the pre-#115 behaviour on every tree that was not affected — which is
    /// what let the fix ship without re-baselining anything.
    #[test]
    fn the_whole_tree_peel_root_is_the_max_id_internal_node_not_a_max_id_leaf() {
        // (a) The ORDINARY case: the max id (6) is internal ⇒ unchanged from `canonical_root`.
        let t = tree_of(&[(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)]);
        assert_eq!(whole_tree_peel_root(&t), 6, "the max-id internal node was not chosen");
        assert_eq!(whole_tree_peel_root(&t), canonical_root(&t), "the common case is NOT bit-identical to canonical_root");

        // (b) ⛔ THE #115 CASE: a LEAF holds the max id. The root must skip it and take the max-id
        //     node of degree ≥ 2 instead — seeding all-ones at an OBSERVED node would drop its
        //     residue from every non-incident outside message.
        let t2 = tree_of(&[(0, 4), (1, 4), (2, 5), (3, 5), (4, 5), (9, 5)]);
        let nodes: Vec<Node> = { let mut v: Vec<Node> = get_tree_nodes(&t2).into_iter().collect(); v.sort_unstable(); v };
        assert_eq!(*nodes.last().unwrap(), 9, "the fixture's max id is not the leaf");
        assert_eq!(degree(9, &t2), 1, "node 9 is not a leaf — the fixture does not exercise #115");
        let r = whole_tree_peel_root(&t2);
        assert_ne!(r, 9, "the peel root is the max-id LEAF — the #115 defect");
        assert!(degree(r, &t2) >= 2, "the peel root {r} has degree {}", degree(r, &t2));
        assert_eq!(r, 5, "expected the max-id degree≥2 node (5), got {r}");

        // ⛔ NON-VACUITY: the two fixtures must DISAGREE with each other's answer, or (a) and (b) are
        //    the same test. In (a) max-id == max-id-internal; in (b) they differ.
        assert_ne!(whole_tree_peel_root(&t2), *nodes.last().unwrap(), "(b) did not differ from the plain max id");
    }

    /// **A DEGENERATE tree with no degree-≥2 node falls back to `canonical_root` rather than panicking.**
    ///
    /// ⚠ A two-node tree is reachable: BMTR contracts the pruned subtree away, and on a small history
    /// the contracted tree can be a single edge. The fallback is what keeps that from being an
    /// `unwrap` on `None`.
    #[test]
    fn a_degenerate_tree_falls_back_to_the_canonical_root() {
        let t = tree_of(&[(0, 1)]);
        assert!(get_tree_nodes(&t).iter().all(|&n| degree(n, &t) == 1), "the fixture has an internal node");
        let r = whole_tree_peel_root(&t);
        assert_eq!(r, canonical_root(&t), "the degenerate fallback is not canonical_root");
    }

    /// **An EMPTY tree PANICS — and that is the contract, not a gap.**
    ///
    /// ⚠ My first version asserted it must not panic; ✔ measured, it does, through
    /// `canonical_root`'s own `expect("canonical_root: empty tree")`. That is right: an empty tree has
    /// no root, so there is no value to return and a silent sentinel would be worse. Pinned so the
    /// refusal keeps its NAME — the panic message is what tells a caller which invariant it broke.
    #[test]
    #[should_panic(expected = "empty tree")]
    fn an_empty_tree_has_no_peel_root_and_says_so() {
        let _ = whole_tree_peel_root(&Tree::default());
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/local-envelope-pins.test.ts` — the §X3 local envelope's
// "flanked by match states" contract (`\localalignmentenvelope`).
//
// ⛔ The guarded defect is a BOX-CORNER OFF-BY-ONE.  The spec's anchors are 1-based positions, so
// a position IS its match cell (the DP has an extra zero row/column); `MSAColumn` positions are
// 0-based, so the column→box conversion must add `+1`.  A missing `+1` puts the corner one cell
// BEFORE the match, leaving the anchor's match cell inside the FREE band where the traceback can
// un-match it — which silently breaks TKF-DP's pinned-pair realign (partition invariance rests on
// the pins staying matched).
//
// ⚠ PLAN CORRECTION to the census row, MEASURED: it says `envelope.rs` has "NO LocalAlignmentEnvelope
// case at all".  ✔ One now exists (`the_local_envelope_dispatches_to_the_band_inside_the_box_and_the
// _path_outside`) — but it pins the coordinate SHIFT, not the pin contract, and a shift test cannot
// see an off-by-one in the corners it is handed.  ⇒ this is the genuinely new coverage.
//
// ⚠ And the row's other half stands: Rust has NO `GetPairwiseEnvelopeCoordinates` — the `+1` is
// INLINED TWICE (`engine/align/triad.rs` STD frame via `aligned_pos`, `engine/align/moves.rs` DEG
// frame via `col_get`).  This test drives the envelope through the production `band_env`, so it
// pins the CONSEQUENCE of the `+1` without pretending there is one derivation to pin.
// ============================================================================
#[cfg(test)]
mod local_envelope_pin_tests {
    use super::*;
    use crate::kernels::envelope::Envelope;
    use crate::kernels::tkf92::tkf92_joint_log_transition;

    const S: usize = 0;
    const M: usize = 1;
    const I: usize = 2;
    const D: usize = 3;
    const E: usize = 4;

    /// Enumerate EVERY alignment the envelope admits (S@(0,0) → E@(Lx,Ly)) as a set of distinct
    /// match-pair lists.  Deterministic: no rng and no HMM probabilities beyond "is this transition
    /// representable", which is exactly the property an envelope constrains.
    fn enumerate(
        env: &dyn Envelope,
        log_t: &[[f64; 5]; 5],
        lx: usize,
        ly: usize,
    ) -> std::collections::BTreeSet<Vec<(usize, usize)>> {
        let mut out = std::collections::BTreeSet::new();
        // (x, y, state, matches)
        let mut stack: Vec<(usize, usize, usize, Vec<(usize, usize)>)> = vec![(0, 0, S, Vec::new())];
        let mut steps = 0usize;
        while let Some((x, y, st, matches)) = stack.pop() {
            steps += 1;
            assert!(steps < 2_000_000, "the enumeration did not terminate — the fixture is too large");
            if st == E {
                if x == lx && y == ly {
                    out.insert(matches);
                }
                continue;
            }
            for next in 0..5usize {
                if log_t[st][next] == f64::NEG_INFINITY {
                    continue;
                }
                let (nx, ny) = match next {
                    M => (x + 1, y + 1),
                    I => (x, y + 1),
                    D => (x + 1, y),
                    E => (x, y),
                    _ => continue, // S is never re-entered
                };
                if nx > lx || ny > ly {
                    continue;
                }
                if next != E && !env.visits(nx as u32, ny as u32, next as u8) {
                    continue;
                }
                let mut m2 = matches.clone();
                if next == M {
                    m2.push((nx - 1, ny - 1));
                }
                stack.push((nx, ny, next, m2));
            }
        }
        out
    }

    /// **Every alignment the local envelope admits keeps BOTH anchors MATCHED, while the strict
    /// interior stays free.**
    ///
    /// ★ The two halves are inseparable and that is the design: "pins stay matched" is trivially
    /// satisfied by an envelope that admits exactly ONE alignment (the guide), so the test asserts
    /// `> 1` admitted alignments in the same breath.  ⛔ A missing `+1` in the corners is precisely
    /// what trades the first property for more of the second.
    #[test]
    fn every_admitted_alignment_keeps_both_anchors_matched_while_the_interior_stays_free() {
        let log_t = tkf92_joint_log_transition(0.10, 0.13, 0.35, 0.3, 1.0);
        // (label, Lx, Ly, guide pairs, left anchor seqpos, right anchor seqpos)
        let cases: &[(&str, usize, usize, &[[usize; 2]], (usize, usize), (usize, usize))] = &[
            ("interior anchors", 5, 5, &[[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], (1, 1), (3, 3)),
            ("left anchor at start", 3, 3, &[[0, 0], [1, 1], [2, 2]], (0, 0), (2, 2)),
            ("right anchor at end", 4, 4, &[[0, 0], [1, 1], [2, 2], [3, 3]], (1, 1), (3, 3)),
        ];
        for &(label, lx, ly, guide, pl, pr) in cases {
            // The `+1` the suite exists for: a 0-based seqpos's MATCH cell is `seqpos + 1`.
            let box_coords = [pl.0 + 1, pl.1 + 1, pr.0 + 1, pr.1 + 1];
            let env = band_env(lx, ly, Some(guide), f64::INFINITY, None, Some(box_coords))
                .expect("a box_coords request must always yield a local envelope");
            let aligns = enumerate(env.as_ref(), &log_t, lx, ly);
            assert!(
                aligns.len() > 1,
                "{label}: the envelope admits only {} alignment(s) — the interior is not free, so \
                 the pin property is vacuous",
                aligns.len()
            );
            for a in &aligns {
                for anchor in [pl, pr] {
                    assert!(
                        a.contains(&anchor),
                        "{label}: an admitted alignment {a:?} did not match the anchor {anchor:?}"
                    );
                }
            }
        }
    }

    /// **The off-by-one is DEMONSTRATED: dropping the `+1` admits alignments that un-match an
    /// anchor.**
    ///
    /// ⛔ This is the perturbation written INTO the suite rather than performed once by hand,
    /// because the production `+1` lives in two inlined copies that no single function owns — so
    /// there is nothing to mutate in a review and the claim would otherwise be untestable.  ⚠ It
    /// asserts the BUG's signature, so it fails if a future refactor makes the two box conventions
    /// agree (at which point the `+1` is no longer the live question and this test must be re-derived
    /// rather than deleted).
    #[test]
    fn omitting_the_plus_one_lets_the_traceback_un_match_an_anchor() {
        let log_t = tkf92_joint_log_transition(0.10, 0.13, 0.35, 0.3, 1.0);
        let (lx, ly) = (5usize, 5usize);
        let guide: &[[usize; 2]] = &[[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]];
        let (pl, pr) = ((1usize, 1usize), (3usize, 3usize));

        let correct = band_env(lx, ly, Some(guide), f64::INFINITY, None, Some([pl.0 + 1, pl.1 + 1, pr.0 + 1, pr.1 + 1]))
            .expect("local envelope");
        let buggy = band_env(lx, ly, Some(guide), f64::INFINITY, None, Some([pl.0, pl.1, pr.0, pr.1]))
            .expect("local envelope");

        let good = enumerate(correct.as_ref(), &log_t, lx, ly);
        let bad = enumerate(buggy.as_ref(), &log_t, lx, ly);
        let unmatched = bad.iter().filter(|a| !a.contains(&pl) || !a.contains(&pr)).count();
        assert!(
            unmatched > 0,
            "the off-by-one box admitted {} alignment(s) and un-matched an anchor in NONE of them — \
             this fixture cannot demonstrate the defect",
            bad.len()
        );
        assert!(
            good.iter().all(|a| a.contains(&pl) && a.contains(&pr)),
            "the correct box already un-matches an anchor — the contrast is meaningless"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/indel-ordering.test.ts` — the ψ-RECONCILE's three regimes.
//
// `reconcile_ordering` is the §A2 MixDom hook: when a move changes the tree, each PROPOSED branch
// either CARRIES its ordering (if the branch and its alignment survived) or is FRESHLY DRAWN, and
// each DESTROYED branch contributes its REVERSE density.  ⛔ The Hastings bookkeeping is the whole
// point — a carried branch must cost NOTHING and a drawn branch must cost exactly its forward
// density — and nothing in cargo tested it.
// ============================================================================
#[cfg(test)]
mod reconcile_ordering_tests {
    use super::*;

    const LAM: f64 = 0.05;
    const MU: f64 = 0.06;
    const RF: f64 = 0.4;

    /// ⚠ The alignments are GAPPED, and that is a precondition rather than a decoration: ψ is an
    /// indel ORDERING, so on a fully-matched branch there is exactly ONE ordering, its density is
    /// `log 1 = 0`, and both the forward and the reverse term of the reconcile are identically zero.
    /// ✔ MEASURED — my first (ungapped) fixture produced `logHR = 0` with a branch genuinely
    /// destroyed and another genuinely drawn, so the test could not tell a working reconcile from
    /// one that did nothing.
    fn fixture() -> History {
        // ⚠ Each branch matches only its ENDPOINTS, leaving positions 1,2 unmatched on BOTH sides —
        //   which is what creates ORDERING freedom (see the note above).
        let gapped: Vec<[usize; 2]> = vec![[0, 0], [3, 3]];
        let inner: Vec<[usize; 2]> = vec![[0, 0], [3, 3]];
        History::from_data(&HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.3), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k, 4)).collect(),
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 2, 1]), (2, vec![1, 1, 2, 0]), (3, vec![0, 1, 3, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: gapped.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: gapped.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: gapped.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: gapped.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: inner.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: inner },
            ],
        })
    }

    /// Draw a full ψ for every branch of `h` (the resident ordering a move would start from).
    fn psi_for(h: &History, seed: u32) -> FxHashMap<BranchKey, Vec<u8>> {
        let mut rng = MersenneTwister::new(seed);
        let root = canonical_root(&h.tree);
        let dir = directed_topology(&h.tree, root);
        let branches = canonical_sorted_branches(h);
        let (drawn, _) = sample_paths(&mut || rng.random(), &branches, root, h, LAM, MU, RF, 1.0);
        drawn
            .into_iter()
            .map(|(bk, p)| {
                let (lo, hi) = parse_branch(bk);
                (bk, orient_psi_path(&p, lo, anc(lo, hi, &dir)))
            })
            .collect()
    }

    /// **IDENTITY RECONCILE: when nothing changed, every branch CARRIES and the Hastings ratio is
    /// EXACTLY ZERO — and no rng is consumed.**
    ///
    /// ⛔ All three claims are separate and all three are load-bearing.  A reconcile that re-drew a
    /// surviving branch would still produce a valid ψ and a finite ratio, but it would (a) pay a
    /// forward density with no matching reverse term, biasing the accept, and (b) advance the child
    /// rng stream, desynchronising every later draw in the move.  ⚠ `logHR == 0` is asserted
    /// BITWISE: the sum is `0.0` because no term was added, not because the terms cancelled.
    #[test]
    fn an_identity_reconcile_carries_everything_at_zero_cost_and_zero_rng() {
        let h = fixture();
        let psi = psi_for(&h, 11);
        let mut child = MersenneTwister::new(2026);
        let before = child.random();
        let mut child = MersenneTwister::new(2026);
        let (new_psi, log_hr) = reconcile_ordering(&h, &psi, &h, &mut child, LAM, MU, RF, 1.0);
        assert_eq!(log_hr.to_bits(), 0.0_f64.to_bits(), "an identity reconcile charged {log_hr}");
        assert_eq!(new_psi.len(), psi.len(), "the reconcile changed the branch count");
        for (bk, p) in &psi {
            assert_eq!(new_psi.get(bk), Some(p), "branch {bk:?} was not carried verbatim");
        }
        // ZERO rng: the next draw is the one a fresh stream would have produced first.
        assert_eq!(child.random().to_bits(), before.to_bits(), "the identity reconcile consumed rng");
    }

    /// **A DESTROYED branch contributes its REVERSE density, and a FRESH branch subtracts its
    /// forward density — both with the right SIGN.**
    ///
    /// ★ Measured on a tree that has lost one branch and gained a different one, so both arms run in
    /// the same call.  ⛔ The signs are what a port gets wrong: `logHR` is
    /// `Σ_destroyed log q(old) − Σ_fresh log q(new)`, and flipping either turns an accept
    /// probability inside out while leaving every value finite.
    #[test]
    fn a_destroyed_branch_adds_its_reverse_density_and_a_fresh_branch_subtracts_its_forward() {
        let h = fixture();
        let psi = psi_for(&h, 11);
        // h′: re-attach leaf 0 under node 5 instead of node 4 (one branch destroyed, one created).
        let gapped: Vec<[usize; 2]> = vec![[0, 0], [3, 3]];
        let inner: Vec<[usize; 2]> = vec![[0, 0], [3, 3]];
        let h_prime = History::from_data(&HistoryData {
            edges: vec![[0, 5], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            // ⚠ 0.9, NOT the 0.3 the destroyed branch had.  ✔ MEASURED: with the SAME length AND the
            //   same alignment, the created and destroyed branches share a path SPACE, the drawn
            //   path's density equals the destroyed path's, and the two arms CANCEL EXACTLY to
            //   `logHR = 0` — a fixture that cannot tell a working reconcile from one that did
            //   nothing.
            branch_length: vec![(0, 5, 0.9), (1, 4, 0.4), (2, 5, 0.5), (3, 5, 0.25), (4, 6, 0.2), (5, 6, 0.35)],
            seq_len: (0..7).map(|k| (k, 4)).collect(),
            seqs: vec![(0, vec![0, 1, 2, 3]), (1, vec![0, 2, 2, 1]), (2, vec![1, 1, 2, 0]), (3, vec![0, 1, 3, 2])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 5, pairs: gapped.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: gapped.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: gapped.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: gapped.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: inner.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: inner },
            ],
        });

        let mut child = MersenneTwister::new(777);
        let (new_psi, log_hr) = reconcile_ordering(&h, &psi, &h_prime, &mut child, LAM, MU, RF, 1.0);
        assert!(log_hr.is_finite(), "the reconcile ratio is {log_hr}");
        assert_ne!(log_hr.to_bits(), 0.0_f64.to_bits(), "nothing was drawn or destroyed — the fixture is an identity");

        // Every proposed branch has a ψ; the DESTROYED one does not.
        for bk in canonical_sorted_branches(&h_prime) {
            assert!(new_psi.contains_key(&bk), "proposed branch {bk:?} has no ordering");
        }
        let destroyed = make_branch_key(0, 4);
        assert!(!new_psi.contains_key(&destroyed), "the destroyed branch kept an ordering");

        // The SURVIVING branches carried verbatim — that is the free half of the ratio.
        let mut carried = 0usize;
        for bk in canonical_sorted_branches(&h_prime) {
            if let (Some(a), Some(b)) = (psi.get(&bk), new_psi.get(&bk)) {
                if a == b {
                    carried += 1;
                }
            }
        }
        assert!(carried >= 4, "only {carried} branch(es) carried — the fixture changed too much to isolate the arms");

        // ⛔ THE RATIO IS PINNED EXACTLY as `rev − fwd`, with BOTH terms rebuilt independently.
        //    ⚠ MEASURED NECESSARY: an earlier version checked only that the implied forward density
        //    was finite and negative — and DROPPING the reverse term entirely left it GREEN, because
        //    `rev − (−fwd)` is still a plausible negative number.  Only the exact identity bites.
        let old_root = canonical_root(&h.tree);
        let old_dir = directed_topology(&h.tree, old_root);
        let (lo, hi) = parse_branch(destroyed);
        let oriented = orient_psi_path(psi[&destroyed].as_slice(), lo, anc(lo, hi, &old_dir));
        let rev = log_sampled_paths_prob(&[destroyed], old_root, &h, &[(destroyed, oriented)], LAM, MU, RF, 1.0);
        assert!(rev.is_finite() && rev < 0.0, "the destroyed branch's reverse density is {rev}");

        // Replay the child stream: the ONE fresh branch is visited first (canonical order), so a
        // fresh `MersenneTwister` at the same seed reproduces exactly the draw the reconcile made.
        let created = make_branch_key(0, 5);
        let new_root = canonical_root(&h_prime.tree);
        let mut replay = MersenneTwister::new(777);
        let (_, fwd) = sample_paths(&mut || replay.random(), &[created], new_root, &h_prime, LAM, MU, RF, 1.0);
        assert!(fwd.is_finite() && fwd < 0.0, "the created branch's forward density is {fwd}");
        assert!(
            (log_hr - (rev - fwd)).abs() < 1e-12,
            "logHR {log_hr} is not rev − fwd = {} − {} = {}",
            rev, fwd, rev - fwd
        );
        // ⛔ NON-VACUITY: the two terms must DIFFER, or `rev − fwd` is satisfied by dropping either.
        assert!(
            (rev - fwd).abs() > 1e-3,
            "the forward and reverse densities agree to {} — the created and destroyed branches share              a path space and the two arms cancel",
            (rev - fwd).abs()
        );
    }

    /// **The reconcile enumerates branches in CANONICAL order — pinned at the SOURCE, because no
    /// fixture I could build makes the order observable.**
    ///
    /// ⛔ The property is the ledger one: `FxHashSet` iteration order is a HASH order, so without
    /// `canonical_sorted_branches` the same proposal would reconcile differently after a resume
    /// rebuilt the tree, in the one place a §A2 hook draws rng.
    ///
    /// ⚠⚠ A MEASURED NON-ASSERTION, and the reason this is a source check rather than a behavioural
    /// one.  ✔ With ONE fresh branch, reversing the enumeration changes nothing (the single draw is
    /// the single draw).  ✔ With TWO fresh branches of different LENGTHS (0.9 and 0.05), the
    /// ascending and descending replays still assign the SAME paths — the per-branch path space here
    /// is small enough that the same uniform draws traceback to the same ordering either way.  ⇒
    /// making the order behaviourally observable needs branches whose path spaces differ in SIZE
    /// (so the draw COUNTS differ), which this fixture family cannot express without changing every
    /// branch's sequence lengths at once.  The source check is what is available, and it is
    /// falsifiable: ✔ replacing either loop's enumeration fails it.
    #[test]
    fn the_reconcile_visits_branches_in_canonical_order() {
        const SRC: &str = include_str!("kernels.rs");
        let start = SRC.find("pub(crate) fn reconcile_ordering(").expect("reconcile_ordering must exist");
        // The body ends at the next top-level item.
        let end = SRC[start..].find("\n/// ").map(|o| start + o).unwrap_or(SRC.len());
        let body = &SRC[start..end];
        let loops = body.matches("for bk in canonical_sorted_branches(").count();
        assert_eq!(
            loops, 2,
            "reconcile_ordering has {loops} canonical branch loops, expected 2 (proposed + old) — an \
             enumeration has been changed to a hash order"
        );
        // Both collections must be the ones enumerated: the PROPOSED tree and the OLD one.
        assert!(body.contains("canonical_sorted_branches(h_prime)"), "the proposed-branch loop is not canonical");
        assert!(body.contains("canonical_sorted_branches(old_history)"), "the old-branch loop is not canonical");
        // ⛔ NON-VACUITY: the slice must really be the function body, not the whole file.
        assert!(body.len() > 400 && body.len() < 4000, "the extracted body is {} bytes — the slice is wrong", body.len());
        assert!(body.contains("let mut log_hr = 0.0f64;"), "the extracted slice is not reconcile_ordering's body");

        // And the reconcile is DETERMINISTIC at a fixed seed (the behavioural half that IS available).
        let h = fixture();
        let psi = psi_for(&h, 11);
        let mut c1 = MersenneTwister::new(5);
        let (a, ha) = reconcile_ordering(&h, &psi, &h, &mut c1, LAM, MU, RF, 1.0);
        let mut c2 = MersenneTwister::new(5);
        let (b, hb) = reconcile_ordering(&h, &psi, &h, &mut c2, LAM, MU, RF, 1.0);
        assert_eq!(ha.to_bits(), hb.to_bits());
        for (bk, p) in &a {
            assert_eq!(b.get(bk), Some(p), "the reconcile is not deterministic at {bk:?}");
        }
    }
}

/// ★★ **W5-32 — `_stat_empirical_hr`: `align_nodes` against an EXHAUSTIVE analytic enumeration.**
///
/// # The reference
///
/// For two sequences there are finitely many alignments, so the proposal density is not estimated
/// — it is ENUMERATED.  Each state path `φ` gets
///
/// ```text
///   Q(φ) = exp( logPathTransProb(φ) + logPathEmitProb(φ) − logForward )
/// ```
///
/// built in ABSOLUTE form (transition × emission, summed over the profile symbols) and normalised
/// by the Forward partition function.  ⛔ **That the absolute form is a DIFFERENT assembly from the
/// sampler's is the whole point**: `align_nodes` tracebacks a probspace Forward matrix and reports
/// a conditional density accumulated cell by cell; this reference multiplies the path's own
/// transition and emission weights and divides by `Z`.  The two agree only if both are right.
///
/// # ★ The enumeration is CHECKED COMPLETE, not assumed
///
/// The number of monotone lattice paths with steps `M(1,1) / I(0,1) / D(1,0)` from `(0,0)` to
/// `(m,n)` is the **Delannoy number** `D(m,n)` — `D(2,2) = 13`, `D(3,3) = 63`, `D(4,4) = 321`.
/// The cell re-derives `D` by its own recurrence and requires the enumerator to produce exactly
/// that many paths.  ⚠ Without this, a reference that silently dropped a family of alignments
/// would still sum to ≈1 after normalisation and would agree with a sampler that dropped the same
/// family — the failure mode an enumeration-based oracle is most exposed to.
///
/// ⚠ **PLAN CORRECTION:** the register routes this to `rust/tests/stat_align_nodes.rs`.  That is
/// not available — `align_nodes`, `log_align_nodes_prob` and `log_history_root_pswm` are all
/// `pub(crate)`, so an integration test cannot reach them, and widening them to `pub` would grow a
/// production surface for a test's convenience.  In-lib it is.
#[cfg(test)]
mod empirical_hr_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::chi2_critical_p001;

    const A: usize = 4;
    const S: u8 = 0;
    const M: u8 = 1;
    const I: u8 = 2;
    const D: u8 = 3;
    const E: u8 = 4;

    /// A standalone single-node history carrying `seq` — the shape `DeleteBranch` of both pendant
    /// edges leaves behind, and what `log_history_root_pswm` turns into a one-hot profile.
    fn lone(seq: &[u32]) -> HistoryData {
        HistoryData {
            edges: Vec::new(),
            branch_length: Vec::new(),
            seq_len: vec![(0, seq.len())],
            seqs: vec![(0, seq.to_vec())],
            pairwise: Vec::<PairwiseData>::new(),
        }
    }

    /// Delannoy `D(m,n)`, by its own recurrence — the enumeration's completeness check.
    fn delannoy(m: usize, n: usize) -> u64 {
        let mut d = vec![vec![0u64; n + 1]; m + 1];
        for (i, row) in d.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = if i == 0 || j == 0 { 1 } else { 0 };
            }
        }
        for i in 1..=m {
            for j in 1..=n {
                d[i][j] = d[i - 1][j] + d[i][j - 1] + d[i - 1][j - 1];
            }
        }
        d[m][n]
    }

    /// Every `S … E` state path consuming `lm` ancestor and `lx` descendant positions.
    fn enumerate_paths(lm: usize, lx: usize) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        let mut cur: Vec<u8> = vec![S];
        fn go(i: usize, j: usize, lm: usize, lx: usize, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
            if i == lm && j == lx {
                let mut p = cur.clone();
                p.push(E);
                out.push(p);
                return;
            }
            if i < lm && j < lx {
                cur.push(M);
                go(i + 1, j + 1, lm, lx, cur, out);
                cur.pop();
            }
            if j < lx {
                cur.push(I);
                go(i, j + 1, lm, lx, cur, out);
                cur.pop();
            }
            if i < lm {
                cur.push(D);
                go(i + 1, j, lm, lx, cur, out);
                cur.pop();
            }
        }
        go(0, 0, lm, lx, &mut cur, &mut out);
        out
    }

    /// `logPathEmitProb` in ABSOLUTE form — the port of `ts/hmm.ts logPairAlignEmitProb`.
    ///
    /// ⛔ Summed over the profile symbols with the ABSOLUTE emission `log π_s + log P_{st}(ℓ)`
    /// (match), `log π_t` (insert), `log π_s` (delete) — NOT through the odds ratio the Forward's
    /// cell recursion uses.  Single-class only: `aug == a`, so `log_sub` is a plain `a × a`.
    ///
    /// ⚠ **MEASURED NON-ASSERTION: this cell cannot distinguish the INSERT table from the DELETE
    /// table, because they are the same table.**  `build_smide_emission_tables` returns
    /// `(log_sub, log_pi.clone(), log_pi)` — insert and delete both emit from the stationary
    /// distribution — so ✔ swapping `log_ins` for `log_del` here is an IDENTITY and every
    /// assertion stays green.  That is a property of TKF92's emission structure, not a hole that
    /// can be closed by a better fixture; it is written down so a future reader does not read a
    /// green run as evidence the two are distinguished.  ✔ What DOES bite: dropping the delete
    /// emission entirely makes `Σ Q = 1.0131 ≠ 1` and fails by name.
    fn log_path_emit_absolute(
        path: &[u8],
        log_sub: &[f64],
        log_ins: &[f64],
        log_del: &[f64],
        seqm: &[Vec<f64>],
        seqx: &[Vec<f64>],
        a: usize,
    ) -> f64 {
        let (mut i, mut j, mut total) = (0usize, 0usize, 0.0f64);
        for &st in path {
            match st {
                M => {
                    let mut terms: Vec<f64> = Vec::with_capacity(a * a);
                    for s in 0..a {
                        for t in 0..a {
                            terms.push(seqm[i][s] + seqx[j][t] + log_sub[s * a + t]);
                        }
                    }
                    total += crate::numerics::math::log_sum_exp(&terms);
                    i += 1;
                    j += 1;
                }
                I => {
                    let terms: Vec<f64> = (0..a).map(|t| seqx[j][t] + log_ins[t]).collect();
                    total += crate::numerics::math::log_sum_exp(&terms);
                    j += 1;
                }
                D => {
                    let terms: Vec<f64> = (0..a).map(|s| seqm[i][s] + log_del[s]).collect();
                    total += crate::numerics::math::log_sum_exp(&terms);
                    i += 1;
                }
                _ => {}
            }
        }
        total
    }

    fn run_case(label: &str, anc: &[u32], desc: &[u32], ell: f64, draws: usize, seed: u32) {
        let hm = crate::engine::History::from_data(&lone(anc));
        let hx = crate::engine::History::from_data(&lone(desc));
        let mut q = vec![0.0f64; A * A];
        for i in 0..A {
            for j in 0..A {
                q[i * A + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        let pi = vec![0.25f64; A];
        let table = crate::engine::ObsTable::default();
        let space = SubSpace::new(&q, &pi, crate::engine::MixtureCfg::trivial(), &table);
        let (lambda, mu, r_frag) = (0.05f64, 0.06f64, 0.3f64);

        let seqm = log_history_root_pswm(&hm, 0, space);
        let seqx = log_history_root_pswm(&hx, 0, space);
        assert_eq!((seqm.len(), seqx.len()), (anc.len(), desc.len()));
        let log_trans = tkf92_joint_log_transition(lambda, mu, r_frag, ell, 1.0);
        let (log_sub, log_ins, log_del) = build_smide_emission_tables(space, ell);

        // ── The exhaustive reference. ──
        let paths = enumerate_paths(anc.len(), desc.len());
        assert_eq!(
            paths.len() as u64,
            delannoy(anc.len(), desc.len()),
            "{label}: the enumeration produced {} paths, not the Delannoy number D({},{}) — it is \
             INCOMPLETE, and an incomplete enumeration still normalises to 1",
            paths.len(), anc.len(), desc.len()
        );

        // The Forward normaliser, taken from the sampler itself (it is the same `Z`).
        let mut rng = MersenneTwister::new(seed);
        let (_, _, log_fwd) = align_nodes(
            &hm, 0, &hx, 0, ell, space, lambda, mu, r_frag, None, None, f64::INFINITY, None, None,
            &mut || rng.random(),
        );
        assert!(log_fwd.is_finite(), "{label}: the Forward normaliser is not finite");

        let log_q: Vec<f64> = paths
            .iter()
            .map(|p| {
                log_path_trans_prob(&log_trans, p)
                    + log_path_emit_absolute(p, &log_sub, &log_ins, &log_del, &seqm, &seqx, A)
                    - log_fwd
            })
            .collect();

        // ⛔ The reference must be a DISTRIBUTION before anything is compared to it.
        let total: f64 = log_q.iter().map(|l| l.exp()).sum();
        assert!(
            (total - 1.0).abs() < 1e-10,
            "{label}: the enumerated proposal density sums to {total:.12}, not 1 — either the \
             enumeration is incomplete or the absolute path weight disagrees with the Forward"
        );

        // ── (1) The REPORTED density must equal the enumerated one, path by path. ──
        let mut worst = 0.0f64;
        for (p, lq) in paths.iter().zip(&log_q) {
            let got = log_align_nodes_prob(
                &hm, 0, &hx, 0, ell, p, space, lambda, mu, r_frag, None, None, f64::INFINITY, None,
                None,
            );
            worst = worst.max((got - lq).abs());
        }
        println!("{label}: {} paths, Σ Q = {total:.12}, worst |reported − analytic| = {worst:.3e}", paths.len());
        assert!(
            worst < 1e-10,
            "{label}: the density `log_align_nodes_prob` reports differs from the analytic \
             enumeration by {worst:.3e}"
        );

        // ── (2) The SAMPLER must draw from it. ──
        let idx: std::collections::HashMap<Vec<u8>, usize> =
            paths.iter().cloned().enumerate().map(|(k, p)| (p, k)).collect();
        let mut counts = vec![0usize; paths.len()];
        for _ in 0..draws {
            let (p, _, _) = align_nodes(
                &hm, 0, &hx, 0, ell, space, lambda, mu, r_frag, None, None, f64::INFINITY, None,
                None, &mut || rng.random(),
            );
            let k = *idx
                .get(&p)
                .unwrap_or_else(|| panic!("{label}: the sampler drew a path the enumeration does not contain: {p:?}"));
            counts[k] += 1;
        }
        // Pool the cells the χ² approximation cannot carry (E < 5), as the reference does.
        let (mut chi2, mut dof, mut pooled_o, mut pooled_e) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        for (k, lq) in log_q.iter().enumerate() {
            let e = lq.exp() * draws as f64;
            if e >= 5.0 {
                let d = counts[k] as f64 - e;
                chi2 += d * d / e;
                dof += 1;
            } else {
                pooled_o += counts[k] as f64;
                pooled_e += e;
            }
        }
        if pooled_e >= 5.0 {
            let d = pooled_o - pooled_e;
            chi2 += d * d / pooled_e;
            dof += 1;
        }
        assert!(dof >= 2, "{label}: only {dof} usable cells — the fixture cannot test a distribution");
        let crit = chi2_critical_p001(dof - 1);
        println!("{label}: χ² = {chi2:.2} on {} dof (crit {crit:.1}), {draws} draws", dof - 1);
        assert!(
            chi2 < crit,
            "{label}: the sampled path frequencies do not match the analytic proposal density \
             (χ² {chi2:.2} > {crit:.1} at p = 0.001 on {} dof)",
            dof - 1
        );
    }

    /// ⚠ NOT `#[ignore]`d: at **0.54 s** this is below the 3 s fast-lane budget the tier census
    /// enforces, so it runs per-PR.  An exhaustive enumeration is cheap precisely because the
    /// fixtures are small — which is the same reason it is an exact oracle.
    #[test]
    fn align_nodes_samples_its_own_analytically_enumerated_density() {
        run_case("2x2", &[0, 1], &[2, 3], 0.4, 40_000, 20_270_501);
        run_case("3x3", &[0, 1, 2], &[3, 0, 1], 0.6, 40_000, 20_270_502);
        run_case("4x4", &[0, 1, 2, 3], &[3, 2, 1, 0], 0.5, 60_000, 20_270_503);
    }
}

/// ★★ **W5-44 — `_stat_kernel_q_density` + `_stat_kernel_q_density_bimodal`: `SamplePaths` draws from
/// the density it reports.**
///
/// ⚠⚠ **BOTH suites are in `ASSERT_NOTHING_TODAY`** — all five of their `expect`s are
/// `expect(true).toBe(true)` and their shared header says so in terms: *"this is a diagnostic. It
/// prints stats and never fails."*  ⇒ this is not a translation; the threshold is DECIDED here,
/// because the reference never committed to one.
///
/// # ⛔⛔ PLAN CORRECTION — the two suites differ in M1's fixture ONLY, so M2a is ONE cell, not two
///
/// The register routes the pair as "one parameterised Rust test exercising both the 101-alignment and
/// the 2741-alignment case".  ✔ MEASURED, that is right about the FILES (`diff` reports exactly one
/// differing line, 147 — the fixture name) and WRONG about which measurement it reaches: line 147 is
/// M1's oracle-fixture load.  **M2a builds its own SYNTHETIC two-leaf history inline**, identically in
/// both files, because the oracle cases cannot exercise it at all — their starting alignment is the
/// padded MSA, every branch of which is fully matched or gapped on ONE side only, so every path draw
/// is forced.  ✔ Measured directly: `sample_paths` over the whole `01v10v1` tree yields **1 distinct
/// tuple in 60 000 draws**.  ⇒ with M1 owed (below), the two rows collapse to this one cell, and the
/// "27× larger case" distinction belongs entirely to M1.
///
/// ★ Ordering freedom needs unmatched residues on **BOTH** sides of a gap region ([[W5-41]]), which is
/// exactly what the reference's synthetic alignment is built for and what its own comment says it is
/// for.  Transcribed here: `(a:1.0,b:1.0)r;` with λ 0.3, μ 0.4, r 0.5 and the three rows verbatim.
///
/// # ★★ What this asserts that the existing `sample_paths` cell CANNOT
///
/// `engine::tests::sample_paths_returns_exactly_the_density_that_scores_it` pins the POINTWISE
/// identity (`q_sampler(φ) == q_scorer(φ)`, bitwise) and the exact normalisation of a 10-point
/// support.  Neither says anything about HOW OFTEN each path is drawn, so a sampler that **draws**
/// with the wrong probability while **reporting** the right density satisfies both — and that is a
/// different sampler, the one a realign Hastings ratio would be wrong about.
///
/// ⚠⚠ **MEASURED, and it CORRECTS the obvious version of that claim.**  Skewing `gap_traceback`'s
/// categorical to `p^k` (renormalised) while leaving the independently-computed density true:
///
/// ```text
///   k      old cell (400 draws, 10-point support)     this cell (60 000 draws)
///   2.0    RED — reached 5 of 10                      χ² 26799.46  vs crit 77.50   (346×)
///   1.3    RED — reached 8 of 10                      χ²  6358.97  vs crit 133.57   (48×)
///   1.05   GREEN — 10 of 10, visited mass 1.000000    χ²   311.86  vs crit 133.57  (2.3×)
/// ```
///
/// ⇒ the old cell is NOT blind to a gross skew — but it catches one by COVERAGE STARVATION on a
/// 10-point support, not by comparing counts to `exp(logProb)`, and at `k = 1.05` it is green with
/// its identity and its normalisation both intact while the frequencies are plainly wrong.  **The two
/// cells overlap in power on a large defect and differ in what they ASSERT.**  (The same gap W5-1
/// measured for the midpoint traceback, where a squared-probability perturbation read χ² = 2355
/// against a critical value of 75 while every pointwise cell stayed green.)
///
/// # ⬜ The two reference measurements this cell does NOT carry, and why
///
/// - **M2b (`SampleMidpoint` goodness-of-fit) is ALREADY DISCHARGED**, by
///   `engine::align::triad::sampler_distribution_tests::the_midpoint_sampler_draws_from_the_density_it_reports`
///   (W5-1) — the same statistic, on a balanced and an unbalanced split, with its own measured
///   perturbation.  Duplicating it here would add a second copy of a shipped assertion, not coverage.
/// - **M1 (the empirical forward/reverse Q-ratio of `alignSubtree`) is OWED and NAMED.**  ✔ MEASURED:
///   it needs a PROPOSAL-level readout the engine does not have.  `state_key_trace` records the
///   ACCEPTED trajectory (`run.rs` pushes only `if accepted`), so a rejected proposal leaves no record
///   of what was proposed; and `EngineState::step` returns `(move_type, log_hr, accepted)` without the
///   proposed history, so the proposed state's key and likelihood are both unavailable.  Calling
///   `align_subtree_move` directly is not a way round it — it takes a `MoveCtx` whose 18 fields
///   (`PeelSpaces`, `SubModel`, `GtrPriorArgs`, `IndelFactor`, …) are assembled in `run_move`, so a
///   hand-built one would be a second copy of that assembly.  ⇒ debt row **H-9**.
///   ⚠ What M1 is FOR is partly covered already, and that is said rather than implied: W5-33's
///   occupancy cell drives `align_subtree_move` against `π`, and the flux family covers local
///   balance.  M1's unique content is the PROPOSAL-level symmetry, which neither sees.
#[cfg(test)]
mod kernel_q_density_tests {
    use super::*;
    use crate::engine::{HistoryData, PairwiseData};
    use crate::numerics::rng::MersenneTwister;
    use crate::stat_harness::chi2_critical_p001;

    // The reference's M2a parameters, transcribed (`dnaParams(0.3, 0.4, 0.5, …)`).
    const LAMBDA: f64 = 0.3;
    const MU: f64 = 0.4;
    const R_FRAG: f64 = 0.5;
    const ROOT: Node = 2; // `(a:1.0,b:1.0)r;` — token-stream ids: a = 0, b = 1, r = 2.

    /// The reference's synthetic two-leaf history, transcribed from its MSA rows:
    ///
    /// ```text
    ///   r: AA---CCC-----AA      residues at cols 0 1 5 6 7 13 14   (7)
    ///   a: AAGGG---GGGGGA-      residues at cols 0 1 2 3 4 8 9 10 11 12 13  (11)
    ///   b: AA-A-CCC-----AA      residues at cols 0 1 3 5 6 7 13 14  (8)
    /// ```
    ///
    /// ⚠ The row `r` is an INTERNAL node whose sequence the MSA supplies — that is what makes the
    /// `(r, a)` pairwise alignment a fixed datum rather than something the peel has to infer.
    ///
    /// ★ The `(r, a)` branch is the one with genuine ordering freedom: its matched columns are
    /// `0, 1, 13`, so between the second and third match `r` carries **3** unmatched positions and `a`
    /// carries **8** — unmatched on BOTH sides, the condition a sampling decision needs.  The trailing
    /// region (`r` position 6 alone) and every `(r, b)` gap are one-sided and therefore forced.
    fn synthetic() -> HistoryData {
        // A = 0, C = 1, G = 2, T = 3.
        let seq_r: Vec<u32> = vec![0, 0, 1, 1, 1, 0, 0];
        let seq_a: Vec<u32> = vec![0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 0];
        let seq_b: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 0, 0];
        HistoryData {
            edges: vec![[0, 2], [1, 2]],
            branch_length: vec![(0, 2, 1.0), (1, 2, 1.0)],
            seq_len: vec![(0, seq_a.len()), (1, seq_b.len()), (2, seq_r.len())],
            seqs: vec![(0, seq_a), (1, seq_b), (2, seq_r)],
            pairwise: vec![
                // (a, r): matched MSA columns 0, 1, 13 ⇒ (a_pos, r_pos).
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0], [1, 1], [10, 5]] },
                // (b, r): matched MSA columns 0, 1, 5, 6, 7, 13, 14 ⇒ (b_pos, r_pos).
                PairwiseData {
                    lo: 1, hi: 2,
                    pairs: vec![[0, 0], [1, 1], [3, 2], [4, 3], [5, 4], [6, 5], [7, 6]],
                },
            ],
        }
    }

    /// A canonical key for one `sample_paths` draw (the whole per-branch tuple, in call order).
    fn key(paths: &[(BranchKey, Vec<u8>)]) -> String {
        paths.iter().map(|(b, p)| format!("{b}:{p:?}")).collect::<Vec<_>>().join("|")
    }

    /// `(chi2, dof, cells, worst_pointwise_diff, visited_mass)` over `n` draws on `subtree`.
    fn gof(subtree: &[BranchKey], seed: u32, n: usize) -> (f64, usize, usize, f64, f64) {
        let h = History::from_data(&synthetic());
        let mut rng = MersenneTwister::new(seed);
        let mut counts: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
        let mut worst = 0.0f64;
        for _ in 0..n {
            let (paths, got) =
                sample_paths(&mut || rng.random(), subtree, ROOT, &h, LAMBDA, MU, R_FRAG, 1.0);
            // ★ The scorer is re-run on the finished path rather than reusing the sampler's own
            //   accumulated value — otherwise the χ² would compare the empirical frequencies against
            //   the sampler's claim about itself.
            let want = log_sampled_paths_prob(subtree, ROOT, &h, &paths, LAMBDA, MU, R_FRAG, 1.0);
            worst = worst.max((got - want).abs());
            let e = counts.entry(key(&paths)).or_insert((0, want));
            e.0 += 1;
        }
        let (mut chi2, mut dof, mut total) = (0.0f64, 0usize, 0.0f64);
        for (_, &(c, lp)) in counts.iter() {
            let p = lp.exp();
            total += p;
            let expected = p * n as f64;
            if expected < 5.0 {
                continue; // the standard χ² cell-occupancy floor
            }
            let diff = c as f64 - expected;
            chi2 += diff * diff / expected;
            dof += 1;
        }
        (chi2, dof.saturating_sub(1), counts.len(), worst, total)
    }

    fn branch_ra() -> Vec<BranchKey> { vec![make_branch_key(ROOT, 0)] }

    /// ★★ **THE ASSERTION THE REFERENCE COMPUTES AND NEVER MAKES.**
    ///
    /// ⚠ The threshold is **p = 0.001**, not 0.05, and the reason is the test estate rather than the
    /// statistics: this runs on every `cargo test`, so a 5 % false-alarm rate would make it flaky and
    /// the first response to a flaky gate is to weaken it.  A WRONG sampler overshoots by orders of
    /// magnitude (W5-1 measured 31–216× on the sibling traceback), so the power that matters is
    /// untouched.
    #[test]
    fn the_path_sampler_draws_from_the_density_it_reports() {
        let subtree = branch_ra();
        let (chi2, dof, cells, worst, total) = gof(&subtree, 4517, 60_000);
        // ⛔ NON-VACUITY: a near-deterministic draw would satisfy the χ² perfectly and prove nothing.
        assert!(cells >= 8, "only {cells} distinct paths — the χ² has no power");
        assert!(dof >= 4, "{dof} degrees of freedom after the expected≥5 cut");
        assert!(
            total > 0.95,
            "the visited paths carry only {total:.4} of the density's mass — the sampler is not \
             reaching its own support"
        );
        // The pointwise identity must hold too, or the χ² is measured against the wrong curve.
        assert!(worst < 1e-9, "sampler-vs-scorer worst |Δ| = {worst:.3e}");
        let crit = chi2_critical_p001(dof);
        assert!(
            chi2 < crit,
            "χ² = {chi2:.2} on {dof} dof exceeds the p=0.001 critical value {crit:.2} — SamplePaths \
             does not draw from the density it reports ({cells} paths, mass {total:.4})"
        );
        println!("SamplePaths GoF: χ²={chi2:.2} dof={dof} crit={crit:.2} cells={cells} mass={total:.4}");
    }

    /// ⛔ **The FIXTURE's discriminating property, pinned so the cell cannot quietly go vacuous.**
    ///
    /// The reference's whole reason for building a synthetic alignment is that a gap region needs
    /// unmatched residues on BOTH sides before the traceback has anything to decide.  Pin it two ways:
    /// the `(r, a)` branch must be RICH, and the `(r, b)` branch — one-sided everywhere — must be
    /// FORCED.  ✔ A single forced path on `(r, b)` is what the oracle fixtures look like everywhere,
    /// which is why they cannot serve this measurement at all.
    #[test]
    fn only_a_two_sided_gap_region_gives_the_traceback_a_decision() {
        let (_, _, rich, _, mass_rich) = gof(&branch_ra(), 99, 4_000);
        let (_, _, forced, _, mass_forced) = gof(&[make_branch_key(ROOT, 1)], 99, 4_000);
        assert_eq!(forced, 1, "the (r, b) branch is one-sided ⇒ exactly one path, saw {forced}");
        assert!((mass_forced - 1.0).abs() < 1e-9, "a forced path must carry mass 1, not {mass_forced}");
        assert!(rich >= 8, "the (r, a) branch must be rich, saw {rich} paths");
        println!("support: (r,a) {rich} paths mass {mass_rich:.4}; (r,b) {forced} path");
    }
}


#[cfg(test)]
mod branch_pick_tests {
    use super::*;

    fn bl(pairs: &[(Node, Node, f64)]) -> (Vec<BranchKey>, History) {
        let mut h = History {
            tree: Default::default(),
            branch_length: Default::default(),
            seq_len: Default::default(),
            seqs: Default::default(),
            pairwise: Default::default(),
        };
        for &(a, b, t) in pairs {
            let k = make_branch_key(a, b);
            h.tree.insert(k);
            h.branch_length.insert(k, t);
        }
        (canonical_sorted_branches(&h), h)
    }

    /// ⛔ `Uniform` must return `None` so the caller takes the HISTORICAL arithmetic verbatim.
    /// A "uniform weights vector" would be mathematically equal and is deliberately NOT what this
    /// returns: `pick_weighted_index` over equal weights is a different float computation from
    /// `floor(u * n)`, and a one-ULP disagreement at a bin edge is a different branch, i.e. a
    /// different chain.
    #[test]
    fn uniform_is_the_historical_path_not_an_equal_weights_vector() {
        let (bks, h) = bl(&[(0, 1, 0.1), (1, 2, 0.5)]);
        assert!(branch_pick_weights(BranchPick::Uniform, &bks, &h, 0.01).is_none());
        assert!(branch_pick_weights(BranchPick::SurvivalWeighted, &bks, &h, 0.01).is_some());
    }

    /// ★ The two non-uniform modes point in OPPOSITE directions, which is the whole reason both
    /// exist — and the test states which is which so a reader cannot mix them up.
    #[test]
    fn the_two_weightings_order_branches_oppositely() {
        let (bks, h) = bl(&[(0, 1, 0.01), (1, 2, 5.0)]); // bks[0] is the SHORT branch
        let surv = branch_pick_weights(BranchPick::SurvivalWeighted, &bks, &h, 1.0).unwrap();
        let opp = branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 1.0).unwrap();
        assert!(surv[0] > surv[1], "exp(-mu t) must favour the SHORT branch");
        assert!(opp[0] < opp[1], "1 - exp(-mu t) must favour the LONG branch");
    }

    /// ⚠ `1 - exp(-x)` cancels to EXACTLY zero for small `x`, which would give every short branch
    /// weight 0 and could make the whole vector sum to zero on a short-branch tree.  `-expm1(-x)`
    /// does not.  ✔ MEASURED: at `mu*t = 1e-18` the naive form is 0.0 and this one is ~1e-18.
    #[test]
    fn the_opportunity_weight_does_not_cancel_at_short_branches() {
        let (bks, h) = bl(&[(0, 1, 1e-18), (1, 2, 2e-18)]);
        let w = branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 1.0).unwrap();
        assert!(w[0] > 0.0 && w[1] > 0.0, "got {w:?}");
        assert_eq!(1.0f64 - (-1e-18f64).exp(), 0.0, "the naive form really does cancel");
    }

    /// ⛔ A weight vector summing to zero (or non-finite) must fall back to UNIFORM rather than
    /// panic or freeze the move.  Reachable: every branch length 0 under `IndelOpportunity`.
    #[test]
    fn a_degenerate_weight_vector_falls_back_to_uniform() {
        let (bks, h) = bl(&[(0, 1, 0.0), (1, 2, 0.0)]);
        assert!(branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 1.0).is_none());
    }

    /// The categorical draw covers every bin and respects the weights' ORDER.
    #[test]
    fn the_weighted_draw_is_a_proper_categorical() {
        let w = [1.0, 3.0, 0.0, 4.0];
        assert_eq!(pick_weighted_index(0.0, &w), 0);
        assert_eq!(pick_weighted_index(0.1, &w), 0);
        assert_eq!(pick_weighted_index(0.3, &w), 1);
        // a zero-weight bin is never selected
        for i in 0..=100 {
            assert_ne!(pick_weighted_index(i as f64 / 100.0, &w), 2);
        }
        assert_eq!(pick_weighted_index(0.999, &w), 3);
        assert_eq!(pick_weighted_index(1.0, &w), 3); // top-end round-off
    }

    /// ⛔⛔ THE DB ARGUMENT, made CHECKABLE rather than left in a comment.
    ///
    /// The selection density cancels in the Hastings ratio only because the weights depend on
    /// quantities a realign move leaves INVARIANT.  ✔ This asserts the invariance directly: the
    /// weights are a pure function of `branch_length`, so changing the ALIGNMENT (which is all a
    /// realign does) cannot move them.  A future weight that read a column count or a sequence
    /// length would fail here, which is the point.
    #[test]
    fn the_weights_are_invariant_under_everything_a_realign_changes() {
        let (bks, mut h) = bl(&[(0, 1, 0.3), (1, 2, 1.7), (2, 3, 0.05)]);
        let before = branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 0.9).unwrap();
        // a realign changes pairwise alignments and sequence lengths — never a branch length
        h.seq_len.insert(1, 42);
        h.pairwise.clear();
        let after = branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 0.9).unwrap();
        assert_eq!(before, after, "the weights must not see anything a realign mutates");
        // and a LENGTH change does move them, so the test is not vacuous
        h.branch_length.insert(bks[0], 9.0);
        let moved = branch_pick_weights(BranchPick::IndelOpportunity, &bks, &h, 0.9).unwrap();
        assert_ne!(before, moved);
    }
}
