//! Rate4Site readout, model-finder guide tree, calibration BioNJ helpers, ancestral-sequence sampling.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

/// Rate4Site (`\secref{rate4site}`) per-site posterior readout — PURE + DETERMINISTIC given the history +
/// `(K, α)`.  For each MSA column `c` and discretised-Γ rate category `k` (grid `yang_gamma_rates(K,α)`,
/// mean 1), `f_c(k) = ColumnLogProb(c | baseQ, BRANCH-LENGTHS·r_k)`: the per-category peel with the branch
/// lengths SCALED by `r_k` — NOT the generator.  This matches TS `rate4SitePosterior`'s path
/// (`precomputeFelsensteinParams(baseQ, scaleBranchLengths(bl, r_k))`) bit-for-bit — DISTINCT from the
/// generator-scaling +Γ path (`exp(λ·(t·r_k))` vs `exp((r_k·λ)·t)` round differently).  The per-column
/// empirical-Bayes posterior `p(k|c) ∝ (1/K)·f_c(k)` gives the posterior-mean relative rate
/// `r̄_c = Σ_k r_k p(k|c)` + the discrete central-95% band (`q=0.025`).  Returns one `(mean, lo, hi)` per
/// column IN `build_msa` ORDER (the TS readout is keyed by `colHash`; the gate matches by column index,
/// both iterating the same canonical BuildMSA order).  Single-class base Q only (the K categories ARE the
/// Γ grid), like TS `buildRate4SiteConfig`'s `getRepresentativeDense`.
pub fn engine_rate4site(
    d: &HistoryData, q_row_major: &[f64], pi: &[f64], gamma_k: usize, gamma_alpha: f64, table: &ObsTable,
) -> Vec<(f64, f64, f64)> {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        return Vec::new();
    }
    let a = pi.len();
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(&h, root, &dir, &post);
    let grid = crate::numerics::gamma::yang_gamma_rates(gamma_k, gamma_alpha); // length K, mean 1 (bit-identical to TS)
    let k = grid.len();
    let n_cols = msa.len();
    // f[col][k] = ColumnLogProb(col | baseQ, bl·r_k) — the per-category branch-scaled single-class peel.
    let mut f: Vec<Vec<f64>> = vec![vec![0.0; k]; n_cols];
    for (ki, &rk) in grid.iter().enumerate() {
        // Scaled-bl History clone (topology/pairwise/seqs unchanged — only branch_length scales by r_k, so
        // `build_felsenstein_params` eigensolves baseQ then computes `exp(λ·(t·r_k))`, matching TS).
        let mut hk = h.clone();
        for v in hk.branch_length.values_mut() {
            *v *= rk;
        }
        let (params, branch) = build_felsenstein_params(&hk, root, q_row_major, pi, table);
        let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        for (ci, col) in msa.iter().enumerate() {
            let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
            let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = h.seqs.get(&n) {
                    if pos < seq.len() {
                        leaf_residues.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot = subtree_root(&present, root, &dir);
            f[ci][ki] =
                column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch);
        }
    }
    // Per-column empirical-Bayes posterior-mean rate + central-95% band (uniform equal-area weights 1/K).
    let logw0 = (1.0 / k as f64).dln(); // ln(1/K) via det-math == TS Util.log(1/K)
    let mut out: Vec<(f64, f64, f64)> = Vec::with_capacity(n_cols);
    for fc in f.iter().take(n_cols) {
        let lp: Vec<f64> = fc.iter().map(|&x| logw0 + x).collect();
        let z = crate::numerics::math::log_sum_exp(&lp); // == TS mathutil.logSumExp (max-subtract, in-order reduce)
        let p: Vec<f64> = lp.iter().map(|&l| (l - z).dexp()).collect();
        let mut mean = 0.0f64;
        for kk in 0..k {
            mean += grid[kk] * p[kk];
        }
        let (lo, hi) = rate4site_band(&grid, &p, 0.025);
        out.push((mean, lo, hi));
    }
    out
}

/// CO-5c §A4 — the native Rate4Site trace-averaged report.  Port of the TS CLI's
/// `renderReport(rate4site sources, traceSamples)` (ts/cli/evolmoves.ts) over `result.sampledHistories
/// [abCut..]`: for each thinned post-burn-in sampled history compute [`engine_rate4site`] (per-column
/// mean/lo/hi) + the per-column coord key ([`column_coords_key`], == TS `colHash`), then trace-average
/// per key in FIRST-SEEN order (TS `siteQuantityRenderer`).  Returns the 3 `site-quantity` TSV contents
/// (rate_mean / rate_lo / rate_hi), each `site\t<label>\n` then rows `<i>\t<mean .6f>\n` — byte-identical
/// to the TS renderer (`lines.join('\n')+'\n'`).  §A4 T2.8: when `per_sample_alpha` is `Some` (a
/// `--gamma`/`--sample-gamma` run), the grid α for sample `i` is `per_sample_alpha[i]` (index-parallel to
/// `sampled`), matching TS `resolveGrid` reading `rates.gammaAlpha` off each sample's extra and IGNORING
/// the `--rate4site-alpha` CLI value; when `None` (+I-only or no mixture) the FIXED `gamma_alpha` is used
/// for every sample.  `gamma_k` is the grid class count (TS: model K under `--gamma`, else
/// `--rate4site-classes`).  `abCut` slicing is the caller's (slice `sampled` AND `per_sample_alpha`
/// together); the default run has `abCut=0` (auto-burn-in off) ⇒ all samples.
#[allow(clippy::too_many_arguments)]
pub fn engine_rate4site_report(
    sampled: &[HistoryRecord], q_row_major: &[f64], pi: &[f64], gamma_k: usize, gamma_alpha: f64,
    per_sample_alpha: Option<&[f64]>,
    alphabet: &[String], gaps_as_missing: bool, leaf_names_pairs: &[(Node, String)],
) -> (String, String, String) {
    let leaf_names: FxHashMap<Node, String> = leaf_names_pairs.iter().cloned().collect();
    // The ObsTable matches run_mcmc_native's: the IUPAC wildcard CSR for gaps-as-missing, else empty.
    let table = if gaps_as_missing {
        let (offsets, flat) = crate::iupac::obs_expansion_table_csr(alphabet);
        ObsTable { offsets, flat }
    } else {
        ObsTable { offsets: Vec::new(), flat: Vec::new() }
    };
    let mut order: Vec<String> = Vec::new();
    let mut idx: FxHashMap<String, usize> = FxHashMap::default();
    let (mut sum_mean, mut sum_lo, mut sum_hi, mut cnt): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i_s, rec) in sampled.iter().enumerate() {
        let hd = rec.to_history_data();
        // §A4 T2.8 — the per-sample SAMPLED α under a Γ mixture (TS resolveGrid), else the fixed grid α.
        let a = per_sample_alpha.map(|arr| arr[i_s]).unwrap_or(gamma_alpha);
        let vals = engine_rate4site(&hd, q_row_major, pi, gamma_k, a, &table);
        let keys = column_coords_keys_from_data(&hd, Some(&leaf_names));
        // vals and keys share the build_msa column order (both go through the same canonical peel) ⇒ aligned.
        for (key, &(m, lo, hi)) in keys.iter().zip(vals.iter()) {
            let i = *idx.entry(key.clone()).or_insert_with(|| {
                order.push(key.clone());
                sum_mean.push(0.0);
                sum_lo.push(0.0);
                sum_hi.push(0.0);
                cnt.push(0.0);
                order.len() - 1
            });
            sum_mean[i] += m;
            sum_lo[i] += lo;
            sum_hi[i] += hi;
            cnt[i] += 1.0;
        }
    }
    let render = |label: &str, sums: &[f64]| -> String {
        let mut s = format!("site\t{label}\n");
        for i in 0..order.len() {
            // `.toFixed(6)` ⇒ Rust `{:.6}` (6 fractional digits; generic posterior means ⇒ no tie ambiguity).
            s.push_str(&format!("{}\t{:.6}\n", i, sums[i] / cnt[i]));
        }
        s
    };
    (render("rate_mean", &sum_mean), render("rate_lo", &sum_lo), render("rate_hi", &sum_hi))
}

// ============================================================================
// Model-finder guide tree + per-column peel (F2.7) — engine-internal API.
//
// The model-finder sweep (`crate::analysis::model_finder`) fits a menu of substitution models × rate schemes on
// ONE shared BioNJ guide tree.  Building the guide + peeling per column needs the private `History` /
// `build_msa` / `build_felsenstein_params` / `subtree_root` machinery, so the guide context + the
// per-column log-sub readout live here; the pure orchestration (menu, golden-section, IC, render) is in
// `model_finder.rs`.  Port of `ts/fsa/bionj-history.ts bionjHistoryFromAlignedMSA` (assembly) + the
// model-finder `perColumnLogSub` / `constantColumnTable` / `msaColInputColumn` helpers.
// ============================================================================

/// `MIN_WARMSTART_BRANCH_LENGTH` — the BioNJ guide-tree branch-length floor (`ts/fsa/bionj-history.ts`).
pub(crate) const MF_MIN_WARMSTART_BRANCH_LENGTH: f64 = 1e-3;

/// Postorder (children-before-parent) traversal collecting INTERNAL nodes only — port of the
/// `postorderInternal` used in `bionjHistoryFromAlignedMSA`.  `dir_max` is the directed topology rooted at
/// the MAX-id root (the assembly root, matching TS `Children(n, tree, root=max)`).
pub(crate) fn mf_postorder_internal(dir_max: &crate::tree::Directed, root: Node, leaves: &FxHashSet<Node>) -> Vec<Node> {
    fn dfs(
        n: Node, dir: &crate::tree::Directed, leaves: &FxHashSet<Node>,
        visited: &mut FxHashSet<Node>, order: &mut Vec<Node>,
    ) {
        if !visited.insert(n) {
            return;
        }
        if let Some(kids) = dir.children.get(&n) {
            for &c in kids {
                dfs(c, dir, leaves, visited, order);
            }
        }
        if !leaves.contains(&n) {
            order.push(n);
        }
    }
    let mut order = Vec::new();
    let mut visited = FxHashSet::default();
    dfs(root, dir_max, leaves, &mut visited, &mut order);
    order
}

/// Port of `buildMSAFromColAssignments` (`ts/fsa/bionj-history.ts`): leaf columns from `col_assignments`
/// + Fitch-imputed internal-node presence → an MSA (`Vec<col: node→pos>`).  `internal_nodes` is the
/// internal postorder with the root appended (TS `[...internalOrder, root]`).
pub(crate) fn mf_build_msa_from_col_assignments(
    col_assignments: &[Vec<u32>], n_cols: u32, internal_nodes: &[Node], presence: &[Vec<bool>],
) -> Vec<FxHashMap<Node, usize>> {
    let mut msa: Vec<FxHashMap<Node, usize>> = vec![FxHashMap::default(); n_cols as usize];
    for (si, cols) in col_assignments.iter().enumerate() {
        for (k, &col) in cols.iter().enumerate() {
            msa[col as usize].insert(si as Node, k);
        }
    }
    let mut internal_pos = vec![0usize; internal_nodes.len()];
    for col in 0..n_cols as usize {
        for (ni, &node) in internal_nodes.iter().enumerate() {
            if presence[col][node as usize] {
                msa[col].insert(node, internal_pos[ni]);
                internal_pos[ni] += 1;
            }
        }
    }
    msa
}

/// Port of `MSALengths` (`ts/msa.ts`): per-node length = max(pos)+1 over the columns it appears in.
pub(crate) fn mf_msa_lengths(msa: &[FxHashMap<Node, usize>]) -> FxHashMap<Node, usize> {
    let mut lengths: FxHashMap<Node, usize> = FxHashMap::default();
    for col in msa {
        for (&node, &pos) in col {
            let prev = *lengths.get(&node).unwrap_or(&0);
            if pos + 1 > prev {
                lengths.insert(node, pos + 1);
            }
        }
    }
    lengths
}

/// Port of `GetPairwiseAlignmentMap` ∘ `GetPair` (`ts/history.ts` / `ts/msa.ts`): per branch `(lo,hi)`,
/// the pairs `[col[lo], col[hi]]` over columns where both are present (column order = loPos ascending ⇒
/// the canonical `[loPos, hiPos]`-sorted-by-loPos storage the engine `History.pairwise` expects).
pub(crate) fn mf_get_pairwise(msa: &[FxHashMap<Node, usize>], tree: &Tree) -> FxHashMap<BranchKey, Vec<[usize; 2]>> {
    let mut pw: FxHashMap<BranchKey, Vec<[usize; 2]>> = FxHashMap::default();
    for &b in tree.iter() {
        let (lo, hi) = parse_branch(b);
        let mut pairs: Vec<[usize; 2]> = Vec::new();
        for col in msa {
            if let (Some(&pl), Some(&ph)) = (col.get(&lo), col.get(&hi)) {
                pairs.push([pl, ph]);
            }
        }
        pw.insert(b, pairs);
    }
    pw
}

/// The shared model-finder guide context: the assembled BioNJ guide `History`, its canonical PEEL root
/// (`canonicalRoot`, DISTINCT from the max-id assembly root used for Fitch), the directed topology at
/// that root, and the reconstructed `BuildMSA` columns (shared across every candidate + rate).
pub struct MfGuide {
    pub(crate) h: History,
    pub(crate) root: Node,
    pub(crate) dir: crate::tree::Directed,
    pub(crate) msa: Vec<Vec<(Node, usize)>>,
}

/// Assemble the BioNJ guide-tree context from an aligned MSA — port of `bionjHistoryFromAlignedMSA`:
/// `distances_from_msa` (SUBS-ONLY ML τ, `useIndels=false`, sparse-overlap fallback 3/10.0) → `bionj` →
/// branch-length floor → `fitch_presence` (at the MAX-id root) → History assembly → `build_msa` (at the
/// CANONICAL root).  `qsub_rows`/`pi` are the shared reference generator for the distance step (cancels
/// from the ranking).  Mirrors the TS indel defaults `λ=μ=0.03, r=0.5`.
pub fn mf_build_guide(
    sequences: &[Vec<u32>], col_assignments: &[Vec<u32>], n_cols: u32, names: &[String],
    lambda: f64, mu: f64, r: f64, qsub_rows: &[Vec<f64>], pi: &[f64],
) -> MfGuide {
    let n_seqs = sequences.len();

    // ----- Step B: distances (TS defaults: τ0=1.0, 5 NR iters, subs-only, sparse-overlap fallback) -----
    let dist = crate::fsa::distance::distances_from_msa(
        sequences, col_assignments, n_cols, lambda, mu, r, qsub_rows, pi, 1.0, 5,
        /*use_indels=*/ false,
        crate::fsa::distance::DEFAULT_MIN_ALIGNED_SITES,
        crate::fsa::distance::DEFAULT_FALLBACK_DISTANCE,
    );

    // ----- Step C: BioNJ + branch-length floor -----
    let built = crate::fsa::bionj::bionj(&dist.d, names);
    let tree: Tree = built.tree;
    let mut branch_length: FxHashMap<BranchKey, f64> = FxHashMap::default();
    for (&bk, &bl) in built.branch_lengths.iter() {
        branch_length.insert(bk, if bl < MF_MIN_WARMSTART_BRANCH_LENGTH { MF_MIN_WARMSTART_BRANCH_LENGTH } else { bl });
    }

    // ----- Step D: Fitch parsimony for internal-node presence (at the MAX-id assembly root) -----
    let all_nodes = get_tree_nodes(&tree);
    let leaf_nodes: Vec<Node> = (0..n_seqs as Node).collect();
    let leaf_set: FxHashSet<Node> = leaf_nodes.iter().copied().collect();
    let root_max: Node = all_nodes.iter().copied().max().unwrap_or(0);
    let dir_max = directed_topology(&tree, root_max);
    let internal_order = mf_postorder_internal(&dir_max, root_max, &leaf_set);

    let mut leaf_presence: Vec<Vec<bool>> = vec![vec![false; n_seqs]; n_cols as usize];
    for (si, cols) in col_assignments.iter().enumerate() {
        for &col in cols {
            leaf_presence[col as usize][si] = true;
        }
    }
    let fitch = crate::fsa::fitch::fitch_presence(&leaf_presence, &leaf_nodes, &internal_order, &tree, root_max);

    // ----- Assemble History -----
    let mut internal_with_root = internal_order.clone();
    internal_with_root.push(root_max);
    let assembly_msa = mf_build_msa_from_col_assignments(col_assignments, n_cols, &internal_with_root, &fitch.presence);

    let mut seqs: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    for si in 0..n_seqs {
        seqs.insert(si as Node, sequences[si].clone());
    }
    let mut seq_len = mf_msa_lengths(&assembly_msa);
    for &n in &all_nodes {
        seq_len.entry(n).or_insert(0);
    }
    let pairwise = mf_get_pairwise(&assembly_msa, &tree);

    let h = History { tree, branch_length, seq_len, seqs, pairwise };

    // Peel root = CANONICAL root (model-finder `guideRoot`), NOT the max-id assembly root.
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(&h, root, &dir, &post);
    MfGuide { h, root, dir, msa }
}

/// calibrate-weights (I7) — the BioNJ warm-start History for a REFERENCE fixture, as the canonical
/// [`HistoryData`] (`run_mcmc_native`'s input form).  Port of `referenceFixture` →
/// `bionjHistoryFromAlignedMSA` (`ts/calibrate-weights.ts`): reuses [`mf_build_guide`] (the general
/// distances→BioNJ→Fitch pipeline, which takes the fixture's own model params), then serializes the
/// guide `History` with the SAME canonical ordering as `serialize_history_record` (edges sorted; pairwise/
/// seq_len/seqs sorted by (lo,hi)/node).
pub fn calib_bionj_history_data(
    sequences: &[Vec<u32>], col_assignments: &[Vec<u32>], n_cols: u32, names: &[String],
    lambda: f64, mu: f64, r: f64, qsub_rows: &[Vec<f64>], pi: &[f64],
) -> HistoryData {
    let guide = mf_build_guide(sequences, col_assignments, n_cols, names, lambda, mu, r, qsub_rows, pi);
    let h = &guide.h;
    let mut edges: Vec<[Node; 2]> = h.tree.iter().map(|&bk| { let (a, b) = parse_branch(bk); [a, b] }).collect();
    edges.sort_unstable();
    let mut branch_length: Vec<(Node, Node, f64)> =
        h.branch_length.iter().map(|(&bk, &bl)| { let (lo, hi) = parse_branch(bk); (lo, hi, bl) }).collect();
    branch_length.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let mut seq_len: Vec<(Node, usize)> = h.seq_len.iter().map(|(&n, &l)| (n, l)).collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);
    let mut seqs: Vec<(Node, Vec<u32>)> = h.seqs.iter().map(|(&n, v)| (n, v.clone())).collect();
    seqs.sort_unstable_by_key(|&(n, _)| n);
    let mut pairwise: Vec<PairwiseData> =
        h.pairwise.iter().map(|(&bk, p)| { let (lo, hi) = parse_branch(bk); PairwiseData { lo, hi, pairs: p.clone() } }).collect();
    pairwise.sort_unstable_by_key(|p| (p.lo, p.hi));
    HistoryData { edges, branch_length, seq_len, seqs, pairwise }
}

/// calibrate-weights (I7) — the leaf-id bipartition (RF split) set of a sampled topology, from a
/// [`HistoryRecord`]'s `edges`.  A pub wrapper over the private [`bipartitions_leaf_id`] so the
/// `calibrate_weights` module can build the topo-only [`crate::analysis::trace_diag::HistSig`] for the
/// topology trace-ESS / distinct-count / RF-ESJD metrics (the aln half is unused there).
pub fn calib_topo_bipartitions(edges: &[[Node; 2]]) -> FxHashSet<String> {
    let mut tree: Tree = FxHashSet::default();
    for e in edges {
        tree.insert(make_branch_key(e[0], e[1]));
    }
    bipartitions_leaf_id(&tree)
}

impl MfGuide {
    /// Number of reconstructed guide-MSA columns (= the sweep's sample size `n`).
    pub fn n_cols(&self) -> usize {
        self.msa.len()
    }

    /// Per-column substitution log-likelihood at a scalar rate multiplier `rate` (branch lengths × rate),
    /// under dense generator `q_row_major`/`pi` — port of model-finder `perColumnLogSub`.  Iterates the
    /// shared `BuildMSA` columns, so the returned vector is parallel to `constant_column_table`.
    pub fn per_column_log_sub(&self, q_row_major: &[f64], pi: &[f64], rate: f64) -> Vec<f64> {
        let a = pi.len();
        let mut hk = self.h.clone();
        for v in hk.branch_length.values_mut() {
            *v *= rate;
        }
        let table = ObsTable::default(); // canonical residues (no IUPAC) → legacy block replication
        let (params, branch) = build_felsenstein_params(&hk, self.root, q_row_major, pi, &table);
        let mut scratch = FelsensteinProbspaceScratch::new(params.n_nodes, a);
        let mut out = Vec::with_capacity(self.msa.len());
        for col in &self.msa {
            let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
            let present: FxHashSet<Node> = column_nodes.iter().copied().collect();
            let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
            for &(n, pos) in col {
                if let Some(seq) = self.h.seqs.get(&n) {
                    if pos < seq.len() {
                        leaf_residues.push((n, seq[pos] as u8));
                    }
                }
            }
            let sroot = subtree_root(&present, self.root, &self.dir);
            out.push(column_log_prob_probspace(&params, &branch, &column_nodes, &leaf_residues, sroot, &mut scratch));
        }
        out
    }

    /// Per-column constant-site table — port of model-finder `constantColumnTable`.  `out[c]` = the shared
    /// leaf residue if every present leaf (`node < n_taxa`) in column `c` carries the same residue, `-2` if
    /// no leaf constrains it, `-1` if the column varies.
    pub fn constant_column_table(&self, n_taxa: usize) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.msa.len());
        for col in &self.msa {
            let mut sym: i32 = -1;
            let mut constant = true;
            for &(node, pos) in col {
                if (node as usize) >= n_taxa {
                    continue;
                }
                let s = match self.h.seqs.get(&node) {
                    Some(seq) if pos < seq.len() => seq[pos] as i32,
                    _ => continue,
                };
                if sym == -1 {
                    sym = s;
                } else if sym != s {
                    constant = false;
                    break;
                }
            }
            out.push(if !constant { -1 } else if sym == -1 { -2 } else { sym });
        }
        out
    }

    /// Per-column INPUT-alignment column index — port of `msaColInputColumn` (for the partition path): the
    /// first present leaf's `col_assignments[si][pos]`.  `Err` if a column has no leaf residue.
    pub fn col_input_columns(&self, n_taxa: usize, col_assignments: &[Vec<u32>]) -> Result<Vec<usize>, String> {
        let mut out = Vec::with_capacity(self.msa.len());
        for col in &self.msa {
            let mut found: Option<usize> = None;
            for &(node, pos) in col {
                if (node as usize) < n_taxa {
                    found = Some(col_assignments[node as usize][pos] as usize);
                    break;
                }
            }
            match found {
                Some(c) => out.push(c),
                None => return Err("msaColInputColumn: guide-MSA column has no leaf residue (cannot assign a partition)".into()),
            }
        }
        Ok(out)
    }
}

/// The discrete central-(1−2q) credibility band of a category posterior `p` over ASCENDING `grid` (port of
/// TS `rate4site.ts rateBand`): `lo` = the smallest rate whose cumulative mass ≥ `q`, `hi` = the smallest
/// ≥ `1−q`; defaults `grid[0]`/`grid[last]`.  At `K=1` both collapse to the single rate.
pub(crate) fn rate4site_band(grid: &[f64], p: &[f64], q: f64) -> (f64, f64) {
    let q_hi = 1.0 - q;
    let mut cum = 0.0f64;
    let mut lo = grid[0];
    let mut hi = grid[grid.len() - 1];
    let (mut lo_set, mut hi_set) = (false, false);
    for kk in 0..grid.len() {
        cum += p[kk];
        if !lo_set && cum >= q {
            lo = grid[kk];
            lo_set = true;
        }
        if !hi_set && cum >= q_hi {
            hi = grid[kk];
            hi_set = true;
        }
    }
    (lo, hi)
}

/// Draw an index from unnormalised LOG-weights, TS `ts/ancestral.ts drawCatLog` convention — DISTINCT from
/// `draw_categorical_log` (which ports CAT's `drawCategoricalLog`): subtract the RAW max `mx`, form
/// `Z=Σexp(w-mx)`, draw `u = rng()·Z`, subtract `exp(w-mx)` until `u<=0`.  Same distribution + ONE rng
/// draw as the normalised variant, but a DIFFERENT float path (u scaled by the raw Z, partial sums of
/// `exp(w-mx)`) ⇒ a boundary pick can diverge ⇒ a dedicated fn is bit-REQUIRED.  det-math `.dexp()`.
pub(crate) fn draw_cat_log_ancestral(log_w: &[f64], rng: &mut MersenneTwister) -> usize {
    let mut mx = f64::NEG_INFINITY;
    for &w in log_w {
        if w > mx {
            mx = w;
        }
    }
    let mut z = 0.0f64;
    for &w in log_w {
        z += (w - mx).dexp();
    }
    let mut u = rng.random() * z;
    for (i, &w) in log_w.iter().enumerate() {
        u -= (w - mx).dexp();
        if u <= 0.0 {
            return i;
        }
    }
    log_w.len() - 1
}

/// Sample internal-node ancestral residues for a history from the EXACT joint posterior given the leaf
/// observations + tree + (single-class) substitution model: Felsenstein peel (the LOG-space per-node
/// inside CLV via `column_log_profile_into`, bit-identical to TS `computeFelsensteinMatrix`) + downward
/// stochastic traceback (TS `sampleAncestralColumn`: the column's subtree-root ∝ `π·inside`, then
/// pre-order each present child ∝ `branch·inside` WITHIN the parent's block).  Returns node → residue per
/// present column (INTERNAL nodes only; leaf residues are observed).  Port of TS `sampleAncestralSequences`
/// (`ts/ancestral.ts`); SINGLE-class base Q only (mixture/+Γ ancestral DEFERRED-BY-NAME — needs the
/// augmented (class,residue) draw + the mixture params).  Consumes rng in the exact TS draw order
/// (root draw, then the stack-LIFO pre-order, children in canonical `children_of` order, each sampled
/// BEFORE push) via `draw_cat_log_ancestral`.
pub(crate) fn sample_ancestral_sequences(
    h: &History, q_row_major: &[f64], pi: &[f64], table: &ObsTable, rng: &mut MersenneTwister,
) -> FxHashMap<Node, Vec<u32>> {
    let mut cols: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    if h.tree.is_empty() {
        return cols;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(h, root, &dir, &post);
    let (params, _branch) = build_felsenstein_params(h, root, q_row_major, pi, table);
    let a = params.alphabet_size; // full augmented dim (= A for single-class)
    let bs = params.block_size; // per-class block (= A for single-class)
    let mut scratch = FelsensteinScratch::new(params.n_nodes, a);
    let leaf_set: FxHashSet<Node> = h.seqs.keys().copied().collect();
    for col in &msa {
        let present: FxHashSet<Node> = col.iter().map(|&(n, _)| n).collect();
        let column_nodes: Vec<Node> = col.iter().map(|&(n, _)| n).collect();
        let mut leaf_residues: Vec<(Node, u8)> = Vec::new();
        for &(n, pos) in col {
            if let Some(seq) = h.seqs.get(&n) {
                if pos < seq.len() {
                    leaf_residues.push((n, seq[pos] as u8));
                }
            }
        }
        let sub_root = subtree_root(&present, root, &dir);
        // Per-node LOG inside CLV into scratch.matrix[node*a + s] (== TS computeFelsensteinMatrix).
        column_log_profile_into(&params, &column_nodes, &leaf_residues, sub_root, &mut scratch);
        // Subtree-root draw ∝ logPi[s] + fels[subRoot][s] over all augmented symbols.
        let root_base = sub_root as usize * a;
        let mut root_w: Vec<f64> = Vec::with_capacity(a);
        for s in 0..a {
            root_w.push(params.log_pi[s] + scratch.matrix[root_base + s]);
        }
        let mut sampled: FxHashMap<Node, usize> = FxHashMap::default();
        sampled.insert(sub_root, draw_cat_log_ancestral(&root_w, rng));
        // Pre-order downward: stack-LIFO; children in canonical `children_of` order; each child SAMPLED
        // (within the parent's block — block-diagonal ⇒ same site-class) BEFORE being pushed.
        let mut stack = vec![sub_root];
        while let Some(node) = stack.pop() {
            let parent_sym = sampled[&node];
            let b = parent_sym / bs;
            let p_local = parent_sym - b * bs;
            for &child in &params.children_of[node as usize] {
                if !present.contains(&child) {
                    continue;
                }
                let lbm = &params.log_branch_matrix_per_child[child as usize];
                let child_base = child as usize * a;
                let row_base = b * bs * bs + p_local * bs; // block-packed row for parent p_local in block b
                let mut w: Vec<f64> = Vec::with_capacity(bs);
                for k in 0..bs {
                    w.push(lbm[row_base + k] + scratch.matrix[child_base + b * bs + k]);
                }
                let cs = b * bs + draw_cat_log_ancestral(&w, rng);
                sampled.insert(child, cs);
                stack.push(child);
            }
        }
        // Collect internal-node residues (aug % block_size) in build_msa column order — iterate the
        // column's present nodes in a DETERMINISTIC order (column_nodes), skipping observed leaves.
        for &node in &column_nodes {
            if leaf_set.contains(&node) {
                continue;
            }
            if let Some(&aug) = sampled.get(&node) {
                cols.entry(node).or_default().push((aug % bs) as u32);
            }
        }
    }
    cols
}
