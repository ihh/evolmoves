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
            let (column_nodes, leaf_residues, sroot) = column_peel_inputs(&h, col, root, &dir);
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
    alphabet: &[String], gaps_as_missing: bool, extended_obs: bool,
    leaf_names_pairs: &[(Node, String)],
) -> (String, String, String) {
    let leaf_names: FxHashMap<Node, String> = leaf_names_pairs.iter().cloned().collect();
    // ⛔⛔ THE TABLE MUST BE `run_mcmc_native`'s, AND THAT IS **TWO** BITS, NOT ONE.  The predicate
    //    is `run.rs`'s verbatim — `gaps_as_missing || extended_obs` — because B3 measured these as
    //    two INDEPENDENT conditions that each install the IUPAC CSR: the gaps-as-missing WILDCARD
    //    (`--electric-monk`) and an EXTENDED leaf index (a degenerate/IUPAC residue in the INPUT).
    //
    // ⛔ This read `gaps_as_missing` ALONE, and the comment that stood here asserted it "matches
    //    run_mcmc_native's" — a claim about another function that was simply false.  ✔ MEASURED:
    //    a codon fixture whose only unusual feature is one ambiguous codon (`TTN`) made the native
    //    emit **NaN** at 2 of 30 sites where the reference gives finite posterior means, while the
    //    SAME fixture with `TTN`→`TTT` is byte-identical on all three sidecars.  MECHANISM: an
    //    extended symbol handed to `ObsTable::legacy()` takes the `obs + c·bs` replication branch,
    //    which cannot expand it, so the leaf never lights up, the column scores `−∞` for EVERY rate
    //    category, and the posterior normalisation `lp − logSumExp(lp)` is `(−∞) − (−∞)` = NaN.
    //    ⚠ The BAND degrades gracefully to the full grid range, so `rate4site-lo`/`-hi` stayed
    //    byte-identical and only the MEAN went NaN — which is why this read as an owner-specific
    //    divergence rather than as one missing disjunct.
    let table = if gaps_as_missing || extended_obs {
        ObsTable::iupac(alphabet)
    } else {
        ObsTable::legacy()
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
        // NOT extracted to `column_peel_inputs`: this site needs the `present` SET downstream (the
        // pre-order child filter below), which the 3-tuple helper does not return.  Kept inline verbatim.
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

// ============================================================================
// ★★ W12 port of `ts/__tests__/ancestral.test.ts`.
//
// ✔ MEASURED: `sample_ancestral_sequences` has **ZERO test callers** — five production sites only
// (`state.rs` ×3, `topology/moves.rs`, `align/moves.rs`) — and `readouts.rs` had no `#[cfg(test)]`
// module at all. This is the Nielsen-2002 stochastic map: a Felsenstein peel followed by a DOWNWARD
// stochastic traceback, and it is what `--summed-out-msa`, the RASER shift report and the ancestral
// term operator all draw from.
//
// ⚠ The TS suite's `sampleAncestralColumn` has no Rust counterpart as a FUNCTION — the per-column body
// is inlined inside `sample_ancestral_sequences`. ⇒ the port drives the whole-sequence entry on
// single-column fixtures, which exercises the same code.
// ============================================================================
#[cfg(test)]
mod ancestral_sampling_tests {
    use super::*;
    use crate::numerics::rng::MersenneTwister;

    /// JC69 with unit expected rate: off-diagonal 1/3, diagonal −1.
    fn jc69() -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; 16];
        for i in 0..4 {
            for j in 0..4 {
                q[i * 4 + j] = if i == j { -1.0 } else { 1.0 / 3.0 };
            }
        }
        (q, vec![0.25; 4])
    }

    /// `P(i→j, t)` for the generator above, in CLOSED FORM.
    ///
    /// ★ This is what makes the test an independent check rather than a tautology: the reference
    /// shares no code with `build_felsenstein_params`/`ReversibleExp`. For JC69 the eigenvalue is
    /// `−4α` with `α = 1/3`, giving `P_ii = ¼ + ¾e^{−4t/3}` and `P_ij = ¼ − ¼e^{−4t/3}`.
    fn jc_p(i: usize, j: usize, t: f64) -> f64 {
        let e = (-4.0 * t / 3.0).exp();
        if i == j {
            0.25 + 0.75 * e
        } else {
            0.25 - 0.25 * e
        }
    }

    /// A one-column history: three leaves (0,1,2) under a single internal node 3.
    fn star(residues: [u32; 3], bl: [f64; 3]) -> HistoryData {
        HistoryData {
            edges: vec![[0, 3], [1, 3], [2, 3]],
            branch_length: vec![(0, 3, bl[0]), (1, 3, bl[1]), (2, 3, bl[2])],
            seq_len: vec![(0, 1), (1, 1), (2, 1), (3, 1)],
            seqs: vec![(0, vec![residues[0]]), (1, vec![residues[1]]), (2, vec![residues[2]])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 3, pairs: vec![[0, 0]] },
                PairwiseData { lo: 1, hi: 3, pairs: vec![[0, 0]] },
                PairwiseData { lo: 2, hi: 3, pairs: vec![[0, 0]] },
            ],
        }
    }

    /// **TS block: "empirical internal-node marginal matches the exact brute-force posterior".**
    ///
    /// ⛔ The decisive block. A traceback that drew from the PRIOR, or from the inside likelihood
    /// without the parent conditioning, still produces plausible ancestral sequences — it just samples
    /// the wrong distribution. Nothing downstream would notice.
    #[test]
    fn the_sampled_internal_state_matches_the_exact_posterior() {
        let (q, pi) = jc69();
        let residues = [0u32, 0, 1]; // A, A, C — an informative, non-uniform column
        let bl = [0.3f64, 0.3, 0.9];
        let d = star(residues, bl);
        let h = History::from_data(&d);

        // EXACT posterior over the internal node: P(s) ∝ π_s · Π_leaves P(s → r_leaf, t_leaf).
        let mut want = [0.0f64; 4];
        for (s, w) in want.iter_mut().enumerate() {
            *w = pi[s] * (0..3).map(|k| jc_p(s, residues[k] as usize, bl[k])).product::<f64>();
        }
        let z: f64 = want.iter().sum();
        for w in want.iter_mut() {
            *w /= z;
        }

        // Empirical, over independent draws.
        const N: usize = 20_000;
        let mut rng = MersenneTwister::new(12345);
        let mut got = [0usize; 4];
        for _ in 0..N {
            let anc = sample_ancestral_sequences(&h, &q, &pi, &ObsTable::default(), &mut rng);
            let s = anc.get(&3).expect("the internal node must be sampled")[0] as usize;
            got[s] += 1;
        }

        for s in 0..4 {
            let emp = got[s] as f64 / N as f64;
            // 5 standard errors — tight enough to catch a wrong distribution, loose enough not to be
            // a flaky gate at this N.
            let se = (want[s] * (1.0 - want[s]) / N as f64).sqrt().max(1e-4);
            assert!(
                (emp - want[s]).abs() < 5.0 * se,
                "state {s}: empirical {emp:.4} vs exact {:.4} (5se = {:.4}) — the traceback is not \
                 drawing from the posterior",
                want[s],
                5.0 * se
            );
        }

        // ⛔⛔ A SECOND FIXTURE WITH NON-UNIFORM π, AND IT IS NOT OPTIONAL. ✔ MEASURED: with JC69's
        //    uniform π, deleting `params.log_pi[s]` from the root draw subtracts a CONSTANT from every
        //    weight, which cancels in the normalisation — so the case above is structurally blind to a
        //    dropped prior and stays green against it. Only a non-uniform equilibrium can see it.
        //
        //    F81 (equal-input) is used because it keeps an independent CLOSED FORM at non-uniform π:
        //    `P_ii = π_i + (1−π_i)e^{−βt}`, `P_ij = π_j(1 − e^{−βt})`, with `β = 1/(1 − Σπ²)` for unit
        //    expected rate.
        {
            let pi_f = vec![0.1f64, 0.2, 0.3, 0.4];
            let beta = 1.0 / (1.0 - pi_f.iter().map(|p| p * p).sum::<f64>());
            let mut qf = vec![0.0f64; 16];
            for i in 0..4 {
                for j in 0..4 {
                    qf[i * 4 + j] = if i == j { -beta * (1.0 - pi_f[i]) } else { beta * pi_f[j] };
                }
            }
            let f81_p = |i: usize, j: usize, t: f64| {
                let e = (-beta * t).exp();
                if i == j { pi_f[i] + (1.0 - pi_f[i]) * e } else { pi_f[j] * (1.0 - e) }
            };
            let res2 = [3u32, 3, 0];
            let bl2 = [0.25f64, 0.25, 1.2];
            let h2 = History::from_data(&star(res2, bl2));

            let mut want2 = [0.0f64; 4];
            for (st, w) in want2.iter_mut().enumerate() {
                *w = pi_f[st] * (0..3).map(|k| f81_p(st, res2[k] as usize, bl2[k])).product::<f64>();
            }
            let z2: f64 = want2.iter().sum();
            for w in want2.iter_mut() {
                *w /= z2;
            }

            const N2: usize = 20_000;
            let mut rng2 = MersenneTwister::new(2024);
            let mut got2 = [0usize; 4];
            for _ in 0..N2 {
                let anc = sample_ancestral_sequences(&h2, &qf, &pi_f, &ObsTable::default(), &mut rng2);
                got2[anc[&3][0] as usize] += 1;
            }
            for st in 0..4 {
                let emp = got2[st] as f64 / N2 as f64;
                let se = (want2[st] * (1.0 - want2[st]) / N2 as f64).sqrt().max(1e-4);
                assert!(
                    (emp - want2[st]).abs() < 5.0 * se,
                    "F81 state {st}: empirical {emp:.4} vs exact {:.4} (5se {:.4})",
                    want2[st],
                    5.0 * se
                );
            }
            // ⛔ NON-VACUITY for THIS fixture specifically: the equilibrium must be far from uniform,
            //    or it degenerates back into the blind JC69 case.
            let pi_spread = pi_f.iter().cloned().fold(f64::MIN, f64::max)
                - pi_f.iter().cloned().fold(f64::MAX, f64::min);
            assert!(pi_spread > 0.2, "π spans only {pi_spread} — too flat to expose a dropped prior");
        }

        // ⛔ NON-VACUITY: the exact posterior must be FAR from uniform, or "matches" is satisfied by a
        //    sampler that ignores the data entirely. ✔ Measured: this fixture puts most mass on A.
        let spread = want.iter().cloned().fold(f64::MIN, f64::max) - want.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread > 0.3, "the exact posterior spans only {spread} — the fixture is uninformative");
        // …and the chain of inference must be sound: the modal state is the one the leaves support.
        let modal = (0..4).max_by(|&a, &b| want[a].partial_cmp(&want[b]).unwrap()).unwrap();
        assert_eq!(modal, 0, "the exact posterior's mode is not A, so the fixture is not what it claims");
    }

    /// **TS block: "observed leaves are sampled at their pinned residue" — ported as the STRONGER
    /// property the Rust entry actually provides.**
    ///
    /// ⛔ A leaf is DATA, not a latent: if the traceback re-drew leaves from their conditional,
    /// `--summed-out-msa` would be sampling over the observations themselves.
    ///
    /// ⚠ **MEASURED, and it is a real API difference from the reference:** TS `sampleAncestralColumn`
    /// returns a map over ALL present nodes, so the TS block has to CHECK that the leaf entries came
    /// back unchanged. Rust's whole-sequence entry returns **only the internal nodes** — ✔ measured,
    /// the result for a 3-leaf star is `{3}`, not `{0,1,2,3}` — so a leaf cannot be perturbed at all:
    /// it is never written. ⇒ asserted as "the key set is EXACTLY the non-leaf nodes", which implies
    /// the TS property and is not satisfiable by a function that silently drops a node.
    #[test]
    fn an_observed_leaf_is_returned_at_its_pinned_residue() {
        let (q, pi) = jc69();
        let residues = [2u32, 3, 1];
        let d = star(residues, [0.5f64, 0.5, 0.5]);
        let h = History::from_data(&d);
        let mut rng = MersenneTwister::new(7);
        let mut internal_seen = [false; 4];
        for _ in 0..200 {
            let anc = sample_ancestral_sequences(&h, &q, &pi, &ObsTable::default(), &mut rng);
            let mut keys: Vec<Node> = anc.keys().copied().collect();
            keys.sort_unstable();
            assert_eq!(keys, vec![3], "the key set is not exactly the internal nodes: {keys:?}");
            for leaf in 0u32..3 {
                assert!(anc.get(&leaf).is_none(), "leaf {leaf} was WRITTEN by the ancestral draw");
                // …and the history's own pinned residue is untouched.
                assert_eq!(h.seqs.get(&leaf).map(|v| v[0]), Some(residues[leaf as usize]));
            }
            internal_seen[anc[&3][0] as usize] = true;
        }
        // ⛔ NON-VACUITY: the INTERNAL node must actually vary, or "leaves are pinned" is being
        //    asserted by a function that pins everything.
        assert!(
            internal_seen.iter().filter(|b| **b).count() >= 2,
            "the internal node took only one value over 200 draws — nothing is being sampled"
        );
    }

    /// **TS block: "the column present-set covers all nodes".**
    ///
    /// Plus the properties the TS suite leaves implicit: every returned state is IN the alphabet, and
    /// the draw is a deterministic function of the RNG stream (same seed ⇒ same sequences), which is
    /// what makes a resumed chain reproducible.
    #[test]
    fn every_node_is_sampled_in_range_and_the_draw_is_seed_deterministic() {
        let (q, pi) = jc69();
        let d = star([0u32, 1, 2], [0.4f64, 0.6, 0.8]);
        let h = History::from_data(&d);

        let draw = |seed: u32| {
            let mut rng = MersenneTwister::new(seed);
            sample_ancestral_sequences(&h, &q, &pi, &ObsTable::default(), &mut rng)
        };
        let a = draw(99);
        // ⚠ Exactly the INTERNAL nodes — see the previous test for why this, and not "every node".
        assert_eq!(a.len(), 1, "the key set is not the internal nodes: {:?}", a.keys().collect::<Vec<_>>());
        for (node, seq) in &a {
            assert_eq!(seq.len(), 1, "node {node} got {} residues for a 1-column history", seq.len());
            assert!(seq[0] < 4, "node {node} sampled state {} outside the 4-letter alphabet", seq[0]);
        }
        let b = draw(99);
        assert_eq!(a, b, "the same seed produced different ancestral sequences");
        // ⛔ NON-VACUITY: a different seed must differ somewhere over repeated draws, or the "same
        //    seed" equality is trivial. Checked over several seeds since one draw may coincide.
        assert!(
            (0..40u32).any(|s| draw(s) != a),
            "no seed in 0..40 produced a different draw — the sampler is ignoring its RNG"
        );
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/rate4site.test.ts` (`\secref{rate4site}`).
    //
    // ✔ MEASURED: `grep '#[test]' rust/src/engine/readouts.rs` found nothing for this readout — the
    // whole Rate4Site surface was gated only by the differential native-CLI suite, which dies with the
    // TypeScript.
    // ========================================================================

    /// A 4-taxon DNA history over `n_cols` columns; `conserved` columns are identical across leaves and
    /// the rest are maximally varied.
    fn r4s_fixture(n_conserved: usize, n_varied: usize) -> HistoryData {
        let n = n_conserved + n_varied;
        let ung: Vec<[usize; 2]> = (0..n).map(|i| [i, i]).collect();
        let leaf = |offset: u32| -> Vec<u32> {
            (0..n).map(|c| if c < n_conserved { 0 } else { (offset + c as u32) % 4 }).collect()
        };
        HistoryData {
            edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            branch_length: vec![(0, 4, 0.4), (1, 4, 0.4), (2, 5, 0.4), (3, 5, 0.4), (4, 6, 0.3), (5, 6, 0.3)],
            seq_len: vec![(0, n), (1, n), (2, n), (3, n), (4, n), (5, n), (6, n)],
            seqs: vec![(0, leaf(0)), (1, leaf(1)), (2, leaf(2)), (3, leaf(3))],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 1, hi: 4, pairs: ung.clone() },
                PairwiseData { lo: 2, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 3, hi: 5, pairs: ung.clone() },
                PairwiseData { lo: 4, hi: 6, pairs: ung.clone() },
                PairwiseData { lo: 5, hi: 6, pairs: ung },
            ],
        }
    }

    fn jc(a: usize) -> (Vec<f64>, Vec<f64>) {
        let mut q = vec![0.0f64; a * a];
        for i in 0..a {
            for j in 0..a {
                q[i * a + j] = if i == j { -1.0 } else { 1.0 / (a as f64 - 1.0) };
            }
        }
        (q, vec![1.0 / a as f64; a])
    }

    /// **K = 1 IS THE ANCHOR: every site reports relative rate EXACTLY 1, with a degenerate band.**
    ///
    /// ⛔ With one rate category the posterior over categories is a point mass, so the posterior-mean
    /// relative rate is the single grid value — and the Yang grid at K = 1 is `[1.0]`. ⚠ EXACT, not
    /// approximate: this is the one configuration where the answer is a constant independent of the
    /// data, so any deviation is a defect in the weighting rather than in the model.
    #[test]
    fn at_one_rate_category_every_site_reports_exactly_rate_one() {
        let d = r4s_fixture(3, 3);
        let (q, pi) = jc(4);
        let out = engine_rate4site(&d, &q, &pi, 1, 1.0, &ObsTable::default());
        assert_eq!(out.len(), 6, "expected one row per column, got {}", out.len());
        for (c, &(mean, lo, hi)) in out.iter().enumerate() {
            assert!((mean - 1.0).abs() < 1e-12, "column {c}: mean {mean} != 1");
            assert!((lo - 1.0).abs() < 1e-12 && (hi - 1.0).abs() < 1e-12, "column {c}: band [{lo},{hi}]");
        }
    }

    /// **RECOVERY: conserved sites are SLOWER than variable ones, and every conserved site is slower
    /// than every variable one.**
    ///
    /// ⛔ The pairwise form is the one that carries content. "The mean conserved rate is below the mean
    /// variable rate" is satisfied by a readout that is mostly noise with a slight tilt; requiring a
    /// strict SEPARATION of the two groups is not.
    ///
    /// ⚠ And the grid mean is 1, so `r̄ < 1` for conserved and `> 1` for variable are absolute claims,
    /// not merely relative ones — a readout that reported every site at 1.0 would pass a comparison but
    /// fails these.
    #[test]
    fn conserved_sites_score_slower_than_variable_ones_and_the_groups_separate() {
        let (n_cons, n_var) = (4usize, 4usize);
        let d = r4s_fixture(n_cons, n_var);
        let (q, pi) = jc(4);
        let out = engine_rate4site(&d, &q, &pi, 4, 1.0, &ObsTable::default());
        assert_eq!(out.len(), n_cons + n_var);

        let cons: Vec<f64> = out[..n_cons].iter().map(|&(m, _, _)| m).collect();
        let var: Vec<f64> = out[n_cons..].iter().map(|&(m, _, _)| m).collect();
        for (i, &c) in cons.iter().enumerate() {
            assert!(c < 1.0, "conserved column {i} scored {c} ≥ 1");
            for (j, &v) in var.iter().enumerate() {
                assert!(c < v, "conserved column {i} ({c}) is not slower than variable column {j} ({v})");
            }
        }
        for (j, &v) in var.iter().enumerate() {
            assert!(v > 1.0, "variable column {j} scored {v} ≤ 1");
        }

        // The band brackets the mean, and is non-degenerate at K = 4.
        for (c, &(m, lo, hi)) in out.iter().enumerate() {
            assert!(lo <= m + 1e-12 && m <= hi + 1e-12, "column {c}: mean {m} outside [{lo},{hi}]");
        }
        assert!(out.iter().any(|&(_, lo, hi)| hi > lo + 1e-9), "every band is degenerate at K=4");

        // ⛔ NON-VACUITY: the readout must RESPOND to α. A smaller shape means more rate heterogeneity,
        //    so the conserved/variable spread must WIDEN — otherwise the grid is being ignored.
        let sharp = engine_rate4site(&d, &q, &pi, 4, 0.2, &ObsTable::default());
        let spread = |o: &[(f64, f64, f64)]| -> f64 {
            o[n_cons..].iter().map(|&(m, _, _)| m).fold(f64::NEG_INFINITY, f64::max)
                - o[..n_cons].iter().map(|&(m, _, _)| m).fold(f64::INFINITY, f64::min)
        };
        assert!(spread(&sharp) > spread(&out), "α = 0.2 did not widen the spread ({} vs {})", spread(&sharp), spread(&out));
    }
}
