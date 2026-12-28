//! Post-run readouts: trace diagnostics (tree height/length) + the F4.3 posterior-predictive check.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// --- §I1-WIRE trace diagnostics: ports of ts/diagnostics.ts treeHeight / totalTreeLength /
// totalAlignmentLength, for the native binary's `--trace` TSV (the per-thinned-sample rows). ---

/// Port of `ts/diagnostics.ts treeHeight`: the longest WEIGHTED root-to-leaf path, BFS from the root
/// (= `Math.max(...nodes)`, the max node id = `canonical_root`), undirected adjacency, per-edge length
/// `branchLength.get(bk) || 0`.  Order-independent (a tree ⇒ each node has a unique distance from root),
/// so the FxHashMap/FxHashSet iteration order does not affect the result.
pub(crate) fn trace_tree_height(h: &History) -> f64 {
    let nodes = get_tree_nodes(&h.tree);
    if nodes.is_empty() {
        return 0.0;
    }
    let root = *nodes.iter().max().unwrap(); // TS `Math.max(...nodes)`
    let mut adj: FxHashMap<Node, Vec<(Node, f64)>> = FxHashMap::default();
    for &bk in h.tree.iter() {
        let (u, v) = parse_branch(bk);
        let len = *h.branch_length.get(&bk).unwrap_or(&0.0);
        adj.entry(u).or_default().push((v, len));
        adj.entry(v).or_default().push((u, len));
    }
    let mut max_dist = 0.0f64;
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    let mut queue: std::collections::VecDeque<(Node, f64)> = std::collections::VecDeque::new();
    visited.insert(root);
    queue.push_back((root, 0.0));
    while let Some((node, dist)) = queue.pop_front() {
        if dist > max_dist {
            max_dist = dist;
        }
        if let Some(neigh) = adj.get(&node) {
            for &(nb, len) in neigh {
                if visited.insert(nb) {
                    queue.push_back((nb, dist + len));
                }
            }
        }
    }
    max_dist
}

/// Port of `ts/diagnostics.ts totalTreeLength`: the sum of all branch lengths.  Summed in CANONICAL
/// ascending-BranchKey order (deterministic + ledger-reproducible — the #12 discipline), so the native
/// trace is build-order-independent and native == wasm bit-for-bit.  (TS sums in `branchLength` Map
/// insertion order; a byte-match to the TS CLI trace would need TS canonicalised too — a capstone item.)
pub(crate) fn trace_total_tree_length(h: &History) -> f64 {
    let mut keys: Vec<BranchKey> = h.branch_length.keys().copied().collect();
    keys.sort_unstable();
    let mut total = 0.0f64;
    for bk in keys {
        total += h.branch_length[&bk];
    }
    total
}

/// Port of `ts/diagnostics.ts totalAlignmentLength`: the number of MSA columns = `BuildMSA(history).length`.
pub(crate) fn trace_alignment_length(h: &History) -> usize {
    if h.tree.is_empty() {
        return 0;
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    build_msa(h, root, &dir, &post).len()
}

// ============================================================================================
// F4.3 posterior-predictive check — port of `ts/postproc/posterior-predictive.ts`
// (`posteriorPredictiveCheck` + `DEFAULT_SUMMARIES` + `renderPosteriorPredictiveTSV`).  Draws K
// samples from a posterior trace, simulates a fresh history from each via `SimulateHistory`
// (reusing the sample's tree + branch lengths + the model params), computes 7 summary statistics
// on both the observed data and every simulated history, and reports two-sided Bayesian p-values +
// posterior median + 95% CI per statistic.  The simulate branch-visit (rng-draw) order per sample is
// `ordered_edges` = the sample's `#=GF NH` Newick parse order (= TS `parseStockholm` tree-Set order).
// ============================================================================================

/// One posterior-trace sample for pp: the tree in Newick-parse (TS tree-Set insertion) order + its
/// branch lengths + root.  The sample's own alignment is NOT needed — SimulateHistory re-draws a
/// fresh dataset from tree+lengths+params alone (TS `SimulateHistory(rng, tree, bl, root, …, params)`).
pub struct PpSample {
    pub ordered_edges: Vec<[Node; 2]>,
    pub bl: Vec<(Node, Node, f64)>,
    pub root: Node,
    /// Issue #46 -- the model parameters THIS replicate's posterior draw was scored under, decoded
    /// from its `#=GF param.<slot>` block. `None` = the record carried no parameter slots, so the
    /// base `-m` model is used (an older trace, or a chain with nothing sampled).
    ///
    /// ★ Carried ON the sample rather than in a parallel array: a per-sample vector could fall out
    /// of step with `samples` and silently simulate replicate i under replicate j's parameters,
    /// which is a variant of the very bug this field exists to fix. Here that is unrepresentable.
    pub params: Option<crate::analysis::sample_params::PpParams>,
}

/// The 7 `DEFAULT_SUMMARIES`, IN TS Record-key order (the TSV emits in this exact order):
/// alignmentLength, totalTreeLength, treeHeight, meanLeafLength, gapColumnFraction,
/// meanPairwiseIdentity, indelLengthMean.
pub(crate) const PP_STAT_NAMES: [&str; 7] = [
    "alignmentLength",
    "totalTreeLength",
    "treeHeight",
    "meanLeafLength",
    "gapColumnFraction",
    "meanPairwiseIdentity",
    "indelLengthMean",
];

/// Compute the 7 summary statistics on one history, in `PP_STAT_NAMES` order.  Mirrors the TS
/// `DEFAULT_SUMMARIES` closures exactly (leaves = `h.seqs` keys; MSA via `build_msa`; `treeHeight` =
/// BFS max root-to-node distance from the max-id root).
pub(crate) fn pp_summary_stats(d: &HistoryData) -> [f64; 7] {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        // TS: alignmentLength/totalTreeLength 0; treeHeight 0; meanLeafLength 0 (no seqs);
        // gapColumnFraction 0 (empty msa); meanPairwise/indel 0 (<2 leaves).
        let mll = {
            let ls: Vec<usize> = h.seqs.values().map(|s| s.len()).collect();
            if ls.is_empty() { 0.0 } else { ls.iter().sum::<usize>() as f64 / ls.len() as f64 }
        };
        return [0.0, 0.0, 0.0, mll, 0.0, 0.0, 0.0];
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let msa = build_msa(&h, root, &dir, &post);

    // alignmentLength
    let alignment_length = msa.len() as f64;

    // totalTreeLength — Σ branch lengths (toFixed(6)-immune to f64 reassociation).
    let total_tree_length: f64 = d.branch_length.iter().map(|&(_, _, l)| l).sum();

    // treeHeight — BFS from max-id root, max cumulative distance (order-independent max).
    let tree_height = {
        let mut adj: FxHashMap<Node, Vec<(Node, f64)>> = FxHashMap::default();
        for (&bk, &len) in &h.branch_length {
            let (u, v) = parse_branch(bk);
            adj.entry(u).or_default().push((v, len));
            adj.entry(v).or_default().push((u, len));
        }
        let mut max_dist = 0.0_f64;
        let mut visited: FxHashSet<Node> = FxHashSet::default();
        let mut queue: std::collections::VecDeque<(Node, f64)> = std::collections::VecDeque::new();
        visited.insert(root);
        queue.push_back((root, 0.0));
        while let Some((node, dist)) = queue.pop_front() {
            if dist > max_dist { max_dist = dist; }
            if let Some(ns) = adj.get(&node) {
                for &(nb, len) in ns {
                    if !visited.contains(&nb) {
                        visited.insert(nb);
                        queue.push_back((nb, dist + len));
                    }
                }
            }
        }
        max_dist
    };

    // meanLeafLength — mean of leaf (= h.seqs) sequence lengths.
    let mean_leaf_length = {
        let ls: Vec<usize> = h.seqs.values().map(|s| s.len()).collect();
        if ls.is_empty() { 0.0 } else { ls.iter().sum::<usize>() as f64 / ls.len() as f64 }
    };

    // Leaves (= h.seqs keys) sorted ascending (TS `Array.from(h.seqs.keys()).sort((a,b)=>a-b)`).
    let mut leaves: Vec<Node> = h.seqs.keys().copied().collect();
    leaves.sort_unstable();
    let total_leaves = leaves.len();

    // Per-column node→pos maps (TS `col.has(n)` / `col.get(n)`).
    let col_maps: Vec<FxHashMap<Node, usize>> = msa
        .iter()
        .map(|col| col.iter().copied().collect::<FxHashMap<Node, usize>>())
        .collect();

    // gapColumnFraction — fraction of columns missing ≥1 leaf.
    let gap_column_fraction = if msa.is_empty() {
        0.0
    } else {
        let mut n_gappy = 0usize;
        for cm in &col_maps {
            let n_leaves = cm.keys().filter(|n| h.seqs.contains_key(n)).count();
            if n_leaves < total_leaves { n_gappy += 1; }
        }
        n_gappy as f64 / msa.len() as f64
    };

    // meanPairwiseIdentity + indelLengthMean — over sorted leaf pairs.
    let (mean_pairwise_identity, indel_length_mean) = if leaves.len() < 2 || msa.is_empty() {
        (0.0, 0.0)
    } else {
        let mut tot_sum = 0.0_f64;
        let mut tot_pairs = 0usize;
        let mut blocks: Vec<usize> = Vec::new();
        for i in 0..leaves.len() {
            for j in (i + 1)..leaves.len() {
                let a = leaves[i];
                let b = leaves[j];
                let sa = h.seqs.get(&a).unwrap();
                let sb = h.seqs.get(&b).unwrap();
                let mut aligned = 0usize;
                let mut matches = 0usize;
                let mut run_len = 0usize;
                for cm in &col_maps {
                    let has_a = cm.get(&a);
                    let has_b = cm.get(&b);
                    // identity: both present
                    if let (Some(&pa), Some(&pb)) = (has_a, has_b) {
                        aligned += 1;
                        if sa[pa] == sb[pb] { matches += 1; }
                    }
                    // indel block: exactly one present (gap in the other)
                    let gap = has_a.is_some() != has_b.is_some();
                    if gap {
                        run_len += 1;
                    } else if run_len > 0 {
                        blocks.push(run_len);
                        run_len = 0;
                    }
                }
                if run_len > 0 { blocks.push(run_len); }
                if aligned > 0 {
                    tot_sum += matches as f64 / aligned as f64;
                    tot_pairs += 1;
                }
            }
        }
        let mpi = if tot_pairs == 0 { 0.0 } else { tot_sum / tot_pairs as f64 };
        let ilm = if blocks.is_empty() {
            0.0
        } else {
            blocks.iter().sum::<usize>() as f64 / blocks.len() as f64
        };
        (mpi, ilm)
    };

    [
        alignment_length,
        total_tree_length,
        tree_height,
        mean_leaf_length,
        gap_column_fraction,
        mean_pairwise_identity,
        indel_length_mean,
    ]
}

/// Port of TS `quantile(sorted, q)` — linear interpolation on the sorted sample.
pub(crate) fn pp_quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (sorted.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
    }
}

/// Per-statistic posterior-predictive result (TS `PosteriorPredictiveSummary` projected to the
/// reported scalars), in `PP_STAT_NAMES` order.  Fed to both renderers.
pub struct PpResult {
    pub observed: [f64; 7],
    pub median: [f64; 7],
    pub ci_lo: [f64; 7],
    pub ci_hi: [f64; 7],
    pub p_value: [f64; 7],
}

/// Run the posterior-predictive check — the native compute entry for `evolmoves posterior-predictive`.
/// `k_arg == 0` ⇒ use all samples (else min(k_arg, n)).  `max_leaf_length == 0` ⇒ no cap (else the
/// rejection-resample cap, TS default 500).
#[allow(clippy::too_many_arguments)]
pub fn posterior_predictive(
    observed: &HistoryData,
    samples: &[PpSample],
    lambda: f64,
    mu: f64,
    r: f64,
    q_row_major: &[f64],
    pi: &[f64],
    seed: u32,
    k_arg: usize,
    max_leaf_length: usize,
) -> PpResult {
    let n = samples.len();
    assert!(n > 0, "posteriorPredictiveCheck: empty posterior");
    let k = if k_arg > 0 { k_arg.min(n) } else { n };

    let observed_stats = pp_summary_stats(observed);

    // One rng for the whole run (TS `mersenneTwisterRNG(seed)`), consumed in sample order.
    let mut rng = crate::numerics::rng::MersenneTwister::new(seed);
    let cap = if max_leaf_length > 0 { Some(max_leaf_length) } else { None };

    // simulated[stat][sampleIdx]
    let mut simulated: Vec<Vec<f64>> = vec![Vec::with_capacity(k); 7];
    for sample in samples.iter().take(k) {
        let mut bl: FxHashMap<BranchKey, f64> = FxHashMap::default();
        for &(a, b, l) in &sample.bl {
            bl.insert(make_branch_key(a, b), l);
        }
        // Issue #46: simulate from THIS draw's parameters when the trace recorded them, else the
        // base `-m` model. Binding them per iteration (rather than hoisting) is what makes the
        // per-sample case the default path instead of a special case.
        let (lambda, mu, r, q_row_major, pi) = match &sample.params {
            Some(pp) => (pp.lambda, pp.mu, pp.r, pp.q_row_major.as_slice(), pp.pi.as_slice()),
            None => (lambda, mu, r, q_row_major, pi),
        };
        let sim = crate::analysis::simulator::simulate_history_capped(
            &mut rng,
            &sample.ordered_edges,
            &bl,
            sample.root,
            lambda,
            mu,
            r,
            q_row_major,
            pi,
            cap,
            1000,
        );
        let s = pp_summary_stats(&sim);
        for (stat, &v) in s.iter().enumerate() {
            simulated[stat].push(v);
        }
    }

    let mut out = PpResult {
        observed: observed_stats,
        median: [0.0; 7],
        ci_lo: [0.0; 7],
        ci_hi: [0.0; 7],
        p_value: [0.0; 7],
    };
    for stat in 0..7 {
        let obs = observed_stats[stat];
        let sims_unsorted = &simulated[stat];
        let mut sims: Vec<f64> = sims_unsorted.clone();
        sims.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let leq = sims_unsorted.iter().filter(|&&v| v <= obs).count();
        let geq = sims_unsorted.iter().filter(|&&v| v >= obs).count();
        out.p_value[stat] = (1.0_f64).min(2.0 * (leq as f64 / k as f64).min(geq as f64 / k as f64));
        out.median[stat] = pp_quantile(&sims, 0.5);
        out.ci_lo[stat] = pp_quantile(&sims, 0.025);
        out.ci_hi[stat] = pp_quantile(&sims, 0.975);
    }
    out
}

/// Render a `PpResult` as the TSV report — byte-identical to TS `renderPosteriorPredictiveTSV`.
pub fn render_pp_tsv(res: &PpResult) -> String {
    let mut lines: Vec<String> =
        vec!["statistic\tobserved\tposterior_median\tCI95_lo\tCI95_hi\tp_value".to_string()];
    for (stat, &name) in PP_STAT_NAMES.iter().enumerate() {
        lines.push(format!(
            "{name}\t{obs:.6}\t{med:.6}\t{lo:.6}\t{hi:.6}\t{p:.6}",
            obs = res.observed[stat],
            med = res.median[stat],
            lo = res.ci_lo[stat],
            hi = res.ci_hi[stat],
            p = res.p_value[stat],
        ));
    }
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Render a `PpResult` as the static-HTML report — byte-identical to TS `renderPosteriorPredictiveHTML`.
pub fn render_pp_html(res: &PpResult) -> String {
    let rows: Vec<String> = PP_STAT_NAMES
        .iter()
        .enumerate()
        .map(|(stat, &name)| {
            let p = res.p_value[stat];
            let extreme = if p < 0.05 || p > 0.95 { " style=\"background:#fdd\"" } else { "" };
            format!(
                "    <tr{extreme}>\n      <td>{name}</td>\n      <td>{obs:.4}</td>\n      <td>{med:.4}</td>\n      <td>[{lo:.4}, {hi:.4}]</td>\n      <td>{p:.4}</td>\n    </tr>",
                obs = res.observed[stat],
                med = res.median[stat],
                lo = res.ci_lo[stat],
                hi = res.ci_hi[stat],
            )
        })
        .collect();
    format!(
        "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"><title>Posterior-predictive check</title>\n\
<style>\n  body {{ font-family: sans-serif; max-width: 800px; margin: 2em auto; }}\n  table {{ border-collapse: collapse; width: 100%; }}\n  th, td {{ border: 1px solid #ccc; padding: 0.3em 0.6em; text-align: right; }}\n  th:first-child, td:first-child {{ text-align: left; }}\n  th {{ background: #eee; }}\n</style>\n</head>\n<body>\n  <h1>Posterior-predictive check</h1>\n  <p>Two-sided Bayesian p-values; shaded rows have p &lt; 0.05 or p &gt; 0.95\n  (extreme — possible model misspecification).</p>\n  <table>\n    <tr>\n      <th>Statistic</th><th>Observed</th><th>Posterior median</th>\n      <th>95% CI</th><th>p-value</th>\n    </tr>\n{rows}\n  </table>\n</body>\n</html>\n",
        rows = rows.join("\n"),
    )
}
