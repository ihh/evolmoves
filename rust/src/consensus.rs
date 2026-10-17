//! §I7 consensus-tree (maximum-clade-credibility) — port of `ts/tree-consensus.ts`
//! (`maxCladeCredibilityTree` + `cladeSupportTSV` + `buildRooted`).
//!
//! The MCC tree is the SAMPLED topology maximising Σ log P(clade) over its internal clades (clade support =
//! the fraction of sampled trees containing it).  A pure content-derived readout — no rng — so this is a
//! DIRECT native-vs-TS-CLI byte-for-byte port.  Operates on the TREE only (topology + branch lengths + leaf
//! names); the posterior-trace alignment rows are irrelevant.
//!
//! #12-class reproducibility: `buildRooted`'s adjacency is built by iterating the sample's tree in its
//! `#=GF NH` Newick-parse (JS `Set` insertion) order, and the BFS orders each node's children by that
//! adjacency — the exact order TS `buildRooted` uses — so the emitted (child1,child2,…) Newick order + the
//! Σ-log-support SUM order match TS bit-for-bit.  We therefore take each sample's `ordered_edges`
//! (= `parse_newick(nh).ordered_edges`), NOT the canonical sorted edge set.

use crate::detm::DetMath;
use crate::newick::js_number_to_string;
use crate::tree::{make_branch_key, parse_branch, BranchKey, Node};
use rustc_hash::{FxHashMap, FxHashSet};

/// One posterior-trace sample for MCC: the tree edges in Newick-parse order + branch lengths + id→name.
pub struct MccSample {
    pub ordered_edges: Vec<[Node; 2]>,
    pub bl: Vec<(Node, Node, f64)>,
    pub names: Vec<String>,
}

/// The reportable MCC result (everything the CLI emits).
pub struct MccResult {
    pub rooted_newick: String,
    pub score: f64,
    pub n_internal_clades: usize,
    pub clades_tsv: String,
}

/// Rooted decomposition of one sample's tree (TS `Rooted`).
struct Rooted {
    root: Node,
    children: FxHashMap<Node, Vec<Node>>,
    clade_key: FxHashMap<Node, String>,
    is_leaf: FxHashMap<Node, bool>,
    branch_above: FxHashMap<Node, f64>,
    names: Vec<String>,
    /// Internal (non-root, non-leaf) nodes in post-order — the TS `internalClades` iteration order
    /// (= `isLeaf` Map insertion order), which fixes both the Σ-log-support SUM order and the
    /// `bestCladeStats` / TSV row order.
    internal_post: Vec<Node>,
}

/// TS `name = (n) => h.nodeName.nodeToName.get(n) ?? String(n)`.
fn mc_name(names: &[String], n: Node) -> String {
    match names.get(n as usize) {
        Some(s) if !s.is_empty() => s.clone(),
        _ => n.to_string(),
    }
}

/// Port of `buildRooted(h)`.
fn build_rooted(sample: &MccSample) -> Rooted {
    // All node ids present in the tree (TS GetTreeNodes).
    let mut node_set: FxHashSet<Node> = FxHashSet::default();
    for e in &sample.ordered_edges {
        node_set.insert(e[0]);
        node_set.insert(e[1]);
    }
    assert!(!node_set.is_empty(), "buildRooted: empty tree");
    let root = *node_set.iter().max().unwrap(); // Math.max(...nodes)

    // Adjacency in tree (Newick-parse / Set-insertion) order — push u→v then v→u per edge.
    let mut adj: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &n in &node_set {
        adj.entry(n).or_default();
    }
    for e in &sample.ordered_edges {
        let (u, v) = (e[0], e[1]);
        adj.get_mut(&u).unwrap().push(v);
        adj.get_mut(&v).unwrap().push(u);
    }

    // BFS from root → parent / children (children in adjacency order).
    let mut children: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for &n in &node_set {
        children.entry(n).or_default();
    }
    let mut seen: FxHashSet<Node> = FxHashSet::default();
    seen.insert(root);
    let mut queue: std::collections::VecDeque<Node> = std::collections::VecDeque::new();
    queue.push_back(root);
    while let Some(n) = queue.pop_front() {
        let neigh = adj.get(&n).cloned().unwrap_or_default();
        for m in neigh {
            if !seen.contains(&m) {
                seen.insert(m);
                children.get_mut(&n).unwrap().push(m);
                queue.push_back(m);
            }
        }
    }

    // Branch lengths (edge above each non-root node).
    let mut bl_map: FxHashMap<BranchKey, f64> = FxHashMap::default();
    for &(a, b, l) in &sample.bl {
        bl_map.insert(make_branch_key(a, b), l);
    }
    // parent map (for branch_above); recovered from children.
    let mut parent: FxHashMap<Node, Node> = FxHashMap::default();
    for (&p, kids) in &children {
        for &c in kids {
            parent.insert(c, p);
        }
    }

    // post-order: clade keys (sorted leaf names, '|'-joined), is_leaf, internal post-order.
    let mut clade_key: FxHashMap<Node, String> = FxHashMap::default();
    let mut is_leaf: FxHashMap<Node, bool> = FxHashMap::default();
    let mut internal_post: Vec<Node> = Vec::new();
    // Iterative post-order to avoid recursion depth limits; returns leaf-name accumulator per node.
    fn post(
        n: Node,
        children: &FxHashMap<Node, Vec<Node>>,
        names: &[String],
        clade_key: &mut FxHashMap<Node, String>,
        is_leaf: &mut FxHashMap<Node, bool>,
        internal_post: &mut Vec<Node>,
        root: Node,
    ) -> Vec<String> {
        let ch = children.get(&n).cloned().unwrap_or_default();
        if ch.is_empty() {
            is_leaf.insert(n, true);
            let s = mc_name(names, n);
            clade_key.insert(n, s.clone());
            return vec![s];
        }
        is_leaf.insert(n, false);
        let mut acc: Vec<String> = Vec::new();
        for c in &ch {
            acc.extend(post(*c, children, names, clade_key, is_leaf, internal_post, root));
        }
        acc.sort();
        clade_key.insert(n, acc.join("|"));
        // internalClades = non-leaf, non-root, in the order isLeaf is SET (post-order: after children).
        if n != root {
            internal_post.push(n);
        }
        acc
    }
    post(root, &children, &sample.names, &mut clade_key, &mut is_leaf, &mut internal_post, root);

    let mut branch_above: FxHashMap<Node, f64> = FxHashMap::default();
    for &n in &node_set {
        if n == root {
            continue;
        }
        let p = *parent.get(&n).unwrap();
        branch_above.insert(n, *bl_map.get(&make_branch_key(p, n)).unwrap_or(&0.0));
    }

    Rooted {
        root,
        children,
        clade_key,
        is_leaf: is_leaf.clone(),
        branch_above,
        names: sample.names.clone(),
        internal_post,
    }
}

/// TS `summarizeSorted`: mean + nearest-rank(+0.5) median / 2.5% / 97.5% on a sorted slice.
fn summarize_sorted(xs: &[f64]) -> (f64, f64, f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mean = xs.iter().sum::<f64>() / n as f64;
    let q = |p: f64| -> f64 {
        let idx = (p * (n as f64 - 1.0) + 0.5).floor() as i64;
        let idx = idx.clamp(0, n as i64 - 1) as usize;
        xs[idx]
    };
    (mean, q(0.5), q(0.025), q(0.975))
}

/// `fmt(x) = Number(x.toFixed(6)).toString()` — round to 6 decimals, drop trailing zeros, JS number string.
fn fmt6(x: f64) -> String {
    let rounded: f64 = format!("{x:.6}").parse().unwrap();
    js_number_to_string(rounded)
}
/// `Number(x.toFixed(4)).toString()` — the `prob=` annotation.
fn fmt4(x: f64) -> String {
    let rounded: f64 = format!("{x:.4}").parse().unwrap();
    js_number_to_string(rounded)
}

struct CladeStat {
    support: f64,
    bl_mean: f64,
    bl_median: f64,
    bl_lo: f64,
    bl_hi: f64,
    count: usize,
}

/// Annotated rooted Newick of `best` (TS `annotatedNewick`): `(children)[&prob,length_mean]:bl`.
fn annotated_newick(r: &Rooted, stats: &FxHashMap<Node, CladeStat>) -> String {
    fn emit(n: Node, r: &Rooted, stats: &FxHashMap<Node, CladeStat>) -> String {
        let ch = r.children.get(&n).cloned().unwrap_or_default();
        let mut s: String;
        if ch.is_empty() {
            s = mc_name(&r.names, n);
        } else {
            let parts: Vec<String> = ch.iter().map(|&c| emit(c, r, stats)).collect();
            s = format!("({})", parts.join(","));
            if let Some(st) = stats.get(&n) {
                s.push_str(&format!("[&prob={},length_mean={}]", fmt4(st.support), fmt6(st.bl_mean)));
            }
        }
        if n != r.root {
            s.push_str(&format!(":{}", fmt6(*r.branch_above.get(&n).unwrap())));
        }
        s
    }
    format!("{};", emit(r.root, r, stats))
}

/// Port of `maxCladeCredibilityTree` + `cladeSupportTSV` (combined — the CLI uses both on the same `best`).
pub fn max_clade_credibility(samples: &[MccSample]) -> MccResult {
    assert!(!samples.is_empty(), "maxCladeCredibilityTree: empty sample");
    let rooted: Vec<Rooted> = samples.iter().map(build_rooted).collect();

    // Clade support + per-clade branch-length pools (one pass, in sample order then post-order).
    let mut counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut bl_by_clade: FxHashMap<String, Vec<f64>> = FxHashMap::default();
    for r in &rooted {
        for &n in &r.internal_post {
            let k = r.clade_key.get(&n).unwrap().clone();
            *counts.entry(k.clone()).or_insert(0) += 1;
            bl_by_clade.entry(k).or_default().push(*r.branch_above.get(&n).unwrap());
        }
    }
    let n_samples = samples.len() as f64;
    let support: FxHashMap<String, f64> =
        counts.iter().map(|(k, &c)| (k.clone(), c as f64 / n_samples)).collect();

    // Score each sampled topology by Σ log P(clade); first-max wins (strict >).
    let mut best_i = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, r) in rooted.iter().enumerate() {
        let mut s = 0.0_f64;
        for &n in &r.internal_post {
            s += support.get(r.clade_key.get(&n).unwrap()).unwrap().dln();
        }
        if s > best_score {
            best_score = s;
            best_i = i;
        }
    }
    let best_r = &rooted[best_i];

    // Per-internal-clade stats on `best`, in post-order (bestCladeStats Map insertion order).
    let mut best_stats: FxHashMap<Node, CladeStat> = FxHashMap::default();
    let mut stat_order: Vec<Node> = Vec::new();
    for &n in &best_r.internal_post {
        let k = best_r.clade_key.get(&n).unwrap();
        let mut bls = bl_by_clade.get(k).cloned().unwrap_or_default();
        bls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (mean, median, lo, hi) = summarize_sorted(&bls);
        best_stats.insert(n, CladeStat {
            support: *support.get(k).unwrap(),
            bl_mean: mean,
            bl_median: median,
            bl_lo: lo,
            bl_hi: hi,
            count: bls.len(),
        });
        stat_order.push(n);
    }

    let rooted_newick = annotated_newick(best_r, &best_stats);

    // cladeSupportTSV: rows in post-order, then STABLE sort by descending support.
    let mut rows: Vec<(f64, String)> = Vec::new();
    for &n in &stat_order {
        let st = best_stats.get(&n).unwrap();
        let leaves = best_r.clade_key.get(&n).unwrap().replace('|', ",");
        let line = format!(
            "{:.4}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{}",
            st.support, st.count, st.bl_mean, st.bl_median, st.bl_lo, st.bl_hi, leaves
        );
        rows.push((st.support, line));
    }
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); // stable (Vec::sort_by), ties keep post-order
    let mut clades_tsv = String::from("support\tn\tblMean\tblMedian\tbl95Lo\tbl95Hi\tleaves\n");
    clades_tsv.push_str(&rows.iter().map(|(_, l)| l.clone()).collect::<Vec<_>>().join("\n"));
    clades_tsv.push('\n');

    MccResult {
        rooted_newick,
        score: best_score,
        n_internal_clades: stat_order.len(),
        clades_tsv,
    }
}

/// Port of `renderTreeAnnotatorNexus({trees:[{newick}], title})` (the consensus-tree call shape — no
/// translate block, no STATE label).  Emits `#NEXUS … BEGIN TREES; \ttree TREE_0 = [&R] <newick> END;`.
pub fn render_tree_annotator_nexus(newick: &str, title: &str) -> String {
    let nwk = if newick.ends_with(';') { newick.to_string() } else { format!("{newick};") };
    let mut lines: Vec<String> = vec!["#NEXUS".to_string(), String::new()];
    lines.push(format!("[{title}]"));
    lines.push("BEGIN TREES;".to_string());
    lines.push(format!("\ttree TREE_0 = [&R] {nwk}"));
    lines.push("END;".to_string());
    lines.join("\n") + "\n"
}
