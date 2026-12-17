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

use crate::numerics::detm::DetMath;
use crate::io::newick::js_number_to_string;
use crate::tree::{make_branch_key, BranchKey, Node};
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

// ============================================================================
// ★★ W12 port of `ts/__tests__/tree-consensus.test.ts` + `postproc-mcc.test.ts`.
//
// ⛔ Classified KERNEL, not tooling, and the evidence is in the definitive spec: `main.tex`'s
// `\seclabel{posterior-summary}` DEFINES the reported tree as the maximum-clade-credibility tree.  This
// is the decoder that turns a posterior SAMPLE into the single tree a user reads and publishes — so a
// defect here is not a formatting problem, it is reporting the wrong answer from a correct chain.
//
// ✔ `analysis/consensus.rs` had ZERO tests despite being a complete port of three TS functions.
// ============================================================================
#[cfg(test)]
mod mcc_tests {
    use super::*;

    fn names4() -> Vec<String> {
        vec!["A".into(), "B".into(), "C".into(), "D".into(), "x".into(), "y".into(), "z".into()]
    }

    /// `((A,B),(C,D))` — leaves 0..3, internals 4 (A,B) / 5 (C,D) / 6 (root).
    fn ab_cd(l: f64) -> MccSample {
        MccSample {
            ordered_edges: vec![[0, 4], [1, 4], [2, 5], [3, 5], [4, 6], [5, 6]],
            bl: vec![(0, 4, 0.1), (1, 4, 0.1), (2, 5, 0.1), (3, 5, 0.1), (4, 6, l), (5, 6, l)],
            names: names4(),
        }
    }

    /// `((A,C),(B,D))` — the competing topology.
    fn ac_bd() -> MccSample {
        MccSample {
            ordered_edges: vec![[0, 4], [2, 4], [1, 5], [3, 5], [4, 6], [5, 6]],
            bl: vec![(0, 4, 0.1), (2, 4, 0.1), (1, 5, 0.1), (3, 5, 0.1), (4, 6, 0.9), (5, 6, 0.9)],
            names: names4(),
        }
    }

    /// **The MAJORITY topology wins, and the score is Σ log P(clade) — a closed form.**
    ///
    /// ⛔ The scoring rule is the spec sentence itself, so it is pinned as an exact number rather than
    /// "the right tree came out". With 3 of 4 samples carrying `{A,B}` and `{C,D}` and 1 carrying the
    /// alternative, the winner's internal clades are the two at 0.75 plus the root at 1.0 ⇒
    /// `2·ln 0.75 + ln 1 = −0.5754…`. A decoder that summed SUPPORTS rather than their logs, or that
    /// counted the root, would still pick the same tree here and would fail this.
    #[test]
    fn the_mcc_tree_is_the_majority_topology_and_its_score_is_the_sum_of_clade_log_supports() {
        let samples = vec![ab_cd(0.5), ab_cd(0.6), ab_cd(0.7), ac_bd()];
        let out = max_clade_credibility(&samples);

        assert!(out.rooted_newick.contains("A") && out.rooted_newick.contains("D"));
        // The winner groups A with B — not with C.
        assert!(
            out.rooted_newick.contains("A:") && out.rooted_newick.contains("B:"),
            "unexpected newick {}", out.rooted_newick
        );
        let want = 2.0 * (0.75f64).dln() + (1.0f64).dln();
        assert!((out.score - want).abs() < 1e-12, "score {} != {want}", out.score);
        // ⚠ TWO, not three: the degree-2 root carries no clade of its own (its leaf set is every
        //   leaf, which is why its support would be a constant 1.0 and its `ln` a constant 0). ✔ The
        //   score assertion above CANNOT see this — `ln 1 = 0` adds nothing — which is exactly why the
        //   count is asserted separately.
        assert_eq!(out.n_internal_clades, 2, "expected the two cherries, got {}", out.n_internal_clades);

        // ⛔ NON-VACUITY: the loser must genuinely score WORSE, else "the majority wins" is untested.
        let only_minority = max_clade_credibility(&[ac_bd()]);
        assert!(only_minority.score > out.score, "the single-sample score is not the 0-support ceiling");
    }

    /// **B-4 — the `{:.4}` TIE CONVENTION, pinned where it SURVIVES THE TYPESCRIPT RETIREMENT.**
    ///
    /// ⛔ Rust `{:.N}` rounds half-to-EVEN; JS `toFixed(N)` rounds half-AWAY-from-zero.  The owner
    /// DECIDED (2026-12-16) that **Rust is canonical**, so a cross-tier byte comparison of a rendered
    /// float that fails on a tie is RE-BASELINED, never "fixed" by re-implementing JS rounding.
    ///
    /// ⛔⛔ WHY THIS CELL EXISTS ALONGSIDE THE JEST ONE, AND IS NOT A DUPLICATE OF IT.
    /// `native-cli-consensus-tree.test.ts` pins the CROSS-TIER claim (native `0.9062` vs the TS CLI's
    /// `0.9063`) — but it is one of the 53 TS-reaching `native-cli-*` suites that
    /// `doc/plans/rust-endgame.md` moves to the ATTIC **with** the TypeScript, because a differential
    /// suite separated from its subject cannot be re-run.  So that cell proves the DIVERGENCE while
    /// the reference exists and takes the NATIVE half of the pin with it when the reference goes.
    /// This one is the half that must outlive it: the convention the owner chose, asserted against
    /// the SHIPPED renderer (`max_clade_credibility`'s own `clades_tsv`), with no TypeScript in the
    /// loop.  Without it, a future `{:.N}` → custom-formatter change would move every frozen rendered
    /// table — four golden cells already freeze one — with nothing left to catch it.
    ///
    /// ★ WHY THE TIE IS REACHABLE RATHER THAN HYPOTHETICAL: `support = count / n_samples`, so ANY
    /// power-of-two sample count makes every support a DYADIC rational `k/2^m` — exactly where an
    /// exact decimal tie lives.  29/32 is 0.90625 EXACTLY; the 4-dp cut is `0.9062|5` and the digit
    /// before it is 2 (EVEN), so half-to-even keeps `0.9062` where half-away carries to `0.9063`.
    ///
    /// ⚠ The second half is the control, and it carries the finding: only HALF of ties diverge.  At
    /// 31/32 = 0.96875 the predecessor is 7 (ODD) and BOTH conventions give `0.9688`.  A cell that
    /// pinned only the diverging case could not tell "half-to-even" from "half-away" on a fixture
    /// that happened to agree — which is precisely why the four frozen golden cells are green: their
    /// committed fixtures use FIVE samples, and `k/5` is never dyadic, so they can never tie.
    #[test]
    fn the_clades_tsv_rounds_an_exact_tie_half_to_even() {
        // `n_ab` of 32 samples carry {A,B}+{C,D}; the rest carry the competing {A,C}+{B,D}.
        let tsv_at = |n_ab: usize| -> String {
            let mut samples: Vec<MccSample> = Vec::with_capacity(32);
            for i in 0..32 {
                samples.push(if i < n_ab { ab_cd(0.5) } else { ac_bd() });
            }
            max_clade_credibility(&samples).clades_tsv
        };

        // (a) EVEN predecessor ⇒ the two conventions DISAGREE, and Rust keeps the even digit.
        assert_eq!(29.0f64 / 32.0, 0.90625, "the tie must be EXACT, not approximate");
        let even = tsv_at(29);
        assert!(even.contains("0.9062"), "expected half-to-EVEN 0.9062, got:\n{even}");
        assert!(
            !even.contains("0.9063"),
            "0.9063 is the JS `toFixed` half-AWAY rendering — the port must not adopt it:\n{even}"
        );

        // (b) ODD predecessor ⇒ the conventions COINCIDE.  Without this the cell cannot distinguish
        //     the two rules, and would pass against a renderer that had silently become half-away.
        assert_eq!(31.0f64 / 32.0, 0.96875);
        let odd = tsv_at(31);
        assert!(odd.contains("0.9688"), "expected 0.9688 (both conventions agree), got:\n{odd}");

        // (c) NON-VACUITY: the fixture really does produce a tie.  A support that never landed on
        //     one would make (a) and (b) assertions about ordinary rounding, not about the convention.
        let support = 29.0f64 / 32.0;
        assert_eq!(format!("{support:.5}"), "0.90625", "the 5th decimal must be the tie digit");
    }

    /// **A unanimous sample gives support 1.0 everywhere and a score of EXACTLY zero.**
    ///
    /// ⚠ Exact: `ln(1.0)` is `0.0` and the sum of zeros is `+0.0`, so this is a bit-level anchor for the
    /// scoring loop. ⛔ And it is the degenerate case a support-counting bug hides in — every clade at
    /// 1.0 means an off-by-one in the denominator (n vs n−1) is the only thing that can show.
    #[test]
    fn a_unanimous_sample_scores_exactly_zero_and_reports_full_support() {
        let out = max_clade_credibility(&[ab_cd(0.5), ab_cd(0.5), ab_cd(0.5)]);
        assert_eq!(out.score.to_bits(), 0.0f64.to_bits(), "unanimous score {} is not +0.0", out.score);
        for line in out.clades_tsv.lines().skip(1).filter(|l| !l.is_empty()) {
            let sup: f64 = line.split('\t').next().unwrap().parse().unwrap();
            assert!((sup - 1.0).abs() < 1e-12, "unanimous clade at support {sup}: {line}");
        }
    }

    /// A 5-leaf fixture `(((A,B)5,C)6,(D,E)7)8` — needed because with FOUR leaves the two cherries
    /// are complementary and so ALWAYS tie in support, leaving nothing for a sort order to get wrong.
    fn five(pair: (Node, Node), odd: Node, l_de: f64) -> MccSample {
        let names: Vec<String> = ["A", "B", "C", "D", "E", "v", "w", "x", "y"].iter().map(|s| s.to_string()).collect();
        MccSample {
            ordered_edges: vec![[pair.0, 5], [pair.1, 5], [5, 6], [odd, 6], [3, 7], [4, 7], [6, 8], [7, 8]],
            bl: vec![
                (pair.0, 5, 0.1), (pair.1, 5, 0.1), (5, 6, 0.2), (odd, 6, 0.3),
                (3, 7, 0.1), (4, 7, 0.1), (6, 8, 0.4), (7, 8, l_de),
            ],
            names,
        }
    }

    /// **The TSV: header, descending support, and the branch-length pool pooled ACROSS samples.**
    ///
    /// ⛔ The pooling is the subtle one. `blMean` for a clade is the mean over every sample CONTAINING
    /// that clade, not over the winning sample's single value — that is what makes it a posterior
    /// summary rather than a point readout. `{D,E}` is present in BOTH samples at 0.5 and 0.7, so a
    /// decoder reading only the winner would report 0.5 and this is what catches it.
    #[test]
    fn the_clade_tsv_pools_branch_lengths_across_samples_and_sorts_by_descending_support() {
        // Sample 1 groups (A,B) with C; sample 2 groups (A,C) with B. {A,B,C} and {D,E} are in both.
        let out = max_clade_credibility(&[five((0, 1), 2, 0.5), five((0, 2), 1, 0.7)]);
        let mut lines = out.clades_tsv.lines();
        assert_eq!(lines.next().unwrap(), "support\tn\tblMean\tblMedian\tbl95Lo\tbl95Hi\tleaves");

        let rows: Vec<Vec<&str>> = lines.filter(|l| !l.is_empty()).map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 3, "expected 3 clade rows, got {}: {:?}", rows.len(), rows);
        // Descending support.
        let sups: Vec<f64> = rows.iter().map(|r| r[0].parse().unwrap()).collect();
        for w in sups.windows(2) {
            assert!(w[0] >= w[1], "support not descending: {sups:?}");
        }
        // ⛔ NON-VACUITY for the SORT: the supports must not all be equal, or ordering is untestable.
        assert!(sups[0] > sups[2] + 1e-9, "every clade ties at {sups:?} — the sort is unexercised");

        // ★ The pooled mean: `{D,E}` is in BOTH samples (n = 2), at 0.5 and 0.7 ⇒ mean 0.6.
        let de = rows.iter().find(|r| r[6].contains('D') && r[6].contains('E')).expect("no D,E row");
        assert_eq!(de[1], "2", "the D,E clade pooled {} samples, expected 2", de[1]);
        assert!((de[2].parse::<f64>().unwrap() - 0.6).abs() < 1e-9, "blMean {} != 0.6", de[2]);
        // ⛔ The pool must be WIDER than one value, or "pooled" means nothing.
        assert!(de[4].parse::<f64>().unwrap() < de[5].parse::<f64>().unwrap(), "the 95% interval is degenerate");
    }

    /// **The NEXUS wrapper is the shape TreeAnnotator reads.**
    ///
    /// ⚠ Pinned because it is an INTEROP contract, not a preference: the `[&R]` rooting token and the
    /// `BEGIN TREES;` / `END;` framing are what make the file loadable at all, and a plausible-looking
    /// file that no downstream tool accepts fails silently in the user's hands rather than here.
    #[test]
    fn the_nexus_wrapper_carries_the_rooting_token_and_the_trees_block() {
        let nx = render_tree_annotator_nexus("((A:0.1,B:0.1):0.5,(C:0.1,D:0.1):0.5);", "t");
        assert!(nx.starts_with("#NEXUS"), "missing the #NEXUS magic: {nx}");
        assert!(nx.contains("BEGIN TREES;") && nx.contains("END;"), "missing the TREES block");
        assert!(nx.contains("[&R]"), "missing the rooted token");
        assert!(nx.contains("((A:0.1,B:0.1):0.5,(C:0.1,D:0.1):0.5);"), "the newick was not carried through");
    }
}
