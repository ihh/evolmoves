//! Consensus-alignment decoders — native-CLI port of the TS `consensus-alignment` subcommand
//! (`ts/consensus.ts` + `ts/fsa-consensus.ts` + `ts/io/writers.ts renderBaliPhyMAP`).  BYTE-FOR-BYTE
//! identical to the TS CLI.  A pure decoder (no RNG, no chain) over a posterior trace of MSAs.
//!
//! Two paths, matching the CLI's `--method` dispatch:
//!   - `mea` (DEFAULT): the Herman et al. 2015 column-DAG maximum-expected-accuracy decoder
//!     (`decode_mea` → `build_column_dag` + `decode_consensus`, objectives `tcs`/`sps`).
//!   - `fsa`: FSA sequence-annealing on the trace-implied pairwise co-alignment marginals
//!     (`fsa_consensus_from_trace`, reusing `crate::fsa::amap::sequence_annealing`).
//!
//! #12 byte-identity hazard — TS `Map`/`Set` preserve INSERTION order, Rust `FxHashMap`/`FxHashSet`
//! are hash-ordered.  The decoder output depends on two insertion orders, both reproduced here with
//! the parallel-Vec pattern (`ordered_edges` precedent):
//!   (1) the column-DAG node set (first-appearance across samples) → the `cands` order → the
//!       `by_residue` lists → the DP's `cand > prev` (STRICT) first-reacher-wins tie on equal scores;
//!   (2) the per-level frontier buckets (first-discovery order) → the no-beam `level` iteration.
//! Everything else is content-sorted (the beam sort = score desc then key asc; the thinning sort =
//! weight desc then key asc; the backbone greedy = smallest applicable key) or membership-only
//! (`tried`, `protected`, the backbone key set), so it is order-robust.  `successors`/`predecessors`
//! are NOT built — the TS decoder never consults them (see the `ts/consensus.ts` header).

use crate::tree::Node;
use rustc_hash::{FxHashMap, FxHashSet};

pub const DEFAULT_MAX_CANDIDATE_COLUMNS: usize = 4000;
pub const DEFAULT_BEAM_WIDTH: usize = 1000;
pub const MIN_BEAM_WIDTH: usize = 4;
pub const DEFAULT_WORK_BUDGET: f64 = 30_000_000.0;
pub const DEFAULT_FRONTIER_CAP: usize = 50_000_000;

/// An MSA column: (node, residue-position) pairs.  Matches TS `MSAColumn = Map<Node, SeqPos>` after
/// the CLI's canonical-leaf relabel (nodes are canonical leaf ids 0..N−1).
pub type Column = Vec<(Node, usize)>;

pub struct ConsensusResult {
    pub consensus: Vec<Column>,
    pub column_reliabilities: Vec<f64>,
    pub mea_score: f64,
}

pub type ColumnKey = String;
const SOURCE_KEY: &str = "SOURCE";
const SINK_KEY: &str = "SINK";

/// Port of `ts/consensus.ts columnKey`: sorted-by-node "node:pos" pairs joined by '|'.
pub fn column_key(col: &Column) -> ColumnKey {
    let mut entries: Vec<(Node, usize)> = col.clone();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
        .iter()
        .map(|(n, p)| format!("{}:{}", n, p))
        .collect::<Vec<_>>()
        .join("|")
}

struct ColumnNode {
    key: ColumnKey,
    column: Column,
    weight: f64,
    count: u32,
}

/// Column DAG node set (dedup by key) in FIRST-APPEARANCE insertion order — the #12-critical order
/// that feeds the candidate list.  Only the dedup'd columns + posterior weights are needed; the
/// adjacency edges the TS `buildColumnDAG` also stores are NOT built (the decoder ignores them).
struct ColumnDag {
    order: Vec<ColumnKey>,
    nodes: FxHashMap<ColumnKey, ColumnNode>,
    num_samples: usize,
}

fn build_column_dag(samples: &[Vec<Column>]) -> ColumnDag {
    let k = samples.len();
    let mut order: Vec<ColumnKey> = Vec::new();
    let mut nodes: FxHashMap<ColumnKey, ColumnNode> = FxHashMap::default();
    for msa in samples {
        for col in msa {
            let key = column_key(col);
            if let Some(existing) = nodes.get_mut(&key) {
                existing.count += 1;
            } else {
                order.push(key.clone());
                nodes.insert(
                    key.clone(),
                    ColumnNode { key, column: col.clone(), weight: 0.0, count: 1 },
                );
            }
        }
    }
    for v in nodes.values_mut() {
        v.weight = if k > 0 { v.count as f64 / k as f64 } else { 0.0 };
    }
    ColumnDag { order, nodes, num_samples: k }
}

struct Cand {
    key: ColumnKey,
    column: Column,
    weight: f64,
    members: Vec<(usize, usize)>, // (dim, pos)
}

struct DecodeOpts {
    min_count: u32,
    required: Option<FxHashSet<ColumnKey>>,
    frontier_cap: usize,
    max_candidate_columns: usize,
    beam_width: Option<usize>,
}

/// `Ok(result)`; `Err(())` signals the MEACapExceededError (frontier cap exceeded), which
/// `decode_mea` catches to escalate the discard threshold.
fn decode_consensus(dag: &ColumnDag, opts: &DecodeOpts) -> Result<ConsensusResult, ()> {
    // Sequence (node) set across candidate columns, sorted ascending → dims.
    let mut node_set: FxHashSet<Node> = FxHashSet::default();
    for key in &dag.order {
        let node = &dag.nodes[key];
        for (n, _) in &node.column {
            node_set.insert(*n);
        }
    }
    if node_set.is_empty() {
        return Ok(ConsensusResult { consensus: vec![], column_reliabilities: vec![], mea_score: 0.0 });
    }
    let mut seq_nodes: Vec<Node> = node_set.into_iter().collect();
    seq_nodes.sort_unstable();
    let mut dim_of: FxHashMap<Node, usize> = FxHashMap::default();
    for (i, n) in seq_nodes.iter().enumerate() {
        dim_of.insert(*n, i);
    }
    let d = seq_nodes.len();

    // Candidate columns (DAG insertion order) + per-dim true lengths L.
    let mut all_cands: Vec<Cand> = Vec::new();
    let mut l = vec![0usize; d];
    for key in &dag.order {
        let node = &dag.nodes[key];
        let mut members: Vec<(usize, usize)> = Vec::new();
        for (n, p) in &node.column {
            let dd = dim_of[n];
            members.push((dd, *p));
            if *p + 1 > l[dd] {
                l[dd] = *p + 1;
            }
        }
        if members.is_empty() {
            continue;
        }
        let keep = node.count >= opts.min_count
            || opts.required.as_ref().map(|r| r.contains(key)).unwrap_or(false);
        if keep {
            all_cands.push(Cand { key: key.clone(), column: node.column.clone(), weight: node.weight, members });
        }
    }

    // Thin to max_candidate_columns: keep `required` backbone, fill with highest-weight (ties by key asc).
    let max_cands = opts.max_candidate_columns;
    let cands: Vec<Cand> = if all_cands.len() > max_cands {
        let mut req: Vec<Cand> = Vec::new();
        let mut rest: Vec<Cand> = Vec::new();
        for c in all_cands {
            if opts.required.as_ref().map(|r| r.contains(&c.key)).unwrap_or(false) {
                req.push(c);
            } else {
                rest.push(c);
            }
        }
        rest.sort_by(|a, b| {
            b.weight
                .partial_cmp(&a.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.key.cmp(&b.key))
        });
        let take = max_cands.saturating_sub(req.len());
        req.into_iter().chain(rest.into_iter().take(take)).collect()
    } else {
        all_cands
    };

    // Index candidates by each member residue (dim:pos) → list of candidate indices (cands order).
    let mut by_residue: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
    for (ci, c) in cands.iter().enumerate() {
        for &(dim, pos) in &c.members {
            by_residue.entry((dim, pos)).or_default().push(ci);
        }
    }

    let origin_key: String = vec!["0"; d].join(",");
    let goal_key: String = l.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let total_len: usize = l.iter().sum();

    // Backbone frontier path (exempt from beam pruning): greedily apply the smallest-key applicable
    // backbone column from the origin, recording every frontier visited.
    let mut protected_frontiers: FxHashSet<String> = FxHashSet::default();
    if let Some(required) = &opts.required {
        if !required.is_empty() {
            let mut req_by_residue: FxHashMap<(usize, usize), Vec<usize>> = FxHashMap::default();
            for (ci, c) in cands.iter().enumerate() {
                if !required.contains(&c.key) {
                    continue;
                }
                for &(dim, pos) in &c.members {
                    req_by_residue.entry((dim, pos)).or_default().push(ci);
                }
            }
            let mut f = vec![0usize; d];
            let mut f_key = origin_key.clone();
            protected_frontiers.insert(f_key.clone());
            let mut guard = 0usize;
            while f_key != goal_key && guard <= total_len {
                let mut best_ci: isize = -1;
                let mut best_k = String::new();
                for dim in 0..d {
                    if f[dim] >= l[dim] {
                        continue;
                    }
                    if let Some(list) = req_by_residue.get(&(dim, f[dim])) {
                        for &ci in list {
                            let ok = cands[ci].members.iter().all(|&(md, mp)| f[md] == mp);
                            if ok && (best_ci == -1 || cands[ci].key < best_k) {
                                best_ci = ci as isize;
                                best_k = cands[ci].key.clone();
                            }
                        }
                    }
                }
                if best_ci == -1 {
                    break;
                }
                for &(md, _) in &cands[best_ci as usize].members {
                    f[md] += 1;
                }
                f_key = f.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                protected_frontiers.insert(f_key.clone());
                guard += 1;
            }
        }
    }

    // DP over the frontier lattice, bucketed by total consumed-count.
    let mut best: FxHashMap<String, f64> = FxHashMap::default();
    let mut back: FxHashMap<String, (String, usize)> = FxHashMap::default();
    best.insert(origin_key.clone(), 0.0);
    let mut buckets: Vec<Vec<String>> = (0..=total_len).map(|_| Vec::new()).collect();
    buckets[0].push(origin_key.clone());

    let frontier_cap = opts.frontier_cap;
    let beam_width = opts.beam_width.unwrap_or_else(|| {
        let budget = (DEFAULT_WORK_BUDGET / (((total_len + 1) * d) as f64)).floor() as usize;
        MIN_BEAM_WIDTH.max(DEFAULT_BEAM_WIDTH.min(budget))
    });
    let mut frontier_count: usize = 1;

    for s in 0..=total_len {
        // Determine the level: full bucket (insertion order) or the beam-kept subset.
        let level: Vec<String> = if buckets[s].len() > beam_width {
            let mut arr = buckets[s].clone();
            arr.sort_by(|a, b| {
                let ba = *best.get(b).unwrap_or(&f64::NEG_INFINITY);
                let aa = *best.get(a).unwrap_or(&f64::NEG_INFINITY);
                ba.partial_cmp(&aa).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.cmp(b))
            });
            let mut keep_set: FxHashSet<String> = FxHashSet::default();
            let mut keep_vec: Vec<String> = Vec::new();
            for fk in &arr {
                if keep_vec.len() >= beam_width {
                    break;
                }
                if keep_set.insert(fk.clone()) {
                    keep_vec.push(fk.clone());
                }
            }
            if !protected_frontiers.is_empty() {
                for fk in &buckets[s] {
                    if protected_frontiers.contains(fk) && keep_set.insert(fk.clone()) {
                        keep_vec.push(fk.clone());
                    }
                }
            }
            // Prune pruned frontiers from best/back (they were never expanded).
            for fk in &buckets[s] {
                if !keep_set.contains(fk) {
                    best.remove(fk);
                    back.remove(fk);
                }
            }
            keep_vec
        } else {
            buckets[s].clone()
        };

        for f_key in &level {
            let f_score = *best.get(f_key).unwrap();
            let f: Vec<usize> = f_key.split(',').map(|x| x.parse::<usize>().unwrap()).collect();
            let mut tried: FxHashSet<usize> = FxHashSet::default();
            for dim in 0..d {
                if f[dim] >= l[dim] {
                    continue;
                }
                let list = match by_residue.get(&(dim, f[dim])) {
                    Some(v) => v,
                    None => continue,
                };
                for &ci in list {
                    if !tried.insert(ci) {
                        continue;
                    }
                    let members = &cands[ci].members;
                    let ok = members.iter().all(|&(md, mp)| f[md] == mp);
                    if !ok {
                        continue;
                    }
                    let mut f2 = f.clone();
                    for &(md, _) in members {
                        f2[md] += 1;
                    }
                    let f2_key = f2.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                    let cand = f_score + cands[ci].weight;
                    match best.get(&f2_key) {
                        None => {
                            frontier_count += 1;
                            if frontier_count > frontier_cap {
                                return Err(());
                            }
                            best.insert(f2_key.clone(), cand);
                            back.insert(f2_key.clone(), (f_key.clone(), ci));
                            let tot: usize = f2.iter().sum();
                            buckets[tot].push(f2_key);
                        }
                        Some(&prev) => {
                            if cand > prev {
                                best.insert(f2_key.clone(), cand);
                                back.insert(f2_key, (f_key.clone(), ci));
                            }
                        }
                    }
                }
            }
        }
        buckets[s].clear();
    }

    let mea_score = match best.get(&goal_key) {
        Some(&v) => v,
        None => {
            // Goal unreachable — should not happen for genuine MSAs; mirror TS's loud throw via Err
            // is wrong here (that's the cap error), so panic with the TS message.
            panic!("decodeConsensus: goal frontier unreachable (input samples are not valid MSAs over one residue set)");
        }
    };

    // Traceback goal → origin.
    let mut path_cols: Vec<usize> = Vec::new();
    let mut cur = goal_key.clone();
    while cur != origin_key {
        let (from, col_idx) = back.get(&cur).unwrap().clone();
        path_cols.push(col_idx);
        cur = from;
    }
    path_cols.reverse();

    let mut consensus: Vec<Column> = Vec::new();
    let mut column_reliabilities: Vec<f64> = Vec::new();
    for ci in path_cols {
        consensus.push(cands[ci].column.clone());
        column_reliabilities.push(cands[ci].weight);
    }
    Ok(ConsensusResult { consensus, column_reliabilities, mea_score })
}

pub type MeaObjective = &'static str; // "tcs" | "sps"

/// Port of `ts/consensus.ts decodeMEA` — build the DAG, apply the sps column-pair weighting if
/// requested, then escalate the discard threshold until the frontier lattice fits (ultimately the
/// backbone sample).
pub fn decode_mea(samples: &[Vec<Column>], objective: MeaObjective) -> ConsensusResult {
    let mut dag = build_column_dag(samples);
    if objective == "sps" {
        for v in dag.nodes.values_mut() {
            let r = v.column.len() as f64;
            v.weight *= (r * (r - 1.0)) / 2.0;
        }
    }
    let backbone = representative_sample_keys(samples, &dag);
    let max_count = samples.len() as u32;
    let mut min_count: u32 = 1;
    loop {
        let opts = DecodeOpts {
            min_count,
            required: Some(backbone.clone()),
            frontier_cap: DEFAULT_FRONTIER_CAP,
            max_candidate_columns: DEFAULT_MAX_CANDIDATE_COLUMNS,
            beam_width: None,
        };
        match decode_consensus(&dag, &opts) {
            Ok(r) => return r,
            Err(()) => {
                if min_count <= max_count {
                    min_count = if min_count < 2 { 2 } else { (min_count as f64 * 1.7).ceil() as u32 };
                    continue;
                }
                return backbone_consensus(samples, &dag);
            }
        }
    }
}

fn backbone_consensus(samples: &[Vec<Column>], dag: &ColumnDag) -> ConsensusResult {
    if samples.is_empty() {
        return ConsensusResult { consensus: vec![], column_reliabilities: vec![], mea_score: 0.0 };
    }
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, msa) in samples.iter().enumerate() {
        let score: f64 = msa.iter().map(|c| dag.nodes.get(&column_key(c)).map(|n| n.weight).unwrap_or(0.0)).sum();
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    let mut consensus = Vec::new();
    let mut column_reliabilities = Vec::new();
    let mut mea_score = 0.0;
    for c in &samples[best_idx] {
        let w = dag.nodes.get(&column_key(c)).map(|n| n.weight).unwrap_or(0.0);
        consensus.push(c.clone());
        column_reliabilities.push(w);
        mea_score += w;
    }
    ConsensusResult { consensus, column_reliabilities, mea_score }
}

fn representative_sample_keys(samples: &[Vec<Column>], dag: &ColumnDag) -> FxHashSet<ColumnKey> {
    let mut keys: FxHashSet<ColumnKey> = FxHashSet::default();
    if samples.is_empty() {
        return keys;
    }
    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, msa) in samples.iter().enumerate() {
        let score: f64 = msa.iter().map(|c| dag.nodes.get(&column_key(c)).map(|n| n.weight).unwrap_or(0.0)).sum();
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    for c in &samples[best_idx] {
        keys.insert(column_key(c));
    }
    let _ = dag.num_samples;
    keys
}

/// Port of `ts/fsa-consensus.ts fsaConsensusFromTrace` — FSA sequence-annealing on the trace-implied
/// pairwise co-alignment marginals.  `pair_posteriors` is an `FxHashMap` (the ported
/// `sequence_annealing` looks pairs up by key and is iteration-order-robust — validated in the
/// warm-start pipeline), so no insertion-order structure is needed here.
pub fn fsa_consensus_from_trace(
    samples: &[Vec<Column>],
    seq_lengths: &[usize],
    gap_factor: f64,
    match_prob_threshold: f64,
) -> ConsensusResult {
    use crate::fsa::amap::{sequence_annealing, AnnealingArgs, PairPosterior};
    let n = seq_lengths.len();
    let k = samples.len();
    if n == 0 || k == 0 {
        return ConsensusResult { consensus: vec![], column_reliabilities: vec![], mea_score: 0.0 };
    }
    // Empirical pairwise co-alignment counts: counts[(i,j)] (i<j leaf ids) maps (1-indexed a,b) → #samples.
    let mut counts: FxHashMap<(u32, u32), FxHashMap<(usize, usize), u32>> = FxHashMap::default();
    for msa in samples {
        for col in msa {
            let mut ents: Vec<(Node, usize)> = col.clone();
            ents.sort_by(|a, b| a.0.cmp(&b.0));
            for a in 0..ents.len() {
                let (i, pi) = ents[a];
                for b in (a + 1)..ents.len() {
                    let (j, pj) = ents[b];
                    let m = counts.entry((i, j)).or_default();
                    *m.entry((pi + 1, pj + 1)).or_insert(0) += 1;
                }
            }
        }
    }
    let mut pair_posteriors: FxHashMap<(u32, u32), PairPosterior> = FxHashMap::default();
    for ((i, j), m) in &counts {
        let mut matches: FxHashMap<(usize, usize), f64> = FxHashMap::default();
        for (rk, c) in m {
            matches.insert(*rk, *c as f64 / k as f64);
        }
        pair_posteriors.insert((*i, *j), PairPosterior { li: seq_lengths[*i as usize], lj: seq_lengths[*j as usize], matches });
    }
    let annealed = sequence_annealing(AnnealingArgs {
        seq_lengths,
        pair_posteriors: &pair_posteriors,
        gap_factor,
        edge_weight_threshold: 0.0,
        match_prob_threshold,
    });
    // colAssignments[i][k] = column of residue k of leaf i → columns.
    let mut consensus: Vec<Column> = (0..annealed.n_cols).map(|_| Vec::new()).collect();
    for (i, ca) in annealed.col_assignments.iter().enumerate() {
        for (k2, &colidx) in ca.iter().enumerate() {
            consensus[colidx as usize].push((i as Node, k2));
        }
    }
    let column_reliabilities: Vec<f64> = consensus.iter().map(|c| c.len() as f64 / n as f64).collect();
    let mea_score = column_reliabilities.iter().sum();
    ConsensusResult { consensus, column_reliabilities, mea_score }
}

/// Port of `ts/io/writers.ts renderBaliPhyMAP` — FASTA (wrap 60) + a per-column reliability TSV
/// (`column\treliability`, value `.toFixed(6)`).
pub fn render_baliphy_map(rows: &[(String, String)], reliabilities: &[f64]) -> (String, String) {
    let wrap = 60usize;
    let mut lines: Vec<String> = Vec::new();
    for (name, seq) in rows {
        lines.push(format!(">{}", name));
        let chars: Vec<char> = seq.chars().collect();
        let mut k = 0;
        while k < chars.len() {
            let end = (k + wrap).min(chars.len());
            lines.push(chars[k..end].iter().collect());
            k += wrap;
        }
    }
    let fasta = lines.join("\n") + "\n";
    let mut tsv_lines: Vec<String> = vec!["column\treliability".to_string()];
    for (k, r) in reliabilities.iter().enumerate() {
        tsv_lines.push(format!("{}\t{:.6}", k, r));
    }
    let tsv = tsv_lines.join("\n") + "\n";
    (fasta, tsv)
}
