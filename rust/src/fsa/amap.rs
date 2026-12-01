//! AMAP sequence annealing — TKF92-aware DAG column-merging MSA.
//!
//! Bradley et al. 2009.  Mirrors `ts/fsa/amap.ts`: same TGF weight,
//! same priority-queue dynamic recompute, same Pearce-Kelly online
//! topological ordering for cycle detection, same union-find with path
//! compression for column merging, same Kahn topological sort for the
//! final column ordering.
//!
//! INVALID is a sentinel for "not joinable / same-sequence conflict".

use crate::numerics::math::Real;
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Pair posteriors for one (i, j) pair of sequences.
#[derive(Clone, Debug)]
pub struct PairPosterior {
    pub li: usize,
    pub lj: usize,
    /// Sparse matches keyed (1-indexed-residue-i, 1-indexed-residue-j) → P.
    pub matches: FxHashMap<(usize, usize), Real>,
}

#[derive(Clone, Debug)]
pub struct AnnealingResult {
    /// `col_assignments[i][k]` = column index for residue k (0-indexed) of seq i.
    pub col_assignments: Vec<Vec<u32>>,
    pub n_cols: u32,
}

const INVALID: Real = -1e10;

/// Heap entry used as max-heap by negating the weight (BinaryHeap is max-heap).
#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    weight: Real,
    tie: u64,    // tie-break = insertion order; lower wins
    c1: u32,
    c2: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, o: &Self) -> bool { self.weight == o.weight && self.tie == o.tie }
}
impl Eq for HeapEntry {}
impl PartialOrd for HeapEntry { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for HeapEntry {
    fn cmp(&self, o: &Self) -> Ordering {
        // Higher weight first; lower tie first.  Use `total_cmp` for NaN safety.
        let w = self.weight.partial_cmp(&o.weight).unwrap_or(Ordering::Equal);
        if w != Ordering::Equal { return w; }
        // Lower `tie` should be "greater" in heap order (popped earlier among equals).
        o.tie.cmp(&self.tie)
    }
}

pub struct AnnealingArgs<'a> {
    pub seq_lengths: &'a [usize],
    pub pair_posteriors: &'a FxHashMap<(u32, u32), PairPosterior>,
    pub gap_factor: Real,
    pub edge_weight_threshold: Real,
    /// Min match posterior for a merge candidate (default 0.01; set 0 alongside
    /// top-K posteriors so kept candidates are not re-dropped).  Mirrors
    /// ts/fsa/amap.ts `matchProbThreshold`.
    pub match_prob_threshold: Real,
}

pub fn sequence_annealing(args: AnnealingArgs) -> AnnealingResult {
    let n_seqs = args.seq_lengths.len();
    let total_res: usize = args.seq_lengths.iter().sum();
    if total_res == 0 {
        return AnnealingResult {
            col_assignments: (0..n_seqs).map(|_| Vec::new()).collect(),
            n_cols: 0,
        };
    }

    // ----- Posterior lookup helpers (handles (i,j) vs (j,i)) -----
    let lookup_pair = |si: u32, sj: u32| -> Option<(&PairPosterior, bool)> {
        let (lo, hi) = if si < sj { (si, sj) } else { (sj, si) };
        let flipped = si > sj;
        args.pair_posteriors.get(&(lo, hi)).map(|p| (p, flipped))
    };

    let get_match_prob = |si: u32, pos_i: usize, sj: u32, pos_j: usize| -> Real {
        let (p, flipped) = match lookup_pair(si, sj) { Some(x) => x, None => return 0.0 };
        let (a, b) = if flipped { (pos_j, pos_i) } else { (pos_i, pos_j) };
        *p.matches.get(&(a, b)).unwrap_or(&0.0)
    };

    // gap posteriors: 1 - row sum (or col sum)
    // row_sums[(lo,hi)][a] = Σ_b P(a ~ b);  col_sums[(lo,hi)][b] = Σ_a P(a ~ b)
    let mut row_sums: FxHashMap<(u32, u32), Vec<Real>> = FxHashMap::default();
    let mut col_sums: FxHashMap<(u32, u32), Vec<Real>> = FxHashMap::default();
    for (&key, post) in args.pair_posteriors {
        let mut rs = vec![0.0_f64; post.li + 1];
        let mut cs = vec![0.0_f64; post.lj + 1];
        for (&(a, b), &p) in &post.matches {
            rs[a] += p;
            cs[b] += p;
        }
        row_sums.insert(key, rs);
        col_sums.insert(key, cs);
    }

    let gap_post = |si: u32, pos_i: usize, sj: u32| -> Real {
        let (lo, hi) = if si < sj { (si, sj) } else { (sj, si) };
        let post = match args.pair_posteriors.get(&(lo, hi)) { Some(p) => p, None => return 1.0 };
        let _ = post;
        let sums = if si < sj { row_sums.get(&(lo, hi)).unwrap() } else { col_sums.get(&(lo, hi)).unwrap() };
        (1.0 - sums[pos_i]).max(1e-4)
    };

    // ----- Initial column data -----
    let mut col_seqs: FxHashMap<u32, FxHashMap<u32, usize>> = FxHashMap::default();
    let mut seqpos_to_col: FxHashMap<(u32, usize), u32> = FxHashMap::default();
    let mut col_index: FxHashMap<u32, u32> = FxHashMap::default();
    let mut merged_into: FxHashMap<u32, u32> = FxHashMap::default();
    let mut live_cols: FxHashSet<u32> = FxHashSet::default();

    let mut col_id: u32 = 0;
    let mut topo_idx: u32 = 0;
    for si in 0..n_seqs {
        for k in 0..args.seq_lengths[si] {
            let pos = k + 1;
            let mut mp = FxHashMap::default();
            mp.insert(si as u32, pos);
            col_seqs.insert(col_id, mp);
            seqpos_to_col.insert((si as u32, pos), col_id);
            col_index.insert(col_id, topo_idx);
            merged_into.insert(col_id, col_id);
            live_cols.insert(col_id);
            col_id += 1;
            topo_idx += 1;
        }
    }

    // ----- Union-find with path compression -----
    fn find_col(c: u32, merged_into: &mut FxHashMap<u32, u32>) -> u32 {
        let mut x = c;
        loop {
            let p = *merged_into.get(&x).unwrap();
            if p == x { return x; }
            let pp = *merged_into.get(&p).unwrap();
            merged_into.insert(x, pp);  // path compression
            x = *merged_into.get(&x).unwrap();
        }
    }

    // ----- TGF edge weight (weight = 2Σp_m / Σp_g) -----
    let calc_tgf_weight = |src: u32, tgt: u32,
                           col_seqs: &FxHashMap<u32, FxHashMap<u32, usize>>,
                           merged_into: &mut FxHashMap<u32, u32>| -> Real {
        let c1 = find_col(src, merged_into);
        let c2 = find_col(tgt, merged_into);
        if c1 == c2 { return INVALID; }
        let c1_pos = col_seqs.get(&c1).unwrap();
        let c2_pos = col_seqs.get(&c2).unwrap();
        let mut sum_pmatch = 0.0;
        let mut sum_pgap = 0.0;
        for (&si, &pos_i) in c1_pos {
            for (&sj, &pos_j) in c2_pos {
                if si == sj { return INVALID; }
                let pm = get_match_prob(si, pos_i, sj, pos_j);
                let gi = gap_post(si, pos_i, sj);
                let gj = gap_post(sj, pos_j, si);
                sum_pmatch += 2.0 * pm;
                sum_pgap += gi + gj;
            }
        }
        if sum_pgap < 1e-10 {
            return if sum_pmatch > 0.0 { 1e10 } else { INVALID };
        }
        sum_pmatch / sum_pgap
    };

    // ----- Pearce-Kelly DFS forward / backward -----
    // (Hoisted into a single helper that takes the visited set as an arg)
    fn dfs_forward(
        node: u32, upper_bound: u32,
        col_seqs: &FxHashMap<u32, FxHashMap<u32, usize>>,
        seqpos_to_col: &FxHashMap<(u32, usize), u32>,
        col_index: &FxHashMap<u32, u32>,
        live_cols: &FxHashSet<u32>,
        merged_into: &mut FxHashMap<u32, u32>,
        visited: &mut FxHashSet<u32>,
        r_forward: &mut Vec<u32>,
    ) -> bool {
        let mut stack: Vec<u32> = vec![node];
        while let Some(v) = stack.pop() {
            if visited.contains(&v) { continue; }
            visited.insert(v);
            r_forward.push(v);
            let positions = match col_seqs.get(&v) { Some(p) => p, None => continue };
            for (&seq, &pos) in positions {
                let next_col = seqpos_to_col.get(&(seq, pos + 1));
                if next_col.is_none() { continue; }
                let raw = *next_col.unwrap();
                let w = find_col(raw, merged_into);
                if !live_cols.contains(&w) || w == v { continue; }
                let idx_w = *col_index.get(&w).unwrap();
                let idx_ub = *col_index.get(&upper_bound).unwrap();
                if idx_w == idx_ub { return true; }
                if !visited.contains(&w) && idx_w < idx_ub {
                    stack.push(w);
                }
            }
        }
        false
    }

    fn dfs_backward(
        node: u32, lower_bound: u32,
        col_seqs: &FxHashMap<u32, FxHashMap<u32, usize>>,
        seqpos_to_col: &FxHashMap<(u32, usize), u32>,
        col_index: &FxHashMap<u32, u32>,
        live_cols: &FxHashSet<u32>,
        merged_into: &mut FxHashMap<u32, u32>,
        visited: &mut FxHashSet<u32>,
        r_backward: &mut Vec<u32>,
    ) {
        let mut stack: Vec<u32> = vec![node];
        while let Some(v) = stack.pop() {
            if visited.contains(&v) { continue; }
            visited.insert(v);
            r_backward.push(v);
            let positions = match col_seqs.get(&v) { Some(p) => p, None => continue };
            for (&seq, &pos) in positions {
                if pos == 0 { continue; }
                let prev_col = seqpos_to_col.get(&(seq, pos - 1));
                if prev_col.is_none() { continue; }
                let raw = *prev_col.unwrap();
                let w = find_col(raw, merged_into);
                if !live_cols.contains(&w) || w == v { continue; }
                let idx_w = *col_index.get(&w).unwrap();
                if !visited.contains(&w) && *col_index.get(&lower_bound).unwrap() < idx_w {
                    stack.push(w);
                }
            }
        }
    }

    fn reorder(
        r_forward: &mut Vec<u32>,
        r_backward: &mut Vec<u32>,
        col_index: &mut FxHashMap<u32, u32>,
    ) {
        let mut indices: Vec<u32> = Vec::with_capacity(r_forward.len() + r_backward.len());
        for &c in r_backward.iter() { indices.push(*col_index.get(&c).unwrap()); }
        for &c in r_forward.iter()  { indices.push(*col_index.get(&c).unwrap()); }
        indices.sort();
        r_backward.sort_by_key(|c| *col_index.get(c).unwrap());
        r_forward.sort_by_key(|c| *col_index.get(c).unwrap());
        let mut k = 0;
        for &c in r_backward.iter() { col_index.insert(c, indices[k]); k += 1; }
        for &c in r_forward.iter()  { col_index.insert(c, indices[k]); k += 1; }
    }

    // ----- try_add_edge -----
    // Returns 0 = merged (or already same), 1 = same-seq conflict, 2 = cycle
    let try_add_edge =
        |a: u32, b: u32,
         col_seqs: &mut FxHashMap<u32, FxHashMap<u32, usize>>,
         seqpos_to_col: &mut FxHashMap<(u32, usize), u32>,
         col_index: &mut FxHashMap<u32, u32>,
         merged_into: &mut FxHashMap<u32, u32>,
         live_cols: &mut FxHashSet<u32>| -> u32 {
            let mut c1 = find_col(a, merged_into);
            let mut c2 = find_col(b, merged_into);
            if c1 == c2 { return 0; }
            let c1_seqs: FxHashSet<u32> = col_seqs.get(&c1).unwrap().keys().copied().collect();
            for s in &c1_seqs {
                if col_seqs.get(&c2).unwrap().contains_key(s) { return 1; }
            }
            let (l_bound, u_bound) = if *col_index.get(&c1).unwrap() < *col_index.get(&c2).unwrap() {
                (c1, c2)
            } else {
                (c2, c1)
            };
            let mut visited: FxHashSet<u32> = FxHashSet::default();
            let mut r_forward: Vec<u32> = Vec::new();
            if dfs_forward(l_bound, u_bound, col_seqs, seqpos_to_col, col_index, live_cols, merged_into, &mut visited, &mut r_forward) {
                return 2;
            }
            let mut visited2: FxHashSet<u32> = FxHashSet::default();
            let mut r_backward: Vec<u32> = Vec::new();
            dfs_backward(u_bound, l_bound, col_seqs, seqpos_to_col, col_index, live_cols, merged_into, &mut visited2, &mut r_backward);
            if r_forward.len() == 1 {
                c1 = u_bound; c2 = l_bound;
            } else if r_backward.len() == 1 {
                c1 = l_bound; c2 = u_bound;
            } else {
                reorder(&mut r_forward, &mut r_backward, col_index);
                c1 = l_bound; c2 = u_bound;
            }
            // Merge c2 into c1
            let c2_entries: Vec<(u32, usize)> = col_seqs.get(&c2).unwrap()
                .iter().map(|(&s, &p)| (s, p)).collect();
            for (seq, pos) in &c2_entries {
                col_seqs.get_mut(&c1).unwrap().insert(*seq, *pos);
                seqpos_to_col.insert((*seq, *pos), c1);
            }
            merged_into.insert(c2, c1);
            live_cols.remove(&c2);
            col_seqs.remove(&c2);
            0
        };

    // ----- Build initial heap from sparse posteriors -----
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();
    let mut edge_counter: u64 = 0;
    for si in 0..n_seqs {
        for sj in (si + 1)..n_seqs {
            let key = (si as u32, sj as u32);
            let post = match args.pair_posteriors.get(&key) { Some(p) => p, None => continue };
            for (&(ri, rj), &pm) in &post.matches {
                if pm < args.match_prob_threshold { continue; }
                let gi = gap_post(si as u32, ri, sj as u32);
                let gj = gap_post(sj as u32, rj, si as u32);
                let denom = gi + gj;
                let w = if denom < 1e-10 { if pm > 0.0 { 1e10 } else { 0.0 } } else { 2.0 * pm / denom };
                if w < args.edge_weight_threshold || w < args.gap_factor { continue; }
                let col_i = *seqpos_to_col.get(&(si as u32, ri)).unwrap();
                let col_j = *seqpos_to_col.get(&(sj as u32, rj)).unwrap();
                heap.push(HeapEntry { weight: w, tie: edge_counter, c1: col_i, c2: col_j });
                edge_counter += 1;
            }
        }
    }

    // ----- Main merge loop -----
    while let Some(entry) = heap.pop() {
        let c1 = find_col(entry.c1, &mut merged_into);
        let c2 = find_col(entry.c2, &mut merged_into);
        if c1 == c2 { continue; }
        if !live_cols.contains(&c1) || !live_cols.contains(&c2) { continue; }
        let new_w = calc_tgf_weight(c1, c2, &col_seqs, &mut merged_into);
        if new_w <= -1e9 { continue; }
        if new_w < args.edge_weight_threshold || new_w < args.gap_factor { continue; }
        // Re-push if weight dropped below next-in-queue
        if let Some(top) = heap.peek() {
            if new_w < top.weight {
                heap.push(HeapEntry { weight: new_w, tie: edge_counter, c1, c2 });
                edge_counter += 1;
                continue;
            }
        }
        try_add_edge(c1, c2,
            &mut col_seqs, &mut seqpos_to_col, &mut col_index,
            &mut merged_into, &mut live_cols);
    }

    // ----- Final topological sort -----
    let mut adj: FxHashMap<u32, FxHashSet<u32>> = FxHashMap::default();
    let mut in_deg: FxHashMap<u32, u32> = FxHashMap::default();
    for &c in &live_cols {
        adj.insert(c, FxHashSet::default());
        in_deg.insert(c, 0);
    }
    let live_snap: Vec<u32> = live_cols.iter().copied().collect();
    for &c in &live_snap {
        let positions: Vec<(u32, usize)> = col_seqs.get(&c).unwrap()
            .iter().map(|(&s, &p)| (s, p)).collect();
        for (seq, pos) in positions {
            let next_raw = match seqpos_to_col.get(&(seq, pos + 1)) { Some(&x) => x, None => continue };
            let succ = find_col(next_raw, &mut merged_into);
            if succ == c || !live_cols.contains(&succ) { continue; }
            if adj.get(&c).unwrap().contains(&succ) { continue; }
            adj.get_mut(&c).unwrap().insert(succ);
            *in_deg.get_mut(&succ).unwrap() += 1;
        }
    }
    // Kahn's algorithm tie-broken by colIndex.
    let mut queue: Vec<(u32, u32)> = Vec::new(); // (idx, col)
    for &c in &live_snap {
        if *in_deg.get(&c).unwrap() == 0 {
            queue.push((*col_index.get(&c).unwrap(), c));
        }
    }
    queue.sort();
    let mut topo_order: Vec<u32> = Vec::new();
    while let Some((_idx, c)) = queue.first().copied() {
        queue.remove(0);
        topo_order.push(c);
        // collect successors before mutating in_deg
        let succs: Vec<u32> = adj.get(&c).unwrap().iter().copied().collect();
        for succ in succs {
            let d = in_deg.get_mut(&succ).unwrap();
            *d -= 1;
            if *d == 0 {
                let item = (*col_index.get(&succ).unwrap(), succ);
                let ins = queue.partition_point(|x| *x < item);
                queue.insert(ins, item);
            }
        }
    }
    let used_order: Vec<u32> = if topo_order.len() == live_cols.len() {
        topo_order
    } else {
        let mut v: Vec<u32> = live_snap.clone();
        v.sort_by_key(|c| *col_index.get(c).unwrap());
        v
    };

    let mut col_remap: FxHashMap<u32, u32> = FxHashMap::default();
    for (i, &c) in used_order.iter().enumerate() {
        col_remap.insert(c, i as u32);
    }

    let mut col_assignments: Vec<Vec<u32>> = Vec::with_capacity(n_seqs);
    for si in 0..n_seqs {
        let mut ca: Vec<u32> = Vec::with_capacity(args.seq_lengths[si]);
        for k in 0..args.seq_lengths[si] {
            let pos = k + 1;
            let raw = *seqpos_to_col.get(&(si as u32, pos)).unwrap();
            let live = find_col(raw, &mut merged_into);
            ca.push(*col_remap.get(&live).unwrap());
        }
        col_assignments.push(ca);
    }
    AnnealingResult { col_assignments, n_cols: used_order.len() as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two identical 4-residue sequences with hard 1.0 posteriors on the diagonal
    /// should collapse to 4 columns.
    #[test]
    fn identical_seqs_perfectly_align() {
        let mut matches: FxHashMap<(usize, usize), Real> = FxHashMap::default();
        for k in 1..=4 { matches.insert((k, k), 1.0); }
        let mut pp = FxHashMap::default();
        pp.insert((0u32, 1u32), PairPosterior { li: 4, lj: 4, matches });
        let res = sequence_annealing(AnnealingArgs {
            seq_lengths: &[4, 4],
            pair_posteriors: &pp,
            gap_factor: 1.0,
            edge_weight_threshold: 0.0,
            match_prob_threshold: 0.01,
        });
        assert_eq!(res.n_cols, 4);
        // Both sequences agree column-by-column
        for k in 0..4 {
            assert_eq!(res.col_assignments[0][k], res.col_assignments[1][k]);
        }
    }

    /// Empty input → empty result.
    #[test]
    fn empty() {
        let pp: FxHashMap<(u32, u32), PairPosterior> = FxHashMap::default();
        let res = sequence_annealing(AnnealingArgs {
            seq_lengths: &[0, 0],
            pair_posteriors: &pp,
            gap_factor: 1.0,
            edge_weight_threshold: 0.0,
            match_prob_threshold: 0.01,
        });
        assert_eq!(res.n_cols, 0);
    }

    /// Disjoint sequences (no matches) → each residue stays in its own column.
    #[test]
    fn no_matches_no_merges() {
        let matches: FxHashMap<(usize, usize), Real> = FxHashMap::default();
        let mut pp = FxHashMap::default();
        pp.insert((0u32, 1u32), PairPosterior { li: 3, lj: 3, matches });
        let res = sequence_annealing(AnnealingArgs {
            seq_lengths: &[3, 3],
            pair_posteriors: &pp,
            gap_factor: 1.0,
            edge_weight_threshold: 0.0,
            match_prob_threshold: 0.01,
        });
        assert_eq!(res.n_cols, 6);
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/fsa-amap.test.ts` — the structural half the existing three cannot
    // reach.
    //
    // ⛔ The three tests above feed HAND-MADE posteriors (hard 1.0 on a diagonal, or none at all), so
    // they exercise the merge bookkeeping on inputs where the answer is obvious. What they cannot see
    // is whether the annealer produces a VALID ALIGNMENT from REAL, soft, conflicting Forward-Backward
    // marginals — which is the only input it ever gets in production, since this is the `--aligner fsa`
    // warm start (`\secref{warmstart-profile-nj}`).
    // ========================================================================

    /// Pairwise Forward-Backward posteriors at PFAM-like indel rates, for three real sequences.
    fn real_posteriors() -> (Vec<usize>, FxHashMap<(u32, u32), PairPosterior>) {
        use crate::fsa::pair_fb::{build_pair_hmm_params, forward_backward};
        let pi = vec![0.27, 0.23, 0.28, 0.22];
        let a = pi.len();
        let mut q_rows = vec![vec![0.0; a]; a];
        for ai in 0..a {
            let mut row_sum = 0.0;
            for bi in 0..a {
                if ai != bi { q_rows[ai][bi] = pi[bi]; row_sum += pi[bi]; }
            }
            q_rows[ai][ai] = -row_sum;
        }
        // PFAM-ish rates (the TS suite's λ/μ), a moderate branch length.
        let params = build_pair_hmm_params(0.0297, 0.0300, 0.5, 0.6, &q_rows, &pi);
        let seqs: Vec<Vec<u32>> = vec![
            vec![0, 1, 2, 3, 0, 1, 2],
            vec![0, 1, 3, 0, 1, 2],
            vec![0, 2, 2, 3, 0, 1, 2, 1],
        ];
        let mut pp: FxHashMap<(u32, u32), PairPosterior> = FxHashMap::default();
        for i in 0..seqs.len() {
            for j in (i + 1)..seqs.len() {
                let r = forward_backward(&seqs[i], &seqs[j], &params, 0.01, None);
                pp.insert((i as u32, j as u32), PairPosterior {
                    li: seqs[i].len(), lj: seqs[j].len(), matches: r.match_post,
                });
            }
        }
        (seqs.iter().map(|s| s.len()).collect(), pp)
    }

    /// **From REAL soft posteriors, the annealer must still produce a VALID alignment.**
    ///
    /// ⛔ Two structural invariants, and neither is observable on the hard-diagonal fixtures above
    /// because there every merge is unambiguous:
    /// (1) **No column may hold two residues from the SAME sequence.** That is the defining constraint
    ///     of an alignment, and it is exactly what a greedy merge can violate once the posteriors
    ///     CONFLICT — which real marginals routinely do (residue i of X can have mass on two different
    ///     residues of Y).
    /// (2) **Column indices must be strictly INCREASING along each sequence.** A merge that reordered
    ///     two columns would produce a "crossing" alignment: still a partition, no longer an alignment.
    ///
    /// ⚠ The warm start feeds the MCMC's initial history, so a violation here is not a bad alignment —
    /// it is an input the kernel's own validators would reject (or worse, silently mis-peel).
    #[test]
    fn real_forward_backward_posteriors_anneal_to_a_valid_alignment() {
        let (lens, pp) = real_posteriors();
        let res = sequence_annealing(AnnealingArgs {
            seq_lengths: &lens,
            pair_posteriors: &pp,
            gap_factor: 1.0,
            edge_weight_threshold: 0.0,
            match_prob_threshold: 0.01,
        });

        // Each sequence reports one column per residue.
        for (s, &l) in lens.iter().enumerate() {
            assert_eq!(res.col_assignments[s].len(), l, "sequence {s} has {} assignments for {l} residues", res.col_assignments[s].len());
        }
        // (2) STRICTLY INCREASING along each sequence.
        for (s, cols) in res.col_assignments.iter().enumerate() {
            for w in cols.windows(2) {
                assert!(w[0] < w[1], "sequence {s} crosses: {cols:?}");
            }
        }
        // (1) NO column holds two residues of the same sequence — implied by (2) for a single sequence,
        //     so it is asserted as the explicit per-column count that a future non-monotone merge rule
        //     would break first.
        for (s, cols) in res.col_assignments.iter().enumerate() {
            let mut seen: FxHashMap<u32, usize> = FxHashMap::default();
            for &c in cols {
                *seen.entry(c).or_insert(0) += 1;
            }
            if let Some((&c, &n)) = seen.iter().find(|(_, &n)| n > 1) {
                panic!("sequence {s} has {n} residues in column {c}");
            }
            assert!(cols.iter().all(|&c| c < res.n_cols), "sequence {s} indexes past n_cols = {}", res.n_cols);
        }

        // ⛔ NON-VACUITY, two ways. The annealer must have MERGED something (otherwise `n_cols` is the
        //    total residue count and this is the no-matches case under another name), and it must not
        //    have collapsed everything (`n_cols` cannot be below the longest sequence).
        let total: usize = lens.iter().sum();
        let longest = *lens.iter().max().unwrap();
        assert!((res.n_cols as usize) < total, "nothing merged: n_cols = {} = total residues", res.n_cols);
        assert!(res.n_cols as usize >= longest, "n_cols = {} is below the longest sequence ({longest})", res.n_cols);
        // And the posteriors must genuinely be SOFT — a hard diagonal would make this the first test
        // over again.
        let soft = pp.values().flat_map(|p| p.matches.values()).filter(|&&v| v > 0.01 && v < 0.99).count();
        assert!(soft > 0, "every real posterior is 0 or 1 — the fixture is not soft");
    }

    /// **A TRANSITIVE same-sequence conflict must be REFUSED, not merged.**
    ///
    /// ⛔ The conflict is the one a greedy annealer cannot avoid by ordering: residue 1 of sequence 0
    /// has mass on BOTH residue 1 and residue 2 of sequence 1. Merging both would put two residues of
    /// sequence 1 in one column — not a bad alignment, but not an alignment at all.
    ///
    /// ⚠⚠ **DECLARED NON-ASSERTION, MEASURED — neither guard is individually load-bearing on any input
    /// I could construct.** Deleting the same-sequence check, deleting the cycle check, and deleting
    /// BOTH each leave every test in this module green. ✔ On this fixture only ONE merge survives
    /// anyway (`n_cols = 3`, with seq 0's residue 1 joining seq 1's residue 2 and the 0.9 edge NOT
    /// taken), so the greedy edge ordering declines the second merge before either guard is consulted.
    /// ⇒ what is asserted here is the OUTCOME — the alignment invariant — not the mechanism that
    /// produces it. Reaching the guards needs an input where two conflicting merges are both top-ranked
    /// at the moment they are offered, which is a fixture-construction problem this row does not
    /// solve.
    #[test]
    fn a_transitive_same_sequence_conflict_is_refused() {
        // Seq 0 (2 residues) vs seq 1 (2 residues): residue 1 of seq 0 is strongly tied to BOTH of
        // seq 1's residues. Only one of the two merges can survive.
        let mut m01: FxHashMap<(usize, usize), Real> = FxHashMap::default();
        m01.insert((1, 1), 0.9);
        m01.insert((1, 2), 0.85);
        m01.insert((2, 2), 0.5);
        let mut pp = FxHashMap::default();
        pp.insert((0u32, 1u32), PairPosterior { li: 2, lj: 2, matches: m01 });

        let res = sequence_annealing(AnnealingArgs {
            seq_lengths: &[2, 2],
            pair_posteriors: &pp,
            gap_factor: 1.0,
            edge_weight_threshold: 0.0,
            match_prob_threshold: 0.01,
        });

        // No column may hold both residues of sequence 1.
        let c1 = &res.col_assignments[1];
        assert_ne!(c1[0], c1[1], "both residues of sequence 1 landed in column {}", c1[0]);
        // Still strictly increasing in both sequences.
        for (s, cols) in res.col_assignments.iter().enumerate() {
            for w in cols.windows(2) {
                assert!(w[0] < w[1], "sequence {s} crosses: {cols:?}");
            }
        }
        // ⛔ NON-VACUITY: the conflict must have been REACHED — i.e. at least one merge happened, so
        //    the annealer really did get as far as proposing the second one.
        assert!(res.n_cols < 4, "nothing merged at all (n_cols = {}) — the conflict was never reached", res.n_cols);
        assert!(res.n_cols >= 2, "n_cols = {} is below the longest sequence", res.n_cols);
    }
}
