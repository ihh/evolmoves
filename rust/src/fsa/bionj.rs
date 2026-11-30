//! BioNJ tree reconstruction from a distance matrix.
//!
//! Gascuel 1997, "BIONJ: an improved version of the NJ algorithm based on
//! a simple model of sequence data".  Mirrors `ts/fsa/bionj.ts` exactly:
//! same variance recursion, same merging rule, same clipping policy
//! (branch lengths and variances ≥ 0).
//!
//! Output is in the evolmoves tree convention: branches as canonical
//! `BranchKey` (`make_branch_key`), branch lengths in a hash map, plus a
//! pair of node-name maps (forward and reverse).
//!
//! Leaves are nodes 0..n-1 (matching input order); internal nodes get
//! fresh IDs n, n+1, ...

use crate::numerics::math::Real;
use crate::tree::{Tree, BranchKey, Node, make_branch_key};
use rustc_hash::FxHashMap;

/// Branch-length map indexed by `BranchKey` (mirrors the TS `BranchLengthMap`).
pub type BranchLengthMap = FxHashMap<BranchKey, Real>;

#[derive(Clone, Debug)]
pub struct NodeNameMaps {
    pub node_to_name: FxHashMap<Node, String>,
    pub name_to_node: FxHashMap<String, Node>,
}

#[derive(Clone, Debug)]
pub struct BioNJResult {
    pub tree: Tree,
    pub branch_lengths: BranchLengthMap,
    pub node_names: NodeNameMaps,
}

pub fn bionj(distances: &[Vec<Real>], taxon_names: &[String]) -> BioNJResult {
    let n = distances.len();
    if n != taxon_names.len() {
        panic!("bionj: distance matrix size {} ≠ taxon_names length {}", n, taxon_names.len());
    }
    if n < 2 { panic!("bionj: need at least 2 taxa"); }

    // Active node set (initially leaves 0..n-1)
    let mut active: Vec<u32> = (0..n as u32).collect();

    // d[i] and v[i] are maps over active+merged nodes.
    let mut d: FxHashMap<u32, FxHashMap<u32, Real>> = FxHashMap::default();
    let mut v: FxHashMap<u32, FxHashMap<u32, Real>> = FxHashMap::default();
    for i in 0..n as u32 {
        let mut di: FxHashMap<u32, Real> = FxHashMap::default();
        let mut vi: FxHashMap<u32, Real> = FxHashMap::default();
        for j in 0..n as u32 {
            di.insert(j, distances[i as usize][j as usize]);
            vi.insert(j, distances[i as usize][j as usize]);
        }
        d.insert(i, di);
        v.insert(i, vi);
    }

    let mut tree: Tree = Tree::default();
    let mut bls: BranchLengthMap = BranchLengthMap::default();
    let mut node_to_name: FxHashMap<Node, String> = FxHashMap::default();
    let mut name_to_node: FxHashMap<String, Node> = FxHashMap::default();
    for i in 0..n {
        node_to_name.insert(i as Node, taxon_names[i].clone());
        name_to_node.insert(taxon_names[i].clone(), i as Node);
    }

    let mut next_id: u32 = n as u32;

    while active.len() > 3 {
        // Net divergence r(i) = Σ_k d(i, k) for k in active
        let mut r: FxHashMap<u32, Real> = FxHashMap::default();
        for &i in &active {
            let di = d.get(&i).unwrap();
            let mut s = 0.0;
            for &k in &active {
                if k == i { continue; }
                s += *di.get(&k).unwrap();
            }
            r.insert(i, s);
        }
        let cap_n = active.len() as Real;

        // Q(i, j) = (N − 2) d(i, j) − r(i) − r(j); pick minimising pair.
        let mut best_i: i64 = -1;
        let mut best_j: i64 = -1;
        let mut best_q = Real::INFINITY;
        for a in 0..active.len() {
            for b in (a + 1)..active.len() {
                let i = active[a];
                let j = active[b];
                let q = (cap_n - 2.0) * *d.get(&i).unwrap().get(&j).unwrap()
                      - *r.get(&i).unwrap() - *r.get(&j).unwrap();
                if q < best_q { best_q = q; best_i = i as i64; best_j = j as i64; }
            }
        }
        assert!(best_i >= 0 && best_j >= 0, "bionj: no joinable pair found");
        let i = best_i as u32;
        let j = best_j as u32;
        let u = next_id;
        next_id += 1;

        let dij = *d.get(&i).unwrap().get(&j).unwrap();
        let ri = *r.get(&i).unwrap();
        let rj = *r.get(&j).unwrap();
        let diu = 0.5 * (dij + (ri - rj) / (cap_n - 2.0));
        let dju = dij - diu;
        let diu_clip = diu.max(0.0);
        let dju_clip = dju.max(0.0);

        tree.insert(make_branch_key(i, u));
        tree.insert(make_branch_key(j, u));
        bls.insert(make_branch_key(i, u), diu_clip);
        bls.insert(make_branch_key(j, u), dju_clip);
        let anc_name = format!("anc_{}", u);
        node_to_name.insert(u as Node, anc_name.clone());
        name_to_node.insert(anc_name, u as Node);

        // λ for variance-weighted merging
        let vij = *v.get(&i).unwrap().get(&j).unwrap();
        let mut lam_sum = 0.0;
        for &k in &active {
            if k == i || k == j { continue; }
            lam_sum += *v.get(&j).unwrap().get(&k).unwrap()
                     - *v.get(&i).unwrap().get(&k).unwrap();
        }
        let mut lam = 0.5;
        if vij > 0.0 && cap_n > 2.0 {
            lam = 0.5 + lam_sum / (2.0 * (cap_n - 2.0) * vij);
            lam = lam.clamp(0.0, 1.0);
        }

        // d(u, k), v(u, k) per BioNJ recursion
        let mut du_row: FxHashMap<u32, Real> = FxHashMap::default();
        let mut vu_row: FxHashMap<u32, Real> = FxHashMap::default();
        du_row.insert(u, 0.0);
        vu_row.insert(u, 0.0);
        for &k in &active {
            if k == i || k == j { continue; }
            let dik = *d.get(&i).unwrap().get(&k).unwrap();
            let djk = *d.get(&j).unwrap().get(&k).unwrap();
            let vik = *v.get(&i).unwrap().get(&k).unwrap();
            let vjk = *v.get(&j).unwrap().get(&k).unwrap();
            let duk = lam * (dik - diu) + (1.0 - lam) * (djk - dju);
            let vuk = lam * vik + (1.0 - lam) * vjk - lam * (1.0 - lam) * vij;
            let duk_c = duk.max(0.0);
            let vuk_c = vuk.max(0.0);
            du_row.insert(k, duk_c);
            vu_row.insert(k, vuk_c);
            d.get_mut(&k).unwrap().insert(u, duk_c);
            v.get_mut(&k).unwrap().insert(u, vuk_c);
        }
        d.insert(u, du_row);
        v.insert(u, vu_row);

        // Drop i and j from active; add u.
        active.retain(|&x| x != i && x != j);
        active.push(u);
    }

    // Final cleanup
    if active.len() == 3 {
        let a = active[0];
        let b = active[1];
        let c = active[2];
        let u = next_id;
        next_id += 1;  // kept for symmetry with TS even though unused below
        let _ = next_id;
        let dab = *d.get(&a).unwrap().get(&b).unwrap();
        let dac = *d.get(&a).unwrap().get(&c).unwrap();
        let dbc = *d.get(&b).unwrap().get(&c).unwrap();
        let dau = (0.5 * (dab + dac - dbc)).max(0.0);
        let dbu = (0.5 * (dab + dbc - dac)).max(0.0);
        let dcu = (0.5 * (dac + dbc - dab)).max(0.0);
        tree.insert(make_branch_key(a, u));
        tree.insert(make_branch_key(b, u));
        tree.insert(make_branch_key(c, u));
        bls.insert(make_branch_key(a, u), dau);
        bls.insert(make_branch_key(b, u), dbu);
        bls.insert(make_branch_key(c, u), dcu);
        let anc_name = format!("anc_{}", u);
        node_to_name.insert(u as Node, anc_name.clone());
        name_to_node.insert(anc_name, u as Node);
    } else if active.len() == 2 {
        let a = active[0];
        let b = active[1];
        let dab = *d.get(&a).unwrap().get(&b).unwrap();
        tree.insert(make_branch_key(a, b));
        bls.insert(make_branch_key(a, b), dab.max(0.0));
    }

    BioNJResult {
        tree,
        branch_lengths: bls,
        node_names: NodeNameMaps { node_to_name, name_to_node },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4-taxon cherry: A-B closer than C-D; expect AB and CD to merge first.
    #[test]
    fn four_taxon_cherry() {
        let dist = vec![
            vec![0.0, 0.1, 0.5, 0.5],
            vec![0.1, 0.0, 0.5, 0.5],
            vec![0.5, 0.5, 0.0, 0.1],
            vec![0.5, 0.5, 0.1, 0.0],
        ];
        let names = vec!["A".to_string(), "B".to_string(), "C".to_string(), "D".to_string()];
        let r = bionj(&dist, &names);
        // 4 leaves → 1 internal node from the cherry merges → BionJ adds a final
        // root for the 3 remaining active nodes → 5 branches total.
        // (Actually: 4 → 3 → 3-node finalise → 4 internals → 5 edges.)
        // Topology contains cherries (A,B) and (C,D).
        assert!(r.tree.len() >= 4, "expected ≥ 4 edges; got {}", r.tree.len());
        // All leaves present in node_names
        for nm in &names {
            assert!(r.node_names.name_to_node.contains_key(nm));
        }
    }

    /// ★★ **W12 port of `ts/__tests__/fsa-bionj.test.ts` — the negative-length CLIPPING guard.**
    ///
    /// ⛔ `rust/tests/fsa_parity.rs` pins BioNJ by comparing the exact branch list against a committed
    /// TS-derived fixture. That is a strong differential check and a WEAK property check: it asserts
    /// *"equal to this frozen output"*, so a negative length frozen into the fixture would pass
    /// forever. ✔ Measured — no Rust test fed a NON-ADDITIVE matrix, the only input that reaches the
    /// clip at `bionj.rs:108-109`.
    ///
    /// ⚠⚠ **THE FIXTURE IS MEASURED, NOT DESIGNED — my first attempt was VACUOUS.** I hand-built three
    /// "badly non-additive" matrices (triangle-inequality violations, near-degenerate, one-far-outlier)
    /// and the test passed with `.max(0.0)` REMOVED: none of them actually drove a length negative.
    /// ✔ A search then measured that a plain UNIFORM-RANDOM matrix does so in **3282 of 4000** trials —
    /// which is why the reference uses `Math.random()`, and why reasoning about what "ought to" be
    /// badly conditioned was the wrong move. The matrix below is one that was MEASURED to produce
    /// `-0.1727` pre-clip.
    ///
    /// ⚠ Fixed values rather than live randomness: a cargo test that fails one run in fifty is worse
    /// than none. The deterministic sweep after it restores the reference's coverage breadth.
    #[test]
    fn a_non_additive_matrix_still_yields_only_non_negative_branch_lengths() {
        let names: Vec<String> = ["A", "B", "C", "D", "E", "F"].iter().map(|s| s.to_string()).collect();

        // MEASURED to yield a branch length of -0.17272596393013373 with the clip removed.
        let measured: Vec<Vec<Real>> = vec![
            vec![0.0, 0.3327370937913656, 0.6608666586689651, 0.37458109064027667, 0.3810614515095949, 0.36256937542930245],
            vec![0.3327370937913656, 0.0, 0.029090759344398975, 0.08945023454725742, 0.22175098350271583, 0.5424583083949983],
            vec![0.6608666586689651, 0.029090759344398975, 0.0, 0.6558490199968219, 0.5135549982078373, 0.8542966921813786],
            vec![0.37458109064027667, 0.08945023454725742, 0.6558490199968219, 0.0, 0.256735485047102, 0.2931836233474314],
            vec![0.3810614515095949, 0.22175098350271583, 0.5135549982078373, 0.256735485047102, 0.0, 0.45317005971446633],
            vec![0.36256937542930245, 0.5424583083949983, 0.8542966921813786, 0.2931836233474314, 0.45317005971446633, 0.0],
        ];
        check_non_negative(&measured, &names, "the measured negative-length matrix");

        // …and a deterministic sweep of uniform-random matrices, mirroring the reference's
        // `Math.random()` breadth without run-to-run flakiness. ✔ ~82% of these reach the clip.
        let mut st: u64 = 12345;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f64) / 2147483648.0
        };
        for trial in 0..64 {
            let n = 6;
            let mut d = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in (i + 1)..n {
                    let v = rnd();
                    d[i][j] = v;
                    d[j][i] = v;
                }
            }
            check_non_negative(&d, &names, &format!("random trial {trial}"));
        }
    }

    /// Shared assertion for the clipping test: every branch finite and >= 0, every taxon retained.
    fn check_non_negative(dist: &[Vec<Real>], names: &[String], what: &str) {
        let r = bionj(dist, names);
        assert!(!r.tree.is_empty(), "{what}: BioNJ produced no tree");
        for (br, bl) in r.branch_lengths.iter() {
            assert!(bl.is_finite(), "{what}: branch {br:?} length is not finite ({bl})");
            assert!(
                *bl >= 0.0,
                "{what}: branch {br:?} has NEGATIVE length {bl} — the clip at bionj.rs:108-109 did not \
                 fire. A negative branch makes the initial likelihood -inf and the chain cannot start, \
                 which is the failure this guard exists to prevent."
            );
        }
        for nm in names {
            assert!(r.node_names.name_to_node.contains_key(nm), "{what}: lost taxon {nm}");
        }
    }

    /// The property `four_taxon_cherry` is named for but does not assert: the CHERRIES.
    ///
    /// ⚠ `tree.len() >= 4` holds for any tree at all on 4 taxa, so the existing test would pass against
    /// an implementation that grouped (A,C) and (B,D) — the one thing a distance method is supposed to
    /// get right.
    #[test]
    fn an_additive_cherry_matrix_groups_the_close_pairs_together() {
        let dist = vec![
            vec![0.0, 0.2, 0.6, 0.6],
            vec![0.2, 0.0, 0.6, 0.6],
            vec![0.6, 0.6, 0.0, 0.2],
            vec![0.6, 0.6, 0.2, 0.0],
        ];
        let names: Vec<String> = ["A", "B", "C", "D"].iter().map(|s| s.to_string()).collect();
        let r = bionj(&dist, &names);
        let node = |n: &str| *r.node_names.name_to_node.get(n).expect("taxon present");

        // The internal neighbour of a leaf, via the branch set — leaf ⟺ degree 1, so each has exactly one.
        let parent = |leaf: Node| -> Node {
            let mut found = None;
            for &b in r.tree.iter() {
                let (lo, hi) = crate::tree::parse_branch(b);
                if lo == leaf {
                    found = Some(hi);
                } else if hi == leaf {
                    found = Some(lo);
                }
            }
            found.expect("every leaf has a parent")
        };

        let (pa, pb, pc, pd) = (parent(node("A")), parent(node("B")), parent(node("C")), parent(node("D")));
        assert_eq!(pa, pb, "A and B are the close pair and must share an internal neighbour");
        assert_eq!(pc, pd, "C and D are the close pair and must share an internal neighbour");
        assert_ne!(pa, pc, "the two cherries must be DISTINCT internal nodes, not one star");
        for bl in r.branch_lengths.values() {
            assert!(bl.is_finite() && *bl >= 0.0, "additive input must give non-negative lengths");
        }
    }

    #[test]
    fn two_taxa_single_branch() {
        let dist = vec![vec![0.0, 0.3], vec![0.3, 0.0]];
        let names = vec!["A".to_string(), "B".to_string()];
        let r = bionj(&dist, &names);
        assert_eq!(r.tree.len(), 1);
        let &bl = r.branch_lengths.values().next().unwrap();
        assert!((bl - 0.3).abs() < 1e-12);
    }
}
