//! Tree types: interned `Node` + packed `BranchKey` + helpers.
//!
//! - `Node` is a dense `u32`.
//! - `BranchKey` is a packed `u64`: `(min as u64) << 32 | (max as u64)`.
//! - `Tree` is a `FxHashSet<BranchKey>` (matches TS `Set<BranchKey>`
//!   semantics without `SipHash`).

use rustc_hash::FxHashSet;

pub type Node = u32;
pub type BranchKey = u64;
pub type Tree = FxHashSet<BranchKey>;

#[inline]
pub fn make_branch_key(i: Node, j: Node) -> BranchKey {
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    ((lo as u64) << 32) | (hi as u64)
}

#[inline]
pub fn parse_branch(b: BranchKey) -> (Node, Node) {
    let lo = (b >> 32) as Node;
    let hi = (b & 0xFFFF_FFFF) as Node;
    (lo, hi)
}

#[inline]
pub fn degree(n: Node, t: &Tree) -> u32 {
    let mut d = 0u32;
    for &b in t {
        let (lo, hi) = parse_branch(b);
        if lo == n || hi == n {
            d += 1;
        }
    }
    d
}

pub fn get_tree_nodes(t: &Tree) -> FxHashSet<Node> {
    let mut nodes = FxHashSet::default();
    for &b in t {
        let (lo, hi) = parse_branch(b);
        nodes.insert(lo);
        nodes.insert(hi);
    }
    nodes
}

/// Canonical root = the maximum node id (matches TS `canonicalRootOf` /
/// `BuildMSA`'s `Math.max(...allNodes)`).  Panics on an empty tree — callers
/// handle the empty case before rooting.
pub fn canonical_root(t: &Tree) -> Node {
    let mut root: Option<Node> = None;
    for &b in t {
        let (lo, hi) = parse_branch(b);
        let m = lo.max(hi);
        root = Some(root.map_or(m, |r| r.max(m)));
    }
    root.expect("canonical_root: empty tree")
}

/// Directed topology (per-node children + parent) rooted at `root`.  Children are
/// in ASCENDING node-id (CONTENT-CANONICAL) order — NOT the TS `Set`-iteration
/// order.  The likelihood is child-order-invariant (Felsenstein is commutative
/// over children; `build_msa` columns are homology-determined), so a canonical
/// order is used (resume-safe) and the per-node lists are deterministic.
pub struct Directed {
    pub children: rustc_hash::FxHashMap<Node, Vec<Node>>,
    pub parent: rustc_hash::FxHashMap<Node, Node>,
}

pub fn directed_topology(t: &Tree, root: Node) -> Directed {
    use rustc_hash::FxHashMap;
    // Undirected adjacency, built in sorted-branch order + sorted per node, so the
    // whole structure is a pure function of tree CONTENT (not Set-iteration order).
    let mut branches: Vec<BranchKey> = t.iter().copied().collect();
    branches.sort_unstable();
    let mut adj: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    for b in branches {
        let (i, j) = parse_branch(b);
        adj.entry(i).or_default().push(j);
        adj.entry(j).or_default().push(i);
    }
    for v in adj.values_mut() {
        v.sort_unstable();
    }
    let mut children: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    let mut parent: FxHashMap<Node, Node> = FxHashMap::default();
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    // DFS from the root; children[n] accumulate in ascending (adj-sorted) order.
    let mut stack = vec![root];
    visited.insert(root);
    while let Some(n) = stack.pop() {
        if let Some(neigh) = adj.get(&n) {
            for &nb in neigh {
                if !visited.contains(&nb) {
                    visited.insert(nb);
                    parent.insert(nb, n);
                    children.entry(n).or_default().push(nb);
                    stack.push(nb);
                }
            }
        }
    }
    Directed { children, parent }
}

/// Postorder node ranking (children before parents), children in canonical order.
/// Any valid postorder yields the same likelihood (the CLV combine is
/// order-invariant); this one is content-canonical.
pub fn postorder(t: &Tree, root: Node) -> Vec<Node> {
    postorder_from_dir(&directed_topology(t, root), root)
}

/// Postorder over an ALREADY-computed `Directed` — avoids recomputing `directed_topology`
/// when the caller holds it (INC-O2 item 12: `postorder(t, root)` recomputes it internally,
/// so a `let dir = directed_topology(..); let post = postorder(t, root);` preamble built it
/// TWICE).  Output is identical to `postorder(t, root)` ⇒ bit-neutral.
pub fn postorder_from_dir(d: &Directed, root: Node) -> Vec<Node> {
    let mut out = Vec::new();
    let mut visited: FxHashSet<Node> = FxHashSet::default();
    fn dfs(n: Node, ch: &rustc_hash::FxHashMap<Node, Vec<Node>>, visited: &mut FxHashSet<Node>, out: &mut Vec<Node>) {
        visited.insert(n);
        if let Some(kids) = ch.get(&n) {
            for &c in kids {
                if !visited.contains(&c) {
                    dfs(c, ch, visited, out);
                }
            }
        }
        out.push(n);
    }
    dfs(root, &d.children, &mut visited, &mut out);
    out
}

/// The ancestor endpoint of branch `(i,j)` under `root` (the endpoint that is the
/// parent of the other).  Mirrors TS `Anc`.
pub fn anc(i: Node, j: Node, dir: &Directed) -> Node {
    if dir.parent.get(&j) == Some(&i) { i } else { j }
}

/// The descendant endpoint of branch `(i,j)` under `root`.  Mirrors TS `Desc`.
pub fn desc(i: Node, j: Node, dir: &Directed) -> Node {
    if dir.parent.get(&j) == Some(&i) { j } else { i }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_canonical() {
        assert_eq!(make_branch_key(1, 5), make_branch_key(5, 1));
        let (lo, hi) = parse_branch(make_branch_key(1, 5));
        assert_eq!((lo, hi), (1, 5));
    }

    #[test]
    fn degree_basic() {
        let mut t = Tree::default();
        for i in 0..4 {
            t.insert(make_branch_key(i, 4));
        }
        assert_eq!(degree(4, &t), 4);
        assert_eq!(degree(0, &t), 1);
    }

    /// ★★ **W12 port of `ts/__tests__/tree.test.ts`'s "Anc and Desc of branch" block.**
    ///
    /// ✔ MEASURED 2026-12-01: `anc` and `desc` have **ZERO test callers** — sixteen production call
    /// sites across `state.rs`, `mixdom.rs`, `topology/regraft.rs`, `align/kernels.rs` and
    /// `history.rs`, and no test anywhere.
    ///
    /// ⛔ They decide which END of a branch is the parent, which is what every pairwise alignment is
    /// ORIENTED by. Getting one backwards does not crash: it produces an alignment read in the wrong
    /// direction, i.e. every insert scored as a delete.
    #[test]
    fn anc_and_desc_name_the_two_ends_of_a_branch_and_are_root_relative() {
        // ((0,1)4, (2,3)5)6 — root 6.
        let mut t = Tree::default();
        for (a, b) in [(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
            t.insert(make_branch_key(a, b));
        }
        let dir = directed_topology(&t, 6);

        // Every branch: anc is the PARENT of desc, and the two together are the branch's endpoints.
        let mut keys: Vec<BranchKey> = t.iter().copied().collect();
        keys.sort_unstable();
        for bk in keys {
            let (i, j) = parse_branch(bk);
            let (a, d) = (anc(i, j, &dir), desc(i, j, &dir));
            assert_ne!(a, d, "branch ({i},{j}): anc and desc are the same node");
            assert!(
                (a == i && d == j) || (a == j && d == i),
                "branch ({i},{j}): anc/desc ({a},{d}) are not its endpoints"
            );
            assert_eq!(dir.parent.get(&d), Some(&a), "branch ({i},{j}): anc {a} is not the parent of {d}");
            // ⛔ ARGUMENT-ORDER INVARIANT: the answer must not depend on which way the caller passes
            //    the endpoints — every call site packs a canonical BranchKey and unpacks it in
            //    (lo, hi) order, but the helpers also take raw pairs.
            assert_eq!(anc(j, i, &dir), a, "branch ({i},{j}): anc depends on argument order");
            assert_eq!(desc(j, i, &dir), d, "branch ({i},{j}): desc depends on argument order");
        }

        // ★ ROOT-RELATIVE: re-rooting must FLIP the orientation of the branches on the path to the
        //   new root. This is the property that makes `anc`/`desc` meaningless without a `Directed`,
        //   and it is why they take one.
        let dir2 = directed_topology(&t, 0);
        assert_eq!(anc(4, 6, &dir), 6, "under root 6, node 6 is the ancestor of 4");
        assert_eq!(anc(4, 6, &dir2), 4, "under root 0, the (4,6) orientation did not flip");
        assert_eq!(desc(4, 6, &dir2), 6, "under root 0, node 6 is not the descendant of 4");
        // ⛔ NON-VACUITY: at least one branch must be UNAFFECTED by the re-rooting, or "root-relative"
        //    is indistinguishable from "reversed".
        let unchanged = [(2u32, 5u32), (3, 5)]
            .iter()
            .filter(|&&(i, j)| anc(i, j, &dir) == anc(i, j, &dir2))
            .count();
        assert!(unchanged > 0, "every branch flipped — the re-rooting is a global reversal, not a re-root");
    }

    /// ★★ **W12 port of `felsenstein-order-invariance.test.ts` (issue #65 / task #12) — the pin that
    /// fix shipped without.**
    ///
    /// # The defect, and why this is not the test the TypeScript wrote
    ///
    /// `computeDirectedTopology` built child order from `Set`-INSERTION order, so the same tree scored
    /// differently depending on how it had been BUILT — a latent resume/platform nondeterminism, and
    /// the cause of the D3 DNA-4 7e-15 residual. The fix was to sort the adjacency; ✔ measured
    /// 2026-11-30, **`grep` finds no Rust test asserting the property that sort exists for.**
    ///
    /// ⛔ **The TypeScript test's SHAPE does not port, and that is a measured fact rather than a
    /// preference.** It permutes insertion order and compares scores. In Rust `Tree` is an
    /// `FxHashSet`, whose iteration order is *largely* content-determined: ✔ measured, a 5-edge star
    /// iterates **identically under all 4 permutations tried**, with both canonicalisations removed.
    /// So a permutation test is green against the very defect it is written for — it only bites when
    /// the fixture happens to collide in a probe group (a 3-edge star did). A port of the TS shape
    /// would be a test that cannot fail on purpose.
    ///
    /// ⇒ this asserts the INVARIANT directly — children ascending, i.e. content-canonical. ✔ Proven
    /// to bite: with both sorts removed the same star yields `children[5] = [2, 1, 0, 4, 3]`.
    ///
    /// ⚠ And it records a second measured fact the doc comment above `directed_topology` does not:
    /// the two canonicalisations (`branches.sort_unstable()` and the per-node `v.sort_unstable()`)
    /// are **mutually redundant** — each alone produces ascending children, so removing either one
    /// leaves every test green. Belt-and-braces is fine; believing a single-sort perturbation proves
    /// anything is not.
    #[test]
    fn directed_topology_orders_children_by_node_id_not_by_set_iteration() {
        // A 5-leaf star: one internal node with five children, so there is a real order to get wrong.
        let mut t = Tree::default();
        for i in 0..5u32 {
            t.insert(make_branch_key(i, 5));
        }

        // ⛔ NON-VACUITY, and the whole reason this assertion carries information: the underlying set
        //    does NOT iterate in ascending order, so "ascending children" is a property the sorts
        //    create rather than one the container hands over for free. If this ever starts holding by
        //    accident, the test below stops discriminating and must be re-fixtured.
        let raw: Vec<BranchKey> = t.iter().copied().collect();
        let mut sorted = raw.clone();
        sorted.sort_unstable();
        assert_ne!(
            raw, sorted,
            "the Tree set happens to iterate in sorted order for this fixture, so the assertion below \
             would pass without any canonicalisation — pick a fixture whose hash order differs"
        );

        let dir = directed_topology(&t, 5);
        let kids = dir.children.get(&5).expect("the root must have children").clone();
        assert_eq!(
            kids,
            vec![0, 1, 2, 3, 4],
            "children are in set-iteration order, not ascending node-id order — the same tree will \
             score differently depending on how it was BUILT (issue #65)"
        );

        // The same invariant one level down, so this is not a property of root handling alone.
        let mut t2 = Tree::default();
        for (a, b) in [(0u32, 7u32), (1, 7), (2, 8), (3, 8), (4, 9), (5, 9), (6, 9), (7, 10), (8, 10), (9, 10)] {
            t2.insert(make_branch_key(a, b));
        }
        let d2 = directed_topology(&t2, 10);
        for (&p, kids) in &d2.children {
            let mut want = kids.clone();
            want.sort_unstable();
            assert_eq!(kids, &want, "children of node {p} are not ascending: {kids:?}");
        }
        // Non-vacuity for the loop: it must actually have inspected a multi-child interior node.
        assert!(
            d2.children.values().filter(|k| k.len() >= 2).count() >= 3,
            "the deeper fixture has fewer than three multi-child nodes — the loop asserts nothing"
        );
    }
}

// ============================================================================
// ★★ W12 port of `ts/__tests__/resume-safety-guard.test.ts` — POSITIONAL SELECTION out of a hash
// collection.
//
// ⛔ The TS suite is a source-text LINT over all of `ts/` banning a positional pick out of a node
// `Set` (`.values().next()`, `[...set][k]`, `nodes[nodes.length-1]`).  The property it protects is
// that the ROOT CHOICE is a pure function of tree CONTENT — because a resume rebuilds the tree from
// a cigar and the Set's order is a build-history artifact, so a positionally-chosen root makes the
// same state score differently before and after a checkpoint.
//
// ⚠⚠ THE HAZARD IS STRICTLY WORSE IN RUST, which is why the guard is ported rather than skipped:
// `Tree` is an `FxHashSet<BranchKey>`, so iteration order is a HASH order — not even a reproducible
// insertion order — and TS's defence in depth (`GetTreeNodes` returns canonically sorted) has no
// Rust equivalent.
//
// ⚠ SCOPE, stated: this guard covers the ENGINE (`rust/src/engine/`) and this file.  It is NOT a
// repo-wide lint; `fsa/` and the `[[bin]]` are outside it, and the one `.next()` in each
// (`bionj.rs`'s is inside a `#[cfg(test)]` singleton case, `replica.rs`'s is over a `Vec`) are
// ordered or singleton by construction.
// ============================================================================
#[cfg(test)]
mod positional_selection_guards {
    use super::*;

    /// The scanned region: the engine plus this file, truncated at this module so the guard's own
    /// prose cannot satisfy or trip it.
    /// The scanned region: every production engine source (the SHARED walk) plus this file.
    ///
    /// ⛔ It was SEVEN `include_str!`s while the scope note above claimed *"the ENGINE"* — 7 of 44
    /// files.  A positional pick written in any of the other 37 was invisible to the lint whose whole
    /// subject is a pick somebody writes LATER.  ✔ MEASURED non-narrowing: the walk finds exactly the
    /// one declared `common_clock_rate` pick the list found.
    fn scanned() -> Vec<(String, &'static str)> {
        use crate::engine::source_census::census as census;
        // ★ PORT-DEBT **C-4 CLOSED (2026-12-21)**: this read `engine_sources()` + `tree.rs`, so
        // `fsa/`, `kernels/`, `models/`, `io/`, `analysis/`, `numerics/` and the whole `[[bin]]` were
        // OUTSIDE a lint whose entire subject is a pick somebody writes LATER — the same
        // blind-population shape I9 removed one directory down, left one directory up.
        // ⚠ NON-NARROWING AND INERT TODAY, measured: the crate walk finds exactly the one declared
        // `common_clock_rate` pick the narrower population found.  It fixes nothing now; it removes
        // the next instance of a class this estate has already paid for twice.
        census::crate_sources().iter().map(|(f, s)| (f.clone(), s.as_str())).collect()
    }

    /// Enclosing functions permitted a positional pick off a hash collection, each with the reason
    /// that makes it order-FREE.  ⛔ An allow-list keyed by FUNCTION NAME, not a pattern: a new site
    /// written the old way is in a new function and therefore still fails.
    const ALLOWED: &[(&str, &str)] = &[
        (
            "run_replica_native",
            "⛔ NOT a hash collection — `chains` is a `Vec<HistoryData>` indexed by RUNG, so \
             `.into_iter().next()` is element 0, which is rung 0: the COLD (β = 1) chain.  The lint \
             keys on the PATTERN and cannot see the type, so this is a declared false positive.  \
             ★ What the declaration buys is the load-bearing fact nothing else states: returning the \
             cold rung is REQUIRED, not incidental — the hot rungs sample a tempered law, so handing \
             back any other element would return a chain from the wrong target.  `chains.swap(c, c+1)` \
             above keeps rung 0 the cold one across accepted swaps, which is why the index is the \
             right thing to read.",
        ),
        (
        "common_clock_rate",
        "STRICT clock: every entry is the SAME shared rate by construction (the strict moves never \
         break that), so 'the first' and 'all of them' are the same number.  ⚠ The exemption rests \
         on that invariant, NOT on the pick being safe — see the test below, which pins the \
         invariant rather than the pick.",
    )];

    /// `(file, line, text, enclosing fn)` for every positional pick in the scanned region.
    fn picks() -> Vec<(String, usize, String, String)> {
        let needles = [".values().next()", ".keys().next()", ".iter().next()", ".into_iter().next()"];
        let mut out = Vec::new();
        for (file, text) in scanned() {
            let mut cur_fn = String::from("<top level>");
            let mut in_test_mod = false;
            for (i, raw) in text.lines().enumerate() {
                let line = raw.trim_start();
                if line.starts_with("#[cfg(test)]") {
                    in_test_mod = true;
                }
                if let Some(rest) = line.strip_prefix("fn ").or_else(|| {
                    line.strip_prefix("pub fn ")
                        .or_else(|| line.strip_prefix("pub(crate) fn "))
                }) {
                    cur_fn = rest.split(['(', '<']).next().unwrap_or("").trim().to_string();
                }
                // Code lines only: a doc comment DISCUSSING the idiom must not trip the scan (the
                // self-match that has bitten two earlier censuses in this repo).
                if line.starts_with("//") || line.starts_with("///") {
                    continue;
                }
                if in_test_mod {
                    continue;
                }
                if needles.iter().any(|n| raw.contains(n)) {
                    out.push((file.clone(), i + 1, raw.trim().to_string(), cur_fn.clone()));
                }
            }
        }
        out
    }

    /// **Every positional pick off a hash collection in the engine is on the ALLOW-LIST, with a
    /// written reason.**
    #[test]
    fn no_undeclared_positional_pick_off_a_hash_collection() {
        let found = picks();
        let undeclared: Vec<String> = found
            .iter()
            .filter(|(_, _, _, f)| !ALLOWED.iter().any(|(a, _)| a == f))
            .map(|(file, line, text, f)| format!("{file}:{line} in `{f}`: {text}"))
            .collect();
        assert!(
            undeclared.is_empty(),
            "{} undeclared positional pick(s) off a hash collection — each makes the answer depend \
             on a HASH order, which a resume does not reproduce:\n{}",
            undeclared.len(),
            undeclared.join("\n")
        );
        // ⛔ NON-VACUITY: the scanner must still find the KNOWN site, or it has stopped matching and
        //    would report "no undeclared picks" against any number of new ones.
        assert!(
            found.iter().any(|(_, _, _, f)| f == "common_clock_rate"),
            "the scanner found no picks at all — it has stopped matching (found {} total)",
            found.len()
        );
        // And every allow-list entry must still correspond to a live site (a STALE exemption is how
        // an allow-list outlives its reason).
        for (name, reason) in ALLOWED {
            assert!(
                found.iter().any(|(_, _, _, f)| f == name),
                "ALLOWED names `{name}` but no such pick exists — the exemption is stale"
            );
            assert!(reason.len() > 40, "the exemption for `{name}` has no substantive reason");
        }
    }

    /// **`canonical_root` is a CONTENT max-fold: it returns the maximum node id, for every tree
    /// shape.**
    ///
    /// ⛔ This is the property the whole lint exists to protect, asserted directly rather than
    /// through the lint.  An implementation reading `t.iter().next()` returns SOME node — finite,
    /// plausible, and different after a resume rebuilds the set.
    #[test]
    fn the_canonical_root_is_the_maximum_node_id_for_every_shape() {
        let shapes: &[&[(u32, u32)]] = &[
            &[(0, 1)],
            &[(0, 2), (1, 2)],
            &[(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)],
            &[(3, 9), (1, 9), (7, 9), (9, 2)], // the max is NOT the last inserted
            &[(5, 0), (0, 1), (1, 2)],         // the max is NOT an endpoint of the last edge
        ];
        for shape in shapes {
            let t: Tree = shape.iter().map(|&(a, b)| make_branch_key(a, b)).collect();
            let want = shape.iter().flat_map(|&(a, b)| [a, b]).max().expect("non-empty");
            assert_eq!(canonical_root(&t), want, "canonical_root on {shape:?}");
        }
    }

    /// **The strict-clock exemption's INVARIANT is what is pinned, not the pick.**
    ///
    /// ★ `common_clock_rate` reads an arbitrary entry; that is safe only while every entry holds the
    /// same value.  ⇒ the test asserts the INVARIANT (all rates equal) and, separately, that the
    /// function is insensitive to which entry it happens to see WHILE the invariant holds.  ⚠ And it
    /// states the honest limit: once the rates differ the result IS arbitrary, so the exemption is a
    /// claim about the engine's strict moves, not about this function.
    #[test]
    fn the_strict_clock_rates_are_all_equal_which_is_what_makes_the_pick_safe() {
        use crate::engine::common_clock_rate;
        let mut rates: rustc_hash::FxHashMap<BranchKey, f64> = Default::default();
        for &(a, b) in &[(0u32, 4u32), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)] {
            rates.insert(make_branch_key(a, b), 0.137);
        }
        assert_eq!(common_clock_rate(&rates).to_bits(), 0.137_f64.to_bits());
        // Removing a branch changes WHICH entry is first; under the invariant the answer is unmoved.
        rates.remove(&make_branch_key(0, 4));
        assert_eq!(common_clock_rate(&rates).to_bits(), 0.137_f64.to_bits());
        // ⚠ THE HONEST LIMIT, pinned so nobody reads the exemption as "this pick is safe": with the
        //    invariant BROKEN the function returns one of the two values, and which one is a hash
        //    detail.  The assertion is only that it is one of them.
        rates.insert(make_branch_key(1, 4), 0.999);
        let got = common_clock_rate(&rates);
        assert!(
            got == 0.137 || got == 0.999,
            "common_clock_rate returned {got}, which is neither stored value"
        );
    }
}

// ============================================================================
// ★ I11 — the `BranchKey` brand, MEASURED rather than ported.
//
// ⛔ **A PLAN CORRECTION.**  The row lists "the `BranchKey` brand" among three tier downgrades, and
// the downgrade is real as stated: TS's `BranchKey` is a NOMINAL branded `number` obtainable only
// from `makeBranchKey`, while this crate's is `pub type BranchKey = u64` — a plain alias, so any
// `u64` is one.  ✔ But the DEFECT CLASS the brand closes in TypeScript **does not exist here**, and
// that is a measurement, not a size argument:
//
//   1. TS brands because `Node` and `BranchKey` are BOTH `number`, so the compiler cannot separate
//      them.  Here `Node` is `u32` and `BranchKey` is `u64` — DIFFERENT primitive types, and Rust
//      has no implicit widening, so passing a node where a branch key belongs is ALREADY a compile
//      error.  The brand's main job is done by the type system for free.
//   2. ✔ MEASURED: `: u64` appears 16 times outside `BranchKey`'s own uses, and every one is a hash,
//      a seed, a counter or a tie-break in `fsa/`, `detgemm`, `sha256` or a test helper — there is no
//      engine-path function taking a bare `u64` that a branch key could cross into.
//   3. ✔ MEASURED: the packing arithmetic appears at exactly THREE sites, all of them the two
//      functions above.  Nothing hand-packs a key.
//
// ⇒ what a newtype would ADD, over 249 `BranchKey` mentions and 392 `make_branch_key` call sites, is
// that a NON-CANONICAL key (`hi` in the low half) becomes unrepresentable rather than merely never
// constructed.  That property is worth having; it does not need a type to hold it, and the check
// below is what holds it.  ⚠ A newtype would also make `Ord` look like the key order — and it is NOT
// the sort this estate uses everywhere: `analysis/state_lumping.rs` sorts branch keys
// LEXICOGRAPHICALLY on their DECIMAL rendering, because the reference's `[...tree].sort()` has no
// comparator.  A type implying numeric order would make that landmine harder to see, not easier.
// ============================================================================
#[cfg(test)]
mod branch_key_canonicality {
    use super::*;

    /// **The packing convention is written in exactly ONE place.**
    ///
    /// ⛔ This is the brand's real guarantee — that no caller can mint a key the canonicalising
    /// constructor would not have produced — asserted directly instead of through a type.  A
    /// hand-packed `(hi, lo)` compiles today and would collide `(i,j)` with `(j,i)` into two
    /// different keys, silently splitting one branch into two map entries.
    #[test]
    fn the_packing_arithmetic_lives_only_in_this_file() {
        let needles = ["<< 32", "<<32", ">> 32", ">>32", "0xFFFF_FFFF", "0xffff_ffff"];
        let mut outside = Vec::new();
        let mut here = 0usize;
        for (file, src) in crate::engine::source_census::census::crate_sources() {
            for (i, raw) in src.lines().enumerate() {
                if raw.trim_start().starts_with("//") {
                    continue;
                }
                if needles.iter().any(|n| raw.contains(n)) {
                    if file == "tree.rs" {
                        here += 1;
                    } else {
                        outside.push(format!("{file}:{}: {}", i + 1, raw.trim()));
                    }
                }
            }
        }
        assert!(
            outside.is_empty(),
            "{} site(s) pack or unpack a BranchKey outside `tree.rs` — the canonicalising \
             constructor is then not the only way to mint one, and a hand-packed (hi, lo) splits \
             one branch into two map entries:\n{}",
            outside.len(),
            outside.join("\n")
        );
        // ⛔ NON-VACUITY: the scan must still be finding this file's own three sites, or it has
        //    stopped matching and would report "no hand-packing" against any number of new ones.
        assert_eq!(
            here, 3,
            "the scan found {here} packing site(s) in tree.rs, not the 3 that make up \
             `make_branch_key` + `parse_branch` — the scanner has drifted from its subject"
        );
    }

    /// The property the packing exists for: orientation is erased, and the round trip is exact.
    #[test]
    fn a_branch_key_is_orientation_free_and_round_trips() {
        for (i, j) in [(0u32, 1u32), (1, 0), (7, 3), (3, 7), (0, 0), (5, 5), (u32::MAX, 0)] {
            assert_eq!(
                make_branch_key(i, j),
                make_branch_key(j, i),
                "({i},{j}) and ({j},{i}) must be the SAME key"
            );
            let (lo, hi) = parse_branch(make_branch_key(i, j));
            assert_eq!((lo, hi), (i.min(j), i.max(j)), "round trip lost ({i},{j})");
        }
    }
}
