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
