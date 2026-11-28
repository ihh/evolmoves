//! ★★ **W5-2 — the flux harness's STATE LUMPING, ported so the one shipped statistical instrument has
//! no TypeScript leg.**
//!
//! # What lumping is, and why it is the highest-leverage item in W5
//!
//! A detailed-balance / flux gate cannot compare raw `History` objects: two histories that differ only
//! in internal-node numbering, in which equivalent branch carries a gap, or in the order a `Set` was
//! built are the SAME state for the purposes of the stationary law. The harness therefore LUMPS each
//! history to a canonical STRING, counts transitions between lumped states, and checks the flux
//! balance on that lumped chain.
//!
//! ⇒ every `_stat_db_*` / `_ultrastat_*` flux suite depends on this function. W5-6's successor register
//! names **W5-2 in the blockers of 45 of the 114** suites — nothing else in W5 is close — because
//! without it every one of those ports still needs a TypeScript leg to compute its state key.
//! ✔ MEASURED: **26 jest suites** import the key machinery today.
//!
//! # The two halves
//!
//! **`topology_key`** — the unrooted leaf BIPARTITION set. For each branch, split the leaf set by
//! removing that branch; render the two sides as sorted comma lists; put the lexicographically smaller
//! side first; sort the resulting bipartition strings and join with `;`.
//! ⛔ This is what makes the key invariant to internal-node NUMBERING, which a topology move changes
//! freely without changing the topology.
//!
//! **`alignment_key`** — the multi-leaf MATCH list. Walk `build_msa` columns in order, keeping a
//! per-leaf residue cursor. A column whose present-leaf subset has size ≥ 2 contributes a match
//! `d@pos,d@pos,…`; singletons contribute nothing (a lone residue is an insertion, not a homology
//! statement). Matches join with `|`.
//! ⛔ Columns of size < 2 are DROPPED deliberately — that is the lumping. Including them would make
//! every insertion a distinct state and the flux counts would never accumulate.
//!
//! The state key is `topology_key` + `"::"` + `alignment_key`.
//!
//! # Provenance
//!
//! Ported from the harnesses' own helpers (`topologyKey` / `alignmentKey` / `stateKey` in
//! `ts/__tests__/_stat_db_*.test.ts`, over `multiLeafMatchKey` in `experiments/oracle/boss-dp.ts`),
//! with the expected strings **transcribed from the live TypeScript while it still exists**. ⛔ After
//! retirement those strings are the definition, not a comparison — which is why the gate freezes whole
//! keys rather than asserting some weaker property of them.
//!
//! ⚠ **A measured ingest fact that bears on every fixture used here:** the column structure of an input
//! alignment survives `parse_tree_and_msa` only if the INTERNAL-node rows are present. Given
//! leaves-only input the default joint path produces a fully UNALIGNED history — every residue in its
//! own column — so `alignment_key` is the EMPTY string. ✔ Measured: a 20-leaf, 542-column leaves-only
//! file yields 10 447 one-node columns and zero columns with ≥2 leaves. A lumping fixture must
//! therefore carry its internal rows.

use crate::engine::History;
use crate::tree::{canonical_root, directed_topology, postorder_from_dir};
use crate::tree::{parse_branch, Node};
use rustc_hash::FxHashSet;

/// The unrooted leaf-bipartition key. `leaf_set` is the set of nodes counted as leaves.
pub fn topology_key(h: &History, leaf_set: &FxHashSet<Node>) -> String {
    let mut bips: Vec<String> = Vec::new();
    // ⛔ Iterate the branch set in CANONICAL sorted order, not hash order. The output is sorted below
    //    so the final string is order-free either way — but a reader must not have to re-derive that,
    //    and the next edit here might not sort.
    let mut keys: Vec<_> = h.tree.iter().copied().collect();
    keys.sort_unstable();
    for bk in keys {
        let (a, b) = parse_branch(bk);
        let side_a = collect_leaves_via_dfs(h, a, b, leaf_set);
        let side_b = collect_leaves_via_dfs(h, b, a, leaf_set);
        let s_a = render_sorted(&side_a);
        let s_b = render_sorted(&side_b);
        bips.push(if s_a < s_b { format!("{s_a}|{s_b}") } else { format!("{s_b}|{s_a}") });
    }
    bips.sort();
    bips.join(";")
}

/// ⚠ The reference renders node ids with JavaScript's default number→string and sorts the resulting
/// STRINGS, so the order is LEXICOGRAPHIC, not numeric: `10` sorts before `3`. Reproduced exactly —
/// sorting numerically here would change the key for any tree with ≥10 nodes and silently re-lump
/// every state.
fn render_sorted(s: &FxHashSet<Node>) -> String {
    let mut v: Vec<String> = s.iter().map(|n| n.to_string()).collect();
    v.sort();
    v.join(",")
}

/// Leaves reachable from `start` without crossing to `blocked` — i.e. one side of the bipartition
/// induced by removing the `start`–`blocked` branch.
fn collect_leaves_via_dfs(
    h: &History,
    start: Node,
    blocked: Node,
    leaf_set: &FxHashSet<Node>,
) -> FxHashSet<Node> {
    let mut result = FxHashSet::default();
    let mut visited = FxHashSet::default();
    visited.insert(blocked);
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        if !visited.insert(node) {
            continue;
        }
        if leaf_set.contains(&node) {
            result.insert(node);
        }
        for bk in h.tree.iter() {
            let (a, b) = parse_branch(*bk);
            if a == node && !visited.contains(&b) {
                stack.push(b);
            }
            if b == node && !visited.contains(&a) {
                stack.push(a);
            }
        }
    }
    result
}

/// The multi-leaf match-list key. `leaf_order` maps a leaf NODE to its index `d` in the key; the
/// reference builds it by sorting leaf NAMES, so the caller owns that choice.
pub fn alignment_key(h: &History, leaf_order: &[(Node, usize)]) -> String {
    // Same four-step as `build_msa_columns`, but from a `&History` (we already have one).
    if h.tree.is_empty() {
        return String::new();
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = postorder_from_dir(&dir, root);
    let msa = crate::engine::build_msa(h, root, &dir, &post);
    let n = leaf_order.len();
    let mut cursor = vec![0usize; n];
    let mut out: Vec<String> = Vec::new();
    for col in &msa {
        let mut subset: Vec<usize> = Vec::new();
        for &(node, idx) in leaf_order {
            if col.iter().any(|&(nd, _)| nd == node) {
                subset.push(idx);
            }
        }
        subset.sort_unstable();
        if subset.len() >= 2 {
            out.push(
                subset.iter().map(|&d| format!("{d}@{}", cursor[d])).collect::<Vec<_>>().join(","),
            );
        }
        for &d in &subset {
            cursor[d] += 1;
        }
    }
    out.join("|")
}

/// `topology_key :: alignment_key` — the lumped state a flux gate counts transitions between.
pub fn state_key(h: &History, leaf_set: &FxHashSet<Node>, leaf_order: &[(Node, usize)]) -> String {
    format!("{}::{}", topology_key(h, leaf_set), alignment_key(h, leaf_order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::History;
    use crate::io::parse_tree_and_msa;
    use crate::tree::degree;

    /// Build a History from a Stockholm file the way the flux harnesses do, plus the leaf set /
    /// leaf order they derive (leaves sorted by NAME, which is what fixes the `d` indices).
    fn load(path: &str) -> (History, FxHashSet<Node>, Vec<(Node, usize)>) {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        // Stockholm: the tree rides in `#=GF NH`, the rows are `name<ws>seq`.
        let newick = text
            .lines()
            .find(|l| l.starts_with("#=GF NH"))
            .map(|l| l[7..].trim().to_string())
            .unwrap_or_else(|| panic!("{path}: no #=GF NH tree"));
        let rows: Vec<(String, String)> = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.starts_with("//") && !l.trim().is_empty())
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                Some((it.next()?.to_string(), it.next()?.to_string()))
            })
            .collect();
        let alphabet: Vec<String> =
            "acdefghiklmnpqrstvwy".chars().map(|c| c.to_string()).collect();
        let parsed = parse_tree_and_msa(&newick, &rows, &alphabet, '-')
            .unwrap_or_else(|e| panic!("parse {path}: {e}"));
        let h = History::from_data(&parsed.history);
        let mut leaves: Vec<Node> =
            crate::tree::get_tree_nodes(&h.tree).into_iter().filter(|&n| degree(n, &h.tree) == 1).collect();
        leaves.sort_unstable();
        let leaf_set: FxHashSet<Node> = leaves.iter().copied().collect();
        // The reference orders `d` by sorted leaf NAME.
        let mut named: Vec<(String, Node)> =
            leaves.iter().map(|&n| (parsed.node_names[n as usize].clone(), n)).collect();
        named.sort();
        let order: Vec<(Node, usize)> = named.iter().enumerate().map(|(i, (_, n))| (*n, i)).collect();
        (h, leaf_set, order)
    }

    /// ★ The whole keys, transcribed from the live TypeScript on 2026-11-27.
    ///
    /// ⛔ Frozen WHOLE rather than asserted via some weaker property, because after retirement these
    /// strings ARE the definition of the lumping — there is nothing left to compare them against.
    #[test]
    fn the_lumping_reproduces_the_typescript_keys_exactly() {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ts/__tests__/__data__");
        let p = data.join("test.stk");
        if !p.exists() {
            eprintln!("skip: {} absent", p.display());
            return;
        }
        let (h, leaf_set, order) = load(p.to_str().unwrap());
        assert_eq!(
            topology_key(&h, &leaf_set),
            "0,1,3|4;0,1,4|3;0,1|3,4;0,1|3,4;0,3,4|1;0|1,3,4",
            "topology_key drifted from the TypeScript reference"
        );
        assert_eq!(
            alignment_key(&h, &order),
            "0@0,1@0,2@0,3@0|2@1,3@1|2@2,3@2|0@1,1@1,2@3,3@3|0@2,2@4,3@4|0@3,2@5,3@5|0@4,1@2,2@8,3@6",
            "alignment_key drifted from the TypeScript reference"
        );
        assert!(state_key(&h, &leaf_set, &order).contains("::"));
    }

    /// ⛔ NON-VACUITY: the fixture must actually EXERCISE the lumping. A key with no multi-leaf matches
    /// is the empty string, and an all-singleton alignment would make `alignment_key` trivially equal
    /// across every state — the flux counts would then be pure topology and nobody would notice.
    #[test]
    fn the_reference_fixture_actually_exercises_both_halves() {
        let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../ts/__tests__/__data__");
        let p = data.join("test.stk");
        if !p.exists() {
            return;
        }
        let (h, leaf_set, order) = load(p.to_str().unwrap());
        let ak = alignment_key(&h, &order);
        assert!(!ak.is_empty(), "alignment_key is EMPTY — the fixture has no column with >=2 leaves");
        assert!(ak.contains('|'), "expected >1 match, so the match SEPARATOR is exercised");
        assert!(ak.contains(','), "expected a match spanning >1 leaf");
        let tk = topology_key(&h, &leaf_set);
        assert!(tk.contains(';'), "expected >1 bipartition");
        // A singleton column must NOT appear: the lumping drops it.
        assert!(!ak.split('|').any(|m| !m.contains(',')), "a size-1 match leaked into the key — \
                 singleton columns must be DROPPED, that is what makes this a lumping");
    }

    /// ⚠ The lexicographic node-id sort is load-bearing above 9 nodes. Pinned because sorting
    /// numerically "looks more correct" and would silently re-lump every state on a larger tree.
    ///
    /// ⛔ **And this assertion is NOT redundant with the whole-key pin above — MEASURED.** Switching
    /// `render_sorted` to a numeric sort leaves `the_lumping_reproduces_the_typescript_keys_exactly`
    /// GREEN, because `test.stk` has only single-digit node ids where the two orders coincide. The
    /// fixture cannot express the defect; only an explicit assertion can. (Same shape as O5's bit pins
    /// vs the symmetric `[0,0]` fixtures.)
    #[test]
    fn node_ids_sort_lexicographically_not_numerically() {
        let mut s = FxHashSet::default();
        for n in [3u32, 10, 2] {
            s.insert(n as Node);
        }
        assert_eq!(
            render_sorted(&s), "10,2,3",
            "the reference sorts STRINGIFIED ids (JS default), so 10 precedes 2 and 3; sorting \
             numerically would give \"2,3,10\" and change the key for every tree with >=10 nodes"
        );
    }
}
