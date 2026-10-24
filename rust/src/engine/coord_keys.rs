//! Per-column coordinate keys (port of ts/cache/canonical-hash.ts) + `canonicalize_tree`.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// ===========================================================================
// codon-site-ω coord-key subsystem (port of ts/cache/canonical-hash.ts) — the per-COLUMN latent key
// the site.omegaClass StringMap (and every future per-column-class plugin) is indexed by.  For a
// FULLY-ALIGNED column (all nodes at the same seqPos) the key is canonicalization-invariant; the leaf
// canonical order (name-primary when names are supplied, else node-id) only affects GAPPED/single-residue
// columns.  So the byte-match value gate MUST include a name-order≠id-order single-residue fixture.
// ===========================================================================

/// Canonical node-id assignment (port of `canonicalizeTree`): leaves (degree 1) sorted by NAME (primary,
/// when `leaf_names` present — matching `buildClusterContext`'s `nodeName?.nodeToName`) else by node id,
/// assigned 1..L; internal nodes post-order from `root` (children in the adjacency-push order, which the
/// tree's canonical BranchKey iteration fixes deterministically — resume-safe).
pub(crate) fn canonicalize_tree(tree: &Tree, root: Node, leaf_names: Option<&FxHashMap<Node, String>>) -> FxHashMap<Node, u32> {
    let mut canonical: FxHashMap<Node, u32> = FxHashMap::default();
    let mut adjacency: FxHashMap<Node, Vec<Node>> = FxHashMap::default();
    // Build adjacency in canonical BranchKey order (sorted) so the post-order child order is deterministic.
    let mut bks: Vec<BranchKey> = tree.iter().copied().collect();
    bks.sort_unstable();
    for bk in bks {
        let (u, v) = parse_branch(bk);
        adjacency.entry(u).or_default().push(v);
        adjacency.entry(v).or_default().push(u);
    }
    if adjacency.is_empty() {
        canonical.insert(root, 1);
        return canonical;
    }
    let mut leaves: Vec<Node> = adjacency.iter().filter(|(_, ne)| ne.len() == 1).map(|(&n, _)| n).collect();
    leaves.sort_by(|&a, &b| match leaf_names {
        Some(names) => {
            let na = names.get(&a).map(|s| s.as_str()).unwrap_or("");
            let nb = names.get(&b).map(|s| s.as_str()).unwrap_or("");
            na.cmp(nb).then(a.cmp(&b)) // name primary, node-id tiebreak (== TS `na<nb?-1:na>nb?1:a-b`)
        }
        None => a.cmp(&b),
    });
    let mut next_id: u32 = 1;
    for &leaf in &leaves {
        canonical.insert(leaf, next_id);
        next_id += 1;
    }
    // Internal nodes: post-order from root, skipping already-labelled leaves (recursive, tree-sized).
    fn visit(n: Node, parent: Option<Node>, adj: &FxHashMap<Node, Vec<Node>>, canon: &mut FxHashMap<Node, u32>, next_id: &mut u32) {
        if let Some(children) = adj.get(&n) {
            for &c in children {
                if Some(c) != parent {
                    visit(c, Some(n), adj, canon, next_id);
                }
            }
        }
        canon.entry(n).or_insert_with(|| {
            let id = *next_id;
            *next_id += 1;
            id
        });
    }
    visit(root, None, &adjacency, &mut canonical, &mut next_id);
    canonical
}

/// A column's coord key (port of `columnCoordsKey`): `'K'+count` then `,<canonId>.<seqPos>` per (node,pos)
/// entry present in the tree, sorted ASCENDING by canonId.  Lossless + injective over one history's columns.
pub(crate) fn column_coords_key(col: &[(Node, usize)], canon: &FxHashMap<Node, u32>) -> String {
    let mut entries: Vec<(u32, usize)> = col.iter().filter_map(|&(n, pos)| canon.get(&n).map(|&cid| (cid, pos))).collect();
    entries.sort_unstable_by_key(|e| e.0);
    let mut s = format!("K{}", entries.len());
    for (id, pos) in entries {
        s.push(',');
        s.push_str(&id.to_string());
        s.push('.');
        s.push_str(&pos.to_string());
    }
    s
}

/// Value-gate entry (codon-site-ω Inc A): the per-column coord keys in `build_msa` order, for a byte-match
/// check vs TS `buildClusterContext` (`columnCoordsKey` over `BuildMSA`).  `leaf_names` (node→name) drives
/// the name-primary leaf canonicalization; `None` ⇒ node-id order.  Also the build_msa-column-ORDER pin.
pub fn column_coords_keys_from_data(d: &HistoryData, leaf_names: Option<&FxHashMap<Node, String>>) -> Vec<String> {
    let h = History::from_data(d);
    if h.tree.is_empty() {
        return vec![];
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    let canon = canonicalize_tree(&h.tree, root, leaf_names);
    build_msa(&h, root, &dir, &post).iter().map(|col| column_coords_key(col, &canon)).collect()
}
