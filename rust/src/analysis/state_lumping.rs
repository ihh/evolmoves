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

/// ★★ The GEOMETRIC branch-length bin edges, the reference's own
/// (`_stat_db_mixed_labeled_brlen.test.ts`): seven bins — below 0.0625, the five intervals between
/// consecutive edges, and above 2.0.
pub const BRANCH_LENGTH_BIN_EDGES: [f64; 6] = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0];

/// Which [`BRANCH_LENGTH_BIN_EDGES`] bin a length falls in: `0` below the first edge, `6` above the
/// last.  ⚠ Half-open `[lo, hi)` at every boundary, so a length landing exactly ON an edge goes to
/// the HIGHER bin — stated because an off-by-one here silently re-lumps every state.
pub fn branch_length_bin(x: f64) -> usize {
    bin_with(x, &BRANCH_LENGTH_BIN_EDGES)
}

/// [`branch_length_bin`] against an arbitrary ascending edge list.
///
/// ⚠ The edge list is a RESOLUTION knob with a real statistical cost, not a style choice: a finer
/// grid makes the lumped state space larger, so pairs are thinner and `|ln(a/b)|` noisier at a given
/// chain length.  ✔ MEASURED on a 4-taxon 6-column fixture at the reference's seven bins: 206 640
/// DISTINCT keys from 348 187 accepts — about 1.7 visits per state, so NOT ONE pair cleared a
/// 30-count floor in both directions and the flux report had nothing to assess.
pub fn bin_with(x: f64, edges: &[f64]) -> usize {
    edges.iter().filter(|&&e| x >= e).count()
}

/// ★★ The BRANCH-LENGTH projection of a history: each branch's `(bipartition, length-bin)`, sorted.
///
/// ⛔ **Why this exists at all, measured rather than assumed.**  In the (topology, alignment)
/// lumping that [`state_key`] produces, `treeScale` and `branchSlide` are STRUCTURALLY INVISIBLE —
/// neither changes topology or alignment, so every one of their accepts is a self-loop and a flux
/// gate on that key can say nothing about them.  ✔ MEASURED on a 700 k mixed chain: **ZERO**
/// non-self transitions for both, over 33 363 and 32 109 accepts.  This projection is the only one
/// in which those two movers have a state to move between.
///
/// ⛔ **Keyed by BIPARTITION, not by node id or branch key, and that is load-bearing.**  A regraft
/// mints a fresh internal node (`p = max_node + 1`), so a node-keyed branch identity would make
/// every topology move look like a total state change and the two projections could never be
/// combined.  The bipartition is the branch's CONTENT-derived identity — the same reason
/// [`topology_key`] is built from bipartitions — so the key is topology-RELATIVE and a branch keeps
/// its identity across a move that does not alter which leaves it separates.
///
/// ⚠ Renders through [`render_sorted`], so it inherits the reference's LEXICOGRAPHIC node-id order
/// (`10` before `3`).  Deliberate: the two halves of a combined key must agree on that convention.
pub fn branch_length_bin_key(h: &History, leaf_set: &FxHashSet<Node>) -> String {
    branch_length_bin_key_with(h, leaf_set, &BRANCH_LENGTH_BIN_EDGES)
}

/// [`branch_length_bin_key`] against an arbitrary edge list — see [`bin_with`] for why the
/// resolution is a statistical decision rather than a cosmetic one.
pub fn branch_length_bin_key_with(h: &History, leaf_set: &FxHashSet<Node>, edges: &[f64]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut keys: Vec<_> = h.tree.iter().copied().collect();
    keys.sort_unstable();
    for bk in keys {
        let (a, b) = parse_branch(bk);
        let s_a = render_sorted(&collect_leaves_via_dfs(h, a, b, leaf_set));
        let s_b = render_sorted(&collect_leaves_via_dfs(h, b, a, leaf_set));
        let bip = if s_a < s_b { format!("{s_a}|{s_b}") } else { format!("{s_b}|{s_a}") };
        // ⚠ An ABSENT branch length is a real possibility on a mid-move history and must not be
        //   silently read as 0.0 — that is the `split_and_align` defect this estate already paid for
        //   (debt row H-10).  Here it can only mean the caller handed us an inconsistent history, so
        //   it is marked rather than binned.
        match h.branch_length.get(&bk) {
            Some(&l) => parts.push(format!("{bip}@{}", bin_with(l, edges))),
            None => parts.push(format!("{bip}@?")),
        }
    }
    parts.sort();
    parts.join(";")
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
    // ⛔ The match list is RENDERED by `multi_leaf_match_key`, the same function the TOKEN side
    //    (`tokens_to_multi_leaf_partial_order`) renders through — see the "two directions" section
    //    below.  A gate that buckets a frozen boss fixture by token and the chain's histories by
    //    key is comparing the two, so a divergence in the rendering would silently put the same
    //    alignment in two different cells.  Sharing one renderer makes that unrepresentable
    //    instead of merely tested.  (Byte-neutral: this is the expression that used to be inline.)
    let mut out: Vec<MultiLeafMatch> = Vec::new();
    for col in &msa {
        let mut subset: Vec<usize> = Vec::new();
        for &(node, idx) in leaf_order {
            if col.iter().any(|&(nd, _)| nd == node) {
                subset.push(idx);
            }
        }
        subset.sort_unstable();
        if subset.len() >= 2 {
            out.push(MultiLeafMatch {
                positions: subset.iter().map(|&d| cursor[d]).collect(),
                leaves: subset.clone(),
            });
        }
        for &d in &subset {
            cursor[d] += 1;
        }
    }
    multi_leaf_match_key(&out)
}

// =====================================================================
// The second direction: a frozen boss column-TOKEN list -> the SAME key
// =====================================================================

/// The tree shape a Machine-Boss column-TOKEN is rendered against.
///
/// ★ **Why this exists, and why it is the other half of the lumping.** `alignment_key` above takes
/// a `History` and produces the cell key. The frozen oracle fixtures under
/// `experiments/oracle/fixtures/cases/` carry their alignments NOT as histories but as boss's own
/// **leaf-tape column tokens** — one string per MSA column, nested to mirror the tree. Five
/// statistical rows bucket a fixture's `per_alignment` list into cells and compare that reference
/// distribution to the chain's empirical one, so they need the TOKEN -> key direction as well.
/// W5-2 ported the HISTORY -> key direction only; this is the missing half.
///
/// ⛔ Both directions render through [`multi_leaf_match_key`], so the two cell spaces are the same
/// space by construction rather than by agreement.
///
/// **The encoding.** A top-level pair renders `<left>:<right>`; a NESTED pair is wrapped in
/// `{...}`; a leaf child renders as just its residue, or as the empty string when that leaf is
/// absent from the column. So for `((A,B)P,C)R` — `pair(pair(leaf 0, leaf 1), leaf 2)` — the token
/// `{0:1}:0` means all three leaves present, and `{:1}:` means only leaf 1.
///
/// Ported from `experiments/oracle/boss-dp.ts:291-395` (`TreeShape` / `countLeaves` /
/// `findTopColon` / `parseChild` / `parseTopPair` / `parseColumnToken` /
/// `tokensToMultiLeafPartialOrder` / `multiLeafMatchKey`).
///
/// ⚠ `experiments/` is OUTSIDE `ts/` and the plan's D1/D2 attic lists do not name it, so the
/// fixtures these functions read SURVIVE the TypeScript retirement unchanged — unlike the
/// `../ts/__tests__/__data__` files the sibling tests in this module load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeShape {
    /// A leaf carrying its index `d` in the key (the `d` of `d@pos`).
    Leaf(usize),
    /// An internal pair; `left` renders before the colon, `right` after.
    Pair(Box<TreeShape>, Box<TreeShape>),
}

impl TreeShape {
    /// `pair(left, right)`, boxing for the caller.
    pub fn pair(left: TreeShape, right: TreeShape) -> TreeShape {
        TreeShape::Pair(Box::new(left), Box::new(right))
    }

    /// The number of leaves under this shape (port of `countLeaves`).
    pub fn count_leaves(&self) -> usize {
        match self {
            TreeShape::Leaf(_) => 1,
            TreeShape::Pair(l, r) => l.count_leaves() + r.count_leaves(),
        }
    }
}

/// The index of the first `:` at brace depth 0, or `None` (port of `findTopColon`).
///
/// ⚠ Returns a BYTE offset, scanned by `char_indices` so the two slices `parse_top_pair` takes
/// around it always land on char boundaries (`:` is one byte, so `i + 1` is one too). The tokens are
/// ASCII in every committed fixture; this just means a non-ASCII residue cannot panic the parser.
fn find_top_colon(s: &str) -> Option<usize> {
    let mut depth: i32 = 0;
    for (i, c) in s.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => depth -= 1,
            ':' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

/// Port of `parseChild`: decode one side of a pair into `out`.
fn parse_child(
    text: &str,
    shape: &TreeShape,
    out: &mut std::collections::BTreeMap<usize, String>,
) -> Result<(), String> {
    match shape {
        TreeShape::Leaf(d) => {
            // An empty child means this leaf is ABSENT from the column — not a residue.
            if !text.is_empty() {
                out.insert(*d, text.to_string());
            }
            Ok(())
        }
        TreeShape::Pair(l, r) => {
            if text.is_empty() {
                return Ok(()); // the whole sub-pair is absent
            }
            if !(text.starts_with('{') && text.ends_with('}')) {
                return Err(format!("malformed pair text: {text:?}"));
            }
            // len >= 2 here: '{' != '}', so one character cannot satisfy both tests.
            parse_top_pair(&text[1..text.len() - 1], l, r, out)
        }
    }
}

/// Port of `parseTopPair`. Takes the two child shapes directly, so the "this must be a pair"
/// precondition the reference carries in its type signature is unrepresentable here.
fn parse_top_pair(
    token: &str,
    left: &TreeShape,
    right: &TreeShape,
    out: &mut std::collections::BTreeMap<usize, String>,
) -> Result<(), String> {
    let i = find_top_colon(token)
        .ok_or_else(|| format!("malformed pair token: {token:?}"))?;
    parse_child(&token[..i], left, out)?;
    parse_child(&token[i + 1..], right, out)
}

/// Parse one boss leaf-tape column token into `leaf index -> residue`. Leaves absent from the map
/// are absent from the column. Port of `parseColumnToken`.
///
/// ⚠ A `BTreeMap` where the reference uses a JS `Map`: the single consumer immediately sorts the
/// keys ascending, so the ordered map supplies that for free and makes the order a property of the
/// type rather than of a `sort` someone could drop.
pub fn parse_column_token(
    token: &str,
    shape: &TreeShape,
) -> Result<std::collections::BTreeMap<usize, String>, String> {
    let mut out = std::collections::BTreeMap::new();
    match shape {
        TreeShape::Leaf(d) => {
            if !token.is_empty() {
                out.insert(*d, token.to_string());
            }
        }
        TreeShape::Pair(l, r) => parse_top_pair(token, l, r, &mut out)?,
    }
    Ok(out)
}

/// One match in a multi-leaf partial-order alignment: `leaves` ascending, `positions[i]` the
/// per-leaf residue index of `leaves[i]` at the moment the match fired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiLeafMatch {
    pub leaves: Vec<usize>,
    pub positions: Vec<usize>,
}

/// Project a column-token list to its multi-leaf partial order. Port of
/// `tokensToMultiLeafPartialOrder`.
///
/// ⛔ Columns whose present-leaf subset has size < 2 contribute NOTHING — that omission IS the
/// lumping, exactly as in `alignment_key`: a lone residue is an insertion, not a homology
/// statement, and counting it would make every insertion its own state.
pub fn tokens_to_multi_leaf_partial_order(
    tokens: &[String],
    shape: &TreeShape,
) -> Result<Vec<MultiLeafMatch>, String> {
    let n = shape.count_leaves();
    let mut cursor = vec![0usize; n];
    let mut matches: Vec<MultiLeafMatch> = Vec::new();
    for tok in tokens {
        let res = parse_column_token(tok, shape)?;
        // ⚠ A DECLARED divergence, in the louder direction. The reference indexes its cursor array
        //   by leaf index with no bound check, so a shape whose leaf indices are not `0..N` reads
        //   `undefined`, increments to `NaN`, and renders a key containing `d@undefined` — a silent
        //   wrong answer. Refuse by name instead.
        for &d in res.keys() {
            if d >= n {
                return Err(format!(
                    "leaf index {d} is outside the shape's {n} leaves (indices must be 0..{n})"
                ));
            }
        }
        let subset: Vec<usize> = res.keys().copied().collect(); // BTreeMap keys: already ascending
        if subset.len() >= 2 {
            matches.push(MultiLeafMatch {
                positions: subset.iter().map(|&d| cursor[d]).collect(),
                leaves: subset.clone(),
            });
        }
        for &d in &subset {
            cursor[d] += 1;
        }
    }
    Ok(matches)
}

/// Render a multi-leaf partial order as the canonical cell key `d@pos,d@pos|d@pos,…`. Port of
/// `multiLeafMatchKey` — and the ONE renderer both directions of the lumping go through.
pub fn multi_leaf_match_key(matches: &[MultiLeafMatch]) -> String {
    matches
        .iter()
        .map(|m| {
            m.leaves
                .iter()
                .zip(m.positions.iter())
                .map(|(d, p)| format!("{d}@{p}"))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// `topology_key :: alignment_key` — the lumped state a flux gate counts transitions between.
/// ★★ **W5-57 — the FULL (unlumped) state key**: the port of `ts/experiments/diag-db-report.ts
/// `fullHistoryKey`, and the key every visit-count-vs-DENSITY comparison needs.
///
/// ⛔ **NOT a lumping, and that is the point.** [`state_key`] DROPS size-1 columns and keys the
/// topology by BIPARTITION, so two histories differing by a singleton insertion lump TOGETHER while
/// carrying DIFFERENT densities.  That is right for a flux gate — which compares the chain to ITSELF,
/// so a consistent coarsening is harmless — and WRONG for anything that compares a visit COUNT to a
/// DENSITY, which is the W5-33 rule.  This key separates every distinct history.
///
/// ⚠⚠ **The BRANCH sort is LEXICOGRAPHIC on the decimal packed `BranchKey`, not numeric.** The
/// reference's is `[...h.tree].sort()` — a JS `Array.sort` with NO comparator, which stringifies its
/// elements.  ✔ MEASURED in the reference's own live output, whose tree table reads
/// `134217732, 2, 201326596`: `"134…" < "2" < "201…"`.  ★ SECOND instance of the W5-2 landmine
/// (`\[\[canonical-enumeration-ledger-reproducibility\]\]`), in a different function.
/// ⚠ Here it is IDENTITY-ONLY — any consistent order induces the SAME partition of states, so no
/// report number depends on it — but a tidy to a numeric sort would silently change every key STRING,
/// so it is pinned rather than left to taste.  ⛔ The NODE sort is NUMERIC: the reference passes an
/// explicit `(a, b) => a - b` there, so the two sorts in one function genuinely differ.
pub fn full_state_key(h: &History) -> String {
    // The node set: every node carrying a length.  (The reference iterates its node-NAME map; a
    // parsed history names exactly the nodes that have a length, so the two agree.)
    let mut nodes: Vec<Node> = h.seq_len.keys().copied().collect();
    nodes.sort_unstable();

    let mut branches: Vec<crate::tree::BranchKey> = h.tree.iter().copied().collect();
    branches.sort_by(|a, b| a.to_string().cmp(&b.to_string()));

    let mut pw_keys: Vec<String> = Vec::new();
    for bk in branches {
        let Some(pairs) = h.pairwise.get(&bk) else { continue };
        let ps: Vec<String> = pairs.iter().map(|q| format!("{}-{}", q[0], q[1])).collect();
        pw_keys.push(format!("{bk}:{}", ps.join(";")));
    }

    // ⚠ The reference interpolates the residue ARRAY (`${s}`), which JS renders comma-joined, and an
    //   ABSENT sequence as the literal `?` — an internal node with a length but no pinned residues.
    let seq_entries: Vec<String> = nodes
        .iter()
        .map(|n| match h.seqs.get(n) {
            Some(s) => format!("{n}={}", s.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(",")),
            None => format!("{n}=?"),
        })
        .collect();
    let len_entries: Vec<String> = nodes
        .iter()
        .map(|n| match h.seq_len.get(n) {
            Some(l) => format!("{n}={l}"),
            None => format!("{n}=?"),
        })
        .collect();

    format!(
        "PW={}||SEQS={}||LENS={}",
        pw_keys.join("|"),
        seq_entries.join(","),
        len_entries.join(",")
    )
}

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

/// ★★★ **W5-50 — `_stat_alignsubtree_envelope_consistency`: does a BINDING band change the law the
/// alignSubtree kernel samples?**
///
/// ⚠ **The port target is the EXPERIMENT SCRIPT**, `ts/experiments/stat-alignsubtree-envelope-consistency.ts`
/// — the jest file is a `execFileSync('npx', ['tsx', …])` wrapper containing no chain code at all.
///
/// ★ **NO external oracle: the `K = ∞` chain IS the reference.**  Two alignSubtree-only chains on the
/// same length-8 3-leaf binary fixture, one at `band_width = 4` and one at `∞`, are lumped by
/// [`alignment_key`] (the port of the reference's `historyToKey` ∘ `multiLeafMatchKey`) and compared
/// as `TV(π₄, π_∞ | reachable₄)`.  Different seeds, so the two empirical laws are independent.
///
/// ⛔ The CONDITIONAL TV is the quantity, not the full one: a band legitimately TRUNCATES the support,
/// so `π₄` is `π_∞` restricted and renormalised.  The question is whether it is also DISTORTED on what
/// survives.  ⇒ the truncation mass is REPORTED and asserted non-zero: if the band stops binding, both
/// TVs collapse to sampling noise and the cell silently tests nothing.
#[cfg(test)]
mod envelope_consistency_tests {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use rustc_hash::FxHashMap;

    // The reference's own fixture.  Node ids follow the Newick TOKEN STREAM of
    // `((A:0.25,B:0.55)P:0.12,C:0.80)R;` ⇒ A=0, B=1, P=2, C=3, R=4.
    const LAM: f64 = 0.08;
    const MU: f64 = 0.11;
    const R_FRAG: f64 = 0.37;
    const EXPANSION: f64 = 0.6;
    const ITERS: usize = 100_000;
    const BURN: usize = 5_000;
    const THIN: usize = 10;
    const SEED_INF: u32 = 20_260_524;
    const SEED_K: u32 = 20_260_525;
    const K_FINITE: f64 = 4.0;
    // ⛔⛔ THE REFERENCE'S 0.15 IS NOT A BOUND ON DISTORTION — IT IS A BOUND ON NOISE.
    //    ✔ MEASURED: with 9500 samples over ~730 lumped cells, TWO chains at the SAME band and
    //    different seeds give a conditional TV of the same size as the band-vs-full comparison, so
    //    the reference's statistic is ENTIRELY sampling error and no defect can move it.  Three
    //    perturbations confirm it: an asymmetric band (reverse at ∞) 0.0876 → 0.0837, the reverse
    //    scored against the FORWARD's guide → 0.0872, both against a clean 0.0876, each with the
    //    chain demonstrably changed (K-reachable cells 730 → 708 → 725).
    //    ⇒ this cell asserts the RATIO to a MEASURED noise floor instead, the W5-38 construction.
    const SEED_NOISE: u32 = 20_260_526; // a third chain at band ∞ — the noise floor
    // Ratio bounds, set from the MEASURED clean values (1.591 full / 0.986 dense) with ~1.5x
    // headroom.  ⚠ Read these as STABILITY bounds, not power: see the declared non-assertions.
    const RATIO_BOUND: f64 = 2.5;
    const DENSE_RATIO_BOUND: f64 = 2.0;
    // ★★ THE ASSERTION WITH REAL POWER: the TypeScript reference's own three statistics, run
    //    2026-12-09 at the same 100 000 iterations — `---STAT-RESULT--- {"cellsInf":789,
    //    "cellsK":738,"truncation":0.06263,"tvFull":0.10284,"tvConditional":0.08827}`.  The port
    //    reproduces all three to ≤ 0.0015 and the cell counts to < 1 %.  A mis-ported fixture, a
    //    wrong lumping key or a wrong band would move these; the ratio statistics would not.
    const TS_TV_CONDITIONAL: f64 = 0.08827;
    const TS_TV_FULL: f64 = 0.10284;
    const TS_TRUNCATION: f64 = 0.06263;
    const CROSS_TIER_TOL: f64 = 0.01; // ~7-13x the measured cross-tier difference
    // ⛔⛔ AND THE CELL COUNTS, which are what actually discriminate the BAND.  ✔ MEASURED: widening
    //    the band 4 → 6 moves `tvConditional` only 0.0876 → 0.0907 and `truncation` 0.0634 → 0.0616,
    //    both well inside CROSS_TIER_TOL — but the reachable cell count moves **730 → 769**.  ⇒ a
    //    wrong band is invisible to the TV statistics and visible here, so the count is the pin that
    //    gives this cell teeth.
    const TS_CELLS_INF: usize = 789;
    const TS_CELLS_K: usize = 738;
    const CELL_TOL: f64 = 0.025; // band 4 is 1.1 % off the reference; band 6 is 4.2 % off

    fn fixture() -> HistoryData {
        // A = 01101001, B = 01100110, C = 10010011 — all length 8, so the start is 8 matched columns.
        let a: Vec<u32> = vec![0, 1, 1, 0, 1, 0, 0, 1];
        let b: Vec<u32> = vec![0, 1, 1, 0, 0, 1, 1, 0];
        let c: Vec<u32> = vec![1, 0, 0, 1, 0, 0, 1, 1];
        let ident: Vec<[usize; 2]> = (0..8).map(|i| [i, i]).collect();
        HistoryData {
            edges: vec![[0, 2], [1, 2], [2, 4], [3, 4]],
            branch_length: vec![(0, 2, 0.25), (1, 2, 0.55), (2, 4, 0.12), (3, 4, 0.80)],
            seq_len: vec![(0, 8), (1, 8), (2, 8), (3, 8), (4, 8)],
            // ⚠ P and R carry a LENGTH but NO `seqs` entry — the engine keys "observed" off `seqs`
            //    membership, so that IS the reference's `'*'` internal placeholder, without dragging
            //    the extended-alphabet obs table in (which `'*'` would set on the parse path).
            seqs: vec![(0, a), (1, b), (3, c)],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 1, hi: 2, pairs: ident.clone() },
                PairwiseData { lo: 2, hi: 4, pairs: ident.clone() },
                PairwiseData { lo: 3, hi: 4, pairs: ident },
            ],
        }
    }

    /// The lumped empirical law of one chain, keyed exactly as the reference keys it.
    fn empirical(band: f64, seed: u32) -> (FxHashMap<String, usize>, usize, u32, u32) {
        // Binary alphabet, every off-diagonal rate 1/k = 0.5, uniform π.
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64, 0.5];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = LAM; c.mu = MU; c.r = R_FRAG;
        c.seed = seed; c.n = ITERS; c.thinning = THIN; c.burn_in = BURN;
        c.w_align_subtree = 1.0;
        c.subtree_expansion_prob = EXPANSION;
        c.band_width = band;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.record_trace = true;
        let out = run_mcmc_native(&fixture(), &q, &pi, c);
        // The reference's `leafMap` is A→0, B→1, C→2, i.e. leaf NODES 0, 1, 3.
        let leaf_order: Vec<(Node, usize)> = vec![(0, 0), (1, 1), (3, 2)];
        let mut counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut n = 0usize;
        for hr in &out.sampled_histories {
            let d = HistoryData {
                edges: hr.edges.clone(),
                branch_length: hr.branch_length.clone(),
                seq_len: hr.seq_len.clone(),
                seqs: hr.seqs.clone(),
                pairwise: hr.pairwise.iter()
                    .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                    .collect(),
            };
            let h = History::from_data(&d);
            *counts.entry(alignment_key(&h, &leaf_order)).or_insert(0) += 1;
            n += 1;
        }
        let [acc, prop] = *out.acceptance.builtin.get("alignSubtree").unwrap_or(&[0, 0]);
        (counts, n, acc, prop)
    }

    /// ★★ **THE ASSERTION: the port reproduces the reference's three statistics, and the banded
    /// chain's law matches the full-envelope chain's within a MEASURED noise floor.**
    ///
    /// # ⚠⚠ DECLARED NON-ASSERTIONS — four perturbations MEASURED NOT TO BITE, with the mechanism
    ///
    /// This cell compares two chains that SHARE the kernel, so a kernel defect cancels in the
    /// comparison; only a BAND-SPECIFIC defect can show.  And the band's natural failure modes turn
    /// out to be DB-preserving.  ✔ Measured, against a clean ratio of 1.591 (full) / 0.986 (dense):
    ///
    /// | perturbation | full | dense | why it cannot bite |
    /// |---|---|---|---|
    /// | reverse density scored at band ∞ | 1.577 | — | the reverse path was just SAMPLED inside the band, so the guard never fires |
    /// | reverse scored against the FORWARD's guide | — | 1.071 | same reason: the path is in both guides' bands |
    /// | forward band 2× the reverse | 1.622 | 1.071 | a proposal the reverse cannot score is REJECTED, and rejection preserves detailed balance |
    /// | rewind Hastings biased by 5 % | 1.846 | 1.144 | applies to BOTH chains, so it cancels in a band-vs-full comparison |
    ///
    /// ⇒ the ratio statistics are STABILITY checks, not power.  What has power is the cross-tier pin
    /// below: a mis-ported fixture, a wrong lumping key or a wrong band moves the three numbers.
    /// ⛔ Do not "strengthen" this cell by tightening the ratio bounds — the bound is not what is
    /// blind.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn a_binding_band_truncates_the_support_without_distorting_it() {
        let (inf_counts, n_inf, acc_i, prop_i) = empirical(f64::INFINITY, SEED_INF);
        let (k_counts, n_k, acc_k, prop_k) = empirical(K_FINITE, SEED_K);
        // The NOISE FLOOR: a third chain, same band as the first (∞), different seed.  Any TV this
        // large is sampling error, not distortion.
        let (noise_counts, n_noise, _, _) = empirical(f64::INFINITY, SEED_NOISE);

        // Truncation mass: how much of π_∞ lives OUTSIDE what the band can reach.  ⛔ This is the
        // non-vacuity: if it is ~0 the band does not bind and the comparison is between two copies
        // of the same unrestricted chain.
        let trunc: f64 = inf_counts.iter()
            .filter(|(key, _)| !k_counts.contains_key(*key))
            .map(|(_, &c)| c as f64).sum::<f64>() / n_inf as f64;

        // Conditional TV over the band-reachable support, each law renormalised there.
        // TV(a | support, b | support) with BOTH laws renormalised on the band-reachable support —
        // used for the real comparison AND for the noise floor, so the two are commensurable.
        let tv_on = |a: &FxHashMap<String, usize>, na: usize,
                     b: &FxHashMap<String, usize>, nb: usize,
                     support: &FxHashMap<String, usize>| -> f64 {
            let ma: f64 = support.keys().map(|k| *a.get(k).unwrap_or(&0) as f64).sum::<f64>() / na as f64;
            let mb: f64 = support.keys().map(|k| *b.get(k).unwrap_or(&0) as f64).sum::<f64>() / nb as f64;
            if ma <= 0.0 || mb <= 0.0 { return f64::NAN; }
            0.5 * support.keys().map(|k| {
                let pa = *a.get(k).unwrap_or(&0) as f64 / na as f64 / ma;
                let pb = *b.get(k).unwrap_or(&0) as f64 / nb as f64 / mb;
                (pa - pb).abs()
            }).sum::<f64>()
        };
        let tv_cond = tv_on(&k_counts, n_k, &inf_counts, n_inf, &k_counts);
        // ★★ THE DENSE-SUPPORT statistic, and it is what gives this cell any power at all.  ✔ The
        //    lumped law is ONE cell at π ≈ 0.67 plus ~730 cells at π ≈ 5e-4; a TV over all of them is
        //    dominated by the sampling noise of the near-empty tail, which is why the reference's own
        //    assertion is named "within MC noise".  Restricting to cells with ≥ MIN_COUNT samples in
        //    BOTH chains is the `min_pairs` discipline the flux family already uses.
        const MIN_COUNT: usize = 30;
        let dense: FxHashMap<String, usize> = k_counts.iter()
            .filter(|(key, &c)| c >= MIN_COUNT && *inf_counts.get(*key).unwrap_or(&0) >= MIN_COUNT)
            .map(|(key, &c)| (key.clone(), c))
            .collect();
        let tv_dense = tv_on(&k_counts, n_k, &inf_counts, n_inf, &dense);
        let tv_dense_noise = tv_on(&noise_counts, n_noise, &inf_counts, n_inf, &dense);
        // ★ The floor, on the SAME support and with the same sample sizes: two chains that differ
        //   only in their seed.  Whatever TV they show is the instrument's own resolution.
        let tv_noise = tv_on(&noise_counts, n_noise, &inf_counts, n_inf, &k_counts);
        // The FULL TV, reported alongside as the reference does — it is dominated by the truncation
        // and is NOT the thing under test.
        let keys: std::collections::BTreeSet<&String> =
            inf_counts.keys().chain(k_counts.keys()).collect();
        let tv_full: f64 = 0.5 * keys.iter().map(|key| {
            let p_i = *inf_counts.get(*key).unwrap_or(&0) as f64 / n_inf as f64;
            let p_k = *k_counts.get(*key).unwrap_or(&0) as f64 / n_k as f64;
            (p_i - p_k).abs()
        }).sum::<f64>();

        println!(
            "envelope consistency: tvConditional={tv_cond:.4} tvFull={tv_full:.4} truncation={trunc:.4}\n\
             envelope consistency: states inf={} k={} ; samples {n_inf}/{n_k} ; accepts {acc_i}/{prop_i} and {acc_k}/{prop_k}",
            inf_counts.len(), k_counts.len()
        );

        // Cross-tier fingerprint: the reference's own top cells, for a direct comparison.
        let mut top: Vec<(&String, &usize)> = inf_counts.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        for (key, &c) in top.iter().take(5) {
            println!("  top cell pi_inf={:.4} pi_K={:.4}  {}", c as f64 / n_inf as f64,
                *k_counts.get(*key).unwrap_or(&0) as f64 / n_k as f64, &key[..key.len().min(48)]);
        }
        assert!(n_inf > 1000 && n_k > 1000, "too few samples: {n_inf}/{n_k}");
        assert!(acc_i > 0 && acc_k > 0, "alignSubtree never accepted — nothing is being sampled");
        assert!(
            inf_counts.len() > 20 && k_counts.len() > 20,
            "only {} / {} lumped states — this fixture is not exercising the alignment space",
            inf_counts.len(), k_counts.len()
        );
        // ⛔ NON-VACUITY: the band MUST bind, or the two chains are the same chain twice.
        assert!(
            trunc > 0.01,
            "truncation mass is {trunc:.4} — a band of {K_FINITE} is not binding on this fixture, so \
             this cell is comparing two unrestricted chains and asserts nothing"
        );
        let ratio = tv_cond / tv_noise;
        let ratio_dense = tv_dense / tv_dense_noise;
        println!(
            "envelope consistency: tvNoise={tv_noise:.4} ⇒ ratio={ratio:.3}\n\
             envelope consistency: DENSE ({} cells >= {MIN_COUNT}) tv={tv_dense:.4} noise={tv_dense_noise:.4} ⇒ ratio={ratio_dense:.3}",
            dense.len()
        );
        assert!(
            tv_noise > 0.01,
            "the noise floor is {tv_noise:.4} — too small to normalise against; either the fixture \
             collapsed or the chains are not independent"
        );
        assert!(ratio < RATIO_BOUND, "tvConditional {tv_cond:.4} is {ratio:.2}x the noise floor {tv_noise:.4}");
        assert!(ratio_dense < DENSE_RATIO_BOUND, "dense tv {tv_dense:.4} is {ratio_dense:.2}x its noise floor");

        // ★★ THE CROSS-TIER PIN — the assertion that actually has power here.
        for (label, got, want) in [
            ("cellsInf", inf_counts.len() as f64, TS_CELLS_INF as f64),
            ("cellsK", k_counts.len() as f64, TS_CELLS_K as f64),
        ] {
            let rel = (got - want).abs() / want;
            assert!(
                rel < CELL_TOL,
                "{label} = {got:.0} but the TypeScript reference measured {want:.0} ({:.1} % off) — \
                 the port has DRIFTED; this is the statistic that sees a wrong band width",
                100.0 * rel
            );
        }
        for (label, got, want) in [
            ("tvConditional", tv_cond, TS_TV_CONDITIONAL),
            ("tvFull", tv_full, TS_TV_FULL),
            ("truncation", trunc, TS_TRUNCATION),
        ] {
            assert!(
                (got - want).abs() < CROSS_TIER_TOL,
                "{label} = {got:.5} but the TypeScript reference measured {want:.5} on the same \
                 fixture at the same 100 000 iterations — the port has DRIFTED from its reference"
            );
        }
    }
}

#[cfg(test)]
mod token_lumping_tests {
    use super::*;

    /// The shape of `((A,B)P,C)R` — `pair(pair(leaf 0, leaf 1), leaf 2)`, the tree every committed
    /// 3-leaf boss fixture is built from, and the one all five dependent statistical rows use.
    fn abc_shape() -> TreeShape {
        TreeShape::pair(
            TreeShape::pair(TreeShape::Leaf(0), TreeShape::Leaf(1)),
            TreeShape::Leaf(2),
        )
    }

    /// ★ The reference's OWN parser table, transcribed verbatim from
    /// `ts/__tests__/oracle-constrained-dp-multileaf.test.ts`'s `multi-leaf token parser` describe
    /// — the ONLY unit coverage these functions have on either tier, which is why it travels with
    /// the port rather than being left behind with the suite's dropped DP half.
    ///
    /// ✔ That suite was RUN FIRST and PASSES (7/7, 3.7 s) before any of this was written.
    #[test]
    fn the_parser_table_matches_the_reference() {
        let shape = abc_shape();
        let cases: &[(&str, &[(usize, &str)])] = &[
            ("{0:1}:0", &[(0, "0"), (1, "1"), (2, "0")]),
            ("{0:}:", &[(0, "0")]),
            ("{:1}:", &[(1, "1")]),
            ("{0:1}:", &[(0, "0"), (1, "1")]),
            ("{0:}:0", &[(0, "0"), (2, "0")]),
            ("{:1}:0", &[(1, "1"), (2, "0")]),
            (":0", &[(2, "0")]),
        ];
        for (token, expected) in cases {
            let got = parse_column_token(token, &shape)
                .unwrap_or_else(|e| panic!("{token:?} should parse: {e}"));
            let want: std::collections::BTreeMap<usize, String> =
                expected.iter().map(|(d, r)| (*d, (*r).to_string())).collect();
            assert_eq!(got, want, "token {token:?}");
        }
    }

    /// A leaf-only shape is its own base case (the reference's `shape.kind === 'leaf'` branch).
    #[test]
    fn a_leaf_shape_takes_the_whole_token_and_an_empty_token_is_absence() {
        let shape = TreeShape::Leaf(3);
        assert_eq!(shape.count_leaves(), 1);
        assert_eq!(abc_shape().count_leaves(), 3);
        let got = parse_column_token("x", &shape).unwrap();
        assert_eq!(got.get(&3).map(String::as_str), Some("x"));
        assert!(parse_column_token("", &shape).unwrap().is_empty());
    }

    /// The reference THROWS on both malformed shapes; refuse by the same two names.
    #[test]
    fn a_malformed_token_is_refused_by_name() {
        let shape = abc_shape();
        // A nested pair that is not brace-wrapped.
        let e = parse_column_token("0:1:0", &shape).unwrap_err();
        assert!(e.contains("malformed pair text"), "{e}");
        // A pair with no colon at depth 0.
        let e = parse_column_token("{0:1}0", &shape).unwrap_err();
        assert!(e.contains("malformed pair token"), "{e}");
    }

    /// ⚠ The DECLARED divergence, asserted so it cannot quietly become the reference's silent
    /// `d@undefined`. A shape whose leaf index exceeds its own leaf COUNT is refused by name.
    #[test]
    fn an_out_of_range_leaf_index_is_refused_rather_than_silently_wrong() {
        // One leaf, numbered 7: count_leaves() == 1, so index 7 has no cursor slot.
        let shape = TreeShape::pair(TreeShape::Leaf(0), TreeShape::Leaf(7));
        let toks = vec!["a:b".to_string()];
        let e = tokens_to_multi_leaf_partial_order(&toks, &shape).unwrap_err();
        assert!(e.contains("leaf index 7 is outside"), "{e}");
    }

    /// Both directions of the lumping render through `multi_leaf_match_key`, so the key FORMAT is
    /// pinned once here; `alignment_key`'s own frozen-string test is the other end of that identity.
    #[test]
    fn the_key_format_is_the_one_alignment_key_renders() {
        assert_eq!(multi_leaf_match_key(&[]), "");
        let m = vec![
            MultiLeafMatch { leaves: vec![0, 1], positions: vec![0, 0] },
            MultiLeafMatch { leaves: vec![0, 1, 2], positions: vec![1, 1, 0] },
        ];
        assert_eq!(multi_leaf_match_key(&m), "0@0,1@0|0@1,1@1,2@0");
    }

    /// Single-leaf and silent columns are DROPPED, and the cursor still advances past them — the
    /// property that makes the positions homology coordinates rather than column numbers.
    #[test]
    fn singleton_and_silent_columns_are_dropped_but_still_move_the_cursor() {
        let shape = abc_shape();
        let toks: Vec<String> =
            ["{0:}:", "{:1}:", "{0:1}:0", ":", "{0:1}:"].iter().map(|s| s.to_string()).collect();
        let m = tokens_to_multi_leaf_partial_order(&toks, &shape).unwrap();
        // Only columns 3 and 5 are multi-leaf. By then leaf 0 has seen 1 residue and leaf 1 has
        // seen 1, so the first match sits at (1,1,0) — NOT at (2,2,0), its column index.
        assert_eq!(multi_leaf_match_key(&m), "0@1,1@1,2@0|0@2,1@2");
    }

    const FIXTURE: &str =
        "marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json";

    /// ★★ **THE CELL SPACE AND THE PER-CELL COUNTS ARE DERIVED FROM FIRST PRINCIPLES, not frozen.**
    ///
    /// They were transcribed from the live TypeScript on 2026-12-09; ✔ MEASURED 2026-12-10 that **48
    /// of those 72 numbers follow from the combinatorial definition alone**, so they are now COMPUTED
    /// by [`enumerate_partial_order_cells`] and the transcript is gone. Only the 24 cell MASSES remain
    /// data, and they are the TRUSTED ORACLE's — Machine Boss's exact enumeration, which is the one
    /// thing no principle here can supply.
    ///
    /// ⛔ The enumeration is an INDEPENDENT route to the same cell space: it builds leaf SUBSETS
    /// combinatorially and never calls `parse_column_token`, so an error in the token parser shows up
    /// as a cell-set or per-cell-count disagreement rather than being reproduced on both sides. The
    /// two sides share only `multi_leaf_match_key` — the RENDERING convention, which is what the
    /// W5-52 single-renderer decision deliberately made shared; the match-list CONTENT, which is the
    /// claim, is derived twice.
    fn enumerate_partial_order_cells(
        lengths: &[usize],
    ) -> (std::collections::BTreeMap<String, usize>, usize) {
        // Every alignment of these leaves is a SEQUENCE OF COLUMNS, each column a non-empty subset of
        // the leaves that still have residues left, each leaf consuming its residues in order. (A
        // silent all-absent column contributes nothing and cannot repeat indefinitely in the oracle's
        // enumeration, so the sequence space is finite: at most `Σ lengths` columns.)
        let n = lengths.len();
        let mut cells: std::collections::BTreeMap<String, usize> = Default::default();
        let mut total = 0usize;
        let mut remaining = lengths.to_vec();
        let mut cursor = vec![0usize; n];
        let mut matches: Vec<MultiLeafMatch> = Vec::new();

        fn rec(
            n: usize,
            remaining: &mut Vec<usize>,
            cursor: &mut Vec<usize>,
            matches: &mut Vec<MultiLeafMatch>,
            cells: &mut std::collections::BTreeMap<String, usize>,
            total: &mut usize,
        ) {
            if remaining.iter().all(|&r| r == 0) {
                *cells.entry(multi_leaf_match_key(matches)).or_insert(0) += 1;
                *total += 1;
                return;
            }
            let avail: Vec<usize> = (0..n).filter(|&d| remaining[d] > 0).collect();
            // Every non-empty subset of the available leaves, in ascending-index order (which is the
            // order a match list records, so no sort is needed).
            for mask in 1u32..(1u32 << avail.len()) {
                let subset: Vec<usize> =
                    (0..avail.len()).filter(|&i| mask >> i & 1 == 1).map(|i| avail[i]).collect();
                let pushed = subset.len() >= 2;
                if pushed {
                    matches.push(MultiLeafMatch {
                        positions: subset.iter().map(|&d| cursor[d]).collect(),
                        leaves: subset.clone(),
                    });
                }
                for &d in &subset {
                    remaining[d] -= 1;
                    cursor[d] += 1;
                }
                rec(n, remaining, cursor, matches, cells, total);
                for &d in &subset {
                    remaining[d] += 1;
                    cursor[d] -= 1;
                }
                if pushed {
                    matches.pop();
                }
            }
        }

        rec(n, &mut remaining, &mut cursor, &mut matches, &mut cells, &mut total);
        (cells, total)
    }

    /// ★ The 24 cell MASSES — the log-sum-exp of each cell's `log_p` under Machine Boss's exact
    /// enumeration. ⛔ These are the ONE part of this gate that cannot be derived here: they are the
    /// trusted oracle's answer, computed offline by a different program. Everything else about the
    /// cell space is now computed.
    const ORACLE_CELL_MASS: &[(&str, f64)] = &[
        ("0@0,1@0|0@1,1@1,2@0", -10.281251049605064),
        ("0@0,1@0,2@0|0@1,1@1", -10.57551412883815),
        ("0@0,1@0|0@1,1@1", -13.14093775387225),
        ("0@1,1@0,2@0", -13.220007978770763),
        ("0@0,1@1,2@0", -14.00332233357235),
        ("0@1,1@1,2@0", -14.292160774102667),
        ("0@0,1@0,2@0", -14.586423853335752),
        ("0@0,1@1|0@1,2@0", -15.41122846571611),
        ("0@1,2@0", -15.999184606387555),
        ("0@0,2@0|0@1,1@0", -16.053131293324068),
        ("0@0,1@0|0@1,2@0", -16.091313962497278),
        ("1@0,2@0|0@0,1@1", -16.514364763066197),
        ("0@0,2@0", -16.641087433995505),
        ("0@0,2@0|0@1,1@1", -16.733216790105235),
        ("0@1,1@0|1@1,2@0", -16.982586345798197),
        ("1@0,2@0", -17.261225549318507),
        ("1@0,2@0|0@1,1@1", -17.424530488020626),
        ("", -17.633044169622277),
        ("0@1,1@0", -17.689393653629384),
        ("0@0,1@1", -17.689393653629388),
        ("1@1,2@0", -17.729447132050506),
        ("0@0,1@0|1@1,2@0", -17.892752070752614),
        ("0@1,1@1", -18.412520475168442),
        ("0@0,1@0", -18.412520475168442),
    ];

    fn lse(xs: &[f64]) -> f64 {
        let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return f64::NEG_INFINITY;
        }
        m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
    }

    /// ★★ **The gate: bucket the committed boss fixture by TOKEN and reproduce a cell space DERIVED
    /// from the combinatorial definition** — every key, every alignment count, every cell mass.
    ///
    /// Three claims, with three different warrants:
    ///  1. the cell SET and the per-cell COUNTS match an independent enumeration ⇒ FROM PRINCIPLE;
    ///  2. the cell MASSES match Machine Boss's exact per-alignment log-probabilities ⇒ TRUSTED ORACLE;
    ///  3. the masses log-sum-exp back to the fixture's own `log_z_exact` ⇒ a PARTITION IDENTITY,
    ///     which needs neither.
    ///
    /// ★ Claim 1 also certifies the FIXTURE: 101 column sequences is the COMPLETE enumeration for
    /// lengths (2, 2, 1), so a future re-bake under a column budget would be caught here rather than
    /// silently shrinking the cell space every dependent statistical cell compares against.
    #[test]
    fn the_boss_fixture_buckets_into_the_derived_cell_space() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../experiments/oracle/fixtures/cases")
            .join(FIXTURE);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let v: serde_json::Value = serde_json::from_str(&text).expect("fixture is JSON");
        let per = v["per_alignment"].as_array().expect("per_alignment");
        let log_z_exact = v["log_z_exact"].as_f64().expect("log_z_exact");
        let shape = abc_shape();

        // ⛔ The leaf lengths come from the FIXTURE, not from a literal: the enumeration must describe
        //    the alignments actually on disk, or claim 1 would be two independent answers to two
        //    different questions.
        let lengths: Vec<usize> = ["seq_A", "seq_B", "seq_C"]
            .iter()
            .map(|k| v[*k].as_str().expect("seq").chars().count())
            .collect();

        let mut buckets: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for e in per {
            let toks: Vec<String> = e["alignment"]
                .as_array()
                .expect("alignment")
                .iter()
                .map(|t| t.as_str().expect("token is a string").to_string())
                .collect();
            let m = tokens_to_multi_leaf_partial_order(&toks, &shape)
                .unwrap_or_else(|err| panic!("{toks:?}: {err}"));
            buckets.entry(multi_leaf_match_key(&m)).or_default().push(
                e["log_p"].as_f64().expect("log_p"),
            );
        }

        // ---- Claim 1: the cell space, FROM PRINCIPLE ----------------------------------------
        let (derived, derived_total) = enumerate_partial_order_cells(&lengths);

        // Non-vacuity: a parser returning an empty map for every token would put all 101 alignments
        // in the single empty cell, and an enumerator that generated nothing would agree with it.
        assert!(derived.len() >= 2, "the enumeration produced {} cell(s)", derived.len());
        assert!(
            derived.keys().filter(|k| !k.is_empty()).count() >= 20,
            "only {} non-empty derived cells",
            derived.keys().filter(|k| !k.is_empty()).count()
        );

        assert_eq!(
            derived_total,
            per.len(),
            "the fixture holds {} alignments but the complete enumeration for lengths {lengths:?} \
             has {derived_total} — the oracle is no longer the complete enumeration (a column \
             budget?), so every dependent cell's reference distribution has changed",
            per.len()
        );

        let got: std::collections::BTreeSet<&str> = buckets.keys().map(String::as_str).collect();
        let want: std::collections::BTreeSet<&str> = derived.keys().map(String::as_str).collect();
        assert_eq!(got, want, "the bucketed cell key set differs from the derived one");

        for (key, n) in &derived {
            let v = buckets.get(key).unwrap_or_else(|| panic!("missing cell {key:?}"));
            assert_eq!(v.len(), *n, "alignment count for cell {key:?}");
        }

        // ---- Claim 2: the cell masses, FROM THE ORACLE ---------------------------------------
        assert_eq!(
            ORACLE_CELL_MASS.len(),
            derived.len(),
            "the oracle mass table has {} rows against {} derived cells",
            ORACLE_CELL_MASS.len(),
            derived.len()
        );
        for (key, mass) in ORACLE_CELL_MASS {
            let v = buckets.get(*key).unwrap_or_else(|| panic!("missing cell {key:?}"));
            let got = lse(v);
            assert!((got - mass).abs() < 1e-12, "cell {key:?}: got {got}, oracle {mass}");
        }

        // ---- Claim 3: the partition identity, needing neither --------------------------------
        let total: usize = buckets.values().map(Vec::len).sum();
        assert_eq!(total, per.len(), "cells do not partition the alignment list");
        let cell_masses: Vec<f64> = buckets.values().map(|v| lse(v)).collect();
        let summed = lse(&cell_masses);
        assert!(
            (summed - log_z_exact).abs() < 1e-12,
            "cells sum to {summed}, fixture log_z_exact {log_z_exact}"
        );
    }

    /// ⛔ The enumerator must be able to FAIL — otherwise claim 1 is two spellings of one answer.
    /// Pinned at a shape small enough to count by hand: lengths (1, 1) over two leaves give exactly
    /// three alignments — `A` then `B`, `B` then `A`, or one shared column — i.e. two cells, the
    /// empty one (seen twice) and the single match `0@0,1@0`.
    #[test]
    fn the_enumeration_is_falsifiable_at_a_hand_countable_shape() {
        let (cells, total) = enumerate_partial_order_cells(&[1, 1]);
        assert_eq!(total, 3, "column sequences for (1,1)");
        assert_eq!(cells.len(), 2, "cells for (1,1)");
        assert_eq!(cells.get(""), Some(&2));
        assert_eq!(cells.get("0@0,1@0"), Some(&1));
        // And the cursor must advance past UNMATCHED columns: with lengths (2,1) the shared column
        // can fall after leaf 0's first residue, which is the `0@1,1@0` cell.
        let (cells2, _) = enumerate_partial_order_cells(&[2, 1]);
        assert!(cells2.contains_key("0@1,1@0"), "cells: {:?}", cells2.keys().collect::<Vec<_>>());
    }
}


/// Shared fixture + oracle machinery for the two cells that drive the committed 3-leaf Machine-Boss
/// `01v10v1` oracle (W5-53 `mh_vs_exact_tests` and W5-54 `chain_vs_oracle_tests`).  ⛔ ONE copy: the
/// two cells must bucket the SAME fixture into the SAME cell space, which is the whole premise of
/// comparing their statistics to each other and to the reference.
#[cfg(test)]
pub(crate) mod oracle_fixture_support {
    use super::*;
    use crate::engine::{run_mcmc_native, HistoryData, NativeRunConfig, PairwiseData};
    use rustc_hash::FxHashMap;

    pub(crate) const LAM: f64 = 0.08;
    pub(crate) const MU: f64 = 0.11;
    pub(crate) const R_FRAG: f64 = 0.37;
    pub(crate) const EXPANSION: f64 = 0.6;
    pub(crate) const FIXTURE: &str =
        "marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1_target.json";
    /// ⚠ The SAME tree/sequences/params, enumerated under the ν-singlet PROPOSAL preset instead of
    /// standard TKF92 — the two differ ONLY in the root-length law. Its `log_z_exact` is the
    /// exact-LSE codegen oracle.
    pub(crate) const FIXTURE_PROPOSAL: &str =
        "marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json";

    /// ⚠ The reference also passes `logScaleBound: 0.5`. ✔ MEASURED INERT: its only consumer is
    /// `TreeScaling` (`ts/moves/core-moves.ts:361`), whose weight is 0 in this chain — so there is no
    /// Rust field to set and nothing is dropped by not setting one.
    ///
    /// ★ The START state is `parseTreeAndMSA` over the fixture's sequences PADDED to the longest
    /// (`A=01`, `B=10`, `C=1-`) with `'*'` internal rows, DUMPED FROM THE LIVE TYPESCRIPT rather than
    /// derived by hand: `seqLen {A:2,B:2,C:1,P:2,R:2}`, `seqs {A:[0,1], B:[1,0], C:[1]}`, pairwise
    /// `A-P`/`B-P`/`P-R` the 2-column identity and `C-R` the single pair `[0,0]` (C's gap in column 1).
    /// ⛔ P and R carry a LENGTH but NO `seqs` entry — that IS the `'*'` placeholder, and going through
    /// `parse_tree_and_msa` with a literal `'*'` instead would set `uses_extended` and drag the IUPAC
    /// obs table into a binary-alphabet chain.
    pub(crate) fn fixture_history() -> HistoryData {
        HistoryData {
            edges: vec![[0, 2], [1, 2], [2, 4], [3, 4]],
            branch_length: vec![(0, 2, 0.25), (1, 2, 0.55), (2, 4, 0.12), (3, 4, 0.80)],
            seq_len: vec![(0, 2), (1, 2), (2, 2), (3, 1), (4, 2)],
            seqs: vec![(0, vec![0, 1]), (1, vec![1, 0]), (3, vec![1])],
            pairwise: vec![
                PairwiseData { lo: 0, hi: 2, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 1, hi: 2, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 2, hi: 4, pairs: vec![[0, 0], [1, 1]] },
                PairwiseData { lo: 3, hi: 4, pairs: vec![[0, 0]] },
            ],
        }
    }

    pub(crate) fn lse(xs: &[f64]) -> f64 {
        let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return f64::NEG_INFINITY;
        }
        m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
    }

    /// ★★ An oracle law, read off a committed Machine-Boss fixture and bucketed with W5-52's
    /// TOKEN → key direction — the same `multi_leaf_match_key` the chain side is lumped through, so
    /// the two land in one cell space by construction.
    ///
    /// `file` picks WHICH oracle: `..._01v10v1_target.json` is the standard-TKF92 TARGET (normalised
    /// by its `log_z`), `..._01v10v1.json` the ν-singlet PROPOSAL preset (by its `log_z_exact`).
    pub(crate) fn oracle_cells(file: &str, z_field: &str) -> FxHashMap<String, f64> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../experiments/oracle/fixtures/cases")
            .join(file);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let v: serde_json::Value = serde_json::from_str(&text).expect("fixture is JSON");
        let log_z = v[z_field].as_f64().unwrap_or_else(|| panic!("{file}: no {z_field}"));
        let shape = TreeShape::pair(
            TreeShape::pair(TreeShape::Leaf(0), TreeShape::Leaf(1)),
            TreeShape::Leaf(2),
        );
        let mut buckets: FxHashMap<String, Vec<f64>> = FxHashMap::default();
        for e in v["per_alignment"].as_array().expect("per_alignment") {
            let toks: Vec<String> = e["alignment"].as_array().expect("alignment").iter()
                .map(|t| t.as_str().expect("token").to_string()).collect();
            let m = tokens_to_multi_leaf_partial_order(&toks, &shape)
                .unwrap_or_else(|err| panic!("{toks:?}: {err}"));
            buckets.entry(multi_leaf_match_key(&m)).or_default()
                .push(e["log_p"].as_f64().expect("log_p"));
        }
        buckets.into_iter().map(|(k, lps)| (k, (lse(&lps) - log_z).exp())).collect()
    }

    /// The standard-TKF92 TARGET law — what the production chain is supposed to sample.
    pub(crate) fn exact_target() -> FxHashMap<String, f64> {
        oracle_cells(FIXTURE, "log_z")
    }

    /// The ν-singlet PROPOSAL-preset law, the OTHER committed enumeration of the same fixture.
    pub(crate) fn exact_proposal() -> FxHashMap<String, f64> {
        oracle_cells(FIXTURE_PROPOSAL, "log_z_exact")
    }

    /// The chain's lumped empirical law AND its per-accept lumped trajectory, keyed exactly as the
    /// reference keys it.
    ///
    /// Returns `(thinned counts, sample count, the ACCEPTED-state sequence, accepts, proposals)`.
    /// ⛔ The accepted sequence comes from `state_key_trace`, which the engine pushes on iteration 0
    /// and after every ACCEPT — so consecutive pairs are exactly the accepted transitions a flux
    /// statistic counts. Its keys are `topology_key :: alignment_key`; alignSubtree cannot change the
    /// topology, so the prefix is constant and is ASSERTED to be (that constancy is itself a check on
    /// the move) before the suffix is compared to the oracle's alignment-only keys.
    pub(crate) fn empirical_with_flux(
        seed: u32, iters: usize, burn: usize, thin: usize,
    ) -> (FxHashMap<String, usize>, usize, Vec<String>, u32, u32) {
        // Binary alphabet, every off-diagonal rate 1/k = 0.5, uniform π — the reference's `dnaParams`.
        let q = vec![-0.5, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64, 0.5];
        let mut c = NativeRunConfig { ..Default::default() };
        c.lambda = LAM; c.mu = MU; c.r = R_FRAG;
        c.seed = seed; c.n = iters; c.thinning = thin; c.burn_in = burn;
        c.w_align_subtree = 1.0;
        c.subtree_expansion_prob = EXPANSION;
        c.band_width = f64::INFINITY;
        c.max_seq_length = f64::INFINITY;
        c.max_branch_length = f64::INFINITY;
        c.max_internal_seq_len_ratio = 1e9;
        c.slide_reach = f64::INFINITY;
        c.bmtr_reach = f64::INFINITY;
        c.beta_power = 1.0; c.temperature_sub = 1.0; c.temperature_indel = 1.0;
        c.record_trace = true;
        c.record_state_keys = true;
        let out = run_mcmc_native(&fixture_history(), &q, &pi, c);
        // The reference's `leafMap` is A→0, B→1, C→2, i.e. leaf NODES 0, 1, 3.
        let leaf_order: Vec<(Node, usize)> = vec![(0, 0), (1, 1), (3, 2)];
        let mut counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut n = 0usize;
        for hr in &out.sampled_histories {
            let d = HistoryData {
                edges: hr.edges.clone(),
                branch_length: hr.branch_length.clone(),
                seq_len: hr.seq_len.clone(),
                seqs: hr.seqs.clone(),
                pairwise: hr.pairwise.iter()
                    .map(|(lo, hi, pairs)| PairwiseData { lo: *lo, hi: *hi, pairs: pairs.clone() })
                    .collect(),
            };
            *counts.entry(alignment_key(&History::from_data(&d), &leaf_order)).or_insert(0) += 1;
            n += 1;
        }
        // ⛔ The topology half MUST be constant — alignSubtree realigns, it does not regraft. Assert it
        //    rather than assume it: if it ever moved, stripping the prefix would silently merge two
        //    different topologies' alignment cells into one.
        let mut topo: Option<String> = None;
        let accepted_keys: Vec<String> = out.state_key_trace.iter().map(|k| {
            let (t, a) = k.split_once("::").unwrap_or_else(|| panic!("state key has no '::': {k:?}"));
            match &topo {
                None => topo = Some(t.to_string()),
                Some(t0) => assert_eq!(t0, t, "alignSubtree changed the TOPOLOGY"),
            }
            a.to_string()
        }).collect();
        let [acc, prop] = *out.acceptance.builtin.get("alignSubtree").unwrap_or(&[0, 0]);
        (counts, n, accepted_keys, acc, prop)
    }

}

/// ★★★ **W5-53 — `_stat_alignsubtree_mh_vs_exact`: the alignSubtree chain against the EXACT
/// enumerated alignment posterior.**
///
/// The register calls this *"the strongest single-fixture correctness check we have"*, and the
/// reason is the one thing a flux/DB gate structurally cannot do: a chain can be perfectly
/// reversible with respect to the WRONG law, and every `_stat_db_*` cell in this estate would still
/// pass (W5-33 measured exactly that — tempering the accept to `π^1.08` left all sixteen flux cells
/// green). Here the comparison is against a target computed by a DIFFERENT PROGRAM — Machine Boss's
/// exact enumeration of all 101 alignments of the 3-leaf `01v10v1` fixture, frozen on disk — so a
/// self-consistently wrong target has nowhere to hide.
///
/// ⚠ **The port target is the EXPERIMENT SCRIPT**, `ts/experiments/stat-alignsubtree-mh-vs-exact.ts`;
/// the jest file is an `execFileSync('npx', ['tsx', …])` wrapper holding no chain code.
///
/// ⛔ **It must live inside `rust/src/`, not `rust/tests/`** (the register row said the latter and is
/// corrected): the lumping takes a `&History`, and `History` is `pub(crate)`.
#[cfg(test)]
mod mh_vs_exact_tests {
    use super::oracle_fixture_support::*;
    use rustc_hash::FxHashMap;

    // The reference's own chain settings, transcribed. (The fixture, params and oracle live in
    // `oracle_fixture_support`, shared with W5-54's sibling cell.)
    const ITERS: usize = 100_000;
    const BURN: usize = 5_000;
    const THIN: usize = 10;
    const SEED: u32 = 20_260_524;

    // ★★ THE REFERENCE'S OWN RUN, 2026-12-09, at these exact settings:
    //    `StatResult: TV=0.0569, maxDev=0.0412, samples=9500, cells=21, accept=52.1%, runtime=396s`.
    //    ⚠ It PASSES, and `maxDev` sits at 0.0412 against its own 0.045 bound — a 9 % margin. The
    //    reference's header explains why: the per-cell floor is ~0.030, is ESS-limited rather than
    //    n-limited (100k → 0.0303, 300k → 0.0300), and its 8-draw observed max was 0.0413. So 0.045
    //    is a measured-floor bound with deliberately thin headroom, NOT a slack one.
    const TS_TV: f64 = 0.0569;
    const TS_MAX_DEV: f64 = 0.0412;
    const TS_CELLS: usize = 21;
    const TS_RELIABLE_CELLS: usize = 5;
    const TS_ACCEPT_RATE: f64 = 0.521;
    // The reference's two gates, inherited — legitimately, because the GROUND they were measured on
    // travels with them: the fixture, the params, the seed, the chain length, the burn-in, the
    // thinning, the expansion probability and the move set are all transcribed, and the port drives
    // `run_mcmc_native`, which carries the same per-iteration selectMove draw `runMCMC` does.
    // [[port-the-fixture-not-just-the-statistic]]
    const TV_BOUND: f64 = 0.10;
    const MAX_DEV_BOUND: f64 = 0.045;
    /// A cell counts as "reliable" when the EXACT law gives it ≥ 1 %: below that the empirical count
    /// is a handful of samples and the deviation is dominated by its own Poisson noise.
    const RELIABLE: f64 = 0.01;

    /// ★★★ **The assertion: the alignSubtree chain's lumped law matches an EXACTLY ENUMERATED
    /// posterior computed by a different program.**
    ///
    /// # Why this is not another flux cell
    ///
    /// Every `_stat_db_*` gate compares the chain to ITSELF (forward flux vs reverse flux), so a
    /// chain that is detailed-balanced with respect to the WRONG law passes them all — ✔ W5-33
    /// measured it: tempering this very move's accept to `π^1.08` left **all sixteen** flux cells
    /// green. The oracle here shares no code with the engine: Machine Boss enumerated all 101
    /// alignments of this fixture offline and the result is frozen on disk with its own `log_z`.
    ///
    /// # ⛔⛔ DECLARED NON-ASSERTION: the AGGREGATE TV bound CANNOT FAIL on this fixture
    ///
    /// ✔ MEASURED, by tempering this move's accept to `π^k` — a gross, demonstrably-applied defect
    /// (the accept count moves every time), against a clean `tv 0.0570 / maxDev 0.0373 / cells 21`:
    ///
    /// | `k` | accepts | `tv` | `maxDev` | cells | verdict |
    /// |---|---|---|---|---|---|
    /// | 1.00 | 52 067 | 0.0570 | 0.0373 | 21 | clean |
    /// | 1.08 | 51 957 | 0.0570 | 0.0393 | 21 | **PASSES** — W5-33's defect is below this fixture's floor |
    /// | 1.50 | 51 540 | 0.0575 | 0.0463 | 22 | FAILS (`maxDev`, then the cell count) |
    /// | 3.00 | 50 600 | 0.0561 | 0.0510 | 23 | FAILS (same two) |
    ///
    /// ⇒ **`tv` never leaves `0.056–0.058` against a bound of `0.10`** — at `k = 3` it is CLOSER to the
    /// reference's 0.0569 than the clean run is. On a 21-cell posterior this flat, tempering
    /// redistributes mass inside the noise floor and the dominant cells stay dominant. The reference's
    /// own header half-says this (*"the aggregate TV passes comfortably"*); what was never measured is
    /// that it passes comfortably while the sampler is badly wrong.
    /// ⛔ So do NOT read a green `tv` as evidence, and do NOT "strengthen" this cell by tightening the
    /// TV bound — 0.0570 vs 0.0561 is not a direction a threshold can separate.
    ///
    /// ★ **The two statistics WITH power are the per-cell `maxDev` and the CELL COUNT**, and both are
    /// asserted: `maxDev` is the reference's own gate and it is what fires first at `k = 1.5`, while
    /// `emp.len() == 21` is exact and moves at every `k > 1`. Same shape as W5-50's finding one
    /// increment earlier — the aggregate statistic is the blind one, the count is what has teeth.
    ///
    /// # What neither can see
    ///
    /// ⚠ The per-cell statistic has a MEASURED noise floor of ~0.030 that does NOT shrink with
    /// iterations (the reference tried 3×: 0.0303 → 0.0300), and `k = 1.08` sits under it. ⇒ this cell
    /// resolves a gross target error, not a sub-noise one, and raising `ITERS` is the wrong lever if it
    /// ever reads marginal.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_chain_matches_the_exactly_enumerated_alignment_posterior() {
        let target = exact_target();
        let (counts, n, _keys, acc, prop) = empirical_with_flux(SEED, ITERS, BURN, THIN);
        assert!(n > 0, "no thinned samples");

        let emp: FxHashMap<String, f64> =
            counts.iter().map(|(k, &c)| (k.clone(), c as f64 / n as f64)).collect();

        let mut keys: std::collections::BTreeSet<&str> = Default::default();
        for k in target.keys() { keys.insert(k); }
        for k in emp.keys() { keys.insert(k); }

        let mut tv = 0.0f64;
        let mut max_dev = 0.0f64;
        let mut worst = String::new();
        for k in &keys {
            let rv = target.get(*k).copied().unwrap_or(0.0);
            let ev = emp.get(*k).copied().unwrap_or(0.0);
            tv += (ev - rv).abs();
            if rv >= RELIABLE && (ev - rv).abs() > max_dev {
                max_dev = (ev - rv).abs();
                worst = (*k).to_string();
            }
        }
        tv *= 0.5;
        let reliable = target.values().filter(|&&v| v >= RELIABLE).count();
        let accept_rate = acc as f64 / ITERS as f64;

        eprintln!(
            "MH-vs-exact: tv={tv:.4} (TS {TS_TV:.4})  maxDev={max_dev:.4} (TS {TS_MAX_DEV:.4}) on {worst:?}\n\
             MH-vs-exact: cells={} (TS {TS_CELLS})  reliable={reliable} (TS {TS_RELIABLE_CELLS})  \
             samples={n}  accept={accept_rate:.3} ({acc}/{prop}, TS {TS_ACCEPT_RATE:.3})",
            emp.len()
        );

        // ⛔ NON-VACUITY FIRST. A chain that never moved would sit in one cell, and `tv` would then be
        //    ~1 (loud) — but a chain whose SAMPLES were all dropped, or whose lumping collapsed, would
        //    read tv ≈ 0 against an empty comparison. Pin the shape before the statistic.
        assert_eq!(n, 9_500, "thinned sample count");
        assert!(acc > 0 && acc < prop, "alignSubtree accepted {acc} of {prop} — a dead or always-accepting move");
        assert!(emp.len() >= 10, "chain reached only {} lumped cells", emp.len());
        assert_eq!(reliable, TS_RELIABLE_CELLS, "the reference's reliable-cell count");

        // ★ The two gates the reference makes.
        assert!(tv < TV_BOUND, "TV(empirical, exact) = {tv:.4}, bound {TV_BOUND}");
        assert!(
            max_dev < MAX_DEV_BOUND,
            "max |emp − exact| on reliable cells = {max_dev:.4} at {worst:?}, bound {MAX_DEV_BOUND}. \
             ⛔ Do NOT raise this bound or ITERS: the floor is ESS-limited, so a genuine breach means \
             the chain is sampling a different law, not that the run was too short."
        );

        // ★★ AND THE CROSS-TIER PIN, which is what gives the cell teeth a loose TV bound would not:
        //    a mis-ported fixture, a wrong lumping key or a wrong move set moves these; the bounds
        //    above are wide enough to absorb all three.
        assert_eq!(emp.len(), TS_CELLS, "cells visited differs from the reference");
        assert!((tv - TS_TV).abs() < 0.02, "tv {tv:.4} vs reference {TS_TV:.4}");
        assert!(
            (accept_rate - TS_ACCEPT_RATE).abs() < 0.02,
            "accept rate {accept_rate:.3} vs reference {TS_ACCEPT_RATE:.3}"
        );
    }
}

/// ★★★ **W5-54 — `_ultrastat_chain_vs_oracle_3leaf`: the TOP-CELL RATIO and the ACCEPTED FLUX, the
/// two statistics W5-53 measured the aggregate TV to be blind to.**
///
/// Same fixture and same frozen Machine-Boss oracle as [`mh_vs_exact_tests`], and deliberately so:
/// what this cell adds is not another TV but the two LOCAL statistics —
///
/// 1. the **top-cell ratio** `π̂(A)/π̂(B)` against the exact `π(A)/π(B)`, the tightest finite-N check
///    this fixture supports; and
/// 2. the **accepted-flux symmetry** `N(A→B) / N(B→A)` on the lumped chain, which is a detailed-balance
///    statement and needs no oracle at all.
///
/// ⇒ together they cover exactly the gap W5-53 measured: tempering the accept moved `tv` by 0.001 and
/// the per-cell deviation by 0.014, while a RATIO between two dominant cells is the thing a tempered
/// law actually distorts.
///
/// # ⛔⛔ THE CONSTRUCTION DIFFERS FROM THE REFERENCE'S, DELIBERATELY, AND THE BOUNDS ARE RE-DERIVED
///
/// The reference is a HAND-ROLLED chain (`SampleSubtree` → `AlignSubtree` → an explicit
/// `Math.log(rng()) < logHR`), written that way to avoid `runMCMC`'s per-iteration `selectMove` draw.
/// A Rust twin of that composition is NOT available cheaply and would not be bit-identical anyway:
/// `align_subtree_move` draws its accept from the FORKED CHILD rng while the reference draws it from
/// the PARENT, and building its `MoveCtx` by hand would be a second copy of a 60-line selection
/// assembly whose own comments document how easy it is to get wrong (the `prop_q`-vs-`scorer_q` trap).
/// ⇒ this cell drives the PRODUCTION path, `run_mcmc_native`, and therefore **re-derives its bounds**
/// rather than inheriting the reference's 5 % / 5 % / 0.10 — the obligation the register row records.
///
/// ⚠ The reference's header warns that `runMCMC` at its seed *"gets stuck in cell B (5 of 24 cells)"*.
/// ✔ MEASURED STALE: W5-53's production chain on this same fixture reaches **21 of 24** cells. That
/// observation is from 2026-05 and predates the kernel work since.
#[cfg(test)]
mod chain_vs_oracle_tests {
    use super::*;
    use super::oracle_fixture_support::*;
    use rustc_hash::FxHashMap;

    const ITERS: usize = 200_000;
    const BURN: usize = 10_000;
    const THIN: usize = 10;
    const SEED: u32 = 20_260_522;

    // ★★ THE REFERENCE'S OWN RUN, 2026-12-09, at 200 000 iterations / burn 10 000 / thin 10:
    //    `Acceptance 103771/107816 = 96.2% · reference cells 24, empirical 23 · TV 0.0527 ·
    //     top-cell ratio target 1.3421 emp 1.3629 (relErr 1.5%) · DB at top pair 9355/9319 = 1.004`.
    //    ✔ It PASSES, in 217 s.
    //
    // ⚠ THE ACCEPTANCE DENOMINATORS DIFFER AND THE TWO FIGURES RECONCILE EXACTLY. The reference
    //    counts 96.2 % of its 107 816 NON-SKIPPED proposals (it `continue`s before proposing whenever
    //    SampleSubtree returns fewer than two usable leaves — 46 % of iterations here), while the
    //    production path counts every iteration, so W5-53 reads 52.1 % of 100 000. ✔ 0.521 / 0.54 ≈
    //    0.965: same kernel, same accept rate, different denominator — not a divergence.
    const TS_TV: f64 = 0.0527;
    const TS_RATIO_REL_ERR: f64 = 0.015;
    const TS_FLUX_REL_ERR: f64 = 0.0039; // 9355 / 9319
    const TS_ACCEPTS: usize = 103_771;

    // ★★ THE BOUNDS ARE DERIVED, NOT INHERITED — the construction differs (see the module header), so
    //    the reference's 5 % / 5 % / 0.10 carry no authority here. ✔ MEASURED, four seeds:
    //      ratio relErr  0.0220 / 0.0167 / 0.0036 / 0.0178   (max 0.0220)
    //      flux  relErr  0.0020 / 0.0051 / 0.0015 / 0.0010   (max 0.0051)
    //      tv            0.0530 / 0.0526 / 0.0567 / 0.0524   (max 0.0567)
    //      cells             24 /     23 /     22 /     24
    /// Measured baseline max 0.0220; the perturbed value at `π^1.5` is 0.0508. 2.3× the baseline, and
    /// it FIRES on the defect. (Coincides with the reference's own 0.05 — arrived at independently.)
    const RATIO_BOUND: f64 = 0.05;
    /// ⚠ TIGHTENED from the reference's 0.05 to **4× the measured baseline max (0.0051)**: flux
    /// symmetry is a far quieter statistic than the ratio, so 0.05 left it ~10× slack.
    const FLUX_BOUND: f64 = 0.02;
    /// Loose BY MEASUREMENT, not by habit — see the declared non-assertion below.
    const TV_BOUND: f64 = 0.10;

    /// ★★★ **The two LOCAL statistics: the top-cell ratio against the exact posterior, and the
    /// accepted-flux symmetry on the lumped chain.**
    ///
    /// # ⛔⛔ DECLARED NON-ASSERTIONS — two of the three statistics are measured BLIND, each for its
    /// own reason
    ///
    /// ✔ MEASURED by tempering the alignSubtree accept to `π^k` (seed 20 260 522, the reference's):
    ///
    /// | `k` | accepts | **ratio relErr** | flux relErr | tv | cells |
    /// |---|---|---|---|---|---|
    /// | 1.00 | 104 057 | 0.0220 | 0.0020 | 0.0530 | 24 |
    /// | 1.08 | 103 859 | 0.0325 | 0.0016 | 0.0528 | 24 |
    /// | 1.50 | 102 934 | **0.0508** → FAILS | 0.0017 | 0.0522 | 24 |
    /// | 3.00 | 100 956 | **0.0682** → FAILS | 0.0020 | 0.0505 | 24 |
    ///
    /// **(1) `tv` is blind, and moves the WRONG WAY** — 0.0530 → 0.0505 as the defect grows, never
    /// leaving 0.050-0.053 against a bound of 0.10. Second independent confirmation of W5-53's
    /// finding, now at a different chain length. ⛔ Do not tighten it; it is not a direction a
    /// threshold can separate.
    ///
    /// **(2) The FLUX ratio is blind TO THIS DEFECT BY CONSTRUCTION, and that is correct rather than
    /// a gap.** A chain tempered to `π^k` is still perfectly detailed-balanced — with respect to the
    /// TEMPERED law — so its accepted flux stays symmetric: 0.0016-0.0020 at every `k`. ★ This is
    /// W5-33's lemma observed from the other side, and it is exactly why the oracle-comparing half of
    /// this cell exists. What the flux half DOES see is an ASYMMETRIC kernel (a Hastings term wrong in
    /// one direction only), which the ratio half would absorb into a shifted stationary law.
    ///
    /// **(3) ⇒ the TOP-CELL RATIO is the statistic with power here**, and it responds MONOTONICALLY.
    /// ⚠ Its RESOLUTION FLOOR is stated rather than implied: `k = 1.5` breaches the bound by only
    /// 1.6 % (0.0508 vs 0.05) and `k = 1.08` passes outright at 0.0325. ⇒ like W5-53, this cell
    /// resolves a GROSS target error, and the bound is where it is because it sits between the
    /// measured baseline (max 0.0220 over four seeds) and the measured broken value — not because
    /// 0.05 was convenient. That it coincides with the reference's own 0.05 is a check, not an
    /// inheritance.
    ///
    /// ⚠ **And the CELL COUNT — W5-53's sharpest pin — has NO power at this length.** It reads 24 at
    /// every `k`, because 200 k iterations saturate the 24-cell support; at W5-53's 100 k it moved
    /// 21 → 22 → 23. ⇒ it is asserted only as a non-vacuity FLOOR here, not as an exact pin.
    #[test]
    #[ignore = "stat-tier: a heavy statistical/DB cell — see `test_tiers`"]
    fn the_top_cell_ratio_and_the_accepted_flux_match_the_exact_posterior() {
        let target = exact_target();
        let (counts, n, keys, acc, prop) = empirical_with_flux(SEED, ITERS, BURN, THIN);
        assert!(n > 0, "no thinned samples");
        let emp: FxHashMap<String, f64> =
            counts.iter().map(|(k, &c)| (k.clone(), c as f64 / n as f64)).collect();

        // The two highest-mass EXACT cells. ⛔ Chosen from the ORACLE, never from the chain: picking
        //    them from the empirical law would let a biased chain nominate the cells it happens to fit.
        let mut by_mass: Vec<(&String, &f64)> = target.iter().collect();
        by_mass.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap().then(a.0.cmp(b.0)));
        let (ka, pa) = (by_mass[0].0.clone(), *by_mass[0].1);
        let (kb, pb) = (by_mass[1].0.clone(), *by_mass[1].1);
        let (ea, eb) = (emp.get(&ka).copied().unwrap_or(0.0), emp.get(&kb).copied().unwrap_or(0.0));
        let ratio_rel_err = ((ea / eb.max(1e-9)) / (pa / pb) - 1.0).abs();

        let (mut n_ab, mut n_ba) = (0usize, 0usize);
        for w in keys.windows(2) {
            if w[0] == ka && w[1] == kb { n_ab += 1; }
            if w[0] == kb && w[1] == ka { n_ba += 1; }
        }
        let flux_rel_err = (n_ab as f64 / (n_ba.max(1) as f64) - 1.0).abs();

        let mut all: std::collections::BTreeSet<&str> = Default::default();
        for k in target.keys() { all.insert(k); }
        for k in emp.keys() { all.insert(k); }
        let tv: f64 = 0.5 * all.iter()
            .map(|k| (emp.get(*k).copied().unwrap_or(0.0) - target.get(*k).copied().unwrap_or(0.0)).abs())
            .sum::<f64>();

        eprintln!(
            "chain-vs-oracle: ratio target={:.4} emp={:.4} relErr={ratio_rel_err:.4} (TS {TS_RATIO_REL_ERR:.4})\n\
             chain-vs-oracle: flux A->B={n_ab} B->A={n_ba} relErr={flux_rel_err:.4} (TS {TS_FLUX_REL_ERR:.4})\n\
             chain-vs-oracle: tv={tv:.4} (TS {TS_TV:.4})  cells={}  accepts={acc}/{prop} (TS {TS_ACCEPTS})",
            pa / pb, ea / eb.max(1e-9), emp.len()
        );

        // ⛔ NON-VACUITY FIRST. A flux ratio of exactly 1.000 is what a chain with ZERO transitions
        //    between the two cells reports, and a ratio statistic over two unvisited cells is 0/0.
        assert!(acc > 0 && acc < prop, "alignSubtree accepted {acc} of {prop}");
        assert!(emp.len() >= 20, "chain reached only {} lumped cells of 24", emp.len());
        assert!(ea > 0.0 && eb > 0.0, "a top-two cell was never visited");
        assert!(
            n_ab >= 1_000 && n_ba >= 1_000,
            "only {n_ab}/{n_ba} accepted transitions between the top pair — the flux ratio is noise"
        );
        assert!(target.values().sum::<f64>() > 0.999, "the oracle does not normalise");

        // ★ The two statistics with their DERIVED bounds, plus the loose-and-declared TV.
        assert!(
            ratio_rel_err < RATIO_BOUND,
            "top-cell ratio relative error {ratio_rel_err:.4} (bound {RATIO_BOUND}); \
             emp {:.4} vs exact {:.4}. ⛔ This is the statistic with POWER on this fixture — a breach \
             means the chain's stationary law is distorted, not that the run was short.",
            ea / eb.max(1e-9), pa / pb
        );
        assert!(
            flux_rel_err < FLUX_BOUND,
            "accepted-flux asymmetry {flux_rel_err:.4} between the top pair ({n_ab} vs {n_ba}), \
             bound {FLUX_BOUND} — detailed balance is broken in ONE direction."
        );
        assert!(tv < TV_BOUND, "TV = {tv:.4}, bound {TV_BOUND}");

        // ★★ CROSS-TIER: the reference's own three statistics, reproduced.
        assert!((tv - TS_TV).abs() < 0.01, "tv {tv:.4} vs reference {TS_TV:.4}");
        assert!(
            (acc as f64 / TS_ACCEPTS as f64 - 1.0).abs() < 0.02,
            "accepts {acc} vs reference {TS_ACCEPTS}"
        );
    }
}

/// ★★★ **W5-55 — `_stat_atomic_alignnodes_gibbs`: AlignNodes ALONE, as a single-branch Gibbs kernel.**
///
/// Every other cell in this module drives `alignSubtree` — the multi-branch peel/rewind move. This one
/// isolates the ATOM underneath it: pick one branch uniformly, `delete_branch` → `align_nodes` →
/// `state_path_to_pair_align` → `add_branch`, and ALWAYS accept. No Metropolis step at all. If
/// `align_nodes` really is Gibbs at `p(alignment on (m,x) | the rest)`, a long scan over the four
/// branches converges to the joint on histories.
///
/// ⛔ **The reference ASSERTS NOTHING** — its last line is `expect(true).toBe(true)` with the comment
/// *"diagnostic only"*. So the port DECIDES the assertion (`WROTE_THE_MISSING_ASSERTION`), and the
/// assertion it writes is the one the reference's own header asks for and then cannot evaluate.
#[cfg(test)]
mod atomic_alignnodes_gibbs_tests {
    use super::oracle_fixture_support::*;
    use super::*;
    use crate::engine::{
        add_branch, align_nodes, delete_branch, state_path_to_pair_align,
        MixtureCfg, ObsTable, SubSpace,
    };
    use crate::numerics::rng::MersenneTwister;
    use crate::tree::{parse_branch, BranchKey};
    use rustc_hash::FxHashMap;

    const ITERS: usize = 200_000;
    const BURN: usize = 5_000;
    const THIN: usize = 10;
    const SEED: u32 = 20_260_522;

    /// The Gibbs chain: one branch per iteration, resampled by `align_nodes`, always accepted.
    fn gibbs_chain(seed: u32, iters: usize, burn: usize, thin: usize)
        -> (FxHashMap<String, usize>, usize)
    {
        let d = fixture_history();
        let mut h = History::from_data(&d);
        let q = vec![-0.5f64, 0.5, 0.5, -0.5];
        let pi = vec![0.5f64, 0.5];
        let table = ObsTable::legacy();
        let mix = MixtureCfg { p_inv: 0.0, gamma_alpha: 1.0, gamma_k: 1, t_sub: 1.0, t_indel: 1.0 };
        let space = SubSpace::new(&q, &pi, mix, &table);
        // ⛔ CANONICAL branch order, where the reference takes the JS `Set`'s insertion order. A
        //    uniform draw over a set is order-INVARIANT in distribution, so this is the same kernel —
        //    but an rng-indexed enumeration must never depend on how the set was built.
        //    [[canonical-enumeration-ledger-reproducibility]]
        let mut branches: Vec<BranchKey> = h.tree.iter().copied().collect();
        branches.sort_unstable();
        assert_eq!(branches.len(), 4, "the fixture is the 4-branch 3-leaf tree");
        let leaf_order: Vec<(Node, usize)> = vec![(0, 0), (1, 1), (3, 2)];

        let mut rng = MersenneTwister::new(seed);
        let mut counts: FxHashMap<String, usize> = FxHashMap::default();
        let mut n = 0usize;
        for i in 0..iters {
            let bk = branches[(rng.random() * branches.len() as f64) as usize];
            let (u, v) = parse_branch(bk);
            let (hm, hx, ell) = delete_branch(&h, u, v);
            // The reference forks for AlignNodes and keeps the branch pick on the parent stream.
            let mut child = rng.fork();
            // ⚠ `guide_pairs: None` — the reference passes the original alignment "just for
            //    completeness" and says so: at `band_width = ∞` the guide is inert.
            let (path, _, _) = align_nodes(
                &hm, u, &hx, v, ell, space, LAM, MU, R_FRAG,
                None, None, f64::INFINITY, None, None, &mut || child.random(),
            );
            h = add_branch(u, v, &hm, &hx, ell, state_path_to_pair_align(&path));
            if i >= burn && (i - burn) % thin == 0 {
                *counts.entry(alignment_key(&h, &leaf_order)).or_insert(0) += 1;
                n += 1;
            }
        }
        (counts, n)
    }

    fn tv(a: &FxHashMap<String, f64>, b: &FxHashMap<String, f64>) -> f64 {
        let mut all: std::collections::BTreeSet<&str> = Default::default();
        for k in a.keys() { all.insert(k); }
        for k in b.keys() { all.insert(k); }
        0.5 * all.iter()
            .map(|k| (a.get(*k).copied().unwrap_or(0.0) - b.get(*k).copied().unwrap_or(0.0)).abs())
            .sum::<f64>()
    }

    // ★★ THE REFERENCE'S OWN RUN, 2026-12-09, at 200 000 iterations / burn 5 000 / thin 10:
    //    `Samples 19500 · reference cells 24, empirical 24 · TV vs the oracle 0.0542 ·
    //     π_A 0.5465 π_B 0.4078 ratio 1.3400 (oracle 0.5160 / 0.3844 = 1.3421)`, in 49 s.
    //    ✔ The port reproduces EVERY ONE to four decimal places — the closest cross-tier agreement in
    //    the W5 burn-down, and unsurprising: the composition is the same four calls in the same order.
    const TS_TV: f64 = 0.0542;
    const TS_EMP_A: f64 = 0.5465;
    const TS_EMP_B: f64 = 0.4078;
    const TS_SAMPLES: usize = 19_500;

    // ★ DERIVED bounds. ✔ MEASURED baseline over four seeds:
    //      tv     0.0542 / 0.0541 / 0.0536 / 0.0552   (max 0.0552, sd ≈ 0.0007)
    //      ratio  0.0016 / 0.0029 / 0.0070 / 0.0026   (max 0.0070)
    //      cells      24 /     24 /     23 /     24
    /// Baseline max 0.0552; the perturbed values are 0.0939 and 0.1361. ⚠ The margin over baseline is
    /// only 1.27×, which is fine here because the baseline spread is ~0.0007 — 25 sd, not 1.3 sd.
    const TV_BOUND: f64 = 0.07;
    /// Baseline 23-24 of 24; a wrong conditional collapses it to 8.
    const CELLS_FLOOR: usize = 22;
    /// Baseline max 0.0070. ⚠ DECLARED not to bite on the defects available here — see below.
    const RATIO_BOUND: f64 = 0.02;

    /// ★★★ **The assertion the reference never made.**
    ///
    /// # ⛔⛔ THE REFERENCE'S THREE-WAY INTERPRETATION IS EMPTY — the two "oracles" are ONE ORACLE
    ///
    /// Its header proposes to read the chain against a TARGET law (standard TKF92) and a PROPOSAL law
    /// (the ν-singlet preset) and conclude from which one it matches. ✔ MEASURED: the two committed
    /// fixtures `…_01v10v1.json` and `…_01v10v1_target.json` hold **the same 101 alignments with
    /// bit-identical `log_p`, the same `log_z` and the same `log_z_exact`** — they differ only in
    /// `name` and in `oracle_version` (`"(tkf92-target-rebake)"`). `TV(target, proposal) = 1.8e-15`.
    /// ⇒ the corpus supplies ONE law, the discrimination the header describes is unavailable from it,
    /// and the register's own prose describing the two as different presets is wrong too.
    /// ⚠ WHY they coincide IS settled, by two further measurements: the two presets do NOT agree —
    /// the base file was simply never a ν-singlet enumeration. (a) W5-45 showed its
    /// `log_z_exact = −9.619516084976244` is the STANDARD-TKF92 partition function, because the engine
    /// (which computes standard TKF92) enumerates to it. (b) The ν-singlet value is **−10.006333**, a
    /// different number, living only as a hardcoded constant in
    /// `_stat_makeTKFLogLikelihood_vs_boss.test.ts:137` — no committed fixture carries a
    /// `log_z_proposal` field at all. ⇒ the mislabel is in the SUITE HEADERS, not in the data, and the
    /// corpus has never held the ν-singlet per-alignment enumeration those suites wanted to compare
    /// against. It is PINNED (`oracles_coincide`) so that a corpus re-bake which genuinely separates them
    /// fails this cell and puts the three-way reading back on the table.
    ///
    /// # ⛔⛔ WHICH STATISTIC HAS POWER DEPENDS ON THE DEFECT'S SHAPE — not just on the fixture
    ///
    /// ✔ MEASURED, by scaling the branch length inside `align_nodes`'s own transition matrix (a Gibbs
    /// kernel drawing from a WRONG conditional — the exact failure this cell exists for):
    ///
    /// | `ell ×` | tv | ratio relErr | cells |
    /// |---|---|---|---|
    /// | 1.00 | 0.0542 | 0.0016 | 24 |
    /// | 1.02 | 0.0533 | 0.0000 | 24 |
    /// | 1.10 | 0.0495 | 0.0024 | 24 |
    /// | 3.00 | **0.1361** | 0.0087 | 24 |
    /// | 0.20 | **0.0939** | 0.0002 | **8** |
    ///
    /// ★★ **The TOP-CELL RATIO — the one statistic with power in W5-54 — is INERT here**, at 0.0002
    /// under a 5× wrong branch length. The reason is structural and worth carrying: W5-54's defect was
    /// an accept TEMPERING, which re-weights the dominant cells against each other, and a ratio is
    /// exactly what that moves. THIS defect shifts mass between few-column and many-column cells, and
    /// the top two move TOGETHER, so their ratio survives. ⇒ **TV and the SUPPORT SIZE are the
    /// statistics with power here, and they were the blind ones there.** The three oracle cells in
    /// this module are complementary, not three spellings of one check.
    ///
    /// ⚠ RESOLUTION FLOOR, stated: at `ell × 1.02` and `× 1.10` TV moves the WRONG WAY (0.0533,
    /// 0.0495 against a clean 0.0542) — the third occurrence of that class in three increments. A mild
    /// distortion is invisible to every statistic here; the cell resolves a GROSS one.
    /// ⚠ NOT `#[ignore]`d, and that was the TIER CENSUS's call rather than mine: I declared it in the
    /// stat tier out of habit and `the_stat_tier_budget_is_stated_and_non_trivial` REFUSED it — at
    /// 2.4 s it is below the 3 s fast-lane budget, so it belongs where it runs per-PR. Moved rather
    /// than weakening the guard to fit the cell (the W5-31 precedent). ⛔ If a future edit makes it
    /// slower than 3 s, declare it in `test_tiers` and `#[ignore]` it — do not raise the budget.
    #[test]
    fn the_single_branch_gibbs_chain_matches_the_exactly_enumerated_posterior() {
        let target = exact_target();
        let proposal = exact_proposal();

        // ★ THE FINDING, pinned: the corpus holds ONE law under two names.
        let sep = tv(&target, &proposal);
        assert!(
            sep < 1e-12,
            "the two committed oracles now DIFFER (TV {sep:.3e}). That is a change in the fixture \
             corpus, not a regression here — the reference's TARGET-vs-PROPOSAL discrimination has \
             become available and this cell should be extended to make it."
        );

        let (counts, n) = gibbs_chain(SEED, ITERS, BURN, THIN);
        let emp: FxHashMap<String, f64> =
            counts.iter().map(|(k, &c)| (k.clone(), c as f64 / n as f64)).collect();

        // The two highest-mass EXACT cells, chosen from the ORACLE (never from the chain).
        let mut by_mass: Vec<(&String, &f64)> = target.iter().collect();
        by_mass.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap().then(a.0.cmp(b.0)));
        let (ka, pa) = (by_mass[0].0.clone(), *by_mass[0].1);
        let (kb, pb) = (by_mass[1].0.clone(), *by_mass[1].1);
        let (ea, eb) = (emp.get(&ka).copied().unwrap_or(0.0), emp.get(&kb).copied().unwrap_or(0.0));
        let ratio_rel_err = ((ea / eb.max(1e-9)) / (pa / pb) - 1.0).abs();
        let tv_emp = tv(&emp, &target);

        eprintln!(
            "alignnodes-gibbs: tv={tv_emp:.4} (TS {TS_TV:.4})  cells={} of {}  samples={n}\n\
             alignnodes-gibbs: emp A={ea:.4} (TS {TS_EMP_A:.4}) B={eb:.4} (TS {TS_EMP_B:.4})  \
             ratio={:.4} vs exact {:.4} (relErr {ratio_rel_err:.4})",
            emp.len(), target.len(), ea / eb.max(1e-9), pa / pb
        );

        // ⛔ NON-VACUITY FIRST — a frozen chain would sit in one cell and still report a finite TV.
        assert_eq!(n, TS_SAMPLES, "thinned sample count");
        assert!(emp.len() > 1, "the chain never left its starting cell");
        assert!(ea > 0.0 && eb > 0.0, "a top-two cell was never visited");
        assert!(target.values().sum::<f64>() > 0.999, "the oracle does not normalise");

        // ★ The three statistics, with their derived bounds.
        assert!(
            tv_emp < TV_BOUND,
            "TV(empirical, exact) = {tv_emp:.4}, bound {TV_BOUND}. ⛔ Raising ITERS is the wrong \
             lever — the baseline is stable to ±0.0008 across seeds."
        );
        assert!(
            emp.len() >= CELLS_FLOOR,
            "the chain reached only {} of {} cells (floor {CELLS_FLOOR}) — a wrong conditional \
             COLLAPSES the support, which is the failure TV is slowest to show.",
            emp.len(), target.len()
        );
        assert!(
            ratio_rel_err < RATIO_BOUND,
            "top-cell ratio relative error {ratio_rel_err:.4} (bound {RATIO_BOUND})"
        );

        // ★★ CROSS-TIER: the reference's own numbers, to the precision they agreed at.
        assert!((tv_emp - TS_TV).abs() < 0.005, "tv {tv_emp:.4} vs reference {TS_TV:.4}");
        assert!((ea - TS_EMP_A).abs() < 0.01, "π_A {ea:.4} vs reference {TS_EMP_A:.4}");
        assert!((eb - TS_EMP_B).abs() < 0.01, "π_B {eb:.4} vs reference {TS_EMP_B:.4}");
    }
}

// =====================================================================================
// ★★ The BRANCH-LENGTH projection — the half of the lumping in which the branch-length
// movers exist at all.  W5 `_stat_db_mixed_labeled_brlen`'s key.
// =====================================================================================
#[cfg(test)]
mod branch_length_bin_tests {
    use super::*;
    use crate::engine::History;
    use crate::io::parse_tree_and_msa;
    use crate::tree::degree;

    fn load(newick: &str, rows: &[(&str, &str)]) -> (History, FxHashSet<Node>) {
        let alphabet: Vec<String> = "acdefghiklmnpqrstvwy".chars().map(|c| c.to_string()).collect();
        let r: Vec<(String, String)> =
            rows.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let parsed = parse_tree_and_msa(newick, &r, &alphabet, '-').expect("parse");
        let h = History::from_data(&parsed.history);
        let leaf_set: FxHashSet<Node> = crate::tree::get_tree_nodes(&h.tree)
            .into_iter().filter(|&n| degree(n, &h.tree) == 1).collect();
        (h, leaf_set)
    }

    /// The bin boundaries are HALF-OPEN `[lo, hi)` and there are SEVEN bins.
    ///
    /// ⛔ Pinned exactly because an off-by-one at a boundary re-lumps every state silently: the
    /// chain would still run, the flux would still balance, and the cells would be comparing a
    /// different partition of the same chain than the one documented.
    #[test]
    fn the_bins_are_half_open_and_there_are_seven() {
        assert_eq!(branch_length_bin(0.0), 0);
        assert_eq!(branch_length_bin(0.06), 0);
        assert_eq!(branch_length_bin(0.0625), 1, "a length ON an edge belongs to the HIGHER bin");
        assert_eq!(branch_length_bin(0.1), 1);
        assert_eq!(branch_length_bin(0.125), 2);
        assert_eq!(branch_length_bin(0.25), 3);
        assert_eq!(branch_length_bin(0.5), 4);
        assert_eq!(branch_length_bin(1.0), 5);
        assert_eq!(branch_length_bin(2.0), 6);
        assert_eq!(branch_length_bin(1e6), 6, "there is no bin above the last edge");
        // ⚠ 7 distinct bins over the edges, so the key can distinguish that many length scales.
        let seen: std::collections::BTreeSet<usize> =
            [0.01, 0.07, 0.2, 0.3, 0.7, 1.5, 5.0].iter().map(|&x| branch_length_bin(x)).collect();
        assert_eq!(seen.len(), 7, "the edges do not produce seven reachable bins");
    }

    /// **The projection SEES a branch-length change** — which is the entire reason it exists, since
    /// the `(topology, alignment)` key does not.
    ///
    /// ⛔ The paired half is what makes it a real claim: scaling every branch by a factor small
    /// enough to stay inside its bin must leave the key UNCHANGED.  Without that, "the key moved"
    /// would be satisfied by a key that moves on any perturbation whatsoever, which is a
    /// continuous readout rather than a lumping and would give the flux gate no reversible pairs.
    #[test]
    fn the_key_moves_with_a_branch_length_and_only_across_a_bin_edge() {
        let rows = [("A", "acde"), ("B", "acde"), ("C", "acdf"), ("D", "acdg")];
        let (h, leaves) = load("((A:0.3,B:0.3):0.3,(C:0.3,D:0.3):0.3);", &rows);
        let base = branch_length_bin_key(&h, &leaves);
        assert!(!base.is_empty(), "no branches rendered");

        // 0.3 -> 0.31 stays inside bin 3 ([0.25, 0.5)) ⇒ the key must NOT move.
        let mut same = h.clone();
        for v in same.branch_length.values_mut() { *v = 0.31; }
        assert_eq!(branch_length_bin_key(&same, &leaves), base, "the key moved WITHIN a bin");

        // 0.3 -> 0.6 crosses into bin 4 ([0.5, 1.0)) ⇒ it must move.
        let mut moved = h.clone();
        for v in moved.branch_length.values_mut() { *v = 0.6; }
        assert_ne!(branch_length_bin_key(&moved, &leaves), base, "the key is blind to a bin change");
    }

    /// **The branch identity is the BIPARTITION, so the key survives an INTERNAL-node re-mint** —
    /// the property that lets this projection be combined with the topology one instead of
    /// replacing it.
    ///
    /// ⛔ A regraft mints a fresh internal node (`p = max_node + 1`), so a node- or branch-key-keyed
    /// branch identity would make a move that did not change ANY bipartition read as a total state
    /// change, and no reversible pair could ever form.
    ///
    /// ⚠⚠ **THE FIRST VERSION OF THIS TEST WAS VACUOUS, and the perturbation is what showed it.**
    /// It compared two separately-PARSED Newick strings with the cherries swapped — and that proves
    /// nothing twice over.  (a) `parse_newick` numbers by first appearance, so both strings yield
    /// the SAME branch-key SET and a node-keyed rendering coincides by accident: ✔ measured, a
    /// node-keyed perturbation left the test GREEN.  (b) Worse, bipartitions render LEAF IDS, so the
    /// two parses do not even denote the same bipartitions — `{A,B}` is `{0,1}` in one and `{3,4}`
    /// in the other — so the thing being compared was not the invariance that matters.  ⇒ the
    /// histories are now built BY HAND with identical leaf ids and DIFFERENT internal ids, which is
    /// exactly what a regraft produces.
    #[test]
    fn the_branch_identity_survives_an_internal_node_re_mint() {
        // Same four leaves (0..3), same bipartition {0,1}|{2,3}, same lengths — and DELIBERATELY
        // different branch lengths per cherry, so a node-keyed rendering cannot coincide by chance.
        let mk = |p: u32, q: u32| -> History {
            History::from_data(&crate::engine::HistoryData {
                edges: vec![[0, p], [1, p], [2, q], [3, q], [p, q]],
                branch_length: vec![
                    (0, p, 0.3), (1, p, 0.3), (2, q, 1.5), (3, q, 1.5), (p, q, 0.7),
                ],
                seq_len: vec![(0, 1), (1, 1), (2, 1), (3, 1), (p, 1), (q, 1)],
                seqs: vec![(0, vec![0]), (1, vec![0]), (2, vec![0]), (3, vec![0])],
                pairwise: vec![],
            })
        };
        let (a, b) = (mk(4, 5), mk(9, 8));
        let leaves: FxHashSet<Node> = [0u32, 1, 2, 3].into_iter().collect();
        // ⛔ NON-VACUITY: the two histories must genuinely differ in their BRANCH KEYS, or a
        //    node-keyed implementation would pass this by coincidence — which is precisely how the
        //    first version of this test was green against the defect it was written for.
        let bk = |h: &History| -> Vec<u64> { let mut v: Vec<u64> = h.tree.iter().copied().collect(); v.sort_unstable(); v };
        assert_ne!(bk(&a), bk(&b), "the two fixtures share a branch-key set — this cannot discriminate");
        assert_eq!(
            branch_length_bin_key(&a, &leaves), branch_length_bin_key(&b, &leaves),
            "an internal-node re-mint changed the key — the branch identity is not content-derived, \
             so every topology move would read as a total state change"
        );
    }

    /// ⛔ An ABSENT branch length renders `?`, never bin 0.
    ///
    /// Reading a missing branch as length 0 is the exact defect debt row H-10 records in
    /// `split_and_align` (`unwrap_or(&0.0)` turned a missing edge into a NEGATIVE duration and a
    /// non-terminating loop).  Here it would silently put the branch in the smallest bin, so a
    /// malformed history would lump with a legitimately short one.
    #[test]
    fn an_absent_branch_length_is_marked_not_binned_as_zero() {
        let rows = [("A", "acde"), ("B", "acde"), ("C", "acdf"), ("D", "acdg")];
        let (h, leaves) = load("((A:0.3,B:0.3):0.3,(C:0.3,D:0.3):0.3);", &rows);
        let mut broken = h.clone();
        let victim = *broken.branch_length.keys().next().expect("a branch");
        broken.branch_length.remove(&victim);
        let k = branch_length_bin_key(&broken, &leaves);
        assert!(k.contains("@?"), "an absent length did not render as `?`: {k}");
        // ⛔ And it must NOT be indistinguishable from a genuinely tiny branch.
        let mut tiny = h.clone();
        tiny.branch_length.insert(victim, 1e-9);
        assert_ne!(k, branch_length_bin_key(&tiny, &leaves), "absent lumped with bin 0");
    }
}
