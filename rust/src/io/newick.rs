//! Newick tree parsing — the first increment of the native I/O layer (rust-port §I5 / task #71).
//!
//! A FAITHFUL port of `ts/tree.ts parseNewick`: a single-pass stack scanner that assigns node ids in
//! first-APPEARANCE order (leaves left-to-right, internal nodes when their `)` closes), names unnamed
//! internal nodes `*1`, `*2`, … in closing order, and reads `:length` with JS-`parseFloat` semantics for
//! well-formed tokens.  Produces the same `(Tree, branch-lengths, node-names-by-id)` triple the TS parser
//! does; the parse-parity gate compares the decoded `(lo,hi)` branches + per-branch lengths + the
//! name-by-id array (the u64 BranchKey packing differs from TS's JS-number packing but decodes identically).
//!
//! DEFERRED-BY-NAME: JS `parseFloat`'s leniency on MALFORMED length tokens (it truncates at the first
//! invalid char, e.g. `"1.5x"` → `1.5`) — this port parses the whole token as `f64` (well-formed Newick
//! is bit-identical; malformed-length tolerance is a separate increment).

use crate::tree::{make_branch_key, BranchKey, Node, Tree};
use rustc_hash::FxHashMap;

/// The parsed Newick: the branch set, per-branch lengths (absent ⇒ no `:length` given), and the
/// node name indexed by node id (first-appearance order), mirroring TS `parseNewick`'s return.
pub struct ParsedNewick {
    pub tree: Tree,
    pub branch_lengths: FxHashMap<BranchKey, f64>,
    pub node_names: Vec<String>,
    /// The branch keys in TS `parseNewick` tree-Set INSERTION order — i.e. NODE-ID order (`for node of
    /// nodes: tree.add(makeBranchKey(node.id, node.parent))`).  TS `tree` is a JS `Set` that PRESERVES this
    /// order, but Rust `tree` is an order-less `FxHashSet`; any consumer whose result depends on the tree's
    /// iteration order (notably the SimulateHistory BFS, which draws rng per-branch in visit order — the
    /// #12-class ledger-reproducibility seam) MUST iterate THIS vector, not `tree`, to stay bit-identical to
    /// TS.  Order-insensitive consumers (the likelihood peel, canonicalised serialization) ignore it.
    pub ordered_edges: Vec<BranchKey>,
}

/// Port of `ts/io/newick-meta.ts stripNewickMetadata` (= `stripAndIndexMetadata(s).plain`): strip every
/// `[...]` bracket comment (BEAST/FigTree `[&key=value,...]` metadata AND plain comments), returning a
/// plain-Newick string that [`parse_newick`] tokenises correctly.  `parse_newick`'s tokeniser treats `[` as
/// an ordinary name character, so a `#=GF NH` tree carrying `[&kind=…]` leaf comments would otherwise parse
/// the bracket INTO the leaf name (`a[&kind=Asia]`).  Brackets nest (depth-counted, matching
/// `parseBracketComment`); an unterminated bracket is an error.  A bracket-free Newick is returned
/// byte-for-byte unchanged (DB-neutral no-op on the common case).  The native `parse_stockholm_min` calls
/// this exactly where TS `parseStockholm` does — after extracting the `#=GF NH` line (`ts/history.ts:535`).
pub fn strip_newick_metadata(s: &str) -> Result<String, String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '[' {
            // Consume the (possibly nested) bracket comment: depth 1 at the opening `[`, `[` increments,
            // `]` decrements; advance past the matching `]`.  Mirrors `parseBracketComment`'s scan.
            let mut depth = 1i32;
            let mut end = i + 1;
            while end < chars.len() && depth > 0 {
                if chars[end] == '[' {
                    depth += 1;
                } else if chars[end] == ']' {
                    depth -= 1;
                }
                if depth > 0 {
                    end += 1;
                }
            }
            if end >= chars.len() {
                return Err("strip_newick_metadata: unterminated bracket comment".into());
            }
            i = end + 1; // past the closing `]`
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    Ok(out)
}

/// Port of `ts/tree.ts parseNewick`.
pub fn parse_newick(newick: &str) -> ParsedNewick {
    let chars: Vec<char> = newick.chars().collect();
    let mut pos = 0usize;
    let mut node_id: Node = 0;
    let mut name_to_id: FxHashMap<String, Node> = FxHashMap::default();
    let mut id_to_name: Vec<String> = Vec::new();
    let mut unnamed_internal = 0u32;

    // NodeInfo per id: (parent, length-to-parent).  `None` parent ⇒ unset/root.
    #[derive(Clone)]
    struct NodeInfo {
        id: Node,
        parent: Option<Node>,
        length: Option<f64>,
        set: bool,
    }
    let mut nodes: Vec<NodeInfo> = Vec::new();
    let ensure = |nodes: &mut Vec<NodeInfo>, id: Node| {
        let idx = id as usize;
        if idx >= nodes.len() {
            nodes.resize(
                idx + 1,
                NodeInfo { id: 0, parent: None, length: None, set: false },
            );
        }
    };

    // Stack entry mirrors TS { id, length }; id == -1 is the group-open marker.
    #[derive(Clone)]
    struct StackEntry {
        id: i64,
        length: Option<f64>,
    }
    let mut stack: Vec<StackEntry> = Vec::new();

    // Tokenizer — port of the inner `nextToken()`.  Returns the token string (single delimiter char or a
    // name run), or None at end-of-input.  Whitespace is skipped between tokens (matches JS `/[\s]/`).
    fn is_ws(c: char) -> bool {
        // JS `\s`: space, tab, \n, \r, \f, \v, plus Unicode spaces +   etc.  Newick inputs use the
        // ASCII set; match `char::is_whitespace()` which covers the ASCII cases identically.
        c.is_whitespace()
    }
    fn is_delim(c: char) -> bool {
        matches!(c, '(' | ')' | ',' | ':' | ';')
    }
    fn next_token(chars: &[char], pos: &mut usize) -> Option<String> {
        while *pos < chars.len() && is_ws(chars[*pos]) {
            *pos += 1;
        }
        if *pos >= chars.len() {
            return None;
        }
        let c = chars[*pos];
        if is_delim(c) {
            *pos += 1;
            return Some(c.to_string());
        }
        let mut s = String::new();
        while *pos < chars.len() && !is_ws(chars[*pos]) && !is_delim(chars[*pos]) {
            s.push(chars[*pos]);
            *pos += 1;
        }
        Some(s)
    }

    let mut get_node_id =
        |name: &str, name_to_id: &mut FxHashMap<String, Node>, id_to_name: &mut Vec<String>, node_id: &mut Node| -> Node {
            if let Some(&id) = name_to_id.get(name) {
                return id;
            }
            let id = *node_id;
            *node_id += 1;
            name_to_id.insert(name.to_string(), id);
            if (id as usize) >= id_to_name.len() {
                id_to_name.resize(id as usize + 1, String::new());
            }
            id_to_name[id as usize] = name.to_string();
            id
        };

    // JS parseFloat on a well-formed numeric token == f64 parse (round-to-nearest of the same decimal).
    let parse_len = |s: &str| -> Option<f64> { if s.is_empty() { None } else { s.parse::<f64>().ok() } };

    while let Some(token) = next_token(&chars, &mut pos) {
        if token == "(" {
            stack.push(StackEntry { id: -1, length: None });
        } else if token == "," {
            continue;
        } else if token == ")" {
            let mut name: Option<String> = None;
            let mut length: Option<f64> = None;
            let mut peek = next_token(&chars, &mut pos);
            if let Some(ref p) = peek {
                if p != ":" && p != "," && p != ")" && p != ";" {
                    name = Some(p.clone());
                    peek = next_token(&chars, &mut pos);
                }
            }
            match peek {
                Some(ref p) if p == ":" => {
                    let len_str = next_token(&chars, &mut pos);
                    length = len_str.as_deref().and_then(parse_len);
                }
                Some(ref p) => {
                    pos -= p.chars().count();
                }
                None => {}
            }
            let name = name.unwrap_or_else(|| {
                unnamed_internal += 1;
                format!("*{}", unnamed_internal)
            });
            let id = get_node_id(&name, &mut name_to_id, &mut id_to_name, &mut node_id);
            // Pop children until the group-open marker.
            let mut children: Vec<StackEntry> = Vec::new();
            while let Some(top) = stack.last() {
                if top.id == -1 {
                    break;
                }
                children.push(stack.pop().unwrap());
            }
            stack.pop(); // the -1 marker
            ensure(&mut nodes, id);
            nodes[id as usize] = NodeInfo { id, parent: None, length, set: true };
            for child in &children {
                let cid = child.id as Node;
                ensure(&mut nodes, cid);
                if nodes[cid as usize].set {
                    nodes[cid as usize].parent = Some(id);
                    nodes[cid as usize].length = child.length;
                }
            }
            stack.push(StackEntry { id: id as i64, length });
        } else if token == ":" {
            continue;
        } else if token == ";" {
            continue;
        } else {
            // leaf name, maybe followed by :length
            let mut length: Option<f64> = None;
            let peek = next_token(&chars, &mut pos);
            match peek {
                Some(ref p) if p == ":" => {
                    let len_str = next_token(&chars, &mut pos);
                    length = len_str.as_deref().and_then(parse_len);
                }
                Some(ref p) => {
                    pos -= p.chars().count();
                }
                None => {}
            }
            let id = get_node_id(&token, &mut name_to_id, &mut id_to_name, &mut node_id);
            ensure(&mut nodes, id);
            nodes[id as usize] = NodeInfo { id, parent: None, length, set: true };
            stack.push(StackEntry { id: id as i64, length });
        }
    }

    // The root is the only node left on the stack: clear its parent/length (TS resets both).
    if stack.len() == 1 {
        let rid = stack[0].id as Node;
        ensure(&mut nodes, rid);
        if nodes[rid as usize].set {
            nodes[rid as usize].parent = None;
            nodes[rid as usize].length = None;
        }
    }

    let mut tree: Tree = Tree::default();
    let mut branch_lengths: FxHashMap<BranchKey, f64> = FxHashMap::default();
    let mut ordered_edges: Vec<BranchKey> = Vec::new();
    for node in &nodes {
        if node.set {
            if let Some(parent) = node.parent {
                let key = make_branch_key(node.id, parent);
                tree.insert(key);
                ordered_edges.push(key); // node-id order == TS tree-Set insertion order
                if let Some(len) = node.length {
                    branch_lengths.insert(key, len);
                }
            }
        }
    }
    ParsedNewick { tree, branch_lengths, node_names: id_to_name, ordered_edges }
}

/// JS `Number.prototype.toString` for a branch length, restricted to the fixed-notation range that real
/// branch lengths inhabit.  In `[1e-6, 1e21)` (and 0 / integer-valued f64) JS uses the shortest decimal
/// that round-trips — which is exactly Rust's `{}` Display (both minimal-round-trip, fixed notation).
///
/// DEFERRED-BY-NAME: the exponential-notation regime (`|x| < 1e-6` or `|x| >= 1e21`), where JS switches to
/// `"1e-7"`/`"1e+21"` while Rust's `{}` stays decimal — evolutionary branch lengths never reach it.
pub fn js_number_to_string(x: f64) -> String {
    format!("{}", x)
}

/// Port of `ts/tree.ts treeToNewick`: DFS from `root`, `(child1,child2,…)name:length` with children in
/// canonical (ascending) order (= TS `getDirectedTopology`), `:length` emitted only when the branch has a
/// stored length, and the root carrying its name but no `:length`.
pub fn tree_to_newick(
    tree: &Tree,
    branch_lengths: &FxHashMap<BranchKey, f64>,
    node_names: &[String],
    root: Node,
) -> String {
    let dir = crate::tree::directed_topology(tree, root);
    fn dfs(
        node: Node,
        dir: &crate::tree::Directed,
        branch_lengths: &FxHashMap<BranchKey, f64>,
        node_names: &[String],
    ) -> String {
        let mut result = String::new();
        if let Some(kids) = dir.children.get(&node) {
            if !kids.is_empty() {
                let parts: Vec<String> = kids
                    .iter()
                    .map(|&c| dfs(c, dir, branch_lengths, node_names))
                    .collect();
                result.push('(');
                result.push_str(&parts.join(","));
                result.push(')');
            }
        }
        result.push_str(node_names.get(node as usize).map(|s| s.as_str()).unwrap_or(""));
        if let Some(&parent) = dir.parent.get(&node) {
            if let Some(&len) = branch_lengths.get(&make_branch_key(node, parent)) {
                result.push(':');
                result.push_str(&js_number_to_string(len));
            }
        }
        result
    }
    let mut s = dfs(root, &dir, branch_lengths, node_names);
    s.push(';');
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::parse_branch;

    // Decode branches into a sorted (lo,hi) vec for stable comparison.
    fn branches_sorted(p: &ParsedNewick) -> Vec<(Node, Node)> {
        let mut v: Vec<(Node, Node)> = p.tree.iter().map(|&b| parse_branch(b)).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn simple_balanced_tree_with_names_and_lengths() {
        let nwk = "(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;";
        let p = parse_newick(nwk);
        // 11 nodes (A,B,C,D,E,F leaves + P,U,Q,V internal + R root) ⇒ 10 branches (root has no parent).
        assert_eq!(p.node_names.len(), 11);
        assert_eq!(p.tree.len(), 10);
        // first-appearance id order: A,B,P,C,U,D,E,Q,F,V,R
        assert_eq!(p.node_names[0], "A");
        assert_eq!(p.node_names[1], "B");
        assert_eq!(p.node_names[2], "P");
        assert_eq!(p.node_names[10], "R");
        // A's branch length
        let a = 0u32;
        let pnode = 2u32;
        let key = make_branch_key(a, pnode);
        assert_eq!(p.branch_lengths.get(&key), Some(&0.6));
        let _ = branches_sorted(&p);
    }

    #[test]
    fn unnamed_internal_nodes_get_star_names() {
        let nwk = "((A:1,B:1):1,C:1);";
        let p = parse_newick(nwk);
        // names: A, B, *1 (inner), C, *2 (root)
        assert_eq!(p.node_names[0], "A");
        assert_eq!(p.node_names[1], "B");
        assert_eq!(p.node_names[2], "*1");
        assert_eq!(p.node_names[3], "C");
        assert_eq!(p.node_names[4], "*2");
        assert_eq!(p.tree.len(), 4);
    }

    #[test]
    fn strip_newick_metadata_removes_brackets_and_is_noop_on_clean() {
        // Bracket-free ⇒ byte-identical (the common case).
        let clean = "(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;";
        assert_eq!(strip_newick_metadata(clean).unwrap(), clean);
        // BEAST/FigTree `[&…]` leaf + branch comments stripped ⇒ the plain tree.
        assert_eq!(
            strip_newick_metadata("((A[&kind=Asia]:0.1,B[&kind=Europe]:0.2)P:0.3,C:0.4)R;").unwrap(),
            "((A:0.1,B:0.2)P:0.3,C:0.4)R;"
        );
        // Nested brackets + a comment after a :length.
        assert_eq!(
            strip_newick_metadata("((A:0.1[&rate=1.2[nested]],B:0.2)P,C:0.4)R;").unwrap(),
            "((A:0.1,B:0.2)P,C:0.4)R;"
        );
        // Without stripping, parse_newick folds the bracket INTO the leaf name — the bug this fixes.
        let p_raw = parse_newick("((A[&kind=x]:0.1,B:0.2)P,C:0.3)R;");
        assert_eq!(p_raw.node_names[0], "A[&kind=x]"); // tokeniser treats `[` as a name char
        let p_stripped = parse_newick(&strip_newick_metadata("((A[&kind=x]:0.1,B:0.2)P,C:0.3)R;").unwrap());
        assert_eq!(p_stripped.node_names[0], "A"); // clean after strip
        // Unterminated bracket errors.
        assert!(strip_newick_metadata("(A[&kind=x:0.1,B:0.2)R;").is_err());
    }
}

/// ★★ **W2-5 — the `ordered_edges` NORMATIVE CONTRACT.**
///
/// `ordered_edges` is the one piece of `parse_newick`'s output whose correctness has, until now, been
/// defined ONLY by agreement with TypeScript: `native-cli-ordered-edges.test.ts` compares it against
/// `[...parseNewick(nwk).tree]`, the iteration order of a JavaScript `Set`. That oracle dies with the TS
/// kernel, and the order is LOAD-BEARING — `SimulateHistory`'s BFS draws rng per branch in visit order, so
/// a different order is a different random stream and a different simulated history.
///
/// ## ⛔ PLAN CORRECTION: it is NOT "a language artifact, not an algorithm"
/// `doc/plans/rust-endgame.md` W2-5 describes the oracle as *"a **JavaScript `Set` insertion order** — a
/// language artifact, not an algorithm"*, and concludes *"after TS deletion there is nothing to compare
/// against"*. ✔ **MEASURED, both halves are wrong.** `ts/tree.ts parseNewick` ends with
///
/// ```text
/// for (const node of nodes) {
///     if (node && node.parent !== null) tree.add(makeBranchKey(node.id, node.parent));
/// ```
///
/// — a loop over an ARRAY INDEXED BY NODE ID. The `Set` merely preserves the order of a loop that is
/// already sorted. So the contract is a derivable rule, and after TS deletion there IS something to
/// compare against: the rule itself.
///
/// ## The contract, in two halves
/// **(1) THE EDGE LIST is fully determined by the numbering.** Every non-root node appears exactly once, in
/// ASCENDING ID order, paired with its parent. Because an internal node is assigned its id at its CLOSING
/// paren — after every one of its children — a parent's id always exceeds its children's, so
/// `make_branch_key(child, parent)` packs `(lo, hi) = (child, parent)` and **the i-th entry's child
/// endpoint IS `i`**. The root is the highest id and is absent. ⇒ `ordered_edges` carries NO information
/// beyond the parent map; all the ordering content lives in half (2).
///
/// **(2) THE NUMBERING is first-appearance order in the token stream** — a leaf when its name token is
/// read, an internal node at its `)`. That half is NOT derivable from the tree shape, so it is FROZEN
/// below as `node_names` per fixture, transcribed from the TS oracle WHILE TS STILL EXISTED (2026-11-27).
///
/// ⚠ **Freezing only the edge lists would have been nearly vacuous**, since half (1) makes them a function
/// of the numbering; `node_names` is the half that actually pins anything.
///
/// ## ⛔ ONE FIXTURE DELIBERATELY VIOLATES HALF (1), AND IT IS A REFERENCE DEFECT
/// `((A,B)X,(C,D)X)R;` — two internal nodes sharing a name — yields **6** node names, not 7, because
/// `getNodeId` is keyed on the NAME and returns the same id for both. The two clades silently MERGE: all
/// four leaves end up hanging off one node, and the parse succeeds. ⇒ `child == i` fails for it, which is
/// why the structural assertion below is scoped to `well_formed` fixtures.
///
/// ✔ **The native reproduces it exactly** (measured over all 11 fixtures via `engine_newick_ordered_edges`),
/// so this is a FAITHFUL port of a reference defect, not a divergence — and it is pinned here rather than
/// fixed, because changing it would change what every duplicate-named Newick in the wild parses to. ⛔ Do
/// not "fix" it under the impression it is a Rust bug.
///
/// ★ **TRACKED AS GitHub issue #67**, which carries the suggested fix (refuse the duplicate at parse time,
/// or disambiguate internal names the way unnamed ones already are) and the warning that either choice is
/// a TWO-TIER behaviour change needing a back-compat decision.  ⚠ When it IS taken, the `well_formed:
/// false` fixture below must be re-baselined in the SAME change — a frozen contract that still asserts the
/// old behaviour would make the fix look like a regression.
#[cfg(test)]
mod ordered_edges_contract {
    use super::*;
    use crate::tree::parse_branch;

    /// One frozen case: the Newick, the FROZEN numbering, and the FROZEN edge list.
    struct Case {
        label: &'static str,
        newick: &'static str,
        /// `node_names` in id order — the half the rule does not determine.
        names: &'static [&'static str],
        /// `(child, parent)` pairs in `ordered_edges` order.
        edges: &'static [(u32, u32)],
        /// False only for the duplicate-internal-name fixture, whose id reuse merges two clades.
        well_formed: bool,
    }

    /// ✔ Transcribed from the TS oracle on 2026-11-27 — `[...parseNewick(nwk).tree].map(parseBranch)` and
    /// `parseNewick(nwk).nodeNames` — and verified native == TS for all eleven on the same run.
    const CASES: &[Case] = &[
        Case { label: "balanced-4", newick: "((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;",
            names: &["A","B","P","C","D","Q","R"],
            edges: &[(0,2),(1,2),(2,6),(3,5),(4,5),(5,6)], well_formed: true },
        Case { label: "caterpillar-5", newick: "(A:0.1,(B:0.2,(C:0.3,(D:0.4,E:0.5)U:0.1)V:0.1)W:0.1)R;",
            names: &["A","B","C","D","E","U","V","W","R"],
            edges: &[(0,8),(1,7),(2,6),(3,5),(4,5),(5,6),(6,7),(7,8)], well_formed: true },
        Case { label: "unbalanced-6", newick: "(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;",
            names: &["A","B","P","C","U","D","E","Q","F","V","R"],
            edges: &[(0,2),(1,2),(2,4),(3,4),(4,10),(5,7),(6,7),(7,9),(8,9),(9,10)], well_formed: true },
        // ★ Unnamed internals get `*1`, `*2`, … in CLOSING-PAREN order — the numbering rule made visible.
        Case { label: "unnamed-internals", newick: "((A:1,B:1):1,(C:1,D:1):1);",
            names: &["A","B","*1","C","D","*2","*3"],
            edges: &[(0,2),(1,2),(2,6),(3,5),(4,5),(5,6)], well_formed: true },
        Case { label: "polytomy-root", newick: "(A,B,C);",
            names: &["A","B","C","*1"], edges: &[(0,3),(1,3),(2,3)], well_formed: true },
        Case { label: "trifurcating-root", newick: "((A,B),C,(D,E));",
            names: &["A","B","*1","C","D","E","*2","*3"],
            edges: &[(0,2),(1,2),(2,7),(3,7),(4,6),(5,6),(6,7)], well_formed: true },
        Case { label: "cherry", newick: "(A:1,B:1);",
            names: &["A","B","*1"], edges: &[(0,2),(1,2)], well_formed: true },
        Case { label: "ladder-5", newick: "((((A,B),C),D),E);",
            names: &["A","B","*1","C","*2","D","*3","E","*4"],
            edges: &[(0,2),(1,2),(2,4),(3,4),(4,6),(5,6),(6,8),(7,8)], well_formed: true },
        Case { label: "no-lengths", newick: "((A,B)X,(C,D)Y)R;",
            names: &["A","B","X","C","D","Y","R"],
            edges: &[(0,2),(1,2),(2,6),(3,5),(4,5),(5,6)], well_formed: true },
        // ⛔ The reference defect: both `X` internals collapse onto one id, merging two clades.
        Case { label: "duplicate-internal-name", newick: "((A,B)X,(C,D)X)R;",
            names: &["A","B","X","C","D","R"],
            edges: &[(0,2),(1,2),(2,5),(2,3),(2,4)], well_formed: false },
        // Names that look numeric must still be treated as NAMES, not indices.
        Case { label: "numeric-looking-names", newick: "((1,2)3,(4,5)6)7;",
            names: &["1","2","3","4","5","6","7"],
            edges: &[(0,2),(1,2),(2,6),(3,5),(4,5),(5,6)], well_formed: true },
    ];

    fn decoded(newick: &str) -> Vec<(u32, u32)> {
        parse_newick(newick).ordered_edges.iter().map(|&bk| parse_branch(bk)).collect()
    }

    /// The frozen answer: the exact numbering and the exact edge order, per fixture.
    #[test]
    fn ordered_edges_matches_the_frozen_contract() {
        for c in CASES {
            let p = parse_newick(c.newick);
            assert_eq!(p.node_names, c.names, "{}: NUMBERING drifted (first-appearance order)", c.label);
            assert_eq!(decoded(c.newick), c.edges, "{}: ordered_edges drifted", c.label);
        }
        // Non-vacuity: the table must keep covering more than one shape, and must keep the defect case —
        // a contract that quietly shrank to the easy fixtures would pass while pinning much less.
        assert!(CASES.len() >= 11, "the contract table shrank to {} cases", CASES.len());
        assert!(CASES.iter().any(|c| !c.well_formed), "the duplicate-name reference defect must stay pinned");
    }

    /// ★ The RULE, asserted structurally — this is what survives TS deletion, because it holds for EVERY
    /// well-formed Newick and not merely for the frozen eleven.
    #[test]
    fn the_i_th_edge_s_child_is_node_i_and_parents_outrank_children() {
        for c in CASES.iter().filter(|c| c.well_formed) {
            let p = parse_newick(c.newick);
            let edges = decoded(c.newick);
            assert_eq!(edges.len(), p.node_names.len() - 1, "{}: every non-root node contributes one edge", c.label);
            for (i, &(child, parent)) in edges.iter().enumerate() {
                assert_eq!(child as usize, i, "{}: entry {i} must be node {i}'s edge", c.label);
                assert!(parent > child, "{}: a parent id must exceed its child's (entry {i})", c.label);
            }
            // The root is the highest id and contributes no edge.
            let root = (p.node_names.len() - 1) as u32;
            assert!(edges.iter().all(|&(c2, _)| c2 != root), "{}: the root must not appear as a child", c.label);
        }
    }

    /// ⛔ The numbering rule itself: a node's id exceeds every id inside its subtree, because an internal
    /// node is numbered at its CLOSING paren.  This is what makes half (1) a theorem rather than a
    /// coincidence, so it is asserted separately — if numbering ever moved to opening-paren order, half (1)
    /// would break and this test says WHY.
    #[test]
    fn an_internal_node_is_numbered_after_every_node_in_its_subtree() {
        for c in CASES.iter().filter(|c| c.well_formed) {
            let edges = decoded(c.newick);
            // Walk child -> parent; every ancestor must outrank every descendant.
            let mut parent_of = std::collections::BTreeMap::new();
            for &(child, parent) in &edges { parent_of.insert(child, parent); }
            for (&child, &parent) in &parent_of {
                let mut cur = parent;
                let mut hops = 0;
                while let Some(&next) = parent_of.get(&cur) {
                    assert!(next > cur, "{}: ancestor {next} must outrank {cur}", c.label);
                    cur = next;
                    hops += 1;
                    assert!(hops < 64, "{}: parent chain did not terminate", c.label);
                }
                assert!(parent > child, "{}: {parent} must outrank {child}", c.label);
            }
        }
    }
}
