//! `History` / `HistoryData` (the engine's resident evolutionary history) + `BuildMSA` + Stockholm rendering.
//!
//! Split out of the former monolithic `engine.rs` (pure code motion).

#[allow(unused_imports)]
use crate::engine::*;

// SMIDE states — match `ts` `SmideStateIndex` / `envelope.rs` `STATE_*`.
pub(crate) const ST_S: u8 = 0;
pub(crate) const ST_M: u8 = 1;
pub(crate) const ST_I: u8 = 2;
pub(crate) const ST_D: u8 = 3;
pub(crate) const ST_E: u8 = 4;

/// Serialized History from the TS loader.  `pairwise` is stored CANONICALLY, the
/// same way `ts` `PairwiseAlignmentMap` stores it: keyed by branch `(lo, hi)` with
/// `pairs[k] = [loPos, hiPos]` sorted by loPos (`history.pairwise.get(lo, hi)
/// .getPairs()` on the TS side, `lo < hi`).  `build_msa` re-orients to ancestor→
/// descendant per branch; `log_indel` consumes the canonical form directly (as TS
/// `computeLogIndel` does, iterating `history.pairwise` with `[m,n]=parseBranch`).
#[derive(Deserialize, Serialize, Clone)]
pub struct HistoryData {
    /// Undirected branch endpoints.
    pub edges: Vec<[Node; 2]>,
    /// `(nodeA, nodeB, branch length)`.
    pub branch_length: Vec<(Node, Node, f64)>,
    /// `(node, sequence length)`.
    pub seq_len: Vec<(Node, usize)>,
    /// `(node, residue SymIndex per position)`.
    pub seqs: Vec<(Node, Vec<u32>)>,
    /// Per branch: `lo`, `hi` (`lo < hi`), canonical `[[loPos, hiPos]]` sorted by loPos.
    pub pairwise: Vec<PairwiseData>,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct PairwiseData {
    pub lo: Node,
    pub hi: Node,
    pub pairs: Vec<[usize; 2]>,
}

#[derive(Clone)]
pub(crate) struct History {
    pub(crate) tree: Tree,
    pub(crate) branch_length: FxHashMap<BranchKey, f64>,
    pub(crate) seq_len: FxHashMap<Node, usize>,
    pub(crate) seqs: FxHashMap<Node, Vec<u32>>,
    pub(crate) pairwise: FxHashMap<BranchKey, Vec<[usize; 2]>>,
}

/// INC-O2 item 10 (history-overlay) B1a: the read surface the carried-CLV attachment-SELECTION path
/// (`build_msa` + `CarriedClvScorer::score_edge`'s column loop) needs from a History.  A concrete
/// `&History` impls it as zero-alloc field reads (`edges` borrows `self.tree`); a `HistoryOverlay`
/// (B1b/B1c) will impl it as a cheap diff over two `Rc<History>` bases — letting `score_edge` read a
/// candidate's hypothetical history WITHOUT the per-candidate O(N·L) deep clone `build_carried_hprime`
/// does today.  Bit-neutral: iteration order of `edges()` is irrelevant (every consumer canonicalises —
/// `canonical_root`=max, `directed_topology`=sort, `build_msa` columns = canonical postorder).
pub(crate) trait HistoryRead {
    /// The undirected branch set.  `Cow` so the `&History` impl is Borrowed (zero-alloc); the overlay
    /// materialises the edge set O(N) (edges only, no per-column L) via Owned.
    fn edges(&self) -> std::borrow::Cow<'_, Tree>;
    /// `seq_len[node]` (0 if absent — matches the live `.get().unwrap_or(&0)`).
    fn seq_len(&self, node: Node) -> usize;
    /// The canonical `[loPos, hiPos]` pairs on branch `bk` (None if the edge carries no alignment).
    fn pairwise(&self, bk: BranchKey) -> Option<&[[usize; 2]]>;
    /// The observed residues at `node` (None for an internal/ancestral node with no pinned sequence).
    fn seq(&self, node: Node) -> Option<&[u32]>;
    /// `branch_length[bk]` (0.0 if absent).  NOT read by `score_edge`; needed by `materialize()` + B2/B3.
    fn branch_length(&self, bk: BranchKey) -> f64;
    /// B2 (weight path): the KEY-SET of `branch_length` — `log_bl_prior` iterates + SORTS these before a
    /// commutative sum, so only the SET matters (order is re-labelled by the sort).  Concrete `History`
    /// returns its actual map keys; an overlay derives them from the single authoritative `edges()`.
    fn branch_length_keys(&self) -> Vec<BranchKey>;
    /// B2 (weight path): the KEY-SET of `pairwise` — `log_indel_history`/`mixfrag_indel_score` iterate +
    /// SORT these (same order-immaterial contract as `branch_length_keys`).
    fn pairwise_keys(&self) -> Vec<BranchKey>;
    /// B2: materialise a concrete owned `History` — the winner-materialize (`into_history`) + the readers
    /// that genuinely need a concrete clone (`trait_log_likelihood`'s rate-scale).  `History =>
    /// self.clone()` (bit-identical to today); an overlay => one `materialize()`.
    fn to_history(&self) -> History;
    /// B2: the OPTION form of `branch_length` (None if the edge is absent) — for the few consumers that
    /// REJECT on a missing edge (e.g. `score_external_hprime`'s `(Some,Some,Some)` guard), which the
    /// 0.0-default `branch_length` would silently mask.  Preserves the faithful-port reject semantics.
    fn branch_length_opt(&self, bk: BranchKey) -> Option<f64>;
}

impl HistoryRead for History {
    #[inline]
    fn edges(&self) -> std::borrow::Cow<'_, Tree> {
        std::borrow::Cow::Borrowed(&self.tree)
    }
    #[inline]
    fn seq_len(&self, node: Node) -> usize {
        *self.seq_len.get(&node).unwrap_or(&0)
    }
    #[inline]
    fn pairwise(&self, bk: BranchKey) -> Option<&[[usize; 2]]> {
        self.pairwise.get(&bk).map(Vec::as_slice)
    }
    #[inline]
    fn seq(&self, node: Node) -> Option<&[u32]> {
        self.seqs.get(&node).map(Vec::as_slice)
    }
    #[inline]
    fn branch_length(&self, bk: BranchKey) -> f64 {
        *self.branch_length.get(&bk).unwrap_or(&0.0)
    }
    #[inline]
    fn branch_length_keys(&self) -> Vec<BranchKey> {
        self.branch_length.keys().copied().collect() // the ACTUAL map keys (not edges()) — bit-neutral
    }
    #[inline]
    fn pairwise_keys(&self) -> Vec<BranchKey> {
        self.pairwise.keys().copied().collect()
    }
    #[inline]
    fn to_history(&self) -> History {
        self.clone()
    }
    #[inline]
    fn branch_length_opt(&self, bk: BranchKey) -> Option<f64> {
        self.branch_length.get(&bk).copied()
    }
}

/// Blanket delegation so a `&History` (or any `&T: HistoryRead`) also impls `HistoryRead` — the several
/// `build_msa(&h, …)` call sites that pass an already-`&History` binding (the old concrete signature
/// auto-deref-coerced `&&History`→`&History`).  Zero-cost (all methods forward).
impl<T: HistoryRead + ?Sized> HistoryRead for &T {
    #[inline]
    fn edges(&self) -> std::borrow::Cow<'_, Tree> {
        (**self).edges()
    }
    #[inline]
    fn seq_len(&self, node: Node) -> usize {
        (**self).seq_len(node)
    }
    #[inline]
    fn pairwise(&self, bk: BranchKey) -> Option<&[[usize; 2]]> {
        (**self).pairwise(bk)
    }
    #[inline]
    fn seq(&self, node: Node) -> Option<&[u32]> {
        (**self).seq(node)
    }
    #[inline]
    fn branch_length(&self, bk: BranchKey) -> f64 {
        (**self).branch_length(bk)
    }
    #[inline]
    fn branch_length_keys(&self) -> Vec<BranchKey> {
        (**self).branch_length_keys()
    }
    #[inline]
    fn pairwise_keys(&self) -> Vec<BranchKey> {
        (**self).pairwise_keys()
    }
    #[inline]
    fn to_history(&self) -> History {
        (**self).to_history()
    }
    #[inline]
    fn branch_length_opt(&self, bk: BranchKey) -> Option<f64> {
        (**self).branch_length_opt(bk)
    }
}

impl History {
    pub(crate) fn from_data(d: &HistoryData) -> Self {
        let mut tree = Tree::default();
        for e in &d.edges {
            tree.insert(make_branch_key(e[0], e[1]));
        }
        let mut branch_length = FxHashMap::default();
        for &(a, b, l) in &d.branch_length {
            branch_length.insert(make_branch_key(a, b), l);
        }
        let mut seq_len = FxHashMap::default();
        for &(n, l) in &d.seq_len {
            seq_len.insert(n, l);
        }
        let mut seqs = FxHashMap::default();
        for (n, s) in &d.seqs {
            seqs.insert(*n, s.clone());
        }
        let mut pairwise = FxHashMap::default();
        for p in &d.pairwise {
            pairwise.insert(make_branch_key(p.lo, p.hi), p.pairs.clone());
        }
        History { tree, branch_length, seq_len, seqs, pairwise }
    }
}

/// N2 (native-CLI output) — port of `ts/history.ts historyToStockholm`: a `HistoryData` → Stockholm
/// string.  `names[i]` is node i's name (an empty string / out-of-range index ⇒ the `Node{i}` default,
/// matching TS's `nodeNameArray`); `extra_gf` are output-only `#=GF <key> <value>` lines (empty ⇒
/// byte-identical base output).  Single-char-alphabet base case (gap `-`, wild `*`); the `#=GS`/`#=GC`/
/// `#=GR` annotation markup + multi-char-token (codon) column widths are later increments.
///
/// Byte-identity with TS holds because the row order is CANONICAL ascending node-id (TS `GetTreeNodes`,
/// the #38 fix), the `#=GF NH` Newick uses the canonical ascending child order (`tree_to_newick` /
/// `directed_topology`, the #12 fix), and `build_msa` reproduces TS `BuildMSA`'s column order.
pub fn history_to_stockholm(
    d: &HistoryData,
    alphabet: &[String],
    names: &[String],
    gap: char,
    wild: char,
    extra_gf: &[(String, String)],
) -> String {
    let h = History::from_data(d);
    let mut all_nodes: Vec<Node> = get_tree_nodes(&h.tree).into_iter().collect();
    all_nodes.sort_unstable(); // GetTreeNodes = ascending-id (#38)
    let name_of = |id: Node| -> String {
        match names.get(id as usize) {
            Some(s) if !s.is_empty() => s.clone(),
            _ => format!("Node{id}"),
        }
    };
    // Multi-char-token (codon) alphabets write whole-token columns, so a gap / wildcard column must span
    // the SAME width as a residue token (a 3-char codon → `---` / `***`), matching TS historyToStockholm's
    // `gapCol = gapChar.repeat(tokenWidth)` (history.ts:618-620).  tw=1 ⇒ `-`/`*` (byte-identical legacy).
    let tw = alphabet.iter().map(|t| t.chars().count()).max().unwrap_or(1).max(1);
    let gap_col = gap.to_string().repeat(tw);
    let wild_col = wild.to_string().repeat(tw);
    let mut lines: Vec<String> = Vec::new();
    lines.push("# STOCKHOLM 1.0".to_string());
    if let Some(&root) = all_nodes.last() {
        // names indexed by id for the Newick (Node{i} default filled for every id up to the root).
        let names_full: Vec<String> = (0..=root).map(name_of).collect();
        lines.push(format!(
            "#=GF NH {}",
            crate::io::newick::tree_to_newick(&h.tree, &h.branch_length, &names_full, root)
        ));
        for (k, v) in extra_gf {
            lines.push(format!("#=GF {k} {v}"));
        }
        let dir = directed_topology(&h.tree, root);
        let post = crate::tree::postorder_from_dir(&dir, root);
        let msa = build_msa(&h, root, &dir, &post);
        let mut rows: FxHashMap<Node, String> = FxHashMap::default();
        for &n in &all_nodes {
            rows.insert(n, String::new());
        }
        for col in &msa {
            let mut present: FxHashMap<Node, usize> = FxHashMap::default();
            for &(node, pos) in col {
                present.insert(node, pos);
            }
            for &node in &all_nodes {
                let cell: String = match present.get(&node) {
                    None => gap_col.clone(), // absent in this column (width-matched to the token width)
                    Some(&pos) => match h.seqs.get(&node) {
                        // present + observed residue (node in seqs, pos within its sequence)
                        Some(seq) if pos < seq.len() => alphabet
                            .get(seq[pos] as usize)
                            .cloned()
                            .unwrap_or_else(|| wild_col.clone()),
                        // present but no observed residue (ancestral/internal) → wildcard (width-matched)
                        _ => wild_col.clone(),
                    },
                };
                rows.get_mut(&node).unwrap().push_str(&cell);
            }
        }
        for &node in &all_nodes {
            lines.push(format!("{} {}", name_of(node), rows.get(&node).unwrap()));
        }
    }
    lines.push("//".to_string());
    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Port of `ts/smide.ts` `MostProbableStatePath` — a pairwise alignment (pairs of
/// `[ancPos, descPos]`, sorted by ancPos) → the descendant's SMIDE state path.
pub(crate) fn most_probable_state_path(pairs: &[[usize; 2]], len_x: usize, len_y: usize) -> Vec<u8> {
    let mut path = Vec::with_capacity(len_x + len_y + 2);
    path.push(ST_S);
    let (mut x, mut y) = (0usize, 0usize);
    for p in pairs {
        let (i, j) = (p[0], p[1]);
        while y < j {
            path.push(ST_I);
            y += 1;
        }
        while x < i {
            path.push(ST_D);
            x += 1;
        }
        path.push(ST_M);
        x += 1;
        y += 1;
    }
    while y < len_y {
        path.push(ST_I);
        y += 1;
    }
    while x < len_x {
        path.push(ST_D);
        x += 1;
    }
    path.push(ST_E);
    path
}

/// Port of `ts/history.ts` `BuildMSA`.  Returns per-column `(node, seqPos)` lists.
/// The column ORDER can differ from TS (canonical child order), but the column
/// SET is homology-determined, so the per-column-summed likelihood is invariant.
/// Public BuildMSA entry for the consensus-alignment subcommand (port of `ts/history.ts BuildMSA`
/// as the CLI uses it): a `HistoryData` → the list of MSA columns, each a `Vec<(Node, residue-pos)>`
/// in canonical (`canonical_root` = max node id → `directed_topology` → `postorder`) column order —
/// the SAME root/child-order machinery every engine peel + the N2 Stockholm writer use (the #12 fix),
/// so the columns match TS `BuildMSA(history)` exactly.  Used by `consensus_alignment` to turn each
/// posterior-trace record into the column set the column-DAG MEA decoder consumes.
pub fn build_msa_columns(data: &HistoryData) -> Vec<Vec<(Node, usize)>> {
    let h = History::from_data(data);
    if h.tree.is_empty() {
        return vec![];
    }
    let root = canonical_root(&h.tree);
    let dir = directed_topology(&h.tree, root);
    let post = crate::tree::postorder_from_dir(&dir, root);
    build_msa(&h, root, &dir, &post)
}

pub(crate) fn build_msa<H: HistoryRead + ?Sized>(h: &H, root: Node, dir: &Directed, post: &[Node]) -> Vec<Vec<(Node, usize)>> {
    // INC-O2 item 10 (B1a): read the topology through `HistoryRead::edges` — Borrowed (zero-alloc) for a
    // concrete `&History`, Owned (O(N) edge-set build) for a `HistoryOverlay`.  Bound ONCE (one Cow per call).
    let tree = h.edges();
    if tree.is_empty() {
        return vec![];
    }
    // INC-O2 item 13: node-keyed working state is Vec-by-node-id (node ids are bounded by `max+1`,
    // the same dense indexing the Felsenstein peels already use), NOT FxHashMap — removes hashing
    // from the inner column loop of every whole-tree peel.  Bit-neutral: same algorithm + output order.
    let n_nodes = (get_tree_nodes(&tree).into_iter().max().unwrap() as usize) + 1;
    let mut state_path: Vec<Vec<u8>> = vec![Vec::new(); n_nodes];
    let root_len = h.seq_len(root);
    let mut rp = Vec::with_capacity(root_len + 2);
    rp.push(ST_S);
    for _ in 0..root_len {
        rp.push(ST_I);
    }
    rp.push(ST_E);
    state_path[root as usize] = rp;
    for &bk in tree.iter() {
        let (lo, hi) = parse_branch(bk); // lo < hi (canonical pairwise orientation x=lo, y=hi)
        let m = anc(lo, hi, dir);
        let n = desc(lo, hi, dir);
        let canon: &[[usize; 2]] = h.pairwise(bk).unwrap_or(&[]);
        // Orient canonical (x=lo, y=hi) → (ancPos, descPos) for MostProbableStatePath.
        let oriented: Vec<[usize; 2]> = if m == lo {
            canon.to_vec()
        } else {
            // ancestor is `hi`: transpose (swap) then re-sort by the new x (= hiPos),
            // mirroring ts PairwiseAlignment.transpose() + the constructor's sort-by-x.
            let mut t: Vec<[usize; 2]> = canon.iter().map(|p| [p[1], p[0]]).collect();
            t.sort_unstable_by_key(|p| p[0]);
            t
        };
        let lx = h.seq_len(m);
        let ly = h.seq_len(n);
        state_path[n as usize] = most_probable_state_path(&oriented, lx, ly);
    }

    let mut jc: Vec<usize> = vec![0; n_nodes];
    let mut kc: Vec<usize> = vec![0; n_nodes];
    let mut msa: Vec<Vec<(Node, usize)>> = Vec::new();
    loop {
        let rk = kc[root as usize];
        if state_path[root as usize][rk] == ST_E {
            break;
        }
        // First postorder node whose NEXT state is an insertion (bounds-guarded:
        // an out-of-range index is TS `undefined !== I` ⇒ skip).
        let mut m = root;
        for &n in post {
            let kn = kc[n as usize];
            let sp = &state_path[n as usize];
            if kn + 1 < sp.len() && sp[kn + 1] == ST_I {
                m = n;
                break;
            }
        }
        let mut column: Vec<(Node, usize)> = Vec::new();
        let mut unexpanded = vec![m];
        while let Some(cur) = unexpanded.pop() {
            let knew = kc[cur as usize] + 1;
            kc[cur as usize] = knew;
            let state = state_path[cur as usize][knew];
            if state == ST_M || state == ST_I {
                let jj = jc[cur as usize];
                column.push((cur, jj));
                jc[cur as usize] = jj + 1;
            }
            if state != ST_D {
                if let Some(kids) = dir.children.get(&cur) {
                    for &c in kids {
                        unexpanded.push(c);
                    }
                }
            }
        }
        if !column.is_empty() {
            msa.push(column);
        }
    }
    msa
}
