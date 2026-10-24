//! I5 I/O — parse a Newick tree + aligned sequence rows into the engine's [`HistoryData`]
//! (port of `ts/history.ts parseTreeAndMSA` + `ts/msa.ts parseMSA`/`GetPair`/`MSALengths`).
//!
//! This is the Phase-0 foundation of the native `evolmoves` binary: the native path reads an
//! alignment+tree and assembles the SAME `HistoryData` the TS CLI feeds `engine_move_chain`.  The
//! engine deserializes `HistoryData` into order-independent maps and canonicalizes (sorted
//! BranchKeys / canonical root), so the engine output is INVARIANT to the array ordering here —
//! correctness is CONTENT equality (same edges / branch-lengths / seqs / pairwise), validated by
//! feeding both the Rust-parsed and TS-parsed `HistoryData` to the engine and comparing output.
//! We therefore emit deterministic, canonical (sorted) orders rather than mirroring TS's
//! Set/Map-insertion order — the JSON is NOT byte-identical to `serializeHistoryData`, but the
//! engine run is.
//!
//! v1 scope = the single-char-alphabet base case (gap `-`, case-insensitive residue index,
//! drop-invalid-row), matching `parseMSA` with no `decodeChar`/`tokenizeRow`.  The IUPAC
//! gaps-as-missing `decodeChar` path and the codon `tokenizeRow` path are later increments
//! (needed for `--electric-monk` and codon models respectively).

pub mod newick;
pub mod stockholm_annotations;
pub mod beast_xml;
pub mod decimal_year;

use crate::engine::{HistoryData, PairwiseData};
use crate::io::newick::parse_newick;
use crate::sequence::index_of_residue;
use crate::tree::{degree, get_tree_nodes, parse_branch, Node, Tree};

/// B6 (Ian 2026-10-17): reject a MULTIFURCATING tree (any node of degree > 3) cleanly — on BOTH
/// tiers — instead of panicking later in the reattach loop.  Leaves are degree 1; a rooted (Mode-2)
/// binary tree has a single degree-2 root; every valid internal node is degree 3.  A degree>3 node
/// is a multifurcation the binary-tree kernel cannot represent.  Message CONTENT matches the TS
/// `build-run.ts assembleInitialHistory` throw (the `Error:` vs `evolmoves:` CLI prefix differs by
/// tier, pre-existing).  Called from the native mcmc HANDLER (`main.rs`) at run-ingest — NOT inside
/// `parse_tree_and_msa`, because high-degree hubs are LEGITIMATE in internal/parity contexts that
/// call the parser directly (the carried-CLV T′ root, BMTR contracted trees, peel fixtures).
pub fn reject_multifurcating(tree: &Tree, node_names: &[String]) -> Result<(), String> {
    for n in get_tree_nodes(tree) {
        let d = degree(n, tree);
        if d > 3 {
            let name = node_names.get(n as usize).cloned().unwrap_or_else(|| n.to_string());
            return Err(format!(
                "input tree is not binary: node '{name}' has degree {d} > 3 (multifurcations are not supported)"
            ));
        }
    }
    Ok(())
}
use rustc_hash::FxHashMap;

/// The parsed result: the engine-input [`HistoryData`] plus the id→name table (node id = index),
/// which the output writer ([`crate::io::history_to_stockholm`], N2) and annotation ingest need.
pub struct ParsedTreeMsa {
    pub history: HistoryData,
    pub node_names: Vec<String>,
}

/// Port of `parseTreeAndMSA` (single-char-alphabet base case).
///
/// * `newick` — the Newick tree string (node ids assigned by [`parse_newick`], matching TS
///   `parseNewick`: first-appearance order).
/// * `rows` — `(name, aligned-row-string)` in input order; a row whose name is not a tree node is
///   ignored (matches TS `nodeRows`).
/// * `alphabet` — single-char tokens (e.g. DNA `["a","c","g","t"]`); residue lookup is
///   case-insensitive via [`index_of_residue`].
/// * `gap_char` — the gap character (default `-`).
/// The fixed token width of an alphabet (single-char ⇒ 1, codon ⇒ 3, any custom set ⇒ k) — port of
/// `sequence.ts alphabetTokenWidth`: all tokens must share one char-length, else an error.  Empty ⇒ 1.
fn fixed_token_width(alphabet: &[String]) -> Result<usize, String> {
    let mut w: Option<usize> = None;
    for t in alphabet {
        let n = t.chars().count();
        match w {
            None => w = Some(n),
            Some(x) if x != n => {
                return Err(format!("alphabet tokens have mixed widths ({x} vs {n}): {t:?}"));
            }
            _ => {}
        }
    }
    Ok(w.unwrap_or(1).max(1))
}

/// Split a row into fixed-width `tw`-char tokens — port of `sequence.ts tokenizeFixedWidth`.  The row
/// length must be a whole number of `tw`-char tokens (ragged ⇒ error), and a token mixing gap + non-gap
/// chars (`A-A` at tw=3) ⇒ error.  At `tw=1` this is just the per-char split (byte-identical to the old
/// base case).  An all-gap token (`---`) and a non-gap token (`TTT`, `***`) are left for the caller to
/// classify via [`is_gap_token`] / `index_of_residue`.
fn tokenize_fixed_width(row: &str, tw: usize, gap_char: char) -> Result<Vec<String>, String> {
    let chars: Vec<char> = row.chars().collect();
    if tw <= 1 {
        return Ok(chars.iter().map(|c| c.to_string()).collect());
    }
    if chars.len() % tw != 0 {
        return Err(format!("row length {} is not a whole number of {tw}-char tokens", chars.len()));
    }
    let mut toks = Vec::with_capacity(chars.len() / tw);
    for chunk in chars.chunks(tw) {
        let n_gap = chunk.iter().filter(|&&c| c == gap_char).count();
        if n_gap != 0 && n_gap != tw {
            return Err(format!("token '{}' mixes gap and non-gap characters", chunk.iter().collect::<String>()));
        }
        toks.push(chunk.iter().collect::<String>());
    }
    Ok(toks)
}

/// Whether a token is a GAP — port of TS `parseMSA`'s `isGap(c) = c === gapChar` (msa.ts:164, the
/// no-`decodeChar` path): the token must EQUAL the single gap char.  So `-` ⇒ gap, but a codon `---` ⇒
/// NOT a gap (a 3-char token ≠ `-`): like the `*`/`***` placeholder it is column-PRESENT but undecodable
/// (`index_of_residue('---') = -1` drops the row from `seqs` while the column scan still counts it).  A
/// full-gap codon column is thus a present-unobserved node, matching TS exactly (the default codon parser
/// has no decodeChar, so real `-1` gaps need the IUPAC `decodeResidue` path — a later increment).
fn is_gap_token(t: &str, gap_char: char) -> bool {
    let mut it = t.chars();
    it.next() == Some(gap_char) && it.next().is_none()
}

/// §A2 Electric-Monk GAPS-AS-MISSING fixed-alignment parse — port of `ts/evolbrew/build-run.ts`
/// `fixedAlignmentHistory` + the `decodeResidue(..., gapsAsMissing=true)` ingest (`ts/iupac.ts:175`).
/// Under `--electric-monk` a gap is NOT an absence/indel but a FULLY-AMBIGUOUS (missing-data) residue =
/// the extended-alphabet WILDCARD index (`= alphabet.len()`, all base symbols lit via the engine's CSR
/// `ObsTable`), so every leaf is PRESENT in every column, the alignment is gap-free/rectangular, and the
/// Felsenstein peel spans the whole tree at every column (BEAST/RevBayes semantics).  The History is the
/// trivial rectangular block: every node present in every column at position=col ⇒ `seqLen = width` for ALL
/// nodes + identity pairwise `[[0,0],…,[W-1,W-1]]` on every branch (`build-run.ts:82-97`).  The matching
/// wildcard `ObsTable` (idx A → {0..A-1}) is built in `run_mcmc_native` under `cfg.gaps_as_missing`.
///
/// Preconditions (TS `assertRectangularFixedAlignment` + `fixedAlignmentHistory`): every observed row the
/// SAME token width (ragged ⇒ clean error); every LEAF (degree-1 node) must carry a row.  Single-char
/// alphabet only (tw=1) in v1 — a codon/gapped-codon fixed alignment is a later increment.
pub fn parse_tree_and_msa_fixed_gaps_as_missing(
    newick: &str,
    rows: &[(String, String)],
    alphabet: &[String],
    gap_char: char,
) -> Result<ParsedTreeMsa, String> {
    let parsed = parse_newick(newick);
    let tree = parsed.tree;
    let node_names = parsed.node_names;
    let tw = fixed_token_width(alphabet)?;
    if tw != 1 {
        return Err("--electric-monk gaps-as-missing: multi-char (codon) fixed alignments are a later increment".into());
    }
    // The EXTENDED observed alphabet (base + IUPAC degenerate codes + the full-wildcard symbol) — a gap
    // decodes to `ext.wildcard_index` (the extended-alphabet index, e.g. DNA 'N' = 14, NOT base.len()=4), so
    // the seqs carry the SAME indices TS `parseTreeAndMSA` emits under `decodeResidue(gapsAsMissing=true)`;
    // the engine's matching CSR obs-table (`obs_expansion_table_csr`, built in `run_mcmc_native` from the
    // alphabet) lights the base states for each extended index.  Port of `ts/iupac.ts` (§27b-validated).
    let ext = crate::iupac::extended_observed_alphabet(alphabet);

    let mut name_to_id: FxHashMap<&str, Node> = FxHashMap::default();
    for (id, name) in node_names.iter().enumerate() {
        name_to_id.insert(name.as_str(), id as Node);
    }
    // node_rows for rows whose name IS a tree node (input order).
    let mut node_rows: Vec<(Node, &str)> = Vec::new();
    for (name, row) in rows {
        if let Some(&id) = name_to_id.get(name.as_str()) {
            node_rows.push((id, row.as_str()));
        }
    }
    // Decode each row to a FULL-LENGTH sequence: gap → wildcard, known residue → index, unknown (lenient)
    // → wildcard (matches decodeResidue's lenient default).  No position is dropped ⇒ every row length = W.
    let mut width: Option<usize> = None;
    let mut seqs_by_node: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    for (node, row) in &node_rows {
        let toks = tokenize_fixed_width(row, tw, gap_char)?;
        match width {
            None => width = Some(toks.len()),
            Some(w) if toks.len() != w => {
                return Err(format!(
                    "Fixed-alignment mode requires a rectangular alignment — every row the same length — \
                     but the input rows differ in length ({w} vs {}). Provide a fixed MSA with all rows \
                     (including gaps) equal length, or drop --electric-monk to co-sample the alignment.",
                    toks.len()
                ));
            }
            _ => {}
        }
        let mut seq: Vec<u32> = Vec::with_capacity(toks.len());
        for t in &toks {
            // decodeResidue(gapsAsMissing=true): gap → ext.wildcard_index, known base/IUPAC → its extended
            // index, unknown → wildcard (lenient).  Every position decodes to a residue ⇒ full-length W.
            let idx = crate::iupac::decode_residue(t, &ext, crate::iupac::InputTolerance::Lenient, true)?;
            seq.push(idx as u32);
        }
        seqs_by_node.insert(*node, seq);
    }
    let width = width.unwrap_or(0);

    // fixedAlignmentHistory: every LEAF must have a row.
    let tree_nodes = get_tree_nodes(&tree);
    for &n in &tree_nodes {
        if degree(n, &tree) == 1 && !seqs_by_node.contains_key(&n) {
            let nm = node_names.get(n as usize).cloned().unwrap_or_else(|| n.to_string());
            return Err(format!("Fixed-alignment mode requires an observed row for leaf '{nm}'."));
        }
    }

    // Assemble the trivial rectangular HistoryData: seq_len = width for ALL nodes; identity pairwise on
    // every branch (position col ↔ col for every column); seqs = leaf rows (full-length, wildcard-filled).
    let mut branch_keys: Vec<_> = tree.iter().copied().collect();
    branch_keys.sort_unstable();
    let identity_pairs: Vec<[usize; 2]> = (0..width).map(|c| [c, c]).collect();
    let mut edges: Vec<[Node; 2]> = Vec::with_capacity(branch_keys.len());
    let mut branch_length: Vec<(Node, Node, f64)> = Vec::with_capacity(branch_keys.len());
    let mut pairwise: Vec<PairwiseData> = Vec::with_capacity(branch_keys.len());
    for &bk in &branch_keys {
        let (lo, hi) = parse_branch(bk);
        edges.push([lo, hi]);
        let len = *parsed.branch_lengths.get(&bk)
            .ok_or_else(|| format!("parse_tree_and_msa_fixed_gaps_as_missing: no branch length for edge ({lo},{hi})"))?;
        branch_length.push((lo, hi, len));
        pairwise.push(PairwiseData { lo, hi, pairs: identity_pairs.clone() });
    }
    let mut seq_len: Vec<(Node, usize)> = tree_nodes.iter().map(|&n| (n, width)).collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);
    // seqs = observed rows ∩ degree-1 leaves (the only observed nodes), sorted by node id.
    let mut seqs: Vec<(Node, Vec<u32>)> = seqs_by_node.into_iter()
        .filter(|&(n, _)| degree(n, &tree) == 1)
        .collect();
    seqs.sort_unstable_by_key(|(n, _)| *n);

    Ok(ParsedTreeMsa {
        history: HistoryData { edges, branch_length, seq_len, seqs, pairwise },
        node_names,
    })
}

pub fn parse_tree_and_msa(
    newick: &str,
    rows: &[(String, String)],
    alphabet: &[String],
    gap_char: char,
) -> Result<ParsedTreeMsa, String> {
    let parsed = parse_newick(newick);
    let tree = parsed.tree;
    let node_names = parsed.node_names;

    // name → id (id = index in node_names).
    let mut name_to_id: FxHashMap<&str, Node> = FxHashMap::default();
    for (id, name) in node_names.iter().enumerate() {
        name_to_id.insert(name.as_str(), id as Node);
    }

    // nodeRows: (node, row) for rows whose name IS a tree node, in input order.
    let mut node_rows: Vec<(Node, &str)> = Vec::new();
    for (name, row) in rows {
        if let Some(&id) = name_to_id.get(name.as_str()) {
            node_rows.push((id, row.as_str()));
        }
    }

    // --- parseMSA -------------------------------------------------------------------------------
    // Per-row FIXED-WIDTH tokens (single-char ⇒ 1, codon ⇒ 3, any custom set ⇒ k; port of
    // `tokenizeFixedWidth`).  A token is a gap iff ALL its chars are the gap char (`---`); a token
    // mixing gap + non-gap chars throws.  At tw=1 this reduces EXACTLY to the char path.  alnLen (in
    // TOKENS) from the first row (mismatch is a hard error, as TS throws).
    let tw = fixed_token_width(alphabet)?;
    let mut aln_len: Option<usize> = None;
    let mut row_tokens: Vec<(Node, Vec<String>)> = Vec::new();
    for (node, row) in &node_rows {
        let toks = tokenize_fixed_width(row, tw, gap_char)?;
        match aln_len {
            None => aln_len = Some(toks.len()),
            Some(l) if toks.len() != l => {
                return Err(format!(
                    "Row length mismatch for node {node}: expected {l}, got {}",
                    toks.len()
                ));
            }
            _ => {}
        }
        row_tokens.push((*node, toks));
    }
    let aln_len = aln_len.unwrap_or(0);

    // Ungapped sequences for VALID rows only (an unknown non-gap char drops the whole row, as TS
    // does — the row then has no `seqs` entry but STILL participates in the column scan below).
    // `seqs` kept in node_rows (input) order; the degree-1 filter is applied after assembly.
    let mut seqs_by_node: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    for (node, toks) in &row_tokens {
        let mut ungapped: Vec<u32> = Vec::new();
        let mut ok = true;
        for t in toks {
            if is_gap_token(t, gap_char) {
                continue;
            }
            let idx = index_of_residue(alphabet, t);
            if idx < 0 {
                ok = false;
                break;
            }
            ungapped.push(idx as u32);
        }
        if ok {
            seqs_by_node.insert(*node, ungapped);
        }
    }

    // Build MSA columns: for each column, every node whose char is a NON-gap residue is present at
    // its running ungapped position.  ALL node_rows participate (char-based gap test), matching TS
    // (`nodes = Array.from(rows.keys())`).  Empty (all-gap) columns are skipped.  We keep, per
    // column, the list of (node, pos) — this is the engine's MSAColumn.
    let mut columns: Vec<Vec<(Node, usize)>> = Vec::new();
    let mut seq_pos: FxHashMap<Node, usize> = FxHashMap::default();
    for (node, _) in &row_tokens {
        seq_pos.insert(*node, 0);
    }
    for col in 0..aln_len {
        let mut msa_col: Vec<(Node, usize)> = Vec::new();
        for (node, toks) in &row_tokens {
            if !is_gap_token(&toks[col], gap_char) {
                let p = seq_pos.get_mut(node).unwrap();
                msa_col.push((*node, *p));
                *p += 1;
            }
        }
        if !msa_col.is_empty() {
            columns.push(msa_col);
        }
    }

    // MSALengths: per node, max(pos+1) over columns.
    let mut seq_len_map: FxHashMap<Node, usize> = FxHashMap::default();
    for col in &columns {
        for &(node, pos) in col {
            let e = seq_len_map.entry(node).or_insert(0);
            if pos + 1 > *e {
                *e = pos + 1;
            }
        }
    }
    // Every tree node needs a length: 0-pad any node absent from every column.
    let tree_nodes = get_tree_nodes(&tree);
    for &n in &tree_nodes {
        seq_len_map.entry(n).or_insert(0);
    }

    // --- assemble HistoryData (deterministic canonical orders) ----------------------------------
    // Branches in sorted BranchKey order (canonical; engine is order-invariant).
    let mut branch_keys: Vec<_> = tree.iter().copied().collect();
    branch_keys.sort_unstable();

    let mut edges: Vec<[Node; 2]> = Vec::with_capacity(branch_keys.len());
    let mut branch_length: Vec<(Node, Node, f64)> = Vec::with_capacity(branch_keys.len());
    let mut pairwise: Vec<PairwiseData> = Vec::with_capacity(branch_keys.len());
    for &bk in &branch_keys {
        let (lo, hi) = parse_branch(bk);
        edges.push([lo, hi]);
        let len = *parsed
            .branch_lengths
            .get(&bk)
            .ok_or_else(|| format!("parse_tree_and_msa: no branch length for edge ({lo},{hi})"))?;
        branch_length.push((lo, hi, len));
        // GetPair(lo, hi): columns where BOTH present → [loPos, hiPos], in column (= loPos) order.
        let mut pairs: Vec<[usize; 2]> = Vec::new();
        for col in &columns {
            let mut lo_pos = None;
            let mut hi_pos = None;
            for &(node, pos) in col {
                if node == lo {
                    lo_pos = Some(pos);
                } else if node == hi {
                    hi_pos = Some(pos);
                }
            }
            if let (Some(lp), Some(hp)) = (lo_pos, hi_pos) {
                pairs.push([lp, hp]);
            }
        }
        pairwise.push(PairwiseData { lo, hi, pairs });
    }

    // seq_len for all tree nodes, sorted by node id (deterministic).
    let mut seq_len: Vec<(Node, usize)> = seq_len_map.into_iter().collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);

    // seqs = valid rows ∩ degree-1 nodes (ancestral/degree≥2 rows are sampled, not observed),
    // sorted by node id.
    let mut seqs: Vec<(Node, Vec<u32>)> = seqs_by_node
        .into_iter()
        .filter(|&(n, _)| degree(n, &tree) == 1)
        .collect();
    seqs.sort_unstable_by_key(|(n, _)| *n);

    Ok(ParsedTreeMsa {
        history: HistoryData { edges, branch_length, seq_len, seqs, pairwise },
        node_names,
    })
}

/// Minimal Stockholm reader for the native M0 path: extract the `#=GF NH <newick>` tree + the
/// `<name> <aligned-row>` sequence rows (file order).  Ignores every other `#=GF`/`#=GC`/`#=GR`/`#=GS`
/// markup, the `//` terminator, and blank lines.  v1 assumes a SINGLE block (one line per sequence) —
/// multi-block wrapping + the full annotation-aware parser (`parseStockholm`) are later increments.
pub fn parse_stockholm_min(text: &str) -> Result<(String, Vec<(String, String)>), String> {
    let (newick, rows) = parse_stockholm_min_opt(text)?;
    match newick {
        Some(nwk) => Ok((nwk, rows)),
        None => Err("parse_stockholm_min: no `#=GF NH <newick>` tree line found".into()),
    }
}

/// Tree-TOLERANT variant of [`parse_stockholm_min`]: returns the (optional, already-`strip_newick_metadata`'d)
/// tree + the sequence rows.  `None` tree ⇒ a TREE-LESS Stockholm — the native `mcmc` tree-less path (B1,
/// port of TS `historyFromTreelessInput`) BioNJ-warm-starts a tree from the aligned rows instead of erroring.
pub fn parse_stockholm_min_opt(
    text: &str,
) -> Result<(Option<String>, Vec<(String, String)>), String> {
    let mut newick: Option<String> = None;
    let mut rows: Vec<(String, String)> = Vec::new();
    for raw in text.lines() {
        let t = raw.trim_end_matches(['\r', '\n']);
        if t.trim().is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix("#=GF NH ") {
            newick = Some(rest.trim().to_string());
            continue;
        }
        if t.starts_with('#') || t.trim() == "//" {
            continue;
        }
        // Sequence row "<name> <seq>": name = first whitespace-delimited token, seq = the rest.
        let mut it = t.splitn(2, char::is_whitespace);
        let name = it.next().unwrap_or("").to_string();
        let seq = it.next().unwrap_or("").trim().to_string();
        if !name.is_empty() && !seq.is_empty() {
            rows.push((name, seq));
        }
    }
    match newick {
        // Strip BEAST/FigTree `[&…]` (or plain `[…]`) bracket comments so the topology parses with CLEAN
        // node names — exactly where TS `parseStockholm` strips (`ts/history.ts:535`); otherwise
        // `parse_newick`'s tokeniser folds `[&kind=Asia]` into the leaf name.  Bracket-free ⇒ byte-identical.
        Some(nwk) => Ok((Some(crate::io::newick::strip_newick_metadata(&nwk)?), rows)),
        None => Ok((None, rows)),
    }
}

/// Port of `ts/evolbrew/build-run.ts loadModel` (the DENSE, non-mixture case) + `ts/submat.ts
/// denseRateMatrixFromJSON`: parse a model-parameters JSON (`alphabet` + `subrate`|`submat` + `rootprob`
/// [+ `insrate`/`delrate`/`insextprob`/`delextprob`]) into `(alphabet, row-major Q [negative diagonal],
/// π, λ, μ, r)`.  Matches TS exactly:
///  - alphabet: a STRING (split to 1-char tokens) or an ARRAY of tokens (`alphabetFromModelJSON`);
///  - off-diagonal `Q[i][j] = submat[alph[i]][alph[j]] ?? 0`; diagonal `= −Σ_{j≠i} Q[i][j]` (setNegativeDiagonal);
///  - `rootprob` is REQUIRED (a missing/non-numeric entry for any symbol is an error — the loader never
///    fabricates equilibrium frequencies);
///  - **#163 unit-rate rescale**: `rate = −Σ_i π_i·Q[i][i]`; if finite, `>0`, and `|rate−1| > 1e-9`, divide
///    every off-diagonal by `rate` and re-set the negative diagonal (no-op / bit-identical for an already
///    unit-rate matrix like LG, `|rate−1|≈2e-16`);
///  - indel: `λ = insrate ?? 0.01`, `μ = delrate ?? λ·1.1`, `r = insextprob ?? delextprob ?? 0.5`, then the
///    TKF92 `λ < μ` adjustment (`λ ≥ μ ⇒ μ = λ·1.1`).
/// Shared infra for the native `-m <dense-model.json>` mcmc path + the posterior-predictive / model-finder
/// subcommands.  (Mixture models ⇒ `blockyRateMatrixFromJSON` — a later increment; this is the dense case.)
#[allow(clippy::type_complexity)]
pub fn load_model_dense_json(text: &str) -> Result<(Vec<String>, Vec<f64>, Vec<f64>, f64, f64, f64), String> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("loadModel: parse JSON: {e}"))?;
    let alphabet: Vec<String> = match v.get("alphabet") {
        Some(serde_json::Value::String(s)) => s.chars().map(|c| c.to_string()).collect(),
        Some(serde_json::Value::Array(a)) => a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect(),
        _ => return Err("loadModel: model JSON missing 'alphabet'".into()),
    };
    let size = alphabet.len();
    let submat = v
        .get("subrate")
        .or_else(|| v.get("submat"))
        .ok_or_else(|| "loadModel: model JSON missing 'subrate'/'submat'".to_string())?;
    let rootprob = v.get("rootprob").ok_or_else(|| {
        "denseRateMatrixFromJSON: model JSON is missing 'rootprob' (equilibrium frequencies). Supply \
         rootprob for every alphabet symbol — the loader does not assume uniform."
            .to_string()
    })?;
    // eqmProbs = alphabet.map(sym => rootprob[sym]); missing/non-numeric ⇒ error (TS throws).
    let mut pi = Vec::with_capacity(size);
    for sym in &alphabet {
        match rootprob.get(sym).and_then(|x| x.as_f64()) {
            Some(x) if x.is_finite() => pi.push(x),
            _ => return Err(format!("denseRateMatrixFromJSON: rootprob missing/non-numeric for symbol '{sym}'")),
        }
    }
    // Off-diagonal from submat[rowSym][colSym] ?? 0; diagonal set to −Σ off-diag.
    let mut q = vec![0.0f64; size * size];
    for i in 0..size {
        let row = submat.get(&alphabet[i]);
        for j in 0..size {
            if i == j {
                continue;
            }
            q[i * size + j] = row.and_then(|r| r.get(&alphabet[j])).and_then(|x| x.as_f64()).unwrap_or(0.0);
        }
    }
    let set_neg_diag = |q: &mut [f64]| {
        for i in 0..size {
            let mut s = 0.0;
            for j in 0..size {
                if i != j {
                    s += q[i * size + j];
                }
            }
            q[i * size + i] = -s;
        }
    };
    set_neg_diag(&mut q);
    // #163 unit-rate rescale.
    let mut rate = 0.0;
    for i in 0..size {
        rate -= pi[i] * q[i * size + i];
    }
    if rate.is_finite() && rate > 0.0 && (rate - 1.0).abs() > 1e-9 {
        for i in 0..size {
            for j in 0..size {
                if i != j {
                    q[i * size + j] /= rate;
                }
            }
        }
        set_neg_diag(&mut q);
    }
    let lambda = v.get("insrate").and_then(|x| x.as_f64()).unwrap_or(0.01);
    let mut mu = v.get("delrate").and_then(|x| x.as_f64()).unwrap_or(lambda * 1.1);
    let r = v
        .get("insextprob")
        .and_then(|x| x.as_f64())
        .or_else(|| v.get("delextprob").and_then(|x| x.as_f64()))
        .unwrap_or(0.5);
    if lambda >= mu {
        mu = lambda * 1.1;
    }
    Ok((alphabet, q, pi, lambda, mu, r))
}
