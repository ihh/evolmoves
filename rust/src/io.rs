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

use crate::engine::{HistoryData, PairwiseData};
use crate::newick::parse_newick;
use crate::sequence::index_of_residue;
use crate::tree::{degree, get_tree_nodes, parse_branch, Node};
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

    // --- parseMSA (base case) -------------------------------------------------------------------
    // Per-row char tokens; alnLen from the first row (mismatch is a hard error, as TS throws).
    let mut aln_len: Option<usize> = None;
    let mut row_tokens: Vec<(Node, Vec<char>)> = Vec::new();
    for (node, row) in &node_rows {
        let toks: Vec<char> = row.chars().collect();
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
        for &c in toks {
            if c == gap_char {
                continue;
            }
            let idx = index_of_residue(alphabet, &c.to_string());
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
            let c = toks[col];
            if c != gap_char {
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
        Some(nwk) => Ok((nwk, rows)),
        None => Err("parse_stockholm_min: no `#=GF NH <newick>` tree line found".into()),
    }
}
