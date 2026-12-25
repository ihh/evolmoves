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
pub mod taxon_names;

use crate::engine::{HistoryData, PairwiseData};
use crate::io::newick::parse_newick;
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
    /// `true` iff at least one decoded leaf residue is an EXTENDED-alphabet index (`>= alphabet.len()`):
    /// an IUPAC degenerate code (`N`/`R`/`X`/…), an unrecognised character decoded leniently to the
    /// wildcard, or (in the gaps-as-missing parser) a gap.  The caller MUST then install the matching
    /// `ObsTable::iupac(alphabet)` so the peel knows which base states each extended index lights — the
    /// legacy identity broadcast would address a symbol it has no row for.  `false` ⇒ canonical residues
    /// only ⇒ the legacy empty table is correct (and bit-identical).
    pub uses_extended: bool,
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

/// Whether a token is a GAP: ALL of its chars are the gap char.  `-` ⇒ gap, and a CODON `---` ⇒ gap too.
///
/// ★ 2026-10-28 owner-composition sweep — this used to be `it.next() == Some(gap_char) &&
/// it.next().is_none()`, i.e. single-char tokens ONLY, contradicting its own doc comment ("a token is a
/// gap iff ALL its chars are the gap char (`---`)", still above [`tokenize_fixed_width`]).  A codon gap
/// `"---"` therefore fell through to `index_of_residue`, returned −1, and DROPPED THE WHOLE ROW from
/// `seqs` — so the native emitted disjoint per-leaf column blocks with ZERO homology while TS produced
/// the correct MSA, BOTH TIERS EXIT 0.  A silent wrong answer for every codon owner on any gapped
/// alignment, diverging at n=1 with identical branch lengths (so it is an INGEST defect, not a chain
/// divergence).  [`tokenize_fixed_width`] already rejects a token that MIXES gap and non-gap chars, so
/// "any gap char" and "all gap chars" coincide for every token that reaches here — the `all` spelling is
/// the one that states the rule.
fn is_gap_token(t: &str, gap_char: char) -> bool {
    !t.is_empty() && t.chars().all(|c| c == gap_char)
}

/// Fixed-alignment output fix-up — port of `ts/evolbrew/build-run.ts restoreFixedLeafRows`: replace each
/// LEAF row of a Stockholm record (one `name row` line per node, as written by
/// [`crate::engine::history_to_stockholm`]) with that taxon's ORIGINAL input row.
///
/// Under gaps-as-missing ingest (`--electric-monk`) a fixed gap is stored as a WILDCARD observation,
/// which the generic writer cannot tell apart from a genuine ambiguity code and prints as a residue
/// (`X`/`N`/`*`).  The leaf alignment is immutable in this profile, so the input row IS the correct
/// output.  Tree, internal-node rows and `#=` markup are untouched; a row whose width differs from the
/// input (which the fixed profile never produces) is left as written.
///
/// ★ 2026-10-28 owner-composition sweep — the native tier had never picked this up (external-tester
/// issue #40), so `--electric-monk` was a DIVERGENT cell: the `#=GF NH` tree line was byte-equal (the
/// chain is bit-identical) but the leaf rows printed the restored gap as the wildcard and, with a
/// lowercase model alphabet (`lg.json`), in the model's case rather than the input's.
pub fn restore_fixed_leaf_rows(stk: &str, fixed_leaf_rows: &FxHashMap<String, String>) -> String {
    let mut out: Vec<String> = Vec::new();
    for line in stk.split('\n') {
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            out.push(line.to_string());
            continue;
        }
        match line.find(' ') {
            Some(sp) if sp > 0 => {
                let name = &line[..sp];
                match fixed_leaf_rows.get(name) {
                    Some(input) if input.len() == line.len() - sp - 1 => {
                        out.push(format!("{name} {input}"));
                    }
                    _ => out.push(line.to_string()),
                }
            }
            _ => out.push(line.to_string()),
        }
    }
    out.join("\n")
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
    fixed_gaps_as_missing_from_tree(&parsed.tree, parsed.node_names, &parsed.branch_lengths, rows, alphabet, gap_char)
}

/// The TREE-TAKING core of [`parse_tree_and_msa_fixed_gaps_as_missing`] — everything after the Newick
/// parse, which touches the input only through `tree` / `node_names` / `branch_lengths`.
///
/// ★★ IT EXISTS SO THE TREE-LESS `--electric-monk` PATH CAN KEEP ITS BioNJ NODE IDS.  ✔ MEASURED on the
/// reference (`ts/evolbrew/build-run.ts`): the tree-less + gaps-as-missing branch BioNJ-warm-starts on the
/// ORDINARY (gaps-as-ABSENT) decode, then REPLACES `seqs` with a gaps-as-missing re-read of the original
/// rows and calls `fixedAlignmentHistory`, which spreads `{...h, pairwise, seqLen}` — i.e. it keeps `h.tree`
/// AND `h.nodeName` and discards the BioNJ pairwise alignment entirely.  Its own comment says why the
/// re-read is needed: *"BioNJ estimates the guide tree using biological (ungapped) sequences … gap
/// coordinates cannot be recovered from seqs"*.
///
/// ⛔ SO THE OBVIOUS PORT — render BioNJ's tree to Newick and call the entry point above — IS WRONG, and
/// subtly: `parse_newick` assigns node ids in TOKEN order, so the round trip RENUMBERS them, while the
/// reference keeps BioNJ's.  Node ids drive every canonical enumeration an rng-indexed move reads
/// (`\secref{...}` / the ledger-reproducibility rule), so a renumbered tree is a DIFFERENT CHAIN from the
/// same seed — byte-visible, and for a reason no amount of staring at the alignment would reveal.
pub fn fixed_gaps_as_missing_from_tree(
    tree: &Tree,
    node_names: Vec<String>,
    branch_lengths: &FxHashMap<crate::tree::BranchKey, f64>,
    rows: &[(String, String)],
    alphabet: &[String],
    gap_char: char,
) -> Result<ParsedTreeMsa, String> {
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
    let tree_nodes = get_tree_nodes(tree);
    for &n in &tree_nodes {
        if degree(n, tree) == 1 && !seqs_by_node.contains_key(&n) {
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
        let len = *branch_lengths.get(&bk)
            .ok_or_else(|| format!("fixed_gaps_as_missing_from_tree: no branch length for edge ({lo},{hi})"))?;
        branch_length.push((lo, hi, len));
        pairwise.push(PairwiseData { lo, hi, pairs: identity_pairs.clone() });
    }
    let mut seq_len: Vec<(Node, usize)> = tree_nodes.iter().map(|&n| (n, width)).collect();
    seq_len.sort_unstable_by_key(|&(n, _)| n);
    // seqs = observed rows ∩ degree-1 leaves (the only observed nodes), sorted by node id.
    let mut seqs: Vec<(Node, Vec<u32>)> = seqs_by_node.into_iter()
        .filter(|&(n, _)| degree(n, tree) == 1)
        .collect();
    seqs.sort_unstable_by_key(|(n, _)| *n);

    Ok(ParsedTreeMsa {
        history: HistoryData { edges, branch_length, seq_len, seqs, pairwise },
        node_names,
        // Gaps-as-missing ALWAYS decodes through the extended alphabet (a gap becomes the wildcard
        // index), so the caller must install `ObsTable::iupac` — which `run_mcmc_native` already does
        // under `cfg.gaps_as_missing`.
        uses_extended: true,
    })
}

pub fn parse_tree_and_msa(
    newick: &str,
    rows: &[(String, String)],
    alphabet: &[String],
    gap_char: char,
) -> Result<ParsedTreeMsa, String> {
    parse_tree_and_msa_tol(newick, rows, alphabet, gap_char, crate::iupac::InputTolerance::Lenient)
}

/// [`parse_tree_and_msa`] with an explicit input tolerance — `Lenient` (the default on both tiers;
/// unknown characters decode to the full wildcard) or `Strict` (TS `--strict-input`: a loud refusal
/// naming the offending symbol).
pub fn parse_tree_and_msa_tol(
    newick: &str,
    rows: &[(String, String)],
    alphabet: &[String],
    gap_char: char,
    tolerance: crate::iupac::InputTolerance,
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

    // Ungapped sequences, decoded against the EXTENDED observed alphabet (base symbols + the IUPAC
    // degenerate codes + the full wildcard) exactly as TS does: `build-run.ts tolerantInput(alphabet,
    // strictInput, false)` → `decodeResidue(..., mode, false)`.
    //
    // ★ 2026-10-28 owner-composition sweep — this used to be `index_of_residue(alphabet, t)` against the
    // BASE alphabet, with a comment claiming "as TS does".  That premise was FALSE: a degenerate code
    // returned −1 and DROPPED THE WHOLE ROW, so an input with a single `N` produced a degenerate
    // zero-homology MSA and the native exited 0 with a wrong answer while TS decoded it to a multi-one-hot
    // wildcard.  (The sibling parser `parse_tree_and_msa_fixed_gaps_as_missing` ~60 lines below had always
    // done it correctly — this is the "one function did not adopt its already-correct sibling" pattern.)
    // `Strict` restores a LOUD refusal naming the symbol (TS `--strict-input`); `Lenient` (the default on
    // both tiers) maps an unrecognised character to the wildcard.  `uses_extended` tells the caller to
    // install the matching CSR obs-table; canonical-residue input never sets it ⇒ byte-identical.
    // ⛔⛔ **THE GAP PREDICATE IS THE DECODER'S ANSWER, and until 2026-11-25 it was NOT — which made an
    // ORDINARY Pfam alignment PANIC the release binary.**
    //
    // This loop used to ask `is_gap_token(t, gap_char)` (a SINGLE character, and every caller passes
    // `'-'`) while `decode_residue` just below tests the CENTRAL `DEFAULT_GAP_CHARS` (`-`, `.`, `~`) and
    // returns **-1** for all three.  Two different gap sets, four lines apart.  So for a `.` or `~`:
    // the token was NOT a gap by the first test, the decoder returned -1, and the only thing in the way
    // was a `debug_assert!` — ✔ MEASURED **compiled out of the shipped binary** (`build-info` reports
    // `debug_assertions: false`), which is the exact shape Batch C ⑨ converted two of to `assert!`
    // *"precisely because the builds are not equivalent"*.  Control flow then did
    // `ungapped.push(idx as u32)` = `(-1i64) as u32` = 4294967295, truncated to **255** in the leaf
    // fill, and the peel panicked: *"observed symbol 255 is outside the observation table"*.
    //
    // ✔ MEASURED, with the `-` control passing on both tiers and byte-identical: a 4-taxon protein
    // Stockholm whose only unusual character is a `.` ⇒ **native exit 101, reference exit 0**; same for
    // `~`.  ⚠ `.` is the STANDARD Stockholm/Pfam insert-gap character, so this was reachable from a
    // plain `mcmc -i <pfam.sto>`; `--strict-input` could not help, because `.`/`~` are GAPS, not
    // unknown residues.  `marginal-likelihood` panicked the same way.  `--electric-monk` was immune —
    // its sibling parser passes `gaps_as_missing = true`, so the decoder returns the WILDCARD rather
    // than -1, which is why the comment above could credit that sibling with "always doing it
    // correctly" and still be describing a broken function.
    //
    // ★ **THE REFERENCE'S PREDICATE, ported:** `ts/msa.ts` is
    // `const isGap = decodeChar ? (c) => !isPlaceholder(c) && decodeChar(c) === -1 : (c) => c === gapChar`
    // — under a tolerant decoder the gap test IS *"the decoder says -1"* — plus
    // `const ungapped = seq.filter(x => x !== -1)`.  The 2026-10-28 sweep adopted `decode_residue` and
    // inherited its -1-for-gap return, but ASSERTED the -1 unreachable instead of porting the matching
    // predicate: a half-ported change, not a decision (nothing in the plan or the findings records a
    // narrowing here).
    //
    // ⇒ the gap decision is DERIVED ONCE, per row, and the column loop below consumes the SAME mask.
    // Two loops that must agree about what a gap is are two loops that will eventually disagree — which
    // is what happened, and it also made the column count and the sequence length disagree, so the
    // column loop marked a `.` PRESENT for a residue the sequence did not contain.
    let ext = crate::iupac::extended_observed_alphabet(alphabet);
    let mut uses_extended = false;
    let mut seqs_by_node: FxHashMap<Node, Vec<u32>> = FxHashMap::default();
    // `gap_mask[row][col] == true` ⇔ that token contributes no residue.
    let mut gap_mask: Vec<Vec<bool>> = Vec::with_capacity(row_tokens.len());
    for (node, toks) in &row_tokens {
        let mut ungapped: Vec<u32> = Vec::new();
        let mut mask: Vec<bool> = Vec::with_capacity(toks.len());
        for t in toks {
            // The caller's `gap_char` is honoured FIRST so an exotic (non-central) gap character still
            // works, then the decoder decides.  For every caller in the crate `gap_char` is `'-'`,
            // which is in the central set, so this union equals the reference's predicate exactly; the
            // extra arm only preserves a capability the reference does not have.
            if is_gap_token(t, gap_char) {
                mask.push(true);
                continue;
            }
            let idx = crate::iupac::decode_residue(t, &ext, tolerance, false)?;
            if idx < 0 {
                mask.push(true); // a CENTRAL gap char (`.`/`~`) the caller's `gap_char` did not name
                continue;
            }
            mask.push(false);
            if idx as usize >= alphabet.len() {
                uses_extended = true;
            }
            ungapped.push(idx as u32);
        }
        gap_mask.push(mask);
        seqs_by_node.insert(*node, ungapped);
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
        for (ri, (node, _)) in row_tokens.iter().enumerate() {
            // ★ The SAME mask the residue loop built — not a second gap test.  When these two
            //   disagreed, a `.` was counted as a present residue the sequence did not contain.
            if !gap_mask[ri][col] {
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
        uses_extended,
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
    let mu = v
        .get("delrate")
        .and_then(|x| x.as_f64())
        .unwrap_or(lambda * DEFAULT_MU_RATIO);
    let r = v
        .get("insextprob")
        .and_then(|x| x.as_f64())
        .or_else(|| v.get("delextprob").and_then(|x| x.as_f64()))
        .unwrap_or(0.5);
    // ⛔ THE PARSER REFUSES, unconditionally — even for a caller that discards the indel
    // triple.  A model file declaring `insrate >= delrate` specifies no target distribution
    // (`\secref{paramprior}`), so it is not a valid model file, and whether THIS caller happens
    // to read the rates is irrelevant to that.  Validating at the binding call sites instead
    // would make the obligation per-caller and so drift-prone, and would let an invalid file
    // reach a probe silently.
    validate_indel_domain(lambda, mu)?;
    Ok((alphabet, q, pi, lambda, mu, r))
}

/// The ratio an ABSENT `delrate` defaults to (TS `build-run.ts`: `μ = delrate ?? λ·1.1`).
///
/// ⛔ This is the default for a field nobody supplied — NOT a repair constant.  A model file
/// that DOES supply `delrate ≤ insrate` is refused by `indel_domain_refusal`, never rewritten.
pub const DEFAULT_MU_RATIO: f64 = 1.1;

/// The indel-domain check: `insrate < delrate` or a named refusal.
///
/// Called by every consumer that BINDS a parsed `(lambda, mu, r)` triple — i.e. every path that
/// can turn a model file into a chain.  Kept separate from the parse so a caller that wants only
/// the rate matrix is not rejected for rates it never reads.
pub fn validate_indel_domain(lambda: f64, mu: f64) -> Result<(), String> {
    if lambda >= mu {
        return Err(indel_domain_refusal(lambda, mu));
    }
    Ok(())
}

/// The `λ ≥ μ` refusal, single-sourced so every model-loading path raises it verbatim.
///
/// `\secref{paramprior}`: the support `insrate < delrate` is the condition for the TKF
/// equilibrium length distribution to be proper.  At `insrate ≥ delrate` the length law
/// `∝ (insrate/delrate)^n` is improper, so the configuration specifies no target distribution
/// and is refused rather than repaired.
pub fn indel_domain_refusal(lambda: f64, mu: f64) -> String {
    format!(
        "model file: insrate ({lambda}) >= delrate ({mu}).  The TKF equilibrium length \
         distribution is improper at insrate >= delrate, so this model specifies no target \
         distribution; it is refused rather than silently adjusted.  Set delrate > insrate."
    )
}

/// The detected single-character sequence kind — port of `ts/alphabet-detect.ts DetectedSeqKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedSeqKind {
    Dna,
    Rna,
    Protein,
}

impl DetectedSeqKind {
    /// The `--alphabet` spec string this kind resolves to.
    pub fn spec(self) -> &'static str {
        match self {
            DetectedSeqKind::Dna => "dna",
            DetectedSeqKind::Rna => "rna",
            DetectedSeqKind::Protein => "protein",
        }
    }
}

/// Minimum fraction of residue letters that must be `A/C/G/T/U/N` for the data to be nucleotide.
pub const NUCLEOTIDE_CORE_FRACTION: f64 = 0.75;

/// The ONE shared nucleotide-vs-protein auto-detector — port of `ts/alphabet-detect.ts
/// classifyResidues`.  Count the residue LETTERS (case-insensitive; gaps and any non-letter character
/// are skipped).  The data is NUCLEOTIDE iff (1) every letter is `ACGTU` or an IUPAC nucleotide
/// ambiguity code (`RYSWKMBDHV`), AND (2) at least [`NUCLEOTIDE_CORE_FRACTION`] of the letters are
/// `ACGTUN`.  Condition (2) guards against short protein fragments made only of letters that happen to
/// be nucleotide codes (e.g. `MKVHDSW`).  `U` without `T` ⇒ RNA.  Anything else is protein.  No residue
/// letters at all ⇒ `None` (the caller keeps its own fallback).
pub fn classify_residues<'a, I: IntoIterator<Item = &'a str>>(rows: I) -> Option<DetectedSeqKind> {
    const CORE: [char; 6] = ['A', 'C', 'G', 'T', 'U', 'N'];
    const AMBIG: [char; 10] = ['R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V'];
    let (mut total, mut core) = (0usize, 0usize);
    let (mut all_nuc, mut has_t, mut has_u) = (true, false, false);
    for row in rows {
        for ch in row.chars() {
            let c = ch.to_ascii_uppercase();
            if !c.is_ascii_uppercase() {
                continue;
            }
            total += 1;
            if CORE.contains(&c) {
                core += 1;
                if c == 'T' {
                    has_t = true;
                } else if c == 'U' {
                    has_u = true;
                }
            } else if !AMBIG.contains(&c) {
                all_nuc = false;
            }
        }
    }
    if total == 0 {
        return None;
    }
    if all_nuc && (core as f64) / (total as f64) >= NUCLEOTIDE_CORE_FRACTION {
        return Some(if has_u && !has_t { DetectedSeqKind::Rna } else { DetectedSeqKind::Dna });
    }
    Some(DetectedSeqKind::Protein)
}

/// Guess a single-character alphabet spec (`dna` | `rna` | `protein`) from a Stockholm alignment's
/// residues, for the no-`-m`, no-`--alphabet` case — port of `ts/evolbrew/build-run.ts detectAlphabet`
/// (Stockholm branch; the native `mcmc` reads Stockholm only).  Header (`#`), terminator (`//`) and
/// blank lines are skipped; a `name   SEQ` line contributes its SEQ field.  An alignment with no residue
/// letters defaults to `dna`.  (A codon/token alphabet cannot be told from DNA by residue set, so it
/// needs an explicit `--alphabet`.)
pub fn detect_alphabet_spec(stk: &str) -> &'static str {
    let mut rows: Vec<&str> = Vec::new();
    for raw in stk.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        // `^\S+\s+(.+)$` — the first whitespace run splits name from the aligned row.
        if let Some(sp) = line.find(char::is_whitespace) {
            let rest = line[sp..].trim_start();
            if !rest.is_empty() {
                rows.push(rest);
            }
        }
    }
    classify_residues(rows.iter().copied()).unwrap_or(DetectedSeqKind::Dna).spec()
}

#[cfg(test)]
mod gap_predicate_tests {
    use super::*;

    /// A 4-taxon protein Stockholm whose only unusual character is `g` in one row.
    fn sto(gap: char) -> String {
        format!(
            "# STOCKHOLM 1.0\n#=GF NH ((A:0.1,B:0.12)E:0.05,(C:0.15,D:0.11)F:0.06)G;\n\
             A ARNDCQEGHIKLMFPSTWYV\nB ARNDCQEGHIKLMFPST{gap}YV\nC ARNDCQEGHIKLMFPSTWYC\n\
             D ARNDCQEGHIKLMFPSTWYA\n//\n"
        )
    }

    fn rows(text: &str) -> (String, Vec<(String, String)>) {
        parse_stockholm_min(text).expect("parse")
    }

    const LG: &str = "arndcqeghilkmfpstwyv";
    fn alphabet() -> Vec<String> {
        LG.chars().map(|c| c.to_string()).collect()
    }

    /// ★★ **ALL THREE central gap characters must be gaps, and give the SAME parse.**
    ///
    /// ⛔ Before 2026-11-25 `.` and `~` produced a residue index of `-1` cast to `u32` =
    /// **4294967295**, truncated to 255 in the leaf fill, and the peel PANICKED — *in the release
    /// binary*, because the only guard was a `debug_assert!` that is compiled out.  ✔ MEASURED end to
    /// end at the time: native `mcmc` exit **101** on a plain Stockholm whose only unusual character
    /// was a `.`, where the reference exits 0.  ⚠ `.` is the STANDARD Stockholm/Pfam insert-gap
    /// character, so that was reachable from an ordinary input file.
    ///
    /// ★ The assertion is EQUALITY of the three parses, not merely "none of them errors": the defect's
    /// second half was that the COLUMN loop used a different gap test from the residue loop, so a `.`
    /// was counted PRESENT for a residue the sequence did not contain — a length/column disagreement
    /// that an error-free parse would not reveal.
    #[test]
    fn every_central_gap_char_is_a_gap_and_parses_identically() {
        let alph = alphabet();
        let mut parsed = Vec::new();
        for gap in ['-', '.', '~'] {
            let text = sto(gap);
            let (nwk, r) = rows(&text);
            let p = parse_tree_and_msa(&nwk, &r, &alph, '-')
                .unwrap_or_else(|e| panic!("gap {gap:?} must parse, got: {e}"));
            // Every residue index must be in range — the defect pushed 4294967295 here.
            for (node, seq) in &p.history.seqs {
                for (i, &idx) in seq.iter().enumerate() {
                    assert!(
                        (idx as usize) < alph.len(),
                        "gap {gap:?}: node {node} position {i} decoded to {idx}, outside the \
                         {}-symbol alphabet — this is the -1-cast-to-u32 defect",
                        alph.len()
                    );
                }
            }
            parsed.push((gap, p.history));
        }
        // The three must be the SAME history: same sequences AND same alignment columns.
        let (_, ref base) = parsed[0];
        for (gap, h) in &parsed[1..] {
            assert_eq!(
                h.seqs, base.seqs,
                "gap {gap:?} gave different SEQUENCES from '-' — the residue loop's gap test differs"
            );
            // `PairwiseData` derives neither `PartialEq` nor `Debug`, so compare a DERIVED
            // summary — `(lo, hi, pairs)` per branch — which is exactly the property at issue
            // (which positions are aligned to which).
            let summary = |h: &HistoryData| -> Vec<(Node, Node, Vec<[usize; 2]>)> {
                h.pairwise.iter().map(|p| (p.lo, p.hi, p.pairs.clone())).collect()
            };
            assert_eq!(
                summary(h), summary(base),
                "gap {gap:?} gave a different ALIGNMENT from '-' — the COLUMN loop's gap test differs \
                 from the residue loop's, which is the half of the defect an error-free parse hides"
            );
            assert_eq!(h.seq_len, base.seq_len, "gap {gap:?} gave different sequence LENGTHS");
        }
    }

    /// An exotic (non-central) `gap_char` the caller names is still honoured — the union arm.
    ///
    /// ⚠ The reference's tolerant branch IGNORES `gapChar` entirely (its predicate is "the decoder
    /// says -1"), so this arm preserves a capability the reference does not have rather than matching
    /// it.  Every caller in the crate passes `'-'`, for which the union equals the reference exactly.
    #[test]
    fn a_caller_supplied_gap_char_outside_the_central_set_is_still_honoured() {
        let alph = alphabet();
        // `x` is not a central gap char, and IS the protein wildcard — so if `gap_char` were ignored
        // it would decode to the wildcard index instead of being skipped.
        let text = sto('x');
        let (nwk, r) = rows(&text);
        let as_gap = parse_tree_and_msa(&nwk, &r, &alph, 'x').expect("parse with gap_char 'x'");
        let as_residue = parse_tree_and_msa(&nwk, &r, &alph, '-').expect("parse with gap_char '-'");
        // Treating it as a gap gives B one FEWER residue than treating it as the wildcard.
        let len_of = |h: &HistoryData, node: Node| {
            h.seqs.iter().find(|(n, _)| *n == node).map(|(_, s)| s.len()).unwrap_or(0)
        };
        let b_gap = len_of(&as_gap.history, 1);
        let b_res = len_of(&as_residue.history, 1);
        assert_eq!(b_res, b_gap + 1, "gap_char must change whether 'x' contributes a residue");
        assert!(as_residue.uses_extended, "'x' as a residue is the protein WILDCARD, i.e. extended");
        assert!(!as_gap.uses_extended, "'x' as a gap contributes no residue, so nothing is extended");
    }
}
