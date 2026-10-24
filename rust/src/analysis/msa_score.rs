//! `evolmoves score-msa` — accuracy scoring of a test MSA against a reference (SPS / precision / TCS).
//!
//! FAITHFUL port of `ts/msa-score.ts` (`parseGappedMSA` + `scoreMSA` + helpers).  SPS = sum-of-pairs
//! recall `|P(test)∩P(ref)|/|P(ref)|`; precision (modeler) `= |P(test)∩P(ref)|/|P(test)|`; TCS = fraction
//! of reference columns recovered exactly.  Residue identified by `(taxon, k)` (0-based ungapped index),
//! scored over the taxa common to both alignments.  `coreBlocksOnly` restricts to reference residues whose
//! character is upper-case (BAliBASE core blocks).  No engine run, no RNG — a pure function of the two files.

use std::collections::BTreeMap;

/// Gap characters — the central set (`ts/gap-config.ts` DEFAULT_GAP_CHARS = hyphen, dot, tilde).
fn is_gap_char(c: char) -> bool {
    c == '-' || c == '.' || c == '~'
}

/// Upper-case A–Z marks a BAliBASE core-block residue (the `coreBlocksOnly` scope).
fn is_core_char(c: char) -> bool {
    c.is_ascii_uppercase()
}

/// The result of [`score_msa`] — mirrors TS `MSAScore`.
pub struct MsaScore {
    pub sps: f64,
    pub tcs: f64,
    pub precision: f64,
    pub ref_pairs: f64,
    pub test_pairs: f64,
    pub shared_pairs: f64,
    pub ref_cols: usize,
    pub matched_cols: usize,
    pub common_taxa: Vec<String>,
    pub test_only_taxa: Vec<String>,
    pub ref_only_taxa: Vec<String>,
}

/// Port of `parseGappedMSA` (FASTA or Stockholm/`name row`).  FASTA iff ANY line starts with `>`; the
/// header id is the first whitespace-token after `>`; multi-line / multi-block rows concatenate.
pub fn parse_gapped_msa(text: &str) -> Vec<(String, String)> {
    // Preserve first-appearance order (a Vec of (name,row) with an index map), matching JS Map iteration.
    let mut order: Vec<String> = Vec::new();
    let mut rows: BTreeMap<String, String> = BTreeMap::new(); // name -> row (value only; order via `order`)
    let lines: Vec<&str> = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)).collect();
    let is_fasta = lines.iter().any(|l| l.starts_with('>'));
    if is_fasta {
        let mut name = String::new();
        for line in &lines {
            if let Some(rest) = line.strip_prefix('>') {
                name = rest.trim().split_whitespace().next().unwrap_or("").to_string();
                if !name.is_empty() && !rows.contains_key(&name) {
                    rows.insert(name.clone(), String::new());
                    order.push(name.clone());
                }
            } else if !name.is_empty() && !line.starts_with(';') && !line.starts_with('#') {
                let stripped: String = line.chars().filter(|c| !c.is_whitespace()).collect();
                if let Some(r) = rows.get_mut(&name) {
                    r.push_str(&stripped);
                }
            }
        }
    } else {
        // Stockholm / whitespace-delimited `name row`: skip blank / #-markup / // lines; accept exactly a
        // `(\S+)\s+(\S+)` line (anchored, optional trailing whitespace); concatenate across blocks.
        for line in &lines {
            if line.trim().is_empty() || line.trim_start().starts_with('#') || line.trim_start().starts_with("//") {
                continue;
            }
            // ^(\S+)\s+(\S+)\s*$ : two non-whitespace runs separated by whitespace, nothing else.
            let mut it = line.split_whitespace();
            let (Some(nm), Some(seq)) = (it.next(), it.next()) else { continue };
            if it.next().is_some() {
                continue; // a third token ⇒ the TS regex would NOT match
            }
            let nm = nm.to_string();
            if !rows.contains_key(&nm) {
                order.push(nm.clone());
            }
            rows.entry(nm).or_default().push_str(seq);
        }
    }
    order.into_iter().map(|n| { let r = rows.remove(&n).unwrap(); (n, r) }).collect()
}

/// `residueColumns`: 0-based column of each ungapped residue, in order.
fn residue_columns(row: &str) -> Vec<usize> {
    row.chars().enumerate().filter(|(_, c)| !is_gap_char(*c)).map(|(i, _)| i).collect()
}

/// `residueChars`: the non-gap residue chars, in order.
fn residue_chars(row: &str) -> Vec<char> {
    row.chars().filter(|c| !is_gap_char(*c)).collect()
}

/// Port of `scoreMSA`.  `test`/`reference` are (name, gapped-row) in input order.  Returns Err with the
/// EXACT TS message on a per-taxon residue-count mismatch.
pub fn score_msa(
    test: &[(String, String)],
    reference: &[(String, String)],
    core_blocks_only: bool,
) -> Result<MsaScore, String> {
    let test_map: BTreeMap<&str, &str> = test.iter().map(|(n, r)| (n.as_str(), r.as_str())).collect();
    let ref_map: BTreeMap<&str, &str> = reference.iter().map(|(n, r)| (n.as_str(), r.as_str())).collect();

    // Partition in ORIGINAL (input) order, then sort each (JS `.sort()` = lexicographic; ASCII ⇒ byte order).
    let mut common: Vec<String> = Vec::new();
    let mut test_only: Vec<String> = Vec::new();
    let mut ref_only: Vec<String> = Vec::new();
    for (name, _) in test {
        if ref_map.contains_key(name.as_str()) { common.push(name.clone()); } else { test_only.push(name.clone()); }
    }
    for (name, _) in reference {
        if !test_map.contains_key(name.as_str()) { ref_only.push(name.clone()); }
    }
    common.sort();
    test_only.sort();
    ref_only.sort();

    // Per-taxon residue→column maps; verify per-taxon residue counts agree (else the exact TS error).
    let mut test_cols: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut ref_cols: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut core_flag: BTreeMap<&str, Vec<bool>> = BTreeMap::new();
    for name in &common {
        let t = residue_columns(test_map[name.as_str()]);
        let r = residue_columns(ref_map[name.as_str()]);
        if t.len() != r.len() {
            return Err(format!(
                "Taxon \"{name}\" has {} residues in the test alignment but {} in the reference; the two \
alignments must be of the same sequences for residue indices to correspond.",
                t.len(), r.len()
            ));
        }
        if core_blocks_only {
            core_flag.insert(name.as_str(), residue_chars(ref_map[name.as_str()]).iter().map(|&c| is_core_char(c)).collect());
        }
        // SAFETY: `name` outlives the maps (owned in `common`); store by &str into test_map's keys instead.
        let key: &str = test_map.get_key_value(name.as_str()).unwrap().0;
        test_cols.insert(key, t);
        ref_cols.insert(key, r);
    }
    let in_scope = |name: &str, k: usize| -> bool {
        !core_blocks_only || core_flag[name][k]
    };

    // |P(A)| = Σ_col C(size,2), size = # in-scope residues in the column.
    let count_col_pairs = |cols: &BTreeMap<&str, Vec<usize>>| -> f64 {
        let mut sizes: BTreeMap<usize, f64> = BTreeMap::new();
        for name in &common {
            let arr = &cols[name.as_str()];
            for (k, &col) in arr.iter().enumerate() {
                if !in_scope(name, k) { continue; }
                *sizes.entry(col).or_insert(0.0) += 1.0;
            }
        }
        let mut pairs = 0.0;
        for &k in sizes.values() { pairs += (k * (k - 1.0)) / 2.0; }
        pairs
    };
    let ref_pairs = count_col_pairs(&ref_cols);
    let test_pairs = count_col_pairs(&test_cols);

    // |P(test)∩P(ref)|: group residues by (testCol, refCol); each group of size k ⇒ C(k,2) shared pairs.
    let mut joint_sizes: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for name in &common {
        let t = &test_cols[name.as_str()];
        let r = &ref_cols[name.as_str()];
        for k in 0..t.len() {
            if !in_scope(name, k) { continue; }
            *joint_sizes.entry((t[k], r[k])).or_insert(0.0) += 1.0;
        }
    }
    let mut shared_pairs = 0.0;
    for &k in joint_sizes.values() { shared_pairs += (k * (k - 1.0)) / 2.0; }

    // TCS: a column signature = the sorted set of its in-scope "taxon:idx" cells.
    let col_signatures = |cols: &BTreeMap<&str, Vec<usize>>| -> BTreeMap<usize, Vec<String>> {
        let mut buckets: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for name in &common {
            let arr = &cols[name.as_str()];
            for (idx, &col) in arr.iter().enumerate() {
                if !in_scope(name, idx) { continue; }
                buckets.entry(col).or_default().push(format!("{name}:{idx}"));
            }
        }
        buckets
    };
    let mut test_sig_set: std::collections::HashSet<String> = std::collections::HashSet::new();
    for cells in col_signatures(&test_cols).values() {
        let mut s = cells.clone();
        s.sort();
        test_sig_set.insert(s.join(";"));
    }
    let mut ref_col_count = 0usize;
    let mut matched_cols = 0usize;
    for cells in col_signatures(&ref_cols).values() {
        ref_col_count += 1;
        let mut s = cells.clone();
        s.sort();
        if test_sig_set.contains(&s.join(";")) { matched_cols += 1; }
    }

    Ok(MsaScore {
        sps: if ref_pairs > 0.0 { shared_pairs / ref_pairs } else { f64::NAN },
        tcs: if ref_col_count > 0 { matched_cols as f64 / ref_col_count as f64 } else { f64::NAN },
        precision: if test_pairs > 0.0 { shared_pairs / test_pairs } else { f64::NAN },
        ref_pairs,
        test_pairs,
        shared_pairs,
        ref_cols: ref_col_count,
        matched_cols,
        common_taxa: common,
        test_only_taxa: test_only,
        ref_only_taxa: ref_only,
    })
}
