//! Sequence + alphabet types, mirroring `ts/sequence.ts`.
//!
//! `SymIndex` is a `u8` here (the TS uses `Integer` which is `number`);
//! u8 is sufficient for protein (`A = 20`) and the few sense-codon
//! variants (`A ≤ 64`).  If a larger alphabet is needed in the future
//! widen to u32.
//!
//! The TS reference's `AlphabetMapping` exposes name→index and
//! observation lookup; for the kernel ports we only need the
//! index-space form, so this module is minimal.

use crate::numerics::math::Real;

/// Alphabet character.  Currently a `String` to allow multi-character
/// stop codons etc. (matching TS `AlphSym = string`); kernels never
/// see this — they take `SymIndex` arrays.
pub type AlphSym = String;
pub type Alphabet = Vec<AlphSym>;

pub type SymIndex = u8;
pub type Sequence = Vec<SymIndex>;
pub type SeqLen = u32;

/// Equivalent of TS `createDummyAlphabetMapping`: every symbol maps to
/// itself; observation function is identity-on-residue → singleton in
/// the alphabet's index space.  Useful when callers operate on
/// pre-indexed sequences and just need alphabet size + (optional) name
/// lookup.
pub struct AlphabetMapping {
    pub alphabet: Alphabet,
}

impl AlphabetMapping {
    pub fn new(alphabet: Alphabet) -> Self {
        Self { alphabet }
    }
    #[inline]
    pub fn size(&self) -> usize {
        self.alphabet.len()
    }
}

/// Convert an `(A * A)` row-major matrix slice into the conditional
/// probability table `P(desc | anc)` -- used by the Felsenstein
/// kernel.  Each row should sum to ~1 in linear space (or to `0` in
/// log space when `log` = true), but we don't enforce it here; the
/// caller is responsible.
#[inline]
pub fn row_major_index(i: usize, j: usize, n_cols: usize) -> usize {
    i * n_cols + j
}

/// Marker: bandWidth ∞ in the TS reference is `Infinity` (JS number).
/// In Rust we use `u32::MAX` for the "no cap" sentinel.
pub const BAND_WIDTH_INFINITY: u32 = u32::MAX;

#[inline]
#[allow(dead_code)]
pub(crate) fn log_real_one() -> Real {
    0.0
}

// ============================================================================
// I5.1 — alphabet + tokenization primitives (port of ts/sequence.ts).
//
// These are ASCII/BMP-faithful: the TS reference indexes strings by UTF-16
// code units (`str.length`, `str[i]`, `str.slice`), whereas we iterate by
// Unicode scalar values (`char`).  For every alphabet the project actually
// uses (single-char DNA/RNA/protein, multi-char codons — all ASCII) the two
// coincide byte-for-byte; only astral-plane input (never a biological
// alphabet) would diverge.  Gap handling routes through the central gap set
// below, mirroring `ts/gap-config.ts`.
// ============================================================================

use std::collections::HashSet;

/// The default alignment-gap characters — hyphen, dot, tilde — mirroring
/// `ts/gap-config.ts:DEFAULT_GAP_CHARS`.
pub const DEFAULT_GAP_CHARS: [char; 3] = ['-', '.', '~'];

/// True iff `c` is a gap character in `gap_chars` (pass [`DEFAULT_GAP_CHARS`]
/// for the central default).  Mirrors `gap-config.ts:isGapChar`.
#[inline]
pub fn is_gap_char(c: char, gap_chars: &[char]) -> bool {
    gap_chars.contains(&c)
}

/// The canonical built-in alphabets (`ts/sequence.ts:ALPHABET_PRESETS`), as
/// raw [`parse_alphabet`] inputs.  Returns `None` for an unknown preset name.
pub fn alphabet_preset(name: &str) -> Option<&'static str> {
    match name {
        "dna" => Some("ACGT"),
        "rna" => Some("ACGU"),
        // PAML amino-acid order (matches the bundled empirical matrices).
        "protein" => Some("ARNDCQEGHILKMFPSTWYV"),
        _ => None,
    }
}

/// Validate an alphabet as a prefix code (`ts/sequence.ts:validatePrefixCode`):
/// no empty token, no duplicate, and no token a PROPER prefix of another.
pub fn validate_prefix_code(alphabet: &[String]) -> Result<(), String> {
    let mut seen: HashSet<&str> = HashSet::new();
    for tok in alphabet {
        if tok.is_empty() {
            return Err("validatePrefixCode: alphabet contains an empty-string token".into());
        }
        if seen.contains(tok.as_str()) {
            return Err(format!(
                "validatePrefixCode: alphabet contains a duplicate token '{tok}'"
            ));
        }
        seen.insert(tok.as_str());
    }
    for i in 0..alphabet.len() {
        for j in 0..alphabet.len() {
            if i == j {
                continue;
            }
            let a = &alphabet[i];
            let b = &alphabet[j];
            // a is a PROPER prefix of b (a shorter than b, and b starts with a).
            if a.len() < b.len() && b.starts_with(a.as_str()) {
                return Err(format!(
                    "validatePrefixCode: token '{a}' is a prefix of token '{b}' — the \
                     character→token parse would be ambiguous. An alphabet must be a prefix \
                     code (no token a prefix of another)."
                ));
            }
        }
    }
    Ok(())
}

/// Parse a user-supplied alphabet string into a token list
/// (`ts/sequence.ts:parseAlphabet`).  An UNESCAPED comma switches to
/// comma-separated-token mode (`\,` escapes a literal comma, whitespace
/// trimmed, empty tokens dropped); otherwise every character is its own
/// single-char token.  The result is validated as a prefix code.
pub fn parse_alphabet(input: &str) -> Result<Alphabet, String> {
    let chars: Vec<char> = input.chars().collect();
    let mut has_unescaped_comma = false;
    for i in 0..chars.len() {
        if chars[i] == ',' && (i == 0 || chars[i - 1] != '\\') {
            has_unescaped_comma = true;
            break;
        }
    }
    let tokens: Vec<String> = if has_unescaped_comma {
        // Split on UNESCAPED commas (keeping `\,` intact), unescape, trim, drop empties.
        let mut parts: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut i = 0usize;
        while i < chars.len() {
            if chars[i] == '\\' && i + 1 < chars.len() && chars[i + 1] == ',' {
                cur.push(',');
                i += 2;
                continue;
            }
            if chars[i] == ',' {
                parts.push(std::mem::take(&mut cur));
                i += 1;
                continue;
            }
            cur.push(chars[i]);
            i += 1;
        }
        parts.push(cur);
        parts
            .into_iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect()
    } else {
        chars.iter().map(|c| c.to_string()).collect()
    };
    if tokens.is_empty() {
        return Err("parseAlphabet: empty alphabet".into());
    }
    validate_prefix_code(&tokens)?;
    Ok(tokens)
}

/// The common per-token width N of a FIXED-WIDTH alphabet
/// (`ts/sequence.ts:alphabetTokenWidth`).  Throws on an empty alphabet or a
/// non-uniform token width.
pub fn alphabet_token_width(alphabet: &[String]) -> Result<usize, String> {
    if alphabet.is_empty() {
        return Err("alphabetTokenWidth: empty alphabet".into());
    }
    let w = alphabet[0].chars().count();
    for tok in alphabet {
        let tw = tok.chars().count();
        if tw != w {
            return Err(format!(
                "alphabetTokenWidth: alphabet is not fixed-width — token '{}' has length {} but \
                 token '{}' has length {}. The aligned-MSA per-column tokenizer requires all \
                 tokens to be the same length N (single characters = N=1, codons = N=3).",
                alphabet[0], w, tok, tw
            ));
        }
    }
    Ok(w)
}

/// Split an ALIGNED row into fixed-width per-column tokens
/// (`ts/sequence.ts:tokenizeFixedWidth`).  A width-N run of `'*'` is a
/// placeholder token (a lone/odd `'*'` is consumed singly); an all-gap column
/// is a gap token; a column mixing gap + non-gap characters throws; a dangling
/// partial final column throws.  `gap_chars` defaults to
/// [`DEFAULT_GAP_CHARS`]; `row_label` is only used in error text.
pub fn tokenize_fixed_width(
    row: &str,
    width: usize,
    gap_chars: &[char],
    row_label: Option<&str>,
) -> Result<Vec<String>, String> {
    if width < 1 {
        return Err(format!(
            "tokenizeFixedWidth: width must be a positive integer, got {width}"
        ));
    }
    let chars: Vec<char> = row.chars().collect();
    let n = chars.len();
    let label = match row_label {
        Some(l) => format!(" (row {l})"),
        None => String::new(),
    };
    let placeholder: String = "*".repeat(width);
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0usize;
    let mut col = 0usize;
    while i < n {
        // Internal-node placeholder: a width-N run of '*' is one token; a
        // lone/odd '*' is consumed one character at a time.
        if chars[i] == '*' {
            if i + width <= n && chars[i..i + width].iter().all(|&c| c == '*') {
                tokens.push(placeholder.clone());
                i += width;
            } else {
                tokens.push("*".to_string());
                i += 1;
            }
            col += 1;
            continue;
        }
        if i + width > n {
            let dangling: String = chars[i..].iter().collect();
            return Err(format!(
                "tokenizeFixedWidth{label}: row length {n} is not a whole number of \
                 {width}-character columns (dangling '{dangling}' at column {col})."
            ));
        }
        let tok: String = chars[i..i + width].iter().collect();
        let mut n_gap = 0usize;
        for &c in &chars[i..i + width] {
            if gap_chars.contains(&c) {
                n_gap += 1;
            }
        }
        if n_gap > 0 && n_gap < width {
            return Err(format!(
                "tokenizeFixedWidth{label}: token column {col} '{tok}' mixes gap and non-gap \
                 characters — a width-{width} column must be either all-gap (a gap column) or \
                 all-residue."
            ));
        }
        tokens.push(tok);
        i += width;
        col += 1;
    }
    Ok(tokens)
}

/// Case-insensitive index of a residue symbol in an alphabet
/// (`ts/sequence.ts:indexOfResidue`): tries the symbol as given, then its
/// lower- and upper-case forms; returns -1 when absent in every case.
pub fn index_of_residue(alphabet: &[String], sym: &str) -> i64 {
    if let Some(p) = alphabet.iter().position(|t| t == sym) {
        return p as i64;
    }
    let lower = sym.to_lowercase();
    if let Some(p) = alphabet.iter().position(|t| *t == lower) {
        return p as i64;
    }
    let upper = sym.to_uppercase();
    if let Some(p) = alphabet.iter().position(|t| *t == upper) {
        return p as i64;
    }
    -1
}

// ============================================================================
// I5.1 gate — parity vs the TS-emitted fixture (byte/value equality).
// Fixture generated by scratchpad/gen-i5-fixtures.mts (calls the TS reference
// fns), embedded here so `cargo test --lib sequence` is self-contained.
// ============================================================================
#[cfg(test)]
mod i5_1_tests {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str = include_str!("testdata/i5_sequence_fixture.json");

    fn fixture() -> Value {
        serde_json::from_str(FIXTURE).expect("valid fixture JSON")
    }

    fn str_vec(v: &Value) -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn parse_alphabet_parity() {
        for case in fixture()["parseAlphabet"].as_array().unwrap() {
            let input = case["input"].as_str().unwrap();
            let got = parse_alphabet(input);
            if case["throws"].as_bool().unwrap_or(false) {
                assert!(got.is_err(), "expected throw for parseAlphabet({input:?})");
            } else {
                let expected = str_vec(&case["tokens"]);
                assert_eq!(got.unwrap(), expected, "parseAlphabet({input:?})");
            }
        }
    }

    #[test]
    fn alphabet_presets_parity() {
        let presets = &fixture()["alphabetPresets"];
        for name in ["dna", "rna", "protein"] {
            assert_eq!(
                alphabet_preset(name),
                Some(presets[name].as_str().unwrap()),
                "preset {name}"
            );
        }
        assert_eq!(alphabet_preset("nope"), None);
    }

    #[test]
    fn alphabet_token_width_parity() {
        for case in fixture()["alphabetTokenWidth"].as_array().unwrap() {
            let alph = str_vec(&case["alphabet"]);
            let got = alphabet_token_width(&alph);
            if case["throws"].as_bool().unwrap_or(false) {
                assert!(got.is_err(), "expected throw for alphabetTokenWidth({alph:?})");
            } else {
                let expected = case["width"].as_u64().unwrap() as usize;
                assert_eq!(got.unwrap(), expected, "alphabetTokenWidth({alph:?})");
            }
        }
    }

    #[test]
    fn tokenize_fixed_width_parity() {
        for case in fixture()["tokenizeFixedWidth"].as_array().unwrap() {
            let row = case["row"].as_str().unwrap();
            let width = case["width"].as_u64().unwrap() as usize;
            let got = tokenize_fixed_width(row, width, &DEFAULT_GAP_CHARS, None);
            if case["throws"].as_bool().unwrap_or(false) {
                assert!(got.is_err(), "expected throw for tokenizeFixedWidth({row:?}, {width})");
            } else {
                let expected = str_vec(&case["tokens"]);
                assert_eq!(got.unwrap(), expected, "tokenizeFixedWidth({row:?}, {width})");
            }
        }
    }

    #[test]
    fn index_of_residue_parity() {
        for case in fixture()["indexOfResidue"].as_array().unwrap() {
            let alph = str_vec(&case["alphabet"]);
            let sym = case["sym"].as_str().unwrap();
            let expected = case["index"].as_i64().unwrap();
            assert_eq!(index_of_residue(&alph, sym), expected, "indexOfResidue({sym:?})");
        }
    }
}
