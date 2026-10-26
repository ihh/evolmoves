//! IUPAC degenerate-character support + tolerant input decoding, plus the
//! observation-expansion CSR table the Felsenstein `ObsTable` consumes.
//!
//! Port of `ts/iupac.ts` (`extendedObservedAlphabet`, `decodeResidue`) and the
//! single-class case of `ts/wasm/felsenstein-wasm.ts:obsExpansionTableCSR`
//! (which itself is `felsenstein.ts:buildObservationMap` + the CSR flatten).
//!
//! The CSR `{offsets, flat}` bytes MUST match the TS output exactly — the
//! engine's `light_up` writes `flat[]` verbatim, so the iteration order is
//! load-bearing (see memory `[[rust-port-iupac-obstable-csr]]`).  For a
//! single-class DNA/protein/codon rate matrix the `AlphabetMapping` is the
//! identity dummy mapping, so the observed→augmented map is `{i:[i]}` extended
//! with the IUPAC degenerate keys — exactly what `obs_expansion_table_csr`
//! reproduces here.
//!
//! ASCII/BMP-faithful for the same reason as `sequence.rs` (case-folding and
//! string prefixing coincide with TS on every biological alphabet).

use crate::sequence::{index_of_residue, is_gap_char, Alphabet, DEFAULT_GAP_CHARS};
use std::collections::{HashMap, HashSet};

/// Input tolerance for `decode_residue` (`ts/iupac.ts:InputTolerance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputTolerance {
    Strict,
    Lenient,
}

/// Alphabet classification (`ts/iupac.ts:AlphabetKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphabetKind {
    Dna,
    Protein,
    Other,
}

impl AlphabetKind {
    /// Lowercase tag matching the TS string kind (`'dna'`/`'protein'`/`'other'`).
    pub fn as_str(&self) -> &'static str {
        match self {
            AlphabetKind::Dna => "dna",
            AlphabetKind::Protein => "protein",
            AlphabetKind::Other => "other",
        }
    }
}

const STANDARD_AA: &str = "ACDEFGHIKLMNPQRSTVWY";
const STANDARD_DNA: [char; 4] = ['A', 'C', 'G', 'T'];

/// IUPAC nucleotide ambiguity codes → constituent bases, in the SAME insertion
/// order as `ts/iupac.ts:IUPAC_DNA` (object-literal order == `Object.entries`).
fn iupac_dna() -> Vec<(char, Vec<char>)> {
    vec![
        ('R', vec!['A', 'G']),
        ('Y', vec!['C', 'T']),
        ('S', vec!['G', 'C']),
        ('W', vec!['A', 'T']),
        ('K', vec!['G', 'T']),
        ('M', vec!['A', 'C']),
        ('B', vec!['C', 'G', 'T']),
        ('D', vec!['A', 'G', 'T']),
        ('H', vec!['A', 'C', 'T']),
        ('V', vec!['A', 'C', 'G']),
        ('N', vec!['A', 'C', 'G', 'T']),
        ('U', vec!['T']), // RNA uracil → thymine
    ]
}

/// Protein ambiguity / non-standard codes → constituent residues, matching
/// `ts/iupac.ts:IUPAC_PROTEIN` order (X handled specially in [`degenerate_codes_for`]).
fn iupac_protein() -> Vec<(char, Vec<char>)> {
    vec![
        ('B', vec!['D', 'N']),
        ('Z', vec!['E', 'Q']),
        ('J', vec!['I', 'L']),
        ('U', vec!['C']),
        ('O', vec!['K']),
    ]
}

/// Classify a base alphabet (case-insensitive) — `ts/iupac.ts:detectAlphabetKind`.
pub fn detect_alphabet_kind(base_alph: &[String]) -> AlphabetKind {
    let up: Vec<String> = base_alph.iter().map(|s| s.to_uppercase()).collect();
    let set: HashSet<String> = up.iter().cloned().collect();
    if up.len() == 4 && STANDARD_DNA.iter().all(|c| set.contains(&c.to_string())) {
        return AlphabetKind::Dna;
    }
    if up.len() == 20 && STANDARD_AA.chars().all(|c| set.contains(&c.to_string())) {
        return AlphabetKind::Protein;
    }
    AlphabetKind::Other
}

/// The IUPAC degenerate codes applicable to a base alphabet, each as
/// (uppercase symbol, base-symbol indices) — `ts/iupac.ts:degenerateCodesFor`.
/// Only codes whose every constituent base resolves are kept; the full-wildcard
/// code (N/X/?) is always last.
pub fn degenerate_codes_for(base_alph: &[String]) -> Vec<(String, Vec<usize>)> {
    let kind = detect_alphabet_kind(base_alph);
    let all_base_idx: Vec<usize> = (0..base_alph.len()).collect();
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let table = match kind {
        AlphabetKind::Dna => iupac_dna(),
        AlphabetKind::Protein => iupac_protein(),
        AlphabetKind::Other => Vec::new(),
    };
    for (sym, bases) in &table {
        let s = sym.to_string();
        if seen.contains(&s) {
            continue;
        }
        let idx: Vec<i64> = bases
            .iter()
            .map(|c| index_of_residue(base_alph, &c.to_string()))
            .collect();
        if idx.iter().any(|&i| i < 0) {
            continue; // base can't express this code
        }
        seen.insert(s.clone());
        out.push((s, idx.iter().map(|&i| i as usize).collect()));
    }
    // Full-wildcard symbol → every base state (reused if already present, e.g. DNA 'N').
    let wildcard_sym = match kind {
        AlphabetKind::Dna => 'N',
        AlphabetKind::Protein => 'X',
        AlphabetKind::Other => '?',
    }
    .to_string();
    if !seen.contains(&wildcard_sym) {
        out.push((wildcard_sym, all_base_idx));
    }
    out
}

/// Extended observed alphabet (`ts/iupac.ts:ExtendedAlphabet`).  `expansion` is
/// insertion-ordered `(ext index, base indices)`, mirroring the JS `Map`.
pub struct ExtendedAlphabet {
    pub alphabet: Alphabet,
    pub base_size: usize,
    pub expansion: Vec<(usize, Vec<usize>)>,
    pub wildcard_index: usize,
    pub kind: AlphabetKind,
}

/// Build the extended observed alphabet — `ts/iupac.ts:extendedObservedAlphabet`.
/// Multi-char-token alphabets (codons) are degeneracy-free: base tokens + one
/// synthetic `'?'` wildcard.
pub fn extended_observed_alphabet(base_alph: &[String]) -> ExtendedAlphabet {
    // Multi-char-token branch (codons): no IUPAC degeneracy.
    if base_alph.iter().any(|t| t.chars().count() != 1) {
        let mut alphabet: Alphabet = base_alph.to_vec();
        let mut expansion: Vec<(usize, Vec<usize>)> =
            (0..base_alph.len()).map(|i| (i, vec![i])).collect();
        let wildcard_index = alphabet.len();
        alphabet.push("?".to_string()); // never collides — no codon is '?'
        expansion.push((wildcard_index, (0..base_alph.len()).collect()));
        return ExtendedAlphabet {
            alphabet,
            base_size: base_alph.len(),
            expansion,
            wildcard_index,
            kind: AlphabetKind::Other,
        };
    }
    let codes = degenerate_codes_for(base_alph);
    let mut alphabet: Alphabet = base_alph.to_vec();
    let mut expansion: Vec<(usize, Vec<usize>)> =
        (0..base_alph.len()).map(|i| (i, vec![i])).collect();
    let kind = detect_alphabet_kind(base_alph);
    let wildcard_sym = match kind {
        AlphabetKind::Dna => 'N',
        AlphabetKind::Protein => 'X',
        AlphabetKind::Other => '?',
    }
    .to_string();
    let mut wildcard_index: i64 = -1;
    for (sym, base_idx) in &codes {
        let idx = alphabet.len();
        alphabet.push(sym.clone());
        expansion.push((idx, base_idx.clone()));
        if *sym == wildcard_sym {
            wildcard_index = idx as i64;
        }
    }
    if wildcard_index < 0 {
        // Defensive: ensure a wildcard always exists (matches the TS fallback).
        let idx = alphabet.len();
        alphabet.push(wildcard_sym);
        expansion.push((idx, (0..base_alph.len()).collect()));
        wildcard_index = idx as i64;
    }
    ExtendedAlphabet {
        alphabet,
        base_size: base_alph.len(),
        expansion,
        wildcard_index: wildcard_index as usize,
        kind,
    }
}

/// Decode a single input symbol to an index against an extended alphabet
/// (`ts/iupac.ts:decodeResidue`).  Gap chars return -1 (or the wildcard index
/// when `gaps_as_missing`).  Unknown symbols throw in `Strict`, else map to the
/// wildcard.  Case-insensitive.
pub fn decode_residue(
    c: &str,
    ext: &ExtendedAlphabet,
    mode: InputTolerance,
    gaps_as_missing: bool,
) -> Result<i64, String> {
    // `isGapChar(c)` in TS is `gapChars.has(c)` on the whole string — true only
    // for a single gap character (the central set holds single chars).
    if c.chars().count() == 1 && is_gap_char(c.chars().next().unwrap(), &DEFAULT_GAP_CHARS) {
        return Ok(if gaps_as_missing {
            ext.wildcard_index as i64
        } else {
            -1
        });
    }
    let idx = index_of_residue(&ext.alphabet, c);
    if idx >= 0 {
        return Ok(idx);
    }
    match mode {
        InputTolerance::Strict => Err(format!(
            "Unknown residue '{}' not in alphabet '{}' (run without --strict-input to decode \
             unknown characters as wildcards)",
            c,
            ext.alphabet.join("")
        )),
        InputTolerance::Lenient => Ok(ext.wildcard_index as i64),
    }
}

/// Build the observed→augmented map for the SINGLE-CLASS identity mapping
/// (`felsenstein.ts:buildObservationMap` over `createDummyAlphabetMapping`):
/// `{i:[i]}` for base symbols, extended with the IUPAC degenerate keys whose
/// value is the union of their constituent bases' augmented states (`[b]`).
/// Returned as insertion-ordered entries.
pub fn build_observation_map_single_class(base_alph: &[String]) -> Vec<(usize, Vec<usize>)> {
    let ext = extended_observed_alphabet(base_alph);
    // invertObservedSym(identity, base_size) = {i:[i]}
    let mut base_map: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in 0..ext.base_size {
        base_map.insert(i, vec![i]);
        out.push((i, vec![i]));
    }
    for (ext_idx, base_idxs) in &ext.expansion {
        if *ext_idx < ext.base_size {
            continue; // base symbols already present
        }
        let mut aug: Vec<usize> = Vec::new();
        for &b in base_idxs {
            if let Some(a) = base_map.get(&b) {
                aug.extend_from_slice(a);
            }
        }
        out.push((*ext_idx, aug));
    }
    out
}

/// Build the IUPAC observation-expansion CSR table `{offsets, flat}` for a
/// single-class base alphabet — byte-equal to
/// `felsenstein-wasm.ts:obsExpansionTableCSR` (the table the engine's
/// `ObsTable`/`light_up` consumes).  `flat[offsets[o]..offsets[o+1]]` is the
/// set of augmented states observed symbol `o` lights up.
pub fn obs_expansion_table_csr(base_alph: &[String]) -> (Vec<u32>, Vec<u32>) {
    let map: HashMap<usize, Vec<usize>> = build_observation_map_single_class(base_alph)
        .into_iter()
        .collect();
    let max_obs = map.keys().copied().max().unwrap_or(0);
    let mut offsets = vec![0u32; max_obs + 2];
    let mut flat: Vec<u32> = Vec::new();
    for o in 0..=max_obs {
        offsets[o] = flat.len() as u32;
        if let Some(augs) = map.get(&o) {
            for &a in augs {
                flat.push(a as u32);
            }
        }
    }
    offsets[max_obs + 1] = flat.len() as u32;
    (offsets, flat)
}

/// Build the gaps-as-missing observation-expansion CSR for a C-class folded rate MIXTURE (+Γ/+I/+I+Γ):
/// replicate the single-class table over `c` block-diagonal rate classes (per-class block size `a` = the
/// BASE alphabet length) — observed index `o`'s base-state set `S_o` → `{s + k·a : k∈0..c, s∈S_o}`, the
/// full C·A augmented states a leaf residue lights (the SAME residue in every class, including the
/// invariant block).  Byte-EQUAL (as a lit-state SET) to TS `obsExpansionTableCSR(mix.sub)` run on the
/// blocky C·A matrix — the engine's `light_up` table branch uses `flat` verbatim (no broadcast), so under
/// a mixture the table MUST be pre-expanded.  Flat ORDER is likelihood-irrelevant (`light_up` sets each
/// aug state to 1 — a 0/1 CLV, order-independent); c-outer here.  `c <= 1` ⇒ the single-class table
/// (BYTE-IDENTICAL to [`obs_expansion_table_csr`]).
pub fn obs_expansion_table_csr_mixture(base_alph: &[String], c: usize) -> (Vec<u32>, Vec<u32>) {
    let (offsets, flat) = obs_expansion_table_csr(base_alph);
    if c <= 1 {
        return (offsets, flat);
    }
    let a = base_alph.len() as u32; // per-class block size (base alphabet; mixture aug states are k·A + s)
    let max_obs = offsets.len().saturating_sub(2); // offsets has max_obs + 2 entries
    let mut new_offsets = vec![0u32; offsets.len()];
    let mut new_flat: Vec<u32> = Vec::with_capacity(flat.len() * c);
    for o in 0..=max_obs {
        new_offsets[o] = new_flat.len() as u32;
        let (s, e) = (offsets[o] as usize, offsets[o + 1] as usize);
        for k in 0..c as u32 {
            for &base in &flat[s..e] {
                new_flat.push(base + k * a);
            }
        }
    }
    new_offsets[max_obs + 1] = new_flat.len() as u32;
    (new_offsets, new_flat)
}

// ============================================================================
// I5.2 gate — parity vs the TS-emitted fixture (make-or-break: CSR bytes).
// Fixture generated by scratchpad/gen-i5-fixtures.mts.
// ============================================================================
#[cfg(test)]
mod i5_2_tests {
    use super::*;
    use serde_json::Value;

    const FIXTURE: &str = include_str!("testdata/i5_iupac_fixture.json");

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
    fn u32_vec(v: &Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as u32)
            .collect()
    }

    /// THE make-or-break gate: Rust CSR {offsets, flat} == TS obsExpansionTableCSR.
    #[test]
    fn csr_table_parity() {
        for case in fixture()["csr"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let alph = str_vec(&case["alphabet"]);
            let (offsets, flat) = obs_expansion_table_csr(&alph);
            assert_eq!(offsets, u32_vec(&case["offsets"]), "CSR offsets [{name}]");
            assert_eq!(flat, u32_vec(&case["flat"]), "CSR flat [{name}]");
        }
    }

    #[test]
    fn extended_alphabet_parity() {
        for case in fixture()["extendedAlphabet"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let base = str_vec(&case["alphabet"])[..case["baseSize"].as_u64().unwrap() as usize]
                .to_vec();
            let ext = extended_observed_alphabet(&base);
            assert_eq!(ext.alphabet, str_vec(&case["alphabet"]), "ext.alphabet [{name}]");
            assert_eq!(
                ext.base_size,
                case["baseSize"].as_u64().unwrap() as usize,
                "ext.base_size [{name}]"
            );
            assert_eq!(
                ext.wildcard_index,
                case["wildcardIndex"].as_u64().unwrap() as usize,
                "ext.wildcard_index [{name}]"
            );
            assert_eq!(ext.kind.as_str(), case["kind"].as_str().unwrap(), "ext.kind [{name}]");
            let expected_exp: Vec<(usize, Vec<usize>)> = case["expansion"]
                .as_array()
                .unwrap()
                .iter()
                .map(|pair| {
                    let arr = pair.as_array().unwrap();
                    let k = arr[0].as_u64().unwrap() as usize;
                    let v = arr[1]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|n| n.as_u64().unwrap() as usize)
                        .collect();
                    (k, v)
                })
                .collect();
            assert_eq!(ext.expansion, expected_exp, "ext.expansion [{name}]");
        }
    }

    #[test]
    fn decode_residue_parity() {
        // Base alphabets keyed by name, taken from the CSR fixture entries.
        let mut base_by_name: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for case in fixture()["csr"].as_array().unwrap() {
            base_by_name.insert(
                case["name"].as_str().unwrap().to_string(),
                str_vec(&case["alphabet"]),
            );
        }
        let mut ext_by_name: std::collections::HashMap<String, ExtendedAlphabet> =
            std::collections::HashMap::new();
        for (name, base) in &base_by_name {
            ext_by_name.insert(name.clone(), extended_observed_alphabet(base));
        }
        for case in fixture()["decodeResidue"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let c = case["c"].as_str().unwrap();
            let mode = match case["mode"].as_str().unwrap() {
                "strict" => InputTolerance::Strict,
                "lenient" => InputTolerance::Lenient,
                other => panic!("bad mode {other}"),
            };
            let gaps_as_missing = case["gapsAsMissing"].as_bool().unwrap();
            let ext = &ext_by_name[name];
            let got = decode_residue(c, ext, mode, gaps_as_missing);
            if case["throws"].as_bool().unwrap_or(false) {
                assert!(
                    got.is_err(),
                    "expected throw: decodeResidue({c:?}, {name}, {mode:?}, gam={gaps_as_missing})"
                );
            } else {
                let expected = case["index"].as_i64().unwrap();
                assert_eq!(
                    got.unwrap(),
                    expected,
                    "decodeResidue({c:?}, {name}, {mode:?}, gam={gaps_as_missing})"
                );
            }
        }
    }
}
