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

/// ★★ **W12 port of `ts/__tests__/iupac.test.ts` — the PROPERTIES, not a fixture.**
///
/// ⚠ The three tests in the module above (`csr_table_parity`, `extended_alphabet_parity`,
/// `decode_residue_parity`) are FIXTURE-driven: they compare against a JSON blob generated from the
/// TypeScript. That is the right shape for a cross-tier check and the WRONG shape for the executable
/// spec — after retirement they assert "still matches this frozen blob", which cannot say *why* any
/// entry is what it is. ⛔ A blob also cannot be read: nothing in it states that `U` decodes to `T` on
/// DNA but to `C` on protein, which is a modelling decision someone could plausibly "fix".
///
/// These carry the 11 assertion blocks of the TS suite directly. ⚠ The TS count is 11, not the 9 a
/// `grep -c 'test('` suggests — `it.each`/`test.each` blocks are missed by that, a trap worth knowing
/// for this whole workstream.
#[cfg(test)]
mod ts_iupac_suite_port {
    use super::*;

    fn dna() -> Vec<String> {
        "ACGT".chars().map(|c| c.to_string()).collect()
    }
    fn aa() -> Vec<String> {
        "ARNDCQEGHILKMFPSTWYV".chars().map(|c| c.to_string()).collect()
    }
    fn idx_of(ext: &ExtendedAlphabet, s: &str) -> usize {
        ext.alphabet.iter().position(|x| x == s).unwrap_or_else(|| panic!("{s} not in alphabet"))
    }
    /// Index of a BASE residue in the base alphabet — the TS suite's `indexOfResidue(AA, 'D')`.
    fn base_idx(alph: &[String], s: &str) -> usize {
        alph.iter().position(|x| x == s).unwrap_or_else(|| panic!("{s} not in base alphabet"))
    }
    fn expansion_of(ext: &ExtendedAlphabet, i: usize) -> Vec<usize> {
        ext.expansion.iter().find(|(k, _)| *k == i).map(|(_, v)| v.clone()).expect("expansion")
    }

    /// TS block 1 — `detectAlphabetKind` classifies DNA / protein / other, case-insensitively.
    #[test]
    fn detect_alphabet_kind_classifies_dna_protein_and_other() {
        assert_eq!(detect_alphabet_kind(&dna()), AlphabetKind::Dna);
        let lower: Vec<String> = "acgt".chars().map(|c| c.to_string()).collect();
        assert_eq!(detect_alphabet_kind(&lower), AlphabetKind::Dna, "must be case-insensitive");
        assert_eq!(detect_alphabet_kind(&aa()), AlphabetKind::Protein);
        let lower_aa: Vec<String> = "arndcqeghilkmfpstwyv".chars().map(|c| c.to_string()).collect();
        assert_eq!(detect_alphabet_kind(&lower_aa), AlphabetKind::Protein);
        let other: Vec<String> = ["X", "Y", "Z"].iter().map(|s| s.to_string()).collect();
        assert_eq!(detect_alphabet_kind(&other), AlphabetKind::Other);
    }

    /// TS blocks 2-4 — the DNA extended alphabet: base symbols first with identity expansion, the
    /// IUPAC codes' base sets, and the wildcard.
    #[test]
    fn dna_extended_alphabet_keeps_bases_first_and_expands_iupac_codes() {
        let ext = extended_observed_alphabet(&dna());
        assert_eq!(ext.base_size, 4);
        assert_eq!(ext.kind, AlphabetKind::Dna);
        assert_eq!(ext.alphabet[..4].to_vec(), dna(), "base symbols must come first, in order");
        for i in 0..4 {
            assert_eq!(expansion_of(&ext, i), vec![i], "base {i} must expand to itself");
        }

        // ⛔ The exact base SETS, not just "some expansion exists". R is a purine (A,G) and Y a
        //    pyrimidine (C,T); swapping them is a silent modelling error no shape check would catch.
        assert_eq!(expansion_of(&ext, idx_of(&ext, "R")), vec![0, 2], "R = A,G (purine)");
        assert_eq!(expansion_of(&ext, idx_of(&ext, "Y")), vec![1, 3], "Y = C,T (pyrimidine)");
        let mut n = expansion_of(&ext, idx_of(&ext, "N"));
        n.sort();
        assert_eq!(n, vec![0, 1, 2, 3], "N covers every base");
        // ⚠ On DNA, `U` is uracil ⇒ THYMINE, a single base — not a degeneracy. On protein the same
        //    letter is selenocysteine ⇒ C (below). One letter, two meanings, decided by alphabet.
        assert_eq!(expansion_of(&ext, idx_of(&ext, "U")), vec![3], "U -> T on DNA");

        assert_eq!(ext.alphabet[ext.wildcard_index], "N", "the DNA wildcard is N");
        let mut w = expansion_of(&ext, ext.wildcard_index);
        w.sort();
        assert_eq!(w, vec![0, 1, 2, 3]);
    }

    /// TS blocks 5-6 — the protein extended alphabet: the three two-way ambiguities, the wildcard,
    /// and the two nearest-standard substitutions.
    #[test]
    fn protein_extended_alphabet_has_bzj_ambiguity_and_nearest_standard_u_and_o() {
        let a = aa();
        let ext = extended_observed_alphabet(&a);
        assert_eq!(ext.kind, AlphabetKind::Protein);
        assert_eq!(
            expansion_of(&ext, idx_of(&ext, "B")),
            vec![base_idx(&a, "D"), base_idx(&a, "N")],
            "B = aspartate or asparagine"
        );
        assert_eq!(
            expansion_of(&ext, idx_of(&ext, "Z")),
            vec![base_idx(&a, "E"), base_idx(&a, "Q")],
            "Z = glutamate or glutamine"
        );
        assert_eq!(
            expansion_of(&ext, idx_of(&ext, "J")),
            vec![base_idx(&a, "I"), base_idx(&a, "L")],
            "J = isoleucine or leucine"
        );
        assert_eq!(ext.alphabet[ext.wildcard_index], "X", "the protein wildcard is X");
        assert_eq!(expansion_of(&ext, ext.wildcard_index).len(), 20);

        // ⚠ NEAREST-STANDARD, not ambiguity: U (selenocysteine) and O (pyrrolysine) are real residues
        //    with no standard-20 slot, so each maps to ONE substitute — a single-element expansion,
        //    which is why asserting the exact vector matters rather than just its membership.
        assert_eq!(expansion_of(&ext, idx_of(&ext, "U")), vec![base_idx(&a, "C")], "U -> C");
        assert_eq!(expansion_of(&ext, idx_of(&ext, "O")), vec![base_idx(&a, "K")], "O -> K");
    }

    /// TS blocks 7-10 — `decodeResidue`: gaps, case-insensitive bases, degenerate codes, and the
    /// lenient/strict split on an unknown symbol.
    #[test]
    fn decode_residue_handles_gaps_case_degeneracy_and_the_strict_split() {
        let ext = extended_observed_alphabet(&dna());
        let lenient = |c: &str| decode_residue(c, &ext, InputTolerance::Lenient, false);

        // Every CENTRAL gap character, not just '-'. ⛔ `.` is the standard Stockholm/Pfam insert gap
        //    and `~` appears in aligned FASTA; treating only '-' as a gap is a measured past defect.
        for g in DEFAULT_GAP_CHARS {
            assert_eq!(lenient(&g.to_string()).unwrap(), -1, "gap {g:?} must decode to -1");
        }
        assert!(DEFAULT_GAP_CHARS.len() >= 3, "the gap set shrank — this loop is weaker than it reads");

        assert_eq!(lenient("A").unwrap(), 0);
        assert_eq!(lenient("a").unwrap(), 0, "decoding is case-insensitive");
        assert_eq!(lenient("t").unwrap(), 3);

        assert_eq!(lenient("R").unwrap(), idx_of(&ext, "R") as i64, "a code decodes to its OWN index");
        assert_eq!(lenient("n").unwrap(), ext.wildcard_index as i64);

        // ⛔ The lenient/strict split. `Z` is a PROTEIN code, so on DNA it is unknown — the case a
        //    reader is most likely to get wrong, since the letter exists in the other alphabet.
        assert_eq!(lenient("Z").unwrap(), ext.wildcard_index as i64, "unknown -> wildcard when lenient");
        assert_eq!(lenient("@").unwrap(), ext.wildcard_index as i64);
        for bad in ["Z", "@"] {
            let e = decode_residue(bad, &ext, InputTolerance::Strict, false)
                .expect_err("strict mode must REFUSE an unknown residue");
            assert!(e.contains("Unknown residue"), "strict refusal must name the cause: {e}");
            assert!(e.contains(bad), "strict refusal must name the offending symbol: {e}");
        }
    }

    /// TS block 11 — `degenerateCodesFor` omits codes the base alphabet cannot express.
    #[test]
    fn degenerate_codes_are_omitted_when_the_base_alphabet_cannot_express_them() {
        // A 2-symbol toy alphabet is neither DNA nor protein, so NO IUPAC code applies and only the
        // synthetic full-wildcard survives. ⛔ This is the guard against emitting a code whose
        // constituent bases do not exist — an expansion into an out-of-range index.
        let toy: Vec<String> = ["A", "C"].iter().map(|s| s.to_string()).collect();
        let codes = degenerate_codes_for(&toy);
        assert_eq!(codes.len(), 1, "only the wildcard applies to a 2-symbol alphabet: {codes:?}");
        assert_eq!(codes[0].0, "?", "the synthetic wildcard symbol");
        assert_eq!(codes[0].1, vec![0, 1], "and it covers both bases");

        // NON-VACUITY: a real alphabet must yield MANY codes, else the assertion above would pass for
        // a `degenerate_codes_for` that had simply stopped working.
        assert!(degenerate_codes_for(&dna()).len() > 5, "DNA must still carry its IUPAC codes");
    }
}
