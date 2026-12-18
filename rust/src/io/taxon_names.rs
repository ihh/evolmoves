//! Taxon-identifier safety check for input alignments — the port of `ts/io/taxon-names.ts`.
//!
//! ★★ **WHY THIS EXISTS, in the reference's own words:** prepared analyses embed a Newick tree
//! (`#=GF NH`) built from the input taxon names, the Newick writer emits names VERBATIM, and the
//! reader does not support quoted labels. A name containing a Newick metacharacter is therefore
//! re-read as tree syntax. Rather than quote or escape (which the parser cannot read back), such
//! names are REJECTED at ingest, with a message naming the offending identifier.
//!
//! ⛔⛔ **MEASURED 2026-12-18 — the native binary had no such check, and the result is an output
//! file the native's OWN parser cannot read, at exit 0.** On a tree-less Stockholm whose first row
//! is named `a:one`, the native exits 0 and writes
//! `#=GF NH (c:0.134…,e:0.134…,(a:one:0.0011…,d:0.304…)anc_4:0.020…)anc_5;` — and re-reading that
//! file fails with `parse_tree_and_msa: no branch length for edge (2,5)`, a message about an edge,
//! from a file the tool itself produced. ✔ The same round-trip FAILS for `:` `,` `(` `)` `;`.
//! ✔ The reference refuses all of them by name; ✔ the safe-name control passes on both tiers.
//!
//! ⚠ `]` and `[` are the interesting non-case: the native's Newick reader happens to TOLERATE them,
//! so that round trip succeeds. They are refused anyway, because the reference refuses them and
//! because the tolerance is a property of one parser rather than of the format — the file is still
//! not valid Newick for anything else that reads it.

/// Characters that are Newick syntax (plus the quote character, which the reader cannot parse).
///
/// ⚠ Transcribed from `ts/io/taxon-names.ts:NEWICK_METACHARACTERS`; the two are compared
/// character-for-character by `the_metacharacter_set_is_the_references`.
pub const NEWICK_METACHARACTERS: &str = "():,;[]'";

/// The first Newick-unsafe character in `name` (a metacharacter or whitespace), else `None`.
///
/// ⚠ Iterates `char`s, matching the reference's `for (const ch of name)` (which iterates code
/// POINTS, not UTF-16 units) — so an astral character is one step on both tiers.
pub fn newick_unsafe_char(name: &str) -> Option<char> {
    name.chars().find(|c| NEWICK_METACHARACTERS.contains(*c) || c.is_whitespace())
}

/// How the reference names a character in its message: `a space` / `whitespace` / `'x'`.
fn describe_char(c: char) -> String {
    if c == ' ' {
        "a space".to_string()
    } else if c.is_whitespace() {
        "whitespace".to_string()
    } else {
        format!("'{c}'")
    }
}

/// The reference's refusal message for `name`, VERBATIM, or `None` when the name is safe.
///
/// ⛔ Returned rather than printed so the caller owns the exit path: the `[[bin]]` has one `die`,
/// and the library must not call it. The wording is byte-for-byte the reference's
/// (`assertNewickSafeTaxonNames`), so a cross-tier gate can pin ONE needle against both tiers.
pub fn newick_unsafe_reason(name: &str) -> Option<String> {
    newick_unsafe_char(name).map(|ch| {
        format!(
            "Taxon identifier '{name}' contains {}, which is not allowed: identifiers are embedded \
             in a Newick tree, where the characters ( ) : , ; [ ] ' and whitespace are syntax. \
             Rename the sequence (e.g. replace those characters with _) and try again.",
            describe_char(ch)
        )
    })
}

/// The first offending name's reason, scanning in order, or `None` when every name is safe.
pub fn first_newick_unsafe_reason<'a>(
    names: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    names.into_iter().find_map(newick_unsafe_reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metacharacter_set_is_the_references() {
        // Transcribed from ts/io/taxon-names.ts. A character silently dropped here is a name the
        // reference refuses and the native accepts — the exact divergence this module closes.
        assert_eq!(NEWICK_METACHARACTERS, "():,;[]'");
    }

    #[test]
    fn every_metacharacter_and_whitespace_is_caught() {
        for c in NEWICK_METACHARACTERS.chars() {
            let n = format!("a{c}b");
            assert_eq!(newick_unsafe_char(&n), Some(c), "{n} slipped through");
        }
        for (n, want) in [("a b", ' '), ("a\tb", '\t'), ("a\nb", '\n')] {
            assert_eq!(newick_unsafe_char(n), Some(want));
        }
    }

    #[test]
    fn ordinary_names_are_safe() {
        // ⛔ NON-VACUITY: a predicate that rejected everything would pass the test above.
        for n in ["a", "seq_1", "HBB-HUMAN", "A.1.2", "taxon|db|42", "αβγ"] {
            assert_eq!(newick_unsafe_char(n), None, "{n} was refused and should not be");
        }
    }

    #[test]
    fn the_message_names_the_character_the_way_the_reference_does() {
        let m = newick_unsafe_reason("a:one").expect("':' is unsafe");
        assert!(m.contains("Taxon identifier 'a:one' contains ':'"), "{m}");
        assert!(m.contains("Rename the sequence"), "{m}");
        assert!(newick_unsafe_reason("a b").unwrap().contains("contains a space"));
        assert!(newick_unsafe_reason("a\tb").unwrap().contains("contains whitespace"));
        assert!(newick_unsafe_reason("safe").is_none());
    }

    #[test]
    fn the_scan_reports_the_first_offender_in_order() {
        let r = first_newick_unsafe_reason(["ok", "a,b", "c;d"]).expect("one is unsafe");
        assert!(r.contains("'a,b'"), "reported the wrong name: {r}");
        assert!(first_newick_unsafe_reason(["ok", "fine"]).is_none());
    }
}
