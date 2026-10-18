//! import-A: the sidecar-producing subset of `ts/io/beast-import.ts` — the alignment → `input.sto`
//! (Stockholm) + `extractTipData` → `dates.tsv` / `trait.tsv`.  The flag/tree-prior/model mapping
//! (`beastToEvolMoves`) + `buildRunManifest` → `manifest.json` + `validateComposition` are import-B
//! (deferred; the manifest embeds a wall-clock timestamp so it needs a normalized gate).
//!
//! Insertion order is reproduced exactly (the parser's ordered Vecs), so the emitted sidecars match
//! the TS CLI byte-for-byte on the example corpus.

use crate::beast_xml::ParsedBeastXml;
use crate::newick::js_number_to_string;

#[derive(Debug, Default)]
pub struct ImportSidecars {
    /// `input.sto` content (None iff no alignment with rows — TS writes a warning + no input file).
    pub input_sto: Option<String>,
    pub dates_tsv: Option<String>,
    pub trait_tsv: Option<String>,
    #[allow(dead_code)]
    pub trait_name: Option<String>,
}

/// Port of `ensureSemicolon`.
fn ensure_semicolon(nwk: &str) -> String {
    let t = nwk.trim();
    if t.ends_with(';') {
        t.to_string()
    } else {
        format!("{t};")
    }
}

/// Port of `toStockholm`.
fn to_stockholm(rows: &[(String, String)], newick: Option<&str>) -> String {
    let mut lines: Vec<String> = vec!["# STOCKHOLM 1.0".to_string()];
    if let Some(nwk) = newick {
        lines.push(format!("#=GF NH {}", ensure_semicolon(nwk)));
    }
    for (name, seq) in rows {
        lines.push(format!("{name}\t{seq}"));
    }
    lines.push("//".to_string());
    lines.join("\n") + "\n"
}

/// Port of the sidecar half of `beastToBuilderConfig` + `beastToEvolMoves` + `extractTipData`:
/// `input.sto` (first alignment with rows + the first `<newick>` starting tree) + the dates/trait TSVs.
pub fn beast_import_sidecars(parsed: &ParsedBeastXml) -> ImportSidecars {
    // ---- Starting tree: first newick, ensureSemicolon'd (beastToEvolMoves line 111). ----
    let starting_newick = parsed.newick_trees.first().map(|t| ensure_semicolon(t));

    // ---- input.sto: the FIRST alignment with rows (beastToBuilderConfig `find(a => a.rows.size>0)`). ----
    let aln = parsed.alignments.iter().find(|a| !a.rows.is_empty());
    let input_sto = aln.map(|a| to_stockholm(&a.rows, starting_newick.as_deref()));

    // ---- extractTipData: dates + the chosen discrete trait. ----
    let mut date_rows: Vec<String> = Vec::new();
    // traits: name → ordered [(taxon, value)] (insertion order over parsed.taxa).
    let mut traits: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for t in &parsed.taxa {
        if let Some(d) = t.date {
            date_rows.push(format!("{}\t{}", t.id, js_number_to_string(d)));
        }
        for (name, value) in &t.attrs {
            if let Some(entry) = traits.iter_mut().find(|(n, _)| n == name) {
                if let Some(tv) = entry.1.iter_mut().find(|(k, _)| k == &t.id) {
                    tv.1 = value.clone();
                } else {
                    entry.1.push((t.id.clone(), value.clone()));
                }
            } else {
                traits.push((name.clone(), vec![(t.id.clone(), value.clone())]));
            }
        }
    }
    let dates_tsv = if date_rows.is_empty() {
        None
    } else {
        Some(date_rows.join("\n") + "\n")
    };

    // Chosen trait: a preferred name if present, else the first-seen trait.
    let preferred = ["location", "deme", "host", "type", "region", "country"];
    let chosen = preferred
        .iter()
        .find(|p| traits.iter().any(|(n, _)| n == *p))
        .map(|s| s.to_string())
        .or_else(|| traits.first().map(|(n, _)| n.clone()));
    let (trait_tsv, trait_name) = match chosen {
        None => (None, None),
        Some(c) => {
            let rows = &traits.iter().find(|(n, _)| *n == c).unwrap().1;
            let s: Vec<String> = rows.iter().map(|(k, v)| format!("{k}\t{v}")).collect();
            (Some(s.join("\n") + "\n"), Some(c))
        }
    };

    ImportSidecars { input_sto, dates_tsv, trait_tsv, trait_name }
}
