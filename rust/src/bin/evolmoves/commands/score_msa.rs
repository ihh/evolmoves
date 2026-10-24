//! `evolmoves score-msa`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::ScoreMsa { test, reference, tsv, core_blocks, quiet } = cmd else { unreachable!() };
    // Error messages match the TS handler EXACTLY (ts/cli/evolmoves.ts:2497-2557) — NO "evolmoves:"
    // prefix (that is the mcmc-path die()), plain `Error: …` + exit 1.
    for (label, p) in [("Test", &test), ("Reference", &reference)] {
        if !std::path::Path::new(p).exists() {
            eprintln!("Error: {label} alignment not found: {p}");
            exit(1);
        }
    }
    let test_text = fs::read_to_string(&test).unwrap_or_else(|_| { eprintln!("Error: Test alignment not found: {test}"); exit(1) });
    let ref_text = fs::read_to_string(&reference).unwrap_or_else(|_| { eprintln!("Error: Reference alignment not found: {reference}"); exit(1) });
    let test_rows = evolmoves::analysis::msa_score::parse_gapped_msa(&test_text);
    let ref_rows = evolmoves::analysis::msa_score::parse_gapped_msa(&ref_text);
    if test_rows.is_empty() {
        eprintln!("Error: no sequences parsed from test alignment: {test}");
        exit(1);
    }
    if ref_rows.is_empty() {
        eprintln!("Error: no sequences parsed from reference alignment: {reference}");
        exit(1);
    }
    let score = match evolmoves::analysis::msa_score::score_msa(&test_rows, &ref_rows, core_blocks) {
        Ok(s) => s,
        Err(msg) => { eprintln!("Error: {msg}"); exit(1); }
    };
    if score.common_taxa.is_empty() {
        eprintln!("Error: the test and reference alignments share no taxon names; nothing to score.");
        exit(1);
    }
    // fmt = TS `x.toFixed(4)` for finite, else 'n/a'.  Rust {:.4} == JS toFixed(4) for these ratio
    // values (ties at the 5th decimal are measure-zero for integer/integer).  The count fields
    // (refPairs/testPairs/sharedPairs) are integer-valued f64 ⇒ JS `String(n)` = the integer.
    let fmt = |x: f64| -> String { if x.is_finite() { format!("{x:.4}") } else { "n/a".to_string() } };
    let ic = |x: f64| -> i64 { x as i64 };
    if tsv {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            fmt(score.sps), fmt(score.precision), fmt(score.tcs),
            ic(score.ref_pairs), ic(score.test_pairs), ic(score.shared_pairs),
            score.ref_cols, score.matched_cols, score.common_taxa.len()
        );
    } else {
        if !quiet && (!score.test_only_taxa.is_empty() || !score.ref_only_taxa.is_empty()) {
            let mut w = format!("Scoring {} common taxa", score.common_taxa.len());
            if !score.test_only_taxa.is_empty() {
                w.push_str(&format!("; {} test-only (ignored): {}", score.test_only_taxa.len(), score.test_only_taxa.join(", ")));
            }
            if !score.ref_only_taxa.is_empty() {
                w.push_str(&format!("; {} reference-only (ignored): {}", score.ref_only_taxa.len(), score.ref_only_taxa.join(", ")));
            }
            eprintln!("{w}");
        }
        let mut o = String::new();
        if core_blocks {
            o.push_str("scope:                      BAliBASE core blocks only (upper-case reference residues)\n");
        }
        o.push_str(&format!("SPS (sum-of-pairs recall):  {}   ({}/{} reference residue-pairs recovered)\n", fmt(score.sps), ic(score.shared_pairs), ic(score.ref_pairs)));
        o.push_str(&format!("precision (modeler):        {}   ({}/{} test residue-pairs correct)\n", fmt(score.precision), ic(score.shared_pairs), ic(score.test_pairs)));
        o.push_str(&format!("TCS (total-column score):   {}   ({}/{} reference columns recovered)\n", fmt(score.tcs), score.matched_cols, score.ref_cols));
        o.push_str(&format!("common taxa scored:         {}\n", score.common_taxa.len()));
        print!("{o}");
    }
}
