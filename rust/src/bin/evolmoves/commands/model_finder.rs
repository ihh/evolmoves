//! `evolmoves model-finder`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::ModelFinder { input, ic, models, schemes, seq_type, gamma_categories, partition, emit_model, tsv, quiet } = cmd else { unreachable!() };
    use evolmoves::analysis::model_finder::{
        model_finder, model_finder_partitioned, render_model_finder_table, render_model_finder_tsv,
        render_partitioned, render_partitioned_tsv, winner_hint_json, partitioned_winner_hint_json,
        Ic, ModelFinderOptions, SeqType,
    };
    if !std::path::Path::new(&input).exists() {
        eprintln!("Error: alignment not found: {input}");
        exit(1);
    }
    let text = fs::read_to_string(&input)
        .unwrap_or_else(|e| { eprintln!("Error: read {input}: {e}"); exit(1) });
    let rows = evolmoves::analysis::msa_score::parse_gapped_msa(&text);
    if rows.len() < 3 {
        eprintln!("Error: need at least 3 sequences to fit a tree (got {}).", rows.len());
        exit(1);
    }
    let ic_parsed = Ic::parse(&ic).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    let models_parsed: Option<Vec<String>> = models.as_ref().map(|s| {
        s.split(',').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
    });
    // Rate schemes: 'base'|'none'|'-' → the no-suffix model.
    let schemes_parsed: Option<Vec<String>> = schemes.as_ref().map(|s| {
        s.split(',')
            .map(|t| {
                let t = t.trim();
                if t == "base" || t == "none" || t == "-" { String::new() } else { t.to_string() }
            })
            .collect()
    });
    let seq_type_parsed: Option<SeqType> = match seq_type.as_deref() {
        None => None,
        Some(s) => Some(SeqType::parse(s).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })),
    };
    let opts = ModelFinderOptions {
        models: models_parsed,
        rate_schemes: schemes_parsed,
        ic: ic_parsed,
        seq_type: seq_type_parsed,
        gamma_categories: Some(gamma_categories),
    };

    if let Some(spec) = partition.as_ref() {
        if !quiet {
            eprintln!("Fitting model menu PER partition on {} sequences (this can take a while)...", rows.len());
        }
        let pres = model_finder_partitioned(&rows, spec, &opts)
            .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
        if tsv {
            print!("{}", render_partitioned_tsv(&pres));
        } else {
            print!("{}", render_partitioned(&pres));
        }
        if let Some(file) = emit_model.as_ref() {
            fs::write(file, partitioned_winner_hint_json(&pres))
                .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
            if !quiet {
                eprintln!("Per-partition winner hints written to {file}");
            }
        }
        return;
    }

    if !quiet {
        eprintln!("Fitting model menu on {} sequences (this can take a while)...", rows.len());
    }
    let res = model_finder(&rows, &opts).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    if tsv {
        print!("{}", render_model_finder_tsv(&res));
    } else {
        print!("{}", render_model_finder_table(&res));
    }
    if let Some(file) = emit_model.as_ref() {
        fs::write(file, winner_hint_json(&res))
            .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
        if !quiet {
            eprintln!("Winner hint written to {file}");
        }
    }
}
