//! `evolmoves consensus-tree`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::ConsensusTree { input, model, output, quiet } = cmd else { unreachable!() };
    use evolmoves::analysis::consensus::{max_clade_credibility, render_tree_annotator_nexus, MccSample};

    use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
    use evolmoves::tree::parse_branch;
    // Existence checks — input FIRST, then model (TS order + messages).
    if !std::path::Path::new(&input).exists() {
        eprintln!("Error: Input trace not found: {input}");
        exit(1);
    }
    if !std::path::Path::new(&model).exists() {
        eprintln!("Error: Model file not found: {model}");
        exit(1);
    }
    // TS loads the model (for its alphabet); MCC itself is tree-only, so we validate + discard.
    // ★ Via `model_file_alphabet`, NOT `load_model_dense_json` directly: a C-mixture PROFILE-MIXTURE file
    // keeps `subrate`/`rootprob` PER CLASS, so the dense loader bailed on a "missing 'subrate'/'submat'"
    // that is not actually missing — narrowing a configuration TS runs (its `loadModel` branches to
    // `blockyRateMatrixFromJSON`).  This consumer never touches the generator, so the alphabet is enough.
    let model_text = fs::read_to_string(&model)
        .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
    let _ = model_file_alphabet(&model, &model_text)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    // Posterior trace → per-record MccSample (tree Newick-parse order + branch lengths + names).
    let trace_text = fs::read_to_string(&input)
        .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
    let records = split_stockholm_records(&trace_text);
    if records.is_empty() {
        eprintln!("Error: no Stockholm records found in input");
        exit(1);
    }
    if !quiet {
        eprintln!("Loaded {} posterior samples", records.len());
    }
    let mut samples: Vec<MccSample> = Vec::with_capacity(records.len());
    for rec in &records {
        let nh = extract_nh_newick(rec)
            .unwrap_or_else(|| { eprintln!("Error: No #=GF NH line found"); exit(1) });
        let clean = strip_newick_metadata(&nh)
            .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
        let parsed = parse_newick(&clean);
        let ordered_edges: Vec<[u32; 2]> = parsed
            .ordered_edges
            .iter()
            .map(|&bk| { let (lo, hi) = parse_branch(bk); [lo, hi] })
            .collect();
        let bl: Vec<(u32, u32, f64)> = parsed
            .branch_lengths
            .iter()
            .map(|(&bk, &l)| { let (lo, hi) = parse_branch(bk); (lo, hi, l) })
            .collect();
        samples.push(MccSample { ordered_edges, bl, names: parsed.node_names });
    }
    let result = max_clade_credibility(&samples);
    if !quiet {
        eprintln!(
            "MCC tree: clade-credibility {:.4}, {} internal clades",
            result.score, result.n_internal_clades
        );
    }
    let title = format!(
        "MCC tree from {} posterior samples (clade-credibility {:.4})",
        records.len(), result.score
    );
    let nexus = render_tree_annotator_nexus(&result.rooted_newick, &title);
    if let Some(prefix) = output {
        fs::write(format!("{prefix}.nex"), &nexus)
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.nex: {e}"); exit(1) });
        fs::write(format!("{prefix}.nwk"), format!("{}\n", result.rooted_newick))
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.nwk: {e}"); exit(1) });
        fs::write(format!("{prefix}.clades.tsv"), &result.clades_tsv)
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.clades.tsv: {e}"); exit(1) });
        if !quiet {
            eprintln!("Wrote {prefix}.nex, {prefix}.nwk, {prefix}.clades.tsv");
        }
    } else {
        print!("{}\n", result.rooted_newick);
        if !quiet {
            eprint!("\n--- per-clade support ---\n{}", result.clades_tsv);
        }
    }
}
