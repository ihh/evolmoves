//! `evolmoves init`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Init {
        input, model, output, newick, seed, tau_init, posterior_threshold, gap_factor,
        newton_iters, pair_strategy, aligner, top_k_factor, match_prob_threshold, quiet,
    } = cmd else { unreachable!() };
    use evolmoves::engine::history_to_stockholm;
    use evolmoves::fsa::pair_selection::Strategy;
    use evolmoves::fsa::pipeline::{
        encode_with_gaps, initial_alignment_pipeline, is_aligned, parse_fasta, Aligner,
        FsaModelParams, PipelineInput, PresupTree,
    };
    use evolmoves::io::load_model_dense_json;
    use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
    // Existence checks — input, model, newick (TS order + messages).
    if !std::path::Path::new(&input).exists() {
        eprintln!("Error: Input FASTA not found: {input}");
        exit(1);
    }
    if !std::path::Path::new(&model).exists() {
        eprintln!("Error: Model file not found: {model}");
        exit(1);
    }
    if let Some(nw) = &newick {
        if !std::path::Path::new(nw).exists() {
            eprintln!("Error: Newick file not found: {nw}");
            exit(1);
        }
    }
    // A C-mixture PROFILE-MIXTURE `-m` is refused BY NAME: the FSA pipeline below consumes the dense
    // (Q, π, λ, μ, r), and the per-class (Q_c, π_c) generator seam is unported (the "mixture
    // getRepresentativeDense" deferral noted just below).  Without this the file fell through to
    // `load_model_dense_json`'s `missing 'subrate'/'submat'` — a MISDIAGNOSIS (the keys are per-class,
    // not missing) for a configuration the TS CLI actually runs.
    refuse_profile_mixture_dense_only(&model, "-m", "init");
    let model_text = fs::read_to_string(&model)
        .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
    let (alphabet, q_flat, pi, lambda, mu, r) = load_model_dense_json(&model_text)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    // DEFERRED-BY-NAME: multi-char (codon) alphabet init + IUPAC-collapse tolerant decode +
    // the mixture `getRepresentativeDense` model path (dense single-class model only here).
    if alphabet.iter().any(|t| t.chars().count() != 1) {
        eprintln!("Error: codon/multi-char-alphabet init is DEFERRED-BY-NAME in the native port");
        exit(1);
    }
    let a = pi.len();
    let qsub: Vec<Vec<f64>> = (0..a).map(|i| q_flat[i * a..(i + 1) * a].to_vec()).collect();

    let aligner_kind = match aligner.as_str() {
        "fsa" => Aligner::Fsa,
        "viterbi-sl" => Aligner::ViterbiSl,
        "profile-nj" => Aligner::ProfileNj,
        other => {
            eprintln!("Error: --aligner must be one of fsa | viterbi-sl | profile-nj (got '{other}')");
            exit(1);
        }
    };
    let strategy = match pair_strategy.as_str() {
        "full" => Strategy::Full,
        "erdos_renyi" => Strategy::ErdosRenyi,
        "auto" => Strategy::Auto,
        other => {
            eprintln!("Error: --pair-strategy must be full | erdos_renyi | auto (got '{other}')");
            exit(1);
        }
    };

    if !quiet {
        eprintln!("Parsing input FASTA...");
    }
    let fasta_text = fs::read_to_string(&input)
        .unwrap_or_else(|e| { eprintln!("Error: read input {input}: {e}"); exit(1) });
    let fasta = parse_fasta(&fasta_text);
    if fasta.names.is_empty() {
        eprintln!("Error: no sequences found in FASTA input");
        exit(1);
    }

    let aligned = is_aligned(&fasta.seqs);
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    let mut presup_msa: Option<(Vec<Vec<u32>>, u32)> = None;
    if aligned {
        if !quiet {
            eprintln!("Input is pre-aligned — skipping sequence annealing (step A)");
        }
        let mut col_assignments: Vec<Vec<u32>> = Vec::new();
        let mut n_cols: u32 = 0;
        for s in &fasta.seqs {
            let (residues, col_map) = encode_with_gaps(s, &alphabet)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            sequences.push(residues);
            col_assignments.push(col_map);
            let cols = s.chars().count() as u32;
            if cols > n_cols {
                n_cols = cols;
            }
        }
        presup_msa = Some((col_assignments, n_cols));
    } else {
        for s in &fasta.seqs {
            let (residues, _col_map) = encode_with_gaps(s, &alphabet)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            sequences.push(residues);
        }
    }

    let presup_tree: Option<PresupTree> = match &newick {
        Some(nw) => {
            if !quiet {
                eprintln!("Loading tree (skipping BioNJ)");
            }
            let nw_text = fs::read_to_string(nw)
                .unwrap_or_else(|e| { eprintln!("Error: read newick {nw}: {e}"); exit(1) });
            let clean = strip_newick_metadata(&nw_text)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let parsed = parse_newick(&clean);
            // CO-10 (#38): map input sequences to tree leaves BY NAME (not parse-order position) —
            // renumber so leaf names[i] = node i.  Rejects dup/missing/extra/unary (matches TS).
            let (tree, branch_length, node_names) =
                relabel_tree_to_input_order(&parsed.tree, &parsed.branch_lengths, &parsed.node_names, &fasta.names)
                    .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            Some(PresupTree { tree, branch_length, node_names })
        }
        None => None,
    };

    let input_pl = PipelineInput {
        sequences: &sequences,
        names: &fasta.names,
        params: FsaModelParams { lambda, mu, r, qsub, pi },
        presup_msa,
        presup_tree,
        tau_init,
        posterior_threshold,
        n_newton_iters: newton_iters,
        pair_strategy: strategy,
        aligner: aligner_kind,
        gap_factor,
        top_k_factor,
        match_prob_threshold,
        seed,
    };
    let out = initial_alignment_pipeline(&input_pl);
    if !quiet {
        eprintln!("Done. Tree has {} branches; MSA has {} columns", out.n_branches, out.n_cols);
    }
    let sto = history_to_stockholm(&out.history, &alphabet, &out.names, '-', '*', &[]);
    match output {
        Some(path) => {
            fs::write(&path, &sto).unwrap_or_else(|e| { eprintln!("Error: write {path}: {e}"); exit(1) });
            if !quiet {
                eprintln!("Output written to {path}");
            }
        }
        None => {
            print!("{sto}");
        }
    }
}
