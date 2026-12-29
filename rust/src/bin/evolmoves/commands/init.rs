//! `evolmoves init`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Init {
        input, model, output, newick, seed, tau_init, posterior_threshold, gap_factor,
        newton_iters, pair_strategy, aligner, top_k_factor, match_prob_threshold, strict_input, quiet,
    } = cmd else { unreachable!() };
    use evolmoves::engine::history_to_stockholm;
    use evolmoves::fsa::pair_selection::Strategy;
    use evolmoves::fsa::pipeline::{
        encode_with_gaps_tolerant, initial_alignment_pipeline, is_aligned, parse_fasta, Aligner,
        FsaModelParams, InitDecode, PipelineInput, PresupTree,
    };
    use evolmoves::iupac::{extended_observed_alphabet, InputTolerance};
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
    // ★★ A C-mixture PROFILE-MIXTURE `-m` IS SUPPORTED HERE (ported 2026-12-29) — the refusal that stood
    // at this line is LIFTED.  The FSA pipeline consumes ONE dense `(Q, π, λ, μ, r)`, and the reference
    // supplies it the same way: `ts/cli/evolmoves.ts:2572` reads `tkfParams.sub.getRepresentativeDense()`,
    // the class-weighted average `Σ_c w_c·Q_c` with class-marginal equilibrium.  ★ Its own comment records
    // WHY that indirection exists: reading `sub.getMatrix()` directly *"returned the full (C·A)
    // block-diagonal matrix + a length-(C·A) equilibrium, a size mismatch that crashed
    // `init -m lg-c10.json`"* — so the warm-start needs no mixture- or alphabet-specific special-casing,
    // only the representative.  ⚠ This is the WARM START, not a likelihood: the representative is a
    // deliberately lossy summary used to pick an initial alignment, and `mcmc` then scores the real
    // per-class mixture.  Matching the reference's choice of summary is the whole requirement.
    let model_text = fs::read_to_string(&model)
        .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
    let (alphabet, q_flat, pi, lambda, mu, r) = if is_profile_mixture_model(&model) {
        let m = load_cmixture_model_file(&model)
            .unwrap_or_else(|e| { eprintln!("Error: -m {model}: {e}"); exit(1) });
        let class_q = load_cmixture_class_q_raw(&model, "init -m <profile mixture>");
        let (q, pi_avg) = cmixture_representative_dense(&m, &class_q);
        let mv: serde_json::Value = serde_json::from_str(&model_text)
            .unwrap_or_else(|e| { eprintln!("Error: parse -m {model}: {e}"); exit(1) });
        let (lambda, mu, r) = read_model_indel_fields(&mv)
            .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
        (m.alphabet, q, pi_avg, lambda, mu, r)
    } else {
        load_model_dense_json(&model_text)
            .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })
    };
    // ★ The mixture `getRepresentativeDense` model path was DEFERRED-BY-NAME on this line until
    // 2026-12-29 and is now implemented above — see the note there.  Nothing in this list is a deferral
    // any more; it is kept as the record of two that were.
    //
    // ⚠ **"IUPAC-collapse tolerant decode" was in this list until 2026-11-25 and is now IMPLEMENTED**
    // (W6.A-5, see the two-part decode below).  An adversarial review found it still declared here —
    // in the very file that implements it — after the increment had retired the same stale claim in
    // the TEST HEADER and in `model.rs`.  ⇒ *a deferral list is only as honest as its least-recently-
    // read copy*; when a deferral is lifted, grep for every instance of its name, not just the one
    // the change happened to be editing.
    // ★★ MULTI-CHAR (CODON) ALPHABETS — PORTED 2026-12-22; the refusal that stood here is LIFTED.
    //    ✔ MEASURED: the reference RUNS `init -i <codon.fa> -m ecm-rest.json` (exit 0, 12 codon columns
    //    from 36 nucleotides), so this was a declared capability NARROWING, not a missing feature.
    //    ★ The blocker was the warm-start INGEST and nothing else: the aligners index `a = pi.len()`
    //    (already 61 and alphabet-agnostic) and the full ECM Q was already loaded — only
    //    `encode_with_gaps_tolerant` walked CHARACTERS where the reference's `tolerantInput` walks
    //    fixed-width TOKENS.  It now takes the width, and width 1 is the identical path.
    let token_width = evolmoves::sequence::alphabet_token_width(&alphabet)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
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

    // ★ **W6.A-5 — the TOLERANT two-part decode.**  Before this, `init` indexed the BASE alphabet
    // directly and died *"Symbol 'X' not in alphabet …"* on any degenerate or unknown character —
    // ✔ MEASURED, while the reference RUNS the same input and writes the code through.  So the native
    // `init` was STRICTER than the reference's DEFAULT: a capability narrowing, and adding
    // `--strict-input` alone would have made the flag a no-op (the shape W6.A-3 had just repaired).
    //
    // The pipeline sees `Collapsed` (a degenerate code → its first base, because the FSA stages index
    // an A×A matrix); the WRITER sees `Observed` (the extended index kept), restored below.  Both runs
    // make the same gap/skip decisions, so they are positionally parallel by construction.
    let ext = extended_observed_alphabet(&alphabet);
    let mode = if strict_input { InputTolerance::Strict } else { InputTolerance::Lenient };
    let aligned = is_aligned(&fasta.seqs);
    let mut sequences: Vec<Vec<u32>> = Vec::new();
    let mut observed_seqs: Vec<Vec<u32>> = Vec::new();
    let mut presup_msa: Option<(Vec<Vec<u32>>, u32)> = None;
    if aligned {
        if !quiet {
            eprintln!("Input is pre-aligned — skipping sequence annealing (step A)");
        }
        let mut col_assignments: Vec<Vec<u32>> = Vec::new();
        let mut n_cols: u32 = 0;
        for s in &fasta.seqs {
            let (residues, col_map) = encode_with_gaps_tolerant(s, &ext, mode, InitDecode::Collapsed, token_width)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let (observed, _) = encode_with_gaps_tolerant(s, &ext, mode, InitDecode::Observed, token_width)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            sequences.push(residues);
            observed_seqs.push(observed);
            col_assignments.push(col_map);
            let cols = s.chars().count() as u32;
            if cols > n_cols {
                n_cols = cols;
            }
        }
        presup_msa = Some((col_assignments, n_cols));
    } else {
        for s in &fasta.seqs {
            let (residues, _col_map) = encode_with_gaps_tolerant(s, &ext, mode, InitDecode::Collapsed, token_width)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            let (observed, _) = encode_with_gaps_tolerant(s, &ext, mode, InitDecode::Observed, token_width)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            sequences.push(residues);
            observed_seqs.push(observed);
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
    // ★ **RESTORE the observed leaf symbols (reference issue #41).**  Same POSITIONS, so the inferred
    // homology is untouched — only which character each residue prints as.  Rendered against the
    // extended alphabet, whose base PREFIX is `alphabet` by construction, so a base index prints
    // identically either way.
    //
    // ⛔ **GATED on an observed code actually being present, and that gate is the byte-neutrality
    // guarantee** (it is the reference's own condition, not an optimisation): with no degenerate or
    // unknown character in the input, `out_alphabet` stays the base alphabet and the history is
    // untouched, so every pre-existing `init` output is byte-identical.  ✔ Measured across the
    // suite's fixtures.
    let mut out_history = out.history;
    let mut out_alphabet: Vec<String> = alphabet.clone();
    if observed_seqs.iter().any(|seq| seq.iter().any(|&i| i as usize >= ext.base_size)) {
        for (leaf, observed) in observed_seqs.iter().enumerate() {
            let leaf = leaf as u32;
            match out_history.seqs.iter_mut().find(|(n, _)| *n == leaf) {
                Some((_, seq)) => *seq = observed.clone(),
                None => out_history.seqs.push((leaf, observed.clone())),
            }
        }
        // ⚠ The degenerate codes follow the BASE alphabet's case, so a lowercase model file writes
        //   `arnx`, not `arnX`.  ✔ MEASURED against the reference on `lg.json` (lowercase): its output
        //   rows are `arnb` / `arnx`, while its own `--strict-input` message names the extended
        //   alphabet as `arndcqeghilkmfpstwyvBZJUOX` — i.e. the codes are stored uppercase and
        //   LOWERCASED at render time.  Reproducing that is what makes the two tiers byte-equal.
        let lower_base = alphabet.iter().all(|c| *c == c.to_lowercase());
        out_alphabet = ext
            .alphabet
            .iter()
            .enumerate()
            .map(|(i, c)| if i >= ext.base_size && lower_base { c.to_lowercase() } else { c.clone() })
            .collect();
    }
    let sto = history_to_stockholm(&out_history, &out_alphabet, &out.names, '-', '*', &[]);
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
