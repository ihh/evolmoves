//! `evolmoves calibrate-weights`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::CalibrateWeights {
        model, alphabet: alphabet_spec, input, simulate, sim_leaves, sim_fixtures, sim_branch_scale, grid, iterations, reps, seed, emit_weights, quiet,
    } = cmd else { unreachable!() };
    use evolmoves::analysis::calibrate_weights::{
        calibrate, reference_fixture, render_emit_weights, render_table, simulate_fixture, CalibFixture,
    };
    use evolmoves::io::load_model_dense_json;
    use evolmoves::numerics::rng::MersenneTwister;
    // ★ **W6.A-6: `-m` is OPTIONAL, and `--alphabet` picks the built-in when it is omitted.**
    //
    // ⛔ It was REQUIRED, and `--alphabet` was not even a defined flag — so a command line copied from
    // the reference (whose `-m` help says *"If omitted, a built-in model is used for the --alphabet
    // (protein defaults to LG)"*) died with clap's `unexpected argument '--alphabet'`, exit 2.  That is
    // a capability the reference offers and this binary did not (D-C), presented as a parse error.
    //
    // The modelless resolution is the SAME helper the `mcmc` A3 path uses (`build_modelless_params` →
    // `autoPickProposalModel`: protein ⇒ LG08, dna ⇒ HKY85 κ=2 uniform-π) plus the modelless indel
    // triple, so there is one authority for "what model do you get with no `-m`" rather than two.
    //
    // ⚠ `--alphabet` is IGNORED when `-m` names a file, whose own `alphabet` field wins — the
    // reference behaves the same way, and saying so in the help is what keeps the flag from reading as
    // an override it is not.
    let (alphabet, q_flat, pi, lambda, mu, r) = match &model {
        Some(model) => {
            if !std::path::Path::new(model).exists() {
                eprintln!("Error: Model file not found: {model}");
                exit(1);
            }
            // A C-mixture PROFILE-MIXTURE `-m` is refused BY NAME (sibling of the `mcmc` guard): the
            // calibration fixtures run real chains off this dense (Q, π, λ, μ, r), and the per-class
            // (Q_c, π_c) seam is unported.  Previously this fell through to `missing 'subrate'/'submat'`
            // — a misdiagnosis.
            refuse_profile_mixture_dense_only(model, "-m", "calibrate-weights");
            let model_text = fs::read_to_string(model)
                .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
            load_model_dense_json(&model_text).unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })
        }
        None => {
            let (a, q, pi, (l, m, r)) = build_modelless_params(&alphabet_spec, None)
                .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
            if !quiet {
                eprintln!(
                    "No -m given: using the built-in model auto-picked for --alphabet {alphabet_spec} \
                     ({} states).",
                    a.len()
                );
            }
            (a, q, pi, l, m, r)
        }
    };
    // ★★ THE CODON INGEST IS PORTED (2026-12-22) AND THIS IS STILL REFUSED — for a DIFFERENT reason
    //    than the one that stood here, which the port disproved.
    //
    //    The old guard said "codon/multi-char-alphabet calibrate-weights is DEFERRED-BY-NAME", and the
    //    register sized it S *on the condition that `init` lands first*, since the two carried the
    //    IDENTICAL `alphabet.iter().any(...)` guard over the same BioNJ warm start.  ✔ `init` DID land
    //    and IS byte-identical to the reference on codon input — so the INGEST half of that prediction
    //    was right.  ⛔ But lifting this guard MEASURABLY DIVERGED: `-m ecm-rest.json --input
    //    codon-x4.stk --iterations 60 --grid 1` gives reference `topoESS=9.4 esjd=1.686 accept=64.7%`
    //    against native `6.9 / 0.959 / 35.3%`.
    //
    //    ★ ROOT-CAUSED, not guessed: the CONTROL settles it.  The same comparison on a PROTEIN fixture
    //    agrees on every statistic, and `mcmc -m ecm-rest.json` with no codon factor is ALREADY REFUSED
    //    natively by its own guard ("a codon model requires a codon substitution factor …") — the
    //    standalone fixed-codon-Q chain is a separate, pre-existing gap.  calibrate-weights has no
    //    `--sample-*` flag with which to supply a factor, so it was running exactly the chain `mcmc`
    //    refuses.  ⇒ refuse it HERE too, pointing at the real blocker, rather than ship a measured
    //    divergence.  When the standalone codon chain is ported this guard goes with it.
    if alphabet.iter().any(|t| t.chars().count() != 1) {
        eprintln!("Error: calibrate-weights on a codon model reports topology statistics this binary \
cannot yet reconcile with the reference, and the ROOT CAUSE IS NOT THE ONE THIS MESSAGE USED TO GIVE. \
It said the standalone fixed-codon-Q chain was unported and pointed at `mcmc -m <codon.json>`; that \
refusal is LIFTED (2026-12-28) because the chain is BYTE-IDENTICAL cross-tier on 13 of 13 cuts, trace \
and -o. MEASURED with both guards lifted: the mcmc chain agrees while calibrate-weights still differs \
(native topoESS 4.7 / esjd 0.838 / accept 37.0%% / frozen 33%% against the reference's 7.8 / 0.733 / \
33.3%% / 0%% at seed 1, grid 1, 60 iterations), so the divergence is in the PILOT, not the chain. \
The CONTROLS localise it further and point AWAY from this binary: on a PROTEIN fixture the two tiers \
agree exactly (6.2 / 0.730 / 37.0%% modelless, 7.8 / 0.733 / 33.3%% with -m lg.json, and those two \
DIFFER, so the reference does honour -m there) — while on a CODON input the reference returns the \
SAME statistics for -m ecm-rest.json, for a MISMATCHED -m lg.json and for no -m at all, i.e. it \
appears not to honour the codon model. Refused rather than shipping a comparison whose reference leg \
is not yet understood; see port-debt I-33. The codon INGEST and the codon mcmc CHAIN are both ported \
and byte-identical.");
        exit(1);
    }
    let a = pi.len();
    let q_rows: Vec<Vec<f64>> = (0..a).map(|i| q_flat[i * a..(i + 1) * a].to_vec()).collect();
    let log = |m: &str| { if !quiet { eprint!("{m}"); } };

    let mut fixtures: Vec<CalibFixture> = Vec::new();
    if let Some(inp) = input.as_ref() {
        for path in inp.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            if !std::path::Path::new(path).exists() {
                eprintln!("Error: alignment not found: {path}");
                exit(1);
            }
            let text = fs::read_to_string(path)
                .unwrap_or_else(|e| { eprintln!("Error: read {path}: {e}"); exit(1) });
            let rows = evolmoves::analysis::msa_score::parse_gapped_msa(&text);
            if rows.len() < 3 {
                eprintln!("Error: {path} has < 3 sequences.");
                exit(1);
            }
            let base = path.rsplit('/').next().unwrap_or(path); // TS path.replace(/^.*\//,'')
            match reference_fixture(base, &rows, &alphabet, &q_flat, &q_rows, &pi, lambda, mu, r) {
                Ok(fx) => fixtures.push(fx),
                Err(e) => { eprintln!("Error building fixture from {path}: {e}"); exit(1); }
            }
        }
    }
    if simulate {
        let leaf_counts: Vec<usize> = sim_leaves
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n >= 3)
            .collect();
        log(&format!(
            "Simulating {}×{} fixture(s) from the model (leaf counts {})...\n",
            leaf_counts.len(),
            sim_fixtures,
            leaf_counts.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",")
        ));
        let mut rng = MersenneTwister::new(seed);
        for nl in &leaf_counts {
            for k in 0..sim_fixtures {
                match simulate_fixture(
                    &format!("sim-n{nl}-{k}"), *nl, &alphabet, &q_flat, &q_rows, &pi, lambda, mu, r,
                    &mut rng, sim_branch_scale, 2000,
                ) {
                    Ok(fx) => fixtures.push(fx),
                    Err(e) => { eprintln!("Error: {e}"); exit(1); }
                }
            }
        }
    }
    if fixtures.is_empty() {
        eprintln!("Error: no fixtures — pass --input <msa>[,<msa>...] and/or --simulate.");
        exit(1);
    }
    let grid_parsed: Vec<f64> = grid
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    log(&format!(
        "Calibrating topology weight over grid [{}] on {} fixture(s), {} iters × {} reps (objective: topology trace-ESS)...\n",
        grid_parsed.iter().map(|g| format!("{g}")).collect::<Vec<_>>().join(", "),
        fixtures.len(), iterations, reps
    ));
    let res = calibrate(&fixtures, &grid_parsed, iterations, reps, seed);
    print!("{}", render_table(&res));
    if let Some(file) = emit_weights.as_ref() {
        fs::write(file, render_emit_weights(&res))
            .unwrap_or_else(|e| { eprintln!("Error: write {file}: {e}"); exit(1) });
        if !quiet {
            eprintln!("Calibrated weights written to {file} (load with: mcmc --weights {file})");
        }
    }
}
