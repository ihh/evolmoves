//! `evolmoves posterior-predictive`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::PosteriorPredictive { observed, posterior, model, output, num_samples, seed, max_leaf_length, quiet } = cmd else { unreachable!() };
    use evolmoves::engine::{posterior_predictive, render_pp_html, render_pp_tsv, PpSample};
    use evolmoves::io::load_model_dense_json;
    use evolmoves::io::newick::{parse_newick, strip_newick_metadata};
    use evolmoves::tree::parse_branch;
    // File-existence check (TS: `Error: <label> file not found: <p>` + exit 1).
    for (p, label) in [(&observed, "observed"), (&posterior, "posterior"), (&model, "model")] {
        if !std::path::Path::new(p).exists() {
            eprintln!("Error: {label} file not found: {p}");
            exit(1);
        }
    }
    // A C-mixture PROFILE-MIXTURE `-m` is refused BY NAME (sibling of the `mcmc` guard): the forward
    // simulator draws from this dense (Q, π, λ, μ, r), and the per-class (Q_c, π_c) seam is unported.
    // Previously this fell through to `missing 'subrate'/'submat'` — a misdiagnosis.
    refuse_profile_mixture_dense_only(&model, "-m", "posterior-predictive");
    // Model (dense TKF92 + substitution JSON) → (alphabet, Q row-major, π, λ, μ, r).
    let model_text = fs::read_to_string(&model)
        .unwrap_or_else(|e| { eprintln!("Error: read model {model}: {e}"); exit(1) });
    let (alphabet, q, pi, lambda, mu, r) = load_model_dense_json(&model_text)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    // Observed Stockholm → HistoryData (the summary-stat target).
    let obs_text = fs::read_to_string(&observed)
        .unwrap_or_else(|e| { eprintln!("Error: read observed {observed}: {e}"); exit(1) });
    let (obs_newick, obs_rows) = parse_stockholm_min(&obs_text)
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) });
    let observed_hd = parse_tree_and_msa(&obs_newick, &obs_rows, &alphabet, '-')
        .unwrap_or_else(|e| { eprintln!("Error: {e}"); exit(1) })
        .history;
    // Posterior trace → per-record PpSample (tree Newick-parse order + branch lengths + max-id root).
    let trace_text = fs::read_to_string(&posterior)
        .unwrap_or_else(|e| { eprintln!("Error: read posterior {posterior}: {e}"); exit(1) });
    let records = split_stockholm_records(&trace_text);
    if records.is_empty() {
        eprintln!("Error: no Stockholm records in posterior trace");
        exit(1);
    }
    let mut samples: Vec<PpSample> = Vec::with_capacity(records.len());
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
        let root = ordered_edges.iter().flat_map(|e| e.iter().copied()).max().unwrap_or(0);
        samples.push(PpSample { ordered_edges, bl, root, params: None });
    }
    // ★★ ISSUE #46 -- SIMULATE EACH REPLICATE FROM **ITS OWN** POSTERIOR DRAW.  The native used
    // to pass the single fixed `-m` model for every sample, so a chain that sampled indel rates or
    // GTR parameters produced a plausible report and exit 0 from the WRONG predictive distribution.
    // Port of `ts/cli/evolmoves.ts`'s posterior-predictive param loop (2026-12-28); the refusals
    // below are the reference's, and each one exists because the alternative is a silent wrong
    // answer rather than an error.
    {
        use evolmoves::analysis::sample_params::{
            count_with_params, parse_sample_param_gf, pp_params_from_slots, PpParams,
        };
        let base = PpParams {
            lambda,
            mu,
            r,
            q_row_major: q.clone(),
            pi: pi.clone(),
        };
        let k_for_params =
            if num_samples > 0 { num_samples.min(samples.len()) } else { samples.len() };
        let mut parsed_all = Vec::with_capacity(k_for_params);
        for (i, rec) in records.iter().enumerate().take(k_for_params) {
            let parsed = parse_sample_param_gf(rec).unwrap_or_else(|e| {
                eprintln!("Error: posterior sample {}: {e}", i + 1);
                exit(1)
            });
            if let Some(u) = &parsed.unsimulable {
                eprintln!(
                    "Error: the posterior trace was produced with a model the forward simulator cannot reproduce ({u}); posterior-predictive supports the base TKF92 model with sampled indel rates and GTR only."
                );
                exit(1);
            }
            if parsed.unrecorded {
                eprintln!(
                    "Error: posterior sample {} was drawn with sampled model parameters, but their values were not recorded in the trace; re-run mcmc with --samples as a single-chain run.",
                    i + 1
                );
                exit(1);
            }
            parsed_all.push(parsed);
        }
        let n_with = count_with_params(&parsed_all);
        // ⛔ A PARTIALLY-ANNOTATED TRACE IS REFUSED, not half-honoured: mixing recorded draws with
        // `-m` fallbacks would produce a predictive distribution that is neither one thing nor the
        // other, and nothing downstream could tell.
        if n_with > 0 && n_with < parsed_all.len() {
            eprintln!(
                "Error: only {n_with} of {} posterior samples carry sampled model parameters; the trace is inconsistent.",
                parsed_all.len()
            );
            exit(1);
        }
        for (i, parsed) in parsed_all.iter().enumerate() {
            match pp_params_from_slots(parsed, &base) {
                Ok(pp) => samples[i].params = pp,
                Err(e) => {
                    eprintln!("Error: posterior sample {}: {e}", i + 1);
                    exit(1);
                }
            }
        }
        if !quiet {
            eprintln!(
                "{}",
                if n_with > 0 {
                    "Using each sample's recorded model parameters (-m supplies the base model)."
                } else {
                    "No sampled model parameters in the trace; using the -m model for every sample."
                }
            );
        }
    }
    if !quiet {
        let k = if num_samples > 0 { num_samples.min(samples.len()) } else { samples.len() };
        eprintln!("Running posterior-predictive on {k} samples (rng seed={seed})");
    }
    let res = posterior_predictive(
        &observed_hd, &samples, lambda, mu, r, &q, &pi, seed, num_samples, max_leaf_length,
    );
    let tsv = render_pp_tsv(&res);
    if let Some(prefix) = output {
        fs::write(format!("{prefix}.tsv"), &tsv)
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.tsv: {e}"); exit(1) });
        fs::write(format!("{prefix}.html"), render_pp_html(&res))
            .unwrap_or_else(|e| { eprintln!("Error: write {prefix}.html: {e}"); exit(1) });
        if !quiet {
            eprintln!("Wrote {prefix}.tsv and {prefix}.html");
        }
    } else {
        print!("{tsv}");
    }
}
