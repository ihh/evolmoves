//! `--families` — the multi-family collection driver (F2.8 linkage, `\secref{linkage}`).
//!
//! `-i` plus each `--families` file is a COLLECTION of families that SHARE the canonical
//! substitution+indel parameters, each sampling its OWN tree + alignment.  Port of
//! `ts/multifamily-mcmc.ts runMultiFamilyMCMC`.
//!
//! ★ **This lives in the `[[bin]]` crate, beside `replica.rs`, deliberately.**  Both are multi-chain
//! DRIVERS over `run_mcmc_native`: they orchestrate blocks, they do not compute a likelihood.  Keeping
//! them out of the lib means the engine (and therefore the wasm artifact) is untouched by this
//! workstream — which is also why this increment owes no wasm rebuild.
//!
//! ## Scope — the REFERENCE's own first cut, mirrored
//!
//! ✔ MEASURED in `ts/cli/evolmoves.ts runFamiliesMode`, which refuses four things BY NAME:
//! `--replica`, `--time-tree`, `--auto`/`--target-ess`, `--sample-cmixture`.  ⛔ The port targets THAT
//! cut.  The general case is scope the reference does not itself have.
//!
//! ## This increment (F-1): the UNCOUPLED path only
//!
//! With no shared ('global') slots the families are INDEPENDENT, so the driver is a loop.  The
//! coupled path — a shared-parameter MH accepted over `Σ_f ΔLL` — is F-4 and is refused by name until
//! it exists, rather than silently running families that were asked to share parameters as if they
//! did not.

use evolmoves::engine::{HistoryData, MoveChainOut, NativeRunConfig};

/// TS `FAMILY_SEED_STRIDE` (`multifamily-mcmc.ts:133`) — the golden-ratio stride that decorrelates
/// the per-family seeds.
pub(crate) const FAMILY_SEED_STRIDE: u32 = 0x9e37_79b9;

/// TS `options.rounds ?? 8` — the number of (per-family block, global sweep) alternations.
pub(crate) const DEFAULT_ROUNDS: usize = 8;

/// The per-family seed, a PURE function of the family INDEX — TS's "F2.8 determinism firewall", so
/// the result is identical whether the families run serially or across a worker pool.
///
/// ⛔ **Family 0 keeps the BASE seed, and that is load-bearing**: it is what makes `N = 1` a literal
/// pass-through to a plain run, i.e. the master reduction this increment is anchored on.
///
/// ⚠ TS computes `(seed + f·STRIDE) >>> 0` in f64 and takes the result mod 2³², where this wraps at
/// each step.  They agree because `mod` distributes over `+` and `·`: `(a + (b mod 2³²)) mod 2³²` is
/// `(a + b) mod 2³²`.  Written out because the two spellings look like they could differ.
pub(crate) fn family_seed(base: u32, f: usize) -> u32 {
    if f == 0 { base } else { base.wrapping_add((f as u32).wrapping_mul(FAMILY_SEED_STRIDE)) }
}

/// Run N INDEPENDENT families — the uncoupled path (no shared global slots).
///
/// Port of `runMultiFamilyMCMC`'s serial loop: family `f` runs `run_mcmc_native` on its own history
/// at `family_seed(cfg.seed, f)`, everything else in the config unchanged.
///
/// ★ **THE MASTER REDUCTION**: at `N = 1` this is `run_mcmc_native(histories[0], cfg)` with the
/// config UNTOUCHED — `family_seed(s, 0) == s` — so a one-family collection is BIT-IDENTICAL to a
/// plain `mcmc` run.  The reference states the same guarantee in as many words (*"N=1, empty extra,
/// original seed ⇒ delegate with the ORIGINAL config object (no spread) so the call is a literal
/// pass-through to `runMCMC`"*), and `the_single_family_reduction_is_a_literal_pass_through` pins it.
pub(crate) fn run_families_uncoupled(
    histories: &[HistoryData],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
) -> Vec<MoveChainOut> {
    assert!(!histories.is_empty(), "run_families_uncoupled: empty family collection");
    histories
        .iter()
        .enumerate()
        .map(|(f, h)| {
            let mut c = cfg.clone();
            c.seed = family_seed(cfg.seed, f);
            evolmoves::engine::run_mcmc_native(h, q_row_major, pi, c)
        })
        .collect()
}

/// Ingest ONE `--families` file — the port of the reference's per-family loader.
///
/// ✔ MEASURED against `ts/cli/evolmoves.ts runFamiliesMode`, whose loader is deliberately NARROWER
/// than the primary input's: `parseStockholm` → `noteDegenerate` → `suppressDegree2Nodes` → a
/// validation WARNING.  Three consequences are ported as they stand rather than "improved":
///
/// 1. **A family file must carry its own `#=GF NH` tree.**  The reference calls `parseStockholm`,
///    NOT the tree-less `historyFromTreelessInput` path the primary `-i` gets, so a tree-less family
///    file is an error there too.  ⇒ this is NOT a narrowing of the reference.
/// 2. **Degree-2 suppression (Mode-1 un-rooting)** is applied, matching the primary input's own
///    `suppress_degree2_nodes` — the two must agree or the families would not be scored alike.
/// 3. **A validation failure is a WARNING, not a refusal** — again the reference's behaviour.  ⚠ It
///    looks like something to harden; do not, without changing the reference too.
fn ingest_family(
    path: &str,
    alphabet: &[String],
    tolerance: evolmoves::iupac::InputTolerance,
    quiet: bool,
) -> (HistoryData, Vec<String>) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| crate::util::die(format!("--families: read {path}: {e}")));
    let (newick_opt, rows) =
        evolmoves::io::parse_stockholm_min_opt(&text).unwrap_or_else(|e| crate::util::die(e));
    let Some(nwk) = newick_opt else {
        crate::util::die(format!(
            "--families: '{path}' has no `#=GF NH` tree.  A family file must carry its own tree — \
             the reference loads a family with `parseStockholm`, not the tree-less warm-start path \
             the primary `-i` input gets.  Run `evolmoves init` on it first."
        ))
    };
    let parsed = evolmoves::io::parse_tree_and_msa_tol(&nwk, &rows, alphabet, '-', tolerance)
        .unwrap_or_else(|e| crate::util::die(e));
    let h = evolmoves::engine::suppress_degree2_nodes(&parsed.history);
    if !quiet && h.edges.is_empty() {
        eprintln!("Warning: family '{path}' failed validation");
    }
    // ⛔ The family's OWN node names travel with it.  Writing a family's history against the
    //    PRIMARY's name table would mislabel every taxon whose id differs between the two files —
    //    silently, since the output would still be well-formed Stockholm.
    (h, parsed.node_names)
}

/// The `--families` CLI driver (F-1: the UNCOUPLED cut).
///
/// ⛔ The COUPLED path is refused by the caller BEFORE this runs, so reaching here means the run has
/// no shared sampling terms and the families are genuinely independent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_families_cli(
    paths: &[String],
    primary: &HistoryData,
    primary_names: &[String],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    alphabet: &[String],
    out_alphabet: &[String],
    tolerance: evolmoves::iupac::InputTolerance,
    output: Option<&str>,
    quiet: bool,
    coupled: bool,
) {
    let mut histories: Vec<HistoryData> = vec![primary.clone()];
    let mut names: Vec<Vec<String>> = vec![primary_names.to_vec()];
    for p in paths {
        let (h, n) = ingest_family(p, alphabet, tolerance, quiet);
        histories.push(h);
        names.push(n);
    }
    if !quiet {
        // Both notes are the reference's own wording (`runFamiliesMode`), including the one that
        // DISCRIMINATES this cut: reaching it at all means no canonical parameter slot is sampled.
        eprintln!(
            "Multi-family: {} families (1 primary + {} via --families).",
            histories.len(),
            histories.len() - 1
        );
        // Both notes are the reference's own wording, and the SECOND one DISCRIMINATES the path
        // taken — which is the only user-visible signal that the families did (or did not) share
        // parameters.
        if coupled {
            eprintln!("Shared (global) parameters: indel.rates; each family samples its own tree + alignment.");
        } else {
            eprintln!("No shared sampling terms — families share the FIXED -m parameters; each samples its own tree + alignment.");
        }
    }
    let mut global_acc: Option<(usize, usize)> = None;
    let outs = if coupled {
        // F-4: the families SHARE the indel parameters, so a shared-parameter move is accepted over
        // Σ_f ΔLL between per-family blocks.  `rounds` is the reference's own default.
        let (o, acc) = run_families_coupled(&mut histories, q_row_major, pi, cfg, DEFAULT_ROUNDS);
        global_acc = Some(acc);
        o
    } else {
        run_families_uncoupled(&histories, q_row_major, pi, cfg)
    };
    // Per-family output path: the reference strips a `.sto|.stk|.stockholm` suffix and writes
    // `<base>.fam<f>.sto`; with no `-o` every family goes to stdout, concatenated.
    let base = output.map(|o| {
        let lower = o.to_ascii_lowercase();
        for ext in [".sto", ".stk", ".stockholm"] {
            if lower.ends_with(ext) {
                return o[..o.len() - ext.len()].to_string();
            }
        }
        o.to_string()
    });
    if let (Some((a, pr)), false) = (global_acc, quiet) {
        // The reference's own wording and rounding (`toFixed(1)`).
        let pct = if pr > 0 { 100.0 * a as f64 / pr as f64 } else { 0.0 };
        eprintln!("Shared-parameter moves: {a}/{pr} accepted ({pct:.1}%).");
    }
    for (f, out) in outs.iter().enumerate() {
        let stk = evolmoves::engine::history_to_stockholm(
            &out.final_history.to_history_data(), out_alphabet, &names[f], '-', '*', &[],
        );
        match &base {
            Some(b) => {
                let p = format!("{b}.fam{f}.sto");
                std::fs::write(&p, stk)
                    .unwrap_or_else(|e| crate::util::die(format!("--families: write {p}: {e}")));
                if !quiet {
                    eprintln!("Family {f} written to {p}");
                }
            }
            None => print!("{stk}"),
        }
    }
}

/// The COUPLED path (F-4): N families SHARING the indel parameters, each sampling its own tree +
/// alignment, with a shared-parameter move accepted over `Σ_f ΔLL`.
///
/// Port of `ts/multifamily-mcmc.ts runCoupledMultiFamilyMCMC`, restricted to the shared-INDEL case.
///
/// ## The loop, and every constant in it is the reference's
///
/// `rounds` (default 8) × { a per-family BLOCK, then `globalMovesPerRound` GLOBAL moves }.  A block
/// is a FRESH `run_mcmc_native` on the family's carried history with the CURRENT shared rates baked
/// in and their SAMPLING DISABLED (weights 0), at the positional seed
/// `seed + (round·N + f + 1)·FAMILY_SEED_STRIDE`.  After the blocks, `cur_ll` is REFRESHED — the
/// histories moved, so the stored per-family likelihoods are stale.
///
/// ## ⛔ Two float details that decide byte-identity
///
/// 1. **`cur_ll` is the FULL per-family likelihood (`logSub + logIndel`), not the indel part.**  The
///    reference's `familyDataLogLik` calls the whole target, and `dData` is `Σ_f (prop_f − cur_f)`.
///    Shortcutting to `Σ_f Δ logIndel` is the SAME number in exact arithmetic and a DIFFERENT f64:
///    a shared addend changes the fold — the Class-E pattern this estate has recorded five times.
/// 2. **The shared prior is counted ONCE, not summed over families.**  It is one prior on one
///    parameter; summing it would weight it by N and tighten it as families are added.
///
/// ## The rng
///
/// A SEPARATE stream, `seed ^ 0x9e3779b9`, and the draw ORDER per global move is exactly: the
/// weighted pick, then the proposal's `sample_normal`, then the accept draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_families_coupled(
    histories: &mut [HistoryData],
    q_row_major: &[f64],
    pi: &[f64],
    cfg: &NativeRunConfig,
    rounds: usize,
) -> (Vec<MoveChainOut>, (usize, usize)) {
    use evolmoves::engine::{indel_axis_step, log_indel_rates_prior, sample_normal};
    use evolmoves::numerics::detm::DetMath;
    use evolmoves::numerics::rng::MersenneTwister;

    let n = histories.len();
    let mut g_rng = MersenneTwister::new(cfg.seed ^ FAMILY_SEED_STRIDE);
    let (mut lam, mut mu, mut r) = (cfg.lambda, cfg.mu, cfg.r);
    let h_prior = cfg.indel_prior_h;
    // ⛔⛔ The prior's second argument is `kappa_max`, NOT a spare.  Passing 0.0 makes its guard
    //    `kappa < kappa_max` ALWAYS fail, so both priors return −∞, `d_prior` is `(−∞)−(−∞)` = NaN,
    //    and `log(u) < NaN` is FALSE in IEEE ⇒ every shared-parameter move is SILENTLY rejected.
    //    ✔ MEASURED exactly that: 0/24 accepted against the reference's 18/24, while `-o` stayed
    //    BYTE-IDENTICAL — the output does not depend on the shared rates at this length, so the byte
    //    comparison was vacuous and only the acceptance readout could see it.
    //    The `<= 0 ⇒ 1.0` normalisation is the engine's own (`run.rs`: an unset value is the full
    //    natural support U(0,1)).
    let kappa_max = if cfg.indel_kappa_max > 0.0 { cfg.indel_kappa_max } else { 1.0 };

    // The three indel axes and their weights, in the engine's own order (2 = κ, 3 = rate, 4 = r).
    let movers: Vec<(u8, f64)> = vec![
        (2, cfg.w_indel_kappa), (3, cfg.w_indel_rate), (4, cfg.w_indel_r),
    ].into_iter().filter(|&(_, w)| w > 0.0).collect();
    assert!(!movers.is_empty(), "run_families_coupled: no global movers to sample the shared parameters");
    let total_w: f64 = movers.iter().map(|&(_, w)| w).sum();
    let moves_per_round = movers.len();
    let block_iters = (cfg.n / rounds).max(1);

    // The FULL per-family likelihood under the current shared rates (see float detail 1).
    // ⚠ The per-family mixture values are PER-FAMILY state (`bindExtra(targetConfig, merged)` in the
    //    reference merges the global slots over the family's own), so they are carried alongside the
    //    histories and fed to that family's own likelihood — not read once from the config.
    // The engine's own rule (`run.rs`), not a guess: gaps-as-missing or an extended leaf index ⇒ the
    // IUPAC table, else the legacy one.
    let table = if cfg.gaps_as_missing || cfg.extended_obs {
        evolmoves::engine::ObsTable::iupac(&cfg.alphabet)
    } else {
        evolmoves::engine::ObsTable::legacy()
    };
    let mix = cfg.has_gamma || cfg.has_invariable;
    let gk = if cfg.has_gamma { cfg.gamma_k.max(1) } else { 1 };
    let family_ll = |hs: &[HistoryData], sm: &[[f64; 2]], lam: f64, mu: f64, r: f64| -> Vec<f64> {
        hs.iter()
            .zip(sm.iter())
            .map(|(h, m)| {
                let ls = if mix {
                    evolmoves::engine::engine_log_sub_gamma(h, q_row_major, pi, m[1], gk, m[0], &table)
                } else {
                    evolmoves::engine::engine_log_sub(h, q_row_major, pi, &table)
                };
                ls + evolmoves::engine::engine_log_indel(h, lam, mu, r)
            })
            .collect()
    };
    let mut sub_mix: Vec<[f64; 2]> = vec![[0.0, 1.0]; n];
    let mut cur_ll = family_ll(histories, &sub_mix, lam, mu, r);
    let mut last: Vec<Option<MoveChainOut>> = (0..n).map(|_| None).collect();
    // The sweep's own acceptance, reported like the reference's — and it is the only user-visible
    // signal that the shared-parameter moves ran at all, so a 0/0 here is a silently inert coupling.
    let (mut accepted, mut proposed) = (0usize, 0usize);

    for round in 0..rounds {
        // (a) the per-family block: the shared rates are FIXED here (sampling weights zeroed), so the
        //     block samples tree + alignment only.
        for f in 0..n {
            let mut c = cfg.clone();
            c.seed = cfg.seed.wrapping_add(
                ((round * n + f + 1) as u32).wrapping_mul(FAMILY_SEED_STRIDE),
            );
            c.n = block_iters;
            c.lambda = lam;
            c.mu = mu;
            c.r = r;
            c.w_indel_kappa = 0.0;
            c.w_indel_rate = 0.0;
            c.w_indel_r = 0.0;
            let out = evolmoves::engine::run_mcmc_native(&histories[f], q_row_major, pi, c);
            histories[f] = out.final_history.to_history_data();
            sub_mix[f] = out.final_sub_mix;
            last[f] = Some(out);
        }
        // ⛔ REFRESH: the blocks moved every history, so the stored likelihoods are stale.
        cur_ll = family_ll(histories, &sub_mix, lam, mu, r);

        // (b) the global sweep.
        for _ in 0..moves_per_round {
            let mut pick = g_rng.random() * total_w;
            let mut mi = 0usize;
            while mi < movers.len() - 1 {
                pick -= movers[mi].1;
                if pick < 0.0 { break; }
                mi += 1;
            }
            let axis = movers[mi].0;
            let z = sample_normal(&mut g_rng);
            // ★ The SAME proposal the chain's own arm uses — not a re-spelling of the slide.
            // ⛔ The INITIAL σ, not an adapted one — and that is MEASURED, not assumed: ✔ the
            //    reference's coupled loop never calls `op.adapt` (grep: zero hits in
            //    `multifamily-mcmc.ts`), so the global operator's slide width stays where it started
            //    for the whole run.  A chain's own σ DOES adapt at iter 99; borrowing that here would
            //    be a different proposal from the reference's.
            let sigma = cfg.resume_indel_sigma.map(|s| s[(axis - 2) as usize])
                .unwrap_or(evolmoves::engine::SIGMA_INDEL);
            let ([nlam, nmu, nr], op_log_hr) = indel_axis_step(axis, lam, mu, r, z, sigma);
            let prop_ll = family_ll(histories, &sub_mix, nlam, nmu, nr);
            let mut d_data = 0.0f64;
            for f in 0..n {
                d_data += prop_ll[f] - cur_ll[f];
            }
            // ⛔ ONCE, not summed (float detail 2).
            let d_prior = log_indel_rates_prior(nlam, nmu, nr, Some((h_prior, kappa_max)))
                - log_indel_rates_prior(lam, mu, r, Some((h_prior, kappa_max)));
            let log_accept = d_data + d_prior + op_log_hr;
            // ⛔ The `kernel_accept` discipline, inline (a shared-parameter move touches no sequence,
            //    so there is no History/CapCfg to pass): a NaN here must be LOUD.  `x < NaN` is false,
            //    so without this a failed target evaluation is absorbed as an ordinary rejection and
            //    the sweep reports a plausible 0 % acceptance instead of a bug.
            assert!(
                !log_accept.is_nan(),
                "NaN logAccept in the shared-parameter sweep (axis {axis}): a NaN acceptance ratio \
                 does not reject reliably, so it would be absorbed as an ordinary rejection."
            );
            proposed += 1;
            if g_rng.random().dln() < log_accept {
                accepted += 1;
                lam = nlam; mu = nmu; r = nr;
                cur_ll = prop_ll;
            }
        }
    }
    (last.into_iter().map(|o| o.expect("every family ran a block")).collect(), (accepted, proposed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★★ THE MASTER REDUCTION, at the level the driver controls: family 0's seed IS the base seed,
    /// so a one-family collection runs the identical chain a plain `mcmc` run would.
    ///
    /// ⛔ Pinned as an IDENTITY on the seed rather than by running two chains and comparing bytes:
    /// the chain comparison is the CLI gate's job (`native-cli-families`), and a cargo test that
    /// re-ran a chain here would be slower and would prove the same one fact less directly.
    #[test]
    fn the_single_family_reduction_is_a_literal_pass_through() {
        for base in [0u32, 1, 42, 0x9e37_79b9, u32::MAX] {
            assert_eq!(family_seed(base, 0), base, "family 0 must keep the base seed");
        }
    }

    /// The strided seeds match TS's `(seed + f·STRIDE) >>> 0` — including PAST the u32 boundary,
    /// where the two spellings (f64-then-mod vs wrap-at-each-step) could have disagreed.
    #[test]
    fn the_strided_seeds_match_the_reference_modular_arithmetic() {
        let base = 42u32;
        for f in 1..6usize {
            let want = ((base as u64 + f as u64 * FAMILY_SEED_STRIDE as u64) % (1u64 << 32)) as u32;
            assert_eq!(family_seed(base, f), want, "family {f} seed");
        }
        // ⛔ NON-VACUITY: the stride must actually decorrelate — a stride that collapsed to 0 would
        //    make every family run the SAME chain, which is the failure this constant exists to avoid
        //    and which every assertion above would still pass.
        let seeds: std::collections::BTreeSet<u32> = (0..6).map(|f| family_seed(base, f)).collect();
        assert_eq!(seeds.len(), 6, "the per-family seeds must be distinct");
    }
}
