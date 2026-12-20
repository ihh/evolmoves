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
        eprintln!("No shared sampling terms — families share the FIXED -m parameters; each samples its own tree + alignment.");
    }
    let outs = run_families_uncoupled(&histories, q_row_major, pi, cfg);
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
