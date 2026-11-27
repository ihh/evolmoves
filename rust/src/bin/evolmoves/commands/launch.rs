//! `evolmoves launch`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Launch { manifest } = cmd else { unreachable!() };
    // Build the native mcmc flag set from clap, then reconstruct + replay the mcmc invocation.
    use clap::CommandFactory;
    let cmd = Cli::command();
    let mcmc = cmd.find_subcommand("mcmc").expect("mcmc subcommand must exist");
    // ⛔ **W6.A-18 — the TOP-LEVEL GLOBALS must be in this set.**  `--fast`, `--reproducible`/`--ledger`
    // and `--gpu` are `global = true` on `Cli`, so every subcommand ACCEPTS them, but they are not in
    // `mcmc.get_arguments()`.  ✔ MEASURED: a manifest carrying `options.gpu` was therefore refused
    // *"launch: manifest option --gpu not yet supported by the native binary"* — FALSE, since W6.A-3
    // ported `--gpu`; a Pattern-8 refusal prescribing work already done.  Chaining the top-level
    // command's own arguments is the derivation, not a second list.
    let native_flags: std::collections::HashSet<String> = mcmc
        .get_arguments()
        .chain(cmd.get_arguments())
        .filter_map(|a| a.get_long().map(|s| s.to_string()))
        .collect();
    let argv = evolmoves::cli::launch::build_mcmc_argv(&manifest, &native_flags)
        .unwrap_or_else(|e| die(e));
    // ★ `dispatch_replay`, NOT `dispatch`: the synthetic argv carries only what the MANIFEST said, so
    // re-running the global preamble from scratch would reset the OUTER invocation's `--reproducible`
    // to false.  ✔ MEASURED before the fix: `--reproducible launch <m>` ran in Throughput, making the
    // audit/ledger tier unreachable through the one path whose purpose is reproducible replay.
    dispatch_replay(Cli::parse_from(argv));
}
