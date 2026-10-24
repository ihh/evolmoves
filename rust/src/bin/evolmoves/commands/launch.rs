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
    let native_flags: std::collections::HashSet<String> = mcmc
        .get_arguments()
        .filter_map(|a| a.get_long().map(|s| s.to_string()))
        .collect();
    let argv = evolmoves::cli::launch::build_mcmc_argv(&manifest, &native_flags)
        .unwrap_or_else(|e| die(e));
    dispatch(Cli::parse_from(argv));
}
