//! `evolmoves build-manifest`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::BuildManifest { config } = cmd else { unreachable!() };
    // import-B2 gate harness: buildRunManifest(<BuilderConfig JSON>) + print the RunManifest JSON
    // (key order via serde_json preserve_order; matches TS buildRunManifest with timestamp/gitSha
    // /evolmovesVersion passed in the config).
    let text = fs::read_to_string(&config).unwrap_or_else(|e| die(format!("read {config}: {e}")));
    let cfg: evolmoves::cli::manifest_builder::BuilderConfig =
        serde_json::from_str(&text).unwrap_or_else(|e| die(format!("parse {config}: {e}")));
    let plugins = evolmoves::cli::plugin_descriptors::all_plugins();
    match evolmoves::cli::manifest_builder::build_run_manifest(&cfg, &plugins) {
        Ok(m) => println!("{}", serde_json::to_string(&m).unwrap()),
        Err(e) => die(e),
    }
}
