//! `evolmoves registry` — W8-4's native emitter for `web/public/registry.json`.
//!
//! ⛔ **This exists because `scripts/emit-registry.ts` cannot survive the TypeScript retirement.** It
//! imports `ts/plugin-registry-index`, so the day `ts/` moves to the attic the web build loses its
//! only way to produce the document EvolBrew renders every panel from.
//!
//! ⚠ **Provenance is omitted by default** (the `--no-provenance` discipline from W1-5): a wall-clock
//! or HEAD-dependent field makes a committed artifact impossible to reproduce byte-for-byte, and a
//! committed artifact is what keeps the web build free of a cargo dependency.

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Registry { evolmoves_version, git_sha, pretty } = cmd else { unreachable!() };
    let v = evolmoves::cli::web_registry::build_web_registry(
        evolmoves_version.as_deref(),
        git_sha.as_deref(),
    );
    // ⚠ The reference writes `JSON.stringify(reg, null, 2) + '\n'`. Matching that exactly is what lets
    //    the flip be verified as a byte comparison against the file it replaces, rather than as a
    //    shape argument.
    let text = if pretty {
        serde_json::to_string_pretty(&v).expect("pretty") + "\n"
    } else {
        serde_json::to_string(&v).expect("compact")
    };
    print!("{text}");
}
