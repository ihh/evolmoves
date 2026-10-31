//! `evolmoves build-info` — print this binary's toolchain provenance as JSON.
//!
//! `--version` prints `evolmoves 0.1.0`, which is not enough to interpret a frozen f64.  This prints
//! the rustc build (semver + commit + LLVM), the target and its enabled features (with `fma` called out,
//! since `detgemm`'s target-independence rests on not emitting one), the resolved RUSTFLAGS, the
//! release-profile knobs (including `debug_assertions`, which Batch C ⑨ showed is load-bearing), the
//! enabled cargo features, the execution mode, and the versions of the four dependencies that can move
//! a float.
//!
//! The same block is embedded verbatim in every golden fixture — as DIAGNOSTIC context, deliberately
//! excluded from the pass/fail comparison (see `evolmoves::cli::build_info`).

#[allow(unused_imports)]
use crate::*;

use evolmoves::cli::build_info::BuildInfo;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::BuildInfo { compact } = cmd else { unreachable!() };
    let b = BuildInfo::current();
    let js = if compact {
        serde_json::to_string(&b)
    } else {
        serde_json::to_string_pretty(&b)
    }
    .unwrap_or_else(|e| die(format!("build-info: serialize: {e}")));
    println!("{js}");
}
