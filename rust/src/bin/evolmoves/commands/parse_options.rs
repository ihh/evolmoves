//! `evolmoves parse-options`.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion: the dispatch arm's body,
//! verbatim, behind a `let`-else that destructures the same `Cmd` pattern).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::ParseOptions { raw, command } = cmd else { unreachable!() };
    // N5 gate harness: coerce a raw-opts JSON via the ported options-spec + print the
    // optionValues JSON (matches TS parseOptions value-for-value).
    let text = fs::read_to_string(&raw).unwrap_or_else(|e| die(format!("read {raw}: {e}")));
    let raw_map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&text).unwrap_or_else(|e| die(format!("parse {raw}: {e}")));
    let out = evolmoves::cli::options_spec::parse_options(&raw_map, &command);
    println!("{}", serde_json::to_string(&serde_json::Value::Object(out)).unwrap());
}
