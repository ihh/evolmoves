//! `evolmoves capabilities` — W8-1's public dump surface.
//!
//! ⛔ **Before this there was NO public way to ask the binary what it accepts.** The only options /
//! manifest entry points were `__parse-options` and `__build-manifest`, both `hide = true` debug
//! harnesses that take a JSON file and coerce it — neither DUMPS the spec. So the options-spec table
//! and the plugin-descriptor registry, which the binary already embeds via `include_str!`, were
//! reachable only by reading the source.
//!
//! That matters for W8: the plan's direction is for the native binary to become the SOURCE OF TRUTH for
//! the option surface, with `ts/options-spec.generated.ts` emitted from it (W8-2) and the web layer
//! re-pointed at that. A generator needs a surface to read, and a surface that only the Rust source
//! exposes is not one.
//!
//! ⚠ Emits ALL TEN spec keys. The struct used to read six and discard `manifestRole`, `group`,
//! `mandatory` and `help` — four tenths of the spec, including the one (`manifestRole`) that decides
//! whether an option binds a run's identity.

#[allow(unused_imports)]
use crate::*;

pub(crate) fn run(cmd: Cmd) {
    let Cmd::Capabilities { what, command, pretty } = cmd else { unreachable!() };
    use evolmoves::cli::options_spec::{all_specs, specs_for};
    use evolmoves::cli::plugin_descriptors::all_plugins;

    let options = match (what.as_str(), command.as_deref()) {
        ("plugins", _) => None,
        (_, Some(c)) => Some(specs_for(c)),
        (_, None) => Some(all_specs()),
    };
    let plugins = if what == "options" { None } else { Some(all_plugins()) };

    // ⚠ A `--command` that matches nothing is a REFUSAL, not an empty table: an empty array is
    //    indistinguishable from "this subcommand takes no options", and a generator consuming it would
    //    silently emit nothing. Naming the valid set is what makes the error actionable.
    if let (Some(specs), Some(c)) = (&options, command.as_deref()) {
        if specs.is_empty() {
            let mut cmds: Vec<String> = all_specs().into_iter().map(|s| s.command).collect();
            cmds.sort();
            cmds.dedup();
            eprintln!("Error: capabilities: no options-spec entries for command '{c}'.");
            eprintln!("  Known commands: {}", cmds.join(", "));
            exit(1);
        }
    }

    let mut out = serde_json::Map::new();
    if let Some(s) = options {
        out.insert("options".into(), serde_json::to_value(s).expect("serialize options"));
    }
    if let Some(p) = plugins {
        out.insert("plugins".into(), serde_json::to_value(p).expect("serialize plugins"));
    }
    let v = serde_json::Value::Object(out);
    let text = if pretty {
        serde_json::to_string_pretty(&v).expect("pretty")
    } else {
        serde_json::to_string(&v).expect("compact")
    };
    println!("{text}");
}
