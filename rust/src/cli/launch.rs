//! `launch <manifest>` — re-run a prior `evolmoves mcmc` from its run-manifest JSON, bit-identically.
//! Port of the TS `launch` subcommand (ts/cli/evolmoves.ts): read the manifest, reconstruct the mcmc
//! invocation, replay it through the SAME mcmc handler.
//!
//! A manifest's `options` object is the ENTIRE options-spec serialized (commander writes every default),
//! so we compute OVERRIDES (value ≠ the spec default, via options_spec::parse_options) and re-emit only
//! those as flags, letting the native mcmc apply its (TS-matching, for the wired subset) defaults for the
//! rest.  A flag whose feature is NOT wired into the native binary ⇒ reject cleanly (never silently drop,
//! which would run a DIFFERENT analysis than the manifest specifies).

use crate::cli::options_spec::{coerce_option, specs_for, OptionSpec};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

/// Extract the long flag name from a spec cliFlag string: "-i, --input <file>" → "input",
/// "--no-gtr-normalize" → "no-gtr-normalize", "--gamma <K>" → "gamma".
fn long_flag(cli_flag: &str) -> Option<String> {
    cli_flag
        .split([',', ' '])
        .map(|t| t.trim())
        .find(|t| t.starts_with("--"))
        .map(|t| t.trim_start_matches("--").to_string())
}

/// A coerced option value as the CLI arg string (null = the coerced Infinity sentinel → "Infinity").
fn value_arg(v: &Value) -> String {
    match v {
        Value::Null => "Infinity".to_string(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// Build the mcmc FLAG tokens (not the leading ["evolmoves","mcmc"], not -i/-o/-m/--trace — the caller
/// adds those from `inputs`/`outputs`) from the manifest `options`.  `native_flags` = the long flags the
/// native `mcmc` clap subcommand accepts.  Errs if an OVERRIDE targets an option not wired natively.
pub fn manifest_option_flags(
    options: &Map<String, Value>,
    native_flags: &HashSet<String>,
) -> Result<Vec<String>, String> {
    let specs: Vec<OptionSpec> = specs_for("mcmc");
    let by_key: HashMap<&str, &OptionSpec> = specs.iter().map(|s| (s.key.as_str(), s)).collect();

    let mut argv: Vec<String> = Vec::new();
    for (key, raw) in options.iter() {
        // input/output/trace come from `inputs`/`outputs`; `manifest` is the write-flag (not replayed).
        if matches!(key.as_str(), "input" | "output" | "trace" | "model" | "manifest") {
            continue;
        }
        let spec = match by_key.get(key.as_str()) {
            Some(s) => *s,
            None => continue, // not an mcmc option ⇒ nothing to emit
        };
        let long = match long_flag(&spec.cli_flag) {
            Some(l) => l,
            None => continue,
        };
        // Override iff the coerced manifest value differs from the coerced SPEC DEFAULT.  (Comparing to
        // parse_options(empty) is WRONG: coerce_option omits an ABSENT non-boolean, but commander writes
        // every option's default into the manifest — so an at-default enum like adaptObjective='esjd'
        // would read as `None != Some("esjd")` and false-trip as an override.)
        let default_as_value = spec.default.as_ref().map(|d| Value::String(d.clone()));
        let coerced_val = coerce_option(spec, Some(raw));
        let default_val = coerce_option(spec, default_as_value.as_ref());
        let val = match &coerced_val {
            Some(v) => v,
            None => continue, // coerces to undefined (absent value-flag, no default) ⇒ nothing to emit
        };
        let is_default = coerced_val == default_val;
        // `iterations` has a native-vs-TS clap-default mismatch (native 100 / TS 1000), so FORCE-emit it
        // from the manifest value regardless of default (a general native-vs-TS scalar-default
        // reconciliation is deferred-by-name; iterations is the known case).
        let force = key == "iterations";
        if is_default && !force {
            continue;
        }
        if !native_flags.contains(&long) {
            return Err(format!(
                "launch: manifest option --{long} not yet supported by the native binary"
            ));
        }
        if spec.kind == "boolean" {
            // Value ≠ default ⇒ emit the flag in its (single) active direction: a positive flag (`--gtr`)
            // sets true, a `--no-…` flag sets false.  The native clap default matches TS by construction.
            argv.push(format!("--{long}"));
        } else {
            argv.push(format!("--{long}"));
            argv.push(value_arg(val));
        }
    }
    Ok(argv)
}

/// Materialise an inline data blob (EvolBrew/browser manifests carry `inputData`/`modelData`) to a
/// unique temp file with `ext`, matching TS `materialise`.  Returns the temp path.
fn materialise(content: &str, ext: &str, tag: &str, counter: usize) -> Result<String, String> {
    let mut p = std::env::temp_dir();
    let pid = std::process::id();
    p.push(format!("evolmoves-launch-{tag}-{pid}-{counter}{ext}"));
    std::fs::write(&p, content).map_err(|e| format!("launch: materialise {tag}: {e}"))?;
    Ok(p.to_string_lossy().to_string())
}

/// Resolve `inputData`|`inputAbsPath` (inline → temp file; else the abs path).  `None` ⇒ absent/null.
fn resolve_path(
    inputs: &Value,
    data_key: &str,
    abs_key: &str,
    ext: &str,
    tag: &str,
    counter: usize,
) -> Result<Option<String>, String> {
    if let Some(Value::String(data)) = inputs.get(data_key) {
        return Ok(Some(materialise(data, ext, tag, counter)?));
    }
    match inputs.get(abs_key) {
        Some(Value::String(p)) if !p.is_empty() => Ok(Some(p.clone())),
        _ => Ok(None),
    }
}

/// Read `manifest_path` and build the full synthetic argv `["evolmoves","mcmc", …]` for re-dispatch.
/// `native_flags` = the native mcmc subcommand's long flags.
pub fn build_mcmc_argv(
    manifest_path: &str,
    native_flags: &HashSet<String>,
) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("launch: read manifest {manifest_path}: {e}"))?;
    let m: Value = serde_json::from_str(&text)
        .map_err(|e| format!("launch: parse manifest {manifest_path}: {e}"))?;

    let options = m
        .get("options")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let flags = manifest_option_flags(&options, native_flags)?;

    let inputs = m.get("inputs").cloned().unwrap_or(Value::Null);
    let outputs = m.get("outputs").cloned().unwrap_or(Value::Null);

    let input = resolve_path(&inputs, "inputData", "inputAbsPath", ".stk", "input", 0)?
        .ok_or_else(|| "launch: manifest has no input (inputData/inputAbsPath)".to_string())?;
    let model = resolve_path(&inputs, "modelData", "modelAbsPath", ".json", "model", 1)?;
    // ⛔ **A NULL OUTPUT SINK: REFUSED, and the refusal now NAMES THE REAL GAP rather than the symptom.**
    //
    // MEASURED 2026-11-24 (found by W1-5, whose `--no-provenance` made an imported manifest freezable):
    //   * `evolmoves import` writes `outputs.outputAbsPath: null` — it converts an analysis, it does not
    //     choose where a later run should write.
    //   * The REFERENCE CLI RUNS such a manifest: `ts/cli/evolmoves.ts:2199` is
    //     `if (manifest.outputs.outputAbsPath !== null) opts.output = …`, i.e. a null sink means "no
    //     `-o`", exactly as the `traceAbsPath` arm below already treats a null trace.
    //   * ⛔ But the native `mcmc` declares `output: String` REQUIRED (`args.rs:56`), so omitting the
    //     flag here produces a clap usage error (exit 2) instead of a run — STRICTLY WORSE for the
    //     reader than this named refusal.  MEASURED by building it both ways.
    //
    // So the gap is `mcmc --output`'s arity, not this function, and closing it is a PORT item in the
    // plan's W6.B register (it needs the reference's no-`-o` behaviour measured for the history, the
    // `--samples` sink and the `--rate4site` report prefix — three behaviours, not one).  Until then the
    // refusal stands and says which tier is narrower.
    let output = match outputs.get("outputAbsPath") {
        Some(Value::String(p)) if !p.is_empty() => p.clone(),
        _ => {
            return Err("launch: manifest has no outputs.outputAbsPath — an `evolmoves import` manifest \
                        does not choose one.  The reference CLI RUNS such a manifest (its `-o` is \
                        optional); the native `mcmc` requires `--output`, so this is a port gap in that \
                        flag's arity rather than a defect in the manifest.  Re-run with an explicit \
                        output: `evolmoves mcmc -i <input> -o <out.sto> …`, or add \
                        `\"outputAbsPath\"` to the manifest."
                .to_string())
        }
    };
    let trace = match outputs.get("traceAbsPath") {
        Some(Value::String(p)) if !p.is_empty() => Some(p.clone()),
        _ => None,
    };

    let mut argv: Vec<String> = vec![
        "evolmoves".to_string(),
        "mcmc".to_string(),
        "-i".to_string(),
        input,
        "-o".to_string(),
        output,
    ];
    if let Some(m) = model {
        argv.push("-m".to_string());
        argv.push(m);
    }
    if let Some(t) = trace {
        argv.push("--trace".to_string());
        argv.push(t);
    }
    argv.extend(flags);
    Ok(argv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nf() -> HashSet<String> {
        ["gtr", "gamma", "iterations", "seed", "no-gtr-normalize"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    /// ★ **A NULL OUTPUT SINK: the refusal must NAME THE PORT GAP, not just the missing field.**
    ///
    /// MEASURED: `evolmoves import` writes `outputs.outputAbsPath: null`, the REFERENCE CLI runs such a
    /// manifest (`ts/cli/evolmoves.ts:2199` treats null as "no `-o`"), and the native `mcmc` declares
    /// `--output` REQUIRED — so simply omitting the flag yields a clap usage error (exit 2), which is
    /// worse than a named refusal.  Found by W1-5's own help-text claim; recorded as a W6.B PORT item.
    ///
    /// This pins both halves so neither can drift: the refusal fires, it says WHICH TIER is narrower
    /// (so the next reader does not re-diagnose it as a manifest defect), and the narrow case with a
    /// real sink is unchanged — including the `traceAbsPath` arm, which always had the shape `output`
    /// will need when the port lands.
    #[test]
    fn a_null_output_sink_is_refused_naming_the_mcmc_arity_gap() {
        let manifest = |outputs: Value| -> Value {
            let mut m = Map::new();
            m.insert("options".into(), Value::Object(Map::new()));
            let mut inputs = Map::new();
            inputs.insert("inputAbsPath".into(), Value::String("/abs/in.sto".into()));
            m.insert("inputs".into(), Value::Object(inputs));
            m.insert("outputs".into(), outputs);
            Value::Object(m)
        };
        let outs = |o: Value, t: Value| -> Value {
            let mut x = Map::new();
            x.insert("outputAbsPath".into(), o);
            x.insert("traceAbsPath".into(), t);
            Value::Object(x)
        };
        let run = |outputs: Value| -> Result<Vec<String>, String> {
            let dir = std::env::temp_dir().join(format!("evm-launch-null-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("mkdir");
            let p = dir.join("manifest.json");
            std::fs::write(&p, serde_json::to_string(&manifest(outputs)).unwrap()).expect("write");
            let r = build_mcmc_argv(p.to_str().unwrap(), &nf());
            let _ = std::fs::remove_dir_all(&dir);
            r
        };

        // (1) the import shape: refused, with the cause named.
        let e = run(outs(Value::Null, Value::Null)).expect_err("a null sink must be refused");
        assert!(e.contains("no outputs.outputAbsPath"), "{e}");
        assert!(e.contains("reference CLI RUNS such a manifest"), "the refusal must name WHICH tier is narrower: {e}");
        assert!(e.contains("port gap"), "{e}");

        // (2) an EMPTY STRING is the same case — an `-o ""` argv would be a silent write to nowhere.
        assert!(run(outs(Value::String(String::new()), Value::Null)).is_err());

        // (3) the narrow case is UNCHANGED: a real sink still gets its flag, and so does a real trace.
        let c = run(outs(Value::String("/abs/out.sto".into()), Value::String("/abs/t.tsv".into())))
            .expect("a manifest with a sink must still build an argv");
        let oi = c.iter().position(|x| x == "-o").expect("-o must be present");
        assert_eq!(c[oi + 1], "/abs/out.sto");
        let ti = c.iter().position(|x| x == "--trace").expect("--trace must be present");
        assert_eq!(c[ti + 1], "/abs/t.tsv");
        // ...and a NULL trace is silently omitted, which is the shape `output` needs when W6.B lands.
        let d = run(outs(Value::String("/abs/out.sto".into()), Value::Null)).expect("ok");
        assert!(!d.contains(&"--trace".to_string()), "{d:?}");
    }

    #[test]
    fn overrides_only_plus_forced_iterations() {
        // gtr overridden true, gamma overridden 4, iterations 50 (override), seed 42 (default → but seed
        // is not force-emitted and == default ⇒ skipped).
        let mut opts = Map::new();
        opts.insert("gtr".into(), Value::Bool(true));
        opts.insert("gamma".into(), Value::String("4".into()));
        opts.insert("iterations".into(), Value::String("50".into()));
        opts.insert("seed".into(), Value::String("42".into()));
        let flags = manifest_option_flags(&opts, &nf()).unwrap();
        assert!(flags.contains(&"--gtr".to_string()));
        assert!(flags.windows(2).any(|w| w[0] == "--gamma" && w[1] == "4"));
        assert!(flags.windows(2).any(|w| w[0] == "--iterations" && w[1] == "50"));
    }

    #[test]
    fn unwired_override_rejects() {
        // An override on an option whose flag is not in native_flags ⇒ Err.
        let mut opts = Map::new();
        opts.insert("sampleIndel".into(), Value::Bool(true));
        let e = manifest_option_flags(&opts, &nf());
        assert!(e.is_err(), "unwired override must reject");
    }
}
