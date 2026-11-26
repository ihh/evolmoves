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

/// A JSON value rendered the way a JavaScript template literal renders it — `${value}`.
///
/// ⛔ **Why this exists rather than `Value::to_string()`.** The two ported messages interpolate the
/// OFFENDING VALUE (*"has manifestVersion={v}, expected 1"*), and a gate pins both tiers on one
/// needle — so the rendering has to agree or the needle only ever matches one of them.  serde's
/// `to_string()` is JSON syntax and JS's is `String(v)` coercion, and ✔ MEASURED they disagree on four
/// of five shapes:
///
/// | manifest value | `Value::to_string()` | the reference | |
/// |---|---|---|---|
/// | `null` | `null` | `null` | ⚠ but an ABSENT key is `undefined` on both — the two are distinct |
/// | `"1"` | `"1"` | `1` | JS drops the quotes |
/// | `[1]` | `[1]` | `1` | JS joins array elements with `,` |
/// | `{"a":1}` | `{"a":1}` | `[object Object]` | |
/// | `1.5`, `true` | same | same | the two that already agreed |
///
/// None of those is a capability loss — both tiers REFUSE every one of them — but the first version of
/// this code claimed in a comment to "render the found value the way the reference does", which was a
/// Pattern-8 claim inside the one thing a reader checks a message against.
fn js_display(v: Option<&Value>) -> String {
    match v {
        // An ABSENT key is `undefined` in JS; an explicit `null` is `null`.  The distinction is
        // visible to the user and was collapsed in the first implementation.
        None => "undefined".to_string(),
        Some(Value::Null) => "null".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        // JS has one number type, so an integral float prints WITHOUT a fractional part: `String(2.0)`
        // is `"2"`, not `"2.0"`.
        Some(Value::Number(n)) => match n.as_f64() {
            Some(f) if f.fract() == 0.0 && f.is_finite() && f.abs() < 1e21 => format!("{}", f as i64),
            _ => n.to_string(),
        },
        // `String([1,2])` is `"1,2"`; `String([])` is `""`; nesting recurses the same way.
        Some(Value::Array(a)) => a.iter().map(|x| js_display(Some(x))).collect::<Vec<_>>().join(","),
        Some(Value::Object(_)) => "[object Object]".to_string(),
    }
}

/// The manifest ENVELOPE validation the reference runs before it looks at anything inside — ported.
///
/// ⛔ **This whole function was MISSING, and the native tier therefore ACCEPTED four manifest shapes the
/// reference refuses by name.**  MEASURED 2026-11-25, native vs `npx tsx ts/cli/evolmoves.ts`, same
/// fixtures, absolute paths both sides:
///
/// | manifest | native (before) | reference |
/// |---|---|---|
/// | `manifestVersion: 999` | **exit 0, RUNS** | exit 1 *"has manifestVersion=999, expected 1"* |
/// | `manifestVersion` absent | **exit 0, RUNS** | exit 1 *"has manifestVersion=undefined, expected 1"* |
/// | `command: "consensus-tree"` | **exit 0, RUNS AN MCMC** | exit 1 *"has command='consensus-tree', only 'mcmc' supported"* |
/// | `options: []` (an array) | **exit 0**, every option silently IGNORED | exit 1 *"required field 'options' must be an object"* |
///
/// ★ **The `command` row is the one that matters most, and it is worse than "a missing check".**
/// `commands/launch.rs` re-enters `dispatch` with the manifest-derived argv, and
/// [`manifest_option_flags`] does not exclude `checkpoint`/`resume` (both are `command: "mcmc"` entries
/// in the options spec).  ✔ MEASURED: a manifest declaring `command: "consensus-tree"` and carrying
/// `options.checkpoint` ran an **MCMC** and wrote a **15.6 kB resumable checkpoint**, exit 0, stderr
/// empty.  So an unvalidated `command` does not merely mislabel a run — it silently reaches the
/// snapshot path.
///
/// The two shapes the native already refused it refused for the WRONG REASON, with a message that
/// prescribes work on a defect that does not exist: a top-level JSON array, and `inputs` that is not an
/// object, both died *"launch: manifest has no input (inputData/inputAbsPath)"* — when the manifest is
/// not an object at all, or `inputs` is not. Those now fail on the envelope, naming what is actually
/// wrong.
///
/// ⚠ The reference's ORDER is reproduced, not just its checks: existence → parse → *is it an object* →
/// `manifestVersion` → `command` → the three required objects.  `manifestVersion` is therefore checked
/// BEFORE any path is resolved, which is why the reference refuses `999` without ever reporting a
/// missing input file — the property a format check exists to have.  Messages are the reference's, so
/// a gate can pin the same string against both tiers.
fn validate_manifest_envelope(m: &Value, manifest_path: &str) -> Result<(), String> {
    // (1) an object, not an array/scalar/null.  ⛔ `Value::as_object` is FALSE for an array, which is
    //     what `isRecord`'s `!Array.isArray` clause buys the reference; serde_json gives it for free.
    if !m.is_object() {
        return Err(format!("launch: invalid manifest at {manifest_path}: expected an object."));
    }
    // (2) the FORMAT version, exact, before anything is resolved.
    //
    //     ⛔ **`as_f64()`, NOT `as_u64()`, and that is a MEASURED correction.**  The first version of
    //     this check used `as_u64() != Some(1)` with a comment claiming it reproduced the reference's
    //     `!== 1` — it does not.  JavaScript has ONE number type, so `1.0 !== 1` and `1e0 !== 1` are
    //     both FALSE and the reference RUNS such a manifest; `serde_json` parses `1.0` as a float whose
    //     `as_u64()` is `None`, so the native REFUSED it.  ✔ MEASURED both ways: `manifestVersion: 1.0`
    //     ⇒ reference proceeds past this check, native (before the fix) *"has manifestVersion=1.0,
    //     expected 1"*.  An undeclared narrowing, introduced by a predicate that LOOKED stricter in a
    //     harmless way.
    //
    //     `as_f64() == Some(1.0)` is exact equality on the same IEEE double JS compares, so it agrees
    //     with the reference on every JSON value: ✔ accepts `1`, `1.0`, `1e0`; ✔ refuses `1.5`, `"1"`
    //     (a string is not a number in either language), `true` (JS `true !== 1` under `!==`), `[1]`,
    //     `null` and an absent key.
    let ver = m.get("manifestVersion");
    if ver.and_then(Value::as_f64) != Some(1.0) {
        return Err(format!(
            "launch: manifest at {manifest_path} has manifestVersion={}, expected 1",
            js_display(ver)
        ));
    }
    // (3) the SUBCOMMAND the manifest claims to describe.  See the note above: unvalidated, this one
    //     reaches the checkpoint writer.
    let cmd = m.get("command").and_then(Value::as_str);
    if cmd != Some("mcmc") {
        return Err(format!(
            "launch: manifest at {manifest_path} has command='{}', only 'mcmc' supported",
            js_display(m.get("command"))
        ));
    }
    // (4) the three required objects.  Reported one at a time, in the reference's own field order, so
    //     the message names a single actionable field rather than a set.
    for field in ["options", "inputs", "outputs"] {
        if !m.get(field).map(Value::is_object).unwrap_or(false) {
            return Err(format!(
                "launch: invalid manifest at {manifest_path}: required field '{field}' must be an object."
            ));
        }
    }
    let inputs = m.get("inputs").and_then(Value::as_object).expect("checked above");
    let outputs = m.get("outputs").and_then(Value::as_object).expect("checked above");
    // (5) the four resolved-path fields, with the reference's nullability per field.
    //
    //     ⚠ **Porting this does NOT narrow the native**, which is the question that had to be settled
    //     before copying it: `inputAbsPath` is REQUIRED-string here while the native's `resolve_path`
    //     accepts an inline `inputData` blob INSTEAD, so a literal port could have refused the
    //     self-contained browser manifests EvolBrew produces.  ✔ MEASURED: it cannot, because the
    //     single shared builder ALWAYS emits the key — `manifest_builder.rs:474` is
    //     `inputs.insert("inputAbsPath", config.input_path.clone().unwrap_or_default())`, mirroring
    //     `manifest-builder.ts:442-459` — so an inline manifest carries `inputAbsPath: ""` and passes.
    //     The reference's own type doc says exactly that: *"May be an empty string / placeholder when
    //     the alignment is carried INLINE in `inputData`"*.  A manifest OMITTING it is malformed on
    //     both tiers.
    //     ⛔ **ABSENT is NOT the same as `null`, and conflating them was a MEASURED divergence.**  The
    //     first version of this loop had `Some(Value::Null) | None => nullable`, i.e. it accepted a
    //     nullable field whose key was simply MISSING.  The reference does not: its predicate is
    //     `typeof value !== 'string' && !(nullable && value === null)`, and for an absent key `value`
    //     is `undefined`, which `=== null` is FALSE for — so it THROWS.  ✔ MEASURED: a manifest with
    //     `outputs.traceAbsPath` omitted (or `inputs.modelAbsPath` omitted) ⇒ reference exit 1
    //     *"'outputs.traceAbsPath' must be a string or null."*, native (before the fix) **exit 0, ran
    //     the chain**.  ⚠ `None` is therefore an error for EVERY row, nullable or not: `nullable`
    //     governs only whether an EXPLICIT `null` is allowed.
    for (label, value, nullable) in [
        ("inputs.inputAbsPath", inputs.get("inputAbsPath"), false),
        ("inputs.modelAbsPath", inputs.get("modelAbsPath"), true),
        ("outputs.outputAbsPath", outputs.get("outputAbsPath"), true),
        ("outputs.traceAbsPath", outputs.get("traceAbsPath"), true),
    ] {
        let ok = match value {
            Some(Value::String(_)) => true,
            Some(Value::Null) => nullable,
            _ => false, // ← includes None: an ABSENT key, which the reference refuses for every row
        };
        if !ok {
            let suffix = if nullable { " or null" } else { "" };
            return Err(format!(
                "launch: invalid manifest at {manifest_path}: '{label}' must be a string{suffix}."
            ));
        }
    }
    // (6) the optional inline blobs must be strings when present.
    for field in ["inputData", "modelData"] {
        match inputs.get(field) {
            None | Some(Value::String(_)) => {}
            _ => {
                return Err(format!(
                    "launch: invalid manifest at {manifest_path}: 'inputs.{field}' must be a string."
                ))
            }
        }
    }
    // (7) the leaf-annotation sidecar arrays.
    //
    //     ⚠ The native REPLAYS annotations through `options` (`--dates` / `--leaf-annotations` are
    //     ordinary `command: "mcmc"` spec entries carrying absolute paths, ✔ measured to survive a
    //     launch), not through these arrays — they exist so the REFERENCE can repoint a sidecar when
    //     launching from another cwd.  So this block is validation only: it cannot change which
    //     annotations a native run sees, and it stops a malformed sidecar declaration from being
    //     silently ignored on one tier and refused on the other.
    for (field, content_key) in [("leafAnnotationAbsPaths", "path"), ("leafAnnotationData", "content")] {
        let Some(entries) = inputs.get(field) else { continue };
        let well_formed = entries.as_array().map(|a| {
            a.iter().all(|e| {
                e.as_object().is_some_and(|o| {
                    o.get("feature").and_then(Value::as_str).is_some_and(|f| !f.trim().is_empty())
                        && o.get(content_key).and_then(Value::as_str).is_some()
                })
            })
        });
        if well_formed != Some(true) {
            return Err(format!(
                "launch: invalid manifest at {manifest_path}: 'inputs.{field}' must be an array of \
                 objects with a nonempty string 'feature' and string '{content_key}'."
            ));
        }
    }
    // (8) ⛔ **UNREGISTERED OPTION KEYS — the reference refuses them because of ISSUE #159, and the
    //     native was doing the precise thing that issue was filed to stop.**
    //
    //     `manifest_option_flags` resolves each key against the embedded options spec and its miss arm
    //     is `None => continue, // not an mcmc option ⇒ nothing to emit`.  ✔ MEASURED: a manifest
    //     carrying `sampleIndell` (one letter wrong) RAN natively with the flag silently dropped, exit
    //     0 — while the reference refuses by name, its comment reading *"reject option keys the `mcmc`
    //     command does not register, so a stale / hand-authored manifest can't silently no-op a
    //     misspelled flag"*.  A silently-dropped sampler flag is a different analysis reported as the
    //     requested one.
    //
    //     ★ Checked HERE rather than inside `manifest_option_flags`, deliberately: that function's
    //     `native_flags` argument is what the NATIVE BINARY wires, so a key the spec registers but the
    //     native has not ported must stay the existing *"not yet supported by the native binary"*
    //     refusal (a declared port gap), which is a different statement from *"that is not an option"*.
    //     This check asks only the reference's question — is the key in the SPEC — so the two refusals
    //     cannot be confused.
    let mcmc_specs = specs_for("mcmc");
    let mut registered: std::collections::HashSet<&str> =
        mcmc_specs.iter().map(|s| s.key.as_str()).collect();
    // ⚠ The reference's valid set is `optionSpecsFor('mcmc')` PLUS the commander GLOBALS
    //   (`for (const o of program.options) keys.add(o.attributeName())`).  ⛔ **The membership of that
    //   second set was MEASURED, not guessed, and the first attempt at this list was WRONG IN THE
    //   DANGEROUS DIRECTION.**  It read `["version", "help", "fast", "reproducible", "ledger"]`, on the
    //   reasoning that the native's globals live on the top-level clap `Cli` (in the `[[bin]]` crate,
    //   unreachable from this lib module) so erring permissive was safe.  ✔ MEASURED by putting each
    //   key in a manifest and launching it on both tiers: the reference ACCEPTS only `version` and
    //   **REFUSES `help`, `fast`, `reproducible` and `ledger`** with *"not registered on the `mcmc`
    //   command"*.  So four of the five entries made the native strictly MORE PERMISSIVE than the
    //   reference — and because `manifest_option_flags` then skips any key the spec does not know, each
    //   was **silently dropped**: precisely the issue-#159 defect this block exists to close,
    //   reintroduced through its own allow-list.
    //
    //   ⇒ exactly ONE entry.  commander's `program.options` on this CLI contributes `--version` and
    //   nothing else a manifest can carry; `help` is a commander COMMAND, not an option, so it is not
    //   in `program.options` either.  ✔ And `gpu` needs no entry: it IS a `command: "mcmc"` spec key.
    //   ⚠ A native-only global appearing in a manifest is a REAL error on both tiers now, which is the
    //   faithful answer — see the W6.A row on `launch` dropping the globals for why such a manifest
    //   cannot be honoured anyway.
    registered.insert("version");
    let mut unknown: Vec<&str> = m
        .get("options")
        .and_then(Value::as_object)
        .map(|o| o.keys().map(String::as_str).filter(|k| !registered.contains(*k)).collect())
        .unwrap_or_default();
    if !unknown.is_empty() {
        unknown.sort_unstable(); // a deterministic message, since a JSON object's order is the file's
        return Err(format!(
            "launch: manifest at {manifest_path} has option key(s) not registered on the `mcmc` \
             command: {}. A manifest naming an option that does not exist would run a DIFFERENT \
             analysis than it describes, with the key silently ignored.",
            unknown.join(", ")
        ));
    }
    Ok(())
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

    // ★ The reference's validation PREFIX, ported.  See `validate_manifest_envelope`.
    validate_manifest_envelope(&m, manifest_path)?;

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
            // ⚠ These two were ADDED 2026-11-25, and their absence is what
            // `validate_manifest_envelope` now catches: before it existed this fixture was a manifest
            // with no `manifestVersion` and no `command`, which the native accepted and the reference
            // refuses.  T-15 — broadening a predicate is a behaviour change for every row — so this
            // test's own fixture had to become a VALID manifest before it could still be about output
            // sinks.
            m.insert("manifestVersion".into(), Value::from(1));
            m.insert("command".into(), Value::String("mcmc".into()));
            m.insert("options".into(), Value::Object(Map::new()));
            let mut inputs = Map::new();
            inputs.insert("inputAbsPath".into(), Value::String("/abs/in.sto".into()));
            // ⚠ Explicitly null, not absent: block (5) refuses an ABSENT nullable field (the
            // reference's rule — `undefined === null` is false), so omitting this would make the
            // envelope fire before this test's own subject.  T-15 again.
            inputs.insert("modelAbsPath".into(), Value::Null);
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

    /// A valid envelope, for the cases below to perturb one field of.
    ///
    /// ⚠ **T-15, TWICE over, in this one helper** — a record worth keeping because it is the cheapest
    /// demonstration of the trap.  It was first written for blocks (1)-(4) with an EMPTY `inputs` and
    /// an EMPTY `outputs`; adding block (5) made `inputAbsPath` required, and then CORRECTING block (5)
    /// (absent ≠ null, the reference's actual rule) made all FOUR path fields required-or-explicitly-
    /// null.  Each time, the fixture stopped being a valid manifest and every case built on it started
    /// failing on the envelope instead of on its own subject.  ⇒ each case below perturbs exactly one
    /// field of a manifest that is otherwise VALID, which is what makes the message it asserts
    /// attributable to that field.
    fn envelope() -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("manifestVersion".into(), Value::from(1));
        m.insert("command".into(), Value::String("mcmc".into()));
        m.insert("options".into(), Value::Object(Map::new()));
        let mut inputs = Map::new();
        inputs.insert("inputAbsPath".into(), Value::String("/abs/in.sto".into()));
        inputs.insert("modelAbsPath".into(), Value::Null);
        m.insert("inputs".into(), Value::Object(inputs));
        let mut outputs = Map::new();
        outputs.insert("outputAbsPath".into(), Value::Null);
        outputs.insert("traceAbsPath".into(), Value::Null);
        m.insert("outputs".into(), Value::Object(outputs));
        m
    }

    /// ★ The ported validation prefix, every refusal MEASURED against the reference first.
    ///
    /// Each case below was run on both tiers before the fix (see `validate_manifest_envelope`'s table);
    /// four of them the native ACCEPTED with exit 0, and the worst — an unvalidated `command` — reached
    /// the checkpoint WRITER via `launch`'s re-dispatch.
    /// `js_display` must agree with a JavaScript template literal on every JSON shape, because the two
    /// ported messages interpolate the offending value and ONE needle is asserted against BOTH tiers.
    ///
    /// ✔ Every expectation here was MEASURED by running the same manifest through
    /// `npx tsx ts/cli/evolmoves.ts launch` and reading the message it printed — not derived from the
    /// ECMAScript spec.
    #[test]
    fn js_display_matches_a_javascript_template_literal() {
        let d = |v: Option<Value>| js_display(v.as_ref());
        assert_eq!(d(None), "undefined", "an ABSENT key");
        assert_eq!(d(Some(Value::Null)), "null", "an EXPLICIT null — distinct from absent");
        assert_eq!(d(Some(Value::String("1".into()))), "1", "JS drops a string's quotes");
        assert_eq!(d(Some(Value::String(String::new()))), "");
        assert_eq!(d(Some(Value::Bool(true))), "true");
        assert_eq!(d(Some(Value::from(1.5))), "1.5");
        assert_eq!(d(Some(Value::from(999))), "999");
        // An INTEGRAL float prints without a fractional part: JS `String(2.0)` is "2".
        assert_eq!(d(Some(Value::from(2.0_f64))), "2");
        assert_eq!(d(Some(Value::from(-1))), "-1");
        // Arrays join with ",", and nesting flattens the same way JS does.
        assert_eq!(d(Some(Value::from(vec![1]))), "1");
        assert_eq!(d(Some(Value::from(vec![1, 2]))), "1,2");
        assert_eq!(d(Some(Value::Array(vec![]))), "");
        assert_eq!(d(Some(serde_json::json!([[1, 2], 3]))), "1,2,3");
        // An object is the famous coercion.
        assert_eq!(d(Some(serde_json::json!({"a": 1}))), "[object Object]");
        // ...and the two messages really use it.
        let mut m = envelope();
        m.insert("manifestVersion".into(), Value::String("1".into()));
        let e = validate_manifest_envelope(&Value::Object(m), "/p/m.json").expect_err("refused");
        assert!(e.contains("manifestVersion=1,"), "unquoted, like the reference: {e}");
        assert!(!e.contains("\"1\""), "serde's JSON syntax must not leak into the message: {e}");
    }

    #[test]
    fn the_manifest_envelope_is_validated_the_way_the_reference_validates_it() {
        let v = |m: Value| validate_manifest_envelope(&m, "/p/m.json");

        // The control FIRST: a valid envelope must pass, or every assertion below is vacuous.
        v(Value::Object(envelope())).expect("a valid envelope must pass");

        // (1) not an object.  ⛔ An ARRAY is the interesting case: it is a JSON "container", and the
        //     reference needs an explicit `!Array.isArray` clause to reject it.  Before this check the
        //     native reported "manifest has no input (inputData/inputAbsPath)" — a confidently wrong
        //     diagnosis that sends the reader to the `inputs` block of a manifest that has no blocks.
        for bad in [Value::from(vec![1, 2, 3]), Value::Null, Value::from(7), Value::String("x".into())] {
            let e = v(bad.clone()).expect_err("not an object must be refused");
            assert!(e.contains("expected an object"), "{bad}: {e}");
            assert!(!e.contains("has no input"), "the OLD misleading message must be gone: {e}");
        }

        // (2) manifestVersion — exact, and the found value rendered as the reference renders it.
        let with = |k: &str, val: Value| {
            let mut m = envelope();
            m.insert(k.into(), val);
            Value::Object(m)
        };
        let without = |k: &str| {
            let mut m = envelope();
            m.remove(k);
            Value::Object(m)
        };
        let e = v(with("manifestVersion", Value::from(999))).expect_err("999 must be refused");
        assert!(e.contains("manifestVersion=999, expected 1"), "{e}");
        let e = v(without("manifestVersion")).expect_err("an absent version must be refused");
        assert!(e.contains("manifestVersion=undefined, expected 1"), "{e}");
        // ⚠ `!== 1` in the reference is also true for a STRING "1" and for 1.5 — a manifest written by
        //    a tool that quotes its numbers is NOT silently accepted on either tier.
        assert!(v(with("manifestVersion", Value::String("1".into()))).is_err());
        assert!(v(with("manifestVersion", Value::from(1.5))).is_err());
        assert!(v(with("manifestVersion", Value::Null)).is_err());
        assert!(v(with("manifestVersion", Value::Bool(true))).is_err(), "JS `true !== 1` under !==");
        assert!(v(with("manifestVersion", Value::from(vec![1]))).is_err());
        // ★★ AND THE OTHER DIRECTION, which the first implementation got WRONG: JavaScript has ONE
        //    number type, so `1.0 !== 1` and `1e0 !== 1` are both FALSE and the reference RUNS such a
        //    manifest.  ✔ MEASURED: with `as_u64()` the native refused `manifestVersion: 1.0` ("has
        //    manifestVersion=1.0, expected 1") while the reference proceeded past the check — an
        //    undeclared narrowing from a predicate that looked harmlessly stricter.
        v(with("manifestVersion", Value::from(1.0_f64))).expect("1.0 is the number 1 in JSON and in JS");
        v(with("manifestVersion", serde_json::json!(1e0))).expect("1e0 is the number 1");
        v(with("manifestVersion", Value::from(1u64))).expect("the ordinary integer form");

        // (3) command — the row that reached the checkpoint writer.
        let e = v(with("command", Value::String("consensus-tree".into()))).expect_err("refused");
        assert!(e.contains("command='consensus-tree', only 'mcmc' supported"), "{e}");
        let e = v(without("command")).expect_err("an absent command must be refused");
        assert!(e.contains("command='undefined'"), "{e}");
        assert!(v(with("command", Value::from(1))).is_err());

        // (4) the three required objects, named ONE at a time and in the reference's field order.
        for field in ["options", "inputs", "outputs"] {
            let e = v(without(field)).expect_err("a missing required object must be refused");
            assert!(e.contains(&format!("required field '{field}' must be an object")), "{e}");
            // An ARRAY is the shape that silently worked: `options: []` ran with every option IGNORED.
            let e = v(with(field, Value::from(Vec::<i32>::new()))).expect_err("an array must be refused");
            assert!(e.contains(&format!("required field '{field}' must be an object")), "{e}");
            assert!(v(with(field, Value::Null)).is_err());
        }
        // Order: with BOTH `options` and `outputs` broken, `options` is named — the reference's order.
        let mut m = envelope();
        m.insert("options".into(), Value::Null);
        m.insert("outputs".into(), Value::Null);
        let e = v(Value::Object(m)).expect_err("refused");
        assert!(e.contains("'options'"), "{e}");
        assert!(!e.contains("'outputs'"), "one actionable field at a time: {e}");

        // ★ ORDER ACROSS the checks: `manifestVersion` is validated BEFORE `command` and before the
        //   required objects, which is why the reference refuses a bad version without ever reporting a
        //   missing input file.  With all three broken, the VERSION is what the user is told.
        let mut m = envelope();
        m.insert("manifestVersion".into(), Value::from(999));
        m.insert("command".into(), Value::String("nope".into()));
        m.remove("inputs");
        let e = v(Value::Object(m)).expect_err("refused");
        assert!(e.contains("manifestVersion=999"), "the FORMAT check must win: {e}");
        assert!(!e.contains("command="), "{e}");
        assert!(!e.contains("required field"), "{e}");
    }

    /// The four resolved-path fields, the inline blobs, and the annotation sidecars.
    ///
    /// ★ **The load-bearing assertion here is the LAST one: the self-contained shape still passes.**
    /// `inputs.inputAbsPath` is a REQUIRED string in the reference while the native's `resolve_path`
    /// accepts an inline `inputData` blob instead, so porting the type check could have refused the
    /// browser-built manifests EvolBrew produces. It does not, because the shared builder always emits
    /// the key (`manifest_builder.rs:474`, mirroring `manifest-builder.ts:442-459`) and an inline
    /// manifest therefore carries `inputAbsPath: ""` — which the reference's own type doc describes as
    /// the intended placeholder. ✔ Confirmed end-to-end: that manifest launches natively and writes
    /// its output.
    #[test]
    fn the_path_fields_and_sidecars_are_type_checked_without_narrowing_the_inline_shape() {
        let v = |m: Value| validate_manifest_envelope(&m, "/p/m.json");
        // ⚠ Built by EXTENDING `envelope()`'s own `inputs`, not by constructing a fresh map — the
        //   fresh-map version omitted `modelAbsPath` and so tripped block (5) instead of the field
        //   under test.  T-15 bit this helper too; deriving from the valid fixture makes it
        //   structurally unable to recur.
        let with_inputs = |f: &str, val: Value| {
            let mut m = envelope();
            let mut i = m.get("inputs").and_then(Value::as_object).cloned().expect("envelope inputs");
            i.insert(f.into(), val);
            m.insert("inputs".into(), Value::Object(i));
            Value::Object(m)
        };

        // (5) nullability is PER FIELD: `inputAbsPath` required-string, the other three nullable.
        let mut m = envelope();
        m.insert("inputs".into(), Value::Object(Map::new())); // inputAbsPath absent
        let e = v(Value::Object(m)).expect_err("an absent inputAbsPath must be refused");
        assert!(e.contains("'inputs.inputAbsPath' must be a string."), "{e}");
        assert!(!e.contains("or null"), "inputAbsPath is NOT nullable; the message must not say it is: {e}");
        let e = v(with_inputs("inputAbsPath", Value::from(42))).expect_err("a non-string must be refused");
        assert!(e.contains("'inputs.inputAbsPath' must be a string."), "{e}");
        // ⛔ The OLD message is gone: it blamed a missing input when the field was merely mistyped.
        assert!(!e.contains("has no input"), "{e}");
        // A nullable field accepts EXPLICIT null AND a string, and says "or null" when it refuses.
        assert!(v(with_inputs("modelAbsPath", Value::Null)).is_ok());
        assert!(v(with_inputs("modelAbsPath", Value::String("/m.json".into()))).is_ok());
        let e = v(with_inputs("modelAbsPath", Value::from(1))).expect_err("refused");
        assert!(e.contains("must be a string or null."), "{e}");

        // ★★ ABSENT is NOT null, for EVERY row including the nullable ones — a MEASURED divergence the
        //    first version of this loop had backwards (it accepted an absent nullable key and the
        //    reference refuses it; measured, a manifest with `traceAbsPath` omitted ran natively and
        //    was refused by the reference).  ⛔ And the two `outputs.*` rows were asserted by NOTHING
        //    at all, so deleting them left the suite green.
        for (container, key, nullable) in [
            ("inputs", "modelAbsPath", true),
            ("outputs", "outputAbsPath", true),
            ("outputs", "traceAbsPath", true),
        ] {
            // present-and-null ⇒ OK; present-and-mistyped ⇒ refused naming THIS field; ABSENT ⇒ refused.
            let build = |val: Option<Value>| {
                let mut m = envelope();
                let mut c = m.get(container).and_then(Value::as_object).cloned().unwrap_or_default();
                if container == "inputs" {
                    c.insert("inputAbsPath".into(), Value::String("/abs/in.sto".into()));
                }
                // Every OTHER nullable row must be present-and-null, or it would be the one that fires.
                for (c2, k2, _) in [
                    ("inputs", "modelAbsPath", true),
                    ("outputs", "outputAbsPath", true),
                    ("outputs", "traceAbsPath", true),
                ] {
                    if c2 == container && k2 != key {
                        c.insert(k2.into(), Value::Null);
                    }
                }
                let mut other = m
                    .get(if container == "inputs" { "outputs" } else { "inputs" })
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if container == "inputs" {
                    other.insert("outputAbsPath".into(), Value::Null);
                    other.insert("traceAbsPath".into(), Value::Null);
                } else {
                    other.insert("inputAbsPath".into(), Value::String("/abs/in.sto".into()));
                    other.insert("modelAbsPath".into(), Value::Null);
                }
                m.insert(
                    if container == "inputs" { "outputs".into() } else { "inputs".into() },
                    Value::Object(other),
                );
                match val {
                    Some(x) => {
                        c.insert(key.into(), x);
                    }
                    None => {
                        c.remove(key);
                    }
                }
                m.insert(container.into(), Value::Object(c));
                Value::Object(m)
            };
            let label = format!("'{container}.{key}'");
            // ⚠ The loop body below is written for the NULLABLE rows only (it asserts that an explicit
            //   null PASSES).  `assert!(nullable)` guards that premise rather than decorating it: the
            //   non-nullable row (`inputs.inputAbsPath`) is covered separately above, and if it were
            //   ever added to this list the "explicit null must pass" expectation would be wrong.
            assert!(nullable, "{label} is in the nullable-row loop but is not nullable");
            v(build(Some(Value::Null))).unwrap_or_else(|e| panic!("{label} explicit null must pass: {e}"));
            let e = v(build(Some(Value::from(1)))).unwrap_err();
            assert!(e.contains(&label), "a mistyped {label} must name THAT field: {e}");
            let e = v(build(None)).unwrap_err();
            assert!(e.contains(&label), "an ABSENT {label} must be refused, naming it: {e}");
        }

        // (6) the inline blobs: absent is fine, a string is fine, anything else is refused.
        assert!(v(with_inputs("inputData", Value::String("> a\nAC\n".into()))).is_ok());
        let e = v(with_inputs("modelData", Value::from(7))).expect_err("refused");
        assert!(e.contains("'inputs.modelData' must be a string."), "{e}");

        // (7) the annotation sidecars: every malformed shape the reference enumerates.
        let entry = |feature: Value, key: &str, content: Value| {
            let mut o = Map::new();
            o.insert("feature".into(), feature);
            o.insert(key.into(), content);
            Value::Array(vec![Value::Object(o)])
        };
        for field in ["leafAnnotationAbsPaths", "leafAnnotationData"] {
            let key = if field == "leafAnnotationAbsPaths" { "path" } else { "content" };
            // absent ⇒ fine
            assert!(v(Value::Object(envelope())).is_ok());
            // well-formed ⇒ fine
            assert!(v(with_inputs(field, entry(Value::String("sampling.date".into()), key, Value::String("/d.tsv".into())))).is_ok());
            // not an array
            assert!(v(with_inputs(field, Value::String("nope".into()))).is_err());
            // an entry that is not an object
            assert!(v(with_inputs(field, Value::Array(vec![Value::from(1)]))).is_err());
            // ⚠ a WHITESPACE-ONLY feature, not merely an empty one — the reference tests
            //   `feature.trim() === ''`, so `" "` must be refused too.
            for blank in ["", " ", "\t"] {
                let e = v(with_inputs(field, entry(Value::String(blank.into()), key, Value::String("/d.tsv".into()))))
                    .expect_err("a blank feature must be refused");
                assert!(e.contains(&format!("'inputs.{field}' must be an array")), "{e}");
            }
            // a non-string content/path
            assert!(v(with_inputs(field, entry(Value::String("f".into()), key, Value::from(1)))).is_err());
        }

        // (8) unregistered option keys — issue #159's defect, reintroduced natively and now closed.
        let with_opt = |k: &str, val: Value| {
            let mut m = envelope();
            let mut o = Map::new();
            o.insert(k.into(), val);
            m.insert("options".into(), Value::Object(o));
            Value::Object(m)
        };
        let e = v(with_opt("sampleIndell", Value::Bool(true))).expect_err("a misspelled key must be refused");
        assert!(e.contains("not registered on the `mcmc` command: sampleIndell"), "{e}");
        assert!(e.contains("silently ignored"), "say WHY it matters: {e}");
        // A REGISTERED key passes.
        assert!(v(with_opt("sampleIndel", Value::Bool(true))).is_ok());
        // ★★ THE GLOBALS LIST, MEASURED AGAINST THE REFERENCE RATHER THAN REASONED ABOUT.  The first
        //    version of this block accepted five names on the argument that the native's globals live
        //    on the top-level clap `Cli` and erring permissive was safe.  ✔ Measured by putting each
        //    key in a manifest and launching it on BOTH tiers: the reference accepts only `version`
        //    and REFUSES the other four — so the native had been made strictly more permissive, and
        //    each extra key was then SILENTLY DROPPED by `manifest_option_flags`, which is the
        //    issue-#159 defect this very block exists to close.
        assert!(v(with_opt("version", Value::Bool(true))).is_ok(), "commander contributes --version");
        assert!(v(with_opt("gpu", Value::Bool(true))).is_ok(), "`gpu` is a command:'mcmc' SPEC key");
        for native_only in ["fast", "reproducible", "ledger", "help"] {
            let e = v(with_opt(native_only, Value::Bool(true)))
                .expect_err("a native-only global must be refused — the reference refuses it");
            assert!(e.contains("not registered on the `mcmc` command"), "{native_only}: {e}");
        }
        // Two unknown keys are reported TOGETHER and SORTED, so the message is deterministic (a JSON
        // object's key order is the file's, and serde_json preserves it).
        let mut m = envelope();
        let mut o = Map::new();
        o.insert("zzz".into(), Value::Bool(true));
        o.insert("aaa".into(), Value::Bool(true));
        m.insert("options".into(), Value::Object(o));
        let e = v(Value::Object(m)).expect_err("refused");
        assert!(e.contains("aaa, zzz"), "both keys, sorted: {e}");

        // ★★ NO NARROWING: the self-contained browser shape — `inputAbsPath: ""` plus an inline blob —
        //    is exactly what the shared builder emits for a run with no input PATH, and it must pass.
        let mut m = envelope();
        let mut i = Map::new();
        i.insert("inputAbsPath".into(), Value::String(String::new()));
        i.insert("modelAbsPath".into(), Value::Null);
        i.insert("inputData".into(), Value::String("# STOCKHOLM 1.0\nA AC\nB AG\n//\n".into()));
        m.insert("inputs".into(), Value::Object(i));
        v(Value::Object(m)).expect("the EvolBrew self-contained manifest shape must still pass");
    }
}
