//! `mcmc --manifest <file>` — the run manifest JSON.
//!
//! ⛔ **This is NOT `manifest_builder::build_run_manifest`, and conflating them produces a manifest
//! of the wrong shape.**  The reference's `mcmc --manifest` uses `writeManifest` over the RAW,
//! commander-parsed options bag (`ts/cli/evolmoves.ts`), while `buildRunManifest` is the EvolBrew /
//! `import` path that assembles options from a `BuilderConfig`.  ✔ MEASURED: the two differ in both
//! size and content — `mcmc --manifest` writes **258** option keys on a plain protein run against
//! the builder's ~310 — so the builder cannot serve this flag.
//!
//! ★★ THE KEY SET AND THE VALUES ARE BOTH DERIVED, not hand-listed.  ✔ MEASURED against the live
//! reference, with ZERO discrepancies in either direction:
//!
//! ```text
//!   keys = {spec rows with a FIELD-level `default`}  251
//!        ∪ {negation booleans (--no-…)}                3
//!        ∪ {keys supplied on the command line}         4   (-i -m -o --manifest)
//!                                                   = 258  == the reference's count
//! ```
//!
//! ⛔⛔ **AND THE VALUES ARE STRINGS, not typed JSON** — 253 of the 258.  The manifest records
//! commander's bag BEFORE `coerceOption` types it, so an `int` option is `"1000"` and a `number`
//! option is `"0.3"`.  ✔ MEASURED by reading the reference's own output: `(kind, json type)` is
//! `int→str 27, number→str 209, enum→str 7, string→str 6, file→str 4, boolean→bool 3,
//! boolean→str 2`.  A port that emitted typed values would be wrong on 253 keys while looking
//! entirely reasonable, which is why this was measured before any of it was written.
//!
//! ★ The `boolean→bool 3` are exactly the three NEGATION booleans (`--no-gtr-normalize`,
//! `--no-cmixture-normalize`, `--no-realign-only-when-necessary`): commander stores a real `true`
//! for an absent `--no-x`.  The `boolean→str 2` are ordinary boolean flags whose spec `default` is
//! the STRING `"false"`, so they follow the general rule and need no special case.

use evolmoves::cli::options_spec::{specs_for, OptionSpec};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Every spelling of a flag that sets this option, e.g. `-i, --input <FILE>` ⇒ `["-i", "--input"]`.
fn flag_spellings(spec: &OptionSpec) -> Vec<String> {
    spec.cli_flag
        .split(',')
        .map(str::trim)
        .filter_map(|p| p.split_whitespace().next())
        .filter(|p| p.starts_with('-'))
        .map(str::to_string)
        .collect()
}

/// `true` when the flag is a `--no-…` negation boolean.  ⚠ Its spec `key` is the POSITIVE name
/// (`realignOnlyWhenNecessary`), so this cannot be read off the key.
fn is_negation(spec: &OptionSpec) -> bool {
    spec.cli_flag.contains("--no-")
}

/// Which option keys the user actually SUPPLIED, read from the raw argv.
///
/// ⚠ It must be the RAW argv, not the parsed `Cmd`: clap fills every field with its default, so a
/// parsed command cannot distinguish "the user passed `-n 1000`" from "`-n` defaulted to 1000" —
/// and the reference's bag contains a key only when commander set one.  (For a key that HAS a
/// default the distinction does not change the key set, but it does change the VALUE, since a
/// supplied value is recorded verbatim.)
pub fn supplied_keys(argv: &[String], specs: &[OptionSpec]) -> HashMap<String, Option<String>> {
    let mut by_flag: HashMap<String, &OptionSpec> = HashMap::new();
    for s in specs {
        for f in flag_spellings(s) {
            by_flag.insert(f, s);
        }
    }
    let mut out = HashMap::new();
    let mut i = 0;
    while i < argv.len() {
        let a = &argv[i];
        // `--flag=value` as well as `--flag value`.
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with('-') => (f.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        if let Some(spec) = by_flag.get(flag.as_str()) {
            // A boolean flag takes no value; everything else takes the next token.
            let takes_value = spec.cli_flag.contains('<');
            let v = if !takes_value {
                None
            } else if inline.is_some() {
                inline
            } else {
                i += 1;
                argv.get(i).cloned()
            };
            out.insert(spec.key.clone(), v);
        }
        i += 1;
    }
    out
}

/// The `options` bag, derived.  See the module docs for the measured rule.
pub fn manifest_options(argv: &[String]) -> Map<String, Value> {
    let specs = specs_for("mcmc");
    let supplied = supplied_keys(argv, &specs);
    let mut out = Map::new();
    for s in &specs {
        if let Some(v) = supplied.get(&s.key) {
            match v {
                // A flag WITH a value records the raw string verbatim.
                Some(raw) => out.insert(s.key.clone(), Value::String(raw.clone())),
                // ⛔⛔ A VALUELESS flag records a REAL JSON BOOLEAN, not a string — and a NEGATION
                //    flag records `false`.  ✔ MEASURED on the reference with `--gtr
                //    --no-gtr-normalize --sample-indel`: `gtr: true`, `gtrNormalize: false`,
                //    `sampleIndel: true`, while the untouched `cmixtureNormalize` is `true` and the
                //    spec-defaulted `minimalRealignEnvelope` is the STRING `"false"`.  So the type
                //    is decided by WHETHER COMMANDER SET IT, not by the option's `kind`: a boolean
                //    it set is a JSON boolean, a value it defaulted is the spec's string.
                None => out.insert(s.key.clone(), Value::Bool(!is_negation(s))),
            };
        } else if is_negation(s) {
            // An ABSENT `--no-x` leaves the positive option on, as a real JSON boolean.
            out.insert(s.key.clone(), Value::Bool(true));
        } else if let Some(d) = &s.default {
            out.insert(s.key.clone(), Value::String(d.clone()));
        }
        // No default, not supplied, not a negation ⇒ commander never set it ⇒ absent.
    }
    out
}

/// The whole manifest, in the reference's key order.
///
/// ⚠ `timestamp` / `git_sha` / `evolmoves_version` are the VOLATILE trio W1-5 identified: a golden
/// cell cannot freeze them, so they are parameters here rather than being read from the clock and
/// from HEAD inside this function.  `--no-provenance` passes `None` for all three, which is what
/// makes a `cli/*` golden cell of this subcommand possible at all.
#[allow(clippy::too_many_arguments)]
pub fn build_mcmc_manifest(
    argv: &[String],
    evolmoves_version: Option<&str>,
    git_sha: Option<&str>,
    timestamp: Option<&str>,
    input_abs: Option<&str>,
    model_abs: Option<&str>,
    output_abs: Option<&str>,
    trace_abs: Option<&str>,
) -> Value {
    let mut m = Map::new();
    m.insert("manifestVersion".into(), Value::from(1));
    // ⛔⛔ THE ONE FIELD THE TWO TIERS DO NOT AGREE ON, and matching it is IMPOSSIBLE rather than
    //     merely undesirable.  `readEvolmovesVersion()` resolves `package.json` through
    //     `__dirname`, which does not exist under ESM — so the reference's value is
    //     ENVIRONMENT-DEPENDENT: ✔ MEASURED `"0.0.0"` under `npx tsx` (the production CLI) and
    //     `"1.0.0"` under jest (which transforms to CJS).  There is therefore no single value a
    //     port could reproduce, and "match the reference" is not a well-defined instruction here.
    //     ⇒ this tier emits the TRUE version.  ✔ The field is INFORMATIONAL: `readManifest`
    //     validates `manifestVersion` and `command` and never reads this one, so emitting the
    //     truth costs no replay compatibility and is strictly better information.  The cross-tier
    //     gate EXCLUDES it by name with this reason, rather than pretending to a byte identity
    //     that cannot exist.  (The reference defect itself is already recorded in the W6.B
    //     register; it is a TS-side fix, not a port gap.)
    m.insert("evolmovesVersion".into(), match evolmoves_version {
        Some(v) => Value::String(v.into()),
        None => Value::String("0.0.0".into()),
    });
    m.insert("gitSha".into(), git_sha.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    m.insert("timestamp".into(), timestamp.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    m.insert("command".into(), Value::String("mcmc".into()));
    m.insert("options".into(), Value::Object(manifest_options(argv)));
    let mut inputs = Map::new();
    inputs.insert("inputAbsPath".into(), input_abs.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    inputs.insert("modelAbsPath".into(), model_abs.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    m.insert("inputs".into(), Value::Object(inputs));
    let mut outputs = Map::new();
    outputs.insert("outputAbsPath".into(), output_abs.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    outputs.insert("traceAbsPath".into(), trace_abs.map(|s| Value::String(s.into())).unwrap_or(Value::Null));
    m.insert("outputs".into(), Value::Object(outputs));
    Value::Object(m)
}
