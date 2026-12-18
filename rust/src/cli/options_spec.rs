//! N5 — the options-spec: `coerce_option` / `parse_options` / `is_negation_boolean`, ported from
//! `ts/options-spec.ts`.  MANIFEST infrastructure: lets the native binary PRODUCE / CONSUME a run
//! manifest's `options` object (the full ~380-key mcmc spec with defaults) byte-identically to TS.
//! It does NOT touch the run path (the mcmc chain still parses via clap) — purely additive.
//!
//! ★ **The spec DATA (defaults / kinds / choices) is AUTHORED HERE** since 2026-11-29, in
//! [`options_spec_table::OPTION_SPEC_TABLE`].  It used to be embedded from a committed
//! `options_spec_data.json` dumped from TypeScript's `OPTION_SPECS`; the owner reversed that
//! ("authorship moved to Rust now"), so the JSON is gone and `ts/options-spec.generated.ts` is emitted
//! from this crate by `npm run gen:options-spec`.  Only the coercion ALGORITHM is hand-ported.
//! `parseArg` (a function; 2 consensus-alignment number options) stays TypeScript-side and is
//! irrelevant here — `coerce_option` is kind/choices/default-driven, never `parseArg`.

use serde::Deserialize;
use serde_json::{Map, Value};

/// ★★ **W8-1 — ALL TEN keys, in a PINNED serialization order.**
///
/// ⛔ This struct used to read SIX of the ten and silently DISCARD four — `manifestRole`, `group`,
/// `mandatory` and `help`. Discarding is the part that mattered: `manifestRole` is what decides whether
/// an option BINDS a run's identity (the checkpoint fingerprint, the manifest), `mandatory` is a
/// validation fact, and `group`/`help` are the entire user-facing surface. A struct that drops them
/// cannot be the source of truth for the web layer (W8-2) or for a generated `options-spec.ts`, because
/// four tenths of the spec would not survive the trip.
///
/// ⚠ **The field order below is the CANONICAL one, and it is now the ONLY one.** While the spec was
/// generated from TypeScript object literals its key order followed each literal — over 484 entries
/// there were **7 distinct orders** (474 canonical; 3 put `default` before `group`, 2 moved `choices`),
/// which is why the W8-1 gate had to assert SEMANTIC rather than byte equality. Authoring the table in
/// Rust makes the order uniform by construction, so the emitted TypeScript IS byte-reproducible and
/// `native-cli-options-spec-generated.test.ts` asserts exactly that.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OptionSpec {
    pub command: String,
    pub key: String,
    #[serde(rename = "manifestRole")]
    pub manifest_role: crate::cli::options_spec_table::ManifestRole,
    #[serde(rename = "cliFlag")]
    pub cli_flag: String,
    pub kind: String,
    pub group: String,
    /// Present on 15 of 484 entries; absent means "not mandatory", so it is skipped rather than
    /// written as `false` — writing it would add a key the reference does not have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mandatory: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
    pub help: String,
}

/// ★ **Built from the AUTHORED table, not parsed from a committed JSON blob.**
///
/// Until 2026-11-29 this was `serde_json::from_str(include_str!("options_spec_data.json"))`, and that
/// JSON was generated FROM TypeScript — so TypeScript was the author of the native binary's own option
/// surface. The direction is now reversed (owner decision): [`options_spec_table::OPTION_SPEC_TABLE`]
/// is the source, and `ts/options-spec.generated.ts` is emitted from it.
///
/// ⚠ Allocates per call, exactly as the JSON parse did — every caller already treats this as
/// "materialise the table". Kept that way so the flip is behaviour-neutral rather than also a
/// performance change; if it ever shows up in a profile, a `OnceLock<Vec<OptionSpec>>` is the fix.
pub fn all_specs() -> Vec<OptionSpec> {
    crate::cli::options_spec_table::OPTION_SPEC_TABLE
        .iter()
        .map(|s| OptionSpec {
            command: s.command.to_string(),
            key: s.key.to_string(),
            manifest_role: s.manifest_role,
            cli_flag: s.cli_flag.to_string(),
            kind: s.kind.to_string(),
            group: s.group.to_string(),
            mandatory: s.mandatory,
            default: s.default.map(str::to_string),
            choices: s.choices.map(|c| c.iter().map(|x| x.to_string()).collect()),
            help: s.help.to_string(),
        })
        .collect()
}

/// Specs for one command, in registration order (OPTION_SPECS order, == commander / help order).
pub fn specs_for(command: &str) -> Vec<OptionSpec> {
    all_specs().into_iter().filter(|s| s.command == command).collect()
}

/// Port of `isNegationBoolean`: a `--no-…` boolean (commander keys it off the POSITIVE name and
/// defaults it TRUE).  Detected purely off the `--no-` cliFlag prefix.
pub fn is_negation_boolean(s: &OptionSpec) -> bool {
    s.kind == "boolean" && s.cli_flag.starts_with("--no-")
}

/// JS `!!v` for a JSON value (used by the boolean branch for a non-string, non-absent value):
/// null / false / 0 / "" ⇒ false; everything else ⇒ true.  (Strings are handled before this.)
fn js_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0 && !f.is_nan()).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

/// The raw value as the string JS would coerce it to for `parseInt`/`parseFloat`/`String(v)`
/// (`String(null)` === `"null"`, `String(true)` === `"true"`, numbers via their JS repr).
fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// JS `parseInt(String(v), 10)`: optional leading sign then base-10 digits, ignoring trailing
/// garbage; `None` ⇒ NaN (no leading integer).
fn js_parse_int(v: &Value) -> Option<i64> {
    let s = value_to_string(v);
    let t = s.trim_start();
    let bytes = t.as_bytes();
    let mut i = 0usize;
    let mut neg = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        neg = bytes[i] == b'-';
        i += 1;
    }
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None; // NaN
    }
    t[start..i].parse::<i64>().ok().map(|n| if neg { -n } else { n })
}

/// JS `parseFloat(String(v))`: a leading float (handles `Infinity`), else NaN.  Returns the f64
/// (possibly ±Infinity / NaN — the caller maps non-finite → JSON null).
fn js_parse_float(v: &Value) -> f64 {
    let s = value_to_string(v);
    let t = s.trim_start();
    if t.starts_with("Infinity") || t.starts_with("+Infinity") {
        return f64::INFINITY;
    }
    if t.starts_with("-Infinity") {
        return f64::NEG_INFINITY;
    }
    // Longest valid leading float prefix (JS parseFloat semantics: "1.5x" → 1.5).
    let bytes = t.as_bytes();
    let mut end = 0usize;
    let mut seen_dot = false;
    let mut seen_e = false;
    let mut seen_digit = false;
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_digit() {
            seen_digit = true;
            i += 1;
            end = i;
        } else if c == b'.' && !seen_dot && !seen_e {
            seen_dot = true;
            i += 1;
        } else if (c == b'e' || c == b'E') && !seen_e && seen_digit {
            seen_e = true;
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
        } else {
            break;
        }
    }
    if !seen_digit || end == 0 {
        return f64::NAN;
    }
    t[..end].parse::<f64>().unwrap_or(f64::NAN)
}

fn is_infinity_sentinel(v: &Value) -> bool {
    matches!(v, Value::String(s) if s == "Infinity")
        || matches!(v, Value::Number(n) if n.as_f64().map(|f| f.is_infinite()).unwrap_or(false))
}

/// Port of `coerceOption`.  Returns `None` exactly where TS yields `undefined` (an absent value-flag
/// with no default) — `JSON.stringify` OMITS those, so the caller omits the key.  A coerced
/// ±Infinity / NaN numeric ⇒ `Value::Null` (serde_json cannot hold a non-finite Number; matches TS
/// `JSON.stringify(Infinity)` === `null`).  `v` = `None` means the flag was ABSENT (TS `undefined`);
/// `Some(Value::Null)` is a PRESENT null (distinct — e.g. a manifest storing a coerced Infinity).
pub fn coerce_option(s: &OptionSpec, v: Option<&Value>) -> Option<Value> {
    // Booleans first (an absent flag is the default, never undefined).
    if s.kind == "boolean" {
        let dflt = match &s.default {
            Some(d) => d == "true",
            None => is_negation_boolean(s),
        };
        return Some(Value::Bool(match v {
            None => dflt,                               // absent ⇒ default
            Some(Value::String(sv)) => sv == "true",    // string 'true'/'false' (defaultOptionSeed path)
            Some(other) => js_truthy(other),            // !!v (incl. present null ⇒ false)
        }));
    }
    // Non-boolean: an ABSENT flag (TS `v === undefined`) with no default ⇒ undefined ⇒ omit.
    let v = match v {
        None => return None,
        Some(x) => x,
    };
    match s.kind.as_str() {
        "int" => {
            if is_infinity_sentinel(v) {
                return Some(Value::Null); // Infinity ⇒ JSON null
            }
            match js_parse_int(v) {
                Some(n) => Some(Value::from(n)),
                None => Some(Value::Null), // NaN ⇒ JSON null (incl. the Infinity-default round-trip null→Infinity→null)
            }
        }
        "number" => {
            let f = js_parse_float(v);
            if !f.is_finite() {
                return Some(Value::Null); // ±Infinity / NaN ⇒ JSON null
            }
            // JS `JSON.stringify` serializes an integer-valued Number WITHOUT a decimal point
            // (`JSON.stringify(0) === "0"`, `JSON.stringify(2.0) === "2"`), whereas serde_json emits an
            // f64 `0.0` as `"0.0"`.  Match JS: an integer-valued finite number in i64 range becomes an
            // integer `Number` (`-0.0` → `0`, like JS); only genuine fractions stay f64 (where Ryū's
            // shortest round-trip matches JS Number→string).
            if f == f.trunc() && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                return Some(Value::Number((f as i64).into()));
            }
            match serde_json::Number::from_f64(f) {
                Some(n) => Some(Value::Number(n)),
                None => Some(Value::Null),
            }
        }
        "enum" => {
            let sv = value_to_string(v);
            if let Some(ch) = &s.choices {
                if ch.contains(&sv) {
                    return Some(Value::String(sv));
                }
            }
            // Fall back to the default string; no default ⇒ TS returns undefined ⇒ omit.
            s.default.as_ref().map(|d| Value::String(d.clone()))
        }
        // file / string / default: pass through (string, present null, or `true` for optional-value flags).
        _ => Some(v.clone()),
    }
}

/// Port of `parseOptions`: coerce the raw opts for `command`, one entry per spec in registration
/// order, omitting keys whose coerced value is `undefined`.
pub fn parse_options(raw: &Map<String, Value>, command: &str) -> Map<String, Value> {
    let mut out = Map::new();
    for s in specs_for(command) {
        if let Some(cv) = coerce_option(&s, raw.get(&s.key)) {
            out.insert(s.key.clone(), cv);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn negation_boolean_defaults_true() {
        let specs = specs_for("mcmc");
        let gn = specs.iter().find(|s| s.key == "gtrNormalize").unwrap();
        assert!(is_negation_boolean(gn));
        assert_eq!(coerce_option(gn, None), Some(Value::Bool(true))); // omitted ⇒ ON
        assert_eq!(coerce_option(gn, Some(&json!(false))), Some(Value::Bool(false)));
    }

    #[test]
    fn positive_boolean_defaults_false() {
        let specs = specs_for("mcmc");
        let gtr = specs.iter().find(|s| s.key == "gtr").unwrap();
        assert_eq!(coerce_option(gtr, None), Some(Value::Bool(false)));
        assert_eq!(coerce_option(gtr, Some(&json!(true))), Some(Value::Bool(true)));
    }

    #[test]
    fn int_infinity_and_normal() {
        let specs = specs_for("mcmc");
        let bw = specs.iter().find(|s| s.key == "bandWidth").unwrap();
        assert_eq!(coerce_option(bw, None), None); // absent value-flag... but bandWidth has default 'Infinity'
        // Actually bandWidth has default 'Infinity' but coerceOption only applies default for booleans /
        // the Infinity-NaN round-trip; an ABSENT non-boolean returns undefined in TS too (commander fills
        // the default into `raw` before parseOptions).  So None ⇒ None here matches TS.
        assert_eq!(coerce_option(bw, Some(&json!("Infinity"))), Some(Value::Null));
        assert_eq!(coerce_option(bw, Some(&json!("5"))), Some(Value::from(5)));
        let it = specs.iter().find(|s| s.key == "iterations" && s.command == "mcmc").unwrap();
        assert_eq!(coerce_option(it, Some(&json!("1000"))), Some(Value::from(1000)));
    }

    #[test]
    fn enum_fallback_to_default() {
        let specs = specs_for("mcmc");
        let ra = specs.iter().find(|s| s.key == "reattachAttach").unwrap();
        assert_eq!(coerce_option(ra, Some(&json!("uniform"))), Some(Value::String("uniform".into())));
        assert_eq!(coerce_option(ra, Some(&json!("bogus"))), Some(Value::String("likelihood".into())));
    }
}

/// ★★ **W8-1 / W8-2 — the AUTHORED table projects all ten keys, and the projection cannot go vacuous.**
///
/// # What these assert now, and what they used to
///
/// Before 2026-11-29 the spec was a committed JSON blob generated FROM TypeScript, and these tests
/// asserted that `OptionSpec` round-tripped it without loss — the gate that caught W8-1's four
/// silently discarded keys (`manifestRole`, `group`, `mandatory`, `help`).
///
/// Authorship has since moved here (owner decision): [`options_spec_table::OPTION_SPEC_TABLE`] is the
/// source, the JSON is gone, and `ts/options-spec.generated.ts` is emitted from this crate. A
/// "round-trip" against a committed blob is therefore no longer a meaningful question — there is no
/// blob — and keeping the old tests would have meant keeping a file whose only purpose was to be
/// compared against.
///
/// ⚠ What IS still worth asserting, and is asserted below: the projection `SpecLit → OptionSpec →
/// JSON` carries every key, and the table cannot quietly become empty or lose a field. The
/// cross-tier half — that the committed TypeScript is exactly what this projects — lives in
/// `ts/__tests__/native-cli-options-spec-generated.test.ts`, which needs the built binary.
#[cfg(test)]
mod w8_projection_tests {
    use super::*;

    /// ⛔ Hand-written, not derived from the struct: a list derived from the thing under test always
    /// agrees with it, which is exactly how four keys stayed missing for as long as they did.
    const TEN_KEYS: &[&str] = &[
        "command", "key", "manifestRole", "cliFlag", "kind", "group", "mandatory", "default",
        "choices", "help",
    ];

    /// The seven keys every option must carry. `mandatory` / `default` / `choices` are optional by
    /// design (15 / 303 / 11 entries), which is why they are checked for presence SOMEWHERE instead.
    const ALWAYS_PRESENT: &[&str] =
        &["command", "key", "manifestRole", "cliFlag", "kind", "group", "help"];

    fn projected() -> Vec<serde_json::Map<String, Value>> {
        serde_json::from_str(&serde_json::to_string(&all_specs()).expect("serialize"))
            .expect("re-parse")
    }

    #[test]
    fn the_projection_carries_every_one_of_the_ten_keys() {
        let rows = projected();
        assert!(rows.len() >= 400, "spec shrank to {} entries", rows.len());
        for k in TEN_KEYS {
            let n = rows.iter().filter(|e| e.contains_key(*k)).count();
            assert!(
                n > 0,
                "no entry carries `{k}` — the projection lost a key the struct claims to model. This \
                 is the assertion that would have failed before W8-1, when four keys were parsed into \
                 nothing and serialized back as absent."
            );
        }
        for k in ALWAYS_PRESENT {
            let n = rows.iter().filter(|e| e.contains_key(*k)).count();
            assert_eq!(n, rows.len(), "`{k}` must be on every entry, found on {n}/{}", rows.len());
        }
    }

    /// ⛔ NON-VACUITY, and the one the table makes newly possible: a `help` string that is EMPTY would
    /// satisfy "the key is present" while destroying the user-facing surface CLAUDE.md governs.
    #[test]
    fn every_option_has_substantive_user_facing_help_and_a_unique_identity() {
        let specs = all_specs();
        assert_eq!(specs.len(), 484, "option count changed — update this and regenerate the TS");
        let mut seen = std::collections::HashSet::new();
        for s in &specs {
            assert!(
                s.help.trim().len() > 8,
                "`{}:{}` has placeholder help {:?} — help is USER-FACING: it says what the flag does \
                 and what values are valid",
                s.command, s.key, s.help
            );
            assert!(!s.cli_flag.trim().is_empty(), "`{}:{}` has no cliFlag", s.command, s.key);
            assert!(
                seen.insert((s.command.clone(), s.key.clone())),
                "duplicate option `{}:{}` — the key is how PARSE_ARG and every consumer address it",
                s.command, s.key
            );
        }
    }

    /// ⚠ ORDER is load-bearing: it is the clap/commander registration order, which determines `--help`
    /// listing order on BOTH tiers. A future "tidy" that sorts the table would silently reorder every
    /// help screen, so the grouping is pinned here.
    #[test]
    fn each_command_s_options_are_contiguous_in_the_table() {
        let specs = all_specs();
        let mut order: Vec<&str> = Vec::new();
        for s in &specs {
            if order.last().map(|c| *c != s.command.as_str()).unwrap_or(true) {
                assert!(
                    !order.contains(&s.command.as_str()),
                    "command `{}` appears in two separate blocks — entries for one command must be \
                     contiguous, because the table order IS the --help order",
                    s.command
                );
                order.push(s.command.as_str());
            }
        }
        assert_eq!(order.len(), 9, "command count changed: {order:?}");
    }
}
