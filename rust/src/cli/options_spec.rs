//! N5 — the options-spec: `coerce_option` / `parse_options` / `is_negation_boolean`, ported from
//! `ts/options-spec.ts`.  MANIFEST infrastructure: lets the native binary PRODUCE / CONSUME a run
//! manifest's `options` object (the full ~375-key mcmc spec with defaults) byte-identically to TS.
//! It does NOT touch the run path (the mcmc chain still parses via clap) — purely additive.
//!
//! The spec DATA (defaults / kinds / choices) is EMBEDDED from the committed
//! `options_spec_data.json` (dumped from `OPTION_SPECS` by
//! `ts/experiments/rust-port/dump-options-spec.ts`; a TS drift-guard keeps the two in sync).  Only the
//! coercion ALGORITHM is hand-ported.  `parseArg` (a function; 2 consensus-alignment number options)
//! is irrelevant — `coerceOption` is kind/choices/default-driven, never `parseArg`.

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
/// ⚠ **The field order below is the CANONICAL one, and it is NOT byte-reproducible against the committed
/// JSON — measured, and said out loud rather than discovered later.** The committed
/// `options_spec_data.json` is generated from TypeScript object literals, so its key order follows each
/// literal: over 479 entries there are **7 distinct orders**, with 474 matching the canonical one and 5
/// deviating (3 put `default` before `group`, 2 move `choices`). A fixed Rust struct cannot reproduce a
/// per-entry order, so the round-trip gate asserts SEMANTIC equality over all ten keys — which is what
/// the plan asks for — and byte-equality stays the TypeScript generator's job.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OptionSpec {
    pub command: String,
    pub key: String,
    #[serde(rename = "manifestRole")]
    pub manifest_role: String,
    #[serde(rename = "cliFlag")]
    pub cli_flag: String,
    pub kind: String,
    pub group: String,
    /// Present on 15 of 479 entries; absent means "not mandatory", so it is skipped rather than
    /// written as `false` — writing it would add a key the reference does not have.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mandatory: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
    pub help: String,
}

static SPEC_JSON: &str = include_str!("options_spec_data.json");

pub fn all_specs() -> Vec<OptionSpec> {
    serde_json::from_str(SPEC_JSON).expect("options_spec_data.json must parse")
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

/// ★★ **W8-1's round-trip gate: ALL TEN keys survive, not the six the struct used to read.**
#[cfg(test)]
mod w8_roundtrip_tests {
    use super::*;

    /// The ten keys the committed spec carries. ⛔ Hand-written, not derived from the struct: a list
    /// derived from the thing under test always agrees with it, which is exactly how four keys went
    /// missing for as long as they did.
    const TEN_KEYS: &[&str] = &[
        "command", "key", "manifestRole", "cliFlag", "kind", "group", "mandatory", "default",
        "choices", "help",
    ];

    fn raw() -> Vec<serde_json::Map<String, Value>> {
        serde_json::from_str::<Vec<serde_json::Map<String, Value>>>(SPEC_JSON)
            .expect("options_spec_data.json parses as objects")
    }

    /// Every key present in the committed JSON is a key the struct round-trips — the assertion that
    /// would have failed before W8-1, when `manifestRole` / `group` / `mandatory` / `help` were parsed
    /// into nothing and serialized back as absent.
    #[test]
    fn every_committed_key_survives_the_round_trip() {
        let before = raw();
        let specs = all_specs();
        assert_eq!(before.len(), specs.len(), "entry count changed on parse");
        let after: Vec<serde_json::Map<String, Value>> =
            serde_json::from_str(&serde_json::to_string(&specs).expect("serialize"))
                .expect("re-parse");

        let mut dropped: Vec<String> = Vec::new();
        for (i, (b, a)) in before.iter().zip(after.iter()).enumerate() {
            for (k, v) in b {
                match a.get(k) {
                    None => dropped.push(format!("entry {i} ({}): key `{k}` DROPPED", b["key"])),
                    Some(av) if av != v => {
                        dropped.push(format!("entry {i} ({}): `{k}` {v} -> {av}", b["key"]))
                    }
                    _ => {}
                }
            }
            for k in a.keys() {
                if !b.contains_key(k) {
                    dropped.push(format!("entry {i} ({}): key `{k}` INVENTED", b["key"]));
                }
            }
        }
        assert!(dropped.is_empty(), "round-trip is lossy:\n  {}", dropped.join("\n  "));
    }

    /// ⛔ NON-VACUITY: the round-trip above proves nothing unless the committed JSON actually CONTAINS
    /// all ten keys. If the generator ever stopped emitting `help`, the comparison would pass over a
    /// spec that no longer has it.
    #[test]
    fn the_committed_spec_contains_all_ten_keys() {
        let before = raw();
        assert!(before.len() >= 400, "spec shrank to {} entries", before.len());
        for k in TEN_KEYS {
            let n = before.iter().filter(|e| e.contains_key(*k)).count();
            assert!(n > 0, "no entry carries `{k}` — the spec lost a key the struct claims to model");
        }
        // The four that were silently discarded before W8-1 are on EVERY entry; asserting that
        // separately keeps "present somewhere" from passing for them.
        for k in ["command", "key", "manifestRole", "cliFlag", "kind", "group", "help"] {
            let n = before.iter().filter(|e| e.contains_key(k)).count();
            assert_eq!(n, before.len(), "`{k}` must be on every entry, found on {n}/{}", before.len());
        }
    }

    /// ⚠ The committed key ORDER varies by entry, so byte-identity is not available — stated as a
    /// CHECKED fact so nobody writes a byte gate that cannot pass.
    #[test]
    fn the_committed_key_order_is_not_uniform_so_byte_identity_is_unavailable() {
        let orders: std::collections::HashSet<Vec<String>> =
            raw().iter().map(|e| e.keys().cloned().collect()).collect();
        assert!(
            orders.len() > 1,
            "the committed spec now has ONE key order ({} entries). Byte-identical re-serialization \
             may have become possible — if so, add a byte gate and retire this test; do not simply \
             delete it.",
            raw().len()
        );
    }
}
