//! import-B2 — the manifest SERIALIZATION layer: port of `ts/evolbrew/manifest-builder.ts`
//! (`validateComposition` / `assertComposition` / `buildManifestOptions` / `buildRunManifest`).
//!
//! Produces a `RunManifest` JSON byte-identical to the TS `evolmoves mcmc --manifest` / `import`
//! output: the `options` key ORDER matches because both iterate the options-spec table in order
//! (`parse_options` / `optionSpecsFor`) and serde_json is built with `preserve_order`; the only
//! non-deterministic fields (`timestamp`/`gitSha`/`evolmovesVersion`) are passed in via the config.
//!
//! Reuses N5 (`options_spec`: `parse_options`/`specs_for`/`is_negation_boolean`) + import-B1
//! (`plugin_descriptors`).  B3 (next) adds the BEAST→BuilderConfig mapping + wires `import` to write
//! manifest.json.

use crate::cli::options_spec::{is_negation_boolean, parse_options, specs_for};
use crate::cli::plugin_descriptors::{plugin_by_name, PluginDescriptor};
use serde_json::{Map, Value};

/// The PRESET alphabet kinds the M9 alphabet-mismatch check recognises (TS:
/// `(['dna','rna','protein','codon'] as const).find(k => k === config.alphabet)`).  Anything else
/// (a model file / auto-detect) leaves the kind unknown so the kernel validates it at run time.
const ALPHA_KINDS: [&str; 4] = ["dna", "rna", "protein", "codon"];

// ---------------------------------------------------------------------------
// plugin-registry helpers (ts/plugin-registry.ts)
// ---------------------------------------------------------------------------
fn plugin_serves_alphabet(d: &PluginDescriptor, alpha: Option<&str>) -> bool {
    match (&d.alphabet_kinds, alpha) {
        (Some(kinds), Some(a)) => kinds.iter().any(|k| k == a),
        _ => true, // no alphabetKinds, or unknown alphabet ⇒ permitted (kernel validates at run time)
    }
}

/// `exclusiveGroupsOf` — a Set built in TS order: exclusiveGroup, then exclusiveGroups, then the
/// ownsSubstitution/ownsIndel synthetic groups (dedup, insertion order preserved).
fn exclusive_groups_of(d: &PluginDescriptor) -> Vec<String> {
    let mut g: Vec<String> = Vec::new();
    let mut add = |s: String, g: &mut Vec<String>| {
        if !g.contains(&s) {
            g.push(s);
        }
    };
    if let Some(eg) = &d.exclusive_group {
        add(eg.clone(), &mut g);
    }
    if let Some(egs) = &d.exclusive_groups {
        for x in egs {
            add(x.clone(), &mut g);
        }
    }
    if d.owns_substitution {
        add("substitution-factor".to_string(), &mut g);
    }
    if d.owns_indel {
        add("indel-factor".to_string(), &mut g);
    }
    g
}

fn plugins_declared_conflict(a: &PluginDescriptor, b: &PluginDescriptor) -> bool {
    if a.name == b.name {
        return false;
    }
    a.conflicts_with.as_ref().is_some_and(|c| c.contains(&b.name))
        || b.conflicts_with.as_ref().is_some_and(|c| c.contains(&a.name))
}

// ---------------------------------------------------------------------------
// BuilderConfig (the dashboard/import form; deserialized from JSON)
// ---------------------------------------------------------------------------
#[derive(serde::Deserialize, Default, Clone)]
pub struct FeaturePath {
    pub feature: String,
    pub path: String,
}

#[derive(serde::Deserialize, Default)]
pub struct BuilderConfig {
    #[serde(rename = "activePlugins", default)]
    pub active_plugins: Vec<String>,
    /// Raw form values keyed by OPTION_SPECS key (string | bool | null in JSON; an ABSENT key ⇒ TS `undefined`).
    #[serde(rename = "optionValues", default)]
    pub option_values: Map<String, Value>,
    #[serde(rename = "inputPath", default)]
    pub input_path: Option<String>,
    #[serde(rename = "inputData", default)]
    pub input_data: Option<String>,
    #[serde(rename = "modelPath", default)]
    pub model_path: Option<String>,
    #[serde(rename = "modelData", default)]
    pub model_data: Option<String>,
    /// INLINE sidecars (feature + content) — passed through verbatim.
    #[serde(rename = "leafAnnotationData", default)]
    pub leaf_annotation_data: Option<Value>,
    #[serde(default)]
    pub alphabet: Option<String>,
    #[serde(rename = "substModel", default)]
    pub subst_model: Option<String>,
    #[serde(rename = "outputPath", default)]
    pub output_path: Option<String>,
    #[serde(rename = "tracePath", default)]
    pub trace_path: Option<String>,
    #[serde(rename = "leafAnnotations", default)]
    pub leaf_annotations: Option<Vec<FeaturePath>>,
    #[serde(rename = "evolmovesVersion", default)]
    pub evolmoves_version: Option<String>,
    /// string | null
    #[serde(rename = "gitSha", default)]
    pub git_sha: Option<Value>,
    #[serde(default)]
    pub timestamp: Option<String>,
}

// ---------------------------------------------------------------------------
// validateComposition (the manifest-path legality gate)
// ---------------------------------------------------------------------------
/// (code, message) — mirrors `CompositionViolation`.
pub type Violation = (&'static str, String);

fn resolve_active<'a>(
    config: &BuilderConfig,
    plugins: &'a [PluginDescriptor],
) -> Result<Vec<&'a PluginDescriptor>, String> {
    config
        .active_plugins
        .iter()
        .map(|name| plugin_by_name(plugins, name).ok_or_else(|| format!("manifest-builder: unknown plugin '{name}'")))
        .collect()
}

/// A JS-`undefined`-or-`''`-or-`false` emptiness test over an optionValues entry (`None` ⇒ undefined).
fn is_empty_val(v: Option<&Value>) -> bool {
    match v {
        None => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(Value::Bool(false)) => true,
        _ => false,
    }
}

pub fn validate_composition(config: &BuilderConfig, plugins: &[PluginDescriptor]) -> Result<Vec<Violation>, String> {
    let active = resolve_active(config, plugins)?;
    let mut v: Vec<Violation> = Vec::new();

    // (M-group) two active plugins in one exclusive group.
    let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for p in &active {
        for group in exclusive_groups_of(p) {
            match seen.get(&group) {
                Some(prior) if *prior != p.name => v.push((
                    "exclusive-group",
                    format!("manifest-builder: '{}' and '{}' both occupy the '{}' group; choose one.", p.name, prior, group),
                )),
                None => {
                    seen.insert(group, p.name.clone());
                }
                _ => {}
            }
        }
    }
    // (M2) declarative conflictsWith.
    for i in 0..active.len() {
        for j in (i + 1)..active.len() {
            if plugins_declared_conflict(active[i], active[j]) {
                v.push((
                    "conflicts-with",
                    format!("manifest-builder: '{}' and '{}' are mutually exclusive (conflictsWith); choose one.", active[i].name, active[j].name),
                ));
            }
        }
    }
    // (M5) requiresGroup.
    let mut active_groups: std::collections::HashSet<String> = std::collections::HashSet::new();
    for p in &active {
        for g in exclusive_groups_of(p) {
            active_groups.insert(g);
        }
    }
    for p in &active {
        if let Some(rg) = &p.requires_group {
            if !active_groups.contains(rg) {
                v.push((
                    "required-group",
                    format!("manifest-builder: '{}' requires an active '{}' plugin (e.g. a dated tree prior); select one.", p.name, rg),
                ));
            }
        }
    }
    // (M9) alphabet-mismatch on an explicit PRESET alphabet.
    let preset_kind: Option<&str> = if config.model_path.is_some() {
        None
    } else {
        config.alphabet.as_deref().filter(|a| ALPHA_KINDS.contains(a))
    };
    if let Some(kind) = preset_kind {
        for p in &active {
            if !plugin_serves_alphabet(p, Some(kind)) {
                let kinds = p.alphabet_kinds.clone().unwrap_or_default().join("/");
                v.push((
                    "alphabet-mismatch",
                    format!("manifest-builder: '{}' is defined only for {} data; it cannot run on the '{}' alphabet.", p.name, kinds, kind),
                ));
            }
        }
    }
    // (M10) requiresInput (shared top-level inputs).
    for p in &active {
        if let Some(reqs) = &p.requires_input {
            for key in reqs {
                let val = config.option_values.get(key);
                if val.is_none() || matches!(val, Some(Value::String(s)) if s.is_empty()) {
                    v.push((
                        "missing-required-input",
                        format!("manifest-builder: '{}' requires the '{}' input to be provided.", p.name, key),
                    ));
                }
            }
        }
    }
    // (M8) requiredOptionKeys (a plugin's own required sub-form option; a spec default satisfies it).
    let specs: Vec<_> = specs_for("mcmc");
    for p in &active {
        if let Some(reqs) = &p.required_option_keys {
            for key in reqs {
                let spec = specs.iter().find(|s| &s.key == key);
                // v = optionValues[key] ?? spec.default
                let provided = config.option_values.get(key).cloned();
                let effective = provided.or_else(|| spec.and_then(|s| s.default.clone()).map(Value::String));
                if is_empty_val(effective.as_ref()) {
                    let flag = spec.map(|s| s.cli_flag.clone()).unwrap_or_else(|| key.clone());
                    v.push((
                        "missing-required-option",
                        format!("manifest-builder: plugin '{}' requires option '{}' — supply a value for '{}'.", p.name, flag, key),
                    ));
                }
            }
        }
    }
    Ok(v)
}

pub fn assert_composition(config: &BuilderConfig, plugins: &[PluginDescriptor]) -> Result<(), String> {
    let violations = validate_composition(config, plugins)?;
    if violations.is_empty() {
        return Ok(());
    }
    let body = violations
        .iter()
        .map(|(code, msg)| format!("[{code}] {msg}"))
        .collect::<Vec<_>>()
        .join("\n  - ");
    Err(format!("manifest-builder: composition is not legal:\n  - {body}"))
}

/// validateSelection — the two selection-only violation classes (throws the FIRST).
fn validate_selection(active_plugins: &[String], plugins: &[PluginDescriptor]) -> Result<(), String> {
    let cfg = BuilderConfig {
        active_plugins: active_plugins.to_vec(),
        ..Default::default()
    };
    let violations = validate_composition(&cfg, plugins)?;
    if let Some((_, msg)) = violations
        .iter()
        .find(|(code, _)| *code == "exclusive-group" || *code == "conflicts-with")
    {
        return Err(msg.clone());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// buildManifestOptions
// ---------------------------------------------------------------------------
fn default_option_seed() -> Map<String, Value> {
    let mut seed = Map::new();
    for s in specs_for("mcmc") {
        if let Some(d) = &s.default {
            seed.insert(s.key.clone(), Value::String(d.clone()));
        }
    }
    seed
}

fn build_ownership_map(plugins: &[PluginDescriptor]) -> std::collections::HashMap<String, Vec<String>> {
    let mut owners: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    let mut add = |key: &str, name: &str, owners: &mut std::collections::HashMap<String, Vec<String>>| {
        let e = owners.entry(key.to_string()).or_default();
        if !e.iter().any(|n| n == name) {
            e.push(name.to_string());
        }
    };
    for p in plugins {
        add(&p.flag_key, &p.name, &mut owners);
        if let Some(ks) = &p.option_keys {
            for k in ks {
                add(k, &p.name, &mut owners);
            }
        }
        if let Some(sk) = &p.sampled_flag_key {
            add(sk, &p.name, &mut owners);
        }
    }
    owners
}

pub fn build_manifest_options(config: &BuilderConfig, plugins: &[PluginDescriptor]) -> Result<Map<String, Value>, String> {
    validate_selection(&config.active_plugins, plugins)?;

    let specs = specs_for("mcmc");
    let spec_by_key = |k: &str| specs.iter().find(|s| s.key == k);

    // (M9) preset-alphabet reject.
    let preset_kind: Option<&str> = if config.model_path.is_some() {
        None
    } else {
        config.alphabet.as_deref().filter(|a| ALPHA_KINDS.contains(a))
    };
    if let Some(kind) = preset_kind {
        for name in &config.active_plugins {
            if let Some(d) = plugins.iter().find(|p| &p.name == name) {
                if !plugin_serves_alphabet(d, Some(kind)) {
                    let kinds = d.alphabet_kinds.clone().unwrap_or_default().join("/");
                    return Err(format!("manifest-builder: '{}' is defined only for {} data; it cannot run on the '{}' alphabet.", d.name, kinds, kind));
                }
            }
        }
    }
    // (M10) requiresInput.
    for name in &config.active_plugins {
        if let Some(d) = plugins.iter().find(|p| &p.name == name) {
            if let Some(reqs) = &d.requires_input {
                for key in reqs {
                    let val = config.option_values.get(key);
                    if val.is_none() || matches!(val, Some(Value::String(s)) if s.is_empty()) {
                        return Err(format!("manifest-builder: '{}' requires the '{}' input to be provided.", d.name, key));
                    }
                }
            }
        }
    }

    let mut raw: Map<String, Value> = default_option_seed();

    // Turn on each selected plugin's selecting flag + imply time-tree.
    for name in &config.active_plugins {
        let p = plugin_by_name(plugins, name).ok_or_else(|| format!("manifest-builder: unknown plugin '{name}'"))?;
        // sampledFlagKey collapse (MixFrag/MixDom sample toggle): emit the SAMPLED flag, skip the fixed one.
        if let Some(sk) = &p.sampled_flag_key {
            let sv = config.option_values.get(sk);
            let truthy = matches!(sv, Some(Value::Bool(true))) || matches!(sv, Some(Value::String(s)) if !s.is_empty());
            if truthy {
                raw.insert(sk.clone(), config.option_values.get(sk).cloned().unwrap());
                if p.implies_time_tree {
                    raw.insert("timeTree".to_string(), Value::Bool(true));
                }
                continue;
            }
        }
        let spec = spec_by_key(&p.flag_key);
        let optional_arg = spec.map(|s| s.cli_flag.contains('[')).unwrap_or(false);
        if spec.map(|s| s.kind == "boolean").unwrap_or(false) {
            raw.insert(p.flag_key.clone(), Value::Bool(true));
        } else if config.option_values.get(&p.flag_key).is_none() {
            if optional_arg {
                raw.insert(p.flag_key.clone(), Value::Bool(true));
            } else {
                let flag = spec.map(|s| s.cli_flag.clone()).unwrap_or_else(|| p.flag_key.clone());
                return Err(format!(
                    "manifest-builder: plugin '{name}' is selected via the value-flag '{flag}'; supply a value for option '{}'.",
                    p.flag_key
                ));
            }
        }
        if p.implies_time_tree {
            raw.insert("timeTree".to_string(), Value::Bool(true));
        }
    }

    // (M1) ownership-aware overlay of user option values (skip a deselected plugin's stale value).
    let owners = build_ownership_map(plugins);
    let active_set: std::collections::HashSet<&String> = config.active_plugins.iter().collect();
    for (k, v) in &config.option_values {
        if v.is_null() {
            continue; // JSON null ⇒ treat as undefined (not overlaid); TS omits undefined entirely
        }
        if let Some(owned) = owners.get(k) {
            if !owned.is_empty() && !owned.iter().any(|n| active_set.contains(n)) {
                continue; // stale — owning plugin deselected
            }
        }
        raw.insert(k.clone(), v.clone());
    }

    // Pin mandatory inputs.
    if let Some(ip) = &config.input_path {
        raw.insert("input".to_string(), Value::String(ip.clone()));
    }
    if let Some(mp) = &config.model_path {
        raw.insert("model".to_string(), Value::String(mp.clone()));
    } else if config.model_data.is_some() {
        // inline model: launch materialises it; emit neither --model nor --alphabet.
    } else if let Some(alpha) = &config.alphabet {
        raw.insert("alphabet".to_string(), Value::String(alpha.clone()));
        if let Some(sm) = &config.subst_model {
            raw.insert("substModel".to_string(), Value::String(sm.clone()));
        }
    }
    if let Some(op) = &config.output_path {
        raw.insert("output".to_string(), Value::String(op.clone()));
    }
    if let Some(tp) = &config.trace_path {
        raw.insert("trace".to_string(), Value::String(tp.clone()));
    }
    if let Some(las) = &config.leaf_annotations {
        if !las.is_empty() {
            // TS (manifest-builder.ts:377): `raw.leafAnnotations = config.leafAnnotations.map(la =>
            // `${la.feature}=${la.path}`)` — an ARRAY of `feature=path` strings (the repeatable
            // --leaf-annotations collects an array), which parseOptions passes through verbatim.  NOT a
            // single comma-joined string.
            let arr: Vec<Value> = las
                .iter()
                .map(|la| Value::String(format!("{}={}", la.feature, la.path)))
                .collect();
            raw.insert("leafAnnotations".to_string(), Value::Array(arr));
        }
    }

    // Coerce via the SAME parse_options the CLI uses (spec-order ⇒ matches TS `out` key order).
    let mut parsed = parse_options(&raw, "mcmc");

    // Drop default negation-booleans (present ⇒ ON ⇒ omit; emit only when flipped OFF).
    // NB: `Map::shift_remove`, NOT `remove` — with serde_json's `preserve_order`, `remove` is a
    // swap_remove (O(1) but drags the LAST key into the hole), which would reorder the options vs
    // TS's `delete parsed[k]` (which preserves order).  shift_remove keeps spec order.
    for s in &specs {
        if is_negation_boolean(s) && parsed.get(&s.key) == Some(&Value::Bool(true)) {
            parsed.shift_remove(&s.key);
        }
    }
    // `manifest` is the write target, never a run-config key.
    parsed.shift_remove("manifest");

    // (M8) required-option validation.
    for name in &config.active_plugins {
        let p = plugin_by_name(plugins, name).ok_or_else(|| format!("manifest-builder: unknown plugin '{name}'"))?;
        if let Some(reqs) = &p.required_option_keys {
            for key in reqs {
                let val = parsed.get(key);
                if is_empty_val(val) {
                    let flag = spec_by_key(key).map(|s| s.cli_flag.clone()).unwrap_or_else(|| key.clone());
                    return Err(format!("manifest-builder: plugin '{name}' requires option '{flag}' — supply a value for '{key}'."));
                }
            }
        }
    }
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// buildRunManifest
// ---------------------------------------------------------------------------
/// Assemble the RunManifest as a `serde_json::Value` in the EXACT TS field/insertion order
/// (preserve_order makes the serialized key order match byte-for-byte).
pub fn build_run_manifest(config: &BuilderConfig, plugins: &[PluginDescriptor]) -> Result<Value, String> {
    if config.input_path.is_none() && config.input_data.is_none() {
        return Err("manifest-builder: an input alignment is required (inputPath or inputData)".to_string());
    }
    assert_composition(config, plugins)?;
    let options = build_manifest_options(config, plugins)?;

    // inputs — INSERTION order must mirror TS buildRunManifest (manifest-builder.ts:442-459): the
    // literal sets inputAbsPath + modelAbsPath, then the conditionals APPEND inputData, modelData,
    // leafAnnotationAbsPaths, leafAnnotationData in THAT order (NOT the RunManifest interface's
    // declaration order — JS/serde preserve_order follow insertion).
    let mut inputs = Map::new();
    inputs.insert("inputAbsPath".to_string(), Value::String(config.input_path.clone().unwrap_or_default()));
    inputs.insert(
        "modelAbsPath".to_string(),
        config.model_path.clone().map(Value::String).unwrap_or(Value::Null),
    );
    if let Some(id) = &config.input_data {
        inputs.insert("inputData".to_string(), Value::String(id.clone()));
    }
    if let Some(md) = &config.model_data {
        inputs.insert("modelData".to_string(), Value::String(md.clone()));
    }
    if let Some(las) = &config.leaf_annotations {
        if !las.is_empty() {
            inputs.insert(
                "leafAnnotationAbsPaths".to_string(),
                Value::Array(las.iter().map(|la| {
                    let mut m = Map::new();
                    m.insert("feature".to_string(), Value::String(la.feature.clone()));
                    m.insert("path".to_string(), Value::String(la.path.clone()));
                    Value::Object(m)
                }).collect()),
            );
        }
    }
    if let Some(lad) = &config.leaf_annotation_data {
        // Emit only when a non-empty array (TS: `length > 0`).
        if lad.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
            inputs.insert("leafAnnotationData".to_string(), lad.clone());
        }
    }

    let mut outputs = Map::new();
    outputs.insert("outputAbsPath".to_string(), config.output_path.clone().map(Value::String).unwrap_or(Value::Null));
    outputs.insert("traceAbsPath".to_string(), config.trace_path.clone().map(Value::String).unwrap_or(Value::Null));

    // top-level field order: manifestVersion, evolmovesVersion, gitSha, timestamp, command, options, inputs, outputs
    let mut m = Map::new();
    m.insert("manifestVersion".to_string(), Value::from(1));
    m.insert("evolmovesVersion".to_string(), Value::String(config.evolmoves_version.clone().unwrap_or_else(|| "0.0.0".to_string())));
    m.insert("gitSha".to_string(), config.git_sha.clone().unwrap_or(Value::Null));
    m.insert("timestamp".to_string(), Value::String(config.timestamp.clone().unwrap_or_default()));
    m.insert("command".to_string(), Value::String("mcmc".to_string()));
    m.insert("options".to_string(), Value::Object(options));
    m.insert("inputs".to_string(), Value::Object(inputs));
    m.insert("outputs".to_string(), Value::Object(outputs));
    Ok(Value::Object(m))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::plugin_descriptors::all_plugins;

    #[test]
    fn default_seed_nonempty_and_mcmc_scoped() {
        let seed = default_option_seed();
        assert!(seed.contains_key("iterations"));
        assert!(!seed.is_empty());
    }

    #[test]
    fn two_substitution_owners_conflict() {
        let plugins = all_plugins();
        let cfg = BuilderConfig {
            active_plugins: vec!["gtr".to_string(), "cat".to_string()],
            ..Default::default()
        };
        // either an exclusive-group or conflicts-with violation (both own substitution)
        let v = validate_composition(&cfg, &plugins).unwrap();
        assert!(!v.is_empty(), "expected a composition violation for gtr+cat");
    }

    #[test]
    fn minimal_manifest_builds_with_key_order() {
        let plugins = all_plugins();
        let cfg = BuilderConfig {
            active_plugins: vec![],
            input_path: Some("/tmp/x.sto".to_string()),
            evolmoves_version: Some("TEST".to_string()),
            git_sha: Some(Value::Null),
            timestamp: Some("TS".to_string()),
            ..Default::default()
        };
        let m = build_run_manifest(&cfg, &plugins).unwrap();
        let obj = m.as_object().unwrap();
        // top-level field order
        let keys: Vec<&String> = obj.keys().collect();
        assert_eq!(keys[0], "manifestVersion");
        assert_eq!(keys[1], "evolmovesVersion");
        assert_eq!(keys[4], "command");
        assert_eq!(keys[5], "options");
        assert!(obj["options"].as_object().unwrap().contains_key("iterations"));
    }
}
