//! The plugin-descriptor registry (import-B1) — the Rust side of `allPlugins()`.
//!
//! The native binary embeds `plugin_descriptors.json` (dumped from TS `allPlugins()` by
//! `ts/experiments/rust-port/dump-plugin-descriptors.ts`, drift-guarded by
//! `ts/__tests__/plugin-descriptors-dump-parity.test.ts`) and parses the fields the manifest path
//! (`buildManifestOptions` / `validateComposition`, import-B2) consumes.  Data comes from the dump —
//! only the field SELECTION is declared here (serde ignores the many UI/doc fields we don't need).
//!
//! This is the import-B1 foundation; the consumer (`build_manifest_options`) is import-B2.

use serde::Deserialize;

/// The subset of `PluginDescriptor` fields the manifest path reads.  serde ignores every other field
/// present in the JSON (displayName / category / parameters / operators / doc / …).
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct PluginDescriptor {
    pub name: String,
    #[serde(rename = "flagKey")]
    pub flag_key: String,
    #[serde(rename = "cliFlag", default)]
    pub cli_flag: Option<String>,
    #[serde(rename = "exclusiveGroup", default)]
    pub exclusive_group: Option<String>,
    #[serde(rename = "exclusiveGroups", default)]
    pub exclusive_groups: Option<Vec<String>>,
    #[serde(rename = "impliesTimeTree", default)]
    pub implies_time_tree: bool,
    #[serde(rename = "sampledFlagKey", default)]
    pub sampled_flag_key: Option<String>,
    #[serde(rename = "optionKeys", default)]
    pub option_keys: Option<Vec<String>>,
    #[serde(rename = "conflictsWith", default)]
    pub conflicts_with: Option<Vec<String>>,
    #[serde(rename = "requiresGroup", default)]
    pub requires_group: Option<String>,
    #[serde(rename = "requiredOptionKeys", default)]
    pub required_option_keys: Option<Vec<String>>,
    #[serde(rename = "requiresInput", default)]
    pub requires_input: Option<Vec<String>>,
    #[serde(rename = "alphabetKinds", default)]
    pub alphabet_kinds: Option<Vec<String>>,
    #[serde(rename = "ownsSubstitution", default)]
    pub owns_substitution: bool,
    #[serde(rename = "ownsIndel", default)]
    pub owns_indel: bool,
    /// The MCMC moves this plugin forces to weight 0 (`PluginDescriptor.disablesMoves`).
    ///
    /// ★ Batch G added this field.  The Rust side previously deserialized only the OWNERSHIP booleans,
    /// so `engine::move_classes::owner_caps_match_plugin_registry` could cross-check
    /// `owns_substitution` / `owns_indel` and NOTHING ELSE — every MOVE-capability flag in
    /// `OWNER_CAPS` stayed hand-maintained, which is the drift class that produced both the
    /// `summed-out.allows_slice_branch` mis-score and the `TopoSet::NONE.batch_reattach` omission.
    ///
    /// Cluster H made this field DERIVED on the TS side (`deriveFactorComposition` unions
    /// `['sliceBranch']` onto every `override-single-class` owner), so it is now a reliable
    /// single-source signal rather than a hand list — which is what makes cross-checking it worthwhile.
    /// `engine::move_classes::owner_caps_slice_branch_matches_registry` consumes it.
    #[serde(rename = "disablesMoves", default)]
    pub disables_moves: Option<Vec<String>>,
    /// How this owner composes with `params.sub` (`'folded-composable'` | `'folded-exclusive'` |
    /// `'override-single-class'`) — the one declared bit Cluster H derives `conflictsWith` and
    /// `disablesMoves` from.  Carried so the Rust guard can tell a FOLDED owner (whose sliceBranch TS
    /// deliberately keeps live) from an OVERRIDE owner (where TS disables it).
    #[serde(rename = "factorComposition", default)]
    pub factor_composition: Option<String>,
    #[serde(default)]
    pub priority: Option<f64>,
}

const PLUGIN_DESCRIPTORS_JSON: &str = include_str!("plugin_descriptors.json");

/// Parse the embedded registry — the Rust `allPlugins()`, in the SAME order as the TS dump
/// (treePriorRegistry → defaultCoalescent → factorPluginRegistry → compositionalDescriptors).
pub fn all_plugins() -> Vec<PluginDescriptor> {
    serde_json::from_str(PLUGIN_DESCRIPTORS_JSON)
        .expect("plugin_descriptors.json must parse (regenerate via dump-plugin-descriptors.ts)")
}

/// The factor plugins whose model a FORWARD SIMULATOR can reproduce, so a `--samples` trace taken
/// under them stays usable by `posterior-predictive` (port of `ts/postproc/sample-params.ts`
/// `SIMULABLE_FACTOR_PLUGINS`).  Everything else is UNSIMULABLE and must be announced in the trace.
pub const SIMULABLE_FACTOR_PLUGINS: &[&str] = &["gtr", "c-mixture"];

/// The `#=GF param.unsimulable` payload for a `--samples` record: the CLI flags of the ACTIVE factor
/// plugins a forward simulator cannot reproduce, in factorPluginRegistry order (port of
/// `ts/cli/evolmoves.ts`'s `unsimulable` derivation).
///
/// ★ 2026-10-29 — WHY THIS EXISTS.  `grep -rc unsimulable rust/src/` returned ZERO before this: the
/// native `--samples` writer emitted only `#=GF logL`, so a natively-produced samples file silently
/// DROPPED the tag.  That is not cosmetic — TS `posterior-predictive` REFUSES a trace carrying the tag,
/// so the native file lost the guard and would be simulated from.  MEASURED with `--summed-out-msa
/// --samples`: both tiers exit 0, `-o` byte-SAME, and the samples files differed by EXACTLY four added
/// TS lines, `#=GF param.unsimulable --summed-out-msa`, one per record, every other byte identical.
///
/// DERIVED from the embedded registry, not a hand list: the factor plugins are exactly the descriptors
/// that declare `factorComposition` (Cluster H made that mandatory for every factor owner — 20 of 42
/// descriptors), and the dump preserves registry order, so the payload's ORDER matches TS too.  The only
/// hand-written datum is `SIMULABLE_FACTOR_PLUGINS`, which mirrors TS's own 2-element set.
pub fn unsimulable_factor_flags(active_cli_flags: &[&str]) -> Vec<String> {
    all_plugins()
        .into_iter()
        .filter(|p| p.factor_composition.is_some())
        .filter(|p| !SIMULABLE_FACTOR_PLUGINS.contains(&p.name.as_str()))
        .filter_map(|p| p.cli_flag)
        .filter(|f| active_cli_flags.contains(&f.as_str()))
        .collect()
}

/// Look up a descriptor by canonical name (port of `pluginByName`).
pub fn plugin_by_name<'a>(plugins: &'a [PluginDescriptor], name: &str) -> Option<&'a PluginDescriptor> {
    plugins.iter().find(|p| p.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_parses_and_has_expected_shape() {
        let plugins = all_plugins();
        // The dump carries 42 descriptors (treePriors + defaultCoalescent + factors + compositional).
        assert_eq!(plugins.len(), 42, "plugin count changed — regenerate the dump + drift-guard");
        // A known descriptor round-trips its fields.
        let gtr = plugin_by_name(&plugins, "gtr").expect("gtr descriptor present");
        assert_eq!(gtr.flag_key, "gtr");
        assert_eq!(gtr.cli_flag.as_deref(), Some("--gtr"));
        assert_eq!(gtr.exclusive_group.as_deref(), Some("substitution-factor"));
        assert!(gtr.owns_substitution);
        // The FACTOR plugins are exactly the descriptors declaring `factorComposition` (Cluster H made
        // that mandatory for every factor owner), which is what `unsimulable_factor_flags` filters on.
        let factors: Vec<&str> =
            plugins.iter().filter(|p| p.factor_composition.is_some()).map(|p| p.name.as_str()).collect();
        assert_eq!(factors.len(), 20, "factorPluginRegistry size changed — re-check unsimulable_factor_flags");
        for s in SIMULABLE_FACTOR_PLUGINS {
            assert!(factors.contains(s), "SIMULABLE_FACTOR_PLUGINS names {s}, which is not a factor plugin");
        }
        // Every descriptor has a non-empty name + flag_key.
        for p in &plugins {
            assert!(!p.name.is_empty());
            assert!(!p.flag_key.is_empty(), "{} has an empty flagKey", p.name);
        }
    }
}
