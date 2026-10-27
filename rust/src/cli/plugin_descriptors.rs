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
#[derive(Debug, Clone, Deserialize)]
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
        // Every descriptor has a non-empty name + flag_key.
        for p in &plugins {
            assert!(!p.name.is_empty());
            assert!(!p.flag_key.is_empty(), "{} has an empty flagKey", p.name);
        }
    }
}
