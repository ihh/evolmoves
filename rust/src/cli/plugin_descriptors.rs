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
/// present in the JSON.
///
/// ⚠ **That subset is 18 of the registry's 40 keys — 22 are dropped**, which is a far larger hole than
/// the "displayName / category / doc / …" sample this comment used to give.  The full set, each row
/// classified by measurement, is [`w8_7_key_census::DROPPED`]; it is gated in BOTH directions, so the
/// list cannot quietly grow and cannot outlive its reason.
///
/// ⛔ **Read that census before flipping this artifact's authorship** (W8-7 step 3).  Unlike
/// `options_spec_data.json` — which W8-1 made round-trip losslessly — making the native binary the
/// source of truth here would truncate 22 keys on the first regeneration.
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

/// ★★ **W8-7 — the key census for the SECOND dump artifact, and why its flip is not symmetric with the
/// first's.**
///
/// W8-1 widened [`OptionSpec`] to all ten option keys after measuring that it read six and discarded
/// four. ✔ The same measurement on THIS artifact, 2026-11-29: `PluginDescriptor` reads **18 of 40**
/// keys and drops **22** — a far larger hole, and one that W8-7 step (3) would otherwise flip across
/// blind.
///
/// ⛔ **The two artifacts are therefore NOT in the same state, and the plan's flip order must not treat
/// them as interchangeable.** `options_spec_data.json` round-trips LOSSLESSLY through the Rust type
/// (gated in `options_spec.rs`), so authorship can move with nothing lost.
/// `plugin_descriptors.json` does not: flipping it would make the native binary the source of truth for
/// a registry whose type cannot HOLD 22 of its keys, silently truncating the EvolBrew surface
/// (`parameters`, `operators`, `outputs`, `displayName`, `doc`, …) on the first regeneration.
///
/// ✔ **No dropped key is read from the descriptor anywhere under `rust/src/`** — measured by grepping
/// each key's snake_case and JSON spellings. Where the corresponding BEHAVIOUR exists natively it is
/// hand-written per flag, not derived:
///
/// * `requiresLeafAnnotations` — ✔ `--masco` / `--bdmm` / `--seir-phydyn` each refuse a missing deme
///   sidecar on BOTH tiers, via three hand-written copies of the same refusal.
/// * `requiresBinaryTree` — ✔ `--masco` with a clean leaves-only deme map is byte-identical cross-tier,
///   so the native's own warm-start already satisfies it.
/// * `ingestGapsAsMissing` — exactly ONE declarer (`electric-monk`), hardcoded natively.
/// * `impliesTimeTreeMessage` — the native carries its own wording; only `impliesTimeTree` (the bool) is
///   parsed.
///
/// ⇒ dropping them is not a live capability loss. It IS [[hand-maintained-list-drift-class]]: four
/// behavioural facts now live in two places with nothing holding them in step, which is exactly the
/// shape that produced W6.A-7's five default divergences in the sibling artifact.
///
/// ⛔ This census is NOT a licence to keep dropping keys. It fails in BOTH directions — a newly dropped
/// key fails as undeclared, and a key the struct starts keeping fails as STALE — so the set can only
/// change by a visible edit here.
#[cfg(test)]
mod w8_7_key_census {
    use super::*;
    use serde_json::Value;

    /// Keys present in the committed registry that the Rust type does not hold.
    /// ⚠ Classified by MEASUREMENT (the grep above), not by reading the names.
    const DROPPED: &[(&str, &str)] = &[
        ("category", "ui-text: the EvolBrew section a plugin appears under"),
        ("compositional", "ui-text: marks a plugin that composes rather than owning a factor"),
        ("description", "ui-text: the one-line blurb in the EvolBrew plugin list"),
        ("displayName", "ui-text: the human-readable name shown instead of the registry key"),
        ("doc", "ui-text: the long-form help body for the EvolBrew detail pane"),
        ("experimental", "ui-text: drives the EvolBrew experimental badge"),
        ("groupNotes", "ui-text: the caveat shown beside an exclusive group"),
        ("impliesTimeTreeMessage", "behavioural: native carries its own wording for the same implication"),
        ("ingestGapsAsMissing", "behavioural: ONE declarer (electric-monk), hardcoded natively"),
        ("inputLeafAnnotations", "ingest metadata: names the sidecars a plugin reads; no native consumer"),
        ("intrinsicSampling", "ui-text: marks a plugin that samples without an explicit move weight"),
        ("operators", "ui surface: the EvolBrew Moves panel"),
        ("optionMasters", "ui surface: EvolBrew enable/disable wiring"),
        ("outputDocs", "ui-text: per-output descriptions for the results view"),
        ("outputs", "ui/report surface: trace rendering is TS-side (plugin-reports.ts)"),
        ("parameters", "ui surface: the EvolBrew parameter panel"),
        ("proposalMoveKeys", "ui surface: which move weights the EvolBrew Moves panel shows"),
        ("requiresBinaryTree", "behavioural: MEASURED satisfied natively (masco byte-identical cross-tier)"),
        ("requiresLeafAnnotations", "behavioural: MEASURED mirrored by three hand-written refusals"),
        ("sampledParamsLabel", "ui-text: the label for a plugin's sampled-parameter block"),
        ("specType", "registry metadata: which spec family a descriptor belongs to"),
        ("variantOf", "registry metadata: links a sampled variant back to its fixed sibling"),
    ];

    fn raw() -> Vec<serde_json::Map<String, Value>> {
        serde_json::from_str(PLUGIN_DESCRIPTORS_JSON).expect("plugin_descriptors.json parses")
    }

    #[test]
    fn the_dropped_key_set_is_declared_and_neither_grows_nor_goes_stale() {
        let before = raw();
        let after: Vec<serde_json::Map<String, Value>> =
            serde_json::from_str(&serde_json::to_string(&all_plugins()).expect("serialize"))
                .expect("re-parse");
        assert_eq!(before.len(), after.len(), "descriptor count changed on parse");

        let keys = |v: &[serde_json::Map<String, Value>]| {
            let mut s: Vec<String> = v.iter().flat_map(|m| m.keys().cloned()).collect();
            s.sort();
            s.dedup();
            s
        };
        let committed = keys(&before);
        let kept = keys(&after);

        let actually_dropped: Vec<&str> =
            committed.iter().map(|s| s.as_str()).filter(|k| !kept.contains(&k.to_string())).collect();
        let declared: Vec<&str> = DROPPED.iter().map(|(k, _)| *k).collect();

        let undeclared: Vec<&&str> = actually_dropped.iter().filter(|k| !declared.contains(k)).collect();
        assert!(
            undeclared.is_empty(),
            "{} registry key(s) are dropped by PluginDescriptor with NO declaration: {undeclared:?}. \
             Add a row to DROPPED with a MEASURED reason, or widen the struct. An undeclared drop is \
             how a behavioural fact silently stops crossing the boundary.",
            undeclared.len()
        );

        let stale: Vec<&&str> = declared.iter().filter(|k| !actually_dropped.contains(k)).collect();
        assert!(
            stale.is_empty(),
            "DROPPED is STALE — the struct now keeps {stale:?}. Delete those rows: an excuse list must \
             not outlive its reason, or the next reader believes a key is missing when it is not."
        );

        // ⛔ NON-VACUITY, both halves. A registry that lost its keys, or a type that held none, would
        //    satisfy the two set comparisons above with two agreeing (and useless) lists.
        assert_eq!(
            committed.len(),
            40,
            "the committed registry no longer has 40 distinct keys — re-measure before touching DROPPED"
        );
        assert_eq!(kept.len(), 18, "PluginDescriptor no longer round-trips 18 keys");
        assert_eq!(actually_dropped.len(), 22, "the drop count moved; DROPPED must be re-measured");
    }

    /// ★ The four BEHAVIOURAL drops are the ones that matter, and they must stay visible as such. A
    /// reader skimming `DROPPED` should not have to re-derive which rows are UI text and which encode a
    /// fact the native reimplements by hand.
    #[test]
    fn the_behavioural_drops_are_labelled_as_such() {
        let behavioural: Vec<&str> = DROPPED
            .iter()
            .filter(|(_, why)| why.starts_with("behavioural"))
            .map(|(k, _)| *k)
            .collect();
        assert_eq!(
            behavioural,
            vec![
                "impliesTimeTreeMessage",
                "ingestGapsAsMissing",
                "requiresBinaryTree",
                "requiresLeafAnnotations"
            ],
            "the behavioural drop set changed — each is a fact the native reimplements by hand, so a \
             new member is a new place for the two tiers to drift apart (W6.A-7's shape)"
        );
        // Every reason must actually say something; a blank `why` makes the census worse than absent.
        for (k, why) in DROPPED {
            assert!(why.len() > 8, "DROPPED row {k:?} has a placeholder reason {why:?}");
        }
    }
}
