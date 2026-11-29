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

/// **The full `PluginDescriptor` — all 40 registry keys, round-tripping LOSSLESSLY.**
///
/// ⚠ This type used to hold 18 of 40 and was described as reading "the fields the manifest path
/// consumes".  That was a reasonable scope while the dump flowed TS → Rust; it is the wrong scope for
/// W8, where the binary becomes the source of `web/public/registry.json` (W8-4).  The web layer renders
/// from `displayName` / `description` / `parameters` / `operators` / `outputs` / `doc` — all of which
/// this type discarded, so emitting the registry natively would have truncated it.
///
/// ⛔ **MEASURED before the widening: 22 keys dropped, and — per entry — 394 dropped plus 404
/// INVENTED** (`None` → `null`, `false` → `false`, where the registry simply omits them).  Hence
/// `skip_serializing_if` on every optional field: **absent must stay absent**.
///
/// The round trip is gated per entry, in both directions, by [`w8_7_key_census`] — which also records
/// why a key-UNION comparison was green over all 798 of those discrepancies.
#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct PluginDescriptor {
    pub name: String,
    #[serde(rename = "flagKey")]
    pub flag_key: String,
    #[serde(rename = "cliFlag", default, skip_serializing_if = "Option::is_none")]
    pub cli_flag: Option<String>,
    #[serde(rename = "exclusiveGroup", default, skip_serializing_if = "Option::is_none")]
    pub exclusive_group: Option<String>,
    #[serde(rename = "exclusiveGroups", default, skip_serializing_if = "Option::is_none")]
    pub exclusive_groups: Option<Vec<String>>,
    #[serde(rename = "impliesTimeTree", default, skip_serializing_if = "is_false")]
    pub implies_time_tree: bool,
    #[serde(rename = "sampledFlagKey", default, skip_serializing_if = "Option::is_none")]
    pub sampled_flag_key: Option<String>,
    #[serde(rename = "optionKeys", default, skip_serializing_if = "Option::is_none")]
    pub option_keys: Option<Vec<String>>,
    #[serde(rename = "conflictsWith", default, skip_serializing_if = "Option::is_none")]
    pub conflicts_with: Option<Vec<String>>,
    #[serde(rename = "requiresGroup", default, skip_serializing_if = "Option::is_none")]
    pub requires_group: Option<String>,
    #[serde(rename = "requiredOptionKeys", default, skip_serializing_if = "Option::is_none")]
    pub required_option_keys: Option<Vec<String>>,
    #[serde(rename = "requiresInput", default, skip_serializing_if = "Option::is_none")]
    pub requires_input: Option<Vec<String>>,
    #[serde(rename = "alphabetKinds", default, skip_serializing_if = "Option::is_none")]
    pub alphabet_kinds: Option<Vec<String>>,
    #[serde(rename = "ownsSubstitution", default, skip_serializing_if = "is_false")]
    pub owns_substitution: bool,
    #[serde(rename = "ownsIndel", default, skip_serializing_if = "is_false")]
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
    #[serde(rename = "disablesMoves", default, skip_serializing_if = "Option::is_none")]
    pub disables_moves: Option<Vec<String>>,
    /// How this owner composes with `params.sub` (`'folded-composable'` | `'folded-exclusive'` |
    /// `'override-single-class'`) — the one declared bit Cluster H derives `conflictsWith` and
    /// `disablesMoves` from.  Carried so the Rust guard can tell a FOLDED owner (whose sliceBranch TS
    /// deliberately keeps live) from an OVERRIDE owner (where TS disables it).
    #[serde(rename = "factorComposition", default, skip_serializing_if = "Option::is_none")]
    pub factor_composition: Option<String>,
    /// Display priority (higher sorts nearer the top of its EvolBrew panel list). ZERO native
    /// consumers — carried only so the registry round-trips.
    ///
    /// ⛔ **`serde_json::Number`, not `f64`, and that is a correctness choice.** The committed registry
    /// stores these as INTEGERS (`35`, `34`, …); an `f64` round-trips them to `35.0`, so all 42 entries
    /// came back differing. ✔ That lossiness PRE-DATES W8-7b and was invisible to the key-union census,
    /// which saw `priority` present on both sides.
    ///
    /// ⚠ And it was invisible to a Python cross-check too — Python's `10 == 10.0` is `True` while
    /// `serde_json::Value`'s is `false`, so the scripted verification reported deep-equal while this
    /// gate reported 42 discrepancies. **The typed gate is the stronger instrument; when the two
    /// disagree, believe the one that distinguishes more.**
    ///
    /// `Number` preserves whichever form the dump emits, so this cannot regress if TS ever writes a
    /// fractional priority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<serde_json::Number>,

    // ───────────────────────────────────────────────────────────────────────────────────────────────
    // W8-7b: the 22 keys the manifest path does not read, carried so the registry round-trips.
    //
    // ⛔ They are NOT decoration. The web layer renders from `displayName` / `description` /
    //    `parameters` / `operators` / `outputs` / `doc`, so a binary that cannot hold them cannot be
    //    the source of `web/public/registry.json` (W8-4) — which is the whole direction of W8.
    //
    // ⚠ The six structured payloads are `serde_json::Value` ON PURPOSE. They have no native consumer,
    //   and `Value` is lossless BY CONSTRUCTION: hand-modelling six nested shapes would reintroduce the
    //   exact defect this widening repairs — a struct silently dropping a field nobody noticed. (The
    //   crate enables serde_json's `preserve_order`, so key order survives the round trip too.) If a
    //   native consumer ever appears, THAT is the moment to give it a type.
    // ───────────────────────────────────────────────────────────────────────────────────────────────
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(rename = "displayName", default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<String>,
    #[serde(rename = "specType", default, skip_serializing_if = "Option::is_none")]
    pub spec_type: Option<String>,
    #[serde(rename = "variantOf", default, skip_serializing_if = "Option::is_none")]
    pub variant_of: Option<String>,
    #[serde(rename = "sampledParamsLabel", default, skip_serializing_if = "Option::is_none")]
    pub sampled_params_label: Option<String>,
    /// ⚠ BEHAVIOURAL: the native carries its own wording for the same implication, so the two can
    /// drift. Carried here so the registry is complete; the drift is tracked in the key census.
    #[serde(rename = "impliesTimeTreeMessage", default, skip_serializing_if = "Option::is_none")]
    pub implies_time_tree_message: Option<String>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compositional: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experimental: Option<bool>,
    #[serde(rename = "intrinsicSampling", default, skip_serializing_if = "Option::is_none")]
    pub intrinsic_sampling: Option<bool>,
    /// ⚠ BEHAVIOURAL: exactly ONE declarer (`electric-monk`); the native hardcodes the ingest mode.
    #[serde(rename = "ingestGapsAsMissing", default, skip_serializing_if = "Option::is_none")]
    pub ingest_gaps_as_missing: Option<bool>,
    /// ⚠ BEHAVIOURAL: ✔ measured satisfied natively (`--masco` byte-identical cross-tier).
    #[serde(rename = "requiresBinaryTree", default, skip_serializing_if = "Option::is_none")]
    pub requires_binary_tree: Option<bool>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs: Option<Vec<String>>,
    #[serde(rename = "proposalMoveKeys", default, skip_serializing_if = "Option::is_none")]
    pub proposal_move_keys: Option<Vec<String>>,
    /// ⚠ BEHAVIOURAL: ✔ measured mirrored by three hand-written per-flag refusals.
    #[serde(rename = "requiresLeafAnnotations", default, skip_serializing_if = "Option::is_none")]
    pub requires_leaf_annotations: Option<Vec<String>>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operators: Option<serde_json::Value>,
    #[serde(rename = "groupNotes", default, skip_serializing_if = "Option::is_none")]
    pub group_notes: Option<serde_json::Value>,
    #[serde(rename = "outputDocs", default, skip_serializing_if = "Option::is_none")]
    pub output_docs: Option<serde_json::Value>,
    #[serde(rename = "optionMasters", default, skip_serializing_if = "Option::is_none")]
    pub option_masters: Option<serde_json::Value>,
    #[serde(rename = "inputLeafAnnotations", default, skip_serializing_if = "Option::is_none")]
    pub input_leaf_annotations: Option<serde_json::Value>,
}

/// `skip_serializing_if` for a plain `bool` field: the committed registry OMITS a false flag rather
/// than writing `false`, so emitting it would INVENT a key.
///
/// ⛔ Measured 2026-11-29, before this existed: the dump invented **404** keys across the 42
/// descriptors — `"ownsSubstitution": false`, `"exclusiveGroups": null`, … — none of which the
/// committed JSON contains. A key census comparing key UNIONS could not see any of it.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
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

/// ★★ **W8-7b — the registry round-trips through the Rust type LOSSLESSLY, per entry.**
///
/// # What this replaces, and why the first version was too weak
///
/// ⛔ An earlier census (same day) compared the key UNION of the committed JSON against the union of
/// the dump. It reported *"18 of 40 keys kept, 22 dropped"* — **and that understated the damage by an
/// order of magnitude.** ✔ Measured PER ENTRY, the same build also **INVENTED 404 keys** and dropped
/// **394**: every `Option::None` was serialized as `null` and every false `bool` as `false`, where the
/// committed registry simply OMITS them. A union comparison cannot see either, because the key exists
/// somewhere in the corpus.
///
/// ★ The reusable point: **compare registries ENTRY BY ENTRY, both directions.** The sibling gate in
/// `options_spec.rs` got this right from the start (`every_committed_key_survives_the_round_trip`
/// walks the entries); this one was written against key sets and was green over 798 discrepancies.
///
/// # The repair
///
/// `PluginDescriptor` now carries all 40 keys, every optional field with
/// `skip_serializing_if`, so **absent stays absent**. ✔ The dump is now whole-document
/// `deep-equal` to the committed JSON.
///
/// ⚠ Six structured payloads are `serde_json::Value` deliberately — see the field block above. They
/// have no native consumer, and `Value` cannot drift from the JSON shape the way a hand-modelled
/// struct can. That is a lossless-carriage decision, not a modelling shortcut.
///
/// # ⇒ W8-7 step (2) is UNBLOCKED
///
/// The binary can now be the source of truth for this registry without truncating it, which is the
/// prerequisite for emitting `web/public/registry.json` natively (W8-4): the web layer renders from
/// `displayName` / `description` / `parameters` / `operators` / `outputs` / `doc`, all of which the
/// type previously discarded.
///
/// ⚠ **Carrying a key is not the same as DERIVING behaviour from it.** Four keys encode facts the
/// native still reimplements by hand — `requiresLeafAnnotations`, `requiresBinaryTree`,
/// `ingestGapsAsMissing`, `impliesTimeTreeMessage` — each ✔ measured to agree cross-tier TODAY, and
/// each now a place the two tiers can drift ([[hand-maintained-list-drift-class]], the shape that
/// produced W6.A-7's five default divergences in the sibling artifact). Deriving them is W8-8's
/// business, not this widening's; recorded here so the next reader does not mistake carriage for
/// consumption.
#[cfg(test)]
mod w8_7_key_census {
    use super::*;
    use serde_json::Value;

    /// Keys whose VALUE the native still reimplements by hand rather than deriving from the registry.
    /// ⚠ Not a drop list any more — all 40 keys are carried. This is a DRIFT list.
    const HAND_IMPLEMENTED: &[(&str, &str)] = &[
        ("impliesTimeTreeMessage", "native carries its own wording for the same implication"),
        ("ingestGapsAsMissing", "ONE declarer (electric-monk); the native hardcodes the ingest mode"),
        ("requiresBinaryTree", "MEASURED satisfied natively (--masco byte-identical cross-tier)"),
        ("requiresLeafAnnotations", "MEASURED mirrored by three hand-written per-flag refusals"),
    ];

    fn raw() -> Vec<serde_json::Map<String, Value>> {
        serde_json::from_str(PLUGIN_DESCRIPTORS_JSON).expect("plugin_descriptors.json parses")
    }

    /// ★ The load-bearing gate: PER ENTRY, in BOTH directions, over keys AND values.
    #[test]
    fn the_registry_round_trips_through_the_rust_type_without_loss_or_invention() {
        let before = raw();
        let after: Vec<serde_json::Map<String, Value>> =
            serde_json::from_str(&serde_json::to_string(&all_plugins()).expect("serialize"))
                .expect("re-parse");
        assert_eq!(before.len(), after.len(), "descriptor count changed on parse");

        let mut problems: Vec<String> = Vec::new();
        for (b, a) in before.iter().zip(after.iter()) {
            let who = b.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            for (k, v) in b {
                match a.get(k) {
                    None => problems.push(format!("{who}: key `{k}` DROPPED")),
                    Some(av) if av != v => problems.push(format!("{who}: `{k}` value changed")),
                    _ => {}
                }
            }
            for k in a.keys() {
                if !b.contains_key(k) {
                    // ⛔ The direction the union-based census was blind to: `None` -> `null`,
                    //    `false` -> `false`, for keys the committed registry omits entirely.
                    problems.push(format!("{who}: key `{k}` INVENTED"));
                }
            }
        }
        assert!(
            problems.is_empty(),
            "the registry does NOT round-trip ({} discrepancies). Until it does, the native binary \
             cannot be the source of truth for web/public/registry.json without truncating it:\n  {}",
            problems.len(),
            problems.iter().take(20).cloned().collect::<Vec<_>>().join("\n  ")
        );
    }

    /// ⛔ NON-VACUITY. The round trip above passes trivially over an empty registry, or one whose
    /// entries carry no keys. Both numbers are MEASURED and must move only by a visible edit.
    #[test]
    fn the_registry_is_not_empty_and_carries_every_key_it_used_to() {
        let before = raw();
        assert_eq!(before.len(), 42, "descriptor count changed — regenerate the dump + drift-guard");
        let mut keys: Vec<&String> = before.iter().flat_map(|m| m.keys()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(
            keys.len(),
            40,
            "the committed registry no longer has 40 distinct keys; the round-trip gate would still \
             pass over a smaller registry, so this floor is what stops it going vacuous"
        );
        // And the type must actually HOLD them — a struct that dropped them all would still satisfy
        // the round trip if the JSON had been truncated to match.
        let kept: Vec<String> = serde_json::from_str::<Vec<serde_json::Map<String, Value>>>(
            &serde_json::to_string(&all_plugins()).expect("serialize"),
        )
        .expect("re-parse")
        .iter()
        .flat_map(|m| m.keys().cloned())
        .collect();
        let mut kept: Vec<String> = kept;
        kept.sort();
        kept.dedup();
        assert_eq!(kept.len(), 40, "PluginDescriptor no longer emits all 40 registry keys");
    }

    /// ★ The four keys the native reimplements by hand stay NAMED. Carrying a key is not deriving
    /// behaviour from it, and the difference is exactly where the two tiers drift apart.
    #[test]
    fn the_hand_implemented_keys_are_named_and_still_present_in_the_registry() {
        let before = raw();
        for (k, why) in HAND_IMPLEMENTED {
            assert!(why.len() > 8, "HAND_IMPLEMENTED row {k:?} has a placeholder reason {why:?}");
            assert!(
                before.iter().any(|m| m.contains_key(*k)),
                "HAND_IMPLEMENTED names {k:?}, which no descriptor declares — the list is STALE, and \
                 an excuse list must not outlive its reason"
            );
        }
        assert_eq!(HAND_IMPLEMENTED.len(), 4, "the hand-implemented set changed — each member is a \
             place the two tiers can drift, so a new one needs a measurement, not just a row");
    }
}
