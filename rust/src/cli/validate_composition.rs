//! N4 (plugin descriptor data) + N6 (composition validation) for the native `mcmc` run path.
//!
//! The native `mcmc` rejects invalid plugin COMPOSITIONS exactly as the TS `mcmc` CLI does.  The TS
//! mcmc path does NOT call the manifest-builder `validateComposition` (that is the launch/import path,
//! ported later) — it runs the OPTS-LEVEL checks, in this order:
//!   1. `selectTreePrior` (ts/timetree/tree-prior-registry.ts): > 1 active tree prior ⇒
//!      `Error: <flags> both own the tree prior; choose one.`
//!   2. `checkFactorExclusivity` (ts/factor-registry.ts):
//!      - > 1 substitution-factor owner ⇒ `Error: <cliFlags ' / '> each own the substitution-felsenstein
//!        likelihood factor; choose one.`
//!      - > 1 indel-factor owner ⇒ `… each own the indel-pairhmm likelihood factor; choose one.`
//!      - `--electric-monk` + `--sample-indel` ⇒ the drop-`--sample-indel` message.
//!   3. `findDeclaredOptsConflict` (ts/plugin-registry.ts): a `conflictsWith` owner active together with
//!      a conflict target (gamma-rate-mixture / invariable-sites) ⇒
//!      `Error: <a.cliFlag> and <b.cliFlag> are mutually exclusive (distinct substitution sub-models); choose one.`
//!
//! The joined owner lists preserve factorPluginRegistry / treePriorRegistry order (TS `.filter` is
//! order-preserving), so the message text is byte-identical.  The `Error:`-vs-`evolmoves:` CLI prefix
//! differs by tier (pre-existing); the message CONTENT matches.
//!
//! The manifest-path-only checks (alphabet-mismatch / requiresGroup clock-needs-dated-prior /
//! requiresInput dates) are NOT run by the TS mcmc CLI, so they are NOT added here (adding them would
//! diverge — reject where TS mcmc accepts).  They ride with the launch/import port (which does call
//! the full validateComposition).  DEFERRED-BY-NAME.

/// One active-plugin CLI flag the native mcmc can set, with its factor ownership + conflict metadata.
/// Order within [`SUBSTITUTION_OWNERS`] / [`INDEL_OWNERS`] mirrors `factorPluginRegistry`; within
/// [`TREE_PRIORS`] mirrors `treePriorRegistry` — so a joined violation message matches TS exactly.
pub struct OwnerDesc {
    pub cli_flag: &'static str,
    /// whether this owner declares `conflictsWith: ['gamma-rate-mixture', 'invariable-sites']`.
    pub conflicts_gamma_invariable: bool,
}

/// Substitution-felsenstein factor owners (ownsSubstitution), in factorPluginRegistry order.
/// ★ 2026-10-28 owner-composition sweep — this table had DRIFTED from the embedded TS registry in two
/// ways, both of which let a conflicting composition through to the engine: `--sample-raser-persite`
/// declared `conflicts_gamma_invariable: false` (the descriptor says `true`), and `--sample-tkfdp` had NO
/// ROW AT ALL even though `commands/mcmc.rs` pushes it into `sub_owners` — so the `conflictsWith` filter
/// could never match it.  MEASURED consequence: `--sample-raser-persite --invariable` reached
/// `EngineState::new` and PANICKED (exit 101) instead of giving TS's named refusal.  Both rows are now
/// correct AND cross-checked against `plugin_descriptors.json` by
/// `substitution_owners_match_plugin_registry` below, so neither can drift again.  `--sample-dynfield` is
/// the one registry row deliberately ABSENT: cap>2 dynfield is omitted from the port by standing
/// directive, and `commands/mcmc.rs` never pushes it.
pub const SUBSTITUTION_OWNERS: &[OwnerDesc] = &[
    OwnerDesc { cli_flag: "--gtr", conflicts_gamma_invariable: false },
    OwnerDesc { cli_flag: "--sample-cmixture", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-gy-omega", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-site-omega", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-raser", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-raser-persite", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--branch-omega", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--branch-site-omega", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-mutsel", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-mutsel-sites", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-tkfdp", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--partition", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-cat", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--mixdom", conflicts_gamma_invariable: true },
    OwnerDesc { cli_flag: "--sample-mixdom", conflicts_gamma_invariable: true },
];

/// Indel-pairhmm factor owners (ownsIndel), in factorPluginRegistry order (mixdom/sample-mixdom own
/// BOTH factors; electric-monk/mixfrag/sample-mixfrag own only indel).
pub const INDEL_OWNERS: &[&str] = &[
    "--mixdom", "--sample-mixdom", "--electric-monk", "--mixfrag", "--sample-mixfrag",
];

/// Tree priors (exclusiveGroup 'tree-prior'), in treePriorRegistry order.
pub const TREE_PRIORS: &[&str] = &[
    "--yule", "--birth-death", "--growth-coalescent-exp", "--growth-coalescent-logistic", "--fbd",
    "--bdsky", "--bdsir", "--phydyn", "--epiinf", "--bdmm", "--masco", "--seir-phydyn",
];

/// The active-plugin selection for the native mcmc run — which flags are set.
#[derive(Default)]
pub struct ActiveComposition {
    /// CLI flags of ACTIVE substitution owners, in SUBSTITUTION_OWNERS order.
    pub sub_owners: Vec<&'static str>,
    /// CLI flags of ACTIVE indel owners, in INDEL_OWNERS order.
    pub indel_owners: Vec<&'static str>,
    /// CLI flags of ACTIVE tree priors, in TREE_PRIORS order.
    pub tree_priors: Vec<&'static str>,
    /// `--gamma K` (K≥2) active.
    pub gamma: bool,
    /// `--invariable` active.
    pub invariable: bool,
    pub electric_monk: bool,
    pub sample_indel: bool,
}

impl ActiveComposition {
    /// (M1) The TS `selectTreePrior` two-prior check + `checkFactorExclusivity` (3 sub-checks) +
    /// `findDeclaredOptsConflict`, in the TS mcmc order.  Returns the first violation message
    /// (content byte-identical to TS), or Ok(()).
    pub fn check(&self) -> Result<(), String> {
        // 1. selectTreePrior: > 1 tree prior.
        if self.tree_priors.len() > 1 {
            return Err(format!("{} both own the tree prior; choose one.", self.tree_priors.join(" and ")));
        }
        // 2a. checkFactorExclusivity: > 1 substitution-factor owner.
        if self.sub_owners.len() > 1 {
            return Err(format!(
                "{} each own the substitution-felsenstein likelihood factor; choose one.",
                self.sub_owners.join(" / ")
            ));
        }
        // 2b. > 1 indel-factor owner.
        if self.indel_owners.len() > 1 {
            return Err(format!(
                "{} each own the indel-pairhmm likelihood factor; choose one.",
                self.indel_owners.join(" / ")
            ));
        }
        // 2c. --electric-monk turns the indel model off ⇒ no rates to sample.
        if self.electric_monk && self.sample_indel {
            return Err("--electric-monk turns the indel model off, so there are no indel rates to sample; drop --sample-indel.".to_string());
        }
        // 3. findDeclaredOptsConflict: a conflictsWith owner active together with gamma / invariable.
        //    TS iterates the conflicting owners in registry order; each lists ['gamma-rate-mixture',
        //    'invariable-sites'] (that order), returning the first [a,b].  So for a given owner, gamma
        //    (--gamma) is reported before invariable (--invariable).
        for d in SUBSTITUTION_OWNERS.iter().filter(|d| d.conflicts_gamma_invariable && self.sub_owners.contains(&d.cli_flag)) {
            if self.gamma {
                return Err(format!("{} and --gamma are mutually exclusive (distinct substitution sub-models); choose one.", d.cli_flag));
            }
            if self.invariable {
                return Err(format!("{} and --invariable are mutually exclusive (distinct substitution sub-models); choose one.", d.cli_flag));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DRIFT GUARD: every `ownsSubstitution` row of the embedded TS plugin registry must appear in
    /// [`SUBSTITUTION_OWNERS`], in the SAME order (the order is observable — it decides which owner a
    /// multi-violation message names first), with its `conflictsWith` bit transcribed correctly.  The one
    /// permitted omission is `--sample-dynfield` (cap>2 dynfield is omitted from the port by directive).
    #[test]
    fn substitution_owners_match_plugin_registry() {
        let all = crate::cli::plugin_descriptors::all_plugins();
        let expected: Vec<(String, bool)> = all
            .iter()
            .filter(|d| d.owns_substitution)
            .filter_map(|d| {
                d.cli_flag
                    .clone()
                    .map(|f| (f, d.conflicts_with.as_ref().map_or(false, |c| !c.is_empty())))
            })
            .filter(|(f, _)| f != "--sample-dynfield") // omitted from the port by directive
            .collect();
        let got: Vec<(String, bool)> = SUBSTITUTION_OWNERS
            .iter()
            .map(|d| (d.cli_flag.to_string(), d.conflicts_gamma_invariable))
            .collect();
        assert_eq!(got, expected, "SUBSTITUTION_OWNERS drifted from the TS plugin registry");
    }

    /// ★★ **W12 port of `ts/__tests__/tree-prior-ownership.test.ts` — the ACCEPTING branch, and the
    /// drift guard `TREE_PRIORS` never had.**
    ///
    /// ⛔ ✔ MEASURED 2026-11-30: the only `tree_priors` fixture in this file is the two-element
    /// REJECTION above. The accepting branch is exercised at length **0** only (via
    /// `..Default::default()`), so the predicate `tree_priors.len() > 1` written as `>= 1` would pass
    /// every test here — i.e. a build that refused EVERY dated run would be green.
    #[test]
    fn exactly_one_tree_prior_is_accepted() {
        for flag in TREE_PRIORS {
            let a = ActiveComposition { tree_priors: vec![flag], ..Default::default() };
            assert!(
                a.check().is_ok(),
                "a single tree prior ({flag}) must be ACCEPTED; got {:?}",
                a.check()
            );
        }
        // …and none at all is fine (an undated Mode-1 run).
        assert!(ActiveComposition::default().check().is_ok());
        // ⛔ NON-VACUITY: the list must be non-empty, or the loop asserts nothing.
        assert!(TREE_PRIORS.len() >= 12, "TREE_PRIORS shrank to {}", TREE_PRIORS.len());
    }

    /// ★ `TREE_PRIORS` had NO drift guard, while its sibling `SUBSTITUTION_OWNERS` has one.
    ///
    /// ⛔ ✔ Measured: `grep TREE_PRIORS` returns three hits, all inside this file — so a tree prior
    /// dropped from the list would make its double-ownership refusal silently VANISH, with nothing
    /// red. The registry carries the same population (`exclusiveGroup: 'tree-prior'`), so the
    /// cross-check is available and was simply absent.
    #[test]
    fn tree_priors_match_the_plugin_registry() {
        let all = crate::cli::plugin_descriptors::all_plugins();
        // ⚠ `exclusiveGroup == "tree-prior"` alone OVER-COLLECTS, and the first version of this test
        //    failed because of it: the registry puts **13** descriptors in that group, because the
        //    DEFAULT constant coalescent (`--time-tree`) shares it. ✔ Measured.
        //
        //    The discriminator is principled rather than an exclusion by name: a tree-prior SELECTOR
        //    is one that IMPLIES `--time-tree` (and carries the message saying so), whereas the
        //    default coalescent *is* `--time-tree` and cannot imply itself. That is the same
        //    population W6.A-15's auto-imply chain covers, so the two stay consistent by construction.
        let mut expected: Vec<String> = all
            .iter()
            .filter(|d| d.exclusive_group.as_deref() == Some("tree-prior"))
            .filter(|d| d.implies_time_tree_message.is_some())
            .filter_map(|d| d.cli_flag.clone())
            .collect();
        let mut got: Vec<String> = TREE_PRIORS.iter().map(|s| s.to_string()).collect();
        expected.sort();
        got.sort();
        assert_eq!(
            got, expected,
            "TREE_PRIORS drifted from the TS plugin registry — a prior missing here loses its \
             double-ownership refusal with no other test going red"
        );
        // ⛔ NON-VACUITY: a filter that matched nothing would make the comparison two empty lists.
        assert_eq!(expected.len(), 12, "the tree-prior SELECTOR population changed: {expected:?}");
    }

    /// ★ 2026-10-29 — THE CENSUS PUSH ORDER MUST EQUAL `SUBSTITUTION_OWNERS`' ORDER.
    ///
    /// `commands/mcmc.rs` builds `ActiveComposition.sub_owners` with a hand-written sequence of
    /// `c.sub_owners.push("--flag")` lines, and the pairwise exclusivity message names the operands in
    /// THAT order.  `--sample-tkfdp` sat 3rd there while `factorPluginRegistry` (and this table, which is
    /// itself drift-guarded against the registry below) has it **11th**, so the native printed
    /// "--sample-tkfdp / --sample-raser each own …" where TS prints "--sample-raser / --sample-tkfdp
    /// each own …".  Decision-identical, but it is exactly the text a message-pinning gate exists to hold,
    /// and the shipped exclusivity gate pinned only pairs where `--gtr` precedes tkfdp on BOTH tiers, so
    /// the swap was invisible.
    ///
    /// A source-text test because the census is in the `[[bin]]` crate and cannot be imported here; the
    /// chain registry → `SUBSTITUTION_OWNERS` → census is now closed at both links.
    #[test]
    fn the_mcmc_census_pushes_substitution_owners_in_registry_order() {
        const MCMC: &str = include_str!("../bin/evolmoves/commands/mcmc.rs");
        let pushed: Vec<&str> = MCMC
            .match_indices("c.sub_owners.push(\"")
            .map(|(i, m)| {
                let rest = &MCMC[i + m.len()..];
                &rest[..rest.find('"').expect("an unterminated push literal")]
            })
            .collect();
        let expected: Vec<&str> = SUBSTITUTION_OWNERS.iter().map(|d| d.cli_flag).collect();
        assert_eq!(
            pushed, expected,
            "commands/mcmc.rs pushes the substitution-owner census in a DIFFERENT order from \
             SUBSTITUTION_OWNERS (= factorPluginRegistry order).  The pairwise exclusivity message names \
             its operands in census order, so this changes user-visible text away from TS."
        );
    }

    #[test]
    fn two_sub_owners_rejected() {
        let a = ActiveComposition { sub_owners: vec!["--gtr", "--sample-cat"], ..Default::default() };
        assert!(a.check().unwrap_err().contains("each own the substitution-felsenstein likelihood factor"));
    }
    #[test]
    fn two_tree_priors_rejected() {
        let a = ActiveComposition { tree_priors: vec!["--yule", "--birth-death"], ..Default::default() };
        assert_eq!(a.check().unwrap_err(), "--yule and --birth-death both own the tree prior; choose one.");
    }
    #[test]
    fn conflicts_with_gamma() {
        let a = ActiveComposition { sub_owners: vec!["--sample-cat"], gamma: true, ..Default::default() };
        assert_eq!(a.check().unwrap_err(), "--sample-cat and --gamma are mutually exclusive (distinct substitution sub-models); choose one.");
    }
    #[test]
    fn valid_single_owner_ok() {
        let a = ActiveComposition { sub_owners: vec!["--gtr"], gamma: true, ..Default::default() };
        assert!(a.check().is_ok());
    }
}
