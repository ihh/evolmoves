//! ★★ **D-9 — the DEFERRAL census: the port's own backlog, COUNTED.**
//!
//! `doc/findings/port-debt-register.md` is HAND-MAINTAINED, and its own row **D-9** says so:
//! *"This register is not CHECKED.  Making it a census over the `DEFERRED-BY-NAME` … idioms in
//! `rust/src/`, compared to these rows as SETS in both directions, is the house pattern and would
//! stop it going stale."*  ⇒ this module is that census.
//!
//! ⛔⛔ **THE ROW'S OWN NUMBER WAS STALE BY 2.4×, which is the register failing in exactly the way
//! it warns about.**  It states **54** sites.  ✔ MEASURED 2026-12-21 over the production-truncated
//! crate walk: **127 comment BLOCKS across 23 files** (174 raw line matches, of which 42 are inside
//! test modules and 5 are continuation lines of a block already counted).  A number nobody re-derives
//! drifts, and this one had drifted while sitting in the sentence proposing the fix.
//!
//! ## ⚠ Why the unit is a BLOCK and the key is a COUNT
//! ✔ MEASURED: keyed by LINE the population is 132, and the three shortest are
//! `"(deferred-by-name)."`, `"are deferred-by-name."` and `"yet — deferred-by-name: the \"` — tails
//! of WRAPPED sentences carrying no reason at all.  A line is therefore the wrong unit: it splits one
//! decision across several rows and makes a re-wrap look like a change.  The contiguous comment
//! block is the decision.
//!
//! ⛔ And the key is a per-file COUNT, not the block TEXT, deliberately.  Keying on text is the
//! refusal register's shape and is right there, because a refusal MESSAGE is user-facing and a
//! reword is a real change.  A deferral is an INTERNAL comment that gets edited constantly, so a
//! text key would churn on every clarification — and the predictable response to a high-churn census
//! is to weaken it.  ⇒ what is checked is the shape that cannot drift silently AND cannot be
//! re-baselined by accident: how many deferrals each file carries.
//!
//! ## ⚠ It counts MENTIONS, not OPEN work — measured, not assumed
//! ✔ MEASURED 2026-12-21 (port-debt B-1): **2 of the 127 blocks also carry a closure marker**, i.e.
//! they QUOTE a retired deferral inside a correction note (*"the deferral that stood here said … It is
//! now the SAME fold"*).  That is the I-10 shape — a scraper reading PROSE — at a measured **1.6 %**
//! rather than systemically, and it is recorded rather than hidden because the alternative is worse:
//! narrowing the extractor to exclude quotations cannot be done reliably, and a correction note that
//! quotes what it retired is exactly the writing this estate wants.  ⇒ read the number as *"deferral
//! MENTIONS in production comments"*, and expect a small handful to be historical.
//! ⚠ It also follows that CLOSING a deferral does not necessarily lower the count: replacing a live
//! marker with a quoted one in a correction note leaves it unchanged, which is what happened to B-1.
//!
//! ## What this catches, stated honestly
//! ✔ A deferral ADDED with no decision (the count rises).  ✔ One REMOVED — whether the work was done
//! or the marker merely deleted — (the count falls).  ✔ The register's stated total going stale
//! (`STATED_TOTAL` is re-derived here).  ✔ A bare `DEFERRED-BY-NAME` with no reason (the length bar).
//! ⚠ **What it does NOT catch, named rather than implied:** a +1/−1 inside the SAME file nets out.
//! Closing that needs the text key this module argues against; the per-file split is the narrower
//! hole, and it is the one taken on purpose.
//!
//! ⚠ This module is itself `#[cfg(test)] mod`-declared, so the walk classifies it test-only and it
//! contributes ZERO sites — the self-match trap this estate has recorded three times.  Asserted below
//! rather than assumed.

use super::source_census::census::{crate_sources, production_src};

/// The needle, assembled at runtime so this file's own source cannot match it.
fn needle() -> String {
    format!("{}-{}-{}", "DEFERRED", "BY", "NAME")
}

/// Every deferral SITE in the production crate, as `(file, text)`.
///
/// ⚠ THE NAME AND THE OLD DOC SAID "COMMENT BLOCK", AND THAT UNDERSTATES IT.  The `else` arm below
/// matches the marker on ANY non-comment line too — so a `die("… deferred-by-name …")` REFUSAL
/// MESSAGE is counted exactly like a comment block, and the match is case-INSENSITIVE
/// (`to_uppercase`), so a lowercase message counts.  ✔ MEASURED 2026-12-25: retiring the `--samples`
/// refusal moved `commands/mcmc.rs` 45 → 44 with no comment touched at all, which is correct
/// behaviour and surprising only because the doc promised less than the code does.  Counting
/// messages is the RIGHT choice — a refusal that says "deferred-by-name" IS a deferral, and the
/// register's whole point is that the backlog be countable wherever it is written down.
fn blocks() -> Vec<(String, String)> {
    let n = needle();
    let mut out = Vec::new();
    for (rel, src) in crate_sources() {
        let lines: Vec<&str> = src.split('\n').collect();
        let mut i = 0usize;
        while i < lines.len() {
            let st = lines[i].trim();
            if st.starts_with("//") {
                let mut j = i;
                while j < lines.len() && lines[j].trim().starts_with("//") {
                    j += 1;
                }
                let txt: String = lines[i..j]
                    .iter()
                    .map(|l| l.trim().trim_start_matches('/').trim_start_matches('!').trim_start_matches('/'))
                    .collect::<Vec<_>>()
                    .join(" ")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if txt.to_uppercase().replace('_', "-").contains(&n) {
                    out.push((rel.clone(), txt));
                }
                i = j;
            } else {
                if st.to_uppercase().replace('_', "-").contains(&n) {
                    out.push((rel.clone(), st.split_whitespace().collect::<Vec<_>>().join(" ")));
                }
                i += 1;
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// ⛔ HAND-WRITTEN, and re-derived EXACTLY by the test below — never computed from `blocks()`, or it
/// would always agree with itself and a silently added deferral would move the number with no diff.
const STATED_PER_FILE: &[(&str, usize)] = &[
    ("bin/evolmoves/args.rs", 6),
    ("bin/evolmoves/commands/calibrate_weights.rs", 1),
    ("bin/evolmoves/commands/init.rs", 1),
    // 2026-12-29, the fixed-profile-mixture lift: mcmc.rs 38 -> 39 (the new second-substitution-owner
    // composition guard, which IS a deferral: the reference runs all six members) and model.rs 4 -> 3
    // (the blanket `require_profile_mixture_owner` doc lost its deferral clause when the plain CHAIN was
    // ported; the function survives for the two dense-only consumers and still defers for them).
    // ★ The TOTAL is unchanged at 98 — one deferral moved file rather than appearing or vanishing — which
    // is exactly the move a total-only census would have been blind to.
    // 39 -> 38 on 2026-12-29: `--tkfdp-realign` PORTED (I-31), so its deferral marker is gone.
    // 38 -> 39 on 2026-12-29d: `--rate4site x --sample-tkfdp` SPLIT out of the shared ReferenceDefect
    // refusal into its own measured `Port` deferral (the reference is the informative tier there).
    ("bin/evolmoves/commands/mcmc.rs", 39),
    // 2026-12-29b: model.rs 3 -> 4, the unit-rate guard at the shared per-class loader.  ⚠ It is a
    // DEFERRAL and not a precondition: the reference ACCEPTS a non-unit-rate mixture class, and this
    // binary refuses it only because its per-class loader applies the #163 rescale the reference's blocky
    // loader does not.  Inert on every fixture in the repo (measured ~5e-16), loud if one ever is not.
    ("bin/evolmoves/model.rs", 4),
    ("bin/evolmoves/replica.rs", 1),
    ("cli/launch.rs", 1),
    ("cli/validate_composition.rs", 1),
    ("engine/adapt.rs", 1),
    ("engine/align/moves.rs", 3),
    ("engine/move_classes.rs", 13),
    ("engine/readouts.rs", 1),
    ("engine/run.rs", 4),
    ("engine/state.rs", 8),
    ("engine/submodels/config.rs", 1),
    ("engine/submodels/tkfdp.rs", 2),
    ("engine/summed_out.rs", 2),
    ("engine/target.rs", 1),
    ("engine/topology/attach.rs", 1),
    ("engine/topology/moves.rs", 4),
    ("fsa/pipeline.rs", 1),
    ("io/newick.rs", 2),
    ("numerics/desym.rs", 1),
];

/// ⛔ Likewise hand-written: the TOTAL and the FILE COUNT.  `doc/findings/port-debt-register.md`
/// quotes these, so a change here is a change the register owes.
const STATED_TOTAL: usize = 99; // 98 -> 99 (unit-rate guard) -> 98 (--tkfdp-realign ported) -> 99 (rate4site x tkfdp split)
const STATED_FILES: usize = 23;

/// The shortest deferral block that still states a reason, measured: 29 characters.  A bare marker
/// with no reason is the one thing a deferral must never be — it defers work AND the decision.
const MIN_REASON_CHARS: usize = 25;

#[test]
fn the_deferral_population_matches_the_stated_per_file_counts() {
    let rows = blocks();
    let mut got: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for (f, _) in &rows {
        *got.entry(f.clone()).or_default() += 1;
    }
    let stated: std::collections::BTreeMap<String, usize> =
        STATED_PER_FILE.iter().map(|(f, n)| ((*f).to_string(), *n)).collect();

    let added: Vec<String> = got
        .iter()
        .filter(|(f, n)| stated.get(*f) != Some(n))
        .map(|(f, n)| format!("{f}: found {n}, stated {:?}", stated.get(f)))
        .collect();
    let gone: Vec<String> = stated
        .keys()
        .filter(|f| !got.contains_key(*f))
        .map(|f| format!("{f}: stated but NO deferral found"))
        .collect();
    assert!(
        added.is_empty() && gone.is_empty(),
        "the DEFERRED-BY-NAME population moved — a deferral was added or removed without a decision.\n\
         Update STATED_PER_FILE (and the register's D-9 row, which quotes the total) in the SAME change:\n  {}\n  {}",
        added.join("\n  "),
        gone.join("\n  ")
    );
    assert_eq!(rows.len(), STATED_TOTAL, "STATED_TOTAL is stale");
    assert_eq!(got.len(), STATED_FILES, "STATED_FILES is stale");
}

#[test]
fn every_deferral_states_a_reason() {
    let thin: Vec<String> = blocks()
        .into_iter()
        .filter(|(_, t)| t.chars().count() < MIN_REASON_CHARS)
        .map(|(f, t)| format!("{f}: {t:?}"))
        .collect();
    assert!(
        thin.is_empty(),
        "a deferral must say WHY, or it defers the decision as well as the work:\n  {}",
        thin.join("\n  ")
    );
}

#[test]
fn this_census_does_not_scan_itself() {
    // ⛔ The trap this estate has recorded three times: a source scraper matching its own needle.
    // This file is `#[cfg(test)] mod`-declared, so the walk must classify it test-only.
    assert!(
        !crate_sources().iter().any(|(f, _)| f.ends_with("deferral_census.rs")),
        "the deferral census is being WALKED — it would scrape its own needle and its own doc comment"
    );
    // Non-vacuity: the file really does contain the needle, so the exclusion is doing work.
    let me = include_str!("deferral_census.rs");
    assert!(
        me.to_uppercase().contains(&needle()),
        "this guard is vacuous — the census file no longer contains the needle it excludes"
    );
}

#[test]
fn the_truncation_rule_is_the_shared_one() {
    // ⛔ The I-5 shape: a `#[cfg(test)] mod <ident>;` DECLARATION is not a test module's BODY, and
    // cutting there hides production code below it.  This census must inherit the shared fix rather
    // than re-spell the rule — pinned so a local copy cannot drift back to the naive form.
    let decl = "fn a() {}\n#[cfg(test)] mod t;\nfn b() {}\n#[cfg(test)]\nmod inner { fn c() {} }\n";
    let kept = production_src(decl);
    assert!(kept.contains("fn b()"), "a cfg(test) mod DECLARATION must not truncate the file");
    assert!(!kept.contains("fn c()"), "a cfg(test) mod BODY must truncate the file");
}
