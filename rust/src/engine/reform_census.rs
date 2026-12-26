//! ★★ **R-0 — the POST-RETIREMENT REFORM census: the deliberately-worse code, COUNTED.**
//!
//! `doc/plans/post-retirement-reform-sweep.md` is the owner-directed register of behaviour we MATCH
//! although we have MEASURED it to be wrong or suboptimal, because the reference does it (Ian,
//! 2026-12-22: *"ok as long as we queue an audit and reform sweep for immediately after TS is
//! retired"*).  Its own task **R-0** asks for this: *"a checked census over that marker, modelled on
//! `deferral_census.rs` … Until it exists this file is hand-maintained and a row is true when
//! written."*
//!
//! ⛔ IT IS A THIRD REGISTER, distinct from the two that exist: `refusals.rs` tracks capabilities the
//! native NARROWS and `deferral_census.rs` tracks work NOT YET DONE, while this tracks **shipped,
//! working, gated code that is deliberately WORSE because the reference is**.
//!
//! ⛔⛔ AND IT DRIFTED BEFORE IT WAS EVEN WRITTEN, which is the argument for building it.  ✔ MEASURED
//! on its first run: the plan's table carries **SIX** rows and the source carries **THREE** marker
//! sites covering **TWO** of them.  R-3…R-6 are SEEDED from existing CLAUDE.md landmarks and were
//! never tagged — the plan says so in as many words (*"the table is SEEDED, not complete"*) — so the
//! census declares them rather than failing, and FAILS the day one acquires a marker without its
//! count moving.  ⚠ The plan also records an R-7 that was written and then DELETED on checking,
//! because the increment it described had closed four days earlier.
//!
//! ⚠ Two lessons inherited from the deferral census rather than re-paid: count COMMENT BLOCKS (not
//! line matches — a wrapped sentence is ONE decision), and read the PRODUCTION-truncated crate, so a
//! marker quoted inside a test or a correction note is not counted as a live one.

use super::source_census::census::crate_sources;

/// The marker, assembled at runtime so this file's own source cannot match it (the self-match that
/// has bitten three censuses in this estate).
fn needle() -> String {
    format!("{}-{}-{}", "FAITHFUL", "NOT", "OPTIMAL")
}

/// Every marker COMMENT BLOCK in the production crate, as `(file, row-id, block text)`.
///
/// ⚠ A block may legitimately carry the marker twice (two adjacent reasons); it is ONE decision and
/// is counted once, keyed by the row id it names.
fn sites() -> Vec<(String, String, String)> {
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
                    // ⛔ A block may name SEVERAL rows — ✔ MEASURED: `families.rs` carries R-1 and R-2
                    //    in ONE contiguous comment, and the first version of this extractor took only
                    //    the first id, so R-2 was invisible and the census reported a count it could
                    //    not justify.  One SITE per distinct id in the block.
                    let ids = row_ids(&txt);
                    assert!(!ids.is_empty() || txt.is_empty());
                    if ids.is_empty() {
                        out.push((rel.clone(), String::new(), txt));
                    } else {
                        for id in ids {
                            out.push((rel.clone(), id, txt.clone()));
                        }
                    }
                }
                i = j;
            } else {
                i += 1;
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Every row id a marker block names, e.g. `["R-1", "R-2"]`, in order and deduplicated.  Empty when
/// the block names none — which is itself a failure, since an untagged instance is one nobody can
/// schedule.
fn row_ids(txt: &str) -> Vec<String> {
    let b = txt.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut k = 0usize;
    while k + 2 < b.len() {
        // ⚠ Require a non-alphanumeric char BEFORE the `R`, or `FOUR-1` style text would match.
        let boundary = k == 0 || !(b[k - 1] as char).is_ascii_alphanumeric();
        if boundary && b[k] == b'R' && b[k + 1] == b'-' && b[k + 2].is_ascii_digit() {
            let mut e = k + 2;
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            let id = txt[k..e].to_string();
            if !out.contains(&id) {
                out.push(id);
            }
            k = e;
            continue;
        }
        k += 1;
    }
    out
}

/// Hand-written, re-derived EXACTLY by the test below.  `(row id, number of marker sites)`.
///
/// ⛔ Hand-written on purpose: a count computed from the sites always agrees with itself, so a marker
/// added or removed would move the number with no diff and no failure — the `STATED_COUNTS` discipline
/// this estate already uses in three registers.
const STATED_PER_ROW: &[(&str, usize)] = &[("R-1", 2), ("R-2", 1), ("R-8", 1)];

/// Rows the plan's table carries that have NO marker in the source, each with the reason.
///
/// ⛔ This is NOT an excuse list: a row here that ACQUIRES a marker FAILS as stale, so it empties
/// itself as the tagging catches up.  Every entry must say why it is untagged.
/// Row ids that were ALLOCATED and then RETIRED, with the reason — so the contiguity rule below
/// stays satisfiable.
///
/// ⛔⛔ THE CONTIGUITY CHECK WAS UNSATISFIABLE WITHOUT THIS, AND NOBODY COULD HAVE KNOWN UNTIL THE
/// NEXT ROW WAS ADDED.  It requires the declared ids to form R-1..R-N with no gap; a retired row
/// leaves a hole that neither list fills, so the FIRST row added after a retirement fails no matter
/// what id it takes — R-8 leaves the hole, and R-7 reuses an id the check's own message forbids
/// reusing.  ✔ Measured 2026-12-25, when R-8 became the first row added since R-7 was deleted.
///
/// ⚠ A retirement therefore has to be DECLARED here, not merely written up in the plan.  That is
/// the same lesson the seeded list already encodes: a census can only hold you to what it can read.
const RETIRED: &[(&str, &str)] = &[
    ("R-7", "written and then DELETED on checking — the increment it described had closed four days              earlier, so the row described work that no longer existed.  The id is NOT reused: a              reused id makes two different decisions share one name in the plan's history."),
];

const SEEDED_UNTAGGED: &[(&str, &str)] = &[
    ("R-3", "the lexicographic BranchKey sort in analysis/state_lumping.rs — SEEDED from a CLAUDE.md \
             landmark and NOT re-measured by the sweep; it is also PINNED by a shipped test, so the \
             tag would sit beside an assertion rather than alone."),
    ("R-4", "the per-path mixdom_d3f1 `exch` encoding — SEEDED from the 2026-10-31 canary landmark \
             and NOT re-measured; its two-producer premise is a REFERENCE property that must be \
             re-checked before a marker claims it is still true."),
    ("R-5", "the ~30 `{:.N}` half-to-EVEN render sites — SEEDED from the W6.A-6 finding.  A marker on \
             each of thirty sites would be noise; the sweep needs ONE decision about the convention, \
             so the row is deliberately untagged until that decision names its sites."),
    ("R-6", "mixdom_column_order's empty-path-vs-throw divergence — SEEDED from the F-7 landmark and \
             NOT re-measured; the F-7 work later DISPROVED a neighbouring claim about the same \
             function, so this one is re-measured before it is tagged."),
];

#[cfg(test)]
mod census {
    use super::*;

    #[test]
    fn every_marker_names_a_row_id_and_the_counts_are_stated() {
        let s = sites();
        assert!(!s.is_empty(), "the marker population is EMPTY — the extractor broke, or the sweep's \
                                marker was renamed without this census being told");

        let untagged: Vec<&String> = s.iter().filter(|(_, id, _)| id.is_empty()).map(|(f, _, _)| f).collect();
        assert!(untagged.is_empty(),
            "{} marker site(s) name NO row id, so nobody can schedule them: {untagged:?}.  Tag each \
             with the `R-<n>` row it belongs to in doc/plans/post-retirement-reform-sweep.md.",
            untagged.len());

        let mut got: Vec<(String, usize)> = Vec::new();
        for (_, id, _) in &s {
            match got.iter_mut().find(|(k, _)| k == id) {
                Some((_, c)) => *c += 1,
                None => got.push((id.clone(), 1)),
            }
        }
        got.sort();
        let mut want: Vec<(String, usize)> =
            STATED_PER_ROW.iter().map(|(k, c)| ((*k).to_string(), *c)).collect();
        want.sort();
        assert_eq!(got, want,
            "the FAITHFUL-NOT-OPTIMAL population moved — a deliberately-worse site was added or \
             removed without a decision.  Update STATED_PER_ROW and the plan's table in the SAME \
             change; if a row is now TAGGED, drop it from SEEDED_UNTAGGED too.");
    }

    #[test]
    fn a_seeded_row_that_acquires_a_marker_is_reported_as_stale() {
        let tagged: Vec<String> = sites().into_iter().map(|(_, id, _)| id).collect();
        for (id, why) in SEEDED_UNTAGGED {
            assert!(!tagged.iter().any(|t| t == id),
                "row {id} is declared SEEDED-BUT-UNTAGGED and now HAS a marker — the declaration is \
                 stale.  Move it into STATED_PER_ROW with its site count.");
            // ⛔ A placeholder reason is how a declaration list becomes an excuse list.  The bar is
            //    the refusal register's: enough text to say WHY, not a label.
            assert!(why.len() > 80, "the declaration for {id} is a placeholder, not a reason");
        }
    }

    #[test]
    fn the_two_declared_lists_do_not_overlap_and_cover_the_plans_row_ids() {
        for (id, _) in STATED_PER_ROW {
            assert!(!SEEDED_UNTAGGED.iter().any(|(u, _)| u == id),
                "row {id} is in BOTH lists — a row is either tagged in the source or declared untagged");
        }
        // ⚠ The plan's table is MARKDOWN and is not read here: a census that parsed a doc file would
        //   break on a re-wrap and teach everyone to weaken it.  What IS checked is that the two
        //   Rust-side lists together form a contiguous R-1..R-N with no gap, which is the property a
        //   dropped or renamed row would break.
        for (id, _) in RETIRED {
            assert!(!STATED_PER_ROW.iter().any(|(k, _)| k == id)
                    && !SEEDED_UNTAGGED.iter().any(|(k, _)| k == id),
                "row {id} is RETIRED and also live — a retired id must never be reused");
        }
        let mut ids: Vec<usize> = STATED_PER_ROW.iter().map(|(k, _)| k[2..].parse().unwrap())
            .chain(SEEDED_UNTAGGED.iter().map(|(k, _)| k[2..].parse::<usize>().unwrap()))
            .chain(RETIRED.iter().map(|(k, _)| k[2..].parse::<usize>().unwrap()))
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, (1..=ids.len()).collect::<Vec<_>>(),
            "the row ids are not a contiguous R-1..R-N: {ids:?}.  A deleted row must be RETIRED in \
             the plan with its reason (as R-7 was), not silently dropped, or the next id reuses it.");
    }

    /// A RETIRED row owes its reason, for the same cause the seeded list does: a bare id is an
    /// excuse, and the point of recording a retirement is that the id is never silently reused.
    #[test]
    fn every_retired_row_states_why() {
        for (id, why) in RETIRED {
            assert!(why.len() > 80, "the declaration for {id} is a placeholder, not a reason");
        }
    }

    #[test]
    fn the_census_does_not_match_itself() {
        let n = needle();
        let me = include_str!("reform_census.rs");
        assert!(me.contains("fn needle"), "the self-exclusion check is vacuous");
        assert!(!sites().iter().any(|(f, _, _)| f.ends_with("reform_census.rs")),
            "the census scraped ITSELF — assemble the marker at runtime, and keep this module \
             test-only so the production walk never reads it ({n} appears in its own prose)");
    }
}
