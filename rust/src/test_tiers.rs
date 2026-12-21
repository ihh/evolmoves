//! ★★ **The cargo estate's TIER PARTITION — the Rust counterpart of the jest tiers.**
//!
//! The jest estate has been stratified for a long time (`tier1` / `native-cli` / `backstop` /
//! `env` / `_stat_`), with `test-tier-partition.test.ts` asserting the tiers EXACTLY partition it.
//! The cargo estate had **no stratification at all**: one `cargo test --release --features cli`,
//! and the W5 statistical burn-down poured heavy chains straight into it.
//!
//! ✔ **MEASURED 2026-12-04, per module, which is what settled the design:** of 842 tests in 148
//! modules, **26 tests in 11 modules carry 872.5 s** while the other **136 modules carry 11.2 s**
//! — 98.7 % of the wall in 3 % of the tests.  There is no gradient to agonise over; it is two
//! populations.
//!
//! ⇒ **the tiers**, with the WARM walls measured after the split:
//! - **FAST** (`npm run test:rust`, the default `cargo test`): **819 tests, 86.8 s**.  What a
//!   developer and the per-PR CI job run.
//! - **STAT** (`npm run test:rust-stat` = `cargo test -- --ignored`): **26 tests, 364.3 s**.
//!   Nightly/dispatch, matching the jest `_stat_` posture.
//! - **PERF PROBE** (`--ignored`, gpu feature): not gates at all — timing measurements run by hand.
//!
//! ⚠ **The fast lane is 86.8 s, NOT the 11.2 s the module table above sums to**, and the difference
//! is worth stating because it corrects my own first reading: that 11.2 s is the LIB binary's fast
//! modules only, while `cargo test` also runs ~17 INTEGRATION binaries (the golden tiers, the CLI
//! spawns, the simulate round-trips) that carry the other ~75 s.  Tiering the lib's statistical
//! cells does not touch those.
//!
//! ⚠ **And tiering does not reduce the RELEASE COMPILE**, which is the other ~250 s of a cold
//! `cargo test` and the single largest term in CI.  The split buys a fast ITERATION loop and a
//! per-PR budget; it does not buy a fast cold build, and claiming otherwise would be measuring the
//! wrong thing.
//!
//! ⛔⛔ **THE PROPERTY THIS MODULE EXISTS FOR: a bare `#[ignore]` is forbidden.**  An ignored test
//! with no declared tier is precisely how a gate stops running without anyone deciding that it
//! should — the silent-skip class this repo has been bitten by on the GPU tier (8 of 13 scripts
//! printing SKIP while the suite exited 0) and in jest (`_diag_reattach_forward_breakdown`, gated
//! on a wasm export that never existed, so it had never run once).  Every `#[ignore]` must carry a
//! `"<tier>: <reason>"` string, and the tier must be one this module knows about.
//!
//! ⚠ The scan reads SOURCE TEXT and skips comment lines — a doc comment that discusses `#[ignore]`
//! in prose must not satisfy, or violate, a gate about code.  (Two such comments exist; one of them
//! used to claim this very cell was "deliberately NOT ignored".)

#![cfg(test)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The tier tags a `#[ignore]` may declare.  ⛔ CLOSED: a new tag is a deliberate edit here, not a
/// string someone invents at a call site.
const TIERS: [&str; 2] = ["stat-tier", "perf-probe"];

/// The modules whose tests live in the STAT tier, with the MEASURED per-module runtime that put
/// them there (2026-12-04, `--test-threads=4`, release).
///
/// ⚠ Hand-written ON PURPOSE, and compared to the source as a SET in both directions below.  A list
/// derived from the source would always agree with itself: the point is that moving a cell between
/// tiers has to be a visible edit here, next to the number that justifies it.
const STAT_TIER_MODULES: [(&str, f64); 35] = [
    ("engine::submodels::site_classes::mutsel_fitness_recovery_tests", 363.7),
    ("engine::submodels::site_classes::mutsel_sites_db_tests", 253.0),
    // ⚠ 219.6 s was the figure before W5-41 added TWO cells on the reference's adjacent-ins/del
    //   fixture (~15 s + ~27 s): the path-lift non-vacuity measurement and a PGA flux cell on the
    //   fixture where that term is actually exercised (7.1 % vs 0.638 % ambiguity).
    // ⚠ 262.0 → 320.0 on 2026-12-20: the per-move cell went 240 k → 700 k iterations (~25 s → ~75 s,
    //   bought to clear a 60-count pair floor once a sentinel artifact stopped inflating its pair
    //   counts) and a ~8 s self-loop pin was added beside it.  ⛔ INCREMENTAL, like the entry above
    //   it — the BASE figure is still the 2026-12-04 `--test-threads=4` measurement and was NOT
    //   re-taken here.  ⚠ And it looks stale: a run of this module at DEFAULT thread count on
    //   2026-12-20 took 1109.7 s for its 21 cells, which is not comparable (different parallelism)
    //   but is far enough off to be worth re-measuring the declared way before anyone leans on it.
    // ⚠ 320.0 → 350.0 on 2026-12-20: W5 `_stat_db_mixed_labeled_brlen` adds a ~28 s cell (the
    //   branch-length-bin projection, where the two branch-length movers are assessable at all).
    // ⚠ 350.0 → 515.0 on 2026-12-20: W5 `_stat_db_mixed_labeled_long` adds a MEASURED 162.95 s cell
    //   (a 4 M-iteration chain snapshotted at four prefixes — the CONVERGENCE RATE of maxDev).  That
    //   one cell is now the module's single largest entry, and it is where the 4 M comes from: at the
    //   sibling's 700 k the shortest 3 % prefix cannot clear a count floor at all, so the trend has
    //   nothing to be measured over.
    ("engine::topology::moves::flux_balance_tests", 515.0),
    ("engine::align::moves::branch_site_moving_db_tests", 457.0),
    ("engine::timetree::densities::bdmm_db_tests", 441.4),
    ("engine::submodels::site_classes::codon_site_omega_class_pair_tests", 155.4),
    ("engine::submodels::site_classes::branch_omega_recovery_tests", 139.1),
    ("engine::submodels::cat::informed_profile_recovery_tests", 30.0),
    ("engine::submodels::cat::dp_partition_recovery_tests", 22.0),
    ("engine::submodels::cat::moving_align_db_tests", 54.0),
    ("engine::mixdom::train_recovery_tests", 174.0),
    ("engine::mixdom::joint_target_tests", 20.0),
    ("kernels::block_gibbs::hr_block_gibbs_db_tests", 17.0),
    ("models::codon::omega_recovery_tests", 30.9),
    // W5-45 (the log-Z convergence, 14.5 s) + W5-56 (the DB/reachability decomposition, 290 s --
    // three pooled 2M-iteration chains plus one 445 916-history enumeration).
    ("engine::indel::boss_log_z_tests", 305.0),
    ("engine::timetree::densities::bd_sbc_tests", 64.0),
    ("engine::timetree::densities::yule_sbc_tests", 5.0),
    ("engine::timetree::densities::fbd_sa_sbc_tests", 125.0),
    ("engine::timetree::densities::masco_sbc_tests", 132.0),
    ("engine::align::moves::align_subtree_sbc_tests", 7.0),
    ("analysis::state_lumping::envelope_consistency_tests", 21.0),
    // W5-53 — the alignSubtree chain vs the exact enumerated posterior.  100k iterations in 4.0 s
    // against the reference's 396 s.
    ("analysis::state_lumping::mh_vs_exact_tests", 4.0),
    // W5-54 — the top-cell ratio + accepted-flux symmetry on the same oracle.  200k iterations in
    // 8.8 s against the reference's 217 s.
    ("analysis::state_lumping::chain_vs_oracle_tests", 9.0),
    ("engine::timetree::densities::epiinf_growth_db_tests", 27.2),
    // ⚠ The module path is the INNER module: its sibling (the 0.07 s prior-only transcription pin)
    //   stays in the FAST lane, which is why the chain cell lives one level down.
    ("engine::timetree::densities::fbd_sa_fixture_tests::fbd_sa_db_tests", 6.0),
    ("models::raser::nu_recovery_tests", 8.9),
    ("engine::submodels::partition::unlinked_freq_recovery_tests", 6.7),
    ("engine::submodels::partition::unlinked_exch_recovery_tests", 7.6),
    ("engine::submodels::partition::rate_slide_recovery_tests", 5.5),
    ("engine::timetree::densities::phylodynamic_db_tests", 5.3),
    ("engine::timetree::state::calibration_recovery_tests", 5.0),
    // ⚠ 10.3 s was the single-cell figure; W5-40 added a THREE-CHAIN pooled cell at 2 M iterations
    //   each (~273 s measured).  Pooling is not a convenience here — the baseline and perturbed
    //   single-seed distributions OVERLAP, so one chain cannot carry the claim; see the cell.
    ("analysis::trace_diag::visit_ratio_tests", 285.0),
    // W5-57 — the Detailed Balance Report: a 200 000-iteration alignSubtree-only chain plus the
    // report render.  ⚠ 10 s against the reference's 800 s, because the port needs no per-proposal
    // JS callback: the proposal-level channel records in-engine.
    ("analysis::trace_diag::db_report_tests", 11.0),
    // W5-42 — the two TKF-DP auxiliary movers: alpha_z vs an exact 1-D grid (~6 s) and the Potts
    //   slide vs an independent joint RW (~73 s, two 300k chains).
    ("engine::submodels::tkfdp::cluster_moves_stat_tests", 80.0),
    ("engine::submodels::site_classes::raser_persite_class_pair_tests", 3.2),
];

/// The threshold that decides the tier, stated so the list above is reproducible rather than
/// a set of choices.  ⚠ A module BELOW it may still be moved up if it is slow for a reason that
/// will grow; what is forbidden is a module ABOVE it quietly sitting in the fast lane.
const FAST_LANE_BUDGET_SECONDS: f64 = 3.0;

fn src_files() -> Vec<PathBuf> {
    fn walk(d: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(d).expect("read_dir").flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut v = Vec::new();
    walk(&root, &mut v);
    v.sort();
    v
}

/// `#[ignore …]` occurrences in CODE (comment lines skipped), as `(file, line, full attribute)`.
fn ignore_sites() -> Vec<(String, usize, String)> {
    let mut out = Vec::new();
    for f in src_files() {
        let text = std::fs::read_to_string(&f).expect("read");
        for (i, line) in text.lines().enumerate() {
            let t = line.trim_start();
            // ⛔ Skip comments: prose that DISCUSSES `#[ignore]` must neither satisfy nor violate a
            //    gate about code.  (The audit-order census was bitten by exactly this self-match.)
            if t.starts_with("//") {
                continue;
            }
            if t.starts_with("#[ignore") {
                out.push((f.display().to_string(), i + 1, t.to_string()));
            }
        }
    }
    out
}

/// The enclosing `mod` path of a line, from the brace nesting.
///
/// ⛔ **RAW STRINGS ARE SKIPPED, and that is not a nicety — it is the defect this function was born
/// with.**  Several test modules build their wire config as a multi-line `r#"{{"root":6,…}}"#`
/// literal, and a naive brace count reads that JSON as dozens of opening and closing scopes: the
/// module stack unwound mid-file and a real stat-tier module resolved to the empty string.  ✔ Caught
/// by this module's own partition test reporting `engine::timetree::densities::` as an undeclared
/// extra — the census finding a bug in the census.
fn module_of(file: &str, line_no: usize) -> String {
    let text = std::fs::read_to_string(file).expect("read");
    let mut stack: Vec<(String, i64)> = Vec::new();
    let mut depth: i64 = 0;
    let mut in_raw = false;
    for (i, line) in text.lines().enumerate() {
        if i + 1 > line_no {
            break;
        }
        let t = line.trim_start();
        if in_raw {
            // Inside a raw string: the only thing that matters is whether it ends here.
            if t.contains("\"#") {
                in_raw = false;
            }
            continue;
        }
        if t.contains("r#\"") && !t.contains("\"#") {
            in_raw = true;
            continue;
        }
        if !t.starts_with("//") {
            if let Some(rest) = t.strip_prefix("mod ").or_else(|| t.strip_prefix("pub mod ")) {
                if t.contains('{') {
                    let name: String =
                        rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                    stack.push((name, depth));
                }
            }
            depth += t.matches('{').count() as i64 - t.matches('}').count() as i64;
            while let Some(&(_, d)) = stack.last() {
                if depth <= d {
                    stack.pop();
                } else {
                    break;
                }
            }
        }
    }
    stack.into_iter().map(|(n, _)| n).collect::<Vec<_>>().join("::")
}

#[test]
fn every_ignored_test_declares_a_known_tier() {
    let sites = ignore_sites();
    assert!(
        !sites.is_empty(),
        "no `#[ignore]` found anywhere — either the stat tier vanished or this scan is broken; \
         both are failures, which is why an empty result is not a pass"
    );
    let mut bad = Vec::new();
    for (f, l, attr) in &sites {
        let ok = TIERS.iter().any(|t| attr.contains(&format!("\"{t}: ")));
        if !ok {
            bad.push(format!("{f}:{l}  {attr}"));
        }
    }
    assert!(
        bad.is_empty(),
        "these `#[ignore]`s declare no known tier ({:?}):\n  {}\n\n\
         ⛔ A bare `#[ignore]` is a gate that stopped running without anyone deciding it should. \
         Write `#[ignore = \"stat-tier: <why>\"]` (a heavy correctness gate, run nightly) or \
         `#[ignore = \"perf-probe: <why>\"]` (a timing measurement, not a gate).",
        TIERS,
        bad.join("\n  ")
    );
}

#[test]
fn the_declared_stat_tier_is_exactly_the_one_in_the_source() {
    let declared: BTreeSet<String> =
        STAT_TIER_MODULES.iter().map(|(m, _)| (*m).to_string()).collect();
    assert_eq!(declared.len(), STAT_TIER_MODULES.len(), "STAT_TIER_MODULES has a duplicate");

    let mut found: BTreeSet<String> = BTreeSet::new();
    for (f, l, attr) in ignore_sites() {
        if !attr.contains("\"stat-tier: ") {
            continue;
        }
        // `src/engine/topology/moves.rs` + `mod flux_balance_tests` → the full test path.
        let rel = f
            .rsplit_once("/src/")
            .map(|(_, r)| r.to_string())
            .unwrap_or_else(|| f.clone());
        let file_path = rel
            .trim_end_matches(".rs")
            .trim_end_matches("/mod")
            .replace('/', "::");
        let m = module_of(&f, l);
        let full = if file_path == "lib" { m.clone() } else { format!("{file_path}::{m}") };
        found.insert(full);
    }

    let missing: Vec<_> = declared.difference(&found).cloned().collect();
    let extra: Vec<_> = found.difference(&declared).cloned().collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "the STAT tier drifted.\n  declared but not in the source: {missing:?}\n  \
         in the source but not declared: {extra:?}\n\n\
         ⛔ Both directions matter: an undeclared stat module means a heavy cell slipped into the \
         fast lane's budget, and a declared-but-absent one means the list is claiming coverage it \
         no longer has."
    );
}

/// ⛔⛔ **A DECLARED STAT MODULE MUST BE WHOLLY IGNORED — the hole this test closes was real.**
///
/// The set-equality check above is satisfied as soon as ONE test in a module carries a `stat-tier`
/// ignore.  So a new heavy cell added to an existing stat module, with the attribute forgotten,
/// lands in the FAST lane and silently spends its budget — which is exactly what happened on the
/// first batch added after the tiering, caught here rather than by a slow CI run.
#[test]
fn no_stat_tier_module_is_only_half_ignored() {
    let mut problems = Vec::new();
    for (module, _) in STAT_TIER_MODULES {
        let short = module.rsplit("::").next().expect("module name");
        let mut found = false;
        for f in src_files() {
            let text = std::fs::read_to_string(&f).expect("read");
            let Some(start) = text.find(&format!("mod {short} {{")) else { continue };
            found = true;
            // The module body ends at the first line whose brace depth returns to zero.
            let body = &text[start..];
            let mut depth = 0i64;
            let mut end = body.len();
            let mut in_raw = false;
            for (off, line) in body.char_indices().filter(|(_, c)| *c == '\n').scan(0usize, |p, (i, _)| {
                let seg = (*p, &body[*p..i]);
                *p = i + 1;
                Some(seg)
            }) {
                let t = line.trim_start();
                if in_raw {
                    if t.contains("\"#") { in_raw = false; }
                    continue;
                }
                if t.contains("r#\"") && !t.contains("\"#") { in_raw = true; continue; }
                if t.starts_with("//") { continue; }
                depth += t.matches('{').count() as i64 - t.matches('}').count() as i64;
                if depth == 0 && off > 0 {
                    end = off + line.len();
                    break;
                }
            }
            let body = &body[..end];
            let tests = body.matches("#[test]").count();
            let ignored = body.matches("#[ignore = \"stat-tier:").count();
            if tests != ignored {
                problems.push(format!("{module}: {tests} #[test], {ignored} stat-tier ignores"));
            }
            break;
        }
        if !found {
            problems.push(format!("{module}: no `mod {short} {{` found in the source"));
        }
    }
    assert!(
        problems.is_empty(),
        "these declared STAT modules are only PARTLY ignored, so the un-ignored tests run in the \
         FAST lane and spend its budget invisibly:\n  {}",
        problems.join("\n  ")
    );
}

#[test]
fn the_stat_tier_budget_is_stated_and_non_trivial() {
    let total: f64 = STAT_TIER_MODULES.iter().map(|(_, s)| *s).sum();
    assert!(
        total > 100.0,
        "the stat tier totals {total:.1} s — if it has shrunk this far the cells have been \
         deleted or moved, not made fast; re-measure before editing this floor"
    );
    for (m, s) in STAT_TIER_MODULES {
        assert!(
            s > FAST_LANE_BUDGET_SECONDS,
            "{m} is declared in the STAT tier at {s:.1} s, below the {FAST_LANE_BUDGET_SECONDS} s \
             fast-lane budget — it belongs in the fast lane, where it would actually run per-PR"
        );
    }
}
