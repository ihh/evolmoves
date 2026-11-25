//! GOLDEN FIXTURES, `kernel` family — the ABSOLUTE instrument, asserted with NO TypeScript and NO
//! subprocess at all.
//!
//! ## What this tier adds that no existing gate can give
//! Every CLI-level correctness gate in this repo is DIFFERENTIAL (spawn the TypeScript CLI, compare
//! bytes).  TypeScript reaches the engine over wasm, so a KERNEL defect is shared by both legs and the
//! comparison is blind to it BY CONSTRUCTION — three such defects shipped under a green suite (#189's
//! `exp(Q·t)` entries at `8.4e13` and `logL = +4817` at exit 0; #191's A=61 eigensolve; the `+I`
//! zero-generator's `−1.11e-16` log diagonal).
//!
//! ⛔ And an `mcmc`-family golden cannot see it either: a golden freezes whatever the engine said, so
//! a wrong-but-stable engine mints a wrong-but-stable golden.  The missing instrument is an
//! INDEPENDENT reference computed far beyond f64 — which is what a `kernel` cell freezes, together
//! with the committed generator that produced it.
//!
//! ## The tolerance discipline, restated because it is the easiest thing to get wrong
//! * EXACT equality (bits) where the answer is representable — `exp(0·t) = I`,
//!   `yang_gamma_rates(1, α) = [1.0]`.
//! * Otherwise a bound DERIVED in `cli::golden_probes::bound_allowed`, with the derivation in words in
//!   `derivation.bound_argument`.  **The fixtures carry no tolerance number at all** — only the
//!   oracle-supplied INPUTS to the derivation, and [`kernel_fixtures_contain_no_chosen_tolerance`]
//!   makes that a checked property rather than a claim.
//! * EVERY entry is compared; the worst is reported WITH ITS FRACTION OF THE BOUND on a pass as well,
//!   so degradation shows as "now at 0.47 of bound" instead of flipping silently.
//!
//! ## MEASURED by a LIVE `evolmoves golden verify`, 2026-11-21 (`worst |engine − truth| / derived bound`)
//! ⚠ These are the fractions a verify prints NOW, not the `at_mint` provenance frozen in each cell —
//! the two diverge the moment a defect is fixed without re-minting, which is what #193/#194 did on
//! 2026-11-20 (the three γ cells below went green with `at_mint` still reading 96.242 / 29.960 /
//! 1.686).  Re-emit this table from `golden verify`; do not hand-edit it.
//! ```text
//! expm-gtr-dna4    t=1e-9 0.250  1e-5 0.250  0.3 0.145  1.0 0.140
//! expm-lg08        t=1e-9 0.100  1e-5 0.050  0.3 0.245  1.0 0.184
//! expm-cat189      t=0.3  0.097  1.0  0.033         (the #189 profile; PI_COND_FLOOR routes it to Padé)
//! rate-matrix      lg08   0.040  ecm61 0.014  cat189 0.047
//! gamma-rates k=4  α=0.05 0.135  0.1 0.467  0.5 0.075  1.0 0.257  2.0 0.139   ·  k=1 EXACT
//! tkf91-joint-log  t=0.35 0.023  1.0 0.013
//! ───────────────────────────── DECLARED, tracked failures ─────────────────────────────
//! expm-ecm61      t=0.3   425×  over bound   (#191, |Δ| = 1.198e-11 at P[15][36])
//! expm/log-expm zero-gen  EXACT-bound mismatch at P[9][9], P[10][10], P[16][16] (lossy √π round-trip)
//! ```
//! ★ **Was SIX declared cells across FOUR tracked items; now THREE across TWO** — the two
//! `tkf91-joint-log` cells (96× / 30×, log γ cancellation) and `gamma-rates k=4 α=0.05` (1.686×, the
//! absolute bisection stop) are GREEN as of the γ batch, #193 / #194 (commit `42468cda`), and their
//! declarations are deleted.
//!
//! ⚠ **The seven γ fractions above moved on 2026-11-21 and NOT because the engine moved** — both of
//! those bounds were RE-DERIVED, because #193/#194 retired the mechanisms the old derivations
//! modelled (a condition number for a subtraction that no longer happens; an ABSOLUTE bracket the
//! bisection no longer uses).  A bound change is a QUESTION change, so all 24 cells were re-minted.
//! Both re-derivations TIGHTEN: `tkf-log-assembly` allows 7.70e-14 at `t = 0.35` where
//! `tkf-gamma-cancellation` allowed 5.10e-13 (6.6×), and `gamma-bisection` dropped from 2.43e-13 to
//! 1.41e-16 at `α = 0.05` (1720×, because the new stop condition is relative and `α` cancels out of
//! the bracket term).  The ENGINE's measured errors are unchanged by the re-derivation — they are the
//! post-#193/#194 values, e.g. `tkf91` `|Δ| = 1.78e-15` at `t = 0.35` against 4.91e-11 before.
//!
//! The green cells sit at 0.013–0.467 of their bounds while the closest declared item is 425× over
//! it — a separation of **910×**.  That separation is the whole claim, and
//! [`the_bound_separates_good_implementations_from_the_declared_defects`] pins it, reading the green
//! side from a live verify for exactly the reason in the ⚠ above.  ⚠ The worst green cell is now
//! `gamma-rates k=4 α=0.1` at 0.467, up from 0.401: a tighter bound buys a stronger instrument and
//! less headroom, and that trade is reported rather than smoothed over.
#![cfg(feature = "cli")]

use evolmoves::cli::golden::{self, CellSpec, GoldenIndex, Verdict};
use evolmoves::cli::golden_probes::{
    self as probes, Bound, KernelCell, BOUND_FORMULAS, BOUND_FORMULA_EXPR, INVARIANT_TAGS,
    PROBE_KINDS, REQUIRED_CROSS_CHECK_SIG_DIGITS,
};
use std::path::{Path, PathBuf};

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden")
}

/// The repo root — a kernel cell's `derivation.generator` is a REPO-RELATIVE path whose sha256 is
/// re-hashed on every load, so the tier needs to know where the repo starts.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn load() -> (GoldenIndex, PathBuf) {
    let root = golden_root();
    let (idx, root) = golden::load_index(&root.join("INDEX.json")).expect("the golden INDEX.json must load");
    (idx, root)
}

fn kernel_specs(idx: &GoldenIndex) -> Vec<&CellSpec> {
    idx.cells.iter().filter(|c| c.family == "kernel").collect()
}

/// Copy the whole golden tree to a scratch root, so a control can perturb a cell without touching the
/// committed fixtures.
fn clone_tree(tag: &str) -> PathBuf {
    let dst = std::env::temp_dir().join(format!("evm-kerntest-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dst);
    copy_dir(&golden_root(), &dst);
    dst
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("mkdir");
    for e in std::fs::read_dir(from).expect("read_dir").filter_map(Result::ok) {
        let p = e.path();
        let t = to.join(e.file_name());
        if p.is_dir() {
            copy_dir(&p, &t);
        } else {
            std::fs::copy(&p, &t).expect("copy");
        }
    }
}

fn read_cell(root: &Path, spec: &CellSpec) -> KernelCell {
    let txt = std::fs::read_to_string(root.join(&spec.file)).expect("read cell");
    serde_json::from_str(&txt).expect("parse cell")
}

fn write_back(root: &Path, spec: &CellSpec, cell: &KernelCell) {
    std::fs::write(root.join(&spec.file), serde_json::to_string_pretty(cell).expect("ser")).expect("write");
}

fn spec_in<'a>(idx: &'a GoldenIndex, id: &str) -> &'a CellSpec {
    idx.cells.iter().find(|c| c.id == id).unwrap_or_else(|| panic!("no cell {id}"))
}

// ───────────────────────────────────────────────────────── the frozen cells

/// Every `kernel` cell: run the probe IN PROCESS and compare EVERY entry to the frozen
/// high-precision reference.  A declared `known_defect` is printed and counted; anything else outside
/// its bound is a failure.
#[test]
fn kernel_golden_cells_match_their_high_precision_oracles() {
    let (idx, root) = load();
    let specs = kernel_specs(&idx);
    assert!(
        specs.len() >= 30,
        "the kernel family must declare the first tranche's 24 cells PLUS W4-1/-2/-3's six (the \
         t = 1e-17 small-t edge, three long-branch cells at t = 10/100, and the `gtr` + `zero` \
         rate-matrix generators that give the BISECTING probe its two simplest cases), found {}.  \
         ⚠ Re-measured with every W4 batch rather than left at the first tranche's figure: a floor \
         that lags the family is a floor a deletion can slip under",
        specs.len()
    );
    let mut bad: Vec<String> = Vec::new();
    let mut declared: Vec<String> = Vec::new();
    let mut worst_green = 0.0f64;
    let mut worst_green_id = String::new();
    for spec in &specs {
        let (v, report) = probes::verify_kernel_cell(&root, &repo_root(), spec);
        match &v {
            Verdict::Ok => {
                // Report the fraction of bound on a PASS too — the whole point of the metric is that
                // drift is visible BEFORE it crosses.
                eprintln!("  ok       {:<48} {report}", spec.id);
                if let Some(f) = report.split_whitespace().nth(1).and_then(|s| s.parse::<f64>().ok()) {
                    if f > worst_green {
                        worst_green = f;
                        worst_green_id = spec.id.clone();
                    }
                }
            }
            Verdict::KnownDefect { .. } => {
                eprintln!("  DECLARED {:<48} {report}", spec.id);
                declared.push(spec.id.clone());
            }
            _ => bad.push(format!("{v}")),
        }
    }
    eprintln!(
        "kernel golden: {} cells, {} DECLARED known defects, worst green {worst_green:.3} of bound ({worst_green_id})",
        specs.len(),
        declared.len()
    );
    assert!(
        bad.is_empty(),
        "\n\n{}\n\n⛔ An ENGINE INACCURATE verdict must NEVER be regenerated away: it means the answer \
         is WRONG against arithmetic that is not the engine's, and there is no legitimate re-baseline \
         of a mathematical truth.  Fix the engine, or widen the bound WITH A NEW DERIVATION (which \
         will then report FIXTURE STALE, as it should).\n",
        bad.join("\n\n")
    );
}

/// Every kernel cell must be eligible to be BELIEVED.  The load gates (generator sha256,
/// `values_dec` → `values_hex` consistency, structural invariants, empty disagreement lists, derived
/// trust) all run here — on every verify, not only at mint, because that is what makes an edited
/// reference value refusable.
#[test]
fn kernel_cells_are_provenanced_and_cross_checked() {
    let (idx, root) = load();
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        assert_eq!(cell.minted.oracle, "high-precision", "{}", spec.id);
        assert_eq!(spec.trust, "high-precision", "{}", spec.id);
        assert!(!cell.minted.motivated_by.trim().is_empty(), "{}", spec.id);
        // ★ The provenance rule here is NOT the mcmc family's `gate_at_mint`, and the distinction is
        // the point: a high-precision cell CREATES evidence no gate had, so naming a gate as its
        // authority would be a lie.  What certifies it is the DERIVATION.
        assert!(!cell.derivation.generator.trim().is_empty(), "{}", spec.id);
        assert_eq!(cell.derivation.generator_sha256.len(), 64, "{}", spec.id);
        // An ARGUMENT, not a label.  A `Derived` bound must spell out the stability reasoning it comes
        // from; an `Exact` one must say why the truth is representable and why no tolerance is
        // admissible.  Both are longer than any plausible one-word placeholder.
        let min = if matches!(cell.oracle.bound, Bound::Derived { .. }) { 200 } else { 100 };
        assert!(
            cell.derivation.bound_argument.len() > min,
            "{}: the bound argument must be an ARGUMENT, not a label ({} chars)",
            spec.id,
            cell.derivation.bound_argument.len()
        );
        assert!(cell.derivation.tool.contains("mpmath"), "{}: {:?}", spec.id, cell.derivation.tool);
        assert!(cell.oracle.dps_hi > cell.oracle.dps, "{}", spec.id);
        assert!(cell.oracle.dps_hi_disagreements.is_empty(), "{}", spec.id);
        assert!(!cell.oracle.cross_checks.is_empty(), "{}", spec.id);
        assert!(
            cell.oracle
                .cross_checks
                .iter()
                .any(|r| r.sig_digits >= REQUIRED_CROSS_CHECK_SIG_DIGITS && r.disagreements.is_empty()),
            "{}: no cross-check run agrees at {REQUIRED_CROSS_CHECK_SIG_DIGITS} significant digits",
            spec.id
        );
        for t in &cell.oracle.invariants {
            assert!(INVARIANT_TAGS.contains(&t.as_str()), "{}: unregistered invariant {t:?}", spec.id);
        }
        // The generator must be the SAME one for every cell in a tranche — a per-cell generator would
        // make "the audit trail" plural and unreviewable.  Asserted as a shared PREFIX + a single
        // agreed path (see `the_generator_script_is_committed_and_is_the_single_audit_trail`), never as
        // a literal filename here: the TypeScript/python-independence scanner forbids naming a
        // generation-time source file in a verify-path test, and that scanner is right to.
        assert!(
            cell.derivation.generator.starts_with("scripts/golden/reference/"),
            "{}: {:?}", spec.id, cell.derivation.generator
        );
    }
}

/// ★ The written derivation must state the formula the CODE evaluates — the §7.1 drift, as a gate.
///
/// Every `expm` cell's `bound_argument` once described a THREE-term bound whose third term
/// (`+ n·(asym/2)·t`) `bound_allowed` never computed and `ProbeAux` had no field for.  Nothing failed:
/// the prose is produced by the mpmath generator and FROZEN into the cell, so no type ties it to the
/// `match` arm it describes, and the only existing check on it was a LENGTH (`> 200` chars) — which a
/// wrong argument passes as easily as a right one.  That is the [[hand-maintained-list-drift-class]]
/// landing on a bound's own audit trail, inside the mechanism built to stop a chosen tolerance.
///
/// So the ASCII shape of each formula is declared ONCE, in `BOUND_FORMULA_EXPR`, three lines above the
/// `match` that implements it, and every cell's prose must contain it VERBATIM.  Two links, both gated:
/// `the_expm_bound_tracks_its_derivation` pins the implemented arithmetic to exactly those terms
/// (equality at `t > 0`, so adding or dropping one fails), and this pins the prose to the same shape.
/// ⚠ This is NOT a tolerance check — it asserts no number.  The complement is also asserted: prose
/// claiming a term the formula does not have (`asym`, the one that actually drifted) is refused.
#[test]
fn kernel_bound_prose_states_the_formula_the_code_evaluates() {
    let (idx, root) = load();
    let mut seen = 0;
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        let Bound::Derived { formula } = &cell.oracle.bound else { continue };
        let expr = BOUND_FORMULA_EXPR
            .iter()
            .find(|(f, _)| f == formula)
            .unwrap_or_else(|| panic!("{}: formula {formula:?} has no declared expression", spec.id))
            .1;
        let prose = &cell.derivation.bound_argument;
        assert!(
            prose.contains(expr),
            "{}: the written derivation does not state the formula the code evaluates.\n  \
             BOUND_FORMULA_EXPR[{formula:?}] = {expr:?}\n  \
             ⇒ either the prose describes a bound `bound_allowed` does not compute (the §7.1 defect: a \
             written derivation that drifted from its implementation), or the implementation moved and \
             the generator's `BOUND_ARGUMENTS` was not re-run.  Fix BOTH, then re-mint: an audit trail \
             that misdescribes the code is worse than no audit trail, because it reads as checked.",
            spec.id
        );
        // The term that DID drift, named: a cell may describe `asym` as a DIAGNOSTIC folded into term
        // 1 (which the shipped prose does, at length), but it may not state it as a term of the bound.
        assert!(
            !prose.contains("n*(asym/2)*t + ") && !prose.contains("+ n*(asym/2)*t."),
            "{}: the prose states `n*(asym/2)*t` as a term OF the bound; `bound_allowed` has no such \
             term and `ProbeAux` has no `asym` field.  Implement it (and re-derive the separation it \
             erodes) or describe it as folded into term 1 — do not document it as computed.",
            spec.id
        );
        seen += 1;
    }
    // The guard must not pass by finding nothing: this family's `Derived` cells are the majority.
    assert!(seen >= 21, "only {seen} Derived cells were checked — the guard has gone vacuous");
}

/// ★ "The bound is DERIVED, not chosen" — as a CHECKED property of the artifacts.
///
/// A tolerance is a threshold, and a frozen tolerance is a magic constant nobody re-derives.  So the
/// fixtures are structurally incapable of carrying one: `Bound` has exactly two variants, `Exact`
/// (which carries NO number, only a `why`) and `Derived` (which names a formula implemented in Rust
/// next to this test).  The only numbers a cell may supply are the formula's declared INPUTS.
#[test]
fn kernel_fixtures_contain_no_chosen_tolerance() {
    let (idx, root) = load();
    // The inputs each formula is allowed to read.  A cell smuggling an extra key would be supplying a
    // number the derivation does not use — i.e. a tolerance by the back door.
    let allowed: &[(&str, &[&str])] = &[
        ("expm-backward-stable", &["n", "s_norm", "t"]),
        ("rate-matrix-construction", &["n"]),
        ("gamma-bisection", &["k", "alpha"]),
        // ⚠ `tkf-log-assembly` reads exactly ONE input, and that is deliberate: its predecessor
        // `tkf-gamma-cancellation` was allowed BOTH `kappa_gamma` (which the formula read) and
        // `gamma` (which it did not), so the allow-list was admitting an unread number — the very
        // thing this test exists to refuse.  Keep it minimal; `gamma` now rides as a DIAGNOSTIC.
        ("tkf-log-assembly", &["log_mag_max"]),
    ];
    let mut n_exact = 0;
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        match &cell.oracle.bound {
            Bound::Exact { why } => {
                n_exact += 1;
                assert!(why.len() > 80, "{}: an EXACT bound must say WHY the truth is representable", spec.id);
            }
            Bound::Derived { formula } => {
                assert!(BOUND_FORMULAS.contains(&formula.as_str()), "{}: {formula:?}", spec.id);
                let ok = allowed.iter().find(|(f, _)| f == formula).expect("formula allow-list").1;
                for k in cell.oracle.bound_inputs.keys() {
                    assert!(
                        ok.contains(&k.as_str()),
                        "{}: bound_inputs carries {k:?}, which formula {formula:?} does not read — an \
                         unread numeric input is a tolerance by the back door",
                        spec.id
                    );
                }
            }
        }
    }
    assert!(n_exact >= 3, "the family must contain EXACT cells (found {n_exact}); where the true answer \
                           is representable, a tolerance is not admissible at all");
}

/// Every registered probe kind and bound formula must be EXERCISED by at least one cell.  A registry
/// entry nothing uses is dead code that looks like coverage.
#[test]
fn every_registered_probe_and_bound_formula_is_exercised() {
    let (idx, _root) = load();
    let specs = kernel_specs(&idx);
    for kind in PROBE_KINDS {
        assert!(
            specs.iter().any(|s| s.probe.as_ref().is_some_and(|p| p.probe == kind)),
            "probe {kind:?} is registered but no cell uses it"
        );
        assert!(probes::probe_impl(kind).is_some(), "probe {kind:?} is registered with no implementation");
    }
    let (_, root) = load();
    for f in BOUND_FORMULAS {
        assert!(
            specs.iter().any(|s| {
                probes::load_kernel_cell(&root, &repo_root(), s)
                    .map(|c| matches!(&c.oracle.bound, Bound::Derived { formula } if formula == f))
                    .unwrap_or(false)
            }),
            "bound formula {f:?} is registered but no cell uses it"
        );
        // …and must declare the ASCII shape every cell's prose is held to, so a NEW formula cannot
        // ship with an undescribed (hence undrifted-from) derivation.
        assert!(
            BOUND_FORMULA_EXPR.iter().any(|(name, e)| *name == f && !e.trim().is_empty()),
            "bound formula {f:?} has no entry in BOUND_FORMULA_EXPR — see \
             `kernel_bound_prose_states_the_formula_the_code_evaluates`"
        );
    }
    for (name, _) in BOUND_FORMULA_EXPR {
        assert!(BOUND_FORMULAS.contains(&name), "BOUND_FORMULA_EXPR names unregistered formula {name:?}");
    }
}

/// ★ THE SEPARATION CLAIM, pinned: good implementations sit comfortably INSIDE the derived bound and
/// the declared defects sit far OUTSIDE it.  A bound that accepted everything would assert nothing; a
/// bound that rejected good arithmetic would be re-baselined away within a week.
#[test]
fn the_bound_separates_good_implementations_from_the_declared_defects() {
    let (idx, root) = load();
    let mut green: Vec<(String, f64)> = Vec::new();
    let mut declared: Vec<(String, f64)> = Vec::new();
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        if cell.known_defect.is_some() {
            // For a DECLARED defect the at-mint fraction is the right number: the declaration exists
            // because the cell was over bound when it was written, and `load_kernel_cell` already
            // refuses a declaration whose cell now passes (KNOWN DEFECT RESOLVED).
            declared.push((
                spec.id.clone(),
                cell.engine_at_mint.worst_fraction_of_bound.unwrap_or(f64::INFINITY),
            ));
        } else {
            // ⚠ For a GREEN cell the at-mint fraction is NOT the right number, and using it was a
            // latent bug: `engine_at_mint` is frozen mint-time PROVENANCE, so a cell minted against a
            // broken engine keeps its over-bound at-mint value forever — even after the defect is
            // fixed and its declaration correctly deleted.  That is exactly what happened when #193
            // and #194 were fixed (2026-11-20): three cells went green with `at_mint` still reading
            // 96.242 / 29.960 / 1.686, and this assertion failed on CORRECT fixtures.  The separation
            // claim is about where the engine sits relative to the bound NOW, so read it from a live
            // verify (~0.07 s for the whole family) rather than from history.
            let (v, report) = probes::verify_kernel_cell(&root, &repo_root(), spec);
            assert!(
                matches!(v, Verdict::Ok),
                "{} carries no known-defect declaration, so it must verify OK; got {}:\n{report}",
                spec.id,
                v.class()
            );
            let f = report
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or_else(|| panic!("{}: cannot read the fraction out of {report:?}", spec.id));
            green.push((spec.id.clone(), f));
        }
    }
    assert!(green.len() >= 15, "too few green cells to make the claim: {}", green.len());
    assert!(!declared.is_empty(), "the separation claim needs at least one declared defect");
    for (id, f) in &green {
        assert!(*f <= 1.0, "{id} is at {f:.3e} of its bound at mint but is not declared a known defect");
    }
    for (id, f) in &declared {
        assert!(*f > 1.0, "{id} declares a known defect but was INSIDE its bound at mint ({f:.3})");
    }
    let worst_green = green.iter().map(|(_, f)| *f).fold(0.0f64, f64::max);
    let best_declared = declared.iter().map(|(_, f)| *f).fold(f64::INFINITY, f64::min);
    eprintln!(
        "bound separation: worst GREEN {worst_green:.3} of bound, closest DECLARED defect {best_declared:.3e}× \
         it ⇒ a gap of {:.3e}×",
        best_declared / worst_green.max(1e-300)
    );
    assert!(
        worst_green < 1.0,
        "the worst green cell is AT its bound ({worst_green:.6}) — the bound has no headroom left, so \
         the tier is one ULP from a false alarm.  Re-derive it; do NOT widen it by a round number."
    );
}

/// How much of the freeze rests on ONE implementation, across BOTH families — a visible, countable
/// statement, plus the coverage matrix.
///
/// ⛔ A kernel cell does NOT promote an `mcmc` cell's `trust`, and the matrix is careful to say so: an
/// MCMC chain's trust is not a function of its kernels' trust, because the chain also depends on the
/// RNG stream, the move dispatch, the Hastings algebra and the history surgery, none of which a kernel
/// cell touches.  What the matrix buys is a countable statement of which `mcmc` cells have no
/// independent arithmetic under them AT ALL.
#[test]
fn golden_trust_census_counts_all_three_levels_and_prints_kernel_coverage() {
    let (idx, root) = load();
    let mut single = 0usize;
    let mut independent = 0usize;
    let mut high = 0usize;
    for spec in &idx.cells {
        match spec.trust.as_str() {
            "single-oracle" => single += 1,
            "independent" => independent += 1,
            "high-precision" => high += 1,
            other => panic!("{}: unknown trust level {other:?}", spec.id),
        }
    }
    eprintln!(
        "golden trust census: {single} single-oracle, {independent} independent, {high} high-precision \
         ({} cells)",
        idx.cells.len()
    );
    // Coverage: which mcmc cells have independent arithmetic under their kernels.
    let mut covered: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        for m in &cell.minted.covers {
            covered.entry(m.clone()).or_default().push(spec.id.clone());
        }
    }
    let mut uncovered: Vec<&str> = Vec::new();
    for spec in idx.cells.iter().filter(|c| c.family == "mcmc") {
        match covered.get(&spec.id) {
            Some(k) => eprintln!("  {:<18} {:<14} kernel coverage: {}", spec.id, spec.trust, k.join(", ")),
            None => {
                eprintln!("  {:<18} {:<14} kernel coverage: NONE  ⚠", spec.id, spec.trust);
                uncovered.push(&spec.id);
            }
        }
    }
    assert!(high >= 20, "the kernel family must be declared high-precision, found {high}");
    // Not a threshold on coverage — a declared, printed list, so it cannot quietly grow.
    eprintln!("mcmc cells with NO kernel coverage: {}", if uncovered.is_empty() { "none".into() } else { uncovered.join(", ") });
}

// ───────────────────────────────────────────────────────── controls: the harness must FAIL correctly

/// Editing a frozen reference value must be REFUSED, in both representations and in both directions.
#[test]
fn kernel_fails_as_untrusted_when_the_reference_is_edited() {
    let cases: Vec<(&str, fn(&mut KernelCell), &str)> = vec![
        (
            "values_dec edited",
            |c| c.oracle.values_dec[5] = "1.234567890123456789012345e-1".into(),
            "describe DIFFERENT doubles",
        ),
        (
            "values_hex edited",
            |c| c.oracle.values_hex[5] = format!("{:016x}", 0.5f64.to_bits()),
            "describe DIFFERENT doubles",
        ),
        (
            "generator sha edited",
            |c| c.derivation.generator_sha256 = "0".repeat(64),
            "the generator has been edited since this value was derived",
        ),
        (
            "cross_checks emptied",
            |c| c.oracle.cross_checks.clear(),
            "MANDATORY here, because Rust cannot re-derive the oracle",
        ),
        (
            "cross-check disagreement reintroduced",
            |c| {
                c.oracle.cross_checks[0].disagreements.push(probes::Disagreement {
                    index: 0,
                    label: "x".into(),
                    what: "synthetic".into(),
                    a: "1".into(),
                    b: "2".into(),
                })
            },
            "the two independent routes do not agree",
        ),
        (
            "cross-check weakened below the required digit count",
            |c| {
                for r in c.oracle.cross_checks.iter_mut() {
                    r.sig_digits = 3;
                }
            },
            "a weak run cannot satisfy the cross-check mandate",
        ),
        (
            "dps_hi disagreement reintroduced",
            |c| {
                c.oracle.dps_hi_disagreements.push(probes::Disagreement {
                    index: 0,
                    label: "x".into(),
                    what: "synthetic".into(),
                    a: "1".into(),
                    b: "2".into(),
                })
            },
            "NOT stable at higher precision",
        ),
        (
            "dps_hi not actually higher",
            |c| c.oracle.dps_hi = c.oracle.dps,
            "must exceed oracle.dps",
        ),
        ("invariants emptied", |c| c.oracle.invariants.clear(), "oracle.invariants is empty"),
        (
            "bound argument blanked",
            |c| c.derivation.bound_argument = "  ".into(),
            "a bound must come with its DERIVATION in words",
        ),
        (
            "oracle kind downgraded",
            |c| c.minted.oracle = "rust-regen".into(),
            "accepts only \"high-precision\"",
        ),
        (
            "round_residual_ulp beyond half an ULP",
            |c| c.oracle.round_residual_ulp[3] = 7.5,
            "not the correctly-rounded double",
        ),
    ];
    for (name, mutate, needle) in cases {
        let root = clone_tree(&format!("edit-{}", name.replace(' ', "-")));
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
        let mut cell = read_cell(&root, &spec);
        mutate(&mut cell);
        write_back(&root, &spec, &cell);
        match probes::load_kernel_cell(&root, &repo_root(), &spec) {
            Err(Verdict::GoldenUntrusted { reason, .. }) => assert!(
                reason.contains(needle),
                "[{name}] expected a refusal mentioning {needle:?}, got:\n{reason}"
            ),
            Err(other) => panic!("[{name}] expected GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
            Ok(_) => panic!("[{name}] an edited reference was ACCEPTED — the trust gate is not firing"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// ★ A FROZEN reference that is not a valid instance of the mathematical object must be refused —
/// using neither the engine nor the oracle.  This is the third instrument, and it is the one that
/// would have caught #189's `8.4e13` entry on its own.
#[test]
fn kernel_fails_when_the_frozen_reference_violates_its_own_invariant() {
    let root = clone_tree("invariant");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
    let mut cell = read_cell(&root, &spec);
    // Put an #189-shaped value into the reference: a transition "probability" of 8.4e13.  Both
    // representations are updated together, so the dec/hex gate cannot fire first — the only thing
    // standing between this and a frozen lie is the structural invariant.
    let bogus = 8.4e13f64;
    cell.oracle.values_dec[7] = format!("{bogus:.24e}");
    cell.oracle.values_hex[7] = format!("{:016x}", bogus.to_bits());
    cell.oracle.round_residual_ulp[7] = 0.0;
    write_back(&root, &spec, &cell);
    match probes::load_kernel_cell(&root, &repo_root(), &spec) {
        Err(Verdict::GoldenUntrusted { reason, .. }) => {
            assert!(reason.contains("violates its own declared invariant"), "{reason}");
            assert!(reason.contains("stochastic"), "{reason}");
            assert!(reason.contains("8.4"), "the refusal must name the offending value: {reason}");
        }
        Err(other) => panic!("expected GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
        Ok(_) => panic!("a reference with a transition probability of 8.4e13 was ACCEPTED"),
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// An INFLATED `‖S‖₂` would widen the bound — i.e. weaken the test rather than break it, which is the
/// quiet failure mode.  `‖S‖₂ ≤ ‖S‖_∞` always holds for a symmetric `S`, and Rust computes `‖S‖_∞`
/// itself, so an inflated frozen norm is refusable.
#[test]
fn kernel_refuses_an_inflated_frozen_norm() {
    let root = clone_tree("snorm");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
    let mut cell = read_cell(&root, &spec);
    let s = *cell.oracle.bound_inputs.get("s_norm").expect("s_norm");
    cell.oracle.bound_inputs.insert("s_norm".into(), s * 1e6);
    write_back(&root, &spec, &cell);
    match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
        Verdict::GoldenUntrusted { reason, .. } => {
            assert!(reason.contains("INFLATED"), "{reason}");
            assert!(reason.contains("weakens the test"), "{reason}");
        }
        other => panic!("an inflated norm must be GOLDEN UNTRUSTED, got {}:\n{other}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// A changed QUESTION must report FIXTURE STALE and NAME the field — never a wrong answer.  For a
/// kernel cell the "question" includes the oracle METHOD and the BOUND as well as the inputs, because
/// changing what was computed, or what is being asserted, changes what is being asked.
#[test]
fn kernel_fails_as_fixture_stale_when_the_question_changes() {
    // (a) a changed probe input.
    {
        let root = clone_tree("stale-t");
        let (mut idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = idx.cells.iter_mut().find(|c| c.id == "kernel/expm-lg08-t0.3").expect("cell");
        let p = spec.probe.as_mut().expect("probe");
        p.params["t"] = serde_json::json!(0.7);
        let spec = spec.clone();
        match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
            Verdict::FixtureStale { fields, .. } => assert!(
                fields.iter().any(|f| f.starts_with("t: golden asks 0.3, harness supplies 0.7")),
                "the stale report must NAME the field that moved: {fields:?}"
            ),
            other => panic!("a changed input must be FIXTURE STALE, got {}:\n{other}", other.class()),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
    // (b) a changed BOUND — the same inputs, a different assertion.  ★ This is the escape hatch for a
    // genuinely wrong bound, and it is deliberately NOT silent: widening a bound is a question change,
    // so it reports STALE and forces a re-mint with the new derivation on the record.
    {
        let root = clone_tree("stale-bound");
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
        let mut cell = read_cell(&root, &spec);
        cell.oracle.bound = Bound::Derived { formula: "gamma-bisection".into() };
        write_back(&root, &spec, &cell);
        match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
            Verdict::FixtureStale { fields, .. } => assert!(
                fields.iter().any(|f| f.contains("the BOUND changed")),
                "a changed bound must be reported as a question change: {fields:?}"
            ),
            other => panic!("a changed bound must be FIXTURE STALE, got {}:\n{other}", other.class()),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// ★ The verdict that makes this tier worth having: a value that is WRONG against the independent
/// reference must report ENGINE INACCURATE — distinct from ENGINE CHANGED, because the correct
/// responses are opposite (that one may be regenerated with a reason; this one must never be).
///
/// The engine cannot be perturbed from a test, so the FROZEN side is moved instead — consistently in
/// both representations, and in a way that PRESERVES the declared invariant, so that every earlier
/// gate passes and the only thing left to catch it is the bounded comparison.
#[test]
fn kernel_reports_engine_inaccurate_when_the_answer_is_outside_the_bound() {
    let root = clone_tree("inaccurate");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    // `gamma-rates-k4-a1` declares `mean-1`, so moving two entries by equal and opposite amounts keeps
    // the invariant satisfied while putting the reference far outside the bound.
    let spec = spec_in(&idx, "kernel/gamma-rates-k4-a1").clone();
    let mut cell = read_cell(&root, &spec);
    let t = cell.oracle.truth();
    let delta = 1e-9;
    for (i, sign) in [(0usize, 1.0f64), (1usize, -1.0f64)] {
        let v = t[i] + sign * delta;
        cell.oracle.values_dec[i] = format!("{v:.24e}");
        cell.oracle.values_hex[i] = format!("{:016x}", v.to_bits());
        cell.oracle.round_residual_ulp[i] = 0.0;
    }
    write_back(&root, &spec, &cell);
    match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
        Verdict::EngineInaccurate { label, fraction_of_bound, detail, .. } => {
            assert!(label.starts_with("r["), "{label}");
            assert!(fraction_of_bound > 1.0, "{fraction_of_bound}");
            // The report must carry everything needed to judge it without re-running anything.
            assert!(detail.contains("engine"), "{detail}");
            assert!(detail.contains("allowed"), "{detail}");
            assert!(detail.contains("none excluded"), "the report must state that no entry was excluded: {detail}");
            assert!(detail.contains("derivation:"), "{detail}");
        }
        other => panic!("a value outside the bound must be ENGINE INACCURATE, got {}:\n{other}", other.class()),
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// ★ The bidirectional half of the known-defect mechanism: a DECLARED defect that now PASSES is a
/// hard failure, because the declaration has become the lie.  This is what stops "red by design" from
/// rotting into a permanent exception — the thing a silently-red fixture always becomes.
#[test]
fn kernel_fails_when_a_declared_known_defect_is_actually_fixed() {
    let root = clone_tree("resolved");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
    let mut cell = read_cell(&root, &spec);
    assert!(cell.known_defect.is_none(), "fixture drift: this cell is supposed to be GREEN");
    let label = cell.engine_at_mint.worst_label.clone();
    cell.known_defect = Some(probes::KnownDefect {
        id: "synthetic".into(),
        tracked_as: "a control, not a real item".into(),
        note: "declared on a cell that passes".into(),
        labels: vec![label],
        whole_value: false,
    });
    write_back(&root, &spec, &cell);
    match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
        Verdict::KnownDefectResolved { fraction_of_bound, .. } => {
            assert!(fraction_of_bound <= 1.0, "{fraction_of_bound}");
        }
        other => panic!(
            "a declared defect that now passes must be KNOWN DEFECT RESOLVED, got {}:\n{other}",
            other.class()
        ),
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// ★ A declared defect must never EXCUSE an undeclared entry.  Re-point a SCOPED declaration at a
/// different entry and the real one becomes a hard ENGINE INACCURATE — which is what makes a scoped
/// declaration stronger than "this cell is known to fail".
///
/// ⚠ Unlike its two siblings, this test CANNOT synthesize its subject: it needs a cell with a real
/// over-bound entry to expose once the scope is moved off it, and a green cell has none.  So it is
/// anchored to a LIVE scoped declaration, which makes it the one mechanism test that a defect fix can
/// invalidate — it was previously anchored to `tkf91-joint-log-prod-t0.35` and broke when #193 was
/// fixed (2026-11-20).  The anchor is now the zero-generator cell (the lossy `√π` round-trip), chosen
/// because `expm-ecm61-t0.3` (#191) declares `whole_value` rather than labels and so cannot exercise
/// the SCOPED path at all.  The guard below fails with that explanation rather than a bare `expect`,
/// so whoever fixes the zero-generator defect is told what to do: re-point this anchor at any other
/// cell with a labelled declaration.
#[test]
fn a_declared_known_defect_does_not_excuse_an_undeclared_entry() {
    const ANCHOR: &str = "kernel/expm-zero-generator-is-exactly-identity";
    let root = clone_tree("scope");
    let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
    let spec = spec_in(&idx, ANCHOR).clone();
    let mut cell = read_cell(&root, &spec);
    let k = cell.known_defect.as_mut().unwrap_or_else(|| {
        panic!(
            "{ANCHOR} no longer declares a known defect.  This mechanism test needs a LIVE cell with \
             a LABEL-SCOPED declaration (it re-points the scope and asserts the real entry is still \
             reported); it cannot synthesize one, because a green cell has no over-bound entry to \
             expose.  If this defect was just fixed, re-point ANCHOR at another cell whose \
             `known_defect` uses `labels` (NOT `whole_value`)."
        )
    });
    assert!(!k.labels.is_empty() && !k.whole_value, "{ANCHOR} must be LABEL-scoped: {k:?}");
    // Derive the declared entry from the cell instead of hardcoding it, so a change of scope inside
    // the declaration cannot silently make this test assert the wrong label.
    let declared = cell.engine_at_mint.worst_label.clone();
    assert!(k.labels.contains(&declared), "the cell's worst entry {declared} is not in its own declared scope {:?}", k.labels);
    // A well-conditioned entry: on the zero generator `exp(0·t) = I`, so the [0][0] diagonal is
    // exactly 1 and sits at 0 of the EXACT bound.  If this label were not an entry of the probe's
    // output the loader would refuse with "not an entry of this probe's output", failing loudly.
    let repointed = "P[0][0]".to_string();
    assert_ne!(repointed, declared, "the re-pointed scope must be a DIFFERENT entry");
    k.labels = vec![repointed.clone()];
    write_back(&root, &spec, &cell);
    match probes::verify_kernel_cell(&root, &repo_root(), &spec).0 {
        Verdict::EngineInaccurate { label, detail, .. } => {
            assert_eq!(label, declared, "the UNDECLARED entry must be the one reported");
            assert!(detail.contains("OUTSIDE the declared scope"), "{detail}");
            assert!(detail.contains(&format!("declared scope: {repointed}")), "{detail}");
        }
        other => panic!(
            "an undeclared over-bound entry must be ENGINE INACCURATE even on a known-defect cell, got \
             {}:\n{other}",
            other.class()
        ),
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// A `known_defect` must declare EXACTLY ONE scope — a named entry list or an explicit `whole_value`.
/// An empty scope is an omission rather than a decision, and it would silently cover nothing.
///
/// ★ This test SYNTHESIZES its declaration on a GREEN cell (the
/// `kernel_fails_when_a_declared_known_defect_is_actually_fixed` pattern) rather than borrowing a live
/// one.  It used to read the `tkf91-joint-log-prod-t0.35` declaration, and when #193 was fixed and
/// that declaration correctly deleted, this test died on `.expect("declares a defect")` — a MECHANISM
/// test taken out by the very event it exists to survive.  The scope rules it checks are enforced at
/// LOAD time and are purely about the declaration's shape, so no live defect is needed: a synthetic
/// declaration on a passing cell exercises them identically, and can never be invalidated by a fix.
#[test]
fn kernel_refuses_a_known_defect_with_no_declared_scope() {
    for (name, mutate) in [
        ("no scope at all", (|k: &mut probes::KnownDefect| {
            k.labels.clear();
            k.whole_value = false;
        }) as fn(&mut probes::KnownDefect)),
        ("both scopes", |k: &mut probes::KnownDefect| {
            k.whole_value = true; // `labels` is already the cell's own worst label
        }),
        ("a label that matches nothing", |k: &mut probes::KnownDefect| {
            k.labels = vec!["NO[SUCH][ENTRY]".into()];
            k.whole_value = false;
        }),
    ] {
        let root = clone_tree(&format!("scopegate-{}", name.replace(' ', "-")));
        let (idx, _) = golden::load_index(&root.join("INDEX.json")).expect("load");
        let spec = spec_in(&idx, "kernel/expm-lg08-t0.3").clone();
        let mut cell = read_cell(&root, &spec);
        assert!(cell.known_defect.is_none(), "fixture drift: this cell is supposed to be GREEN");
        cell.known_defect = Some(probes::KnownDefect {
            id: "synthetic".into(),
            tracked_as: "a control, not a real item".into(),
            note: "a declaration whose SCOPE is malformed".into(),
            labels: vec![cell.engine_at_mint.worst_label.clone()],
            whole_value: false,
        });
        mutate(cell.known_defect.as_mut().expect("just set"));
        write_back(&root, &spec, &cell);
        match probes::load_kernel_cell(&root, &repo_root(), &spec) {
            Err(Verdict::GoldenUntrusted { reason, .. }) => assert!(
                reason.contains("EXACTLY ONE scope") || reason.contains("covers nothing"),
                "[{name}] {reason}"
            ),
            Err(other) => panic!("[{name}] expected GOLDEN UNTRUSTED, got {}", other.class()),
            Ok(_) => panic!("[{name}] an unscoped known-defect declaration was ACCEPTED"),
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}

// ───────────────────────────────────────────────────────── the independence claim, structurally

/// ★ This family's independence claim is STRONGER than the `mcmc` family's, and asserted as such: the
/// `mcmc` tier at least spawns a binary, while a kernel cell is verified IN PROCESS with no spawn at
/// all.  So the assertion here is an ABSOLUTE (`zero` spawns) rather than an allow-list — which is
/// also the shape that cannot drift, unlike a needle list.
///
/// ⛔ And the needle list in `golden_mcmc.rs` had to be WIDENED in the same change, or this would be a
/// textbook [[hand-maintained-list-drift-class]] instance: a list covering TypeScript but not the new
/// GENERATION-TIME dependency (python / mpmath).  See
/// `golden_mcmc.rs::the_harness_spawns_only_the_native_binary`.
#[test]
fn the_kernel_harness_spawns_nothing_at_all() {
    // Needles assembled at runtime so this file's own source does not trip the scan (the first version
    // of the sibling scanner failed on itself — a source-text guard must not be stated in the text it
    // guards).
    // ⚠ BOTH halves must be free of the needle they build — `"Command:" + ":new"` tripped the type
    // scan below on its own first half.  The sibling scanner in `golden_mcmc.rs` records failing on
    // itself once; this is the second instance, in a second form, which is why the split is this
    // awkward: a source-text guard must not be stated in the text it guards.
    let spawn = format!("{}{}", "Comma", "nd::new");
    // The type itself, so an aliased import (`use std::process::Command as C; C::new(..)`) is caught
    // too.  ⚠ NOT `std::process`, which legitimately appears for `process::id()` in the scratch-dir
    // name — the thing that must be absent is a CHILD PROCESS, not the module.
    let proc_mod = format!("{}{}", "Comma", "nd");
    let src = std::fs::read_to_string(file!())
        .or_else(|_| std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden_kernel.rs")))
        .expect("read own source");
    let code: Vec<&str> = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
    let body = code.join("\n");
    assert_eq!(
        body.matches(spawn.as_str()).count(),
        0,
        "the kernel family must spawn NOTHING — it parses JSON and calls a lib function.  Zero is an \
         absolute, not an allow-list, so it cannot drift"
    );
    assert_eq!(
        body.matches(proc_mod.as_str()).count(),
        0,
        "the child-process type must not be referenced here at all — a spawn under an alias is still a \
         spawn"
    );
    // And no generation-time ARTEFACT may be compiled in or invoked.  ⚠ The right guards here are
    // these two absolutes plus the zero-spawn one above — NOT a list of library names.  A bare
    // `mpmath` needle was tried and was wrong: this file legitimately asserts that a cell's recorded
    // `derivation.tool` NAMES mpmath, which is a provenance assertion, not a dependency.  The
    // QUOTED-command / QUOTED-path needles (`"python`, `.py"`) live in the cross-file scanner in
    // `golden_mcmc.rs`, which covers this file too.
    for n in [("include_st", "r!"), ("include_byte", "s!")] {
        let needle = format!("{}{}", n.0, n.1);
        assert_eq!(
            body.matches(needle.as_str()).count(),
            0,
            "the VERIFY path must not COMPILE IN a generation-time artefact ({needle}) — mpmath is a \
             generation-time dependency only, exactly like Machine Boss in experiments/oracle/, and the \
             committed artefacts are plain JSON read at runtime"
        );
    }
}

/// The generator is the audit trail: it must exist, be committed, and hash to what every cell records.
/// (The per-cell check is in [`kernel_cells_are_provenanced_and_cross_checked`]; this one asserts the
/// file is there and is the single shared source, so "regenerate and get the same numbers" is possible
/// at all.)
#[test]
fn the_generator_script_is_committed_and_is_the_single_audit_trail() {
    let (idx, root) = load();
    // ★ The path is DERIVED from the cells, not written here as a literal: the independence scanner
    // forbids a verify-path test from naming a generation-time source file, and deriving it also makes
    // the "single shared audit trail" claim an actual set-equality rather than a restated constant.
    let mut paths: Vec<String> = Vec::new();
    let mut shas: Vec<String> = Vec::new();
    let mut seen = 0;
    for spec in kernel_specs(&idx) {
        let cell = probes::load_kernel_cell(&root, &repo_root(), spec).unwrap_or_else(|v| panic!("{v}"));
        paths.push(cell.derivation.generator.clone());
        shas.push(cell.derivation.generator_sha256.clone());
        seen += 1;
    }
    assert!(seen >= 20);
    paths.sort();
    paths.dedup();
    shas.sort();
    shas.dedup();
    assert_eq!(paths.len(), 1, "the tranche must have ONE audit trail, found {paths:?}");
    assert_eq!(shas.len(), 1, "cells disagree on the generator's checksum: {shas:?}");
    let p = repo_root().join(&paths[0]);
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("the generator must be committed at {}: {e}", p.display()));
    let sha = evolmoves::numerics::sha256::sha256_hex(&bytes);
    assert_eq!(shas[0], sha, "the committed generator does not hash to what the cells record");
    let text = String::from_utf8_lossy(&bytes);
    // The generator must not import the implementation it is a reference FOR.
    for banned in ["evolmoves", "from rust", "import rust"] {
        assert!(
            !text.lines().any(|l| l.trim_start().starts_with("import ") && l.contains(banned)),
            "the generator must share NO code with the engine, but it imports {banned:?}"
        );
    }
    eprintln!("generator: {} ({} bytes), sha256 {sha}, referenced by {seen} cells", paths[0], bytes.len());
}
