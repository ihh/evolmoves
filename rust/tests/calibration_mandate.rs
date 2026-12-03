//! ★ **W12-104 — the RATE–TIME CALIBRATION MANDATE (`ts/__tests__/timetree-runner-validation.test.ts`).**
//!
//! THE SUBJECT: `ts/tree-state.ts:221 validateCalibrationMandate`.  Aligned sequence data constrains
//! only the PRODUCTS `B_n = ρ_n · dur_n`, so a dated chain with no calibration is unidentified along
//! the rate↔time ridge.  `\secref{calibration}` names four admissible sources: (1) tip dates, (2) a
//! node-age (MRCA) prior, (3) a prior on the overall clock rate, (4) an informative tree prior.  The
//! reference THROWS when none is present.
//!
//! ⛔⛔ **PLAN CORRECTION — the row's destination (a mandate CHECK in `commands/mcmc.rs`) would add a
//! refusal for a configuration that CANNOT OCCUR, and a guard whose premise is false is worse than no
//! guard.**  ✔ MEASURED: both clock terms declare `providesTimeCalibration: true` UNCONDITIONALLY
//! (`ts/timetree/clocks.ts:85` strict, `:127` UCLN), every Mode-2 run on BOTH tiers builds a clock
//! term, and the native folds its lognormal into the Mode-2 prior on every path
//! (`engine/timetree/dispatch.rs` — unconditional, not behind an option).  ⇒ **source (3) always
//! holds, so `validateCalibrationMandate` can never throw from either CLI.**
//!
//! ★ **SO THE MANDATE IS DISCHARGED STRUCTURALLY, AND THAT IS WHAT IS PINNED HERE** — not the throw
//! (unreachable) but the two facts the throw's absence rests on: the clock prior is a LIVE term in
//! every dated run, and the one way to degenerate it is REFUSED.
//!
//! ⚠ **The degeneration was REAL until 2026-12-02.**  `--clock-sd 0` made the lognormal improper
//! (`lognormal_log_density` returns `−∞` for σ ≤ 0), so the clock prior was `−∞` at every state, every
//! proposal rejected, and the native ran a COMPLETELY FROZEN chain at exit 0 — source (3) silently
//! absent, which is *exactly* the condition the mandate exists to refuse.  Fixed in `cf2e0ce8`; the
//! cross-tier message pin lives in `ts/__tests__/native-cli-clock-validation.test.ts`, and the cell
//! below is this tier's structural half.
//!
//! ⚠ Each test spawns the BINARY rather than calling a predicate, because the claim is about what the
//! real control flow builds.  A unit test over `mode2_log_prior_onto` would pass with the clock term
//! wired to nothing.

use std::path::{Path, PathBuf};
use std::process::Command;

const STOCKHOLM: &str = "# STOCKHOLM 1.0\n\
#=GF NH ((A:0.15,B:0.2)E:0.1,(C:0.12,D:0.25)F:0.08)G;\n\
A ACGTACGTACGGTA\n\
B ACGTTCGTTACGTA\n\
C ACGAACGTAGCGTA\n\
D ACGTACGAACGGTA\n\
//\n";

/// `name<TAB>age` — a nonzero leaf age is calibration source (1).
const DATES: &str = "A\t0\nB\t0.5\nC\t1.0\nD\t0.25\n";

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!("evm-calmandate-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join("in.sto"), STOCKHOLM).expect("write msa");
        std::fs::write(dir.join("dates.tsv"), DATES).expect("write dates");
        Fixture { dir }
    }
    fn p(&self, f: &str) -> PathBuf {
        self.dir.join(f)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// ⛔ **200 ITERATIONS IS LOAD-BEARING, and the reason is the whole point of the clock cell.**
/// ✔ MEASURED: at **n = 40** two runs differing only in `--clock-sd` are BYTE-IDENTICAL; at n = 200
/// and n = 600 they differ.  The clock lognormal is a function of the RATES alone, so a node-time or
/// alignment move leaves it unchanged and it CANCELS in that move's accept ratio — it can only become
/// observable once a rate-changing term-op (`upDown` / `clockRateSlide`) both fires and flips an
/// accept.  ⇒ a short dated chain is structurally blind to calibration source (3), which is exactly
/// the blindness that let `--clock-sd 0` ship: its own gate ran too few iterations to notice that the
/// chain had stopped moving for the right reason.
const ITERS: &str = "200";

/// Run a dated chain into `tag`'s own trace and return `(exit_code, stderr, trace_text)`.
fn dated_run(fx: &Fixture, tag: &str, extra: &[&str]) -> (i32, String, String) {
    let out = fx.p(&format!("{tag}.sto"));
    let trace = fx.p(&format!("{tag}.tsv"));
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_evolmoves"));
    cmd.args(["--reproducible", "mcmc"])
        .arg("-i")
        .arg(fx.p("in.sto"))
        .args(["--alphabet", "protein", "--time-tree", "-n", ITERS, "-s", "3", "--thinning", "1"])
        .arg("-o")
        .arg(&out)
        .arg("--trace")
        .arg(&trace)
        .args(extra);
    let r = cmd.output().expect("spawn evolmoves");
    let text = std::fs::read_to_string(&trace).unwrap_or_default();
    (r.status.code().unwrap_or(-1), String::from_utf8_lossy(&r.stderr).to_string(), text)
}

/// The `log_likelihood` column (index 1) of every trace row, as raw strings (byte comparison — this
/// is a "did the chain move" question, not a numeric-tolerance one).
fn logl_column(trace: &str) -> Vec<&str> {
    trace.lines().skip(1).filter_map(|l| l.split('\t').nth(1)).collect()
}

fn distinct(v: &[&str]) -> usize {
    let mut s: Vec<&str> = v.to_vec();
    s.sort_unstable();
    s.dedup();
    s.len()
}

/// ⛔ **NON-VACUITY FLOOR for every cell below.**  A dated run must exit 0 and must MOVE: a frozen
/// chain has a constant trace, so two frozen chains compare EQUAL and every "changing X changes the
/// trace" assertion below would be satisfied by a binary that samples nothing.  That is not
/// hypothetical — it is precisely the `--clock-sd 0` defect this file documents.
#[test]
fn a_plain_dated_run_exits_zero_and_actually_moves() {
    let fx = Fixture::new("plain");
    let (code, err, trace) = dated_run(&fx, "a", &[]);
    assert_eq!(code, 0, "a plain dated run failed: {err}");
    let ll = logl_column(&trace);
    assert!(ll.len() >= 200, "trace has only {} rows", ll.len());
    assert!(
        distinct(&ll) > 1,
        "the dated chain is FROZEN ({} rows, 1 distinct logL) — every comparison in this file is vacuous",
        ll.len()
    );
}

/// ★ **SOURCE (3) IS A LIVE TERM, not an inert one.**  Two runs differing ONLY in `--clock-sd` must
/// produce different traces.  ⛔ If the clock lognormal were ever dropped from the Mode-2 prior fold,
/// or folded as a constant, both runs would be byte-identical and the mandate would be silently
/// unsatisfied while every other gate stayed green.
#[test]
fn the_clock_rate_prior_is_live_in_every_dated_run() {
    let fx = Fixture::new("sd");
    let (c1, e1, t1) = dated_run(&fx, "sd_a", &["--clock-sd", "0.3"]);
    let (c2, e2, t2) = dated_run(&fx, "sd_b", &["--clock-sd", "1.5"]);
    assert_eq!(c1, 0, "{e1}");
    assert_eq!(c2, 0, "{e2}");
    assert!(distinct(&logl_column(&t1)) > 1 && distinct(&logl_column(&t2)) > 1, "a comparison arm is frozen");
    assert_ne!(
        logl_column(&t1),
        logl_column(&t2),
        "changing --clock-sd moved NOTHING — calibration source (3) is not reaching the target"
    );
}

/// ★ **THE STRUCTURAL GUARANTEE the discharge rests on**: the one native configuration that makes the
/// clock prior IMPROPER — and so removes source (3) — is refused rather than run.  Before `cf2e0ce8`
/// this exited 0 with a frozen chain.
///
/// ⚠ Asserted on the MESSAGE: an exit code cannot say WHICH guard fired, and a dated run has several.
#[test]
fn the_one_degenerate_clock_prior_is_refused_by_name() {
    let fx = Fixture::new("sd0");
    let (code, err, _) = dated_run(&fx, "sd0", &["--clock-sd", "0"]);
    assert_ne!(code, 0, "--clock-sd 0 ran; the clock prior is improper and source (3) is absent");
    assert!(
        err.contains("logSd must be positive finite"),
        "refused for the wrong reason: {err}"
    );
    // ...and nothing was written: a refusal that still produced a history would be the frozen chain
    // with a warning attached.
    assert!(!Path::new(&fx.p("sd0.sto")).exists(), "a refused run wrote an output history");
}

/// ★ **SOURCE (1) — tip dates — is REACHABLE natively and reaches the chain.**  The reference detects
/// this source STRUCTURALLY (any leaf with a nonzero age in `tree.nodeTimes`), so what is portable is
/// that `--dates` actually produces such ages: a `--dates` run must differ from the undated one.
#[test]
fn source_one_tip_dates_reaches_the_chain() {
    let fx = Fixture::new("dates");
    let (c0, e0, t0) = dated_run(&fx, "undated", &[]);
    let dates = fx.p("dates.tsv");
    let (c1, e1, t1) = dated_run(&fx, "dated", &["--dates", dates.to_str().unwrap()]);
    assert_eq!(c0, 0, "{e0}");
    assert_eq!(c1, 0, "{e1}");
    assert!(distinct(&logl_column(&t1)) > 1, "the dated-tip arm is frozen");
    assert_ne!(
        logl_column(&t0),
        logl_column(&t1),
        "--dates changed nothing — the nonzero leaf ages are not reaching the chain, so calibration \
         source (1) would be undetectable even though the flag parsed"
    );
}

/// ★ **SOURCE (2) — a node-age calibration — is REACHABLE natively and reaches the chain.**
///
/// ⚠ `--calibrate` BINDS monophyly on the named set, so the clade must be one the chain can hold; the
/// two-taxon set `A,B` is a cherry in the fixture's own `#=GF NH` tree.
#[test]
fn source_two_a_node_age_calibration_reaches_the_chain() {
    let fx = Fixture::new("calib");
    let (c0, e0, t0) = dated_run(&fx, "nocal", &[]);
    let (c1, e1, t1) = dated_run(&fx, "cal", &["--calibrate", "A,B:lognormal:0.1,0.5:0"]);
    assert_eq!(c0, 0, "{e0}");
    assert_eq!(c1, 0, "a node-age calibration failed to run: {e1}");
    assert!(distinct(&logl_column(&t1)) > 1, "the calibrated arm is frozen");
    assert_ne!(
        logl_column(&t0),
        logl_column(&t1),
        "--calibrate changed nothing — calibration source (2) is declared but inert"
    );
}

/// ★ **SOURCE (4) — an informative tree prior — is REACHABLE natively and reaches the chain.**  The
/// default dated genealogy prior is the constant-size coalescent, which the reference names as the
/// worked example of source (4); switching to the Yule must move the chain.
#[test]
fn source_four_an_informative_tree_prior_reaches_the_chain() {
    let fx = Fixture::new("treeprior");
    let (c0, e0, t0) = dated_run(&fx, "coal", &[]);
    let (c1, e1, t1) = dated_run(&fx, "yule", &["--yule"]);
    assert_eq!(c0, 0, "{e0}");
    assert_eq!(c1, 0, "{e1}");
    assert!(distinct(&logl_column(&t1)) > 1, "the Yule arm is frozen");
    assert_ne!(
        logl_column(&t0),
        logl_column(&t1),
        "--yule changed nothing — the tree prior is not reaching the target, so calibration source (4) \
         would be absent on every dated run"
    );
}
