//! ★★ **A per-leaf sidecar may not name an INTERNAL node — and the refusal must say which flag.**
//!
//! # The defect this pins
//!
//! ⛔ **MEASURED 2026-11-29: six call sites printed `"taxon {name} is not a leaf of the input tree"`
//! while testing `node_names.iter().position(|n| n == name)` — which is `is not a NODE`.** An internal
//! node's name therefore RESOLVED, the row was accepted, and it was silently dropped downstream.
//! Pattern 8 in its purest form: the message asserted a property (leaf-ness) the predicate never tested.
//!
//! ✔ Cross-tier, on a tree whose internal nodes are named `x`/`y`/`z`:
//!
//! | flag | native BEFORE | reference |
//! |---|---|---|
//! | `--dates` naming `x` | **exit 0**, output byte-identical to the run without that row | refuses: `Annotation 'sampling.date' references x which is not a leaf in the tree.` |
//! | `--masco-deme-data` naming `x` | **exit 0**, same shape | refuses, same validator |
//! | `--date-uncertainty x:…` | exit 1 — but for the WRONG reason (`has no --dates entry`) | refuses: `node 'x' is not a leaf.` |
//! | `--constraint a,x` | exit 1 — but blaming monophyly, prescribing *"supply a conforming starting tree"* | refuses: `monophyly: taxon 'x' is not a leaf` |
//!
//! ★ The last two are why an exit code is not a gate. Both tiers refused, so a `status != 0` check was
//! green — while the native sent the user to do **impossible work**: no starting tree makes an internal
//! node a leaf. And `--date-uncertainty` refused only INCIDENTALLY; had the user also listed `x` in
//! `--dates` (which the native accepted!), it would have gone through.
//!
//! ⛔ An UNKNOWN name already refused on both tiers. That is exactly why this survived: the ordinary
//! typo is caught, and only the one that collides with a real internal label is not.
//!
//! # ⚠ Why the fixture is inline
//!
//! Every assertion here needs a tree with NAMED internal nodes. Reading one from
//! `ts/__tests__/__data__/` would make this tier depend on a directory that MOVES to the attic with the
//! TypeScript (D-M / W10-6), and a fixture separated from its test cannot be re-run later. Inline also
//! makes the load-bearing property — that `x` really is an internal node — visible at the assertion
//! rather than inherited from a file someone may re-wrap.

use std::path::PathBuf;
use std::process::Command;

/// `x`, `y`, `z` are INTERNAL; `a`, `b`, `c`, `d` are the leaves.
const STOCKHOLM: &str = "\
# STOCKHOLM 1.0
#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;
a acgt
b acgt
c acgt
d acgt
//
";

const LEAVES_ONLY_DATES: &str = "a\t2020.0\nb\t2021.0\nc\t2022.0\nd\t2023.0\n";
/// The same map plus one row naming the INTERNAL node `x`.
const DATES_WITH_INTERNAL: &str = "a\t2020.0\nb\t2021.0\nc\t2022.0\nd\t2023.0\nx\t2019.0\n";
const DEMES_LEAVES_ONLY: &str = "a\tY\nb\tX\nc\tX\nd\tY\n";
const DEMES_WITH_INTERNAL: &str = "a\tY\nb\tX\nc\tX\nd\tY\nx\tX\n";

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join("evolmoves-leaf-sidecar-validation");
    std::fs::create_dir_all(&d).expect("mkdir");
    d
}

fn write(name: &str, body: &str) -> PathBuf {
    let p = dir().join(name);
    std::fs::write(&p, body).expect("write fixture");
    p
}

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_evolmoves")).args(args).output().expect("spawn");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The fixture's tree really does name an internal node `x`, and `a` really is a leaf. Without this the
/// whole file could pass against a tree where `x` does not exist — the refusals would still fire, for
/// the WRONG reason (unknown name), and the internal-node case would go untested.
#[test]
fn the_fixture_has_a_named_internal_node_and_named_leaves() {
    assert!(STOCKHOLM.contains(")x:"), "`x` must close a clade, i.e. be INTERNAL");
    assert!(STOCKHOLM.contains(")y:"), "`y` must close a clade");
    assert!(STOCKHOLM.contains("(a:"), "`a` must be a leaf");
    // ⚠ And the bad sidecars must differ from the good ones ONLY by the internal-node row — otherwise a
    //    refusal could be caused by something else entirely.
    assert_eq!(
        DATES_WITH_INTERNAL.replace("x\t2019.0\n", ""),
        LEAVES_ONLY_DATES,
        "the two date sidecars must differ by exactly the internal-node row"
    );
    assert_eq!(
        DEMES_WITH_INTERNAL.replace("x\tX\n", ""),
        DEMES_LEAVES_ONLY,
        "the two deme sidecars must differ by exactly the internal-node row"
    );
}

#[test]
fn a_sidecar_naming_an_internal_node_is_refused_naming_the_flag() {
    let sto = write("in.sto", STOCKHOLM);
    let out = dir().join("o.sto");
    let (s, o) = (sto.to_str().unwrap(), out.to_str().unwrap());

    let bad_dates = write("d-bad.tsv", DATES_WITH_INTERNAL);
    let bad_demes = write("m-bad.tsv", DEMES_WITH_INTERNAL);
    for (label, extra) in [
        ("--dates", vec!["--time-tree".to_string(), "--dates".to_string(), bad_dates.to_str().unwrap().to_string()]),
        ("--masco-deme-data", vec!["--masco".to_string(), "--masco-deme-data".to_string(), bad_demes.to_str().unwrap().to_string()]),
    ] {
        let mut args: Vec<String> =
            ["mcmc", "-i", s, "-o", o, "-n", "3", "--seed", "1", "--reproducible"]
                .iter()
                .map(|x| x.to_string())
                .collect();
        args.extend(extra);
        let refs: Vec<&str> = args.iter().map(|x| x.as_str()).collect();
        let (code, err) = run(&refs);

        assert_eq!(code, 1, "{label}: must refuse (exit 1), not run. stderr:\n{err}");
        // ⛔ Pin the MESSAGE, never the code: both the old and new builds exit non-zero for SOME of
        //    these inputs, and an exit code cannot say which guard fired. The word that distinguishes
        //    the repaired guard from every incidental refusal is INTERNAL.
        assert!(
            err.contains("INTERNAL node"),
            "{label}: the refusal must identify the row as an INTERNAL node — the whole defect was a \
             message claiming leaf-ness that the predicate never tested. stderr:\n{err}"
        );
        assert!(
            err.contains(label),
            "{label}: the refusal must name the flag whose sidecar is wrong, or the user cannot tell \
             which file to edit. stderr:\n{err}"
        );
        assert!(
            err.contains("\"x\""),
            "{label}: the refusal must name the offending taxon. stderr:\n{err}"
        );
    }
}

/// ⛔ **NON-VACUITY.** A binary that refused every sidecar would pass the test above. The clean
/// leaves-only sidecars must still RUN — that is the property the repair had to preserve, and the one a
/// careless `degree != 1` check (applied to, say, a degree-2 root) would break.
#[test]
fn the_clean_leaves_only_sidecars_still_run() {
    let sto = write("in2.sto", STOCKHOLM);
    let out = dir().join("o2.sto");
    let (s, o) = (sto.to_str().unwrap(), out.to_str().unwrap());

    let d = write("d-ok.tsv", LEAVES_ONLY_DATES);
    let (c1, e1) = run(&["mcmc", "-i", s, "-o", o, "-n", "3", "--seed", "1", "--reproducible",
                         "--time-tree", "--dates", d.to_str().unwrap()]);
    assert_eq!(c1, 0, "a leaves-only --dates sidecar must still run. stderr:\n{e1}");

    let m = write("m-ok.tsv", DEMES_LEAVES_ONLY);
    let (c2, e2) = run(&["mcmc", "-i", s, "-o", o, "-n", "3", "--seed", "1", "--reproducible",
                         "--masco", "--masco-deme-data", m.to_str().unwrap()]);
    assert_eq!(c2, 0, "a leaves-only --masco-deme-data sidecar must still run. stderr:\n{e2}");
}

/// ★ The two failure modes must stay DISTINGUISHABLE. The reference raises them from different
/// functions (`loadLeafAnnotationsTSV` vs `validateLeafAnnotations`), and collapsing them would make the
/// repaired guard unprovable: "it refused" would no longer tell you WHICH condition fired.
#[test]
fn an_unknown_name_refuses_with_a_different_message_than_an_internal_one() {
    let sto = write("in3.sto", STOCKHOLM);
    let out = dir().join("o3.sto");
    let (s, o) = (sto.to_str().unwrap(), out.to_str().unwrap());

    let unknown = write("d-unk.tsv", "a\t2020.0\nb\t2021.0\nc\t2022.0\nd\t2023.0\nNOSUCHTAXON\t2019.0\n");
    let (cu, eu) = run(&["mcmc", "-i", s, "-o", o, "-n", "3", "--seed", "1", "--reproducible",
                         "--time-tree", "--dates", unknown.to_str().unwrap()]);
    assert_eq!(cu, 1, "an unknown taxon must still refuse. stderr:\n{eu}");
    assert!(
        eu.contains("is not in the input tree"),
        "an unknown name must say it is ABSENT, not that it is internal. stderr:\n{eu}"
    );
    assert!(
        !eu.contains("INTERNAL node"),
        "an unknown name must NOT be reported as internal — that is the message the other branch owns, \
         and the two must remain separable. stderr:\n{eu}"
    );
}
