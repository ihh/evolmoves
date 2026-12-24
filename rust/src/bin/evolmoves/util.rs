//! Shared helpers: `die`, version / git-sha / timestamp, Stockholm record helpers.
//!
//! Split out of the former monolithic native `main.rs` (pure code motion).

#[allow(unused_imports)]
use crate::*;

pub(crate) fn die(msg: String) -> ! {
    eprintln!("evolmoves: {msg}");
    exit(1);
}

/// Port of the TS CLI's "this flag IMPLIES `--time-tree`" auto-implies (`ts/cli/evolmoves.ts`: the
/// `activeTreePrior` branch ~:888, `--strict-clock` ~:894, `--calibrate`/`--constraint` ~:940).
///
/// The ABSTRACTION, not the cases: ONE ordered table of `(flag is set, stderr note)` rules, applied in
/// TS's order, each flipping Mode-2 ON (never erroring) and announcing it the FIRST time it fires — so
/// exactly like TS, a later rule stays silent once an earlier one already turned the flag on.  An EMPTY
/// note means "imply silently".
///
/// This is what makes a Mode-2-only flag passed WITHOUT `--time-tree` RUN a dated chain (as TS does)
/// instead of being silently ignored (the native `--calibrate` wrong-result bug) or refused (the native
/// `--strict-clock` / `--constraint` port gaps).  TS gates the notes on `!opts.quiet`; `quiet` here is
/// the ported `mcmc -q/--quiet`, so the notes can now be silenced exactly as in TS.
pub(crate) fn apply_time_tree_implies(time_tree: bool, quiet: bool, rules: &[(bool, &str)]) -> bool {
    let mut tt = time_tree;
    for (is_set, note) in rules {
        if *is_set && !tt {
            tt = true;
            if !note.is_empty() && !quiet {
                eprintln!("{note}");
            }
        }
    }
    tt
}

/// Port of `readEvolmovesVersion`: the npm package.json `version` (relative to the crate), else "0.0.0".
pub(crate) fn read_evolmoves_version() -> String {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../package.json");
    if let Ok(text) = fs::read_to_string(path) {
        if let Ok(serde_json::Value::Object(m)) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(serde_json::Value::String(v)) = m.get("version") {
                return v.clone();
            }
        }
    }
    "0.0.0".to_string()
}

/// Port of `readGitSha`: `git rev-parse HEAD` in the cwd, validated 40-hex, else None.
pub(crate) fn read_git_sha() -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        Some(sha)
    } else {
        None
    }
}

/// An ISO-8601 UTC timestamp `YYYY-MM-DDTHH:MM:SS.sssZ` (the shape of JS `new Date().toISOString()`),
/// from the system clock via the civil-from-days algorithm (no chrono dependency).  Non-reproducible by
/// nature (wall clock) — NORMALIZED in the import-manifest byte gate, like gitSha/version.
pub(crate) fn iso_timestamp() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (h, mi, s) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    // Howard Hinnant's civil_from_days (days since 1970-01-01).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{millis:03}Z")
}

/// Split a multi-record Stockholm trace into record bodies — port of the TS
/// `traceText.split(/^\/\/\s*$/m).map(trim).filter(nonEmpty)` (ts/cli/evolmoves.ts posterior-predictive).
/// A `//`-only line (after a leading `//`, all remaining chars whitespace) terminates a record.
pub(crate) fn split_stockholm_records(text: &str) -> Vec<String> {
    let mut records: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in text.lines() {
        let is_sep = line.starts_with("//") && line[2..].chars().all(|c| c.is_whitespace());
        if is_sep {
            let t = cur.trim();
            if !t.is_empty() {
                records.push(t.to_string());
            }
            cur.clear();
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        records.push(t.to_string());
    }
    records
}

/// Extract the `#=GF NH <newick>` tree from one Stockholm record — mirrors TS `parseStockholm`'s
/// `#=GF\s+NH` scan: the first such line, prefix stripped, trailing `;` ensured.
pub(crate) fn extract_nh_newick(record: &str) -> Option<String> {
    for line in record.lines() {
        let l = line.trim_start();
        if let Some(rest) = l.strip_prefix("#=GF") {
            let rest = rest.trim_start();
            if let Some(nh) = rest.strip_prefix("NH") {
                // require whitespace (or nothing) after NH, matching `^#=GF\s+NH\s+`
                let nwk = nh.trim();
                let nwk = nwk.trim_end_matches(';');
                return Some(format!("{nwk};"));
            }
        }
    }
    None
}

/// ★★ **Resolve a taxon NAME to its LEAF node, refusing an internal node BY NAME.**
///
/// ⛔ **MEASURED 2026-11-29: six call sites said `"taxon {name} is not a leaf of the input tree"` while
/// testing `node_names.iter().position(|n| n == name)` — which is `is not a NODE`.** An internal node's
/// name therefore RESOLVED, and the row was accepted and then silently dropped downstream. Pattern 8:
/// the message asserted a fact (leaf-ness) the predicate never tested.
///
/// ✔ Measured cross-tier on `test.stk` (internal nodes `x`, `y`, `z`):
/// * `--dates` naming `x` ⇒ **native exit 0**, output BYTE-IDENTICAL to the run without that row (so the
///   date was dropped, not used); the reference REFUSES, `Annotation 'sampling.date' references x which
///   is not a leaf in the tree.` ⇒ a mistyped tip name that happens to collide with an internal label
///   silently loses that tip's date — and tip dates are what calibrate the clock.
/// * `--masco-deme-data` naming `x` ⇒ same shape, exit 0 vs the reference's refusal.
/// * An UNKNOWN name already refused on both tiers, which is why this went unnoticed: the common typo
///   is caught, and only the one that collides with a real internal label is not.
///
/// ⚠ **Leaf ⟺ degree 1**, this repo's standing rule — root-independent, so it does not matter which node
/// the tree is rooted at. Computed from `history.edges` directly rather than by building a `Tree`,
/// because that is the structure the parser has already produced here.
///
/// ⚠ **`ctx` must name the FLAG**, not the function: an exit code cannot say which guard fired, so the
/// refusal has to identify the sidecar the user must edit.
///
/// ⛔ **This restriction MIRRORS the reference and is not a narrowing** — `validateLeafAnnotations`
/// (`ts/leaf-annotations.ts`) checks membership of `leafNodes`. If FBD sampled ancestors are ever
/// un-refused (a sampled ancestor is a legitimately DATED degree-2 observed-internal node, which this
/// predicate would reject), BOTH tiers need revisiting together — the restriction is not ours to relax
/// unilaterally.
pub(crate) fn leaf_node_by_name(parsed: &ParsedTreeMsa, name: &str, ctx: &str) -> usize {
    let Some(node) = parsed.node_names.iter().position(|n| n == name) else {
        die(format!("{ctx}: taxon {name:?} is not in the input tree"))
    };
    let n = node as evolmoves::tree::Node;
    let degree = parsed.history.edges.iter().filter(|e| e[0] == n || e[1] == n).count();
    if degree != 1 {
        die(format!(
            "{ctx}: taxon {name:?} is an INTERNAL node of the input tree (degree {degree}), not a leaf. \
             Per-leaf sidecars may only name leaves; the reference refuses this too. \
             ⚠ Supplying a different starting tree cannot help — rename the row to a leaf, or remove it."
        ))
    }
    node
}

/// Split one `--leaf-annotations` argument into `(feature, file)`, or `None` when it has no `=`.
///
/// ⚠ Port of `ts/cli/evolmoves.ts`'s split, and the details are load-bearing: it is the **FIRST**
/// `=` (`indexOf`, so a file path containing `=` keeps its tail), and **BOTH halves are TRIMMED**.
/// ✔ MEASURED on the reference: an EMPTY feature name (`=file.tsv`) is accepted and runs — the
/// feature vocabulary is NOT validated, because `LEAF_ANNOTATION_SPECS` is an empty stub
/// ("populated by future plugins") and the CLI SELF-REGISTERS whatever name it is handed.  So a
/// port that policed the feature name against a list would refuse input the reference accepts.
///
/// ⛔⛔ THE TWO CALL SITES DISAGREE ON PURPOSE AND MUST NOT BE UNIFIED.  The reference writes the
/// manifest BEFORE it parses the sidecars, and its two loops over this same argument differ:
/// the manifest-side one is `if (eq < 0) continue` (SKIP) and the loader-side one is `exit(1)`
/// (DIE).  ✔ MEASURED: `--leaf-annotations noequalssign --manifest m.json` WRITES m.json — with
/// the raw entry in `options.leafAnnotations` and `leafAnnotationAbsPaths` OMITTED — and THEN
/// exits 1.  Collapsing the two behaviours into one parser loses either the manifest or the
/// refusal.  Hence `Option`, with each caller choosing.
pub(crate) fn split_leaf_annotation_entry(entry: &str) -> Option<(&str, &str)> {
    let eq = entry.find('=')?;
    Some((entry[..eq].trim(), entry[eq + 1..].trim()))
}
