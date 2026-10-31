//! Build script — captures the TOOLCHAIN PROVENANCE of this build as `EVM_*` compile-time env vars.
//!
//! Consumed by `crate::cli::build_info::BuildInfo::current()`, surfaced by `evolmoves build-info`, and
//! written verbatim into every golden fixture cell (`crate::cli::golden`).
//!
//! ## What this is FOR — and what it is deliberately NOT
//! A frozen f64 is only interpretable against the toolchain that produced it, so we record the
//! toolchain.  But **no sensitivity of this engine's Audit-tier floats to any of these fields has been
//! demonstrated**, and the engine's design argues against it: `numerics::detgemm` does the
//! reversible-exp matmul with fixed-order `f64x4` lanes (no `reduce_add`, no `mul_add`/FMA) and the
//! transcendentals route through `numerics::detm` → the `libm` crate (fdlibm) rather than platform
//! libm, both specifically so the IEEE op sequence is target-independent.
//!
//! So the provenance block is **diagnostic context, EXCLUDED from the golden pass/fail comparison**.
//! Including it would turn the whole tier red on every rustc bump and make the standard response a mass
//! regeneration — i.e. the rubber stamp the golden design exists to prevent.  On a byte mismatch the
//! harness prints the golden-vs-current blocks and names the differing fields as *candidate* causes,
//! with that caveat stated in the message.
//!
//! `libm` is the one genuinely plausible axis (it owns every transcendental the engine evaluates), so
//! its version is recorded with the other three float-relevant deps.

use std::path::Path;

fn main() {
    // Re-run when the manifest or the resolved dependency graph changes (the two inputs below), but
    // NOT on every source edit — nothing here depends on the sources.
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=Cargo.lock");

    // ---- rustc -vV: semver + commit hash/date + host triple + LLVM version ----
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let vv = std::process::Command::new(&rustc)
        .arg("-vV")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    // Flatten to one line (env vars cannot carry newlines portably); `; ` is unambiguous here because
    // `rustc -vV` emits `key: value` lines and no value contains a semicolon.
    let vv_flat = vv
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("; ");
    emit("EVM_RUSTC_VERSION", if vv_flat.is_empty() { "unknown" } else { &vv_flat });

    // ---- target + enabled target features (fma called out by BuildInfo; see build_info.rs) ----
    emit("EVM_TARGET_TRIPLE", &std::env::var("TARGET").unwrap_or_else(|_| "unknown".into()));
    let mut feats: Vec<String> = std::env::var("CARGO_CFG_TARGET_FEATURE")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    feats.sort(); // canonical order — the field is compared textually when diagnosing
    emit("EVM_TARGET_FEATURES", &feats.join(","));

    // ---- RUSTFLAGS as cargo actually resolved them (`.cargo/config.toml` + env) ----
    // `CARGO_ENCODED_RUSTFLAGS` is \x1f-separated; render it space-separated.  Empty ⇒ the generic
    // baseline for the triple (no `target-cpu`), which is what this repo builds with today.
    let rf = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    emit("EVM_RUSTFLAGS", &rf.split('\u{1f}').filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" "));

    // ---- profile knobs cargo exposes to a build script ----
    emit("EVM_OPT_LEVEL", &std::env::var("OPT_LEVEL").unwrap_or_else(|_| "unknown".into()));
    emit("EVM_PROFILE", &std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into()));

    // ---- float-relevant dependency versions, read from the COMMITTED lockfile ----
    // Only these four can move a float: `libm` (every transcendental, via detm), `wide` (detgemm's
    // f64x4 lanes), `nalgebra` (the eigensolve), `serde_json` (f64 PARSING — `float_roundtrip` is
    // load-bearing for bit-identity; the default parser is up to 1 ULP lossy).
    let lock = std::fs::read_to_string(Path::new("Cargo.lock")).unwrap_or_default();
    let want = ["libm", "wide", "nalgebra", "serde_json"];
    let mut deps: Vec<String> = Vec::new();
    for name in want {
        match lock_version(&lock, name) {
            Some(v) => deps.push(format!("{name}@{v}")),
            // `?` rather than a guess: a missing version is reported, never fabricated.
            None => deps.push(format!("{name}@?")),
        }
    }
    // serde_json's ENABLED FEATURES matter as much as its version, and the lockfile does not record
    // them — read the declared set out of the manifest text.  A parse failure yields `?`.
    if let Some(f) = manifest_features("serde_json") {
        if let Some(sj) = deps.iter_mut().find(|d| d.starts_with("serde_json@")) {
            sj.push_str(&format!("[{f}]"));
        }
    }
    emit("EVM_FLOAT_DEPS", &deps.join(" "));
}

fn emit(key: &str, val: &str) {
    println!("cargo:rustc-env={key}={val}");
}

/// `version = "x.y.z"` of the `[[package]] name = "<name>"` stanza in a Cargo.lock.
fn lock_version(lock: &str, name: &str) -> Option<String> {
    let needle = format!("name = \"{name}\"");
    let at = lock.find(&needle)?;
    let rest = &lock[at + needle.len()..];
    let vat = rest.find("version = \"")?;
    let tail = &rest[vat + "version = \"".len()..];
    let end = tail.find('"')?;
    Some(tail[..end].to_string())
}

/// The `features = [...]` list declared for a dependency in THIS package's Cargo.toml, comma-joined.
fn manifest_features(dep: &str) -> Option<String> {
    let toml = std::fs::read_to_string(Path::new("Cargo.toml")).ok()?;
    // The dependency is declared on a single line: `serde_json   = { version = "...", features = [...] }`.
    let line = toml
        .lines()
        .find(|l| l.trim_start().starts_with(dep) && l.contains("features"))?;
    let at = line.find("features")?;
    let open = line[at..].find('[')? + at;
    let close = line[open..].find(']')? + open;
    let inner = &line[open + 1..close];
    let feats: Vec<&str> = inner
        .split(',')
        .map(|s| s.trim().trim_matches('"'))
        .filter(|s| !s.is_empty())
        .collect();
    if feats.is_empty() { None } else { Some(feats.join(",")) }
}
