//! `BuildInfo` — the toolchain provenance of the running binary, as PURE DATA.
//!
//! Populated from the `EVM_*` compile-time env vars that `build.rs` emits, plus the `cfg!` facts only
//! the crate itself can see (`debug_assertions`, the enabled cargo features) and the
//! process-global `ExecMode`.
//!
//! Surfaced by `evolmoves build-info` and embedded verbatim in every golden fixture cell.
//!
//! ⚠ **Excluded from the golden pass/fail comparison on purpose** — see `build.rs`'s module docs for
//! the full argument.  Short version: no sensitivity of the Audit-tier floats to any of these fields
//! has been demonstrated (detgemm fixes the IEEE op order; detm fixes the libm), and comparing them
//! would make a rustc bump turn the tier red, whose natural response is a mass regen — the exact
//! rubber stamp the freeze exists to prevent.  They are DIAGNOSTIC: printed side by side on a byte
//! mismatch, named as *candidate* causes, never as the verdict.

use crate::numerics::exec_mode;

/// Toolchain + profile + float-relevant-dependency provenance.  Plain data, JSON-cloneable, no
/// behaviour — dispatch on the fields, never bury them.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct BuildInfo {
    /// The full `rustc -vV`, newline→`"; "` flattened: semver, commit hash + date, host, LLVM version.
    pub rustc_version: String,
    pub target_triple: String,
    /// Comma-joined sorted `cfg(target_feature)` set actually enabled for this build.
    pub target_features: String,
    /// `true` iff `fma` is in `target_features`.  Called out separately because `detgemm`'s
    /// target-independence guarantee rests on NOT emitting an FMA in the matmul reduction.
    pub fma_enabled: bool,
    /// `RUSTFLAGS` as cargo resolved them (space-joined).  Empty ⇒ the generic baseline for the triple.
    pub rustflags: String,
    pub profile: ProfileInfo,
    /// Enabled cargo features of THIS crate, sorted.
    pub cargo_features: Vec<String>,
    /// The process-global execution mode at the moment of capture.  MUST be `"Audit"` for a golden:
    /// the binary's DEFAULT is `Throughput`, whose reassociated/SIMD kernels are deliberately not
    /// cross-tier bit-identical, so `--reproducible` is mandatory when minting or verifying.
    pub exec_mode: String,
    /// `name@version` (plus `[features]` where they matter) for the four deps that can move a float.
    pub float_deps: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Debug)]
pub struct ProfileInfo {
    pub name: String,
    pub opt_level: String,
    /// From Cargo.toml `[profile.release]`; not exposed to a build script, so declared here and
    /// drift-guarded by `profile_block_matches_manifest` below.
    pub lto: String,
    pub codegen_units: String,
    /// ★ Load-bearing, not cosmetic: Batch C ⑨ converted two release-only `debug_assert!`s to
    /// `assert!` precisely because the debug and release builds were not equivalent.  (`overflow_checks`
    /// is NOT recorded: `cfg(overflow_checks)` is still unstable on 1.96, and in the absence of an
    /// explicit `[profile.release] overflow-checks` it tracks `debug_assertions`.)
    pub debug_assertions: bool,
    pub panic: String,
}

impl BuildInfo {
    /// Capture the running binary's provenance.
    pub fn current() -> BuildInfo {
        let features = env!("EVM_TARGET_FEATURES").to_string();
        let fma = features.split(',').any(|f| f == "fma");
        let mut cargo_features: Vec<String> = Vec::new();
        if cfg!(feature = "cli") {
            cargo_features.push("cli".into());
        }
        if cfg!(feature = "gpu") {
            cargo_features.push("gpu".into());
        }
        if cfg!(feature = "wasm") {
            cargo_features.push("wasm".into());
        }
        cargo_features.sort();
        BuildInfo {
            rustc_version: env!("EVM_RUSTC_VERSION").to_string(),
            target_triple: env!("EVM_TARGET_TRIPLE").to_string(),
            target_features: features,
            fma_enabled: fma,
            rustflags: env!("EVM_RUSTFLAGS").to_string(),
            profile: ProfileInfo {
                name: env!("EVM_PROFILE").to_string(),
                opt_level: env!("EVM_OPT_LEVEL").to_string(),
                lto: "true".into(),
                codegen_units: "1".into(),
                debug_assertions: cfg!(debug_assertions),
                // `[profile.release]` declares no `panic`, so the default applies.
                panic: "unwind".into(),
            },
            cargo_features,
            exec_mode: format!("{:?}", exec_mode::mode()),
            float_deps: env!("EVM_FLOAT_DEPS")
                .split(' ')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
        }
    }

    /// The field names that differ between two provenance blocks, for the DIAGNOSTIC message on a
    /// byte mismatch.  (Never a verdict — see the module docs.)
    pub fn differing_fields(&self, other: &BuildInfo) -> Vec<&'static str> {
        let mut d = Vec::new();
        if self.rustc_version != other.rustc_version {
            d.push("rustc_version");
        }
        if self.target_triple != other.target_triple {
            d.push("target_triple");
        }
        if self.target_features != other.target_features {
            d.push("target_features");
        }
        if self.fma_enabled != other.fma_enabled {
            d.push("fma_enabled");
        }
        if self.rustflags != other.rustflags {
            d.push("rustflags");
        }
        if self.profile != other.profile {
            d.push("profile");
        }
        if self.cargo_features != other.cargo_features {
            d.push("cargo_features");
        }
        if self.exec_mode != other.exec_mode {
            d.push("exec_mode");
        }
        if self.float_deps != other.float_deps {
            d.push("float_deps");
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three `ProfileInfo` fields cargo does NOT expose to a build script are declared as literals
    /// above, so they can drift from `[profile.release]`.  Read the manifest and pin them.
    #[test]
    fn profile_block_matches_manifest() {
        let toml = include_str!("../../Cargo.toml");
        let rel = toml
            .split("[profile.release]")
            .nth(1)
            .expect("Cargo.toml must declare [profile.release]");
        let block = rel.split("\n[").next().unwrap();
        let p = BuildInfo::current().profile;
        assert!(
            block.contains(&format!("lto       = {}", p.lto)) || block.contains(&format!("lto = {}", p.lto)),
            "ProfileInfo.lto = {:?} but [profile.release] says:\n{block}",
            p.lto
        );
        assert!(
            block.contains(&format!("codegen-units = {}", p.codegen_units)),
            "ProfileInfo.codegen_units = {:?} but [profile.release] says:\n{block}",
            p.codegen_units
        );
        assert!(
            !block.contains("panic"),
            "[profile.release] now declares `panic`; ProfileInfo.panic is hardcoded to \"unwind\" and must \
             be updated to match:\n{block}"
        );
    }

    /// `build.rs` must have actually run and populated the vars — an empty/unknown block would make
    /// every golden's provenance useless while still "passing".
    #[test]
    fn build_info_is_populated() {
        let b = BuildInfo::current();
        assert!(b.rustc_version.contains("rustc "), "rustc_version = {:?}", b.rustc_version);
        assert!(b.rustc_version.contains("LLVM version"), "rustc_version = {:?}", b.rustc_version);
        assert_ne!(b.target_triple, "unknown");
        // The four float-relevant deps must all resolve to a real version, never the `?` fallback.
        assert_eq!(b.float_deps.len(), 4, "float_deps = {:?}", b.float_deps);
        for d in &b.float_deps {
            assert!(!d.ends_with('?'), "unresolved float dep version: {d}");
        }
        assert!(
            b.float_deps.iter().any(|d| d.starts_with("serde_json@") && d.contains("float_roundtrip")),
            "serde_json's float_roundtrip feature must be recorded (it is load-bearing for bit-identity): {:?}",
            b.float_deps
        );
    }
}
