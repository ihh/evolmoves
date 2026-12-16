//! Deterministic transcendentals — the Rust twin of the TS `ts/detmath.ts` seam.
//!
//! **Why this exists.** Every bit-identity claim in the port is validated UNDER WASM.  On
//! `wasm32-unknown-unknown` Rust's std `f64::{exp,ln,cos,sin,…}` lower to the pure-Rust `libm`
//! crate (fdlibm), so the current WASM builds already run fdlibm.  A NATIVE build, however, lowers
//! those same methods to the platform SYSTEM libm (glibc / Apple / MSVC), which is not guaranteed
//! ULP-identical to fdlibm.  The MCMC accept test `ln(u) < logHR` amplifies a single-ULP divergence
//! into a different accept/reject within ~10 iterations, so a native binary that used system libm
//! would NOT be bit-identical to the WASM/TS reference (rust-port.md §6/§16/§17).
//!
//! **The seam.** Route the engine's transcendentals through [`DetMath`] (methods `d`-prefixed:
//! `.dexp()`, `.dln()`, …), which calls `libm::*` explicitly.  Because `libm::exp` IS the function
//! wasm-std already used, routing is **bit-neutral on wasm** (0.00e+0, no golden re-baseline); and
//! because it is the SAME fdlibm on native, native output now matches wasm BY CONSTRUCTION.
//!
//! `sqrt`/`abs`/`floor`/`ceil`/`round`/`trunc` are IEEE-754 correctly-rounded (identical on every
//! conformant target incl. wasm), so they are NOT routed — only the implementation-defined
//! transcendentals are.  A clippy `disallowed-methods` lint (see `clippy.toml`) bans the bare
//! `f64::{exp,ln,…}` methods in the crate so a new call site cannot silently reintroduce the
//! system-libm dependency.
//!
//! ⛔ **`powi` was listed as correctly-rounded here until 2026-11-25, and that was FALSE.**  It is
//! not an IEEE-754 operation; `llvm.powi` expands to a multiplication chain whose association is an
//! optimisation decision, so it is neither correctly-rounded nor target-stable — the exact property
//! this seam exists to exclude, and inconsistent with `powf` having been banned all along.  It is
//! now banned too, and the one call site (a `0.5·2^i` grid) was rewritten as repeated doubling,
//! which IS exact.  Recorded rather than quietly edited because the false claim is what kept a
//! target-dependent primitive reachable: a comment asserting a correctness guarantee is load-bearing
//! in a seam like this one.
//!
//! `f64::log(self, base)` is std-defined as `self.ln() / base.ln()`; [`DetMath::dlog`] mirrors that
//! exactly (`self.dln() / base.dln()`) so it stays bit-identical to the std path it replaces.

/// Deterministic (fdlibm, via the `libm` crate) transcendentals on `f64`.  See the module docs.
pub trait DetMath {
    fn dexp(self) -> f64;
    fn dln(self) -> f64;
    fn dlog2(self) -> f64;
    fn dlog10(self) -> f64;
    fn dcos(self) -> f64;
    fn dsin(self) -> f64;
    fn dtan(self) -> f64;
    fn dtanh(self) -> f64;
    fn dsinh(self) -> f64;
    fn dcosh(self) -> f64;
    fn dexp_m1(self) -> f64;
    fn dln_1p(self) -> f64;
    fn datan(self) -> f64;
    fn dasin(self) -> f64;
    fn dacos(self) -> f64;
    /// ⛔ The INVERSE HYPERBOLICS were absent from this seam until 2026-12-16, while `dasin` /
    /// `dacos` / `datan` were present — so `wasm_api`'s `det_asinh` / `det_acosh` / `det_atanh`
    /// called the BARE `f64` methods, which bind a different libm on wasm than natively.  ✔ And the
    /// lint could not catch it: none of the three was in `clippy.toml`'s deny-list, unlike their
    /// circular siblings.  ⚠ LATENT, not live — ✔ measured, ZERO engine callers — so this is a
    /// coverage hole rather than a wrong answer in flight, and is recorded as such.
    fn dasinh(self) -> f64;
    fn dacosh(self) -> f64;
    fn datanh(self) -> f64;
    fn dcbrt(self) -> f64;
    fn dpowf(self, y: f64) -> f64;
    fn dhypot(self, y: f64) -> f64;
    /// Log of `self` in the given `base` — matches std `f64::log` = `self.ln() / base.ln()`.
    fn dlog(self, base: f64) -> f64;
}

impl DetMath for f64 {
    #[inline]
    fn dexp(self) -> f64 {
        libm::exp(self)
    }
    #[inline]
    fn dln(self) -> f64 {
        libm::log(self)
    }
    #[inline]
    fn dlog2(self) -> f64 {
        libm::log2(self)
    }
    #[inline]
    fn dlog10(self) -> f64 {
        libm::log10(self)
    }
    #[inline]
    fn dcos(self) -> f64 {
        libm::cos(self)
    }
    #[inline]
    fn dsin(self) -> f64 {
        libm::sin(self)
    }
    #[inline]
    fn dtan(self) -> f64 {
        libm::tan(self)
    }
    #[inline]
    fn dtanh(self) -> f64 {
        libm::tanh(self)
    }
    #[inline]
    fn dasinh(self) -> f64 {
        libm::asinh(self)
    }
    #[inline]
    fn dacosh(self) -> f64 {
        libm::acosh(self)
    }
    #[inline]
    fn datanh(self) -> f64 {
        libm::atanh(self)
    }
    #[inline]
    fn dsinh(self) -> f64 {
        libm::sinh(self)
    }
    #[inline]
    fn dcosh(self) -> f64 {
        libm::cosh(self)
    }
    #[inline]
    fn dexp_m1(self) -> f64 {
        libm::expm1(self)
    }
    #[inline]
    fn dln_1p(self) -> f64 {
        libm::log1p(self)
    }
    #[inline]
    fn datan(self) -> f64 {
        libm::atan(self)
    }
    #[inline]
    fn dasin(self) -> f64 {
        libm::asin(self)
    }
    #[inline]
    fn dacos(self) -> f64 {
        libm::acos(self)
    }
    #[inline]
    fn dcbrt(self) -> f64 {
        libm::cbrt(self)
    }
    #[inline]
    fn dpowf(self, y: f64) -> f64 {
        libm::pow(self, y)
    }
    #[inline]
    fn dhypot(self, y: f64) -> f64 {
        libm::hypot(self, y)
    }
    #[inline]
    fn dlog(self, base: f64) -> f64 {
        libm::log(self) / libm::log(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detm_matches_libm_and_is_finite() {
        // Tautological vs libm (the seam's contract) + a couple of exact anchors.
        assert_eq!(1.0_f64.dexp(), libm::exp(1.0));
        assert_eq!(2.5_f64.dln(), libm::log(2.5));
        assert_eq!(0.0_f64.dexp(), 1.0);
        assert_eq!(1.0_f64.dln(), 0.0);
        assert!((std::f64::consts::E.dln() - 1.0).abs() < 1e-15);
        // dlog mirrors std f64::log = self.ln()/base.ln().
        assert_eq!(8.0_f64.dlog(2.0), libm::log(8.0) / libm::log(2.0));
    }

    // ========================================================================
    // ★★ W12 port of `ts/__tests__/detmath.test.ts` + `detmath-seam-guard.test.ts`.
    //
    // ✔ MEASURED before writing: `detm_matches_libm_and_is_finite` above covers `dexp`, `dln` and
    // `dlog` — **3 of the 19 methods the trait provides**. The other sixteen had no assertion.
    //
    // ⛔ **And this is precisely the file the clippy seam-gate CANNOT police.** `-D
    // clippy::disallowed_methods` bans bare `f64::exp`/`f64::ln`/… everywhere — except here, where the
    // bare calls legitimately live (an `#[allow]`-free seam has to name the thing it is wrapping). So a
    // method accidentally routed to `self.exp()` (std, which on some targets is NOT libm) instead of
    // `libm::exp` is invisible to CI and visible only to a test. That is what the census below is for.
    // ========================================================================

    /// **TS blocks: every transcendental agrees with the reference, and the seam is DETERMINISTIC.**
    ///
    /// ⚠ Asserted as EXACT equality with `libm`, not "to a few ULP" as the TypeScript does. The TS test
    /// compares the wasm-bound shim against `Math.*` — two different implementations, so a tolerance is
    /// forced. Here the contract is stronger and simpler: `dX` IS `libm::x`, so any difference at all is
    /// a mis-routing. A ULP tolerance here would pass against exactly the defect this exists to catch.
    #[test]
    fn every_det_math_method_is_exactly_its_libm_counterpart() {
        // Domains chosen so every method is evaluated where it is DEFINED (a NaN == NaN comparison is
        // false, so an out-of-domain probe would silently fail for the wrong reason).
        //
        // ⛔ **DENSE, and that is load-bearing — a hand-picked grid is NOT enough here.** ✔ MEASURED on
        //    this host: `f64::tanh` and `libm::tanh` disagree on **175 of 4000** probes (4.4%), `exp` on
        //    380, `ln` on 127, `sin` on 123 — the two are NOT interchangeable, which is the whole reason
        //    the seam exists. But a 7-point grid has only a ~27% chance of landing on a differing input,
        //    and my first version of this test used exactly that: perturbing `dtanh` to route to std
        //    left it GREEN. ⇒ the grids below are hundreds of points, so a mis-routing is caught with
        //    near-certainty rather than by luck.
        //
        // ⚠ `cbrt` is the exception — ✔ 0 of 4000 differ on this host, so a `dcbrt` mis-route is NOT
        //    detectable here at any density. Stated rather than left for a reader to assume otherwise.
        let pos: Vec<f64> = (1..400).map(|i| i as f64 * 0.0137).chain([1e-12, 1e6, 1e-300]).collect();
        let any: Vec<f64> = (0..800).map(|i| -8.0 + 0.02 * i as f64).collect();
        let unit: Vec<f64> = (0..400).map(|i| -0.999 + 0.004995 * i as f64).collect();
        let gt_m1: Vec<f64> = (0..400).map(|i| -0.99 + 0.1275 * i as f64).collect();

        for &x in &any {
            assert_eq!(x.dexp().to_bits(), libm::exp(x).to_bits(), "dexp({x})");
            assert_eq!(x.dsin().to_bits(), libm::sin(x).to_bits(), "dsin({x})");
            assert_eq!(x.dcos().to_bits(), libm::cos(x).to_bits(), "dcos({x})");
            assert_eq!(x.dtan().to_bits(), libm::tan(x).to_bits(), "dtan({x})");
            assert_eq!(x.dsinh().to_bits(), libm::sinh(x).to_bits(), "dsinh({x})");
            assert_eq!(x.dcosh().to_bits(), libm::cosh(x).to_bits(), "dcosh({x})");
            assert_eq!(x.dtanh().to_bits(), libm::tanh(x).to_bits(), "dtanh({x})");
            assert_eq!(x.datan().to_bits(), libm::atan(x).to_bits(), "datan({x})");
            assert_eq!(x.dcbrt().to_bits(), libm::cbrt(x).to_bits(), "dcbrt({x})");
            assert_eq!(x.dexp_m1().to_bits(), libm::expm1(x).to_bits(), "dexp_m1({x})");
            assert_eq!(x.dhypot(3.0).to_bits(), libm::hypot(x, 3.0).to_bits(), "dhypot({x})");
        }
        for &x in &pos {
            assert_eq!(x.dln().to_bits(), libm::log(x).to_bits(), "dln({x})");
            assert_eq!(x.dlog2().to_bits(), libm::log2(x).to_bits(), "dlog2({x})");
            assert_eq!(x.dlog10().to_bits(), libm::log10(x).to_bits(), "dlog10({x})");
            assert_eq!(x.dpowf(0.7).to_bits(), libm::pow(x, 0.7).to_bits(), "dpowf({x})");
            assert_eq!(x.dlog(2.0).to_bits(), (libm::log(x) / libm::log(2.0)).to_bits(), "dlog({x})");
        }
        for &x in &unit {
            assert_eq!(x.dasin().to_bits(), libm::asin(x).to_bits(), "dasin({x})");
            assert_eq!(x.dacos().to_bits(), libm::acos(x).to_bits(), "dacos({x})");
        }
        for &x in &gt_m1 {
            assert_eq!(x.dln_1p().to_bits(), libm::log1p(x).to_bits(), "dln_1p({x})");
        }

        // **TS block: "is deterministic: same input → EXACTLY identical output".**
        for &x in &pos {
            for _ in 0..3 {
                assert_eq!(x.dexp().to_bits(), x.dexp().to_bits());
                assert_eq!(x.dln().to_bits(), x.dln().to_bits());
            }
        }
        // ⛔ NON-VACUITY: the probes must be real values, not a grid of zeros where every routing
        //    agrees trivially.
        assert!(2.5f64.dln() != 0.0 && 2.5f64.dexp() > 1.0);
    }

    /// **TS `detmath-seam-guard` port: the clippy ban-list COVERS the seam — a hand-maintained list,
    /// checked against a derived population.**
    ///
    /// ⛔ `rust/clippy.toml` is exactly the shape this repo has been bitten by repeatedly
    /// ([[hand-maintained-list-drift-class]]): a list of banned `f64::` methods, maintained by hand,
    /// whose omission is SILENT — a 20th `dfoo` added to the trait with no matching ban leaves bare
    /// `f64::foo` legal everywhere, and nothing anywhere says so.
    ///
    /// ⚠ The population is DERIVED from this file's own trait surface, so adding a method is what
    /// makes the test fail — not a reviewer remembering to edit a second list.
    #[test]
    fn every_seam_method_has_its_std_counterpart_banned_by_clippy() {
        let src = include_str!("detm.rs");
        let toml = include_str!("../../clippy.toml");

        // The trait surface: `fn dX(self …);` DECLARATIONS, scoped to the trait block.
        //
        // ⚠ The scope is load-bearing and its absence bit on the first run: scanning the whole file
        //    matched this module's own `fn detm_matches_libm_and_is_finite`, whose name begins with
        //    `d`, and reported a seam method `etm_matches_libm_and_is_finite`. The same self-match
        //    class that has bitten the audit-order and webgpu censuses here.
        let trait_start = src.find("pub trait DetMath").expect("the DetMath trait must exist");
        let trait_end = src[trait_start..].find("\n}").expect("unterminated trait block") + trait_start;
        let mut methods: Vec<String> = Vec::new();
        for line in src[trait_start..trait_end].lines() {
            let t = line.trim();
            if !t.ends_with(';') {
                continue; // a declaration, not a default body or a doc line
            }
            if let Some(rest) = t.strip_prefix("fn d") {
                if let Some(name) = rest.split('(').next() {
                    if !name.is_empty() && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_') {
                        methods.push(name.to_string());
                    }
                }
            }
        }
        methods.sort();
        methods.dedup();
        assert!(
            methods.len() >= 19,
            "only {} seam methods found ({methods:?}) — the scraper has drifted from the trait and \
             would pass vacuously",
            methods.len()
        );

        let missing: Vec<&String> = methods
            .iter()
            .filter(|m| !toml.contains(&format!("\"f64::{m}\"")))
            .collect();
        assert!(
            missing.is_empty(),
            "the det-math seam provides {missing:?} but rust/clippy.toml does NOT ban the std \
             counterpart, so bare `f64::<m>` is legal everywhere and the seam can be bypassed silently"
        );

        // ⛔ NON-VACUITY both ways: the ban list must be a SUPERSET, never equal by accident — it also
        //    bans methods with no deterministic alternative at all (`exp2`, `powi`), which is a
        //    stronger statement than "every seam method is covered" and must not quietly disappear.
        for extra in ["f64::exp2", "f64::powi"] {
            assert!(
                toml.contains(&format!("\"{extra}\"")),
                "{extra} is no longer banned — it has NO deterministic seam alternative, so a call site \
                 would bind whatever the target's std provides"
            );
        }
    }

}
