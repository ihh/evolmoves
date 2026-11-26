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
}
