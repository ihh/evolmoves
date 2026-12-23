//! F5.10 tabulated likelihood — the `--tabulate-time-grid cMin:ratio:K` branch-length grid.
//!
//! ★ WHAT THIS IS, and why it is two `snap` calls rather than two tabulation TABLES.
//! The reference registers a `tabulatedLikelihood` term (`ts/substmodels/tabulated-likelihood.ts`)
//! whose `sampleInitial` writes two slots, `time.gridPoints` + `time.gridMode`; `tkf92ParamsFromState`
//! (`ts/tkf.ts:547`) reads them and wraps `params.sub` in a `TabulatedRateMatrix` AND populates
//! `params.tkfProbsTabulation`, so BOTH halves of the time-dependent likelihood — the substitution
//! `exp(Q·t)` and the indel α/β/γ(t) — are read off the SAME quantised `t`.
//!
//! ⛔ The CLI can only ever select ONE of the two interpolation modes: `ts/run-analysis.ts:1232`
//! hardcodes `mode: 'piecewise-constant' as const`, so the piecewise-LINEAR branch of both
//! tabulations is UNREACHABLE from either CLI and is deliberately NOT ported (a port of it would be
//! a capability neither tier exposes).  ★ And under piecewise-constant both tabulations return the
//! EXACT value at the nearest grid point — `TabulatedRateMatrix.exp` returns `gridExps[nearest]`,
//! which is `base.exp(grid[nearest])`, and `lookupTKFProbsTabulation` returns
//! `table[nearest]` = `ComputeTKFProbs(exact, grid[nearest])`.  Both use the same grid and the same
//! nearest rule.  ⇒ **the whole feature is exactly "evaluate the time-dependent factors at
//! `snap(t)` instead of `t`"**, which is why this file is a snap and not a pair of tables: the
//! tables would be a cache in front of the same answer, and the answer is what has to match.
//!
//! ⚠ THE TIE RULE IS LOAD-BEARING.  `nearestIndex` is `dLo <= dHi ? lo : lo + 1` — a tie goes
//! DOWN, to the LOWER grid point.  A `<` there would snap an exactly-midway branch length to the
//! other cell and run a different chain.
//!
//! ★ RUN-SCOPED, because that is the REFERENCE'S OWN SHAPE and it is what keeps the warm start
//! faithful.  The grid lives in `params` for exactly the chain; `TabulatedRateMatrix` deliberately
//! passes `getRepresentativeDense()` THROUGH untabulated, with the comment *"the tabulation only
//! modifies `exp(t)`, not the representative generator the warm-start aligner reads"*.  The guard
//! is taken at the top of `run_mcmc_native_with_stop`, so the native warm start — which runs
//! BEFORE it — is untabulated too, with no predicate anyone has to remember.  Same construction as
//! `ForwardMemoryBudgetGuard` (`engine/align/kernels.rs`), and declared in `global_state.rs`.

use crate::numerics::detm::DetMath;

thread_local! {
    /// The run's branch-length grid; `None` ⇒ no tabulation ⇒ `snap` is the identity.
    static TIME_GRID: std::cell::RefCell<Option<Vec<f64>>> =
        const { std::cell::RefCell::new(None) };
}

/// Port of `ts/submat.ts makeGeometricGrid`: `[cMin, cMin·ratio, …, cMin·ratio^(K−1)]`.
///
/// ⚠ `ratio.dpowf(k)` matches the reference's `Util.pow(ratio, k)` → `detmath.pow`, which is the
/// det-math seam on BOTH tiers.  A hand-rolled repeated product would be a DIFFERENT f64 and could
/// move a grid point by a ULP — which, at an exact tie, flips a snap and runs a different chain.
/// (`powi` is clippy-banned here and would be wrong for the same reason.)
pub fn geometric_grid(c_min: f64, ratio: f64, k: usize) -> Result<Vec<f64>, String> {
    if !(c_min > 0.0) {
        return Err(format!("makeGeometricGrid: cMin must be > 0, got {c_min}"));
    }
    if !(ratio > 1.0) {
        return Err(format!("makeGeometricGrid: ratio must be > 1, got {ratio}"));
    }
    if k < 2 {
        return Err(format!("makeGeometricGrid: K must be an integer ≥ 2, got {k}"));
    }
    Ok((0..k).map(|i| c_min * ratio.dpowf(i as f64)).collect())
}

/// Nearest grid point to `t`, ties DOWN — the port of `lowerBoundIndex` + `nearestIndex`
/// (`ts/submat.ts`) and of their verbatim twins `tkfTabLowerBound` + `tkfTabNearest`
/// (`ts/tkf.ts`).  Out-of-range `t` clamps to the nearer endpoint, as both references do.
pub(crate) fn snap_to(points: &[f64], t: f64) -> f64 {
    let k = points.len();
    if t < points[0] {
        return points[0];
    }
    if t >= points[k - 1] {
        return points[k - 1];
    }
    // Bisection for `lo` with `points[lo] <= t < points[lo+1]`.
    let (mut lo, mut hi) = (0usize, k - 1);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if points[mid] <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d_lo = t - points[lo];
    let d_hi = points[lo + 1] - t;
    if d_lo <= d_hi { points[lo] } else { points[lo + 1] }
}

/// Quantise a branch length for the time-dependent likelihood.  Identity when no grid is set,
/// so every non-tabulated run is byte-identical BY CONSTRUCTION rather than by measurement.
#[inline]
pub(crate) fn snap(t: f64) -> f64 {
    TIME_GRID.with(|g| match g.borrow().as_deref() {
        None => t,
        Some(points) => snap_to(points, t),
    })
}

/// RAII: install the grid for a region and RESTORE the previous value on drop, so a panicking
/// move cannot leak a grid into the next chain on this thread.
pub struct TimeGridGuard(Option<Vec<f64>>);

impl TimeGridGuard {
    pub fn new(points: Option<Vec<f64>>) -> Self {
        let prev = TIME_GRID.with(|g| g.replace(points));
        TimeGridGuard(prev)
    }
}

impl Drop for TimeGridGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        TIME_GRID.with(|g| {
            *g.borrow_mut() = prev;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⚠ THE TIE RULE, pinned directly: `nearestIndex` is `dLo <= dHi ? lo : lo + 1`, so an
    /// exactly-midway branch length snaps DOWN.  A `<` there is a different chain, and no byte
    /// comparison on a random fixture is likely to land on an exact tie — which is why this is a
    /// unit pin and not left to the cross-tier gate.
    #[test]
    fn an_exact_tie_snaps_down() {
        let pts = vec![1.0, 2.0, 4.0];
        assert_eq!(snap_to(&pts, 1.5), 1.0, "midway between 1 and 2 must snap DOWN");
        assert_eq!(snap_to(&pts, 3.0), 2.0, "midway between 2 and 4 must snap DOWN");
        // Either side of the tie resolves the ordinary way.
        assert_eq!(snap_to(&pts, 1.4999), 1.0);
        assert_eq!(snap_to(&pts, 1.5001), 2.0);
    }

    /// Out-of-range clamps to the endpoint, as BOTH reference lookups do (`lo < 0 => 0`,
    /// `lo >= len-1 => len-1`).
    #[test]
    fn out_of_range_clamps_to_the_endpoints() {
        let pts = vec![1.0, 2.0, 4.0];
        assert_eq!(snap_to(&pts, 0.0), 1.0);
        assert_eq!(snap_to(&pts, 1e-9), 1.0);
        assert_eq!(snap_to(&pts, 1e9), 4.0);
        assert_eq!(snap_to(&pts, 4.0), 4.0);
    }

    /// Every grid point is its own nearest neighbour — the property that makes the tabulation an
    /// identity on the grid and so an approximation only BETWEEN points.
    #[test]
    fn a_grid_point_snaps_to_itself() {
        let pts = geometric_grid(1e-4, 1.414, 30).expect("grid");
        for &p in &pts {
            assert_eq!(snap_to(&pts, p), p, "grid point {p} must snap to itself");
        }
    }

    /// The geometric construction + its three domain guards (the reference's `makeGeometricGrid`).
    #[test]
    fn the_geometric_grid_matches_the_reference_construction() {
        let g = geometric_grid(0.5, 2.0, 4).expect("grid");
        assert_eq!(g, vec![0.5, 1.0, 2.0, 4.0]);
        assert!(geometric_grid(0.0, 2.0, 4).is_err(), "cMin must be > 0");
        assert!(geometric_grid(-1.0, 2.0, 4).is_err());
        assert!(geometric_grid(0.5, 1.0, 4).is_err(), "ratio must be > 1");
        assert!(geometric_grid(0.5, 2.0, 1).is_err(), "K must be >= 2");
        // NaN (what `parseFloat` gives an unparseable field on the reference) fails the guards
        // rather than building a grid of NaNs.
        assert!(geometric_grid(f64::NAN, 2.0, 4).is_err());
        assert!(geometric_grid(0.5, f64::NAN, 4).is_err());
    }

    /// ⛔ The guard must RESTORE, not clear: a nested region (or a panicking move) must leave the
    /// outer run's grid intact.  This is the property a bare setter would not give.
    #[test]
    fn the_guard_restores_the_previous_grid() {
        assert_eq!(snap(1.37), 1.37, "no grid ⇒ identity");
        {
            let _outer = TimeGridGuard::new(Some(vec![1.0, 2.0, 4.0]));
            assert_eq!(snap(1.9), 2.0);
            {
                let _inner = TimeGridGuard::new(Some(vec![10.0, 20.0]));
                assert_eq!(snap(1.9), 10.0, "inner grid clamps");
            }
            assert_eq!(snap(1.9), 2.0, "the outer grid must be RESTORED");
        }
        assert_eq!(snap(1.37), 1.37, "and the no-grid identity must be restored");
    }
}
