//! **THE single place the `√π` de-symmetrisation of a reversible transition matrix is written,
//! and THE single place the `π`-conditioning guard lives.**
//!
//! For a reversible generator (`π_i Q_ij = π_j Q_ji`) the symmetrised `S = D^½ Q D^{−½}`
//! (`D = diag π`) is real-symmetric, so `S = U Λ Uᵀ` and
//!
//! ```text
//!   exp(Q·t) = D^{−½} · U exp(Λt) Uᵀ · D^{½}        i.e.   P_ij = √(π_j/π_i) · P_sym_ij
//! ```
//!
//! That last step — "de-symmetrisation" — is the pathology of task #189: `P_sym` is computed to
//! fixed ABSOLUTE accuracy `ε ≈ 1e-16` however small its true value is, so the `1/√π_i` factor
//! amplifies that noise by `1/√π_min`.  At the measured `π_min = 3.3e-61` it returned `exp(Q·t)`
//! entries of `8.4e13` — not probabilities — which the Felsenstein peel passed on as FINITE,
//! yielding a positive log-likelihood (`+4817`) from a chain that exited 0 with empty stderr.
//!
//! ## Why this module exists (task #190 stage 2)
//!
//! The de-symmetrisation arithmetic was written out BY HAND at seven independent production sites
//! across the two tiers, and [`PI_COND_FLOOR`] — the guard against #189 — appeared in exactly one
//! file.  Six of the seven were therefore UNGUARDED.  None of them contains the word `CLV`, `peel`
//! or `felsenstein`, which is why a name-based search had missed them; they were found by grepping
//! the *arithmetic* (`sqrt(pi[b]/pi[ai])`, `d_inv_half`, `Dhalf[j]/Dhalf[i]`).  This is the
//! [[hand-maintained-list-drift-class]] applied to a numerical safety guard.
//!
//! Every Rust de-symmetrisation now lives here, so the guard reaches all of them BY CONSTRUCTION,
//! and `desym_source_guards` (in this file) FAILS if a new one is hand-written elsewhere.
//!
//! ## ⛔ Two spellings, deliberately NOT merged
//!
//! `√(π_j/π_i)·s` and `(1/√π_i)·s·√π_j` are mathematically identical and differ in IEEE: the first
//! rounds one quotient then one square root, the second rounds a reciprocal, a product and a
//! product.  Both spellings are live in this tree with years of goldens behind them, so merging
//! them would RE-BASELINE one of the two families (`ReversibleExp` is on every likelihood peel;
//! the ratio form is on every Holmes-Rubin E-step).  They are therefore both kept, each byte-pinned
//! to its historical callers, with [`spellings_differ_so_do_not_merge_them`] pinning the fact that
//! they are NOT interchangeable so that a future tidy cannot quietly unify them.
//!
//! ## ⛔ What this module does NOT claim to fix
//!
//! Only the TRANSITION MATRIX is repaired.  `doc/findings/symmetrised-peel-refuted-pade-is-the-
//! answer-2026-11-19.md` measured that at tiny `π` the damage is already present in `P_sym`
//! itself — the F81/Poisson generator's symmetrised `S` has only 2 distinct eigenvalues of 20, so
//! `symmetric_eigen` returns an arbitrary orthonormal basis of the 19-fold degenerate eigenspace
//! and the true tiny entry is reconstructed by cancellation of O(1) summands.  The EIGENVECTORS
//! are therefore untrustworthy at tiny `π`, and the Holmes-Rubin E-step consumes them directly
//! (`Ot[k] = Σ_a o[a]·U[a][k]/√π_a`, `N_ij = Q_ij·(√π_i/√π_j)·(U G Uᵀ)_ij`).  Those statistics
//! are DEFERRED-BY-NAME: they feed a block-Gibbs PROPOSAL whose reverse-E-step MH firewall makes
//! any deterministic occupancy statistic DB-correct (its quality affects mixing only, never the
//! stationary law), so they are a mixing hazard, not a wrong-answer hazard.  The transition matrix
//! is the one quantity that must be a PROBABILITY, and it is what blows up to `8.4e13`.

use crate::numerics::detm::DetMath;
use crate::numerics::math::Real;

/// Smallest equilibrium frequency for which the symmetric-eigensolve route is numerically usable.
///
/// DERIVED, not chosen.  The de-symmetrisation amplifies `P_sym`'s fixed ABSOLUTE round-off
/// `ε ≈ 1e-16` by `1/√π_min`, giving an absolute error in `P` of about `ε/√π_min`.  Requiring that
/// to stay below `1e-9` — far under probability scale — gives `√π_min > 1e-7`, i.e. `π_min > 1e-14`.
///
/// ⚠ The pre-existing guard was `if x > 0.0 { 1.0/x }`, which catches `π` EXACTLY zero and nothing
/// else.  `π = 3.3e-61` is `> 0.0`, so `1/√π = 1.7e30` passed straight through: that is a guard
/// against dividing by ZERO, not against dividing by something catastrophically SMALL.
///
/// Every real model sits orders of magnitude above this floor (LG08's smallest `π` is ~0.01), so
/// the fallback is unreachable for them and this is byte-neutral for every currently-working run —
/// a claim that is MEASURED in the commits that touch it, not assumed.
///
/// ⚠ **STILL A THRESHOLD.**  Ian's standing instruction ([[no-invisible-clamps-reformulate-instead]])
/// prefers a formulation uniformly accurate through the degenerate limit over a detect-and-branch.
/// The measured candidate is to make Padé-on-Q unconditional and delete the eigensolve: it is
/// ~1e-15 relatively accurate at EVERY `π_min` *and* every `t`, one expression, no branch.  That is
/// stage 3 of task #190 and it is Ian's decision, because the eigensolve amortises its O(n³) over
/// many branch lengths while Padé must redo the work per `t`, and flipping it re-baselines every
/// golden on both tiers at once.  Until then: keep this.  Reverting it restores a measured silent
/// wrong answer (`+4817`).  ⛔ The earlier plan recorded here — "peel in the symmetrised basis" —
/// is REFUTED (algebraically wrong for any node with ≥2 children, and measured to buy nothing for
/// route `π` anyway); see the finding named in the module docs.
pub const PI_COND_FLOOR: Real = 1e-14;

/// **THE predicate.**  `true` iff some finite `π_i` is below [`PI_COND_FLOOR`], i.e. the `√π`
/// de-symmetrisation would amplify `P_sym`'s absolute round-off past usability and the symmetrised
/// eigensolve must not be trusted to produce a transition matrix.
///
/// The test is on the MINIMUM `π`, because the amplification factor is `1/√π_min`.  A non-finite
/// `π_i` is deliberately NOT caught here: that is a different defect (a corrupt equilibrium), it is
/// rejected upstream by the callers that can (`wasm_api::dense_reversible_exp_wasm`, the TS
/// `ensureEig` / `ensureWasmExp` gates), and silently rerouting it would mask it.
pub fn pi_ill_conditioned(pi: &[Real]) -> bool {
    pi.iter().any(|&p| p.is_finite() && p < PI_COND_FLOOR)
}

/// `exp(Q·t)` row-major by scaling-and-squaring Padé-13 **on `Q` directly** — the route that is
/// relatively accurate at every `π_min`, because its interior is pure `+,−,*,/` with no `1/√π`
/// anywhere and no eigenbasis to be degenerate.
///
/// Measured worst relative error against an 80-digit mpmath reference on a 20-state CAT/F81
/// generator at `t = 0.1`: `9.8e-16` at `π_min = 3.6e-62`, where both the plain eigensolve
/// (`5.6e+16`) and the identity-explicit `expm1` form (`1.8e+16`) are useless.  It is also
/// ~`1e-15` across sixteen decades of `t`.  Already a trusted production route in this repo: the
/// FSA warm-start aligner's transition matrices come from `fsa/derivatives.rs expm_pade13` and
/// never touch the eigensolve at all.
pub fn exp_qt_pade_rowmajor(q_rowmajor: &[Real], n: usize, t: Real) -> Vec<Real> {
    let scaled: crate::numerics::matexp_pade::Mat =
        (0..n).map(|i| (0..n).map(|j| q_rowmajor[i * n + j] * t).collect()).collect();
    let e = crate::numerics::matexp_pade::expm_pade13(&scaled);
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = e[i][j];
        }
    }
    out
}

/// **SPELLING P (the `D^{∓½}` PAIR form)** — `P_ij = d_inv_half[i] · P_sym_ij · d_half[j]`,
/// in place over a row-major `P_sym`.
///
/// ⛔ BYTE-PINNED to [`crate::numerics::matexp::ReversibleExp::exp_at`], which is on every
/// likelihood peel in the engine AND (over wasm) in the TypeScript tier.  Do NOT "simplify" it to
/// [`desym_exp_ratio_rowmajor`]'s factor — see the module docs and
/// [`spellings_differ_so_do_not_merge_them`].
///
/// Carries NO guard: its caller holds the generator and decides between this and
/// [`exp_qt_pade_rowmajor`] via [`pi_ill_conditioned`], because at that call site the Padé route
/// needs `Q`, which is not an argument here.
pub fn desym_pair_rowmajor_in_place(p_sym: &mut [Real], d_inv_half: &[Real], d_half: &[Real], n: usize) {
    debug_assert_eq!(p_sym.len(), n * n);
    for i in 0..n {
        for j in 0..n {
            p_sym[i * n + j] = d_inv_half[i] * p_sym[i * n + j] * d_half[j];
        }
    }
}

/// **SPELLING P, the FORWARD direction** — `S = D^½ Q D^{−½}` row-major, the symmetrisation whose
/// inverse is [`desym_pair_rowmajor_in_place`].
///
/// This direction is the SAFE one — it multiplies the small quantity in and cannot manufacture an
/// out-of-range probability — but it lives here so that `numerics::desym` owns the `√π` basis
/// change in BOTH directions and no other file needs the arithmetic at all.  ⛔ BYTE-PINNED to
/// [`crate::numerics::matexp::ReversibleExp::new`]: same `d_half[i] * q * d_inv_half[j]` order.
pub fn symmetrise_pair_rowmajor(q_rowmajor: &[Real], d_half: &[Real], d_inv_half: &[Real], n: usize) -> Vec<Real> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = d_half[i] * q_rowmajor[i * n + j] * d_inv_half[j];
        }
    }
    s
}

/// **SPELLING R (the RATIO form)** — build `P = exp(Q·t)` row-major from a symmetrised
/// eigendecomposition as `P_ab = √(π_b/π_a) · Σ_k U[a][k]·U[b][k]·e^{λ_k t}`, **with the
/// [`pi_ill_conditioned`] guard**: ill-conditioned `π` bypasses the eigensolve entirely and
/// exponentiates `Q·t` with [`exp_qt_pade_rowmajor`].
///
/// `u` is row-major `U[i][k] = u[i*n + k]` (column `k` is the `k`-th eigenvector), `lam` the
/// eigenvalues of `S`, `q_rowmajor` the generator (needed only by the guarded arm).
///
/// ⛔ The well-conditioned arm is BYTE-PINNED to the two hand-written loops it replaces
/// (`holmes_rubin::holmes_rubin_estep` and `holmes_rubin::prep_class`): same `dexp`, same
/// accumulation order, same `(pi[b]/pi[a]).sqrt() * s` factor, same `elt[k]` hoist.
pub fn desym_exp_ratio_rowmajor(
    q_rowmajor: &[Real],
    pi: &[Real],
    u: &[Real],
    lam: &[Real],
    n: usize,
    t: Real,
) -> Vec<Real> {
    // ILL-CONDITIONED π (task #189): `√(π_b/π_a)` with a tiny `π_a` amplifies `P_sym`'s fixed
    // absolute round-off into entries far outside [0,1].  Exponentiate `Q·t` directly instead.
    if pi_ill_conditioned(pi) {
        return exp_qt_pade_rowmajor(q_rowmajor, n, t);
    }
    let mut elt = vec![0.0; n];
    for k in 0..n {
        elt[k] = (lam[k] * t).dexp();
    }
    let mut p = vec![0.0; n * n];
    for a in 0..n {
        for b in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += u[a * n + k] * u[b * n + k] * elt[k];
            }
            p[a * n + b] = (pi[b] / pi[a]).sqrt() * s;
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CAT-Poisson class generator on `pi`: uniform exchangeabilities, unit-rate normalised —
    /// the shape `--sample-cat` builds, and the one whose symmetrised `S` is 19-fold degenerate.
    fn cat_poisson_q(pi: &[Real]) -> Vec<Real> {
        let n = pi.len();
        let mut q = vec![0.0; n * n];
        let mut rate = 0.0;
        for i in 0..n {
            let mut off = 0.0;
            for j in 0..n {
                if i != j {
                    q[i * n + j] = pi[j];
                    off += pi[j];
                }
            }
            q[i * n + i] = -off;
            rate += pi[i] * off;
        }
        for v in q.iter_mut() {
            *v /= rate;
        }
        q
    }

    fn sym_eig_rowmajor(q: &[Real], pi: &[Real], n: usize) -> (Vec<Real>, Vec<Real>) {
        let sq: Vec<Real> = pi.iter().map(|&p| p.sqrt()).collect();
        let mut s = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                s[i * n + j] = sq[i] * q[i * n + j] / sq[j].max(1e-150);
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let m = 0.5 * (s[i * n + j] + s[j * n + i]);
                s[i * n + j] = m;
                s[j * n + i] = m;
            }
        }
        let se = nalgebra::SymmetricEigen::new(nalgebra::DMatrix::<Real>::from_row_slice(n, n, &s));
        let lam: Vec<Real> = se.eigenvalues.iter().copied().collect();
        let mut u = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                u[i * n + k] = se.eigenvectors[(i, k)];
            }
        }
        (lam, u)
    }

    #[test]
    fn the_floor_predicate_catches_small_but_not_merely_nonzero_pi() {
        // The pre-existing `x > 0.0` guard's exact blind spot: positive, finite, catastrophic.
        assert!(pi_ill_conditioned(&[0.5, 0.5 - 3.3e-61, 3.3e-61]));
        // LG08's smallest π is ~0.01 — orders of magnitude above the floor.
        assert!(!pi_ill_conditioned(&[0.01, 0.49, 0.5]));
        // Exactly AT the floor is usable; just below is not.
        assert!(!pi_ill_conditioned(&[PI_COND_FLOOR, 1.0 - PI_COND_FLOOR]));
        assert!(pi_ill_conditioned(&[PI_COND_FLOOR * 0.5, 1.0]));
        // Non-finite is a DIFFERENT defect and is deliberately not caught here (see the fn docs).
        assert!(!pi_ill_conditioned(&[f64::NAN, 0.5]));
    }

    /// ⛔ The two spellings are NOT interchangeable.  This test exists so that a future tidy that
    /// "unifies the duplicated de-symmetrisation" fails loudly instead of silently re-baselining
    /// one of the two families.  If it ever starts passing, the merge is safe — but check WHY.
    #[test]
    fn spellings_differ_so_do_not_merge_them() {
        let pi = [0.04699426260246383_f64, 0.1631367052508438, 0.009706283815939683, 0.7801627051287];
        let n = pi.len();
        let d_half: Vec<Real> = pi.iter().map(|&p| p.max(0.0).sqrt()).collect();
        let d_inv_half: Vec<Real> = d_half.iter().map(|&x| if x > 0.0 { 1.0 / x } else { 0.0 }).collect();
        let mut differing = 0usize;
        for i in 0..n {
            for j in 0..n {
                let s = 0.7314159265358979_f64; // a generic P_sym entry
                let pair = d_inv_half[i] * s * d_half[j];
                let ratio = (pi[j] / pi[i]).sqrt() * s;
                if pair.to_bits() != ratio.to_bits() {
                    differing += 1;
                }
            }
        }
        assert!(
            differing > 0,
            "the PAIR and RATIO de-symmetrisation spellings came out bit-identical on every entry; \
             they are kept separate precisely because they are not, so re-derive before merging"
        );
    }

    /// The guarded arm must agree with an independent Padé-on-Q on the MEASURED #189 profile, and
    /// the UNguarded eigensolve must not — otherwise this test could pass vacuously.
    #[test]
    fn the_ratio_form_is_guarded_on_the_measured_degenerate_profile() {
        let mut pi = vec![
            0.04699426260246383, 0.04139244485995699, 0.009706283815939683, 0.1631367052508438,
            0.03928654439413995, 0.03718599102510777, 0.1457070020274632, 0.016913185034111242,
            0.08400314204694323, 0.03859675993148612, 0.032746289725074686, 0.02826641402001931,
            0.1499445452396306, 0.02924027400245492, 3.304483039134377e-61, 0.018236538416700376,
            0.08376888999841851, 0.010327368901667723, 0.02337101520602363, 0.0011763435015543465,
        ];
        let n = pi.len();
        assert!(pi_ill_conditioned(&pi), "fixture drift: the measured profile is not ill-conditioned");
        let q = cat_poisson_q(&pi);
        let (lam, u) = sym_eig_rowmajor(&q, &pi, n);
        let t = 0.1;

        // GUARDED (what production now computes): a stochastic matrix.
        let p = desym_exp_ratio_rowmajor(&q, &pi, &u, &lam, n, t);
        let worst_entry = p.iter().cloned().fold(0.0_f64, f64::max);
        assert!(worst_entry <= 1.0 + 1e-12, "guarded P has an entry {worst_entry:.6e} > 1");
        assert!(p.iter().all(|&v| v >= -1e-12), "guarded P has a negative entry");
        for i in 0..n {
            let rs: f64 = (0..n).map(|j| p[i * n + j]).sum();
            assert!((rs - 1.0).abs() < 1e-12, "guarded P row {i} sums to {rs}");
        }

        // NON-VACUITY: the raw ratio form on the same inputs is catastrophically wrong, so the
        // guard is doing real work here and not merely agreeing with an already-fine eigensolve.
        let mut elt = vec![0.0; n];
        for k in 0..n {
            elt[k] = (lam[k] * t).dexp();
        }
        let mut raw_worst = 0.0_f64;
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    s += u[a * n + k] * u[b * n + k] * elt[k];
                }
                raw_worst = raw_worst.max(((pi[b] / pi[a]).sqrt() * s).abs());
            }
        }
        assert!(
            raw_worst > 1e3,
            "the UNGUARDED ratio form returned max |P| = {raw_worst:.6e}; it is supposed to blow \
             up on this profile, so this test is no longer measuring the guard"
        );

        // And a well-conditioned π must take the eigensolve arm, bit-for-bit.
        pi[14] = pi[3] - 0.01;
        pi[3] = 0.01;
        assert!(!pi_ill_conditioned(&pi));
        let q2 = cat_poisson_q(&pi);
        let (lam2, u2) = sym_eig_rowmajor(&q2, &pi, n);
        let p2 = desym_exp_ratio_rowmajor(&q2, &pi, &u2, &lam2, n, t);
        for k in 0..n {
            elt[k] = (lam2[k] * t).dexp();
        }
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    s += u2[a * n + k] * u2[b * n + k] * elt[k];
                }
                let expect = (pi[b] / pi[a]).sqrt() * s;
                assert_eq!(
                    p2[a * n + b].to_bits(),
                    expect.to_bits(),
                    "well-conditioned arm is not byte-identical to the inline loop at ({a},{b})"
                );
            }
        }
    }
}

// ── DRIFT GUARD ───────────────────────────────────────────────────────────────────────────────────
//
// A SOURCE-TEXT scan, the only form that catches a NEW de-symmetrisation written the old way —
// which is how six of the seven drifted in.  Same pattern as `engine/state.rs mod
// factor_source_guards`.
#[cfg(test)]
mod desym_source_guards {
    /// ★ THE CLASS THIS GUARD COVERS, stated so the scope is auditable rather than implied: **any
    /// DIVISION BY a `√π`-indexed quantity.**  That is the #189 mechanism exactly — `P_sym` is
    /// accurate to fixed ABSOLUTE `ε`, and dividing by a vanishing `√π_i` amplifies `ε` by
    /// `1/√π_min`.
    ///
    /// ⛔ An earlier version tried to exempt the SAFE forward direction (`S = D^½ Q D^{−½}`)
    /// STRUCTURALLY, by requiring the two `√π` lookups to be adjacent across the `/`.  That does not
    /// work: `sq[i] * q[..] / sq[j]` and `q[..] * sq[i] / sq[j]` are the same operation and only the
    /// second is adjacent.  The forward/reverse distinction is SEMANTIC, not textual — so the
    /// scanner flags every division and the judgement lives in [`ALLOWED`], written down and
    /// reviewable.  The invariant is "every `√π` division under `rust/src/` is either in
    /// `numerics/desym.rs` or DECLARED", which a grep cannot drift away from.
    ///
    /// The TS half of the same invariant is `ts/__tests__/desym-single-source.test.ts`.  Both are
    /// needed: the tiers have independent implementations, and TS reaches the Rust one over wasm.
    struct Allowance {
        /// Repo-relative path.
        file: &'static str,
        /// When `Some`, only lines CONTAINING this are excused, so the file stays protected against
        /// a NEW transition-matrix copy.  `None` ⇒ the whole file is excused.
        only: Option<&'static str>,
        /// Why this site is not routed through this module.  MUST be written out.
        reason: &'static str,
    }

    /// ⛔ Adding an entry here is a DECISION, not a formality: it means that site is NOT covered by
    /// [`super::pi_ill_conditioned`] and can still divide by a vanishing `π` (task #189).
    const ALLOWED: &[Allowance] = &[
        Allowance {
            file: "rust/src/numerics/desym.rs",
            only: None,
            reason: "this module IS the single source: both spellings, the symmetrisation and the \
                     guard live here (its test literals are also the shapes the scanner matches)",
        },
        Allowance {
            file: "rust/src/kernels/holmes_rubin.rs",
            only: Some("s[i * a + j] = sq[i] * q[i * a + j]"),
            reason: "the SAFE FORWARD direction `S = D^½ Q D^{−½}` in `sym_eig`. For a reversible Q \
                     the π_j inside Q_ij cancels the 1/√π_j here, so S stays O(1) and no \
                     amplification occurs — it multiplies the small quantity IN. The 1e-150 floor \
                     guards a hot-rung 0/0 = NaN, a different and complementary concern. Kept here \
                     rather than shared because its spelling (and that floor) differ from \
                     `symmetrise_pair_rowmajor`, so merging would re-baseline every E-step.",
        },
        Allowance {
            file: "rust/src/kernels/holmes_rubin.rs",
            only: Some("so += o[ai] *"),
            reason: "DEFERRED-BY-NAME: the outside-message eigenbasis transform \
                     `Ot[k] = Σ_a o[a]·U[a][k]/√π_a` — a sufficient STATISTIC, not a transition \
                     matrix. See the `(sq[i] / sq[jj]` entry for the full argument.",
        },
        Allowance {
            file: "rust/src/kernels/holmes_rubin.rs",
            only: Some("(sq[i] / sq[jj]"),
            reason: "DEFERRED-BY-NAME, not an oversight: the expected-COUNT statistic \
                     `N_ij = Q_ij·(√π_i/√π_j)·(UGUᵀ)_ij`. Repairing it is NOT a guard question — at \
                     tiny π the EIGENVECTORS themselves are untrustworthy (the F81/Poisson \
                     symmetrised S has only 2 distinct eigenvalues of 20, so the solver returns an \
                     arbitrary basis of the 19-fold degenerate eigenspace) and U reaches these stats \
                     directly, so substituting Padé for one factor would leave the others \
                     degenerate. They feed a block-Gibbs PROPOSAL whose reverse-E-step MH firewall \
                     makes ANY deterministic occupancy statistic DB-correct (quality affects mixing \
                     only, never the stationary law), so this is a MIXING hazard, not the #189 \
                     wrong-answer hazard. doc/findings/symmetrised-peel-refuted-pade-is-the-answer-\
                     2026-11-19.md.",
        },
    ];

    /// `(line_no, text)` for every line that DIVIDES by a `√π`-indexed quantity.  Matches the
    /// ARITHMETIC, not any name — none of the six sites this guard was built for contains the word
    /// `CLV`, `peel` or `felsenstein`, so no name-based search would have returned them.
    fn scan(src: &str) -> Vec<(usize, String)> {
        // `/ sq[`, `/ sq[i].max(..)`, `/ prep.sq[`, `/ d_half[`, `/ self.d_inv_half[` …
        let sqrt_pi_names = ["sq", "d_half", "d_inv_half", "dhalf"];
        let mut hits = Vec::new();
        for (i, line) in src.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("//") {
                continue;
            }
            // Strip a trailing line comment so an EXPLANATORY comment cannot trip the scan.
            let code = match t.find("//") {
                Some(k) => &t[..k],
                None => t,
            };
            // (a) division by a pre-rooted equilibrium: find `/`, then the next identifier[ .
            let div_by_sqrt_pi = code.match_indices('/').any(|(k, _)| {
                let rest = code[k + 1..].trim_start();
                // allow an optional `<something>.` qualifier (`prep.sq[`, `self.d_half[`)
                let rest = match rest.find('.') {
                    Some(d) if rest[..d].chars().all(|c| c.is_alphanumeric() || c == '_')
                        && !sqrt_pi_names.contains(&&rest[..d]) => &rest[d + 1..],
                    _ => rest,
                };
                sqrt_pi_names.iter().any(|n| {
                    rest.starts_with(n)
                        && rest[n.len()..].starts_with('[')
                })
            });
            // (b) the RATIO form `(pi[b] / pi[a]).sqrt()` — the division is inside the root.
            let rooted_ratio = code.contains(").sqrt()")
                && code.contains('/')
                && (code.matches("pi[").count() >= 2 || code.matches("pi_[").count() >= 2);
            // (c) the PAIR form `d_inv_half[i] * … * d_half[j]`.
            let pair = code.contains("d_inv_half[") && code.contains("d_half[");
            if div_by_sqrt_pi || rooted_ratio || pair {
                hits.push((i + 1, t.to_string()));
            }
        }
        hits
    }

    /// Every Rust source file must be free of `√π` divisions outside [`ALLOWED`], so
    /// [`super::pi_ill_conditioned`] covers every transition-matrix site BY CONSTRUCTION.
    #[test]
    fn no_hand_written_desymmetrisation_outside_this_module() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo = root.parent().expect("rust/ has a parent");
        let mut offenders: Vec<String> = Vec::new();
        let mut scanned = 0usize;
        let mut stack = vec![root.join("src")];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("readable source dir") {
                let p = entry.expect("dir entry").path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let rel = p.strip_prefix(repo).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                let src = std::fs::read_to_string(&p).expect("readable source file");
                scanned += 1;
                for (ln, line) in scan(&src) {
                    let excused = ALLOWED.iter().any(|a| {
                        a.file == rel && a.only.map_or(true, |needle| line.contains(needle))
                    });
                    if !excused {
                        offenders.push(format!("{rel}:{ln}: {line}"));
                    }
                }
            }
        }
        assert!(scanned > 100, "the scanner walked only {scanned} files — it is not finding the tree");
        assert!(
            offenders.is_empty(),
            "`√π` division(s) found outside numerics/desym.rs — route them through \
             `desym_exp_ratio_rowmajor` / `desym_pair_rowmajor_in_place` so the PI_COND_FLOOR guard \
             covers them (task #189/#190), or add an ALLOWED entry with a written reason:\n  {}",
            offenders.join("\n  ")
        );
    }

    /// TRIPWIRE: the scanner must actually recognise the shapes it claims to.  Without this, a typo
    /// in [`scan`] would make the guard above pass vacuously forever.
    #[test]
    fn the_scanner_recognises_every_shape_it_claims_to() {
        for (expect, line) in [
            (1, "                p[ai * a + b] = (pi[b] / pi[ai]).sqrt() * s;"),
            (1, "                p[(i, j)] = self.d_inv_half[i] * p_sym[(i, j)] * self.d_half[j];"),
            (1, "    s[i * a + j] = sq[i] * q[i * a + j] / sq[j].max(1e-150);"),
            (1, "                so += o[ai] * prep.u[ai * a + k] / prep.sq[ai].max(1e-150);"),
            (1, "        q[i * a + jj] * (sq[i] / sq[jj].max(1e-150)) * vgv[i * a + jj]"),
            // ...and does not fire on innocent neighbours.
            (0, "        let sq: Vec<f64> = pi.iter().map(|&p| p.sqrt()).collect();"),
            (0, "            si += inn[ai] * u[ai * a + k] * sq[ai];"),
            (0, "        let x = (a - b) / scale[i];"),
            (0, "        // p[ai * a + b] = (pi[b] / pi[ai]).sqrt() * s;"),
        ] {
            assert_eq!(scan(line).len(), expect, "scanner verdict wrong for: {line}");
        }
    }

    /// CENSUS: the whole `√π`-division population is pinned, so a new site must be argued for
    /// rather than quietly joining the crowd.  Also kills STALE allowances: an `only` needle that
    /// no longer matches anything would silently excuse a future copy in that file.
    #[test]
    fn the_sqrt_pi_division_census_is_pinned() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |rel: &str| {
            std::fs::read_to_string(root.parent().unwrap().join(rel)).expect("readable")
        };
        // THE SOURCE: the two de-symmetrisation spellings + the symmetrisation, plus this module's
        // own test/scanner literals.  Pinned loosely (it is self-referential) but non-zero.
        assert!(scan(&read("rust/src/numerics/desym.rs")).len() >= 3);

        // CONVERTED: `matexp.rs` now contains NO `√π` arithmetic at all — that is the fix.
        assert_eq!(scan(&read("rust/src/numerics/matexp.rs")), Vec::new());

        // DECLARED: holmes_rubin keeps exactly the forward direction + the deferred statistics, and
        // NOT the two transition-matrix loops that used to be inline.
        let hr = scan(&read("rust/src/kernels/holmes_rubin.rs"));
        assert_eq!(hr.len(), 6, "holmes_rubin √π-division census moved: {hr:#?}");
        assert_eq!(hr.iter().filter(|(_, l)| l.contains("s[i * a + j] = sq[i] * q[i * a + j]")).count(), 1);
        assert_eq!(hr.iter().filter(|(_, l)| l.contains("so += o[ai] *")).count(), 2);
        assert_eq!(hr.iter().filter(|(_, l)| l.contains("(sq[i] / sq[jj]")).count(), 3);
        // ⛔ The `p[ai * a + b] = (pi[b] / pi[ai]).sqrt() * s` that used to be here TWICE is gone.
        assert_eq!(hr.iter().filter(|(_, l)| l.contains("p[ai * a + b]")).count(), 0);

        // Every allowance must still bite (a dead needle is as bad as a missing guard).
        for a in ALLOWED {
            if let Some(needle) = a.only {
                assert!(
                    scan(&read(a.file)).iter().any(|(_, l)| l.contains(needle)),
                    "STALE allowance: `{needle}` matches nothing in {} any more — the site was \
                     converted or moved, so delete the entry instead of leaving it to excuse a \
                     future copy",
                    a.file
                );
            }
            assert!(a.reason.len() > 60, "allowance for {} needs a written reason", a.file);
        }
    }
}
