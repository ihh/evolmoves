/**
 * **THE single place the `√π` de-symmetrisation of a reversible transition matrix is written in the
 * TypeScript tier, and THE single place the `π`-conditioning guard lives.**
 *
 * The TS mirror of `rust/src/numerics/desym.rs` — read that module's header for the full
 * derivation.  In brief: for a reversible generator (`π_i Q_ij = π_j Q_ji`) the symmetrised
 * `S = D^½ Q D^{−½}` is real-symmetric, so `S = U Λ Uᵀ` and
 *
 * ```text
 *   exp(Q·t) = D^{−½} · U exp(Λt) Uᵀ · D^{½}        i.e.   P_ij = √(π_j/π_i) · P_sym_ij
 * ```
 *
 * `P_sym` is computed to fixed ABSOLUTE accuracy `ε ≈ 1e-16` however small its true value is, so
 * the `1/√π_i` factor amplifies that noise by `1/√π_min`.  At the measured `π_min = 3.3e-61`
 * (task #189, a `--sample-cat` chain whose sparse-Dirichlet profile drifted) this returned
 * `exp(Q·t)` entries of `8.4e13` — not probabilities — and a POSITIVE log-likelihood (`+4817`) from
 * a run that exited 0 with empty stderr.
 *
 * ## Why this module exists (task #190 stage 2)
 *
 * The arithmetic was hand-written at seven independent production sites across the two tiers and
 * the guard existed at exactly one, so six were unguarded.  None of them contains the word `CLV`,
 * `peel` or `felsenstein` — they were found by grepping the *arithmetic*.  Routing every site
 * through here makes the guard total BY CONSTRUCTION.
 *
 * ## ⛔ Spellings are byte-pinned, deliberately NOT merged
 *
 * `√(π_j/π_i)·s` and `U[i][k]/√π_i` ... `U[j][k]·√π_j` are mathematically identical and differ in
 * IEEE.  Both are live with years of goldens behind them, so each exported function is pinned to
 * its historical callers rather than unified — merging would re-baseline one family.
 *
 * ## ⛔ What this module does NOT claim to fix
 *
 * Only the TRANSITION MATRIX.  `doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md`
 * measured that at tiny `π` the damage is already in `P_sym` itself: the F81/Poisson generator's
 * symmetrised `S` has only 2 distinct eigenvalues of 20, so the eigensolver returns an arbitrary
 * basis of the 19-fold degenerate eigenspace and the true tiny entry is reconstructed by
 * cancellation of O(1) summands.  The EIGENVECTORS are therefore untrustworthy at tiny `π`, and the
 * Holmes-Rubin E-step consumes them directly for `Ot`/`It`/`N_ij`.  Those statistics are
 * DEFERRED-BY-NAME: they feed a block-Gibbs PROPOSAL whose reverse-E-step MH firewall makes any
 * deterministic occupancy statistic DB-correct (quality affects mixing only, never the stationary
 * law).  The transition matrix is the one quantity that must be a PROBABILITY.
 */

import { Real, Util } from './mathutil';
import { expmPade13 } from './timetree/expm';

/**
 * The `π`-conditioning floor.  DERIVED, not chosen: the de-symmetrisation amplifies `P_sym`'s fixed
 * absolute round-off `ε ≈ 1e-16` by `1/√π_min`; requiring the resulting absolute error in `P` to
 * stay under `1e-9` — far below probability scale — gives `√π_min > 1e-7`, i.e. `π_min > 1e-14`.
 *
 * ⚠ The pre-existing guards tested `π_i > 0`, which catches `π` EXACTLY zero and nothing else.
 * `π = 3.3e-61` is `> 0`, so `1/√π = 1.7e30` passed straight through.
 *
 * Every real model sits orders of magnitude above this floor (LG08's smallest `π` is ~0.01), so the
 * guarded arm is unreachable for them and this is byte-neutral for every currently-working run.
 *
 * MUST equal `rust/src/numerics/desym.rs PI_COND_FLOOR` — the two tiers have to agree on which
 * runs take the guarded arm, or the same model silently diverges across the wasm boundary.
 */
export const PI_COND_FLOOR: Real = 1e-14;

/**
 * **THE predicate.**  `true` iff some finite `π_i` is below {@link PI_COND_FLOOR}, i.e. the `√π`
 * de-symmetrisation would amplify `P_sym`'s absolute round-off past usability.
 *
 * The test is on the MINIMUM `π` because the amplification factor is `1/√π_min`.  A non-positive or
 * non-finite `π_i` is deliberately NOT caught here: that is a different defect (a corrupt
 * equilibrium), it is rejected by the callers that can, and rerouting it here would mask it.
 */
export function piIllConditioned(pi: readonly Real[]): boolean {
  for (const p of pi) if (Number.isFinite(p) && p < PI_COND_FLOOR) return true;
  return false;
}

/**
 * `exp(Q·t)` by scaling-and-squaring Padé-13 **on `Q` directly** — the route that is relatively
 * accurate at every `π_min`, because its interior is pure `+,−,*,/` with no `1/√π` anywhere and no
 * eigenbasis to be degenerate.
 *
 * Measured worst relative error against an 80-digit mpmath reference on a 20-state CAT/F81
 * generator at `t = 0.1`: `9.8e-16` at `π_min = 3.6e-62`, where the eigensolve is `5.6e+16` wrong.
 *
 * Uses the SHARED `ts/timetree/expm.ts expmPade13`, which is op-order-identical to Rust
 * `numerics/matexp_pade.rs expm_pade13` by construction (`[[fsa-distance-expm-shared-pade]]`), so
 * the guarded arm agrees across the wasm boundary too.
 */
export function expQtPade(Q: readonly Real[][], t: Real): Real[][] {
  const n = Q.length;
  const scaled: Real[][] = Array.from({ length: n }, (_u, i) =>
    Array.from({ length: n }, (_v, j) => Q[i][j] * t));
  return expmPade13(scaled);
}

/**
 * **SPELLING R (the RATIO form)** — `P_ab = √(π_b/π_a) · Σ_k U[a][k]·U[b][k]·e^{λ_k t}`, **with the
 * {@link piIllConditioned} guard**: ill-conditioned `π` bypasses the eigensolve entirely and
 * exponentiates `Q·t` with {@link expQtPade}.
 *
 * ⛔ The well-conditioned arm is BYTE-PINNED to the two hand-written expressions it replaces
 * (`substmodels/holmes-rubin.ts` `holmesRubinEStep` and `prepClass`): same `Util.exp`, same
 * accumulation order, same `Math.sqrt(pi[b] / pi[a]) * s` factor.  It is also the same spelling the
 * Rust `desym_exp_ratio_rowmajor` uses, so the wasm and pure-TS E-steps stay comparable.
 */
export function desymExpRatio(
  Q: readonly Real[][],
  pi: readonly Real[],
  U: readonly Real[][],
  lam: readonly Real[],
  A: number,
  t: Real,
): Real[][] {
  // ILL-CONDITIONED π (task #189): `√(π_b/π_a)` with a tiny `π_a` amplifies `P_sym`'s fixed
  // absolute round-off into entries far outside [0,1].  Exponentiate `Q·t` directly instead.
  if (piIllConditioned(pi)) return expQtPade(Q, t);
  return Array.from({ length: A }, (_u, a) => Array.from({ length: A }, (_v, b) => {
    let s = 0;
    for (let k = 0; k < A; k++) s += U[a][k] * U[b][k] * Util.exp(lam[k] * t);
    return Math.sqrt(pi[b] / pi[a]) * s;
  }));
}

/**
 * **SPELLING V (the EIGENVECTOR form)** — de-symmetrise the eigenbasis ONCE instead of every
 * `exp(Q·t)`: `V = D^{−½}U`, `Vinv = Uᵀ D^{½}` (`= V⁻¹` because `U` is orthogonal), so
 * `exp(Q·t) = V·diag(e^{λt})·Vinv`.
 *
 * ⛔ BYTE-PINNED to `submat.ts DenseRateMatrix.ensureEig` — the mathjs fallback used when the
 * Rust/WASM reversible `exp` is unavailable (fresh checkout, browser pre-init).  Carries NO guard:
 * the caller must consult {@link piIllConditioned} and decline to build the eigendecomposition at
 * all, because its own `exp` fallback (`math.expm`, a Padé) is then the correct route and it owns
 * that branch.
 */
export function desymEigenbasis(
  U: readonly Real[][],
  sq: readonly Real[],
  n: number,
): { V: Real[][]; Vinv: Real[][] } {
  const V: Real[][] = Array.from({ length: n }, (_u, i) =>
    Array.from({ length: n }, (_v, k) => U[i][k] / sq[i]));
  const Vinv: Real[][] = Array.from({ length: n }, (_u, k) =>
    Array.from({ length: n }, (_v, j) => U[j][k] * sq[j]));
  return { V, Vinv };
}
