# LaTeX amendment proposal — reattachMTM pendant sub-proposal: state-dependent logNormal multiplier

**Status:** APPLIED (Ian approved 2026-07-14; the amendment is in `doc/tex/main.tex` `\secref{timingwrapper}`, build clean).  **Scope:** `doc/tex/main.tex`, `\secref{timingwrapper}`
(the undated Mode-1 wrapper paragraph only).  This is the strictly-protected main body — proposing
before editing, per CLAUDE.md.

## Why

The reattachMTM pendant sub-proposal was a fixed-rate `Exp(rate)` draw whose `rate` defaulted to
`1/mean-initial-branch-length` — a run constant baked from the **initial** history.  On a
checkpoint/resume the resumed "initial" history is the **evolved checkpoint**, so the rate (and thus
the whole proposal) drifted, breaking bit-identical continuation.  Ian's directions: do **not** reify
the dependence by persisting the rate in the checkpoint, and do **not** use a current-mean-branch-length
rate (it breaks detailed balance — the reattach reverse/home weight uses one rate for both directions,
but `mean(H) ≠ mean(H')` after the pendant is resampled).  The chosen fix (Ian): a **state-dependent
logNormal multiplier of the current pendant**, `ℓ_mx = ℓ_jx · exp(σ·N(0,1))`, with a data-independent
`σ`.  It is resume-stable (the scale is the restored current pendant; `σ` is a constant, nothing baked
from the initial state) and DB-correct per direction (the home weight `q̃` evaluates the density with the
**proposed-state** pendant `ℓ_mx` as source; the multiplier's inversion symmetry
`log q(a|b) − log q(b|a) = −log a + log b` leaves exactly the `−log ℓ` Jacobian).

The existing algorithm (`\reattachweight`, which takes the scalar forward/reverse-home densities
`q, q̃` "from the timing wrapper") is **unchanged** and already accommodates this — only the wrapper's
concrete `q` and the prose that writes `q` as a function of `ℓ_mx` **alone** need amending.

## Exact passage to change (`\secref{timingwrapper}`, the `\undated\ (Mode 1)` paragraph)

> …the pendant length either {\em inherited} ($\ell_{mx}^k=\ell_{jx}$, $q$ degenerate) or {\em
> resampled} ($\ell_{mx}^k\sim q$, default the branch-length prior of \secref{treeprior} so the
> $\ell_{mx}$ prior cancels and selection is likelihood-driven).  The undated wrapper returns the
> merged length $\ell_{ik}=\ell_{ij}+\ell_{jk}$ and the tuple's proposal density
> $q_k=q(\ell_{mx}^k)/\ell_{ln}$ (pendant proposal over the offset Jacobian
> $\ell_{ln}=d\ell_{lm}/du$; $q$ degenerate $\Rightarrow q_k=1/\ell_{ln}$); the reverse-home density
> $\widetilde q$ is the same form at the present $(u_r,\ell_{jx})$.

## Proposed replacement

> …the pendant length either {\em inherited} ($\ell_{mx}^k=\ell_{jx}$, $q$ degenerate) or {\em
> resampled} by a {\em logNormal multiplier of the current pendant},
> $\ell_{mx}^k=\ell_{jx}\,e^{\sigma z_k}$, $z_k\sim\normaldist(0,1)$ — a state-dependent scale move
> whose proposal density $q(\ell_{mx}^k\mid\ell_{jx})=\lognormal(\ell_{mx}^k;\,\log\ell_{jx},\sigma)$
> carries the multiplier Jacobian, with $\sigma$ a fixed (data-independent) step.  The undated wrapper
> returns the merged length $\ell_{ik}=\ell_{ij}+\ell_{jk}$ and the tuple's proposal density
> $q_k=q(\ell_{mx}^k\mid\ell_{jx})/\ell_{ln}$ (pendant proposal over the offset Jacobian
> $\ell_{ln}=d\ell_{lm}/du$; $q$ degenerate $\Rightarrow q_k=1/\ell_{ln}$); the reverse-home density
> $\widetilde q=q(\ell_{jx}\mid\ell_{mx}^k)/\ell_{ik}$ is the {\em same functional form evaluated in
> the reverse direction} — proposing the present pendant $\ell_{jx}$ from the {\em proposed}-state
> pendant $\ell_{mx}^k$ as source.  Because the multiplier is symmetric under inversion
> ($\log q(a\mid b)-\log q(b\mid a)=\log(b/a)$), the net pendant Hastings contribution is exactly the
> scale-move Jacobian and detailed balance holds; because the scale is the {\em current} pendant and
> $\sigma$ is a constant, the sub-proposal introduces no run constant derived from the initial state
> (a checkpoint/resume continuation is bit-identical).

The `\datedpgamtm\` (Mode-2) paragraph is **unchanged** — the dated wrapper draws the created-edge
clock rates from the UCLN prior, not a pendant multiplier.

## TypeScript / test / doc updates (already applied, pending this approval)

- `ts/mcmc-runner.ts`: `logNormalMultiplierSample` / `logNormalMultiplierLogDensity` +
  `DEFAULT_PENDANT_SIGMA`; `PendantPolicy = 'inherited' | {sigma}`; `undatedWrapper` uses
  `logQ(ℓ_mx, ℓ_jx)` forward and `logQTilde(ℓ_jx, ℓ_mx)` reverse-home; `MCMCConfig.pendantRate` →
  `pendantSigma` (data-independent default, no initial-history derivation).
- CLI `--pendant-rate` → `--pendant-sigma` (`options-spec.ts`, `cli/evolmoves.ts`); threaded through
  `run-analysis.ts`, `replica-mcmc.ts`, `replica-worker.ts`, `moves/core-moves.ts`.
- Tests: `pendant-multiplier-proposal.test.ts` (density normalises, inversion symmetry = Jacobian,
  Gamma-recovery DB); `_stat_db_reattach_mtm` / `_stat_db_batch_reattach` / `batch-reattach-wasm-parity`
  pendant `{rate:3}` → `{sigma:1}`; `mcmc-resume-invariance.test.ts` (straight==resume, all moves);
  `attachment-proposal-golden` / `branch-length-migration-golden` re-baselined.
