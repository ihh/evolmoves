# Proposed LaTeX amendment — the indel-rate domain is a VALIDITY CONDITION on input, not a repairable one

Status: PROPOSED (Ian approved raising it, 2026-12-14).  Scope: ONE sentence in `\secref{paramprior}`.

## 1. The passages

`main.tex:3866-3870` (`\secref{paramprior}`):

    The indel parameters are given priors
    \begin{eqnarray*}
        \insrate & \sim & \mbox{Exp}(\treehyper) \\
        \insrate / \delrate & \sim & \uniform(0,1) \\
        \fragext & \sim & \uniform(0,1)
    \end{eqnarray*}

`main.tex:3877-3882` (`\secref{indelparam}`) already states the construction:

    ... the decorrelated axes $\kappa = \insrate / \delrate$ ... leaves the parameter in
    its natural domain by construction: $\kappa, \fragext \in (0,1)$ (hence
    $\insrate < \delrate$) are never violated, so no proposal is rejected for leaving support.

`main.tex:2373` states the domain: "for all $\ell \geq 0$ on the domain $0 < \insrate < \delrate$".

## 2. The gap

The spec covers SAMPLED indel parameters completely: the $\kappa$ parameterisation makes
$\insrate < \delrate$ hold BY CONSTRUCTION, which is the right design and needs no change.

It says nothing about a CONFIGURATION (a model file) that supplies $\insrate \ge \delrate$
directly.  At $\insrate \ge \delrate$ the TKF equilibrium length law $\propto (\insrate/\delrate)^n$
is improper (uniform over all $n$, infinite mean), so such a configuration does not define
the target distribution at all.

## 3. Proposed amendment

Append to `\secref{paramprior}`, after the indel prior display:

    The support $\insrate < \delrate$ is a condition for the TKF equilibrium length
    distribution of \secref{tkfeqmlen} to be proper; a configuration supplying
    $\insrate \ge \delrate$ therefore specifies no target distribution and is REFUSED,
    never repaired.  (The moves of \secref{indelparam} cannot reach that boundary, by
    the $\kappa \in (0,1)$ construction stated there.)

## 4. What the code must change to match

MEASURED, 2026-12-14:

- `rust/src/bin/evolmoves/model.rs:117,122` and `rust/src/io/mod.rs:647,654` carry
  `if lambda >= mu { mu = lambda * 1.1 }` — a SILENT rewrite of a user-supplied parameter,
  with a magic multiplier.  Faithful port of TS `build-run.ts:179-192`.
- CONSEQUENCE: all NINE shipped model files declare `insrate: 0.01, delrate: 0.01`
  (lg, ecm-rest, lg-c10..c60, prot1-4).  In EVERY one the declared `delrate` is discarded and
  replaced by 0.011.  `delrate` is a dead parameter across the whole fixture corpus; nothing warns.
- Zero model files have lambda<mu, so no fixture survives a refusal as-is.
- Cross-tier exposure: 16 `native-cli-*` suites spawn the TS CLI with an affected model;
  4 `engine-logsub-parity` references; 17 golden cells.
- Per the owner's rule (2026-12-14): mark as a TS defect fixed in Rust; but since removing the
  clamp breaks TS/Rust equivalence on every fixture, TS must be fixed in the same change.

## 5. Not proposed here

The clamp AUDIT (37 `.clamp(` + 161 `.max/.min` floor sites) is a separate item; most are
adaptive proposal widths (DB-neutral).  This proposal covers only the indel-rate domain.
