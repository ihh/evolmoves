# `doc/findings/` — investigation results

**What lives here:** empirical write-ups — the project's lab notebook. A finding
records the *result of an investigation*: a benchmark, a convergence study, a
derivation cross-check, a bug post-mortem, a screen of hyperparameters. It is a
dated snapshot of what we learned.

Typical contents: `*-2026-06-14.md` benchmark/screen results, MCMC-diagnostic
conclusions, derivation reviews (`math-review-*.md`), calibration/SBC findings.

**What does NOT live here:**
- Plans for future work → `doc/plans/`.
- Proposals for a specific change → `doc/proposals/`.
- Reusable methodology ("how to run a diagnostic") → `doc/` root guides.

## Lifecycle — findings STAY

Unlike plans and proposals, findings are **not** moved to `doc/archive/` when
they age. They are a historical record and remain here even after a later finding
supersedes them — the point of a lab notebook is that old entries stay readable.
If a finding is superseded, add a one-line pointer at its top to the newer one
rather than moving or deleting it.

## Conventions

- **Date-stamp the filename** (`topic-YYYY-MM-DD.md`) when the finding is a
  point-in-time result, so the timeline is legible at a glance.
- If a finding's conclusion changes durable project behaviour, also record the
  takeaway in `CLAUDE.md` / agent memory — the finding is the evidence, `CLAUDE.md`
  is the standing summary.

See the "Doc-hierarchy taxonomy" note in `CLAUDE.md` for the cross-directory
summary.
