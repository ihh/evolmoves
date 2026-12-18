# `doc/plans/` — active plans

★ **START AT [`TODO.md`](TODO.md)** — the one consolidated index of what is outstanding, across
this directory, `doc/proposals/`, the roadmap, the GitHub issues and the port-debt register.  It
also marks which plan files here are FINISHED and awaiting archiving.


**What lives here:** forward-looking plans for work that is *intended or in
progress but not yet finished*. A plan says "here is what we are going to build
and how". Roadmaps and multi-increment build-outs live here while any increment
is still open.

**What does NOT live here:**
- Design *proposals* and LaTeX-amendment proposals → `doc/proposals/`.
- Empirical investigation write-ups / benchmark results → `doc/findings/`.
- Methodology and "how we work" guides → `doc/` root.

## Lifecycle — when a plan leaves

Move a plan to `doc/archive/` **as soon as its work has fully shipped** (or the
plan is abandoned/superseded). Don't let completed plans pile up here — a reader
scanning `doc/plans/` should see only live work.

- **Fully shipped** → `git mv` to `doc/archive/`.
- **Superseded by a newer plan** → move the old one to `doc/archive/` and have
  the new plan reference it.
- **Partially done, active "NEXT"/"deferred" items remain** → KEEP here.
- **`*-kickoff.md` / `*-handoff.md`** — a kickoff/handoff for *completed* work
  belongs in `doc/archive/`; keep it here only while it is still the live
  tracking doc for open work.

When you move a plan, **fix its in-repo path references** (grep for the old
path across `doc/`, `CLAUDE.md`, `README.md`, and code comments) so nothing
dangles. Update the `doc/plans/roadmap.md` §2 feature-status matrix in the same
change if the completed plan flips a feature status.

## Living exceptions (stay here even though never "done")

- `roadmap.md` — the single forward-looking roadmap + §2 feature-status matrix; a
  living document, never archived (supersedes the archived `competitive-platform-roadmap.md`).
- The per-tier port plans (`rust-port.md`, `webgpu-port.md`, `jax-port.md`) and
  `experimental-plan.md` — long-lived planning surfaces with a standing backlog.

## Named plans worth calling out

- ★ **`rust-endgame.md` — ACTIVE (opened 2026-11-21), the current headline programme.** The
  authoritative map from HEAD to the all-Rust version: retire the TypeScript MCMC kernel and CLI,
  make Rust the executable spec, repoint the (still-TypeScript) web UI at the wasm engine, with
  **no capability losses**. Start at its §6 (ordering) and §8 (the T-20 owner-decision register).
- ⛔ **`rust-port-ts-retirement.md` — SUPERSEDED 2026-11-22 by `rust-endgame.md`. Do not follow it
  as a plan.** Retained for its measurement trail and per-finding dispositions, which live findings
  and CLAUDE.md landmarks still cite; it carries a banner naming its drifted claims.
  ⚠ **Its archive move is deliberately deferred, not forgotten:** per the lifecycle rule above a
  superseded plan graduates to `doc/archive/`, but that `git mv` + reference-repointing **is**
  `rust-endgame.md`'s increment **W10-4c** (Phase E), so it is executed there — as one change with
  the reference fixes — rather than early and in two halves.

See the "Doc-hierarchy taxonomy" note in `CLAUDE.md` for the one-paragraph
version of this policy across all four directories.
