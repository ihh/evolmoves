# `doc/archive/` — completed, retracted & superseded docs

**What lives here:** the graveyard / historical record. Docs whose work is *done*
(or abandoned) but which are worth keeping for provenance:

- **Completed plans** — a `doc/plans/` doc whose work has fully shipped.
- **Handoff / kickoff docs** for finished efforts.
- **Applied, retracted, or superseded proposals** → `doc/archive/proposals/`.

`doc/archive/proposals/` specifically holds resolved design and LaTeX-amendment
proposals. An archived LaTeX amendment is the record of *why* `doc/tex/` reads the
way it does; keep it findable from the `CLAUDE.md` entry for that feature.

**What does NOT belong here:**
- Anything still active → `doc/plans/` or `doc/proposals/`.
- Investigation results / benchmarks → `doc/findings/` (those are a lab notebook,
  not an archive; they stay put even when a later finding supersedes them).

## Conventions

- Preserve the original filename when archiving (so old references resolve after a
  path prefix fix). Retracted docs may be renamed `*.RETRACTED.md`.
- Prefer `git mv` so history follows the file.
- After moving a doc *into* the archive, grep `doc/`, `CLAUDE.md`, `README.md`, and
  code comments for the old path and update the references.

This directory only grows — nothing "graduates" out of the archive.

See the "Doc-hierarchy taxonomy" note in `CLAUDE.md` for the cross-directory
summary.
