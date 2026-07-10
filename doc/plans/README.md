# `doc/plans/` — active plans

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
dangles. Update the `doc/plans/competitive-platform-roadmap.md` §0bis audit
table in the same change if the completed plan flips a feature status.

## Living exceptions (stay here even though never "done")

- `competitive-platform-roadmap.md` — the master audit table; a living document,
  never archived.
- The per-tier port plans (`rust-port.md`, `webgpu-port.md`, `jax-port.md`) and
  `experimental-plan.md` — long-lived planning surfaces with a standing backlog.

See the "Doc-hierarchy taxonomy" note in `CLAUDE.md` for the one-paragraph
version of this policy across all four directories.
