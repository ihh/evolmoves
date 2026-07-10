# `doc/proposals/` — open design & LaTeX-amendment proposals

**What lives here:** design proposals and **LaTeX-amendment proposals** that are
*still open* — awaiting approval, or approved but not yet fully applied to the
code/spec. A proposal argues for a specific change: the exact LaTeX passage to
amend, a new algorithm derivation, a kernel redesign.

**Two kinds, one directory:**
1. **LaTeX-amendment proposals** — the mandatory written proposal before any edit
   to `doc/tex/` (see the "LaTeX is the definitive specification" section of
   `CLAUDE.md`). Must quote the passage, give the new text, justify, and list the
   TypeScript/tests to update.
2. **Design proposals** — derivations, kernel/interface redesigns, and scoping
   docs that are more concrete than a plan (they propose a *specific* change) but
   are not yet realised.

**What does NOT live here:**
- Broad forward-looking plans → `doc/plans/`.
- Empirical investigation results → `doc/findings/`.

## Lifecycle — when a proposal leaves

A proposal moves to `doc/archive/proposals/` once it is resolved:

- **Applied / implemented** — the LaTeX amendment has landed in `doc/tex/`, or the
  designed change has shipped in code. (Most `*-latex-amendment.md` files for
  shipped features belong in the archive — keep only the *unapplied* ones here.)
- **Retracted** — the proposal was withdrawn. Rename to `*.RETRACTED.md` and move.
- **Superseded** — a later proposal replaced it; move the old one and cross-link.

When you move a proposal, fix its in-repo path references. If it was a LaTeX
amendment, the archived copy is the historical record of *why* the spec reads the
way it does — keep it findable from `CLAUDE.md` where that feature is described.

> Note: the phylodynamics and substitution appendices have a **standing
> exemption** (spec sections may be added without a per-change proposal, provided
> they live in the quarantined `doc/tex/phylodynamics.tex` / `substitution.tex`).
> See `CLAUDE.md`. Those build-outs still leave a design record here or in
> `doc/findings/` and archive it when the appendix is reviewed.

See the "Doc-hierarchy taxonomy" note in `CLAUDE.md` for the cross-directory
summary.
