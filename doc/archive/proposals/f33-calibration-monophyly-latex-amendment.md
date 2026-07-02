# Proposed LaTeX amendment — F3.3 node-age calibrations + monophyly constraints (`\secref{nodecalibration}`)

**Status:** PROPOSAL — awaiting approval before any `doc/tex/` edit (per CLAUDE.md).
**Date:** 2026-07-01.  **Task:** #24 (F3.3).

This realises the two F3.3 items — **node-age (MRCA) calibration densities** and
**monophyly constraints** — which `\secref{calibration}` currently only *names*. It fills
a genuine placeholder: monophyly appears exactly once in the whole 8072-line spec, as a
parenthetical with no equation, indicator, or move; the calibration density is named
("lognormal or offset-gamma") with no formula or parameterisation.

---

## 1. Exact passages to change

### 1a. Revise item (2) of `\secref{calibration}` (main.tex L4752–4754)

**Current:**
```latex
\item a {\em node-age prior} on the age of at least one specified most-recent
  common ancestor (lognormal or offset-gamma; monophyly of the calibrated clade
  enforced at proposal construction, not acceptance);
```
**Proposed:**
```latex
\item a {\em node-age prior} on the age of at least one specified most-recent
  common ancestor, with that clade simultaneously constrained monophyletic
  (\secref{nodecalibration});
```
*Why:* the current parenthetical asserts monophyly is "enforced at proposal
construction, not acceptance". The shipped enforcement seam (the `isValidHistory`
topology-validity hook, whose doc already names "F3.3 calibration nodes … monophyly /
clade constraints") is an **accept-step validity predicate**, which is the correctness-
first v1 (the indicator cancels in every finite Hastings ratio; see §2). Support-
restricting *proposal-construction* enforcement is a mixing optimisation, deferred. The
new subsection states this precisely; the revised item just points to it and drops the
premature mechanism claim. It also drops "(lognormal or offset-gamma)" in favour of the
full family list specced in §2.

### 1b. Add a new subsection after `\secref{calibration}` (insert at main.tex L4763, before `\secref{likelihoodinvariance}`)

Full new text in §2 below.

### 1c. Add four bibliography entries to `doc/tex/refs.bib`

Full BibTeX in §3 below.

---

## 2. New subsection — full text

```latex
\subsection{Node-age calibrations and monophyly constraints}
\seclabel{nodecalibration}

\providecommand{\mrca}{\mathrm{MRCA}}
\providecommand{\calset}{S}
\providecommand{\caloffset}{o}
\providecommand{\monoindicator}{\mathbb{1}_{\mathrm{mono}}}

This subsection realises calibration-mandate source (2) of \secref{calibration}: a prior
density on the age of a named divergence, together with the monophyly constraint that
makes that divergence a well-defined node.  Both are composable plugin terms
(\secref{timetreeprior}); neither owns the tree-prior factor, and both reuse the Mode-2
moves of \secref{timetreemoves} unchanged.

\paragraph{Monophyly constraint.}
A constraint names a taxon (leaf) set $\calset$ and requires $\calset$ to be {\em
monophyletic}: some node $m$ has $\leaves(m)=\calset$ exactly (all of $\calset$, nothing
outside it).  Write the hard indicator
\begin{equation}
\monoindicator(\calset;\tree) =
  \begin{cases} 1 & \text{if } \exists\, m \text{ with } \leaves(m)=\calset,\\[2pt]
                0 & \text{otherwise,}\end{cases}
\eqnlabel{monophyly}
\end{equation}
and let $\mrca(\calset)$ denote that node $m$ when it exists (the most-recent common
ancestor of $\calset$).  A set of constraints must be mutually {\em compatible} (the
taxon sets pairwise nested or disjoint) for the constrained tree space to be non-empty;
this and the initial tree's conformity are checked once at start of run.  The constraint
enters the target multiplicatively, restricting the tree-prior support to
$\prob{\tree,\{\nodeage_n\}}\prod_{\calset}\monoindicator(\calset;\tree)$.  Because MCMC
evaluates only {\em ratios} of the target between the current and proposed states, the
normalising constant (the tree-prior mass on the constrained space) is never needed: a
proposal that breaks a required clade has indicator $0$ and is rejected, and a move
between two conforming states has indicator $1/1$, which cancels.  {\em v1} enforces the
indicator as a validity predicate at the accept step (it never appears in a finite
Hastings ratio); restricting a topology proposal's attachment support $\bvalid$
(\secref{timevalidspr}) to clade-preserving edges --- the same support-filtering used for
time-validity --- is a mixing refinement deferred to a later increment.

\paragraph{Node-age calibration density.}
For a monophyletic calibrated set $\calset$ with $m=\mrca(\calset)$, a calibration places
a prior density on the age $\nodeage_m$.  Following the standard offset-plus-family
parameterisation \cite{YangRannala2006}, a hard minimum $\caloffset\ge 0$ (e.g.\ a fossil
bound) shifts a base family $g(\cdot\mid\theta)$ supported on $[0,\infty)$:
\begin{equation}
\log\prob{\nodeage_m\mid\caloffset,\theta} =
  \begin{cases} \log g\!\left(\nodeage_m-\caloffset\mid\theta\right) & \nodeage_m\ge\caloffset,\\[2pt]
                -\infty & \nodeage_m<\caloffset,\end{cases}
\eqnlabel{nodeagecalibration}
\end{equation}
with $g$ one of lognormal $(M,S)$, exponential (mean $\mu$), gamma (shape $\alpha$, rate
$\beta$), or uniform $(0,w)$ (so $\nodeage_m\in[\caloffset,\caloffset+w]$); a normal
(mean, sd) family is also offered for a symmetric secondary calibration, with the offset
absorbed into the mean and no hard floor.  The calibration on $\calset$ {\em implies} the
monophyly constraint \eqref{eq:monophyly} on $\calset$: were $\calset$ not a clade,
$\mrca(\calset)$ would be the ancestor of the smallest clade {\em containing} $\calset$
--- a larger, topology-dependent node --- so $\nodeage_m$ would not name the intended
divergence.  The term reads $\nodeage_m$ from the node-time state, adds
\eqref{eq:nodeagecalibration} to the target, and declares itself a time-scale source,
satisfying the mandate of \secref{calibration}.

\paragraph{Composition, and a documented approximation.}
The calibration density composes multiplicatively with the genealogy prior
(\secref{coalescent}, \secref{yuleprior}, \secref{bdpriors}):
$\prob{\tree,\{\nodeage_n\}\mid\cdot}\cdot\prod_k
\prob{\nodeage_{m_k}\mid\caloffset_k,\theta_k}$.  This {\em double-counts} the calibrated
age against the tree prior's own marginal on $\nodeage_{m_k}$ --- the induced marginal is
the product of the two, not the user's density \cite{HeledDrummond2012}.  The exact
remedy (the {\em calibrated} Yule / birth-death prior of \cite{HeledDrummond2012}:
condition the tree process on the calibrated clade age and set that node's marginal to
the user's density) requires the conditional reconstructed-tree densities and
ranked-history counts; it is deferred, sharing the conditioned-tree machinery of the
fossilised birth-death (\secref{bdpriors}).  {\em v1} ships the naive multiplicative form;
the bias is mildest under the constant-size coalescent (\secref{coalescent}), the
recommended default when a single calibration is combined with an estimated tree prior.
The Mode-2 moves of \secref{timetreemoves} are reused unchanged --- the density enters
their generic target ratio automatically, with no added Jacobian; a tight hard bound
mixes poorly under the multiplicative time-scaling moves (which ignore it), so a
window-clamped calibration-aware slide is a further deferred refinement.  The calibration
prior is validated by simulation-based calibration \cite{HeledDrummond2012,Hohna2016}.
```

*(Engineering note, not in the LaTeX: the `isValidHistory` hook — the accept-step
predicate above — sees only the `History` topology, not the node-age state, which is
exactly right: monophyly is a pure topology predicate, while the age bound
`\eqref{eq:nodeagecalibration}` is scored through `logProb`, which reads the node times.)*

---

## 3. New `refs.bib` entries

```bibtex
@article{YangRannala2006,
  author  = {Yang, Ziheng and Rannala, Bruce},
  title   = {Bayesian Estimation of Species Divergence Times Under a Molecular Clock Using Multiple Fossil Calibrations with Soft Bounds},
  journal = {Molecular Biology and Evolution},
  volume  = {23}, number = {1}, pages = {212--226}, year = {2006},
}
@article{HeledDrummond2012,
  author  = {Heled, Joseph and Drummond, Alexei J.},
  title   = {Calibrated Tree Priors for Relaxed Phylogenetics and Divergence Time Estimation},
  journal = {Systematic Biology},
  volume  = {61}, number = {1}, pages = {138--149}, year = {2012},
}
@article{Hohna2016,
  author  = {H{\"o}hna, Sebastian and Landis, Michael J. and Heath, Tracy A. and Boussau, Bastien and Lartillot, Nicolas and Moore, Brian R. and Huelsenbeck, John P. and Ronquist, Fredrik},
  title   = {{RevBayes}: {Bayesian} Phylogenetic Inference Using Graphical Models and an Interactive Model-Specification Language},
  journal = {Systematic Biology},
  volume  = {65}, number = {4}, pages = {726--736}, year = {2016},
}
@article{Bouckaert2014,
  author  = {Bouckaert, Remco and Heled, Joseph and K{\"u}hnert, Denise and Vaughan, Tim and Wu, Chieh-Hsi and Xie, Dong and Suchard, Marc A. and Rambaut, Andrew and Drummond, Alexei J.},
  title   = {{BEAST 2}: A Software Platform for {Bayesian} Evolutionary Analysis},
  journal = {PLoS Computational Biology},
  volume  = {10}, number = {4}, pages = {e1003537}, year = {2014},
}
```
*(`Bouckaert2014` is included for the MRCAPrior engineering pattern; if the final text
does not `\cite` it, it will be dropped to avoid an unused-entry warning.)*

---

## 4. Why this change is necessary

- **Fills a real placeholder.** `\secref{calibration}` mandates a node-age prior as
  calibration source (2) but never specifies its density or how monophyly is realised.
  F3.3 cannot be implemented spec-faithfully until the spec states the offset+family
  density `\eqref{eq:nodeagecalibration}` and the monophyly indicator
  `\eqref{eq:monophyly}`.
- **Corrects an over-committed parenthetical.** "monophyly … enforced at proposal
  construction, not acceptance" prescribes an implementation (support-restricted
  proposals) that v1 does not do and that is a pure mixing optimisation; the correctness
  argument (indicator cancels / rejects) is accept-step. Leaving the claim unamended
  would make the shipped `isValidHistory`-based v1 *contradict* the spec.
- **Names the Heled–Drummond approximation** rather than shipping it silently — required
  by the project's don't-silently-reduce-scope rule. The naive multiplicative
  composition is the tractable v1; the calibrated-tree-prior correction is a named,
  cited, deferred v2 that reuses the conditioned-tree machinery already owed to FBD.

## 5. TypeScript / test / doc impact (implemented AFTER approval, to match the new spec)

- **`ts/tree.ts`** — new `mrca(leafSet, tree, root)` and `isMonophyletic(leafSet, tree, root)`
  (built from the existing `Descendants` / `Leaves` / `Parent`; the MRCA of `S` is the
  deepest node whose leaf-descendant set ⊇ `S`, and `isMonophyletic` tests
  `Leaves(mrca) === S` exactly). Unit-tested against hand fixtures.
- **`ts/timetree/calibration.ts`** (new, sibling of `yule.ts`) — `nodeAgeCalibrationTerm({ taxa, offset, family, params })`:
  an additive `LogTargetTerm` (NOT `ownsTreePrior`), `providesTimeCalibration: true`;
  `logProb` scores `\eqref{eq:nodeagecalibration}` at `t_MRCA(S)`; `isValidHistory`
  enforces `S`-monophyly (a calibration binds its clade monophyletic). Plus a standalone
  `monophylyConstraintTerm({ taxa })` (`logProb → 0`, `isValidHistory` only) for a
  constraint without a date. Density families = the five in `\eqref{eq:nodeagecalibration}`
  (reuse the `logGammaDensity` / `rootAgeLogPrior` idioms).
- **`ts/term-codec.ts`** — `nodeAgeCalibration` + `monophyly` spec variants + builders.
- **CLI (`ts/cli/evolmoves.ts`, `ts/options-spec.ts`)** — `--calibrate` / `--constraint`
  flags (taxon list + offset + family + params), parsed in the Mode-2 block alongside the
  genealogy prior; start-of-run compatibility + initial-tree-conformity check (abort with a
  clear message if the seed tree violates a constraint or constraints are incompatible).
- **Tests** — `mrca`/`isMonophyletic` unit tests; calibration-density unit tests (each
  family + offset floor + `−∞` below offset); an `isValidHistory` force-reject test
  (topology move breaking a required clade → rejected, chain holds); and a **generative
  SBC** for the calibration density reusing `__test_helpers__/tree-prior-sbc.ts` (a
  node-age calibration is directly SBC-able — draw truth, resample, rank the calibrated
  age's implied parameter), matching the closing SBC line of the spec.
- **Docs** — CLAUDE.md landmark + roadmap F3 row (F3.3 shipped); plugin-author-guide note
  if the calibration term becomes a reusable "additive constraint + density" exemplar.

## 6. Deferred (named, not dropped)

- The **Heled–Drummond calibrated-tree-prior correction** (exact induced marginal) — v2,
  shares conditioned-tree machinery with FBD and the generative-SBC simulator.
- **Support-restricting (proposal-construction) monophyly** and **window-clamped
  calibration-aware node slides** — mixing optimisations over the correct accept-step v1.
- **Tip-dating (F3.5)** — mandate source (1); its own increment.
