# LaTeX-amendment proposal — branch-site ω (the two-ratio branch model), `\secref{branchmodel}`

**Status:** PROPOSED, awaiting approval. Code + tests + DB gate are SHIPPED (the algorithm is the
published PAML two-ratio branch model; per the code-first-for-published-external-models precedent of
Goldman-Yang / codon-site-ω / RASER). Only the `substitution.tex` spec section + `refs.bib` entries
below are gated.

**Governance note.** `doc/tex/substitution.tex` currently holds the codon-site-ω (`\secref{codonsiteomega}`)
and RASER (`\secref{raser}`/`\secref{raserpersite}`) sections, added this session under Ian's
"parallel latex mini-files" grant for the S0/S1 substitution-axis fan-out. Branch-site ω is F2.12 (a
new roadmap item beyond that fan-out), so this proposal exists in case the grant does not automatically
extend to it. If Ian confirms the substitution-appendix is exempted like `phylodynamics.tex`, the
section below is applied directly; otherwise this is the per-change proposal.

## 1. Insertion point

In `doc/tex/substitution.tex`, append after the end of `\secref{raserpersite}` (the last subsection).
It is a new `\subsection` under the existing `\section{Substitution-axis plugins for viral/pathogen
analysis}` (`\seclabel{substplugins}`).

## 2. New section text (house style)

```latex
\subsection{Branch-specific selection: the two-ratio branch model}
\seclabel{branchmodel}

Positive selection on a SPECIFIC LINEAGE (a variant-of-concern stem, a host-shift branch) is
detected by letting the codon $dN/dS$ ratio $\omega$ vary by BRANCH rather than by site.  The tree
branches are partitioned into $C$ classes by a fixed assignment $\kappa:\;\text{branch}\to\{1,\dots,C\}$
(the PAML two-ratio model: $C=2$, a FOREGROUND clade or edge vs the BACKGROUND remainder), each class
a GY94 generator $\qsingleclass{c}=\mathbf{Q}(\omega_c)$ (\eqref{eq:gy94omega} at $\omega_c$, sharing
$\kappa$ and the codon equilibrium $\eqm$).  Unlike the per-column mixtures of \secref{codonsiteomega},
this is a per-BRANCH assignment: the substitution factor is the ORDINARY Felsenstein pruning
($\columnprob$, \secref{felsenstein}) in which branch $b$ contributes its class's transition matrix
$\exp(\qsingleclass{\kappa(b)}\,t_b)$:
\begin{equation}
\log L_{\mathrm{sub}} = \sum_{c}\log\columnprob\big(c \mid \{\exp(\qsingleclass{\kappa(b)} t_b)\}_b,\,\eqm\big).
\eqnlabel{branchmodellik}
\end{equation}
Because every class generator $\qsingleclass{c}=\mathbf{Q}(\omega_c)$ is reversible with respect to the
SAME equilibrium $\eqm$ ($\mathbf{Q}_{ij}=\eqm_j s_{ij}$ with $s$ symmetric, and unit-rate
normalisation rescales all rates uniformly, preserving reversibility), the pulley principle holds
branch-by-branch, so \eqref{eq:branchmodellik} is ROOT-INDEPENDENT even though its per-branch
generators differ.  Each $\omega_c$ carries a $\mathrm{Gamma}$ prior and a multiplicative log-space
random-walk Metropolis slide.  A foreground posterior $\omega_{\mathrm{fg}}>1$ is evidence of positive
selection on that lineage.

At $C=1$ (all branches one class) \eqref{eq:branchmodellik} reduces EXACTLY to the single-$\omega$
Goldman-Yang M0 substitution factor of \secref{codonsiteomega} --- a bit-checked reduction; the
degenerate two-class case $\omega_0=\omega_1$ likewise collapses to M0 (the load-bearing check on the
per-branch class dispatch).  The full BRANCH-SITE model \cite{ZhangNielsenYang2005} --- in which
foreground branches additionally let a FRACTION of sites carry $\omega>1$ (a site$\times$branch
mixture composing this per-branch assignment with the per-site allocation of \secref{codonsiteomega})
--- is a named later increment.  \cite{YangNielsen1998,KosakovskyPondEtAl2011}
```

## 3. New `refs.bib` entries (verified absent)

```bibtex
@article{YangNielsen1998,
  author  = {Yang, Ziheng and Nielsen, Rasmus},
  title   = {Synonymous and Nonsynonymous Rate Variation in Nuclear Genes of Mammals},
  journal = {Journal of Molecular Evolution}, volume = {46}, number = {4}, pages = {409--418}, year = {1998},
}
@article{ZhangNielsenYang2005,
  author  = {Zhang, Jianzhi and Nielsen, Rasmus and Yang, Ziheng},
  title   = {Evaluation of an Improved Branch-Site Likelihood Method for Detecting Positive Selection at the Molecular Level},
  journal = {Molecular Biology and Evolution}, volume = {22}, number = {12}, pages = {2472--2479}, year = {2005},
}
@article{KosakovskyPondEtAl2011,
  author  = {Kosakovsky Pond, Sergei L. and Murrell, Ben and Fourment, Mathieu and Frost, Simon D. W. and Delport, Wayne and Scheffler, Konrad},
  title   = {A Random Effects Branch-Site Model for Detecting Episodic Diversifying Selection},
  journal = {Molecular Biology and Evolution}, volume = {28}, number = {11}, pages = {3033--3043}, year = {2011},
}
```

(`GoldmanYang1994` already present.)  After the edit, `cd doc/tex && make` must show zero
undefined-citation warnings.

## 4. TS / doc already in place (code-first, matches this spec)

- `ts/substmodels/branch-omega.ts` — `branchOmegaPrior`, `computeLogSubBranchwise`, `branchMaskedPrefels`,
  `foregroundBranchSet` (Route-A per-branch prefels splice). CLI `--branch-omega`.
- Tests `branch-omega.test.ts` (C=1→M0, degenerate-2-class guard, root-independence, foreground
  selector) + `_stat_goldman_yang_branch_omega_db.test.ts` (2-D (ω_bg,ω_fg) grid-vs-MCMC DB gate).
- Docs (CLAUDE.md landmark + cross-ref row, README, roadmap F2.13) reference `\secref{branchmodel}` as
  a forward reference pending this amendment.
