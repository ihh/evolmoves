# Proposal: LaTeX amendment for F2.8 — hierarchical linkage across sequence families

_Status: PROPOSAL ONLY — awaiting Ian's approval. No `main.tex` edit made, staged, or committed._
_Written 2026-06-29. Follows the CLAUDE.md spec-process rule (propose → approve → apply LaTeX →
update TS). This amendment is purely **additive**: a new appendix `\section`; it changes no existing
text._

---

## 1. The passages this relates to (quoted from `main.tex`)

### 1a. The single-history target being generalised (NOT modified)

`\subsection{The likelihood function}` / `\seclabel{likelihood}` (line 765), additive log-target,
**lines 838–843**:

```latex
\begin{eqnarray*}
\log\targetdistribution(\history) & = &
  \log\prob{\pairwise,\len,\seq|\tree,\branch,\params}
  + \sum_{t \in \priorterms}
    \log\prob{\history|\hyperparam_t}
\end{eqnarray*}
```

and the per-term-carries-own-state note, **lines 844–853** (terms may carry sampled state, included
in `\history` for the formula).

The new section **generalises** this from one `\history` to a family-indexed collection
`\{\history^{(f)}\}` and does **not** replace it — each per-family factor *is* the existing
`\log\targetdistribution(\history^{(f)})`.

### 1b. Insertion point

A new top-level appendix `\section`, inserted **after the MixDom section** (`\seclabel{mixdom}`,
line 6660, whose last subsection `\seclabel{mixdomtrain}` runs to ~6949) and **before
`\printbibliography`** (line 6950). This matches the established one-section-per-extension pattern
(MixFrag 5612 → TKF-DP 5812 → MixDom 6660 → linkage last) and the MixDom precedent of declaring
section-local symbols via `\providecommand` rather than touching the global preamble (line 6663 ff.).

Proposed label: `\seclabel{linkage}`.

---

## 2. Proposed new section text (full)

> Cross-reference labels to confirm at apply time: `\secref{likelihood}` (confirmed, line 765),
> `\secref{tkfdp}` (the cap-2 coevolution appendix, §5812), and the time-tree section label used in
> mode (b) — confirm the exact `\seclabel` of the F3 time-tree material before applying (the draft
> writes `\secref{timetree}` as a placeholder).

```latex
\section{Hierarchical linkage across sequence families}
\seclabel{linkage}

\providecommand{\nfamilies}{F}
\providecommand{\famindex}{f}
\providecommand{\histcollection}{\boldsymbol{\mathcal{H}}}
\providecommand{\globalparams}{\params^{\mathrm{glob}}}
\providecommand{\localparams}[1]{\params^{\mathrm{loc}}_{#1}}
\providecommand{\linkagespec}{\Lambda}
\providecommand{\sharedtree}{\tree^{\star}}

The single-history target of \secref{likelihood} scores one history
$\history = (\nodeset,\tree,\branch,\len,\pairwise)$.  Many use cases instead
fit one model jointly to a {\em collection} of $\nfamilies$ sequence families
(or loci): cross-family estimation of a coevolutionary coupling, of weakly
identified substitution exchangeabilities or indel rates, or multi-locus
species-tree estimation.  We define a collection target that {\em reuses}
$\targetdistribution$ as its per-family factor.

\paragraph{Collection of histories.}
Let
\[
  \histcollection = \left( \history^{(1)}, \dots, \history^{(\nfamilies)} \right),
  \qquad
  \history^{(\famindex)} =
    \left( \nodeset^{(\famindex)}, \tree^{(\famindex)},
           \branch^{(\famindex)}, \len^{(\famindex)}, \pairwise^{(\famindex)} \right),
\]
be a collection of $\nfamilies$ histories, one per family $\famindex \in \{1,\dots,\nfamilies\}$.
Each $\history^{(\famindex)}$ is a history exactly as in \secref{likelihood}; the only new
structure is the index $\famindex$.

\paragraph{Linkage specification.}
A {\em linkage specification} $\linkagespec$ partitions the model parameters
$\params = (\insrate,\delrate,\fragext,\submat,\eqm)$, together with any
additional sampled state carried by a prior term $t \in \priorterms$, into a
{\em global} block $\globalparams$ shared by every family and a {\em local}
block $\localparams{\famindex}$ private to family $\famindex$:
\[
  \params^{(\famindex)} \;=\; \globalparams \,\uplus\, \localparams{\famindex}
  \qquad \text{for each } \famindex .
\]
$\uplus$ denotes that each scalar/array parameter is assigned to exactly one of
the two blocks by $\linkagespec$.  The family target uses the merged parameter
set $\params^{(\famindex)}$.  Two canonical regimes:
\begin{description}
  \item[(a) Shared parameters, independent trees.]
    $\globalparams$ holds $(\submat,\eqm)$ and the indel rates
    $(\insrate,\delrate,\fragext)$ (and any coupling term, e.g.\ the cap-2
    coevolution coupling of \secref{tkfdp}); $\localparams{\famindex}$ holds each
    family's own tree $\tree^{(\famindex)}$, branch lengths $\branch^{(\famindex)}$,
    and alignment $\pairwise^{(\famindex)}$.  This pools signal for weakly
    identified global parameters across families.
  \item[(b) Shared tree, per-locus parameters.]
    The topology and node order are a single shared tree
    $\sharedtree = \tree^{(1)} = \dots = \tree^{(\nfamilies)}$;
    $\localparams{\famindex}$ holds per-locus rate multipliers / clocks and
    per-locus alignments, while $\globalparams$ holds the shared topology and any
    shared substitution model.  Mode (b) requires the time-tree
    representation of \secref{timetree} when the per-locus quantities are
    clock rates.
\end{description}

\paragraph{Linked log target.}
Under the modelling assumption that the families are mutually independent given
the global parameters, the joint density {\em factorises exactly} over families:
\begin{eqnarray}
\log\prob{\histcollection \mid \hyperparam}
& = &
  \sum_{\famindex=1}^{\nfamilies}
    \log\prob{\pairwise^{(\famindex)},\len^{(\famindex)},\seq^{(\famindex)}
              \mid \tree^{(\famindex)},\branch^{(\famindex)},\params^{(\famindex)}}
\nonumber\\
& & {} +
  \sum_{t \in \priorterms^{\mathrm{loc}}} \;\; \sum_{\famindex=1}^{\nfamilies}
    \log\prob{\history^{(\famindex)} \mid \hyperparam_t}
  \;+\;
  \sum_{t \in \priorterms^{\mathrm{glob}}}
    \log\prob{\globalparams \mid \hyperparam_t} .
\label{eq:linkage-target}
\end{eqnarray}
The first double sum is the per-family {\em full} phylogenetic likelihood of
\secref{likelihood} (indel pair-HMM numerator/denominator times the Felsenstein
substitution product), evaluated under the merged parameters
$\params^{(\famindex)} = \globalparams \uplus \localparams{\famindex}$.  The
second sum is the per-family ({\em local}) priors, summed over families.  The
third sum is the {\em global} (shared-parameter) priors, counted {\em once} for
the whole collection --- this single-counting is what distinguishes a shared
global parameter from $\nfamilies$ independent copies of it.

Equivalently, defining the per-family target as the single-history target of
\secref{likelihood} with the local priors but {\em without} the global priors,
\eqnref{linkage-target} is
\[
  \log\prob{\histcollection \mid \hyperparam}
  =
  \sum_{\famindex=1}^{\nfamilies}
    \log\targetdistribution\!\left(\history^{(\famindex)};\,\globalparams\uplus\localparams{\famindex}\right)
  \;+\;
  \sum_{t \in \priorterms^{\mathrm{glob}}}
    \log\prob{\globalparams \mid \hyperparam_t},
\]
exhibiting the collection target as a product (sum-of-logs) of the existing
single-family targets plus the once-counted shared prior.

\paragraph{This is not a composite likelihood.}
The sum of per-family log-likelihoods in \eqnref{linkage-target} is {\em not} a
composite or pseudo-likelihood approximation.  Each family factor is the full
phylogenetic (Felsenstein-paired, full-tree) likelihood of \secref{likelihood};
cross-family independence given $\globalparams$ is a genuine modelling
assumption, and {\em under that assumption the factorisation is exact} --- the
joint density over $\histcollection$ literally equals the product of the
per-family densities.  This is the cross-family generalisation of the
single-history ``full phylogenetic likelihood, never composite/pseudo''
stance of \secref{likelihood} and \secref{tkfdp}.  (Contrast DCA-style Potts
fits, which pool families through an explicit composite/pseudo-likelihood; here
the per-family factor is exact and only the across-family product invokes an
assumption.)

\paragraph{Reduction.}
When $\nfamilies = 1$, \eqnref{linkage-target} reduces to the single-history
log target of \secref{likelihood}: the global/local split is vacuous, there is
one family factor, and the global priors are the family's parameter priors
counted once.  The collection target is thus a strict generalisation.
```

---

## 3. Why this amendment is necessary

1. **It is the spec the F2.8 implementation must match.** F2.8 (roadmap line 129) is flagged
   "LaTeX-first for the linkage-likelihood factorisation." There is currently no notion of a
   *collection* of histories anywhere in `main.tex`; the additive composition at lines 838–843 is
   single-history only and (taken naively per family) would count a shared global prior `F` times.
   The `\priorterms^{glob}`/`\priorterms^{loc}` split is the only new structure the existing
   formula cannot express.

2. **It names the one modelling assumption.** The cross-family product is exact *under* independence
   given `\globalparams`; stating this explicitly keeps EvolMoves' "full likelihood, never
   composite/pseudo" stance honest and distinguishes it from DCA-style pooled Potts fits.

3. **It makes the `~/tkf-dp` cross-check well-posed.** `~/tkf-dp` fits its coevolution coupling
   jointly across many Pfam families (the dynfield trainer uses full-corpus pooled coordinate
   ascent; see `latent-dynamic-field-cap-gt-2.md` Reconciliation Update). A single-family EvolMoves
   chain cannot be compared to a pooled fit; mode (a) of this section is the prerequisite for a
   well-posed comparison, and EvolMoves' per-family factor is the *full* Felsenstein likelihood
   where `~/tkf-dp` uses a cherry/composite surrogate — same pooling topology, stronger per-family
   factor.

4. **It is additive and strictly generalising.** No existing equation, algorithm, or claim changes;
   `N=1` recovers `\secref{likelihood}` exactly. This is the lowest-risk class of LaTeX change.

---

## 4. TypeScript / tests / docs this LaTeX would imply (for context; not part of the LaTeX ask)

The implementation is held until this LaTeX is approved. Increments **0–2 are no-ops at `N=1`** and
could land *before* approval (they only assert "identical to today"); increments **3–5 are
`\eqnref{linkage-target}` itself** and wait for approval.

- **Inc 0 (no-op @ N=1):** add `stateSchema.scope?: 'global'|'perFamily'` (`ts/priors.ts:~345`),
  default `undefined ≡ perFamily`; teach `validateCanonicalSlotOwnership`/`validateLikelihoodOverrideOwnership`.
  Gate: fast suite green + a `scope`-omitted round-trip test.
- **Inc 1 (no-op @ N=1):** `CollectionState { families: ChainState[]; globalExtra }` + a
  `mergedExtra(globalExtra, familyExtras[f])` helper; reuse `serializeExtra`/`deserializeExtra`
  (`priors.ts:191/200`). Gate: merge-of-all-perFamily-with-empty-global == today's flat extra;
  codec round-trip bit-identical.
- **Inc 2 (no-op @ N=1):** `runMultiFamilyMCMC` (new `ts/multifamily-mcmc.ts`), array-ize the four
  runner carriers (`current`/`currentExtra`/`currentLL`/`currentPrior`), family draw in `selectMove`.
  **Gate: `multifamily-n1-bit-identical` regression** (mirror `branch-length-migration-bit-identical`
  / migration-playbook): `runMultiFamilyMCMC([h], cfg)` byte-for-byte equals `runMCMC(h, cfg)`.
- **Inc 3 (LaTeX-gated):** shared-param (global) move accepts over `Σ_f evalLL_f`; global-prior delta
  counted once. **Gate: DB** on a 2-family fixture (counting the global prior `F` times would skew
  the visit ratio — this is where "counted once" is empirically checked), mirroring
  `_stat_mixdom_train_db`.
- **Inc 4 (LaTeX-gated):** `FamilyWorkerPool` (sibling of `ReplicaWorkerPool`, fan-out/gather, no
  swap/relabel); reuse `replica-worker-boot.mjs`. Gate: `familyConcurrency=1` == serial; `>1`
  identical accept decisions.
- **Inc 5 (LaTeX-gated):** result/snapshot signatures (`sampledHistories: History[][]`), CLI
  `--families`, **SBC** on hierarchical/global params (χ² calibration like `_stat_mixdom_train_sbc`).

- **No change** to `makeTargetLogLikelihood`/`makeTargetLogLikelihoodComponents` — they stay the
  per-family factor.

---

## 5. Open design questions for Ian (independent of the LaTeX wording)

1. **Mode (b) shared-tree representation:** one `Tree` object referenced by all families (a topology
   move updates all per-family branch-length slots atomically), or `N` copies constrained equal?
   Determines whether per-family-parallel topology moves are legal in mode (b).
2. **Per-family alignments under a shared tree (mode b):** a shared-tree topology move changes every
   family's likelihood at once (breaks the "only family `f` changed" cheapness). Accept the full
   `Σ_f` recompute on shared-tree moves, or restrict mode-(b) topology moves to the worker fan-out?
3. **Global override scope:** should `LikelihoodFactorOverride` ever see *all* families at once
   (a genuinely cross-family scorer), or is per-family-call-with-shared-params enough? (`~/tkf-dp`
   shared coupling is per-family-independent-given-the-coupling, so per-family-call suffices and
   avoids a signature change.)
4. **Cross-check metric vs `~/tkf-dp`:** posterior mean/MAP of the coupling (Frobenius/Spearman) or
   per-family held-out marginal likelihoods? Shapes the Inc-5 validation, not the kernel.
5. **`scope` default:** `undefined ≡ perFamily` (keeps single-family bit-identical) vs requiring an
   explicit scope on every slot.

---

## 6. F2.6 (partitioned models) is implemented via this — design (Ian, 2026-06-29)

F2.6 "partitioned models" is **not a new partition primitive**; it is a thin user-facing interface
that **dispatches** to existing machinery. The reason: a partition defined as a *set of columns*
presupposes a **fixed alignment**, which is ill-defined once the sampler creates/destroys/merges
columns — classical partitioning is an artefact of substitution-only tools. There are two genuinely
distinct *kinds* of partition, and each maps to an existing mechanism:

- **(i) Locus partitions** (genes / separate data blocks — the dominant "I want partitions" case)
  → **implemented via F2.8**, as **separate alignments sharing one tree** (a linkage mode where
  `\globalparams` holds the shared tree/topology and `\localparams{f}` holds each locus's own
  alignment + branch-length scaling). This is *faithful* precisely because indels never cross a
  locus boundary, so splitting a concatenated supermatrix back into its loci is the honest
  representation. It partitions the **whole** model — substitution **and** indel **and** per-locus
  branch scaling — via the linkage spec's linked/unlinked choice (mode (b) here).

- **(ii) Within-locus category partitions** (structural / annotation classes *inside* one alignment)
  → a **reference/leaf-anchored per-column substitution-model selector** = the **F2.5b
  `'substitution-felsenstein'` override** path, with **given (not latent) labels** anchored to a
  reference sequence so they remain stable under realignment (a column's category is read off the
  reference residue it aligns to; insertions relative to the reference inherit from the nearest
  reference neighbour or a dedicated "insert" category). This partitions the **substitution model
  only** — TKF92's indel likelihood is per-branch over the whole alignment and has no per-column
  notion, so the indel process stays shared (standard for partitioned analyses).

Supporting points:
- **Codon-position partitions are moot** in EvolMoves — F2.3's design makes a codon **one atomic
  token**, so the three positions are not separable as columns.
- **"Disable alignment-sampling for F2.6"** is just the degenerate fixed-alignment fallback (with a
  frozen alignment, classical column-index partitions work trivially); not a mode worth building.
- The **latent-contiguous** cousin of (ii) is **MixDom**; the **latent per-column class** cousin is
  **F2.5b / CAT**. F2.6 differs only in that the labels are *given*, not sampled.
- F2.6 pairs with **F2.7** (ModelFinder): F2.6 *runs* a given partition scheme; F2.7 *searches* for
  the best scheme + per-partition model. Run-time and selection-time halves of one feature.

**Net:** no new partition primitive. The F2.6 CLI parses charsets and dispatches: contiguous-locus
charsets → the F2.8 collection (separate alignments, shared tree); within-locus annotation charsets
→ the F2.5b reference-anchored substitution override.
