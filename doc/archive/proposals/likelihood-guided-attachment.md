# LaTeX amendment proposal — likelihood-guided attachment policy

**Status:** DRAFT for review (2026-06-21, revised). Per `CLAUDE.md`, `doc/tex/main.tex` is
the definitive spec and must not be edited without explicit approval. This is the
propose-first writeup. The TypeScript implementation was written ahead of review (by the
human's explicit instruction) to enable overnight acceptance testing; the algorithm below
matches the implemented code.

## 1. Where it goes

`doc/tex/main.tex` §attachpolicy (`\seclabel{attachpolicy}`, line ~3478) lists three
attachment sub-proposals as `\paragraph{}`s: **Uniform**, **Distance-weighted (reach d)**,
**Nearest-neighbour (i=l)**. This adds a **fourth** paragraph after Nearest-neighbour
(before `\subsubsection{Slice sampling}`).

## 2. Proposed new text (in full)

```latex
\paragraph{Likelihood-weighted --- the bali-phy edge selection.}%
\index{\reattachmtm}
A proposal $\proposal_L$ that draws the {\em one} target branch $(l,n)$ in proportion to
the {\em substitution} likelihood of regrafting the subtree there with the {\em current
homology carried}, after \cite{RedelingsSuchard2005,RedelingsSuchard2006}.  For the prune
$(j,x)$ and each contracted-tree candidate $c=(l,n)$, let
$e$ be the {\em near} endpoint (the one of $\{l,n\}$ on $x$'s side when the edge is cut ---
equivalently the first reached walking out from $x$; the candidate's $l/n$ labelling cannot
be trusted, as the near endpoint is $n$ when $(l,n)$ lies on the path toward the root) and
$f$ the far one.  Place the attachment node $m$ at the {\em geometric midpoint}
($\ell_{em}=\ell_{mf}=\tfrac12\ell_{ef}$), carry $x$'s matches to the near endpoint through
to $m$ --- $m$ duplicates $e$ (an all-match stub $\pwalign_{em}$), so the pendant
$\pwalign_{mx}=\pwalign_{xe}$ is the transitive homology of $x$ to $e$ (the projection of
the current $\msa$ onto $\{x,e\}$) and the far endpoint keeps $\pwalign_{mf}=\pwalign_{ef}$
--- and score
\[
  s(c)\;=\;\beta\,\log L_{\mathrm{sub}}\bigl(\history_c\bigr),
\]
where $\history_c$ is that carried-homology regraft, $L_{\mathrm{sub}}$ is the substitution
(Felsenstein) factor of the likelihood {\em only} (the indel attribution does not enter the
selection), and $\beta>0$ is an inverse-temperature.  The edge is drawn
$\proposal_L(c)=e^{s(c)}/\sum_{c'}e^{s(c')}$.  Composing pairwise alignments is a
{\em relational} composition --- always defined --- so $\pwalign_{xe}$ and hence $s(c)$
exist for {\em every} candidate; in particular {\em no reversibility/size guard is
applied}: \prunegraft\ refuses a carried slide unless it is exactly reversible (the correct
invariant for the {\em move}), but a {\em proposal} requires the score only to be
well-defined.  Unlike graph distance the chosen-edge weights are not symmetric, so they do
not cancel and the full importance-selection ratio is restored:
\[
  \frac{\proposal_L(\mathrm{rev}\mid\history')}{\proposal_L(\mathrm{fwd}\mid\history)}
  \;=\;
  \frac{e^{s'(i,k)}\big/\sum_{c'} e^{s'(c')}}{e^{s(l,n)}\big/\sum_{c} e^{s(c)}},
\]
the forward sum over $\history$'s candidates around $(j,x)$ and the reverse sum over
$\history'$'s candidates around $(m\!=\!j,x)$, the reverse target being the merged $(i,k)$
edge.  \pgamtm\ under $\proposal_L$
is the likelihood-guided \reattachmtm: the policy supplies only the {\em topology}
selection, exactly as bali-phy scores every attachment edge by the carried substitution
likelihood and then runs a single constrained alignment DP at the chosen edge --- here the
$w_z$-weighted realignment of \pgamtm\ (\secref{prunegraftalign}).
```

**Macro caveats for review:**
- `\reattachmtm` — if no macro exists, replace with `\pgamtm` + "reattachMTM", or define it.
- `\pwalign_{xl}` — the pairwise-alignment macro; substitute the project's symbol (the
  existing $a$-notation, e.g. `a_{xl}`, if that is the house convention).
- `L_{\mathrm{sub}}` — the substitution/Felsenstein likelihood factor; substitute the
  project's macro if one exists (the indel/substitution split appears in
  `makeTKFLogLikelihoodComponents`).
- `\msa`, `\history`, `\proposal`, `\prunegraft`, `\pgamtm`,
  `\cite{RedelingsSuchard2005,RedelingsSuchard2006}` all exist already.

## 3. Why (evidence)

`doc/findings/bb12029-diagnosis-plan.md` (2026-06-21): on BB12029 our topology moves match
bali-phy's *conditional* acceptance (6–75% given the right attachment) but mix far worse
per-attempt because we select the attachment **uniformly** while bali-phy selects ∝ the
carried-homology substitution likelihood
(`sample-topology-SPR.cc:set_attachment_probability`, default `sum_out_A=false`:
`Pr[edge]=heated_likelihood()` with `preserve_homology`). This changes only the
**proposal** (a Hastings-corrected importance selection); the target and the `w_z` accept
weight are unchanged, so detailed balance is preserved by construction.

## 4. TypeScript that implements it

- `ts/mcmc.ts`: **`buildCarriedHPrime`** — the **deterministic** carried regraft (NO rng):
  near endpoint `e` via `nearFarEndpoints` (reachability from `x` with `(l,n)` cut); `m`
  reinserted via `SplitBranch(e,m,f)` at the geometric midpoint with an all-match stub
  `a_em` (m duplicates e) and `a_mf = a_ef`; then `AddBranch(m,x)` with `a_mx = a_xe =
  GetPair(msa,e,x)`. **`pruneGraftCarriedLogSub`** returns
  `makeTKFLogLikelihoodComponents(buildCarriedHPrime(...).h_prime).logSub`. No alignment-size
  guard (the guard is the correct invariant for the \prunegraft MOVE, not a proposal score).
  - *History:* the first cut used `pruneGraftForward`'s surgery and **sampled** the regraft
    (`SamplePaths` + `SampleMidpoint`), which put an rng inside the proposal — a deviation
    from the spec, removed in the determinism pass (#129).
- `ts/mcmc-runner.ts`: `likelihoodWeightedAttachmentProposal(params, beta)` (the
  `AttachmentProposal` with the `sample` / `logHRContribution` above, scoring via
  `pruneGraftCarriedLogSub`); `LikelihoodWeightConfig`; the `AttachmentProposal` methods
  made async-capable (awaited at the two reattachMTM call sites — bit-identical for the
  sync policies). Config: `MCMCConfig.reattachAttach: 'uniform' | 'likelihood'` +
  `reattachAttachBeta`.
- A/B harness: `ts/experiments/bb12029-attach-ab.ts`.

## 5. Open items for review

- **β tuning.** `β=1` (selection ∝ likelihood, bali-phy's default) over-concentrates on a
  global candidate set whose carried substitution scores span ~400 nats (soft-max → argmax
  → reverse probability collapses → reject); the soft regime is `β≲0.3`. Spec choice: keep
  `β` as a tuned knob (DB-correct for any `β`), or compose `\proposal_L` with a
  graph-distance-`d` neighbourhood so the carried scores are commensurate.
- **Cost / production — optimized CLV scorer DONE (#127, `ts/carried-clv.ts`).**  The
  reference `pruneGraftCarriedLogSub` runs a FULL Felsenstein peel (`O(cols·nodes·A²)`) per
  candidate.  `makeCarriedCLVScorer(base,j,x,params)` instead reuses the DP across the scan,
  bali-phy style:
  - the pruned subtree X is pre-peeled once → `clvX` per column (cached by X content);
  - the contracted tree T′ is peeled by an up–down (inside–outside) sweep giving the two
    directional CLVs `down[v]`/`restAtP[v]` at the attachment edge (cached by contracted
    content — T′ is the same for every candidate);
  - the attachment node m combines them in `O(A²)` per column.

  It builds the TRUE regraft `h'` per candidate (`buildCarriedHPrime`, the surgery shared
  with the reference — the carried homology threads x through the chosen endpoint l, so h'
  is candidate-dependent), but only the `O(L)` surgery is per-candidate; the `O(cols·nodes·A²)`
  DP is amortised.  **Validated bit-for-bit** vs the reference Felsenstein
  (`carried-clv-parity.test.ts`, machine ε) over gapped histories, non-uniform reversible π,
  degree-2-suppressed trees, leaf + internal-subtree prunes, near + far edges.  Two subtleties
  the parity hunt surfaced and the spec must note: (1) every Felsenstein message — inside AND
  outside — is `pullUp` (P(parent|child)); `pullDown` only coincides for a symmetric Q; (2)
  x-only insertion columns must be peeled at the X-subtree's own induced root (x's root may be
  absent → the attachment node is absent too).  Bench: ≈2.2× (12-leaf DNA) → 2.5× (18-leaf),
  growing with node count and larger for protein (A=20: the amortised DP is ≈25× the DNA A²);
  the residual cost is the per-candidate carried-homology rebuild (`SamplePaths`/`SampleMidpoint`/
  `BuildMSA`), so a full bali-phy-grade win needs the threading without an h' rebuild — the next
  increment.  **Not yet wired into the runner** (an exact drop-in for `scoreCarriedEdge` via the
  shared `carriedSeed`, but wiring needs the candidate i-anchor reconciled and a DB re-check).
- **DB validation — Mode-1 DONE.** Exact-posterior topology calibration (`topo-calibration.ts`,
  n=4, gap-free DNA, differential vs the DB-validated `reattachAttach='uniform'` arm) shows
  the likelihood selection-Hastings converges to the EXACT topology posterior with no
  detectable bias: TV ∈ {0.010, 0.040, 0.056} across seeds, bracketing uniform's 0.058 at
  the MC/mixing floor, with `mcmcP ≈ exactP`.  **Re-confirmed for the deterministic (#129,
  no-rng) scorer:** `reattachLik` TV {0.0360, 0.0399} sits within the `reattachUniform`
  control band {0.0380, 0.0552} (`doc/findings/carried-attachment-determinism.md`).  The
  deterministic and sampled scorers also give **identical BB12029 acceptance** at the β=0.1
  peak (33.3%), so removing the rng cost nothing — the sampling was not a hidden benefit.

- **Mode-2 (dated time-valid slide) — PORTED + DB-regression DONE (#126).** The shared
  selection core (`scoreCarriedEdge` / `pickProportionalLog` / `selectionLogQ`) is reused
  verbatim for the dated `timeValidSlideMtm` path: `opts.dated.attachLikelihood.beta` gates
  the forward ∝exp(β·carried logSub) edge draw and the reverse importance-selection Hastings
  (`selectionLogQ(rev) − selectionLogQ(fwd)`) replacing the uniform `log|fwdSet|−log|revSet|`
  count ratio.  Default (no `attachLikelihood`) is bit-identical (fast suite 920/920).
  Validation: (a) `_stat_db_timevalid_slide_mtm` flux DB at **β=0** → maxDev 0.414 < 0.5,
  i.e. the importance path reduces EXACTLY to the validated count-ratio path
  (`selectionLogQ→−log n` ⟹ `logAttach = log|fwdSet|−log|revSet|`); (b) at **β=0.1** →
  maxDev 0.377 < 0.5, reversible with the selection active; (c) acceptance A/B
  (`mode2-attach-ab.ts`, 6-leaf time-tree) → topology-changing 40.8% (uniform) → 42.7%
  (β=0.1).  Flux DB is selection-target-blind (memory `flux-db-blind-to-selection-potential`),
  so target-correctness of the β>0 selection is inherited from the Mode-1 exact-posterior
  calibration (identical formula + shared code), anchored by the β=0 reduction.  A bespoke
  Mode-2 exact-posterior calibration is impractical (continuous node-times resist exact
  enumeration); the reduction + shared-code argument is the defensible gate.
```
