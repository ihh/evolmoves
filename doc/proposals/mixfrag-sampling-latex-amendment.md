# Proposal: `main.tex` amendment — sampling the MixFrag fragtype mixture

**Status:** awaiting human approval (per the `CLAUDE.md` LaTeX rule).
**Author:** agent, 2026-06-24.
**Builds on:** Appendix C `\secref{mixfrag}` (the MixFrag indel model, landed `45f748f`).

This is the **propose-first** step for the v2 MixFrag work (resampling the
fragtype mixture). No code until approved; on approval: apply the LaTeX, then
build the `mixfragMixturePrior` term + operators + `--sample-mixfrag` + validation.

## 1. What it adds

v1 holds the mixture `{r_f, w_f}` fixed. This adds the **moves** to resample it —
two scalar Metropolis moves mirroring the indel-rate moves of `\secref{indelparam}`
(logit slide on each `r_f`) and the simplex reallocation of the GTR-frequency move
(a pairwise logit slide on the weights). The prior is `r_f ~ U(0,1)` (as the spec's
`\fragext`) and a symmetric Dirichlet on the weight simplex. The moves keep every
parameter in its domain by construction (no out-of-support rejections), and each
move's kernel-side Hastings ratio is the listed proposal Jacobian × the target
ratio — exactly the structure of `\secref{indelparam}`.

## 2. Where it goes

A new `\subsection{Sampling the fragtype mixture}` at the **end of Appendix C**,
immediately after the gap-probability subsection (`\secref{mixfraggapprob}`) and
before the TKF-DP `\section` (`\secref{tkfdp}`). It references but does not modify
`\secref{indelparam}` (the move template), `\secref{mixfraggapprob}` (the factor it
recomputes), and `\secref{subparamgibbs}` (the data-informed alternative it points
at). No preamble/macro changes (inline math only).

## 3. Proposed new text (in full)

> Insert after the last line of `\secref{mixfraggapprob}` ("…the MixFrag per-branch
> indel score is `$\pairaligngapprob^{(F)} \times \pairemitprob$`.") and before
> `\section{Coevolutionary column clustering …}`.

```latex
\subsection{Sampling the fragtype mixture}
\seclabel{mixfragsample}
\index{MixFrag model}

The fragtype mixture $\{(r_f, w_f)\}$ may be resampled rather than held fixed.  We
place independent priors $r_f \sim U(0,1)$ on each extension (as for $\fragext$ in
\secref{paramprior}) and a symmetric Dirichlet
$\mathbf{w} \sim \mathrm{Dir}(\alpha_0,\ldots,\alpha_0)$ on the weight simplex
($\alpha_0 = 1$, i.e. uniform, by default), and resample by scalar Metropolis moves
along transformed coordinates that keep every parameter in its domain by
construction, so no proposal is rejected for leaving support.  In each move the
kernel-side Hastings ratio is the product of the listed proposal Jacobian and the
target ratio $\prob{\history'}/\prob{\history}$ (prior $\times$ likelihood); only
the MixFrag indel factor (\secref{mixfraggapprob}) is recomputed, the substitution
likelihood being unchanged.  The mixture is exchangeable in the fragtype label, so
the moves address fragtypes by index without loss of generality.

\paragraph{Extension move.}  Pick a fragtype $f$ and propose
$\mbox{logit}\,r_f' = \mbox{logit}\,r_f + \sigma_r z$, $z \sim \mbox{Normal}(0,1)$,
holding the other extensions and all weights fixed.  Symmetric in
$\mbox{logit}\,r_f$, the proposal contributes the Jacobian
$r_f'(1-r_f') / [r_f(1-r_f)]$.

\paragraph{Weight move.}  Pick two fragtypes $i \neq j$, hold the total
$s = w_i + w_j$ and the other weights fixed, and reallocate between $i$ and $j$ by a
symmetric Gaussian slide on the logit of the conditional proportion $p = w_i / s$:
$\mbox{logit}\,p' = \mbox{logit}\,p + \sigma_w z$, $z \sim \mbox{Normal}(0,1)$,
setting $w_i' = s\,p'$ and $w_j' = s\,(1-p')$.  The proposal contributes the
Jacobian $p'(1-p') / [p(1-p)]$, and the move stays on the simplex by construction.
At $F=2$ this is the single slide $w_1 \leftrightarrow w_2$.

The step sizes $\sigma_r, \sigma_w$ are adapted to a target acceptance rate during
burn-in (diminishing adaptation).  A data-informed block alternative --- the
MixFrag analogue of the Holmes--Rubin move of \secref{subparamgibbs}, proposing
$\{w_f\}$ from a Dirichlet built on the posterior-expected per-fragtype fragment
counts of the Baum--Welch E-step --- is possible but not used here.
```

## 4. Why this is necessary

The moves are new algorithm content (priors + proposals + Hastings Jacobians), so
per the project rule they must be specified before coding. They are direct analogues
of the already-specified indel-rate (`\secref{indelparam}`) and GTR-frequency moves,
so the section is short and self-consistent with the existing parameter-sampling
machinery.

## 5. Downstream artifacts on approval

- `ts/substmodels/mixfrag.ts`: a `mixfragMixturePrior(opts)` `LogTargetTerm` — sampled
  slot `'mixfrag.mixture'` (`[r_1..r_F, w_1..w_F]`), prior `logProb` (Dirichlet `w`
  + uniform `r`), `sampleInitial`, operators `mixfragExtSlide` (logit slide on a
  drawn `r_f`) + `mixfragWeightSlide` (the pairwise simplex move), each with `adapt`.
  `mixfragIndelTarget` reads the sampled mixture from `extra` when present (else the
  fixed `opts.mixture`).
- CLI `--sample-mixfrag`; term-codec `mixfragMixture` variant.
- Validation: unit (in-bounds + exact Jacobian per move) + a DB prior-recovery chain
  (term-op-only chain samples the prior — the move-correctness gate). **Full
  simulate-recover SBC needs a MixFrag-aware simulator** (the current simulator is
  TKF92/scalar-`r`); I'll flag that and either add a minimal MixFrag simulator or
  scope the SBC as a follow-up — your call, not a silent drop.

## 6. Open question

The weight prior: symmetric `Dir(1)` (uniform on the simplex) is the clean default;
an alternative is a prior centred on the trained `F=2` weights. I propose `Dir(1)`
and let the likelihood inform — say if you'd prefer the informative prior.
