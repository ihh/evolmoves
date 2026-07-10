# LaTeX-amendment proposal — batched multi-try reattachment, `\secref{batchreattach}`

**Status:** ✅ APPROVED + APPLIED (2026-07-07, Ian). `doc/tex/batch-reattach.tex` created with the §2
text verbatim, `\input{batch-reattach}` added to `main.tex` after `\input{ledger}`; `cd doc/tex && make`
clean (Appendix N, zero undefined refs/cites). CLAUDE.md cross-ref row added. Archived here per the
post-approval checklist. Original proposal preserved below for the record.

---

**Original status:** PROPOSED, awaiting explicit approval. Per `CLAUDE.md` "LaTeX is the definitive
specification", **no `doc/tex/` edits until approved.** This move **generalises the core `\pgamtm`
reattachment move** (main-body `\secref{prunegraftalign}`), so it is **not** covered by the standing
phylodynamics / substitution / NN-kernel appendix exemptions and needs a per-change approval.

**Design record:** `doc/archive/batched-multitry-reattachment.md`.
**Governance model (proposed):** follow the `nn-kernel.tex` precedent — put the spec in a **new
quarantined appendix** `doc/tex/batch-reattach.tex`, `\input` by `main.tex` near the other appendices,
that **references** `\secref{prunegraftalign}` / `\secref{pluggableattach}` / `\eqnref{pgamtmweight}`
**without editing the main body**. The only main-`main.tex` touch is one `\input{batch-reattach}` line.

---

## 1. Insertion point

New file `doc/tex/batch-reattach.tex`, `\input` after `\input{nn-kernel}` (`main.tex:8371`). It adds one
`\section{Batched multiple-try reattachment}` with `\seclabel{batchreattach}`. It edits nothing in the
main body; the sole main-`main.tex` change is the `\input` line + (if needed) a one-line forward-reference
glue near `\secref{prunegraftalign}`.

## 2. New text (house style, verbatim to insert)

```latex
% =====================================================================
%  Batched multiple-try reattachment  (\input'ed by main.tex near the end)
% ---------------------------------------------------------------------
%  A separate file for the batched-Forward reattachment move, quarantined for
%  one review under the propose-first LaTeX rule.  It REFERENCES the core moves
%  (\secref{prunegraftalign}, \secref{pluggableattach}) and does not edit them.
%  Design record: doc/archive/batched-multitry-reattachment.md.
% =====================================================================

\section{Batched multiple-try reattachment}
\seclabel{batchreattach}

The multiple-try reattachment kernel of \algoref{prunegraftalign} selects a single target branch through
the attachment sub-proposal $\proposal_{\rm att}$ (\secref{pluggableattach}) and then runs $K$
Liu--Liang--Wong length trials on that one branch.  This appendix specifies a {\em batched} kernel that
takes the entire product space of reattachment configurations --- target branch, midpoint split, pendant
length, and (in the dated parameterisation) the created-edge clock rates --- as {\em one} multiple-try
trial set, evaluating all $N$ candidates' realignment-marginal Forward likelihoods in a single batched
pass.  Detailed balance is inherited verbatim from \algoref{prunegraftalign}: the batched kernel changes
only which configurations enter the trial set and how many Forward evaluations are amortised, never the
augmented-target weight $\eqnref{pgamtmweight}$ or the acceptance $A=\min(1,\sum_kW_k/\sum_k\widetilde W_k)$.

\subsection{The external trial-set proposal}
\seclabel{batchproposal}

A configuration is $c=(b,u,\ell_{mx},\rho)$: a target branch $b=(l,n)$, a split $u$ with
$\ell_{lm}=u\,\ell_{ln}$, a pendant length $\ell_{mx}$, and --- in the dated wrapper (\secref{timingwrapper})
--- the created-edge rates $\rho$.  An {\em external proposal} supplies a strictly positive per-branch
weight
\begin{equation}
g(b\mid\history)\ =\ \exp\!\Big(\beta\log L_{\rm sub}(\history_b)\ +\ \textstyle\sum_\theta f_\theta(b\mid\history)\Big),
\qquad b\in\attachcand(\history),
\eqnlabel{batchproposalweight}
\end{equation}
where $\beta\log L_{\rm sub}(\history_b)$ is the carried-homology substitution score of the
likelihood-weighted policy (\secref{pluggableattach}; the bali-phy edge selection) and $f_\theta$ the
optional learned residual of \eqnref{nnresidualweight}.  The {\em reference} proposal sets $f_\theta\equiv
0$, i.e.\ $g(b)=\exp(\beta\log L_{\rm sub}(\history_b))$ --- the substitution-only surrogate evaluated on
the {\em carried} (unrealigned) homology, hence cheap and, being a deterministic function of the canonical
history, identical on the forward and reverse sides.  When $N\ge|\attachcand(\history)|$ the trial set is
{\em exhaustive} (every feasible branch once) and $g$ affects only the deferred coordinate proposal,
dropping out of the acceptance; when $N<|\attachcand(\history)|$ the $N$ trials are drawn i.i.d.\ $\propto
g$, importance-sampling the trial set, and the normaliser ratio $Z_g(\history')/Z_g(\history)$,
$Z_g(\history)=\sum_{b'}g(b'\mid\history)$, enters $A$.

\subsection{The batched weight and acceptance}
\seclabel{batchweight}

Trial $k$ carries the augmented-target weight of \eqnref{pgamtmweight},
\begin{equation}
\log W_k\ =\ \log\targetdistribution^{\rm marg}(\history'_k)\ +\ \textstyle\sum\text{(path lifts)}\ -\ \log h^{\rm mid}_k\ -\ \log q_k,
\eqnlabel{batchweight}
\end{equation}
with the coordinate density $q_k$ extended by the branch-selection density of \eqnref{batchproposalweight},
$\log q_k=\log q^{\rm coord}_k+[\log g(b_k\mid\history)-\log Z_g(\history)]$, the bracket present only in the
subsampled regime (and omitted symmetrically from the reverse-home density $\widetilde q$).  All $N$
marginal likelihoods $\targetdistribution^{\rm marg}(\history'_k)$ --- the Forward likelihoods of
\algoref{alignnodes} at each candidate midpoint --- are evaluated in one batched pass.  Selection draws
$k^\star\propto W_{k^\star}$; the reference set is the home stratum (the reverse trial regenerating
$\history$) together with the reverse trials on $\attachcand(\history'_{k^\star})$; acceptance is
\begin{equation}
A\ =\ \min\!\Big(1,\ \sum_k W_k\ \big/\ \sum_k\widetilde W_k\Big),
\eqnlabel{batchaccept}
\end{equation}
the surrogate normaliser ratio $Z_g(\history'_{k^\star})/Z_g(\history)$ carried inside $q$/$\widetilde q$.
By the arbitrary-weights argument of \secref{pluggableattach} the target $\targetdistribution$ is invariant
for {\em any} strictly positive $g$, so a mis-specified or learned external proposal costs only mixing rate.
At $N=1$ with $g$ a point mass on the policy-chosen branch, \eqnref{batchweight}--\eqnref{batchaccept}
reduce exactly to \algoref{prunegraftalign}; the sole obligation the external proposal owes is the
canonical-history invariance of $g$ (\secref{nnresidual}).

\subsection{Batched Forward evaluation}
\seclabel{batchforward}

The $N$ Forward matrices are evaluated as one dispatch over a batch axis: each candidate's
$(\ell_x,\ell_y)$ is padded to a fixed geometric bin so a single compiled kernel covers a bin group, with
out-of-range cells masked to $-\infty$ and the likelihood read at the true $(\ell_x,\ell_y)$.  Candidates
spanning several bins split into one dispatch per bin.  $N$ is fixed before sampling from a device-capability
probe so the batch fills available memory; batches exceeding it split into accumulated sub-dispatches.  The
batched evaluation is a numerical accelerator only: the reference is the per-candidate Forward of
\algoref{alignnodes}, and the acceptance arithmetic \eqnref{batchaccept} is computed in the exact
(double-precision) tier, so the reduced-precision batch enters selection and the acceptance sum without
affecting the target.  \cite{LiuLiangWong2000, RedelingsSuchard2005}
```

**Macro caveats for review**
- `\attachcand` / `\feasible` are the local `\providecommand`s at `main.tex:3602-3603` — either re-declare
  them in `batch-reattach.tex` or lift them to the preamble.
- `\eqnref{nnresidualweight}` cross-refs `doc/tex/nn-kernel.tex`; if the reference proposal should stand
  alone, drop the `f_θ` term and the cross-ref.
- `\targetdistribution^{\rm marg}`, `h^{\rm mid}`, `\algoref{alignnodes}`, `\algoref{prunegraftalign}`,
  `\eqnref{pgamtmweight}`, `\secref{pluggableattach}`, `\secref{timingwrapper}` all exist already.

## 3. `refs.bib`

`\cite{LiuLiangWong2000}` (multiple-try Metropolis) and `\cite{RedelingsSuchard2005}` (carried-homology
edge selection) both already exist in `refs.bib`. **No new citations.** (`cd doc/tex && make` must stay at
zero undefined-citation warnings.)

## 4. Why this is necessary

1. The current spec's reattachment is single-target (`\algoref{prunegraftalign}` selects one branch); the
   batched product-space trial set is a genuinely new proposal structure, not a wrapper choice, and must be
   specified to keep code and LaTeX in sync.
2. The batched-Forward remark (`\secref{batchforward}`) records the precision-tier firewall (reduced
   precision in the batch, exact acceptance) so the reduced-precision path is not read as a spec
   divergence.
3. The `N=1` reduction to `\pgamtm` is the load-bearing correctness anchor and belongs in the spec as the
   definition of the generalisation.

## 5. TypeScript / tests / docs to update (after approval)

- `ts/mcmc-runner.ts` — new `batchReattachMTM` reusing `reattachWeight` + `pruneGraftAlignForward`; the
  5-place move wiring.
- `ts/webgpu/{probe-batch-capacity.ts, dispatchers/smide-batched.ts}` +
  `webgpu/kernels/wgsl/smide_forward_batched.wgsl`, `felsenstein_attach_combine_batched.wgsl`.
- Tests: `_stat_db_batch_reattach{,_dated}.test.ts`, `batch-reattach-wasm-parity.test.ts`,
  `ts/webgpu/scripts/run-smide-batched-parity.ts`.
- Docs: the CLAUDE.md LaTeX↔TS cross-ref row (add a `\secref{batchreattach}` line), README capability,
  roadmap audit, plugin-author-guide note.

## 6. Post-approval checklist

- Create `doc/tex/batch-reattach.tex` with the §2 text; add `\input{batch-reattach}` to `main.tex`.
- `cd doc/tex && make` — zero new warnings (labels resolve, no undefined citations).
- Add the LaTeX↔TS cross-reference row to `CLAUDE.md`.
- Move this proposal to `doc/archive/proposals/` on approval.
