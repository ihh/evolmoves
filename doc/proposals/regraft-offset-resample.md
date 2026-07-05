# Proposal: resample the regraft pendant length in SPRA (offset+pendant MTM) — LaTeX amendment

**Status:** **APPLIED** (spec landed as `main.tex` §spraPendantMTM `\seclabel{spraPendantMTM}`; implemented as
the `reattachMtm` pendant path in `mcmc-runner.ts`; CLI-wired `--pendant-tries`/`--pendant-rate`).
**OUTSTANDING (2026-07-04):** no `_stat_*_db` gate exercises the pendant MTM yet — it is spec'd+shipped+wired
but never DB-validated (see `doc/plans/tree-mp-framework.md` §0.4 E-B), and it was never enabled in the mixing
harnesses so its acceptance/ESS effect is unmeasured (E-A). Do NOT archive this doc until the DB gate lands.

**Task:** #103. Follows [[baliphy-topology-mixing]], [[regraft-branchlen-bottleneck]].
**Scope (author-decided):** **offset + pendant** — keep the simplex offset
(`ℓ_lm+ℓ_mn=ℓ_ln` preserved), additionally resample the pendant `ℓ_mx` (today
fixed to the inherited `ℓ_jx`). Local-3 (also freeing the `l–n` total) is a noted
extension.

---

## 1. Why (diagnostic evidence)

`ts/experiments/branchlen-spr-diagnostic.ts` drives the **real**
`pruneGraftAlignForward` to build valid proposed histories from the frozen
BB12029 warm-init H0, then re-optimizes branch-length **subsets** on the full
TKF92 likelihood. Fast-ll validated **drift = 0.00e0** vs
`makeTKFLogLikelihoodComponents` on H0. Scope-decomposition (8 real SPRA
proposals, Δ = logL − H0 re-optimized):

| scope (best neighbour, prop 5) | Δ | recovers |
|---|---|---|
| random split (`ℓ_lm=u·ℓ_ln`, `ℓ_mx=ℓ_jx`) | −21.7 | — |
| **offset only** (best `u`, fixed `ℓ_ln`) | −20.4 | **+1.3** ← offset is NOT the lever |
| **+ pendant `ℓ_mx`** | **+11.0** | **+31** ← the pendant is the lever |
| local-3 (`ℓ_lm,ℓ_mn,ℓ_mx` free) | +23.2 | +12 more |
| all branches | +35.7 | +13 more (rest of tree; later branch-slide moves do this) |

**Headline:** there is a neighbour topology **46 nats better than the frozen H0**
once branch lengths are optimized (prop 5), rejected with the random split. The
**offset is nearly irrelevant** (+1 nat); the **pendant `ℓ_mx`** — the edge from
the new attachment point `m` to the regrafted subtree `x`, which the spec fixes
to the inherited `ℓ_jx` (`main.tex:3809`) — is the dominant fixable factor.
Resampling it alone makes prop 5 acceptable (+11). It is heterogeneous across
proposals (props 0,6 are *offset*-limited: +26, +53), so resample **both**.

**Mechanism (validated against code + spec):** no existing move resamples a
regraft-local branch length *and* realigns — the realign-marginal MTM
(`\pgag`/gibbsSPR) draws `ℓ_lm=u·ℓ_ln`, `ℓ_mx=ℓ_jx` (`main.tex:3498,3526`;
`mcmc-runner.ts:1568-1572`); the offset slice is fixed-MSA only; `sliceBranchMove`
runs only *after* an already-rejected topology move.

**Far regrafts stay bad even at MLE** (props 1,3,4,7: Δall −20…−161), so keep the
move local (reach-`d`); only near regrafts (small Δrandom) become competitive.

---

## 2. The passage to change

`doc/tex/main.tex` §"Subtree prune and regraft" SPR/SPRA position auxiliary,
lines **3807–3859**:

> For SPR and SPRA, we need to sample nodes $i,j,x,l,n$ and the position
> $\ell_{lm}$ of node $m$ along branch $l-n$ **(we can keep the length
> $\ell_{mx}$ of branch $m-x$ the same as that of $x-j$).** ... Sample a forward
> auxiliary variable $u_f \sim \uniform(0,1)$ and set $\ell_{lm} = u_f \ell_{ln}$
> ... the auxiliary densities also cancel (both $\uniform(0,1)$). Only the
> Jacobian determinant remains: ... $\frac{\ell_{ln}}{\ell_{ik}}$.

The bolded clause is exactly the choice the diagnostic refutes.

---

## 3. Proposed amendment (offset+pendant MTM, single-try SPRA)

Add a `\subsubsection` / `\alglabel{spraPendantMTM}` defining **offset-and-pendant
resampled SPRA**. It is `\pgag` (§pgag) **restricted to one target branch `(l,n)`
and expanded to a $K$-try MTM over the pair `(u, ℓ_mx)`**, so it inherits
`\pgag`'s Liu–Liang–Wong detailed-balance proof verbatim.

**Per-trial weight** — the existing `\pgag` candidate weight (`main.tex:3500`)
with one extra factor for the resampled pendant. Note `\targetdistribution`
**already includes** the branch-length prior (`main.tex:827-833`), so it is the
`\pgag` weight times `1/q(ℓ_mx)`:
$$
W_k = \frac{\targetdistribution(\history'_k)\,\ell_{ln}}
           {p_2\,h_1^{(k)}\,q(\ell_{mx}^{(k)})},
\qquad
\log W_k = \underbrace{\log\targetdistribution(\history'_k)}_{\text{code: }logLHPrime + priorLogProb}
  - \log p_2 - \log h_1^{(k)} + \log \ell_{ln} - \log q(\ell_{mx}^{(k)}).
$$
Trial $k$ draws $u^{(k)}\sim\uniform(0,1)$ (→ $\ell_{lm}=u^{(k)}\ell_{ln}$,
simplex) and $\ell_{mx}^{(k)}\sim q$ (the **new** pendant proposal — a density we
control; with $q$ = the branch-length prior its term cancels the pendant's prior
factor inside `\targetdistribution`, so selection is likelihood-driven), then
realigns $x$ at the midpoint via `\splitandalign` ($h_1^{(k)}$). The `\ell_{ln}`
(position Jacobian) and the prior are already in the `\pgag` weight; the **only**
addition is `$-\log q(\ell_{mx}^{(k)})$` (matched reverse `$-\log q(\ell_{jx})$`
on the home stratum).

**Selection / acceptance:** select $k^\star$ with prob $W_{k^\star}/\sum_k W_k$;
build a reference set at $\history'_{k^\star}$ — $K-1$ fresh reverse trials **plus
the home stratum = the current state $\history$** (the reverse `(u_r, ℓ_jx)` that
reproduces $\history$; $u_r=\ell_{ij}/\ell_{ik}$), scored at its reverse density
$p_1 h_2$ (the `\prunegraftalign` reverse term, `main.tex:3511`) with its own
$-\log q(\ell_{jx})$ pendant term. Accept
$A=\min(1,\ \sum_k W_k/\sum_k \widetilde W_k)$.

**Reductions / consistency anchors:**
- **$K=1$ with $\ell_{mx}\equiv\ell_{jx}$ (degenerate $q$) reproduces today's
  SPRA exactly** (lone trial vs home reference = the Metropolis ratio,
  `main.tex:3700`) — strict generalization; the existing $\ell_{ln}/\ell_{ik}$
  Jacobian + `\prunegraftalign` Hastings ratio is that special case.
- The home stratum carrying the **current** $(u_r,\ell_{jx})$ is what makes the
  *continuous* pendant resample reversible (the DB obstruction at `main.tex:3496`
  — a fixed value/grid could not reproduce the current one).
- The offset stays on the simplex ($\ell_{lm}+\ell_{mn}=\ell_{ln}$), so the
  `(\ell_{ln},u_f)\mapsto(\ell_{lm},\ell_{mn})` block and its Jacobian are
  unchanged; the amendment only un-fixes $\ell_{mx}$ and adds its proposal term.

**Extension (local-3, noted not specced):** additionally drawing $\ell_{lm}$,
$\ell_{mn}$ free (dropping the simplex) recovers +12 more (prop 5 → +23); it
replaces the simplex block with two free draws and is total-changing (prior fully
governs via the already-present `prior` term). Defer unless +pendant proves
marginal in the BB12029 score.

---

## 4. TypeScript / tests / docs to update (after approval)

- **`ts/mcmc-runner.ts`** — new `spraPendantMTMMove` reusing `gibbsCandidateWeight`
  / `gibbsHomeWeight` (1552-1610) over **one branch × K trials of `(u, ℓ_mx)`**:
  change `l_jx` (1568, fixed) to `ℓ_mx ~ q` and add `− log q(ℓ_mx)` to `logW`
  (1575) + `− log q(ℓ_jx)` to the home weight (1607). Needs a per-edge
  branch-length proposal density `q` (+ its reverse); default `q` = the
  branch-length prior used in `priorLogProb`. New `BuiltinMoveType` + dispatch +
  `MoveWeights.spraPendantMtm` + `--offset-tries K`.
- **CLI** — `--weight-spra-pendant-mtm`, `--pendant-tries K`.
- **DB test** — `_stat_*` MTM-exactness mirroring the gibbsSPR DB test (#86):
  stationary dist matches the enumerated `pruneGraftAlign` posterior on a small
  fixture where the pendant genuinely varies.
- **Validation** — BB12029 via `scripts/aws/balibase/baliphy-bench.sh` (lag-1 RF
  off 0?), then F-holdout 12-leaf mixing eval.
- **Citation** — `\cite{LiuLiangWong2000}` (refs) + `\cite{Neal2003}` for
  continuous reversibility, per [[spec-first-cite-sources]].

## 5. Why it's correct (inherited, not new)

The move is `\pgag`'s LLW importance-weight MTM with the candidate set = $K$
random `(offset, pendant)` pairs on one branch (general LLW, random trials)
instead of the deterministic branch set $\Bprime$. Home stratum = current state,
scored at the `\prunegraftalign` reverse density — identical to `\pgag`. The full
target (likelihood × prior) is already the `\pgag` weight; the sole new factor is
the pendant proposal density `q`, with matched reverse. Detailed balance follows
from LLW Theorem 1 exactly as `\pgag` (`main.tex:3567`).
