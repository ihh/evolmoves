# Proposed amendment to `\secref{gibbsspr}` (§3.10.5, Algorithm `\algoref{gibbsspr}`)

**Status:** proposed, awaiting approval. Per CLAUDE.md, `doc/tex/main.tex` is not to be
edited without explicit per-change permission. This documents the exact change, why it
is needed, and the affected code. **No LaTeX edit has been made.**

## 1. Why

The committed Algorithm `\algoref{gibbsspr}` instructs (forward loop, main.tex:3508–3512):

> ```
> \For{$b=(l,n)\in\Bprime$}
>   $u_b \sim \uniform(0,1)$; $\ell_{lm}\gets u_b\,\ell_{ln}$; $\ell_{mx}\gets\ell_{jx}$
>   $\history'_b,\,q^F_b \gets \pgafwd(i,j,x,l,n,\history,\ell_{lm},\ell_{mx},K,\params)$
>   $W_b \gets \targetdistribution(\history'_b)\,/\,q^F_b$
> \EndFor
> ```

But `\Bprime` **includes the contracted home branch `\canonical{ik}`**, and `\pgafwd`
*cannot* be applied there: `\pgafwd` samples auxiliary paths on the target branch's
existing pairwise alignment, and `\canonical{ik}` is not a branch of `\history` (it is
created by contracting `i\!-\!j\!-\!k`). The reference loop already special-cases the
home (main.tex:3515–3516, "reference candidate is the present state"), but the **forward
loop does not** — and symmetrically, the reference "Else" (main.tex:3518) runs `\pgafwd`
on every `b\neq\canonical{ik}`, which fails for `b=b^\star` (the branch where `x` sits in
`\history'_{b^\star}`, contracted under *its* prune).

The derivation `doc/proposals/gibbs-spr-hastings-derivation.md` (verified by two
independent checks; DB-confirmed by `_stat_db_gibbsspr`, max |log DB-ratio| 0.199 at
60k iters) shows the correct treatment: the branch on which `x` currently sits is scored
**in place** as a "stay" via `\splitandalignprob` (the same primitive `\prunegraftalign`
uses for its home/reverse term), **not** re-grafted with `\splitandalign`/`\pgafwd`.

## 2. Proposed change

Introduce a home/"stay" weight subroutine `\gibbshomeweight(Z,i,j,k,x)` and use it for the
contracted branch in BOTH loops. For base history `Z` with `x` on the contracted branch
`\canonical{ik}` (length `\ell_{ik}`):
```
sample auxiliary paths on {(i,j),(j,k),(j,x)} via \samplepaths  → density q_S;
φ_{ik} ← φ_{ij} ∘ φ_{jk};
q_P ← \splitandalignprob(i,j,k,x, Z, φ_{ik}, φ_{ij},φ_{jk},φ_{jx}, ...);
\gibbshomeweight(Z) ← \targetdistribution(Z) / (q_S · q_P / \ell_{ik}).
```
(The `\ell_{ik}` is the same reattachment-position Jacobian as a real target's `\ell_d`.)

**Forward loop** — replace the body with a branch:
```
\For{$b=(l,n)\in\Bprime$}
  \If{$\canonical{ln}=\canonical{ik}$}            \Comment{home: x stays in place}
    $W_b \gets \gibbshomeweight(\history,i,j,k,x)$
  \Else
    $u_b \sim \uniform(0,1)$; $\ell_{lm}\gets u_b\,\ell_{ln}$; $\ell_{mx}\gets\ell_{jx}$
    $\history'_b,\,q^F_b \gets \pgafwd(i,j,x,l,n,\history,\ell_{lm},\ell_{mx},K,\params)$
    $W_b \gets \targetdistribution(\history'_b)\,/\,q^F_b$
  \EndIf
\EndFor
```
Selecting `b^\star=\canonical{ik}` is a self-transition (stay): return `\history`.

**Reference loop** — the home `\canonical{ik}` keeps the present-state branch
(unchanged), but the `\Else` must additionally special-case the branch where `x` sits in
`\history'_{b^\star}` (its contracted home, `=b^\star`):
```
\For{$b=(l,n)\in\Bprime$} \Comment{reference set at $\history'_{b^\star}$}
  \If{$\canonical{ln}=\canonical{ik}$}            \Comment{present state}
    $\widetilde W_b \gets \targetdistribution(\history)\,/\,q^R_{b^\star}$
  \ElsIf{$x$ sits on $b$ in $\history'_{b^\star}$}  \Comment{stay of $\history'_{b^\star}$}
    $\widetilde W_b \gets \gibbshomeweight(\history'_{b^\star},\ldots)$
  \Else
    $u'_b\sim\uniform(0,1)$; $\tilde\history_b,\,q^R_b \gets \pgafwd(\ldots,\history'_{b^\star},\ldots)$
    $\widetilde W_b \gets \targetdistribution(\tilde\history_b)\,/\,q^R_b$
  \EndIf
\EndFor
```

**Prose / DB paragraph (main.tex:3528):** add one sentence — the branch on which `x`
currently sits is scored in place via `\splitandalignprob` (it cannot be re-grafted with
`\splitandalign`); this is the LLW forward-trial for the home stratum, distinct from the
`x_k=x` present-state insertion that fills the home stratum of the reference set.

**New macro:** `\newcommand\gibbshomeweight{{\tt GibbsHomeWeight}}` near `\gibbsspr`
(main.tex:232). Optionally a companion `\algoref{gibbshomeweight}` block.

## 3. Affected TypeScript / tests (already implemented to the amended spec)

- `ts/mcmc-runner.ts`: `gibbsHomeWeight` (the `\gibbshomeweight` subroutine) and
  `gibbsSPRMove` (forward + reference loops with the contracted-branch special cases).
- `ts/__tests__/_stat_db_gibbsspr.test.ts`: the DB validation.
- `doc/proposals/gibbs-spr-hastings-derivation.md`: the full derivation + DB numbers.

No code change follows from approval (the code already matches the amended algorithm);
approval only re-syncs the LaTeX so spec and code agree.
