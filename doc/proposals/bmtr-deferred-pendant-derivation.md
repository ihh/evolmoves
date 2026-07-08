# M3b — deferred-pendant reattachment: derivation for review

**Status:** derivation for Ian's proof-review, BEFORE any code (per `reason-dont-experiment-for-db`
+ the amendment waiver: draft the md proposal first).  Contains a proposed `batch-reattach.tex`
amendment (§8) to apply only after approval.

**Goal.** A reattachment move that selects the attachment coordinate `c` (target branch, split `u`,
pendant length `ℓ_mx` [, dated rates]) using the pendant-**marginal** weight — WITHOUT sampling a
pendant alignment for every candidate — and then samples the pendant for the **winner only**.  This
is what lets an external (neural) coordinate proposal drive selection cheaply (one Forward, no
traceback, per candidate) and is the payoff the M1–M4 marginal machinery was built for.

---

## 1. What is NOT true (the refuted shortcut)

The tempting argument — "the deferred move is a free Rao-Blackwellization of `batchReattachMTM`
because its per-candidate weight `logLHPrime(φ) − logProbAlignFwd(φ)` is φ-independent" — is **false**.
`_diag_pendant_phi_independence` measures a **~5.3-nat spread** of that quantity across sampled
pendants at a fixed candidate.  `logProbAlignFwd` is the *proposal* density of the sampled alignment,
not the exact target conditional `π(φ|c)`; their ratio (the MH importance weight) is φ-dependent by
design.  So the sampled-pendant weight genuinely depends on which φ was drawn, and one cannot simply
"not sample" the losers and keep `batchReattachMTM`'s weight.

The refutation, though, removes the need for φ-independence entirely (§2).

---

## 2. The construction: Metropolis-within-Gibbs

State `(c, φ)`: attachment coordinate `c` of the pruned subtree `x`, pendant `(m,x)` alignment `φ`.
Target `π(c,φ) = π(H)`.  Factor over the pendant:

```
π(c,φ) = π_marg(c) · π(φ|c),     π_marg(c) = Σ_φ π(c,φ) = exp(M(c)).
```

The move is the composition **`G_φ ∘ K_c`**:

- **`K_c`** — a `π_marg`-reversible MTM kernel on the coordinate `c` alone (it does NOT read `φ`).
- **`G_φ`** — the EXACT Gibbs draw `φ ~ π(·|c)`.

Metropolis-within-Gibbs invariance: if `K_c` leaves `π_marg` invariant and `G_φ` is the exact
conditional, `G_φ ∘ K_c` leaves `π` invariant.  Both factors are standard; the composite is a correct
`π`-sampler.  **Crucially, φ-independence is not required** — `K_c` uses the marginal `M(c)`, and the
winner's pendant is *refreshed* by an exact Gibbs, not carried from a proposal.

### 2a. `K_c` — marginal MTM on the coordinate

Prune `x` (deterministic given `(j,x)`) → contracted tree `T'`, current coordinate `c₀`.

1. Draw `N` trial coordinates `c_1..c_N ~ g(·|T')` (the external proposal: uniform / likelihood /
   neural — the M4 seam; or exhaustive over candidate branches).
2. Weight `logW_k = M(c_k) − log g(c_k)` (the standard MTM-independence weight, LLW with
   `λ(c₀,c_k)=1/[g(c₀)g(c_k)]` ⇒ `w = π_marg(c_k)/g(c_k)`).
3. Select `c* ∝ exp(logW_k)`.
4. Reverse reference set = `{c₀} ∪ {N−1 fresh draws ~ g(·|T')}`; weights `logW̃_k`.
5. Accept `c*` with `A = min(1, Σ_k exp(logW_k) / Σ_k exp(logW̃_k))`.

This is the ordinary MTM-independence chain on `π_marg`; **no pendant is sampled**, so the whole
alignment-auxiliary / w_z / lift machinery of `batchReattachMTM` disappears from the weight.  The
`(u, ℓ_mx)` coordinate proposal densities are part of `g`.

### 2b. `G_φ` — exact pendant Gibbs

On acceptance, graft `x` at `c*` with a **placeholder** pendant (e.g. all-match), then run
`alignBranch` (Holmes-Bruno single-branch alignment Gibbs, verified 100%-accept at full envelope) on
the `(m,x)` branch → `φ* ~ π(φ|c*)` exactly.  `alignBranch` is an exact conditional draw regardless of
the starting alignment, so the placeholder washes out.  (On rejection, keep `(c₀,φ₀)`; `G_φ` may still
run as an ordinary pendant-realignment sweep — valid either way.)

**Why `alignBranch`, not the pendant Forward proposal:** the refutation (§1) shows the pendant Forward
posterior ≠ `π(φ|c)`.  `alignBranch` IS the exact conditional (that is its DB property), so `G_φ` needs
no MH correction and the MwG decomposition is clean.

---

## 3. The two load-bearing requirements

**R1 — the weight must be the EXACT marginal `M(c)`.**  `K_c` targets `π_marg(c)=exp(M(c))`.  My M3a
`marginalReattachWeight` returns `W(c) = getLogForward + m-inv-sub + non-pendant-indel`, which the M3a
oracle showed equals `M(c) + G(c)` where `G(c)` is the TKF92 **joint** pendant-HMM m-from-equilibrium
term (`G≈−3.5`, weakly `Lm`-dependent).  Using `W` (i.e. `getLogForward`) instead of `M` is NOT valid:
`exp(logW_k) = π_marg(c_k)·exp(G(c_k))/g(c_k)` forces `λ(c₀,c_k) ∝ exp(G(c_k))`, which is
destination-only, hence NOT symmetric, so `K_c` would target `π_marg·exp(G) ≠ π_marg`.  **`G` must be
removed** — `M(c) = getLogForward − G + m-inv-sub + non-pendant-indel`.

**R2 — the pendant refresh must be an exact Gibbs.**  `alignBranch` full-envelope (R1 and R2 are the
whole content of the correctness argument; everything else is standard MTM-independence + MwG).

---

## 4. The open question for your review (the crux of R1)

The clean route to an EXACT `M(c)` hinges on the normalisation of the pendant Forward:

- `getLogForward` currently comes from the TKF92 **joint** pair HMM `P(m,x)` (`AlignNodes`,
  `mcmc.ts:633`), which includes generating `m` from equilibrium ⇒ the `G` term.
- If instead the pendant marginal at `c` is read as the log-normaliser of the **conditional** pendant
  realignment (m fixed by its CLV/PSWM, only x's alignment marginalised) — i.e. what `alignBranch`'s
  own Forward computes when it resamples the `(m,x)` branch in the full grafted tree — does that
  normaliser equal `M(c)` directly (no `G`)?

If **yes**, then `M(c)` is exactly the log-normaliser of the same `alignBranch` Forward we already use
for `G_φ` (R2), and R1 is automatic — no separate `G`-recovery, no re-derivation.  If **no** (the
`alignBranch` Forward carries the same `G`), then I need to isolate `G` explicitly (the joint-HMM
m-generation marginal, or reconstruct the conditional pendant HMM that strip-J removed).

**Questions for you:**
1. Is the MwG decomposition of §2 sound as framed (marginal MTM on `c` + exact Gibbs on `φ`)?
2. Is the `alignBranch` Forward normaliser the conditional (no `G`) or the joint (with `G`)?  This
   decides whether R1 is free or needs explicit `G`-recovery.
3. Any objection to the marginal MTM using an external `g` on the coordinate (the M4 seam), given the
   arbitrary-`g`-affects-mixing-not-correctness firewall (`\secref{pluggableattach}`) applies to `K_c`
   the same way it does to `batchReattachMTM`'s branch selection?

---

## 5. Reductions / consistency checks (to gate against, once built)

- **`N=1`, `g` = point mass on `c₀`'s branch:** `K_c` proposes only re-coordinates of the same branch;
  a pure coordinate (split/pendant) move + pendant Gibbs — should match a single-branch
  reattach + `alignBranch`.
- **Marginal-weight oracle:** `M(c)` computed by the implementation must equal the brute-force
  `logSumExp_φ logTarget(H'(c,φ))` (the M3a oracle) to machine precision — this is the R1 gate.
- **Flux-balance DB:** the deferred move must reproduce `_stat_db_batch_reattach`'s numbers (same
  target, same contracted candidate set) — it is a different *proposal* over the identical state space.
- **`alignBranch` exactness** is already gated (full-envelope 100%-accept invariant).

---

## 6. What this is NOT

- Not `batchReattachMTM` (which samples a pendant per candidate and uses the w_z weight).  This defers
  the pendant to the winner and uses the marginal weight; they target the same `π` by different proposals.
- Not dependent on φ-independence (§1) — that was the refuted route.

---

## 7. Implementation sketch (only after approval)

`reattachMTM`-adjacent (or a new `deferredReattachMTM`): reuse `marginalReattachWeightsForEdge` (M4)
for the `M(c)` list (with the R1 `G`-correction), the LLW-independence acceptance, then graft-winner +
`alignBranch`.  DB-gate as §5.

---

## 8. Proposed `batch-reattach.tex` amendment (apply only after approval)

Add a subsection `\secref{deferredpendant}` to Appendix N, after `\secref{batchweight}`:

> **Deferred-pendant selection.**  When the pendant alignment is not required to score a candidate —
> because the trial weight is the pendant-\emph{marginal} $\targetdistribution^{\rm marg}(\history'_k)$
> of \eqnref{batchweight} — the pendant may be sampled for the selected candidate alone.  Write the
> attachment state as $(c,\phi)$ (coordinate $c$, pendant alignment $\phi$) with
> $\targetdistribution(c,\phi)=\targetdistribution^{\rm marg}(c)\,\targetdistribution(\phi\mid c)$.
> The move is the Metropolis-within-Gibbs composition $G_\phi\circ K_c$: $K_c$ is the multiple-try
> independence kernel of \eqnref{batchaccept} on the coordinate marginal
> $\targetdistribution^{\rm marg}(c)$ with weights $W_k=\targetdistribution^{\rm marg}(c_k)/g(c_k)$
> (no pendant drawn); $G_\phi$ is the exact single-branch alignment Gibbs \algoref{alignbranch}
> [Holmes-Bruno] resampling $\phi\mid c^\star$ at the selected coordinate.  Since $K_c$ leaves
> $\targetdistribution^{\rm marg}$ invariant and $G_\phi$ is the exact conditional, the composition
> leaves $\targetdistribution$ invariant.  The weight MUST be the exact marginal (not the joint
> pendant-HMM Forward, which differs by the $m$-generation normaliser); the pendant refresh MUST be the
> exact Gibbs (not the pendant-Forward proposal, whose density is not the conditional).
> \cite{LiuLiangWong2000, HolmesBruno2001, RedelingsSuchard2005}

(Final wording depends on your answers in §4 — in particular whether `M(c)` is the `alignBranch`
Forward normaliser.)
