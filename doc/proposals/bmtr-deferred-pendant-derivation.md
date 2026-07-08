# M3b — deferred-pendant reattachment: derivation (for review)

**Status:** derivation settled with Ian in dialogue; grounded numerically.  Contains a proposed
`batch-reattach.tex` amendment (§7) to apply ONLY after explicit approval (LaTeX is definitive).

**Goal.** A reattachment move that scores each candidate (attachment branch × midpoint+pendant
lengths) by its pendant **marginal** — WITHOUT sampling a pendant alignment per candidate — via the
parallel linear-space Forward, and samples the actual pendant `φ_mx` for the **winner only**.  This is
the payoff the M1–M4 marginal machinery was built for (and where the batched linear-space Forward,
inc 5, pays off — inc 6).

---

## 1. The result, in one line

**The deferred move is `reattachMTM` reorganised to defer the pendant sample — not a new move.  DB is
INHERITED from `reattachMTM`, not re-derived.**  Two auxiliaries, treated differently:

- **Midpoint path** — a triad-HMM *proposal* (Ian: not exact, for efficiency).  Must be SAMPLED per
  candidate and corrected via `logProbMid` / the w_z lifts — `reattachMTM`'s machinery, unchanged.
- **Pendant alignment `φ_mx`** — given the sampled midpoint, the pendant pair-HMM Forward is the
  EXACT conditional `π(φ_mx | h_m, rest)`.  So the pendant is Rao-Blackwellised: scored by its
  marginal `getLogForward` (the batched linear-space Forward over many candidates), with the concrete
  `φ_mx` sampled for the winner only.

## 2. Why the pendant can be deferred but the midpoint cannot (grounded)

The false start (`_diag_pendant_phi_independence`): `logLHPrime(φ) − logProbAlignFwd(φ)` varies ~5.3
nats across sampled trials — so it looked like the pendant mattered.  But that resampled BOTH midpoint
and pendant.  Holding the **midpoint fixed** (`_diag_marginal_G_recovery`) and varying only `φ_mx`:

```
logLHPrime(φ) − logP_pendant(φ) = const    (flat to 3.6e-14, incl. gapped edges B/D)
```

Since `logProbAlignFwd(φ) = logP_pendant(φ) − getLogForward`, this gives

```
logLHPrime(φ) − logProbAlignFwd(φ) = C1 + getLogForward     — φ-INDEPENDENT, given the midpoint.
```

So `reattachMTM`'s per-candidate weight does not depend on which pendant it sampled (the w_z lifts also
exclude the pendant — `destLiftSum = L_lm+L_mn+L_ik`, the `L_mx` subtracted out).  The pendant sample
contributes zero to the weight and only rides into `H'`.  **Mixing corollary** (Ian's question): the
"compare like-to-like" MTM principle — sample the auxiliary whose weight is a noisy one-sample estimate
— applies to the MIDPOINT (a proposal, genuinely noisy) and NOT the pendant (weight exact, noiseless).
The deferred move keeps sampling the midpoint, so like-to-like is preserved exactly where it matters;
deferring the pendant changes neither the weight nor the acceptance.

## 3. The weight (what must be computed cheaply)

`reattachMTM` gets the per-candidate weight `M = C1 + getLogForward` for free from
`logLHPrime − logProbAlignFwd` at its sampled pendant.  The deferred move must produce the SAME `M`
WITHOUT a full Felsenstein per candidate, so it needs `C1` cheaply from `h_m`:

```
M(c) = getLogForward + C1,     C1 = m-inv-sub + non-pendant-indel − G
```

where `G` is m's ancestral (root-length + equilibrium) prior — the joint pendant-HMM's m-generation
term, spurious for the weight because the midpoint already carries m's generation via `logProbMid` +
the (l,m)/(m,n) branch terms.  `marginalReattachWeight` (M3a) already computes `getLogForward +
m-inv-sub + non-pendant-indel = M + G`; the deferred weight is that **minus `G`**.  Recovering `G`
(gated to machine precision against the brute-force marginal oracle) is the one open computational
task (§6); it is an EFFICIENCY requirement (to use the cheap batched Forward), not a correctness one —
the weight itself is exactly `reattachMTM`'s.

## 4. The move

Per candidate `c = (branch (l,n), midpoint lengths, pendant length ℓ_mx [, dated rates])`, drawn from
the external proposal `g` (the M4 seam):

1. **Sample the midpoint** path (triad proposal) → fixes m's columns + `h_m`; book `logProbMid`.
2. **Score the pendant marginal** `getLogForward` (batched linear-space Forward, no traceback) and
   form `M(c) = getLogForward + C1` (§3).
3. Weight `logW_k = M(c_k) + lifts − logProbMid_k − logQ_k` — `reattachMTM`'s weight, pendant-free.
4. Select `c* ∝ exp(logW_k)`; MTM acceptance `min(1, ΣW/ΣW̃)` — `reattachMTM`'s, unchanged.
5. **Sample the winner's pendant** `φ_mx ~` the pendant Forward (exact conditional given `c*`'s
   midpoint) → the concrete `H'`.

DB is `reattachMTM`'s (the weight and acceptance are identical per sampled midpoint; the winner's
pendant is drawn from the same exact conditional).

## 5. Reductions / gates

- **Weight identity:** `M(c)` from §3 must equal `reattachMTM`'s `logLHPrime − logProbAlignFwd` at any
  sampled pendant (φ-flat, already 3.6e-14) AND the brute-force marginal oracle (the `G` gate).
- **Flux-balance DB:** must reproduce `_stat_db_batch_reattach`'s numbers (same target, same candidate
  set; a different *proposal*, so DB is the check that it is a valid proposal).
- **`N=1`, `g` = point mass:** reduces to a single-branch reattach + pendant sample.

## 6. Open computational task (not a correctness question)

`G` recovery: my first analytic guess (`tkf92RootLengthLogProb(Lm) + Σ_cols logSumExp(logπ+seqm)`) was
off by ~18 nats.  Nail the correct m-ancestral-prior term against the oracle so `M(c) = getLogForward +
m-inv + non-pendant-indel − G` matches the brute-force marginal to machine precision.  Task #18.

## 7. Proposed `batch-reattach.tex` amendment (apply only after approval)

Add `\secref{deferredpendant}` to Appendix N, after `\secref{batchweight}`:

> **Deferred-pendant scoring.**  The batched weight of \eqnref{batchweight} is the pendant-\emph{marginal}
> $\targetdistribution^{\rm marg}$ at a sampled midpoint.  Given the sampled midpoint path (fixing the
> attachment node $m$'s columns), the pendant pair-HMM Forward is the exact conditional
> $\targetdistribution(\phi_{mx}\mid m)$ — equivalently, the per-candidate weight
> $\log\targetdistribution(\history'_k)-\log\proposal(\phi_{mx})$ is independent of the sampled pendant
> $\phi_{mx}$ (the pendant lift $L_{mx}$ cancels from \eqnref{batchweight}).  The pendant may therefore be
> scored by its marginal alone — the linear-space Forward of \eqnref{batchforward} — and the concrete
> $\phi_{mx}$ sampled for the selected candidate only, with no change to the weight or the acceptance
> \eqnref{batchaccept}.  The midpoint path remains sampled (it is a triad-HMM proposal, not exact) and
> corrected by $\log h^{\rm mid}_k$.  \cite{LiuLiangWong2000, RedelingsSuchard2005, HolmesBruno2001}

---

## 8. Superseded framing (kept for the record)

An earlier draft framed this as a Metropolis-within-Gibbs with the whole local alignment marginalised
(marginal MTM on the coordinate + exact Gibbs on the pendant).  That is WRONG: the midpoint path is a
triad-HMM proposal, not exactly marginalizable, so there is no exact triad normaliser to weight by.
The correct construction keeps the midpoint sampled (§1); only the pendant is Rao-Blackwellised.
