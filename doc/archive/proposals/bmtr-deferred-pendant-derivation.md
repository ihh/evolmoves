# M3b — deferred-pendant reattachment: derivation (for review)

**Status:** COMPLETE — shipped, DB-validated (§6).  The `batch-reattach.tex` amendment (§7) is
APPROVED and APPLIED (`\seclabel{deferredpendant}`, Appendix N).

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

## 3. The weight: `deferredWeight = logW − G` (= reattachMTM's weight, EXACT)

```
logW           = getLogForward + m-inv-sub + non-pendant-indel        (the (target − align) part)
deferredWeight = logW − tkf92RootLengthLogProb(Lm)                    (Lm = m's column count)
```

`deferredWeight` is the EXACT pendant marginal `logSumExp_{DISTINCT alignments} logTarget(H')` AND
equals `reattachMTM`'s actual per-candidate weight `logLHPrime − logProbAlignFwd`.  Two independent
machine-precision gates: `reattach-marginal-weight.test.ts` (vs brute-force marginal, 7e-15) and
`deferred-reattach-weight-identity.test.ts` (vs `reattachMTM`, 1.4e-14).  The full move weight adds
`+ lifts − mid − q` (the coordinate/midpoint terms `reattachMTM` computes anyway); DB inherited.

The single correction is `G = tkf92RootLengthLogProb(Lm)`, m's TKF92 length prior: `getLogForward`'s
joint pendant HMM double-counts m's generation, which the sampled-midpoint terms already carry, so it
is SUBTRACTED.

**Two retracted red herrings** (recorded so they are not re-attempted): (i) I first said "no G" —
wrong; the direct anchor vs `reattachMTM` shows `G` IS subtracted.  (ii) The "~3.5-nat offset / ~0.05
state-path augmentation" I saw between `logW` and the brute-force marginal was NOT a real term — it was
an alignment DOUBLE-COUNTING bug in the oracle's enumeration (summing over state PATHS, so a gap region
with both inserts and deletes was counted once per interleaving, though `logTarget` already ₂F₁-sums
those orderings).  `Forward = Σ_{DISTINCT alignments} 2F1` holds exactly (`_diag_forward_equals_2f1_sum`);
with the deduped enumeration the offset vanishes and `deferredWeight == marginal` to 7e-15.

## 4. The move

Per candidate `c = (branch (l,n), midpoint lengths, pendant length ℓ_mx [, dated rates])`, drawn from
the external proposal `g` (the M4 seam):

1. **Sample the midpoint** path (triad proposal) → fixes m's columns + `h_m`; book `logProbMid`.
2. **Score the pendant marginal** `getLogForward` (batched linear-space Forward, no traceback) and
   form `deferredWeight_k = getLogForward + m-inv-sub + non-pendant-indel − tkf92RootLengthLogProb(Lm)` (§3).
3. Weight `logW_k = deferredWeight_k + lifts − logProbMid_k − logQ_k` — `reattachMTM`'s weight, pendant-free.
4. Select `c* ∝ exp(logW_k)`; MTM acceptance `min(1, ΣW/ΣW̃)` — `reattachMTM`'s, unchanged.
5. **Sample the winner's pendant** `φ_mx ~` the pendant Forward (exact conditional given `c*`'s
   midpoint) → the concrete `H'`.

DB is `reattachMTM`'s (the weight and acceptance are identical per sampled midpoint; the winner's
pendant is drawn from the same exact conditional).

## 5. Weight-matching is necessary, NOT sufficient — the proof is the involution

The ungapped anchor showed `deferredWeight == reattachMTM`'s `logLHPrime − logProbAlignFwd` (1.4e-14),
but the GAPPED anchor (`deferred-reattach-weight-gapped.test.ts`) shows they DIVERGE by up to ~0.4 nat
for sampled midpoints whose pendant alignment has multiple state paths.  Evidence (not hypothesis):

- Full envelopes throughout (`bandWidth=Infinity`; `mcmc-runner.ts:2419` threads it to the forward).
- `AlignNodes` (`mcmc.ts:648-652`) returns TWO quantities: `logProbAlignFwd` = the sampled **state-path**
  density (from `traceback`), and `getLogForward` = the **alignment marginal** (the comment: weight "by
  the marginal rather than a sampled-alignment estimate").
- So `reattachMTM`'s weight is a sampled-**path** estimate; `deferredWeight` is the alignment **marginal**
  (= the true target pendant marginal, brute-force-gated to 2.8e-14 on the gapped fixture).  They
  coincide only when the pendant alignment is 1:1 with its state path (single-path, e.g. all-match).

**So the deferred move is genuinely a DIFFERENT move from `reattachMTM` off the single-path case, and
its DB is NOT inherited by weight-matching.**  It is `reattachMTM` with the pendant **Rao-Blackwellised**
(the `AlignNodes` path-sampling replaced by the `getLogForward` marginal; the pendant sampled for the
WINNER only).  Correctness must be proven by the matched-reverse **involution** on the state-path
auxiliaries — carried on ALL branches — which is `reattachMTM`'s actual DB machinery, harder here because
the midpoint sub-move itself already carries state paths on `(l,m),(m,n)` (Ian: >2 branches sampled).

### 5.1 The auxiliary state
`reattachMTM` per trial samples state paths on the source set `{(i,j),(j,k),(j,x),(l,n)}` (via
`SamplePaths` → the lifts), the midpoint split `{(l,m),(m,n)}` (via `SampleMidpoint`), AND the pendant
`{(m,x)}` (via `AlignNodes`).  The **deferred** move samples everything EXCEPT the pendant: the pendant
`{(m,x)}` is integrated (`getLogForward`) in the per-candidate weight, and its path is instantiated only
for the selected winner (a fresh `AlignNodes` draw = the exact conditional given the winner's midpoint).

### 5.2 The Rao-Blackwell is EXACT (the firewall closes)
`reattachMTM`'s per-trial weight is `W(c,φ) = (logLHPrime(c,φ) − logProbAlignFwd(φ)) + destLiftSum(c)
+ log lenLn − logProbMidFwd(c)`, with `φ` the sampled pendant path and `logProbAlignFwd(φ)=log q(φ|c)`
its sampling density, so `exp(logLHPrime−logProbAlignFwd) = target(c,φ)/q(φ|c)`.  Integrate the pendant:

```
W_marg(c) = log Σ_φ q(φ|c)·exp(W(c,φ))  restricted to the target part
          = log Σ_φ target(c,φ) + destLiftSum(c) + log lenLn − logProbMidFwd(c)
          = deferredWeight(c)      + destLiftSum(c) + log lenLn − logProbMidFwd(c)
```
(`deferredWeight(c) = log Σ_φ target(c,φ)` is the exact pendant marginal — the brute-force gate, 2.8e-14).

**The winner's pendant must be drawn from the WEIGHT-TILTED conditional**, not plain `q`:
```
q(φ|c*)·W(c*,φ)/W_marg(c*)  =  target(c*,φ) / Σ_φ target(c*,φ)  =  π(φ | c*)   — the EXACT posterior.
```
and that is exactly what `AlignNodes`' Forward traceback samples (∝ `target(c*,φ)`, normaliser
`getLogForward = Σ_φ target`).  So "select `c* ∝ W_marg`, then draw the winner's pendant from the
`AlignNodes` conditional" reproduces the joint `(c*,φ*) ∝ W(c,φ)` EXACTLY — the RB is not an
approximation.  Equivalently: an MTM over `(branch, split, midpoint paths)` with the pendant-integrated
weight `W_marg`, composed with an exact Gibbs draw of the winner's pendant.

### 5.3 Why the involution then closes
The MTM auxiliaries that the matched-reverse involution `R` acts on — the source `{(i,j),(j,k),(j,x),(l,n)}`
and midpoint `{(l,m),(m,n)}` state paths, and the `lenLn/lenIk` Jacobian — are UNCHANGED from
`reattachMTM` (whose involution is DB-validated, `_stat_db_pga_mtm_wz`).  The only change is that the
pendant `(m,x)` path is no longer one of them: it is integrated in `W_marg` and re-drawn (fwd) from
`π(φ|c*)` / matched (rev) by the home's existing `φ_jx` (which under the same exact conditional has
density `π(φ_jx|home)`).  Because the tilted winner-draw is the exact posterior (§5.2), the pendant
densities cancel against the marginal and add NOTHING to the acceptance beyond `W_marg` — the firewall.
So the deferred move is `reattachMTM`'s involution with one auxiliary Rao-Blackwellised, and it is
`π`-invariant.  The flux-DB gate is the empirical backstop, not the proof ([[reason-dont-experiment-for-db]]).

### 5.4 Reductions / gates
- **Weight identity (necessary):** ungapped 1.4e-14 (`deferred-reattach-weight-identity`); brute-force
  marginal 7e-15 (`reattach-marginal-weight`) / 2.8e-14 gapped (`deferred-reattach-weight-gapped`). PASSING.
- **Move reduction (single-path ⇒ plain BMTR):** on an ungapped fixture the deferred move and plain BMTR
  (same rng) select the same candidate + propose the same h', `logA` to 7e-15 (`deferred-reattach-move`,
  REDUCTION). PASSING.  Gappy live-chain smoke: 54/100 accepts, valid, no throws. PASSING.
- **Flux-balance DB (the involution's empirical backstop): PASSED.** `_stat_db_deferred_reattach` (the
  `reattachMTM`/BMTR flux methodology, `deferPendant:true`, divergent length-5 fixture ⇒ multi-state-path
  pendants where `deferredWeight ≠ logLHPrime − logProbAlignFwd`) — exhaustive-uniform + subsampled-
  carried-resampled-Exp-prior, both `maxDev < 0.5` for BOTH forwards:
  - correctness-first (`pruneGraftAlignForward`): 0.284 / 0.430.
  - Phase A (`pruneGraftDeferredForward`, the shipped forward): 0.333 / 0.341.

## 6. Status — COMPLETE

The deferred-pendant reattachment move is done end-to-end:
- **Correctness:** derivation (involution, RB firewall) + weight (machine precision) + **DB (both flux
  gates pass, both forwards: 0.284/0.430 correctness-first, 0.333/0.341 Phase A)**.
- **Phase A** (midpoint-only scoring forward + winner-only pendant Gibbs): the shipped `deferPendant`.
- **Phase B** (`batchedDeferredWeights` wired into the batch-block forward loop): **bit-identical** to
  the per-candidate Phase A path (trajectory hash `f080dd86` verified via git stash ⇒ inherits Phase A's
  DB validation, no gate re-run) — the clean-start de-risker was bit-identity, not a slow gate.
- **GPU:** `gpuBatchDeferredForward` (inc-5 dispatch, shared descendant, length-bucketed, diagonalise-once
  premultiply) as `deferBatchImpl`, TS fallback; GPU-vs-TS parity 1.9e-6 on 2× RTX 2080 Ti.
- **Integration:** CLI `--bmtr-defer-pendant` → runner → dispatch; end-to-end `mcmc` run verified.

The N per-candidate pendant Forwards are now ONE batched GPU dispatch + one traceback for the winner.

## 7. `batch-reattach.tex` amendment — APPLIED (`\seclabel{deferredpendant}`, Appendix N)

Added to Appendix N, after `\secref{batchweight}`:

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
