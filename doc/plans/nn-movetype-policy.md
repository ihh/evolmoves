# Neural move-type proposal (axis A) — plan

**Status:** planning, decisions locked with Ian (2026-07-09). Refocus of the neural-kernel program
away from reattachment-location scoring (axis C — parked on the surrogate likelihood) toward
proposing the **move type** (A), and later the **locus** (B). Sibling docs: `tree-mp-framework.md`
(the shared Mamba/GCN substrate, §1–8), `nn-attach-reattach-INVESTIGATION.md` (the parked axis-C
reattach/mixing worklist, formerly `tree-mp-framework.md` §0). Memory: [[nn-kernel-signal-thesis]],
[[nn-kernel-status]].

## 0. The three proposal axes

Every MCMC iteration nests three choices. Only the first is being learned now:

| Axis | Choice | Current mechanism | Code |
|---|---|---|---|
| **A — move type** | which kernel to fire | fixed / ESJD-adapted but **state-independent** weights | `mcmc-runner.ts` `selectMove()` |
| **B — locus** | which node/branch it acts on | mostly uniform inside each kernel | inside each move |
| **C — attachment** | where a pruned subtree regrafts | **surrogate likelihood** (carried-CLV) — PARKED | `attachmentPolicy`, `priors.ts` |

Axis C's neural residual seam (`attachmentPolicy.candidateScorer` / `attachmentResidual`) stays in the
tree, off by default and bit-identical when unset; it is quarantined under `ts/nn/attach/` and NOT
touched by axis-A work. The reattachment default is (and remains) the carried-CLV surrogate.

Per [[nn-kernel-signal-thesis]]: the winnable axes are the **move-distribution head** and long-horizon
strategy — NOT the local likelihood (which is near-optimal locally). Axis A is exactly the
move-distribution head.

## 1. Correctness — the load-bearing selection-ratio term

Today's mixture is DB-safe *because the weights are state-independent*: `p(m|x)=w_m` cancels in every
acceptance ratio, so no move-type term appears. Making `p(m|x)` **state-dependent** (neural) breaks
that cancellation, so the ratio must carry it back. For a move type `m` proposing `x→x'`:

```
log A  =  logHR_m                         (the move's own MH ratio, unchanged)
        + log p(m | x')  −  log p(m | x)  (the selection-ratio correction — NEW)
```

Each built-in move type is self-inverse at the *type* level (NNI reverses via NNI, SPR via SPR,
realign via realign), so the reverse selects the same `m`; the term is just the policy's log-ratio
between the proposed and current states. `logHR_m` already contains the move's internal proposal +
target ratio — the correction is the only addition, applied uniformly to every move type.

**This is the OPPOSITE of the axis-C firewall.** In C the residual rode a *within-proposal
multiple-try* selection where the Hastings self-corrects and arbitrary weights are free
([[prunegraftalign-mtm-wz-db-exact]], the Extension-I firewall). In A the policy is the *outer kernel
choice*, so the term is **required, not free**. That distinction drives the DB gate (§4).

### Policy form — CLASS × SUBTYPE FACTORED additive residual (decided 2026-07-09)
The selection distribution mirrors the weight model's two levels `w_i = C_class · m_i`:
```
p(m | x)        = p(class(m) | x) · p(m | class(m), x)
p(class | x)    = softmax_class   [ log Ĉ_class + g_θ(class; x) ],   Ĉ_class = Σ_{i∈class} w_i
p(m | class, x) = softmax_{i∈class}[ log m_i    + h_θ(m; class, x) ]
```
Equivalently per move, `log p(m|x) ∝ log w_m + r(m,x)` with `r(m,x) = g_θ(class(m),x) + h_θ(m,x)` — the
hook only needs the FLAT `r(m,x)`; the factorization is how a real `f_θ` decomposes, not a separate
sampling path (sampling stays a single inverse-CDF draw over `W_m = w_m·exp(r)`).
- **Why factored:** (1) `p(class|x)` is the learned state-dependent version of the user's manual
  `C_class` lever — `C_class(x)` — and `m_i` stays with the existing ESJD within-class adapter, so the
  neural policy slots into the class layer without stepping on it; (2) the class level is where the
  long-horizon strategic signal lives ([[nn-kernel-signal-thesis]]) and is low-dim (~5 classes) ⇒ easy
  to learn, interpretable; (3) any `p(m|x)` factors this way exactly ⇒ no loss of generality.
- **FIRST learned head (M-A2, Ian 2026-07-09): CLASS HEAD ONLY** — `g_θ(class;x)`, `h_θ≡0`. A learned
  `C_class(x)`; within-class mix left to ESJD adaptation. Subtype head `h_θ` is a later refinement.
- **`g_θ≡0, h_θ≡0` (i.e. `r≡0`) ⇒ `p(m|x)=w_m/Σw`** = today's `selectMove` distribution EXACTLY:
  `p = (Ĉ_class/Σ)·(w_i/Ĉ_class) = w_i/Σ`. Sampled by single inverse-CDF over `W_m` with one `rng()`
  draw ⇒ bit-identical (no extra RNG). Positive-control baseline.
- **`w_m` / `m_i` / `Ĉ_class` come from the landed model** (`sampler-intent-redesign.md` §2, merged
  2026-07-09): `m_i` = within-class `moveWeights` (ESJD adaptation retunes it within class), `C_class` =
  cross-class `classWeights` lever, `w_i = C_class·m_i`; `moveRegistry[name].class` → `MoveClass`. In the
  runner the effective weights are the `wAS…wTVS` `let`s (`mcmc-runner.ts:3430+`) `selectMove` scans, and
  `Ĉ_class = Σ_{i∈class} w_i` is the per-class total (add the per-class sum alongside `mwClassTotals`).
- **Mask = the active set `A`** (nonzero-weight, non-disabled moves — a RUN CONSTANT, e.g. Mode-2 /
  `--sample-tkfdp` gating, plus any `C_class = 0`). Same support at `x` and `x'` ⇒ the correction is
  always finite; no support-asymmetry rejects.
- **ε-mix** the neural distribution with the base weights (`(1−ε)·softmax + ε·w/Σw`) to floor every
  active move's probability ⇒ bounded correction variance + guaranteed ergodicity.
- **Amortized cost:** `p(·|x)` is cached from the previous iteration (on accept, the proposed-state
  policy becomes the current one) ⇒ ~one neural forward per iteration, not two.

> **DEPENDENCY (RESOLVED 2026-07-09):** the "active set = nonzero-weight moves" contract reads the
> move-weight representation, which was restructured to the class×move product model (merged into
> nn-kernel, merge `845f4d2`). M-A0(b) — the `selectMove` hook + DB gate — is now UNBLOCKED and builds
> against `w_i = C_class · m_i`.

## 2. Architecture — Mamba/GCN → graph readout → masked softmax

Axis A needs a **graph-level** readout (contrast: C is per-candidate):

```
per-node structural embedding   ← nn/shared/tree-mp.ts   (GCN message passing on the tree)
per-node sequence embedding     ← nn/shared/ssm.ts       (bidirectional Mamba row encoder)
        │  graph-level pool (mean / attention) + global features
        │  (n_leaves, logL, alignment length, recent per-move accept rates, phase/iter)
        ▼
   MLP → logits over active set A → ε-mixed masked softmax → p(·|x)
```

Reuse: `nn/shared/tree-mp.ts` (the GCN substrate, anchored on `insideOutsideMessages` post-merge) and
`nn/shared/ssm.ts`'s Mamba encoder are directly reusable; `nn/shared/reward.ts` (windowed MSD/ESS) is
move-agnostic. The axis-C cross-attention (`nn/attach/attention.ts`, query = prune context) is NOT
reused; if A wants attention pooling, lift the pooling primitive to `nn/shared/` then.

## 3. Code layout (full `ts/nn/` subdir — decided)

```
ts/nn/shared/     tree-mp.ts  ssm.ts  reward.ts  trajectory-logger.ts   (substrate; move-agnostic)
ts/nn/attach/     features.ts  attention.ts  train.ts                   (axis C — quarantined, parked)
ts/nn/movetype/   policy.ts  features.ts                                (axis A — NEW; built after the merge)
ts/experiments/nn-attach/   measure, oracle-mixing, replay, pfam*, train-run   (axis-C experiments)
```
`felsenstein-marginals.ts` / `carried-clv.ts` stay at `ts/` (production + the reproduce-Felsenstein
oracle). The refactor is a **pure move + import fixup** — no logic change; generalizing `ssm.ts`
(dropping the C-specific prune-query coupling) and extracting a generic JSONL core from
`trajectory-logger.ts` are M-A1 follow-ons, not part of the move.

**Runner integration (after the merge):** `selectMove()` gains a neural path sampling from `p(·|x)`;
the accept computation adds `log p(m|x') − log p(m|x)` for every move type; a `--nn-movetype-policy`
flag (default off ⇒ the `f_θ≡0` bit-identical baseline).

## 4. DB gate (`_stat_db_movetype_selection`) — the decisive control

On the flux-balance harness, a three-way contrast that proves the correction is load-bearing:
- **Positive control:** arbitrary frozen `f_θ ≠ 0` **with** the correction ⇒ flux balance holds.
- **Negative control:** same `f_θ` **without** the correction ⇒ flux breaks (stationary shifts).
- **Reduction:** `f_θ ≡ 0` ⇒ bit-identical to the fixed-weight runner.

The A-analog of `_stat_nn_control_firewall` (C), but demonstrating the OPPOSITE: here the term is
required. Reason the reversibility first, gate as backstop ([[reason-dont-experiment-for-db]]).

## 5. Training / RL (M-A3)
Reward = windowed MSD / ESS-per-compute (`nn/shared/reward.ts`, reuse). Trajectory logger gets a
move-type schema (chosen type + masked logits + reward). Offline REINFORCE / RLOO on the logs, same
framing as the (parked) axis-C training. CPU-isolated A/B vs the fixed-weight baseline
([[timed-ab-needs-cpu-isolation]]).

## 6. Milestones
- **M-A0(b0)** — [DONE 2026-07-09] spec-fidelity refactor (Ian: the LaTeX writes every move to `\Return`
  a Hastings ratio; the kernel accepts — the impl had drifted to self-accepting moves). Introduced
  `MoveProposal` + the single pure `kernelAccept(proposal, extraLogHR)`; converted EVERY mover (align
  family, `reattachMTM`, TS/BS, slice, tkfdp, termOp) to pure proposals; the runner does ONE
  `kernelAccept` at the dispatch point. Bit-identical (full suite green bar the env ledger test). The
  axis-A `Δsel` now plugs in as `kernelAccept`'s 3rd arg. Commits: MoveProposal/kernelAccept + align →
  reattachMTM → standalone movers → runner single-accept.
- **M-A0(b)** — [DONE 2026-07-09] the move-type policy hook + DB gate. `ts/nn/movetype/policy.ts` (class-head
  `p(m|x) ∝ w_m·exp(g_θ(class))` + pure helpers) + `MCMCConfig.moveTypePolicy`; the runner samples from the
  policy and composes `Δsel = log p(m|x') − log p(m|x)` into the single `kernelAccept` (Gibbs Metropolised on
  `Δsel` with its own draw). `g_θ≡0` ⇒ same distribution as `selectMove`; off ⇒ bit-identical. **DB gate**
  `_stat_db_movetype_selection` (target-law, NOT flux — flux is blind to a missing selection weight
  [[flux-db-blind-to-selection-potential]]): mean-alignment-length vs baseline — REDUCTION Δ=0.000, POSITIVE
  (correction) Δ=−0.020, **NEGATIVE (no correction) Δ=+0.202** ⇒ the correction is load-bearing. Deferred: SBC-
  with-topology (definitive target check); ε-mix for bounded variance/ergodicity; the subtype head `h_θ`.
- **M-A1** — [IN PROGRESS] (a) [DONE] the canonical graph/state featurizer `nn/movetype/features.ts`
  (`extractMoveTypeStateFeatures`, FROZEN v1: bias/nLeaves/alignLen/alignLenPerLeaf/meanBranchLen/branchLenCV/
  gapFrac/meanLeafSeqLen — all counts/ratios/SORTED-multiset reductions ⇒ order+label-invariant) + the
  invariance gate `nn-movetype-features-invariance` (bit-identical under insertion-reorder + a genuine
  clade-swap relabel — the DB-safety gate, since flux is blind to a selection-weight bug).  NOTE: the residual
  must be a function of the STATE only (not chain history) for `p(m|x)` to be well-defined — so recent-accept-
  rates etc. are OUT (long-horizon/memory needs an augmented state, F5.11, not the featurizer).  (b) [DONE] the
  move-type trajectory logger `nn/movetype/trajectory-logger.ts` (`makeMoveTypeLogger` → the runner
  `onMoveTypeSelection` callback: one JSONL row/iter = features + chosen `MoveClass` + `log p(class|x)` +
  accepted; `attachMoveTypeRewards` joins the move-agnostic windowed-MSD reward offline). Pure sink ⇒ off =
  bit-identical. Test `nn-movetype-logger` (row schema, class law Σp=1, policy up-weights topology, join).
  NOTE: the featurizer is now chain-reachable via the logging path but only READS state for a SINK (not a live
  residual), so its `sqrt` is not yet chain-critical; route through `Util.*` when a live residual consumes it.
- **M-A2** — (a) [DONE] the LINEAR class head `nn/movetype/class-head.ts` (`makeLinearClassHead(weights)` →
  a `MoveTypePolicy` with `g_θ(class;x) = w_class·features(x)`, features memoised by history identity). The
  class-head analog of the axis-C linear residual; zero weights ⇒ bit-identical (gated by `nn-movetype-class-head`:
  Object.is logLikelihood trace vs no-policy on a no-term-op fixture; a topology-favoring head proposes nni
  >1.3× baseline). Chain-eligible now — featurizer `sqrt` / head `min` are det-math-safe (not flagged).
  (b) [LATER] the Mamba/GCN per-node featurizer → graph pool (richer inputs, SAME head shape) — only if the
  linear head shows signal.
- **M-A3** — (a)+(b) [DONE] the trainer + pipeline. `nn/movetype/train.ts`: `π_w(class|x)=softmax(logged
  classLogProbs + w_c·features)`, `softmax(log p)=p` ⇒ `w=0` = the logged policy ⇒ one step from fresh data is
  ON-POLICY (the axis-C biased-off-policy trap noted; use the re-log loop, not many epochs on a fixed batch).
  Per-class weights + shared features ⇒ clean score function; `classPolicyGradient` FD-gated (`nn-movetype-train`,
  maxErr<1e-4, learns a planted signal). End-to-end integration `nn-movetype-train-integration` (log →
  windowed-MSD reward → REINFORCE step → deploy → re-run composes). (c) [NEXT — RESEARCH] the multi-step
  on-policy loop + measure on **ESS** (per iteration, deterministic — NOT ESS/second, Ian
  [[movetype-train-eval-on-ess-not-per-second]]): trained-policy chain vs fixed-weight baseline at a FIXED
  ITERATION budget (no CPU isolation needed), on a HEADROOM fixture. Optional wall-clock number = a POST-HOC
  rescale by empirically-measured per-move RATES (a cheap microbenchmark), never in training. Reward = the
  windowed-MSD (already per-iteration/time-free ⇒ already ESS-flavoured). Empirical question: does a
  state-dependent CLASS allocation beat the fixed `C_class` mix per ATTEMPT? Only if YES is M-A2(b) (the
  Mamba/GCN featurizer) worth building.

## Pipeline status (2026-07-09) — axis-A is END-TO-END, gated
`kernelAccept` seam (→ main #36) · policy hook + `Δsel` (`_stat_db_movetype_selection`) · featurizer
(`nn-movetype-features-invariance`) · logger + reward (`nn-movetype-logger`) · linear class head
(`nn-movetype-class-head`) · REINFORCE trainer (`nn-movetype-train`) · e2e pipeline
(`nn-movetype-train-integration`). Remaining = the research MEASUREMENT (M-A3(c)) + the M-A2(b) architecture.
- **M-A1** — graph featurizer (`nn/movetype/features.ts`) + move-type trajectory logger + reward wiring.
- **M-A2** — the Mamba/GCN graph readout head (`nn/movetype/policy.ts`).
- **M-A3** — train + measure ESS/second vs the fixed-weight baseline.

## 7. Spec (Amendment Waiver)
`doc/tex/nn-kernel.tex` (the axis-C additive-residual seam) is untouched. The axis-A selection-ratio
correction gets a NEW section under the waiver ([[amendment-waiver]]) — md proposal first, applied
once a variant beats baseline. Not blocking the scaffolding.

## 8. Axis B (locus) — designed-for, not built
The policy hook is shaped so B slots in later as a joint `p(m, node | x)` with the same
selection-ratio correction over the joint. Strictly A-first for now (one new DB term at a time).
