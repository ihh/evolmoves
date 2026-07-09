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

### Policy form — additive residual on log-weights
```
log p(m | x) = log w_m + f_θ(m; state) − logZ(x),   over the active set A = { m : w_m > 0 },
logZ(x) = logSumExp_{m∈A} ( log w_m + f_θ(m; state) )
```
- **`f_θ ≡ 0` ⇒ bit-identical to today's fixed-weight runner** (`logZ` is state-independent, the
  correction is exactly 0). This is the positive-control baseline.
- **Mask = the active set `A`** (nonzero-weight, non-disabled moves — a RUN CONSTANT, e.g. Mode-2 /
  `--sample-tkfdp` gating). Same support at `x` and `x'` ⇒ the correction is always finite; no
  support-asymmetry rejects.
- **ε-mix** the neural distribution with the base weights (`(1−ε)·softmax + ε·w/Σw`) to floor every
  active move's probability ⇒ bounded correction variance + guaranteed ergodicity.
- **Amortized cost:** `p(·|x)` is cached from the previous iteration (on accept, the proposed-state
  policy becomes the current one) ⇒ ~one neural forward per iteration, not two.

> **DEPENDENCY (hold):** the "active set = nonzero-weight moves" contract reads the move-weight
> representation directly. That representation is being restructured (UI agent, incoming merge to
> main). The policy module + `selectMove` hook + DB gate are BLOCKED on that merge; the refactor and
> docs are not.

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
- **M-A0** — (a) planning docs + the `ts/nn/` refactor [independent, doing now]; (b) **HELD on merge:**
  the `f_θ≡0` `selectMove` hook + `_stat_db_movetype_selection` gate. Land (b) before any architecture.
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
