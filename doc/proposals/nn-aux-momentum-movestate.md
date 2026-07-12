# Auxiliary-momentum (Hamiltonian-style) moveState for the move-type NN kernel

**Status:** DESIGN (2026-07-12). Branch `nn-kernel`. Implements the `f564bee` sketch + Ian's
2026-07-12 direction ("the energy idea"). DB argument first (project rule: reason for DB, don't
experiment); implementation + gates after.

## Motivation

Plain MCMC is diffusive and MEMORYLESS (Markov) — the worst case for RL's persistent-state,
plan-ahead machinery, and the reason "play to win" leaks out as churn (see
`[[mcmc-rl-tension-momentum-bridge]]`). HMC's momentum replaces diffusion with BALLISTIC motion and
gives the sampler memory. This move gives the move-type policy its own auxiliary "momentum" state `u`
so it can sustain a productive direction (e.g. keep firing topology moves) across steps, rather than
re-deciding myopically each iteration — turning the RL framing from forced to natural.

## Augmented target

Augment the target with a discrete auxiliary vector `u` with a FIXED marginal:

    Π(x, u) = π(x) · p(u),   u ∈ {0, …, K−1},   p(u) = 1/K  (uniform).

("4-dimensional state vector" ⇒ K = 4 as the v1 cardinality; `u` one-hot as a 4-vector.) The chain
samples Π; the u-marginal is uniform by construction, so **marginalising u recovers π(x) exactly** —
`u` cannot bias WHERE the chain settles, only HOW it proposes. K = 1 ⇒ `u` trivial ⇒ bit-identical to
the stateless move-type MLP (the reduction gate).

## The net

The MLP input gains the current `u` (one-hot): input = `[features(x); onehot(u)]` (featDim + K). Two
heads:
- **move-class logits** `g_θ(c; x, u)` — the existing head, now u-conditioned.
- **u-transition logits** `h_θ(u'; x, u)` — NEW head, K outputs ⇒ `q(u'|x,u) = softmax(h_θ)`.

## Per-iteration algorithm (a cycle of Π-preserving sub-moves)

1. **Move selection (x-move), u fixed.** Sample `m ~ p(m|x,u) ∝ w_m·exp(g_θ(class(m);x,u))`; execute
   `m → x'` (the move kernel returns its own `logHR`). Correction `Δsel = log p(m|x',u) − log p(m|x,u)`.
   Accept with `logHR + Δsel` (the existing `kernelAccept` 3rd-arg path).
2. **u-transition, x fixed.** Propose `u' ~ q(u'|x,u)`; accept with
   `min(1, [p(u')·q(u|x,u')] / [p(u)·q(u'|x,u)]) = min(1, q(u|x,u')/q(u'|x,u))` — `p(u)` uniform cancels.
   (A Metropolis move on `u` alone, targeting the uniform `p(u)`, conditioned on the current `x`.)
3. **Periodic refresh.** Every R iters, draw `u ~ uniform` (Gibbs on `p(u)`, always accepted) — the
   HMC momentum-refresh analog; guarantees u-ergodicity.

## DB argument (why Π is invariant, hence π(x) is exact)

Each sub-move preserves `Π(x,u) = π(x)p(u)`:
- **Step 1** for FIXED `u` is the existing move-type policy: move-SELECTION is a proposal weight, and
  by the Extension-I / selection-firewall lemma arbitrary selection weights preserve π once the exact
  `Δsel` correction is applied (`[[flux-db-blind-to-selection-potential]]` — DB gate is target-law, not
  flux). Conditioning `g_θ` on `u` only changes the proposal weights; `u` is held fixed, so π(x) is
  preserved for every value of `u`, hence π(x)·p(u) is preserved.
- **Step 2** is standard MH targeting `p(u)` (uniform) with proposal `q(·|x,·)`, `x` fixed ⇒ preserves
  `p(u)` and touches nothing in `x` ⇒ preserves `π(x)·p(u)`. `q` may be ANY (learned) categorical: the
  ratio makes it exact; a bad `q` costs mixing, never correctness.
- **Step 3** is a Gibbs draw from `p(u)` ⇒ preserves `p(u)`.
A cycle of Π-preserving kernels is Π-invariant; marginal over `u` = π(x). **Ergodicity:** refresh
covers u-space; the x-moves cover x-space as before (the composite is irreducible on x for any u).

## Why it can help — and the load-bearing caveat

`u` persists across steps (steps 1–2 change it slowly; refresh occasionally resets it), so a
u-conditioned policy can keep firing a productive class (topology) for a RUN of steps — ballistic, not
per-step-independent. **But `u` is only USED if the reward credits the persistence it enables.** Under
a myopic reward the MLP's optimum ignores `u` (learns a u-independent `g_θ` + arbitrary `q`) — still
DB-valid, just degenerate to the stateless kernel. So this MUST pair with the long-window / ESS reward
(the τ_corr-matched window, or the actor-critic). That pairing is the whole point: momentum gives the
policy something to plan over, and the long-horizon reward gives it a reason to.

## Training

REINFORCE over the augmented action `(m, u')` per step: the policy log-prob is
`log p(m|x,u) + log q(u'|x,u)` (both heads), advantage from the windowed-MSD/ESS reward. The u-transition
log-prob enters the score function exactly like the move-class log-prob (same `A·(∇log π)` machinery);
`h_θ` is trained by the same closed-form MLP backward extended to the second head.

## Implementation plan

1. Chain-state: carry `u` (a small integer) alongside the history in the experiment harness (auxiliary,
   NOT part of the DB-critical `ChainState.extra` slots — it lives in the policy/runner loop for the
   experiment; a production version would formalise it).
2. `mlp-head.ts`: input dim +K; add the K-output u-transition head; extend forward/backward + the
   REINFORCE gradient to both heads (finite-diff gated, as the current head is).
3. Runner/harness: steps 1–3 above; `u` threaded into featurization; refresh interval R (e.g. 20).
4. Gates: **K=1 ⇒ bit-identical** to the stateless MLP (reduction). **DB gate** = target-law on a small
   fixture (the augmented chain's x-marginal matches π, like `_stat_db_movetype_selection`) — NOT flux.
   `q` uniform + u-independent `g_θ` ⇒ reduces to stateless (control).
5. Benchmark: augmented vs stateless MLP vs fixed calibrated policy on **topology ESS** at adequate
   chain length + the τ_corr-matched reward.

## Deferred / alternatives

- Gaussian `u` (the direct momentum analog; deterministic leapfrog-like transform ⇒ a Jacobian in the
  acceptance) — v1 is discrete + categorical (no Jacobian, easiest).
- Larger K / structured `u` (a 4-vector of independent categoricals = K=2⁴ etc.).
- The **SA-as-MLE** framing (`[[mcmc-rl-tension-momentum-bridge]]`): if mixing-RL keeps fighting churn,
  the momentum idea transfers cleanly to annealed optimization where "play to win" has no DB tension.
