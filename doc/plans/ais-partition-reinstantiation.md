# Re-instantiating the coevolution partition across alignment-changing moves: an AIS / pseudo-marginal design

**Status:** design / proposal
**Scope:** MCMC kernel design for the coupled (coarse, fine) state space
**Audience:** anyone touching the sampler core, the partition-likelihood hooks, or the proposal set

---

## 1. The problem

The sampler targets a joint posterior over a **coarse state** $A$ and a **fine state** $B$:

$$
\pi(A, B)\;\propto\; p(A)\,p(B)\,\ell(A, B).
$$

- **Coarse state $A$** — phylogenetic tree $\tau$, multiple sequence alignment $M$, and the per-position ancestral presence/absence profile.
- **Fine state $B$** — a partition of alignment **columns** into coevolving groups vs. singletons (equivalently, the set of coevolution coupling edges/arcs). $p(B)$ is the CRP / Dirichlet-process partition prior over columns.
- **Likelihood $\ell(A, B)$** — the product of Felsenstein sums: singleton columns contribute independent-site likelihoods; each coevolving group contributes a joint Felsenstein sum over its columns under the coupled substitution model, all on the tree/alignment given by $A$.

The difficulty is structural. Some coarse moves — topology changes that force realignment, or full-length realignments — **change the column set itself**. There is no clean 1-to-1 map between old and new columns, so the existing partition $B$ over old columns is not even well-typed against the new $A'$. We must **re-instantiate** $B$ over the new columns and let it **equilibrate** before the next coarse move, otherwise every such move is proposed against a cold, mismatched fine part and is rejected.

The deadlock: we can't accept $A \to A'$ until $B$ has re-equilibrated to $A'$, but $B$ won't equilibrate until we've committed to $A'$.

### Why the obvious fixes don't work

- **Compose kernels** (coarse MH on the joint, then independent Gibbs sweeps on $B \mid A$). Valid, but the coarse move still has to clear acceptance with a cold $B$ — exactly the rejection we're avoiding.
- **One-shot guess at $B'$ inside the proposal.** The forward density $q(B' \mid A')$ then requires marginalizing over all intermediate relaxation trajectories; the MH ratio is not computable.
- **Multiple-Try Metropolis.** Independent tries don't equilibrate a combinatorially large partition; you'd need exponentially many. MTM is for "best of several noisy draws," not "sequential relaxation into a good basin."
- **Transport annealing** (bridge the *old* partition to the *new* one). Ill-defined here precisely because columns don't correspond — there is no continuous interpolation between partitions of different column sets.

## 2. The approach: AIS from prior to conditional as a pseudo-marginal weight

The marginal coarse target is

$$
\pi(A)\;\propto\;p(A)\,Z(A), \qquad Z(A)\;=\;\sum_{B} p(B)\,\ell(A,B),
$$

and $Z(A)$ — the partition-marginal likelihood — is the intractable object. **Annealed Importance Sampling (AIS)** gives an *unbiased, nonnegative* estimate $\hat Z(A)$, which is exactly what a **pseudo-marginal** acceptance step needs to remain exact.

The annealing path is **prior $\to$ full conditional on the new column set** — *not* a transport from the old partition. We draw a fresh partition from the CRP prior over the new columns and anneal up to the posterior conditional. This never references the old columns, so the correspondence problem simply does not arise.

Define the power-posterior path over partitions of the columns of $A'$:

$$
f_j(B)\;\propto\;\tilde f_j(B)\;=\;p(B)\,\ell(A', B)^{\beta_j},
\qquad 0=\beta_0<\beta_1<\dots<\beta_n=1.
$$

- At $\beta_0=0$: $f_0 = p(B)$, the CRP prior; normalizer $Z_0 = \sum_B p(B) = 1$. We can sample it directly (sequential CRP draw, no MCMC).
- At $\beta_n=1$: $f_n \propto p(B)\,\ell(A',B)$, normalizer $Z_n = Z(A')$ — the quantity we want.

For each rung $j\ge 1$ we need an MCMC kernel $T_j$ that leaves $f_j$ invariant. **This is just the existing partition proposal set** (edge add/remove, group split/merge, CRP-Gibbs reassignment) with one change: its accept ratio uses $\ell^{\beta_j}$ instead of $\ell$ — i.e. the log-likelihood delta is scaled by $\beta_j$.

### Algorithm (single AIS sweep, executed at an alignment-changing coarse move $A \to A'$)

```
draw B_0 ~ p(B)                       # CRP prior over the new columns of A'
logw <- 0
for j = 1 .. n:
    logw <- logw + (beta_j - beta_{j-1}) * log L(A', B_{j-1})   # weight increment
    B_j  <- T_j(B_{j-1})              # one (or more) partition moves, accept ratio scaled by beta_j
Zhat(A') <- exp(logw)                 # unbiased estimate of Z(A')
B'       <- B_n                       # candidate re-instantiated partition
```

Because

$$
w \;=\; \prod_{j=1}^{n}\frac{\tilde f_j(B_{j-1})}{\tilde f_{j-1}(B_{j-1})}
\;=\;\prod_{j=1}^{n}\ell(A',B_{j-1})^{\beta_j-\beta_{j-1}},
\qquad
\log w=\sum_{j=1}^n(\beta_j-\beta_{j-1})\,\log\ell(A',B_{j-1}),
$$

we have $\mathbb{E}[w] = Z_n/Z_0 = Z(A')$ **for any $n\ge 1$**. More rungs do not change the expectation; they only lower $\mathrm{Var}(\log w)$, which is what raises acceptance and reduces stickiness (§5). This is the key reframing: the relaxation steps buy **estimator variance reduction**, not literal equilibration, and that is what keeps the scheme exact at finite $n$.

### Outer pseudo-marginal acceptance

The coarse move $A \to A'$ accepts with

$$
\alpha \;=\; \min\!\left(1,\;
\frac{p(A')\,\hat Z(A')\,q(A\mid A')}{p(A)\,\hat Z(A)\,q(A'\mid A)}\right).
$$

Everything except the $\hat Z$ ratio is what the existing coarse acceptance already computes. The crucial pseudo-marginal detail: **$\hat Z(A)$ in the denominator is the stored weight from when $A$ was last accepted — you do not re-estimate it.** Each accepted coarse state carries its $\hat Z$ forward until it is replaced.

- **On accept:** set $A \leftarrow A'$, $B \leftarrow B'$ ($=B_n$), and store $\hat Z(A) \leftarrow \hat Z(A')$.
- **On reject:** keep $A$, $B$, and the stored $\hat Z(A)$ unchanged.

### Why retaining $B_n$ as the candidate is valid

Unbiasedness of $\hat Z$ alone guarantees the chain is exact in the **marginal** $\pi(A)$ (standard pseudo-marginal / Andrieu–Roberts). To also get valid **joint** $(A,B)$ samples, the justification is the extended-target argument (AIS as importance sampling on the path space $B_{0:n}$ with reverse kernels; the weighted endpoint targets $f_n=\pi(B\mid A')$). For our purposes there is a cleaner, fully honest practical guarantee: we always follow an accepted coarse move with $\beta=1$ partition sweeps (§4), so $B_n$ only needs to be a valid **initialization** for a $\pi(B\mid A')$-invariant kernel — which it is. Any residual imperfection in the endpoint distribution is washed out by those sweeps.

## 3. Two regimes of moves

The AIS machinery is expensive and is only invoked when it must be. Partition the move set accordingly.

### Regime 1 — alignment-changing coarse moves (AIS-PMMH)

Moves that alter the column set so that old and new columns don't correspond:

- topology moves (SPR / NNI) that force a realignment,
- full-length realignment moves.

These invalidate $B$. Each such move runs one AIS sweep (§2) to (i) re-instantiate $B'$ over the new columns and (ii) supply $\hat Z(A')$ for the pseudo-marginal acceptance.

### Regime 2 — in-between sweeps (no AIS, no weight bookkeeping)

Between Regime-1 moves, the covariant columns are treated as **pinned anchors**, and we run ordinary $\beta=1$ moves that leave $\pi$ invariant directly:

- **Realign sequences *between* pinned covariant columns.** Local realignment confined to the gaps between anchor columns preserves the identity of the covariant columns, so the partition $B$ is untouched — no resampling, no weight. These are standard MH moves on $A$ with $B$ held fixed.
- **Add / remove covariant coupling edges.** Standard partition moves on $B$ given fixed $A$ (CRP-Gibbs reassignment, split/merge) — i.e. the $T_n$ kernel at $\beta=1$.

Both directly preserve $\pi(A,B)$ and need no $\hat Z$. They do the bulk of the mixing cheaply; Regime 1 pays for re-instantiation only at the moments the column set actually changes.

A reasonable schedule: many Regime-2 sweeps per Regime-1 move, so the AIS cost is amortized and the partition is already well-mixed (hence $\mathrm{Var}(\log w)$ is small) whenever a Regime-1 move fires.

## 4. Mapping to the existing sampler hooks

The scheme reuses the existing extension points; the genuinely new code is small.

| Existing hook | Use in AIS |
|---|---|
| **Partition log-likelihood** (Felsenstein sums over groups) | Must be callable in two modes: (a) **total** partition log-likelihood at the current state, for the weight increment $(\beta_j-\beta_{j-1})\log\ell$; (b) the usual **delta** for inner-move acceptance. Gate both on $\beta$. If the incremental sampler only exposes the delta, add the total. |
| **Partition proposals** (edge add/remove, split/merge, reassignment) | Become the inner kernel $T_j$ **verbatim**, except the likelihood term in their accept ratio is raised to $\beta_j$ (scale the log-likelihood delta by $\beta_j$). If acceptance routes through the $\beta$-gated likelihood hook, this is automatic — no new proposal code. |
| **Extra-state slot** for $B$ | Holds the AIS particle's partition during the sweep; existing snapshot/restore (used for normal MH reverts) is sufficient. |

New ingredients to add (all small):

1. **CRP prior sampler** over the new columns — a direct sequential draw for $B_0$.
2. **Temperature ladder** $\beta_0{=}0<\dots<\beta_n{=}1$ (geometric or linear), tunable rung count.
3. **Scalar weight accumulator** `logw`, and **per-coarse-state stored $\hat Z$** carried with each accepted $A$.
4. **Outer pseudo-marginal acceptance** wiring the stored $\hat Z(A)$ and fresh $\hat Z(A')$ into the coarse accept ratio.

## 5. Practical considerations and tuning

- **Rao-Blackwellize within-group parameters.** If the coevolution groups have conjugate within-group emission models (Dirichlet–multinomial, or Gaussian for continuous couplings), integrate out the per-group parameters in closed form so the AIS weights are over **partitions only**. This collapses the dominant source of weight variance and is usually the difference between a usable and a useless scheme.
- **Tune the ladder by $\mathrm{Var}(\log \hat Z)$.** Target $\mathrm{Var}(\log w)\approx 1$–$1.7$. Add rungs (or apply $T_j$ more than once per rung) where the path is stiff. Geometric spacing in $\beta$ is the usual default; adapt rung count from pilot runs.
- **More than one $T_j$ application per rung** is allowed and often worth it on the high-$\beta$ rungs where the conditional is sharp.
- **Amortize.** Schedule Regime-1 moves less frequently than Regime-2 sweeps; entering a Regime-1 move with a well-mixed partition keeps $\mathrm{Var}(\log w)$ small.

## 6. Caveats and alternatives

- **Pseudo-marginal stickiness.** A luckily-high $\hat Z(A)$ makes the chain reluctant to leave $A$ (the denominator is frozen until $A$ is replaced). The cure is the same knob as efficiency: enough rungs / inner sweeps to control $\mathrm{Var}(\log \hat Z)$. If it bites hard, switch to **Neal's tempered transitions** — a symmetric up-and-down ladder with a single accept and **no stored weight** (so no stickiness), at roughly $2\times$ the annealing work per move.
- **Don't warm-start $B_0$ from surviving old groups.** Tempting, but it breaks the clean unbiasedness unless $f_0$ remains a proper, evaluable normalized distribution. Start from the exact CRP-prior draw; optimize only later if profiling demands it.
- **Endpoint-as-joint-sample subtlety.** Strict joint-correctness of retaining $B_n$ rests on the extended-target argument; in practice the post-acceptance $\beta=1$ sweeps (§3, Regime 2) make this a non-issue, since $B_n$ need only be a valid initialization.
- **Future upgrade path to SMC.** AIS is single-particle SMC. If single-particle weight variance proves too high even after Rao-Blackwellization and ladder tuning, promote to a population (SMC sampler) with resampling — the same likelihood hook, the same $T_j$ kernels, and the same prior sampler carry over unchanged, now run over $P$ particles with PMMH / particle-Gibbs acceptance.

## 7. Summary

- Coarse moves that change the column set re-instantiate the partition by **annealing from the CRP prior to the full conditional on the new columns**, sidestepping the absent old$\to$new column correspondence.
- The AIS sweep yields an **unbiased $\hat Z(A')$** that enters a **pseudo-marginal** coarse acceptance, keeping the sampler exact at **any** finite number of annealing rungs.
- The stored-$\hat Z$ carry-over, the $\beta$-gated reuse of existing partition proposals, and the prior sampler are the only new pieces.
- Between alignment-changing moves, **pinned-column** sweeps (realign between anchors; add/remove coupling edges) mix $\pi$ directly and cheaply, with no weight bookkeeping.

## References

- R. M. Neal, *Annealed importance sampling*, Statistics and Computing 11 (2001) 125–139.
- R. M. Neal, *Sampling from multimodal distributions using tempered transitions*, Statistics and Computing 6 (1996) 353–366.
- C. Andrieu and G. O. Roberts, *The pseudo-marginal approach for efficient Monte Carlo computations*, Annals of Statistics 37 (2009) 697–725.
- C. Andrieu, A. Doucet, R. Holenstein, *Particle Markov chain Monte Carlo methods*, JRSS-B 72 (2010) 269–342.
- P. Del Moral, A. Doucet, A. Jasra, *Sequential Monte Carlo samplers*, JRSS-B 68 (2006) 411–436.
- R. M. Neal, *Markov chain sampling methods for Dirichlet process mixture models*, JCGS 9 (2000) 249–265.
- J. Felsenstein, *Evolutionary trees from DNA sequences: a maximum likelihood approach*, J. Mol. Evol. 17 (1981) 368–376.
