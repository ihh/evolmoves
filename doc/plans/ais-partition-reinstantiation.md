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

---

## Appendix R — Reconciliation with the EvolMoves repository

_Added 2026-06-23 (Claude). The body above was authored by an agent without
repo-specific knowledge; this appendix maps it onto EvolMoves's actual
TKF-DP plan, code, and plugin framework, and lists the concrete refactors
the scheme would require. Nothing above is changed — this is additive._

### R.1 What this proposal *is*, relative to the existing TKF-DP work

This is a **strategy proposal for the same problem** that the F2.5b plan
(`doc/plans/f25b-dp-column-clustering.md`) and the LaTeX spec
(`\secref{tkfdp}`, Appendix B) already address: **alignment-changing coarse
moves invalidate the column partition $B$.** It is not a new model.

EvolMoves's TKF-DP is the **cap-2** approximation of Large & Holmes (2026):
$B$ is a partition of MSA **columns** into singletons + pairs (a pair = one
coupling "edge/arc" of §1); CRP/Ewens prior; a single shared symmetric Potts
matrix $\mathbf H$ carries the coupling magnitude; per-column site classes are
**marginalised** (Rao-Blackwellised), not sampled. The doc's generic
"coevolving groups vs singletons under a DP partition prior" matches this
exactly under the cap-2 restriction (blocks of size 1 or 2).

### R.2 State mapping (generic $A,B$ → EvolMoves symbols)

| Doc | EvolMoves |
|---|---|
| Coarse $A$ (tree, MSA, ancestral presence) | `History` — tree $\tau$ + `'tree.branchLengths'` slot + MSA via `BuildMSA` + pairwise alignments. "Ancestral presence/absence" = the indel/gap structure already in `History`. |
| Fine $B$ (column partition) | the term-owned `'column.partition'` `StringMap` slot (coordsHash→clusterId), plus `'cluster.pottsMatrix'` ($\mathbf H$) and `'cluster.alphaZ'`. |
| $\ell(A,B)$ | the cluster-aware substitution-Felsenstein sum (`p_smarg` singletons, `p_pmarg` pairs) of f25b §3.1 / `\secref{tkfdp-pair-ctmc}`. |
| Partition proposal set $T_j$ | the `cluster.reassignColumns` Gibbs sweep (+ split/merge) of f25b §3. |

### R.3 Alignment-changing moves: AIS is the only strict path (the deterministic-carry baseline is dropped)

The tempting "baseline" — accept the alignment move, deterministically
re-singleton $B$ via the §4 bookkeeping, and re-equilibrate with a post-hoc
`cluster.reassignColumns` sweep — is **not strict MCMC** and is **dropped from
the plan** (decision 2026-06-23).

The flaw is *not* the sweep: one `reassignColumns` sweep is a single
π-invariant Metropolis-within-Gibbs step and needs no equilibration for
correctness ("can't tell when it equilibrated" is the universal MCMC
convergence caveat, not a special defect). The flaw is the **acceptance of a
column-set-changing move with a carried $B$**. When $A\to A'$ changes the
column set, $B$ (a partition of $A$'s columns) is not well-typed on $A'$'s
columns, so it must be transformed by some map $g$: $B' = g(B; A\to A')$. The
re-singletoning map is **not an involution** — destroy a paired column and its
partner becomes a singleton; reverse the move and the column reappears as a
*fresh* singleton, so the pairing is gone and $g(g(B))\ne B$. The reverse
proposal then has zero density at the originating state, detailed balance
fails, and the stationary distribution is **biased**. A π-invariant post-hoc
sweep cannot repair an already-biased acceptance. (§1's "compose kernels …
valid" refers to an *idealized* coarse move that handles $B$ correctly across
the column change; the deterministic re-singletoning shortcut is not such a
move.)

The clean dividing line:

- **Column-preserving moves are exact with no AIS.** Regime-2 realignment
  (between pinned covariant columns) only shuffles **singleton** columns; no
  pairing is invalidated, so $B$ stays well-typed and each kernel is
  π-invariant. Likewise edge add/remove and `reassignColumns` at fixed
  alignment. **Fixed-alignment runs** (alignment moves off) are therefore
  fully exact — enough for the SBC / Potts-recovery validation of f25b
  weeks 1–6.
- **Column-changing moves (Regime 1) require AIS for exactness.** Topology /
  full-realignment moves move residues across covariant columns and invalidate
  pairings. The only strict handling re-instantiates the changed partition from
  a **proper, evaluable** proposal scored **inside** the acceptance ratio. The
  minimal form is "draw $B'$ from the CRP prior, single importance weight" =
  AIS at $n{=}1$; annealing rungs ($n{>}1$) only reduce weight variance.
  Exactness rests on **unbiasedness** of $\hat Z(A')$ (Andrieu–Roberts), which
  holds at any finite $n$ — there is no equilibration criterion to meet, which
  is exactly why AIS does not inherit the "when has it equilibrated?" problem.

**Sequencing (revised).** Build the f25b term + operators against a **fixed
alignment** first (weeks 1–6 stay valid). Enable joint alignment+partition
sampling only once the AIS machinery (R-3, R-4) lands; do **not** ship the
deterministic-carry approximation as an interim. §4's column-*identification*
logic is still needed (to detect Regime-1 vs Regime-2 and to drive the fresh
CRP re-instantiation); only its "accept-then-post-hoc-sweep" framing is gone.

### R.4 "Realign between pinned columns" (§3 Regime 2): the primitive EXISTS; the **plugin hook** does not

This is the user's specific concern, and the nuance matters:

- **Already present (core-move level).** `AlignSubtree` *already* performs
  anchor-confined local realignment. `MCMCConfig.proposeEnvCoords` (#154) →
  `AlignSubtree` → the default `uniformAdmissibleProposeEnvCoords`
  (`ts/envelope.ts:261`) picks **two** admissible MSA columns (each assigns
  coordinates to every realigned node, strictly ordered in the MSA partial
  order) as anchors; `MakeEnvelope` (`ts/history.ts:942`) →
  `LocalAlignmentEnvelope` (`ts/envelope.ts:214`) confines the Forward DP to
  the box between them and **holds the alignment outside the box fixed** at
  its most-probable state path. Reverse density:
  `uniformAdmissibleLogEnvCoordsProposalProb`. This is a DB-correct
  augmented-MH move (`ts/experiments/stat-alignsubtree-local-envelope-consistency.ts`).
  So "realign confined to the gap between two pinned columns" is a **solved,
  tested primitive** — the doc's Regime-2 realignment is not new machinery at
  the kernel level.

- **Missing (plugin level) — REFRACTOR R-1.** The envcoords proposer is a
  **global** `MCMCConfig` option chosen **uniformly** over admissible columns;
  there is **no F5.5 hook for a term to supply its own** (confirmed: no
  term/plugin-facing envcoords hook exists). The TKF-DP term needs the anchors
  to be **its covariant columns** so their identity/membership survives and
  $B$ stays well-typed. → Add a new F5.5 extension: a `LogTargetTerm` may
  contribute a `proposeEnvCoords`/`logEnvCoordsProposalProb` pair that the
  runner threads into `AlignSubtree` (same additive shape as extensions A–G;
  the next free letter is **H** — note the earlier "Extension H =
  RunnerObserver" was stripped from the roadmap, so H is free again).
  Enforce single-ownership like `validateLikelihoodOverrideOwnership`.

- **Missing (multi-anchor) — REFRACTOR R-1b.** The existing primitive pins
  exactly **two** columns / one box. Regime 2 wants **all** covariant columns
  pinned at once (realign every inter-anchor gap). Options:
  - **(a) MVP, no new DP code** — compose: fire single-box anchor-confined
    `AlignSubtree` moves over consecutive covariant-column gaps (each is
    already a valid MH move).
  - **(b) optimisation** — a genuinely new **multi-box** envelope (pin $K$
    columns, realign $K{+}1$ gaps in one DP). `CoordEnvelope`
    (`ts/envelope.ts:106`) is a **per-row band**, not a multi-box primitive,
    so it does **not** give this for free; (b) is real new code. Defer until
    (a) profiles as a bottleneck.

- **Correctness gate — R-2.** The existing local envelope pins anchors for the
  **realigned nodeset**; a covariant column spans **all** nodes. Verify (fast
  test) that an anchor-confined realignment preserves each pinned column's
  **full cross-row residue membership** (assert `columnCoordsHash` of every
  pinned covariant column is invariant across the move), not merely the
  realigned-subtree cut — otherwise $B$ is silently mis-typed.

### R.5 New **runner** machinery for the AIS scheme (separate from the envelope question)

- **R-3 Pseudo-marginal acceptance + stored-$\hat Z$ carry-over.**
  `ChainState` is `{history, extra}` (`ts/priors.ts:86`) with plain-MH
  acceptance (`log u < logHR`). AIS needs each accepted coarse state to carry
  a stored `log Ẑ(A)` that enters the next Regime-1 acceptance and is **frozen
  until $A$ is replaced**. Implement as a term-owned `'ais.logZhat'`
  `RealArray` slot + a runner acceptance variant (`'aisPseudoMarginal'`) —
  sibling to the `'termGibbs'` variant f25b §3.2 already requires.
- **R-4 AIS sweep driver.** CRP-prior sampler for $B_0$ (f25b's
  `cap2-crp.ts` already specs the CRP prior + normaliser), a $\beta$-ladder
  (tunable rung count), a **$\beta$-gated** cluster-aware likelihood (scale the
  logL delta by $\beta_j$), and the scalar weight accumulator.
  **Caution:** AIS $\beta$ is an *inner* annealing schedule local to one
  Regime-1 move — **distinct** from the replica-exchange
  $T_{\mathrm{coup}}/T_{\mathrm{sub}}/T_{\mathrm{indel}}$ axes (f25b §5.4).
  Reuse the $\beta$-scaling code, not the replica ladder.
- **R-5 Rao-Blackwellisation caveat.** §5 urges integrating out per-group
  parameters. In EvolMoves there are **none to integrate**: the within-pair
  "parameter" is the **global** shared Potts $\mathbf H$ (sampled via
  `cluster.pottsSlide`, non-conjugate), and site classes are **already**
  marginalised. So the doc's conjugate per-group integration does not apply;
  the variance reduction it buys is partly already captured by the class
  marginalisation. The AIS weights are over partitions with $\mathbf H$ held
  fixed during the sweep.

### R.6 LaTeX / spec impact

`\secref{tkfdp}` specifies the *column-preserving* partition moves
(`reassignColumns` Gibbs, edge add/remove) but does **not** specify a strict
treatment of *column-changing* moves — the deterministic-carry approach is now
dropped (R.3) and pseudo-marginal AIS is not yet in the spec. Adding Regime-1
AIS (pseudo-marginal acceptance + AIS sweep + the Regime split) therefore
requires a LaTeX amendment. Per the project rule, **propose the amendment
first and await approval** before any LaTeX edit; this document is a design
proposal, not an approved spec change. (Verify the exact current wording of
`\secref{tkfdp-other-moves}` when drafting the amendment.)

### R.7 Refactor checklist (prerequisites for joint alignment+partition sampling)

1. **R-1** — F5.5 extension: term-supplied `proposeEnvCoords` /
   `logEnvCoordsProposalProb`, threaded into `AlignSubtree`; single-owner
   validation. *(Also independently useful for any term that wants to steer
   local realignment.)*
2. **R-1b** — multi-anchor realignment: (a) compose single-box moves first;
   (b) multi-box envelope later if needed.
3. **R-2** — pinned-column membership-preservation test (coordsHash
   invariance across an anchor-confined realignment).
4. **R-3** — `'ais.logZhat'` slot + `'aisPseudoMarginal'` runner acceptance
   variant with stored-$\hat Z$ carry-over.
5. **R-4** — AIS sweep driver ($\beta$-ladder, $\beta$-gated logL, weight
   accumulator) reusing `cap2-crp.ts`.
6. **R-5** — keep $\mathbf H$ fixed during the sweep; do not attempt
   per-group conjugate integration (there is none).
7. **R-6** — propose the LaTeX amendment; await approval before editing
   `doc/tex/`.

### R.8 References

All cited works are real and canonical (Neal AIS 2001; Neal tempered
transitions 1996; Andrieu-Roberts 2009; Andrieu-Doucet-Holenstein 2010;
Del Moral-Doucet-Jasra 2006; Neal 2000 DPMM; Felsenstein 1981). When this
graduates to a LaTeX spec, convert these to bibtex **with supporting quotes**
per the project citation standard.
