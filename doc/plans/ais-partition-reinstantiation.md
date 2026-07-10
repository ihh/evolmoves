# Re-instantiating the coevolution partition across alignment-changing moves: an AIS / pseudo-marginal design

**Status:** design / proposal
**Scope:** MCMC kernel design for the coupled (coarse, fine) state space
**Audience:** anyone touching the sampler core, the partition-likelihood hooks, or the proposal set

> **⚠ Superseded framing (2026-06-23) — read Appendix R first.** §1–§7 below
> develop a **pseudo-marginal** scheme (marginalise the partition $B$, target
> the marginal $\pi(A)$, carry a stored $\hat Z(A)$). The project has since
> decided to sample $(A,B)$ **jointly** — exact without any pseudo-marginal
> machinery and without the stored-$\hat Z$ carry-over (and its staleness). The
> body is kept as the design record and because its AIS sweep is reused, but
> **only as a within-move annealed *proposal*** (tempered-transitions form:
> single accept, no stored weight) — an *efficiency* tool, not the acceptance
> scheme. **Appendix R is the current reading; §2's "Outer pseudo-marginal
> acceptance" is not adopted.**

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

> **⚠ NOT ADOPTED.** The stored-$\hat Z$ pseudo-marginal acceptance below is the
> retired scheme (Appendix R.3 "Aside #2"). The adopted scheme samples $(A,B)$
> jointly with a `region-unpair → realign → repair` composite accept and carries
> **no $\hat Z$**. Read this only as the design record / source of the reused AIS
> *sweep*.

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

> **⚠ The PMMH/stored-$\hat Z$ framing of this subsection is NOT ADOPTED** (R.3).
> The *problem* it describes (alignment-changing moves invalidate $B$) is real
> and current; the *solution* is now the joint `region-unpair → realign → repair`
> composite of R.3, with the AIS sweep reused only as the (optional, planned)
> tempered-transitions repair *proposal*.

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
(`doc/archive/f25b-dp-column-clustering.md`) and the LaTeX spec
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

### R.3 The exact path is to sample $(A,B)$ jointly (two earlier schemes set aside)

Two schemes are set **aside for correctness**, leaving one clean exact baseline.

**Aside #1 — the deterministic-carry baseline** (accept the realign,
deterministically re-singleton $B$, re-equilibrate with a post-hoc sweep):
**dropped 2026-06-23 as non-strict.** The flaw is *not* the sweep (one
`reassignColumns` sweep is a π-invariant Metropolis-within-Gibbs step needing
no equilibration); it is the **acceptance of a column-set-changing move with a
carried $B$**. Re-singletoning is **not an involution** ($g(g(B))\ne B$:
destroy a paired column, its partner becomes a singleton; reverse the move and
the column returns as a *fresh* singleton, pairing lost), so the reverse
proposal has zero density at the originating state, detailed balance fails, and
the chain is **biased**. A π-invariant post-hoc sweep cannot repair a biased
acceptance.

**Aside #2 — pseudo-marginal AIS** (the body of this doc, §2): marginalise
$B$, target $\pi(A)\propto p(A)Z(A)$, estimate intractable $Z(A)$ by AIS, carry
a **stored $\hat Z(A)$** frozen until $A$ changes. Exact (Andrieu–Roberts), but
the carry-over brings stickiness (§6) and a **stale-denominator problem** when
interleaved with $A$-changing column-preserving moves. **Not adopted** —
superseded by the joint scheme.

**The exact path — sample $(A,B)$ jointly, no marginalisation.** Target
$\pi(A,B)\propto p(A)p(B)\ell(A,B)$ with $B$ in the state and $\ell(A,B)$ the
exact cluster-aware Felsenstein sum. Then:

- **Column-preserving moves** (Regime-2 pinned realignment; edge add/remove;
  `reassignColumns`) are ordinary exact joint MH/Gibbs. **Fixed-alignment runs
  are fully exact** — enough for the column-preserving tier (f25b "Tier 1").
- **Pair-invalidating operations** are **decomposed**: **unpair** → **realign**
  → **repair**, accepted as a single composite MH move against the joint
  $\pi(A,B)$.

  - **Unpair by *region*, not by edge** (resolved 2026-06-24, IHH). You cannot
    know in advance *which exact columns* a stochastic realignment will destroy
    — a realignment can always choose to keep any given column. You *can*
    identify the *region* the move perturbs (for a topology change this is
    generally the whole sequence). So the forward move deterministically
    **removes every coupling edge whose columns lie in that region**, reducing
    $B$ to $B_{\mathrm{red}}$; this is a deterministic map (no proposal density).
  - **Realign** $A\to A'$ at fixed $B_{\mathrm{red}}$ — an ordinary alignment
    move whose acceptance uses the cluster-aware $\ell(A,B_{\mathrm{red}})$
    (now no edge spans the churned columns, so the realignment is free to
    create/destroy them).
  - **Repair** — *propose* the region's couplings on the new columns,
    $B'\sim q(\cdot\mid A',\,\text{rest of }B)$, and accept/reject the whole
    $(A\!\to\!A',\,B\!\to\!B')$ with one Hastings ratio against $\pi(A,B)$.

  **The repair proposal can be a plain CRP-prior draw and still be exact.**
  When $q$ draws the region's couplings from the CRP prior (conditional on the
  partition outside the region), the prior factor of $q$ **cancels the CRP
  prior in $\pi$**, leaving the Hastings ratio as the *likelihood ratio*
  $\ell(A',B')/\ell(A,B)$ times the alignment-proposal ratio. This is the exact
  baseline — correct, and needs **no AIS and no $\hat Z$**. It is "unlikely to
  be accepted if there were good couplings already present" exactly because
  that likelihood ratio penalises a prior draw that discards a well-supported
  pairing. This is **not** the dropped baseline (§4 Aside #1): the unpairing is
  part of a *correctly-accepted composite move*, never a deterministic fixup
  *after* an already-accepted mis-typed realignment.

**Where AIS returns — efficiency, and expected to be crucial (R.5).** The
prior-draw repair is exact but its acceptance collapses whenever a real
coupling exists (the prior rarely re-proposes the good pairing). AIS/annealing
returns as the *repair proposal* — a within-move **tempered-transitions** anneal
(single accept, **no stored weight**; the tempering correction is settled in
that one accept and nothing is carried forward) that proposes *better* couplings
on $A'$, raising acceptance. It is still **efficiency, not correctness** (the
CRP-prior-draw baseline is already exact), but for any coupling-active
topology/realignment move it is expected to be **load-bearing**, not optional:
without it every such move pays a near-zero acceptance. See R.5.

**Sequencing.** Build the f25b term + operators against a **fixed alignment**
first (weeks 1–6 unchanged). Add column-changing moves via the decomposition
once R-1 (the pinned-realignment plugin hook) lands; add the annealing/ladder
accelerators only where instrumentation shows lock-in.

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

### R.5 Efficiency accelerators (all exact; none carries a weight forward)

The decomposition (R.3) is correct on its own; these help it *mix*.

- **R-3 The standalone "unpair" / edge add/remove move** (column-preserving).
  A deliberate edge-removal MH/RJ move on $B$ at fixed $A$, with its own correct
  acceptance (Gibbs `reassignColumns` samples proportional to support, so it
  won't volunteer to drop a well-supported edge — you need an explicit remover
  for ergonomic edge turnover). This is a Regime-2 move and ships in Tier 1.
  **Do not confuse it with the composite column-changing move's region-unpair**
  (R.3): that one is a *deterministic* "remove every edge in the perturbed
  region" step carrying no proposal density, the first beat of a single bundled
  accept — not this stochastic standalone remover. **Neither carries a stored
  $\hat Z$; there is no `'aisPseudoMarginal'` variant.**
- **R-4 Annealed repair — the planned efficiency engine (still not correctness).**
  The CRP-prior-draw repair (R.3) is exact but accepts near-zero whenever a real
  coupling exists, so for coupling-active column-changing moves the annealed
  repair is expected to be **load-bearing, not optional**: anneal $B'$ from the
  prior toward the conditional given $A'$ to propose a *good* pairing. Build it
  as **Neal tempered transitions** (symmetric, single accept, **no stored
  weight** — the §6 alternative), so the tempering correction is settled in that
  one accept and **nothing is carried forward**. Reuse `cap2-crp.ts` and the
  $\beta$-scaling code; the within-move $\beta$ is **distinct** from the replica
  temperature axes. Note a **$B$-only** anneal at fixed $A'$ re-instantiates $B$
  but does **not** break a joint edge↔alignment lock; breaking the lock needs a
  **coupling-tempered joint** move — which the $T_{\coupterm}$ ladder also
  provides. Sequencing: ship the prior-draw repair first (it *proves* the
  decomposition's DB at low risk), then add the annealed repair and measure the
  acceptance lift.
- **$T_{\coupterm}$ replica ladder.** Complementary: flatten the coupling on
  hot rungs to dissolve lock-in, swap diversity down to the cold (full-coupling)
  chain (wiring: f25b §5.4). Adjacent rungs differ only in the coupling term, so
  swaps mix well when coupling is a modest fraction of total logL.
- **R-5 Rao-Blackwellisation caveat.** No per-group parameters to integrate
  ($\mathbf H$ is global+sampled, non-conjugate; site classes already
  marginalised). Hold $\mathbf H$ fixed during any annealed proposal.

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

### R.7 Refactor checklist

**Correctness (the exact path):**
1. **Joint sampling** — target $\pi(A,B)$ with the cluster-aware $\ell(A,B)$;
   route existing alignment moves' acceptance through the cluster-aware
   likelihood (f25b Extension C override), not the legacy substitution factor.
2. **Decomposition moves** — the "unpair" edge-removal move (R-3) + existing
   realign + `reassignColumns` repair; verify each sub-move's acceptance and
   move-set ergodicity over (tree, alignment, partition).
3. **R-1 / R-1b** — F5.5 term-supplied `proposeEnvCoords` /
   `logEnvCoordsProposalProb` into `AlignSubtree` (enables coupling-active
   pinned realignment), single-owner validation; multi-anchor = compose
   single-box moves first.
4. **R-2** — pinned-column membership-preservation test (coordsHash invariance
   across an anchor-confined realign) — a correctness gate.

**Efficiency (add only where instrumentation shows lock-in):**
5. **R-4** — tempered-transitions annealed re-instantiation (no stored weight)
   reusing `cap2-crp.ts`; and/or the $T_{\coupterm}$ replica ladder (f25b §5.4).
6. **R-5** — hold $\mathbf H$ fixed during annealed proposals.

**Spec:**
7. **R-6** — propose the LaTeX amendment; await approval before editing
   `doc/tex/`.

### R.8 References

All cited works are real and canonical (Neal AIS 2001; Neal tempered
transitions 1996; Andrieu-Roberts 2009; Andrieu-Doucet-Holenstein 2010;
Del Moral-Doucet-Jasra 2006; Neal 2000 DPMM; Felsenstein 1981). When this
graduates to a LaTeX spec, convert these to bibtex **with supporting quotes**
per the project citation standard.

### R.9 What is NOT nailed down yet

**Status:** correctness is on solid ground — the joint decomposition (R.3)
needs no new theory. The items below are what remains. Tier 1 must be settled
before the column-changing path is trusted; Tier 2 is plumbing; Tier 3 is to
be decided empirically.

**Tier 1 — correctness-relevant:**

1. **The "unpair" move** (R-3): proposal + reverse densities for deliberate
   edge removal across the column-count change; whether/how to temper it to
   escape lock-in.
2. ~~**Decomposition for SPR/NNI: which edges count as "affected"...**~~
   — **RESOLVED 2026-06-24 (IHH).** You cannot identify the exact affected
   *columns* (a stochastic realignment may keep any of them); you identify the
   affected *region* (whole sequence for a topology move) and deterministically
   unpair **every edge in that region** before realigning, then repair by an MH
   proposal on the new columns (R.3). **unpair→realign→repair is ONE bundled
   composite accept** (a single Hastings ratio against $\pi(A,B)$ — the region
   unpairing is a deterministic map carrying no proposal density, the realign
   carries the alignment-proposal ratio, the repair carries $q(B'\mid A')$;
   with a CRP-prior-draw repair the prior cancels and only the likelihood ratio
   × alignment-proposal ratio remains). The remaining detail is the **exact
   reverse density** of the composite (the reverse must unpair the same region
   and its repair must be able to reach the original $B$) — straightforward for
   the prior-draw repair, to be worked out for the tempered-transitions repair.
3. **R-2 gate:** confirm the anchor-confined realign preserves each covariant
   column's *full cross-row* `columnCoordsHash` — else a "Regime-2" move
   silently invalidates an edge and biases. May need a stricter envelope than
   the current realigned-nodeset one.
4. **Annealed-proposal construction (only if Tier 3 says it's needed):**
   tempered-transitions vs one-directional weighted proposal; what is tempered
   (coupling vs $B$-conditional); $B$-only (doesn't break a joint lock-in) vs
   coupling-tempered joint (does); the exact acceptance. "Modulo getting an
   established recipe right" — but a sloppy version biases.

**Tier 2 — plumbing (no deep theory, but unbuilt):**

5. **R-1 / R-1b** plugin hook for the pinned-realignment workhorse (no
   Regime-2 alignment move exists in EvolMoves yet).
6. **Cluster-aware likelihood routing** in the existing alignment moves'
   acceptance (via the f25b Extension C override).
7. **β-tempering the Gibbs reassignment** — temper only the likelihood factors,
   not the CRP prior — *if* annealed proposals temper.
8. **Move-set ergodicity** over (tree, alignment, partition) — argue/verify.

**Tier 3 — empirical (decide by measurement, not before):**

9. *How much* annealed repair and/or $T_{\coupterm}$ ladder is needed — and the
   ladder schedules. The expectation (IHH, 2026-06-24) is that annealed repair
   *will* be load-bearing for coupling-active moves, not that it might be
   skipped; but the **prior-draw repair ships first** (it proves DB) and the
   annealed-repair acceptance lift is then **measured** on the
   fixed-alignment-then-joint chain to size the ladder.
10. **Proposal init for annealed repair:** unlike the retired marginal
    estimator (which needed an exact prior start for unbiasedness of $\hat Z$),
    an annealed *proposal* may warm-start freely with the right Hastings
    correction — best init is open.
