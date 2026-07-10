# Proposal: F3 time-tree + relaxed-clock + tree-prior framework — LaTeX spec

**Status:** PROPOSED (architecture + spec draft), awaiting review. No `doc/tex/`
edits until approved; on approval this becomes new `main.tex` sections + the F3
implementation target. Scope chosen by IH: **full F3 representation upfront**,
**constant-Ne coalescent** as the first tree prior, **relaxed clock (UCLN)**
directly.

**Builds on (already shipped):** F3.2 Phase 1 (canonical `'tree.branchLengths'`
slot + `branchLengthsFromState` factory + `proposedExtra` flow); F5.5 plugin
extensions A–G (tempering axes, decomposed logProb, factor-override registry,
slot codecs, Gibbs ops, adaptation hook, validity hook); F1.6 `leafAnnotations`.
Companion: `doc/plans/competitive-platform-roadmap.md` §F3.1–F3.6 (the design
this formalizes), `doc/migration-playbook.md` (the implementation pattern).

---

## 0. The load-bearing idea: Mode 2 reparameterizes `ℓ_b`, the likelihood is invariant

The whole framework rests on one move. The genetic branch length `ℓ_b` (expected
substitutions/site, the only branch quantity the likelihood ever reads) is, in a
time tree, the **product of a per-branch rate and a duration**:
$$
\ell_b \;=\; r_b \,\cdot\, \Delta t_b, \qquad \Delta t_b = t_{\mathrm{pa}(b)} - t_{\mathrm{ch}(b)} ,
$$
where `t_n` is the age (time before present) of node `n` and `r_b` is branch `b`'s
clock rate. **The TKF92 likelihood (substitution Felsenstein + indel pair-HMM)
is unchanged** — it still consumes one `ℓ_b` per branch (`makeTKFLogLikelihood`
reads `history.branchLength`). Only the *source* of `ℓ_b` changes:

| | Mode 1 (today) | Mode 2 (time tree) |
|---|---|---|
| canonical slot(s) | `'tree.branchLengths'` (`RealMap`) | `'tree.nodeTimes'` (`RealArray`) + `'tree.clockRates'` (`RealMap`) |
| `ℓ_b` source | free parameter (slot value) | **derived** `r_b·Δt_b` by `branchLengthsFromState` |
| prior on `ℓ_b` | `Exp(treehyper)` (`§treeprior`) | clock prior on `r_b` × tree prior on `{t_n}` |
| alignment moves | mode-agnostic | mode-agnostic (read derived `ℓ_b`) |

This is why the "mix and match" works cleanly: **the likelihood is a black box
over `ℓ_b`; clock model and tree prior are `LogTargetTerm`s over `(r_b, t_n)`;
the derivation `ℓ_b = r_b·Δt_b` is the only coupling.** Mode is implicit in which
slots are populated (the roadmap's no-`treeMode`-flag design); a chain-start
validator enforces mutual exclusion (`'tree.branchLengths'` XOR
`{'tree.nodeTimes','tree.clockRates'}`).

### 0.1 The one genuine modeling decision: how indels see the clock

TKF92's indel rates `λ, μ` are *per unit `ℓ`* today (they scale with the same
branch length as substitutions). Under `ℓ_b = r_b·Δt_b` that means **a single
relaxed clock `r_b` scales the entire evolutionary process** (substitution *and*
indel) on branch `b`. This is **Option A (default, proposed):** the indel rate
co-varies with the substitution rate; the likelihood is *completely unchanged*;
`r_b` is the per-branch evolutionary-rate multiplier.

**Option B (noted extension, NOT first cut):** indels run on *real time* `Δt_b`
with `λ, μ` per unit calendar time, decoupled from the substitution clock. This
makes substitution see `r_b·Δt_b` and indel see `Δt_b` — the likelihood must then
take **two** per-branch quantities, and the substitution-rate seam in the
likelihood-factor override registry (`'indel-pairhmm'`, currently unconsumed)
becomes load-bearing. Defer until Option A is validated; Option A is a clean
special case (`r_b^{indel} ≡ r_b^{sub}`).

> **Decision for IH:** confirm **Option A** (single clock scales sub+indel,
> likelihood untouched) for the first cut. Everything below assumes A.

---

## 1. `§timetree` — Time-tree representation  *(new main.tex section)*

**State.** A Mode-2 history augments the topology with node ages `t : \nodeset →
\reals_{\ge 0}` and per-branch rates `r : \tree → \reals_{>0}`, with the
**time-order constraint** `t_{pa(b)} > t_{ch(b)}` on every branch (root oldest).
Leaf ages are 0 (contemporaneous) unless tip-dated (§5). Branch lengths are the
*derived view* `ℓ_b = r_b(t_{pa(b)} − t_{ch(b)})`.

**Canonical slots** (extend `TREE_STATE_SLOT_SPECS`, mutually exclusive with
`'tree.branchLengths'`):
- `'tree.nodeTimes'` : `RealArray` indexed by `Node` — internal node ages
  (leaf ages fixed input).
- `'tree.clockRates'` : `RealMap` `BranchKey→Real` — per-branch rates.
- `'tree.root'` : the rooting (Mode 2 is rooted; Mode 1 is unrooted). Stored as
  the root `Node`; topology moves preserve/repropose it.

**Factory dispatch** (`branchLengthsFromState`, the Mode-2 extension point that
already exists): if the node-time + clock-rate slots are present, return
`ℓ_b = clockRate(b)·(nodeTime(pa) − nodeTime(ch))`; else Mode 1 (today). LaTeX
gives the derivation `\timetreebranchlength`.

**Validity** (`isValidHistory` hook): time-order `t_{pa}>t_{ch}` ∀b; rates `>0`;
rooting consistent. Rejected at proposal time (Extension G), not acceptance.

---

## 2. `§treeprior` (REWRITE/EXTEND) — Tree priors on node times

The current `§treeprior` (uniform topology + `Exp` branch lengths) is the Mode-1
prior. Mode-2 priors are densities over `(\tree, \{t_n\})`. **All are
`LogTargetTerm`s** owning their hyperparameters as slots; exactly one may own the
`'tree-prior'` factor (Extension C single-ownership).

### 2.1 Constant-`N_e` coalescent (Kingman) — *first implementation target*

Order the `n−1` internal-node ages; between consecutive events the number of
lineages `k` is constant. With `N_e` the (haploid) effective size and interval
durations `w_i`:
$$
\log \prob{\tree,\{t_n\}\mid N_e}
 = \sum_{i} \left[ -\binom{k_i}{2}\frac{w_i}{N_e} \right]
   \;-\;(n-1)\log N_e \;+\; \mathrm{const},
$$
(the coalescent-interval product; each coalescence contributes the `1/N_e`
hazard, each interval the survival term). `N_e` is a sampled scalar
(`'coalescent.Ne'`, `RealArray` length-1) with a hyperprior (default `1/N_e ∼
Exp` or lognormal `N_e`). **Calibration:** `N_e` sets the tree-height scale, so a
constant-`N_e` coalescent is a self-calibrating Mode-2 prior (satisfies the §6
mandate). LaTeX `\coalescentprior`.

### 2.2 Skyline coalescent (BSP / Skygrid) — *full depth (IH-requested)*

**General time-varying-`N_e` coalescent density.** The backbone is unchanged from
§2.1 — order all event times (coalescences *and*, under tip-dating, sampling
times), giving intervals `i` over which the lineage count `k_i` is constant — but
`N_e` now varies in time. The exact log-density is
$$
\log\prob{\tree,\{t_n\}\mid N_e(\cdot)}
 = \underbrace{-\sum_{i}\binom{k_i}{2}\!\int_{\tau_i}^{\tau_{i+1}}\!\frac{dt}{N_e(t)}}_{\text{interval survival}}
   \;\underbrace{-\sum_{j\in\mathrm{coal}}\log N_e(t_j)}_{\text{coalescence hazards}} ,
$$
where the integral is the only change from constant-`N_e` (there it collapses to
`w_i/N_e`). For **piecewise-constant** `N_e` the integral splits at the
change-points: if `N_e(t)=N_e^{(g)}` on grid cell `g`, then over interval `i` the
survival term is `\binom{k_i}{2}\sum_g (\text{overlap}(i,g)/N_e^{(g)})`. This one
formula covers both variants below; they differ only in *where the change-points
sit* and *what prior couples the `N_e^{(g)}`*.

**(a) Classic / Bayesian Skyline (BSP, Drummond et al. 2005).** Change-points are
*tied to coalescent events*: the `n-1` coalescent intervals are partitioned into
`G ≤ n-1` consecutive **groups**, each group `g` carrying one `N_e^{(g)}`
(`'coalescent.NeSkyline'`, `RealArray` length `G`) and a group size `δ_g` (number
of intervals; `\sum_g δ_g = n-1`). Because change-points coincide with interval
boundaries the overlap integral is exact-trivial. Sampled state: `{N_e^{(g)}}` +
the grouping `{δ_g}`. Moves: per-group `N_e` scale (MH/Gibbs), and **group-size
moves** that shift an interval between adjacent groups (`δ_g→δ_g\mp1`,
`δ_{g+1}→δ_{g+1}\pm1`), reversible and size-preserving. Hyperprior:
`1/N_e^{(g)}∼Exp` or a multiplicative-random-walk smoothing
`N_e^{(g+1)}/N_e^{(g)}∼` lognormal. LaTeX `\bspprior`.

**(b) Skygrid (Gill et al. 2013).** Change-points sit on a **fixed user time
grid** `0=x_0<x_1<\dots<x_T` (independent of the coalescent events), with one
`\log N_e^{(j)}` per cell `j=1..T` (`'coalescent.NeSkygrid'`, `RealArray` length
`T`). Now the overlap integral genuinely splits each coalescent interval at the
grid boundaries it spans (the general formula above). Smoothing prior is a
**first-order GMRF** on the log-sizes:
$$
\log\prob{\{\log N_e^{(j)}\}\mid\tau}
 = \tfrac{T-1}{2}\log\tau - \tfrac{\tau}{2}\sum_{j=1}^{T-1}\big(\log N_e^{(j+1)}-\log N_e^{(j)}\big)^2 + \mathrm{const},
$$
with precision `τ` a sampled hyperparameter (`'coalescent.skygridTau'`, `Γ`
hyperprior; Gibbs-conjugate given the increments). Sampled state:
`{\log N_e^{(j)}}` + `τ`. Moves: per-cell log-`N_e` random-walk (or block GMRF
Gibbs), `τ` Gibbs. The grid `{x_j}` is fixed input, not sampled. LaTeX
`\skygridprior`. Skygrid is the modern default for phylodynamic `N_e(t)`
reconstruction; BSP is the lighter-weight classic. Both reuse the §4 node-time /
subtree-slide moves unchanged — only the tree-prior *term* differs.

### 2.3 Yule / Birth-death / FBD — *extensions*

- **Yule** `\yuleprior`: pure birth `λ`; `\log\prob = (n−1)\log λ − λ\sum_i k_i w_i`-style.
- **Birth-death** `\bdprior`: `(λ,μ,ρ)` (Stadler 2010 sampled-tree density).
- **FBD** `\fbdprior`: fossilized birth-death (Heath 2014) — requires
  **sampled-ancestor moves** + tip-dating (§5); the modern tip-dated default.
  Flagged as the largest sub-item; specified, deferred in implementation order.

---

## 3. `§clock` — Molecular clock models  *(new section)*

A clock model is a `LogTargetTerm` owning `'tree.clockRates'` (and clock
hyperparameters), contributing the rate prior to a `'clock'` tempering axis
(Extension A, reserved). The likelihood never sees rates directly — only via
`ℓ_b = r_b Δt_b` (§0).

### 3.1 Strict clock
`r_b ≡ r` (single global rate, `'clock.strictRate'`). Degenerate case for
validation; `ℓ_b = r·Δt_b`.

### 3.2 UCLN — uncorrelated lognormal relaxed clock — *first target*
`\log r_b \sim \mathcal N(\,\nu,\ \sigma^2\,)` iid per branch (Drummond 2006),
with `(ν,σ)` sampled hyperparameters (`'clock.ucln.mean'`, `'clock.ucln.stdev'`)
or `ν` pinned for identifiability. Prior term:
$$
\log\prob{\{r_b\}\mid\nu,\sigma}=\sum_{b\in\tree}\Big[-\log(r_b\sigma\sqrt{2\pi})-\tfrac{(\log r_b-\nu)^2}{2\sigma^2}\Big].
$$
**Gibbs-optimal auxiliary proposal** (roadmap): adjacent rates are independent
under UCLN, so when a topology move creates a new branch, drawing its rate from
the *marginal prior* lognormal is the Gibbs-optimal `q` for the
`onHistoryProposed` hook (the Hastings auxiliary term is then exactly the prior
ratio). LaTeX `\uclnprior`.

### 3.3 UCED / autocorrelated / random-local — *extensions*
- **UCED**: iid `Γ` rates.
- **Autocorrelated (Thorne-Kishino 2001)**: Brownian-on-`\log r`; the principled
  `onHistoryProposed` `q` at a new interior node is the **Brownian-bridge full
  conditional** — Gaussian in log-rate, mean weighted by bridge times
  `(t_{mid}−t_{pa})/(t_{ch}−t_{pa})`, reduced variance. `\tkclockprior`.
- **Random local clock (Drummond-Suchard 2010)**: rate-change indicators on
  branches.

---

## 4. `§timetreemoves` — Mode-2 MCMC moves  *(new section)*

Mode-2 topology/time moves are **parallel** to the Mode-1 set (not universal):
each declares the slots it touches (`MoveConstraints`) and is dispatched only when
the time-tree slots are live. They are augmented-MH moves like the existing
kernels; Hastings ratios derived in house style. **Alignment moves (AlignSubtree,
AlignBranch, AlignNode, SplitAndAlign) are reused verbatim** — they read derived
`ℓ_b`, never touch times/rates (mode-agnostic; the roadmap's reversibility note).

### 4.1 Node-height slide `\nodeheightslide`
Pick internal node `m`; propose `t_m' ∈ (\max_{c}t_c,\ t_{pa(m)})` (uniform or
reflected-normal), holding topology + rates. Changes `ℓ` on `m`'s incident
branches via the derivation. Hastings = proposal ratio (uniform-interval → ratio
of interval widths) + target ratio (likelihood via changed `ℓ`, coalescent via
changed intervals, clock via changed `ℓ`/fixed `r`). The clean Mode-2 analogue of
`BranchSliding`.

### 4.2 Time-valid subtree-slide / Wilson-Balding `\subtreeslide`, `\wilsonbalding`
The Mode-2 SPR: detach subtree at node `x`, reattach on a branch whose **time
interval can host the reattachment height**, drawing the new attachment age
uniformly on the valid range (Höhna 2008 subtree-slide; Drummond-Suchard
Wilson-Balding for unbounded root moves). This is the **clock-native regraft** —
node heights move *with* the topology, which is exactly what BB12029 needs
(§corrected-diagnostic: the favorable topology wants a different `l–n` distance,
i.e. different node heights). The attachment-time validity filter is the Mode-2
`proposeAttachmentPoint` seam (already stubbed for `currentExtra`). Hastings:
attachment-set ratio (time-valid candidate measure) × height-proposal Jacobian ×
target ratio. **This is the DB-critical core; full derivation is the priority
once the representation is fixed.**

### 4.3 Clock-rate moves `\clockrateslide`, `\clockrateswap`
Term-local operators on `'tree.clockRates'`: per-branch rate-slide (scale `r_b`),
whole-clade rate-slide, swap-two-branch-rates. Adaptation via Extension F.

### 4.4 Tree-scaling — TWO moves `\timescaling`, `\updownoperator`
Mode-2 splits Mode-1's single `TreeScaling` into two moves along different
directions of `ℓ_b = r_b Δt_b`:
- **(i) `\timescaling` (times-only):** scale all node ages by `c` (rates fixed) →
  every `ℓ_b → c·ℓ_b`. Moves the genetic tree + height together; the Mode-1
  analogue. Hastings: scale Jacobian × target ratio (likelihood sees `c·ℓ`,
  coalescent sees scaled intervals).
- **(ii) `\updownoperator` (up-down; times ×`c`, rates ×`1/c`) — THE essential
  Mode-2 mixer:** `ℓ_b = (r_b/c)(c·Δt_b)` is **invariant**, so the likelihood
  ratio is exactly 1; only the tree-prior (height ×`c`) and clock-prior (rates
  ×`1/c`) ratios + the dimension Jacobian enter. This slides along the
  **rate–time manifold** the molecular data is flat along — BEAST's up-down
  operator (Drummond et al.). Without it rate and height crawl in lockstep and
  Mode-2 ESS craters; it is the headline Mode-2 move. Both ship by default.

### 4.5 Hyperparameter moves
`N_e` (or skyline `N_e(t)`), `(ν,σ)` UCLN, `(λ,μ)` BD — term-local Gibbs/MH
(Extension E).

### 4.6 `onHistoryProposed` rate-resampling
When **any** topology move (Mode-2 subtree-slide, or a mode-shared move) adds a
branch, the clock term's `onHistoryProposed` hook samples a fresh `r_b` from the
Gibbs-optimal `q` (§3.2) and contributes the matched-reverse Hastings term — the
existing F5.5 mechanism (`applyHistoryProposedHooks`).

---

## 5. `§calibration` — Calibration & tip-dating  *(new section)*

**Mandate (chain-start validator).** Molecular data sees only `ℓ_b = r_b Δt_b`,
so a Mode-2 chain MUST have ≥1 calibration source or it wanders the rate–time
manifold: (a) tip dates (§5.1); (b) a node-age prior on ≥1 MRCA; (c) a clock-rate
prior; (d) an informative tree prior fixing height-scale (constant-`N_e`
coalescent qualifies). Fail fast at chain start. LaTeX `\calibrationmandate`.

**5.1 Tip-dating.** Per-leaf sampling ages as `leafAnnotations['sampling.date']`
(F1.6 infra). Leaf ages enter the time-order constraint; FBD couples them.
**5.2 Node calibration.** Lognormal/offset-gamma prior on a specified MRCA age;
monophyly constraints enforced at *proposal construction* (Extension G), not
acceptance.

---

## 6. The likelihood is unchanged  *(no `main.tex` algorithm change)*

Explicit non-change, stated for the spec record: `makeTKFLogLikelihood`,
Felsenstein pruning, the TKF92 pair/triad HMMs, envelopes, and all alignment
moves operate on `history.branchLength` = the derived `ℓ_b` (§0). **No DP, no
emission, no Hastings-ratio in the existing kernels changes.** The only new
likelihood-side work is Option B (§0.1), explicitly deferred.

---

## 7. TypeScript implementation impact (post-approval, via migration playbook)

1. **`ts/tree-state.ts`** — register `'tree.nodeTimes'`, `'tree.clockRates'`,
   `'tree.root'`; extend `branchLengthsFromState` to Mode-2 derivation;
   `validateCanonicalSlotOwnership` mutual-exclusion.
2. **`ts/timetree/` (new)** — `nodeTimes` ↔ derived-`ℓ` helpers; time-order
   validity; the chain-start calibration validator.
3. **Tree-prior terms (`ts/treepriors/`)** — `constantCoalescentTerm` (first),
   then skyline/Yule/BD/FBD; each a `LogTargetTerm` owning its hyperparam slot +
   the `'tree-prior'` factor.
4. **Clock terms (`ts/clock/`)** — `strictClockTerm`, `uclnClockTerm` (first);
   own `'tree.clockRates'`; `onHistoryProposed` Gibbs rate-resampling; `'clock'`
   tempering axis.
5. **Mode-2 moves (`ts/mcmc-runner.ts` + kernels)** — `nodeHeightSlide`,
   `subtreeSlide`/`wilsonBalding`, `clockRateSlide`/`Swap`, `timeScaling`,
   hyperparam moves; Mode-2 `proposeAttachmentPoint` (time-valid). DB tests
   mirroring the existing per-move DB suite — **each Mode-2 move gets an
   isolated DB/exactness test** (the project standard).
6. **CLI + IO** — `--clock {strict,ucln,...}`, `--tree-prior {coalescent,...}`,
   `--tip-dates <tsv>`, calibration config; BEAST-XML import already covers the
   clock/calibration shape (F1.1).
7. **SBC** — Mode-2 SBC (sample times+rates+topology from the prior, recover) is
   the end-to-end correctness gate, per the project's SBC discipline.

---

## 8. Implementation sequencing (the "stable spec → build" the user chose)

Spec **all** of §1–6 first (this proposal, refined to approval) so the target is
stable. Then build in dependency order:
1. Representation (§1) + factory dispatch + validator + Mode-2 `isValidHistory`.
2. Constant-`N_e` coalescent term (§2.1) + `N_e` move. **Strict clock** (§3.1)
   first as the validation vehicle even though UCLN is the goal — it isolates the
   node-time machinery from per-branch rates (one global rate) before adding the
   `clockRates` slot. (Recommend this even under "relaxed directly": strict is
   `r_b≡r`, a 1-line special case of the UCLN term, and de-risks the moves.)
3. Node-height slide + time-valid subtree-slide (§4.1–4.2) + DB tests.
4. UCLN term (§3.2) + clock-rate moves + `onHistoryProposed` rate-resampling + DB.
5. Mode-2 SBC end-to-end.
6. Then: skyline / Yule / BD, autocorrelated clocks, tip-dating/FBD, BEAST-XML
   clock import — each its own propose-approve-build cycle against the stable §1–6.
7. **Return to BB12029** with the time-valid subtree-slide (the clock-native
   regraft) as the topology mover.

---

## 9. Decisions — RESOLVED (IH, 2026-06-17)

1. **Indel-clock = Option A** — ✅ CONFIRMED. Single relaxed clock scales sub+indel;
   likelihood untouched. Everything assumes A; Option B deferred.
2. **Strict-clock validation step** before UCLN — ✅ YES. Strict (`r_b≡r`) lands
   first as a 1-line special case of the UCLN term to de-risk the node-time moves.
3. **Root** — ✅ explicit `'tree.root'` slot (Node). Simpler move bookkeeping +
   clean resume; topology moves repropose it. (Not re-derived from ages per eval.)
4. **Tree-scaling** — ✅ BOTH ship: (i) `\timescaling` (times-only) + (ii)
   `\updownoperator` (up-down, the essential rate–time-manifold mixer). See §4.4.
5. **First-pass LaTeX depth** — ✅ FULL depth for: representation (§1), **constant-
   Ne coalescent + skyline** (§2.1, §2.2), strict + UCLN (§3.1, §3.2), calibration
   mandate (§5), and the Mode-2 moves §4.1 (node-height), §4.2 (time-valid
   subtree-slide), §4.3 (clock-rate), §4.4 (both tree-scalings). LABELLED STUBS
   (filled per later phase): Yule/BD/FBD (§2.3), UCED/autocorrelated/RLC (§3.3).

**Next:** expand the FULL-depth sections into actual `main.tex` LaTeX (new
`\section`s with house-style macros, algorithm environments, `\cite`s) and present
as the formal propose-first amendment. DB-critical derivations to nail in that
pass: the §4.2 time-valid subtree-slide Hastings ratio (attachment-time-valid
candidate measure × height Jacobian) and the §4.4(ii) up-down Jacobian.
