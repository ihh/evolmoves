# MixDom Generalized Phylo-HMM — an alternative joint (substitution + indel) target likelihood

**Status:** design / proposal. Prepared 2026-06-26.
**Scope:** a new EvolMoves target-likelihood plugin that scores **substitutions
and indels jointly** under the MixDom model, via the polynomial-time
generalized Phylo-HMM Forward of `~/tkf-mixdom/tkf/partition-recon.tex`
(`\secref{partition-recon}`). Citations `(PR eq. N)` index that file.

---

## 0. TL;DR

MixDom partitions an alignment into **contiguous domains**, each domain drawn
from one of $\ndom$ classes, each class carrying its *own* indel model (TKF92)
*and* its own substitution model (and, optionally, fragment/site-class
mixtures). The **target likelihood marginalises over the domain partition** —
the latent contiguous segmentation — via a one-dimensional **$O(L^2)$ Forward**
(PR eq. forward-compact). It is tractable only in the **vanishing-top-level-
indel limit** (no domain births/deaths on any branch ⇒ one partition shared
across the whole tree; PR §vanishing-top), which replaces the naive
$O(S^N L)=O(3^T L)$ per-column-state-vector HMM with $O(L^2)$.

Because the partition couples substitution and indel scoring **inside one
forward**, this is **not separable** into the usual `'substitution-felsenstein'`
+ `'indel-pairhmm'` factors — it owns **both**, so it is **mutually exclusive
with TKF-DP** (owns substitution) **and MixFrag** (owns indel), as the brief
states. The headline efficiency fact: despite the $O(L^2)$ DP, the **Felsenstein
column likelihoods stay $O(NL)$** ($U(j,c)$ computed once per (column, class) and
**cached**; PR §complexity) — the $O(L^2)$ is cheap fragment/TKF arithmetic over
block-(start,end) pairs, not likelihood evaluation.

The **main MCMC subtlety** (not in the source note, which conditions on a fixed
alignment): MixDom's per-column forward is **order-sensitive** (it scores one
indel ordering), whereas EvolMoves' standard target is **order-marginal**
(`logGapProb` sums orderings). To use it as a target while *sampling* alignments,
the indel ordering becomes an explicit auxiliary $\psi$ the chain marginalises —
carried on untouched gap regions, resampled on touched ones, joint MH against the
MixDom likelihood (§3.3). A **fixed-alignment** MixDom target needs none of this
(P1); joint alignment sampling does (P2), and it is the real engineering cost.
(Ancestral presence needs **no Fitch** in EvolMoves — it is read from the sampled
alignment.)

A **JAX reference implementation already exists** in tkf-mixdom
(`python/tkfmixdom/jax/tree/partition_recon{,_jax}.py` + tests), so the EvolMoves
port has a numerical oracle from day one — exactly the TS→(Rust/WGSL) audit
chain the project already uses.

---

## 1. The model (condensed; see PR §partition-recon)

Top-level TKF91 with indel rates $\to 0$ at fixed $\kappa_\main=\lambda_\main/
\mu_\main$. In the limit (PR eq. above §partition): the number of top-level
domains is $\geom(\kappa_\main)$ at the root, **every branch preserves the same
ordered domain list** (no top-level births/deaths), so the columns split into a
**single contiguous partition shared across the tree**. Parameters:

| Symbol | Meaning | d3f1 |
|---|---|---|
| $\kappa_\main$ | top-level geometric ratio (#domains) | scalar |
| $\domdist_\dom$ | top-level domain-class distribution | length $\ndom{=}3$ |
| $\lambda_\dom,\mu_\dom$ (+ frag) | per-domain **TKF92** indel | per class |
| $\ext^{(\dom)},\notext^{(\dom)},\fragdist$ | per-domain fragment Markov chain | $\nfrag{=}1$ (trivial → plain TKF92) |
| $\classdist_{\dom\frag c}$ | per-(domain,frag) site-class weights | $\nclasses{=}1$ (d3f1); 3/10 in `d3f1c3/c10` |
| $(\exch^{(c)},\eqm^{(c)})$ | per-site-class substitution model | per domain ($\approx 190{+}19$ each) |

So **d3f1 = a 3-component mixture of full (TKF92-indel + AA-substitution)
domains**, marginalised over the contiguous segmentation. (Contrast: TKF-DP =
per-*column* coevolution clustering; MixFrag = per-branch fragment-length
mixture. MixDom = per-*segment* mixture of whole evolutionary models.)

**Parameters (d3f1):** trained by SVI/Baum-Welch on Pfam; checkpoint
`pfam/svi_bw_d3f1_full_best_val.npz` (loaded by
`python/experiments/partition_recon_adapter.py`; val-LL ≈ −666/pair). v1 uses
these **fixed**; sampling them is a later option (§7). Confirm the exact npz path
+ key layout at port time (3×{exch,eqm,λ,μ,r}, $\kappa_\main$, $\domdist$).

---

## 2. The $O(L^2)$ Forward (the algorithm to port)

Input: the MSA, the tree, and a **per-node presence/absence profile $A(j)$**.
partition-recon.tex obtains $A(j)$ by Fitch because it assumes a *leaf-only* MSA;
in EvolMoves $A(j)$ for **all** nodes — leaves and ancestors — is read straight
from the **sampled alignment** (`BuildMSA` ranges over every node, `history.ts`),
so **no Fitch is needed**. The non-obvious consequence concerns the *column
ordering* of $A$ and is the crux of the integration — see §3.3. Three nested
pieces:

1. **Cached Felsenstein emissions $U(j,c)$** (PR §complexity, last bullet) — the
   column substitution likelihood under site class $c$ over the present subtree
   at column $j$. **Computed once per (column, class): $O(L\,\nclasses\,T\,|\alphabet|)$,
   cached.** This is the only place real phylogenetic likelihood is evaluated.
2. **Block likelihood $G(i,j,\dom)$** (PR eq. block-likelihood) via the
   intra-block **fragment Forward** $F_{i,j,\dom,f}$ (PR eq. intra-forward-
   base/recurse). It multiplies:
   - the **indel** score: per-branch **TKF91 transition products**
     $T_\tkf(\dom,i,j)=\prod_r B_\tkf(\dom,r,S_\tkf(r,i,j{-}1),S_\tkf(r,i,j))$,
     where the per-branch state $S_\tkf(r,i,j)\in\{\sta,\mat,\ins,\del\}$ is a
     **deterministic function of $A$** (PR §partition-setup); and
   - the **substitution** score: class-averaged emissions
     $E(\dom,j,f)=\sum_c \classdist_{\dom f c}\,U(j,c)$ (PR eq. for $E$).
   The fragment-extension term is gated by $\delta(A(j{-}1){=}A(j))$ (a fragment
   can only continue while the presence profile is unchanged).
3. **Inter-block Forward** (PR eq. forward-compact):
   $F(l,\dom)=\kappa_\main\,\domdist_\dom\sum_{k=0}^{l-1}\bar F(k)\,G(k{+}1,l,\dom)$,
   $\bar F(k)=\sum_m F(k,m)$; total $P(\mathrm{MSA}\mid\mathrm{tree})=(1{-}\kappa_\main)\sum_\dom F(L,\dom)$.

**Complexity** (PR §complexity): DP = $O(L^2(\nfrag^2+T)\,\ndom)$ (incremental
left-to-right $G$ updates: $O(\nfrag^2)$ frag transitions + $O(\nfrag\nclasses)$
emission + $O(T)$ TKF product per column-step), plus the **$O(NL)$** cached
Felsenstein. For d3f1 ($\nfrag{=}\nclasses{=}1$): DP $=O(L^2(1+T)\cdot 3)$ — i.e.
$O(L^2 T)$ arithmetic over the cheap TKF products, with the substitution work
amortised to $O(LT|\alphabet|)$. The scalar **Backward** + intra-block backward
(PR §backward, §intra-block-backward) give per-column **domain / fragment / site-
class / root-residue posteriors** (PR §posterior, §root-residue) — useful for
ancestral reconstruction and for SBC scalars, optional for the bare target.

---

## 3. EvolMoves integration

### 3.1 Shape: a no-own-state `factorOverrideTerm` owning **both** factors

The domain partition is **marginalised inside the likelihood** (Rao-
Blackwellised), so — unlike TKF-DP, which *samples* its partition — MixDom needs
**no new `ChainState` slot**. With fixed d3f1 params it is the **R1
`factorOverrideTerm`** no-own-state shortcut (`doc/plugin-author-guide.md`): a
`LogTargetTerm` whose `likelihoodFactorOverrides` claim both
`'substitution-felsenstein'` and `'indel-pairhmm'`, so
`validateLikelihoodOverrideOwnership` makes it **structurally incompatible with
TKF-DP / MixFrag** (each already owns one) — the brief's requirement enforced by
the framework, for free.

### 3.2 The joint is **non-separable** → single tempering axis (key hiccup)

EvolMoves tempers the two factor overrides **separately and result-level**:
`(1/T_sub)·subOverride + (1/T_indel)·indelOverride` (`mcmc.ts:980`). MixDom's
$O(L^2)$ forward returns **one joint** $\log P(\mathrm{MSA}\mid\mathrm{tree})$ in
which substitution and indel are multiplied *inside* the partition sum — it
cannot be split into two independently-tempered addends. **Recommendation:**
return the joint on a **single** factor (the substitution factor, since it
carries the column cache — §3.4) and `0` on the other, and temper it on **one
axis** (register a named `'mixdom'` axis via Extension A, or accept `T_sub`-only
tempering). Consequence to state plainly: **separable sub/indel replica
tempering does not apply** to a MixDom chain — the model couples them by
construction. A `'mixdom'` axis keeps replica exchange usable on a single
coupling temperature.

### 3.3 The order-sensitivity mismatch and the $(H,\psi)$ auxiliary (the crux)

**No Fitch.** Ancestral presence is part of the *sampled* alignment (`BuildMSA`
over all nodes), so $A(j)$ is read from the history; partition-recon's Fitch step
is only there for its leaf-only input.

**The real mismatch is indel *ordering*.** MixDom's block forward (§2) scores
indels by a left-to-right **product** of per-column TKF transitions over the given
MSA column order — the probability of *one* ordering (one state path). EvolMoves'
standard indel target is **order-marginal**: `logGapProb` "sum[s] over all
possible orderings of indel events" (`hmm.ts:162`), and
`logIndel = Σ_branches logPairAlignGapProb` depends only on each branch's
*homology*, invariant to the global arrangement of unaligned residues. So MixDom
is order-**sensitive** where the standard target is order-**invariant**. (It only
surfaces here because partition-recon conditions on a *fixed* alignment, whereas
EvolMoves *samples* alignments and wants a homology-level target.)

**What we want is the order-marginal of MixDom** — $\sum_\psi
P_{\text{MixDom}}(\text{MSA}[H,\psi]\mid\text{tree})$, the MixDom likelihood of the
*homology structure* $H$, exactly as standard TKF marginalises ordering. Obtain it
by making the ordering an explicit auxiliary the chain marginalises:

- **State $(H,\psi)$:** $H$ = homology (which residues align), $\psi$ = the I/D
  ordering. ($\psi$ is already implicit in EvolMoves' column-ordered MSA — we are
  just no longer allowed to let it cancel.) Target
  $\pi(H,\psi)\propto p(H)\,P_{\text{MixDom}}(\text{MSA}[H,\psi])$; **marginal over
  $\psi$ = the order-marginal homology likelihood.**
- **$\psi$ decomposes per gap region** (the arrangement of unaligned residues
  between two consecutive match columns is independent of the others given the
  match columns). So an alignment move **carries $\psi$ on untouched gap regions**
  (a deterministic, involutive identity → proposal density 1) and **resamples it
  only on the touched region** — and the move's own stochastic **traceback already
  emits that resampled $\psi$ for free** (the proposal is ∝ standard TKF; MH
  corrects to MixDom).
- **One joint MH coin** on $(H',\psi')$ against $P_{\text{MixDom}}$; reject reverts
  both $H$ and $\psi$.

**Two correctness subtleties:**

1. **The Hastings ratio must stop letting the ordering cancel.** EvolMoves'
   augmented-MH alignment moves were derived for the order-*flat* target, where
   the ordering terms cancel; under $P_{\text{MixDom}}$ they do not, so the
   ordering's contribution to $\pi$ must be carried explicitly in the ratio
   (precisely the explicit-$(H,\psi)$ framing). Reuse the move mechanism, swap the
   likelihood, **re-account the ratio**.
2. **The carry across a column-set-changing move must be a clean involution** —
   the same non-involution trap as `ais-partition-reinstantiation.md` R.3.
   "Untouched region $g$ in $H$" must map unambiguously to the same region in $H'$
   so $\psi_g$ carries and carries back identically. AlignSubtree (realign a
   subtree against a fixed rest) is clean; any move with an ambiguous region
   boundary re-creates the bias.

**MTM/guided proposals — only where it matters.** A randomly-tracebacked $\psi'$
can fit $P_{\text{MixDom}}$ poorly (cold-$\psi$ rejection), but **only in mixed
insertion+deletion (overlapping-indel) regions** — pure-insertion or
pure-deletion runs have a *forced* ordering ($\psi$ unique ⇒ MixDom = standard, no
penalty). So **measure overlapping-indel acceptance first**; reach for a $K$-try
MTM over tracebacks (the `reattachMtm` pattern) or a cheaper MixDom-*guided*
traceback only if it is actually poor — likely a minority of regions.

**Cost caveat the carry does *not* fix.** Carrying unchanged $\psi$ saves
*proposal* work and is required for DB, but the acceptance ratio still needs
$P_{\text{MixDom}}$ — a **global $O(L^2)$ forward every move** (the partition DP
couples columns). The cached $U$ (§3.4) keeps the *Felsenstein* part at $O(NL)$;
the DP arithmetic re-runs. Check whether the forward admits an **incremental
update** over the changed column span before assuming locality buys the DP too.

### 3.3a Dedicated ordering move

Alignment moves only re-shuffle $\psi$ inside the region they realign. For
ergodicity / mixing over orderings everywhere, add a small **ordering-resample
move**: fixed $H$, pick one gap region, resample its I/D arrangement (local
traceback), accept by MH against $P_{\text{MixDom}}$. Cheap on the proposal side;
shares the same $O(L^2)$ forward floor for acceptance.

### 3.4 Caching: reuse F5.10 for $U(j,c)$

The $O(NL)$ cached Felsenstein emissions map onto the existing **F5.10
content-addressable column cache** (`paramsHash→canonical-column-descriptor`):
key $U(j,c)$ by (column-coords-hash, tree-hash, per-class-$Q$-hash). The repo's
`felsenstein-paired.ts` / column-cache machinery is the model; the smoke test
`test_partition_recon_felsenstein_pt_cache.py` in tkf-mixdom confirms the same
caching is load-bearing in the reference. The $O(L^2)$ DP itself is plain
arithmetic — no caching needed there.

### 3.5 Oracle: validate against the JAX reference

The project's audit chain is **TS → Rust(f64) → WGSL(f32)** against a reference.
Here the reference is `python/tkfmixdom/jax/tree/partition_recon{,_jax}.py` (+
`tests/level3_thorough/test_partition_recon.py`). Port plan: (a) TS reference
matching the JAX forward to f64 tol on shared fixtures (regenerate from the JAX
side, like selectssm's golden vectors); (b) optional Rust/WASM + WGSL once TS is
locked. The $O(L^2)$ DP is a 1-D Forward — a good WGSL target later (the DP
shapes table in `CLAUDE.md` style), with the cached $U$ feeding it.

---

## 4. Reusable vs. new

| Need | Status |
|---|---|
| Felsenstein column likelihood $U(j,c)$ (+ mixture over classes) | **EXISTS** — `felsenstein.ts`, `felsenstein-paired.ts`, F5.10 column cache |
| Per-class substitution models $(\exch^{(c)},\eqm^{(c)})$ | **EXISTS** — `submat.ts` dense/blocky + C-series loaders |
| Presence profile $A(j)$ (all nodes) | **EXISTS** — read from the sampled alignment (`BuildMSA`); **no Fitch needed** (§3.3) |
| Stochastic traceback (emits the per-region $\psi$ proposal) | **EXISTS** — the pair-HMM forward/traceback the alignment moves already use |
| **$(H,\psi)$ ordering auxiliary**: carry/resample + re-accounted Hastings ratio + dedicated ordering move | **NEW** — §3.3 / §3.3a; the core MCMC change (reuses traceback for the resample) |
| TKF91/TKF92 branch transition matrices $B_\tkf$ | **EXISTS** — `tkf.ts` |
| Factor-override term, dual-factor ownership + validation | **EXISTS** — `factorOverrideTerm`, `validateLikelihoodOverrideOwnership` |
| **The $O(L^2)$ partition Forward** (inter-block + intra-block frag) | **NEW** — the core port (PR eqs forward-compact / block-likelihood / intra-forward) |
| **The $S_\tkf(r,i,j)$ presence→state map + incremental $T_\tkf$** | **NEW** — small, deterministic from $A$ |
| **Named `'mixdom'` tempering axis** | **NEW (small)** — Extension A registration (§3.2) |
| d3f1 param loader (npz → TS struct) | **NEW (small)** — one-time |
| Backward + posteriors (ancestral recon / SBC scalars) | **NEW, optional** — PR §backward/§posterior |

---

## 5. Hiccups / reconciliation points

1. **Non-separable tempering (§3.2)** — the binding integration constraint; pick
   the single-axis convention up front.
2. **Indel-ordering auxiliary (§3.3) — the crux.** MixDom is order-*sensitive*;
   the standard target is order-*marginal*. To recover the homology-level
   (order-marginal) MixDom likelihood: make the ordering an explicit auxiliary
   $\psi$ (carry on untouched gap regions, resample on the touched one, joint MH),
   **re-account the augmented-MH ratio so the ordering no longer cancels**, and
   keep the carry involutive across column-set changes. MTM/guided proposals only
   for mixed-I/D regions. This is the main MCMC engineering, not a footnote.
3. **Mutual exclusivity** — owns both factors ⇒ cannot compose with TKF-DP or
   MixFrag (enforced); a run is *either* MixDom *or* {TKF-DP/MixFrag/standard}.
4. **$O(L^2)$ wall-clock at scale** — fine for Pfam-domain $L$; for large $L$
   the $L^2$ DP (cheap per step) may still dominate the now-$O(NL)$ likelihood —
   measure, and consider the band/sparsity tricks the JAX impl uses.
5. **Posterior intra-block backward is $O(L^3\nfrag^2\ndom)$** (PR §complexity) —
   only pay it when ancestral posteriors are actually requested; the bare target
   needs only the $O(L^2)$ forward.
6. **Top-level limit fidelity** — the vanishing-top-level-indel assumption
   forbids domain births/deaths; the $n_\mathrm{top,indel}{=}1,2$ relaxations
   (PR rem. relaxing-top-level, $O(R),O(R^2)$ cost) are out of scope for v1.
7. **Param provenance** — `d3f1` exact npz path/keys to confirm; `d3f1c3/c10`
   add site classes (set $\nclasses{>}1$) at higher DP cost ($\times\nclasses$
   in $E$).

---

## 6. Phased plan

- **P0 — TS forward against the JAX oracle (≈2 wk).** Port the $S_\tkf$ map +
  incremental $T_\tkf$, the intra-block fragment Forward $G$, and the inter-block
  $O(L^2)$ Forward; match `partition_recon.py` to f64 on shared fixtures
  (d3f1, small trees/MSAs). Pure function of (history, params) — no runner wiring,
  zero risk.
- **P1 — `factorOverrideTerm` wiring, FIXED alignment (≈1 wk).** Register MixDom
  owning both factors with the single-axis tempering convention (§3.2); the d3f1
  loader; F5.10 caching of $U$. At a **fixed alignment** $\psi$ is fixed, so the
  target is a pure eval with **no ordering machinery** — exact immediately. Gate:
  $\ndom{=}1$ sanity check vs a hand-rolled single-domain forward; SBC on
  **MixDom-simulated** data (PR §mixdom-simulation) over branch-length/parameter
  moves only, to validate the target eval.
- **P2 — the $(H,\psi)$ ordering auxiliary for joint alignment sampling (≈2–3 wk;
  the main MCMC work, §3.3).** Carry/resample $\psi$ per gap region; re-account
  the augmented-MH Hastings ratio so the ordering no longer cancels; enforce the
  involutive carry across column-set changes; add the dedicated ordering move
  (§3.3a); MTM/guided proposals only if mixed-I/D acceptance measures poor. Gate:
  SBC with alignment moves **on**; confirm the marginal over $\psi$ recovers the
  order-marginal homology target.
- **P3 — posteriors + acceleration (deferred).** Backward + per-column domain/
  class/root posteriors (ancestral recon, SBC scalars); Rust/WASM then WGSL port
  of the 1-D Forward; `d3f1c{3,10}` site-class variants.

**Fixed-alignment MixDom target (P0–P1): ~3 person-weeks.** Joint
alignment+target sampling (P0–P2): **~5–6 weeks** — the ordering auxiliary (P2)
is the real cost, and the same fixed-alignment-first sequencing the f25b TKF-DP
plan uses. Behind the JAX oracle the whole way.

---

## 7. Open questions

1. **Tempering axis** — dedicated `'mixdom'` axis vs `T_sub`-only (§3.2)?
2. **Fixed vs sampled params** — v1 fixes d3f1; do we later *sample* $\kappa_\main$
   / $\domdist$ / per-domain rates (a stateful term + M-H/Gibbs moves), or keep
   them fixed as a model-comparison target?
3. **Which d3f1 variant** — plain d3f1 (no site classes) for v1, or jump to
   d3f1c3? (Recommend plain d3f1 first — smallest DP, exact reduction check.)
4. **Alignment-move interaction (now §3.3)** — every alignment/topology move
   changes $A$, resamples $\psi$ on the touched gap region, and busts the
   $U$-cache for affected columns. Acceptance still pays a **global $O(L^2)$
   forward**; confirm the partial $U$-recompute + (ideally) an incremental forward
   over the changed span is cheap enough per move.
5. **Scope of the top-level relaxation** — is $n_\mathrm{top,indel}{=}0$ adequate
   for the intended use, or is the $O(R)$ single-event relaxation wanted later?
