# BAli-Phy's MCMC kernel — a source-grounded guide (for EvolMoves)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

_Author: investigation agent, 2026-06-09. Source read: `bredelings/BAli-Phy`
`master` (shallow clone, commit current as of clone date) under
`/tmp/baliphy-src`. All file paths below are relative to that checkout.
This is grounded in the **C++/Haskell source**, not the papers; where the
code contradicts the papers I trust the code and flag it._

---

## Executive summary — the 5 things that matter for our alignment-recovery stall

1. **BAli-Phy almost never does a single-branch banded alignment resample as its
   workhorse.** Its core alignment move (`sample_alignment`, `src/mcmc/sample-alignment.cc`)
   is a **2-cell pair-HMM Forward over a FULL rectangular DP by default**
   (`yboundaries_everything`, `src/dp/dp-matrix.cc:119`); banding is opt-in and OFF
   unless you set `simple_bandwidth`. But more importantly the moves that actually
   *fix bad alignments* are the **"around-a-node" moves** (`sample_node`/3-way,
   `sample_tri`, `sample_A5`/5-way), which **simultaneously resample ALL pairwise
   alignments incident to one or two internal nodes**, and **sum over the internal
   node's character states AND its alignment columns** inside one DP. They are exact
   Gibbs/MH samples from the conditional. **This is the single biggest difference
   from our `AlignSubtree`, which only resamples one branch's pairwise alignment.**

2. **Every topology move re-derives the local alignment by DP for each candidate
   topology.** NNI (`three_way_topology_sample` → `sample_A5_multi` /
   `sample_tri_multi`) builds 2–3 candidate trees, **discards the alignment on the
   two affected internal branches** (`NNI_discard_alignment`), then runs the around-node
   DP **independently for each candidate** and selects among `{old tree, NNI-1, NNI-2}`
   with `choose_MH`. The proposed topology arrives **with a freshly DP-sampled
   alignment**, not the old (possibly bad) one. SPR is the same: regraft always triggers
   a 3-way DP realignment at the cut+graft site (`sample_SPR` → `sample_tri_multi`).
   So in BAli-Phy **the alignment is never "frozen" across a topology move** — the move
   *is* a joint (topology, local-alignment) proposal.

3. **SPR can additionally MARGINALIZE the alignment over attachment points**
   (`SPR_search_attachment_points(..., sum_out_A=true)`,
   `src/mcmc/sample-topology-SPR.cc:1130`). With `sum_out_A`, the score of attaching
   the pruned subtree on each candidate branch is `Pr[edge] = heated_probability /
   Pr_sampling_of_resampled_alignment` — i.e. it **sums over alignments via the same
   3-way DP** (`pr_sum_out_A_tri`) at each attachment point rather than scoring one
   fixed alignment. This is exactly the "sum over alignments when proposing a topology"
   that we asked about — it exists, it's `--spr_sum_out_A`, and it is OFF by default
   (default-on path drags the alignment along homology-preserved and re-samples locally
   at the chosen target).

4. **Internal-node characters are summed by Felsenstein (CLVs), and those CLVs are
   the emission probabilities of the alignment DP.** The match emission in the DP is
   the dot product of the two conditional-likelihood vectors being aligned
   (`DPmatrixEmit::emitMM`, `src/dp/dp-matrix.cc:424` — `total += m1[t]*m2[t]`). So a
   single around-node DP simultaneously integrates out (a) the internal sequence's
   residues and (b) the internal alignment columns. There is no "sample the internal
   sequence, then it traps the subtree" failure mode the way our fixed-internal-sequence
   pictures it.

5. **There is no parallel tempering / MC³ in the default `bali-phy` run.** `runMCMC`
   (`src/builtins/MCMC.cc:1315`) is a single chain; moves are interleaved by a
   per-kernel `rate`. The only "heating" is a **per-branch indel-prior softening**
   (`heat`/`heated_probability`; the `f=0.1` "unaligned fraction" in
   `RS07_branch_HMM_`, `src/imodel/imodel.cc:648`) that down-weights the indel prior
   during proposal scoring — NOT temperature on the whole posterior, NOT swapping chains.
   So BAli-Phy mixes on hard alignment problems **without** tempering, purely on the
   strength of (1)–(4): exact local conditional resamples that coordinate adjacent
   branches and that pigg-back on every topology change.

**Bottom line for our stall.** Our chain reaches the right topology but sits hundreds
of nats low *in the substitution term* because the leaf alignment is mis-paired and our
move only re-bands one pairwise alignment at a time. BAli-Phy escapes this with
**around-node Gibbs realignment** (re-derive *all* alignments around an internal node
from the leaf CLVs) and with **topology moves that re-sample the local alignment for
each candidate** (so a topology rearrangement carries an alignment re-derivation with
it). Neither of those is a "bigger band" — they are *structurally different moves* that
re-pair residues across multiple branches at once. The highest-leverage things we are
missing are, in order: (i) a 3-way **sample_node**-equivalent (resample all pairwise
alignments around one internal node, summing the node out), (ii) a 5-way
**sample_A5**-equivalent / NNI-that-resamples-its-own-alignment, (iii) the
`sum_out_A` SPR option. Details and code citations below.

---

## 0. Orientation: where the kernel lives

BAli-Phy is mid-migration from C++ to Haskell. The split as of this checkout:

- **The numerical move kernels are still C++**, in `src/mcmc/` and `src/dp/`. This is
  where every alignment/topology DP and acceptance computation happens.
- **The move *schedule* (which kernels, what relative weights) is Haskell**, in
  `haskell/Probability/Distribution/Tree/Moves.hs` and
  `haskell/Probability/Distribution/PhyloAlignment.hs`, wired through
  `haskell/MCMC/Moves/*.hs`.
- **The bridge** is `src/builtins/MCMC.cc`: each C++ top-level move is exposed as a
  `builtin_function_*Raw` that Haskell registers as a "transition kernel" with a `rate`.
- **The main loop** is `builtin_function_runMCMC` (`src/builtins/MCMC.cc:1315`):
  ```cpp
  for(int iterations=0; iterations < max_iterations; iterations++) {
      C.run_loggers(iterations);
      C.run_transition_kernels();
  }
  ```
  `run_transition_kernels` (`src/computation/context.cc:253`) fires each registered
  kernel a number of times drawn from its `rate` (`get_reps(rate) = floor(rate) +
  poisson(frac)`, `src/computation/context.cc:176`), interleaved in random time order.

The whole thing is one Bayesian "program" evaluated by a lazy change-propagation
machine (the `reg_heap`/`context`), which is how BAli-Phy gets cheap incremental
likelihood recomputation: a move changes a few `modifiable` regs, and only the
downstream likelihood factors are re-evaluated. That machinery is orthogonal to the
sampling math but is *why* full-DP realignment moves are affordable.

---

## 1. What it samples & the target distribution

**State space** (the joint `(tree, alignment, parameters)`):
- **Tree topology** — an unrooted (or time-rooted) binary tree.
- **Branch lengths** (or, for time-trees, node times).
- **The alignment**, stored as a set of **pairwise alignments, one per branch** (see §2).
- **Substitution model parameters** (exchangeabilities, equilibrium freqs, rate
  heterogeneity, etc.).
- **Indel model parameters** (insertion/deletion rate λ, mean indel/fragment length,
  fragment-extension `e`/`r`). Models: RS05, RS07, TKF1, TKF2, and a "fragment-switch"
  long-indel transducer — see §1b.

**Target.** The posterior over `(T, A, θ)`. The likelihood is the standard Felsenstein
substitution likelihood **summed over internal-node characters**, evaluated **column by
column given the alignment** `A`, times the **indel/alignment prior** `P(A | T, θ_indel)`.
The cleanest statement of the alignment-prior factor is the Haskell
`alignment_pr` (`haskell/Probability/Distribution/PhyloAlignment.hs`):

```
alignment_pr (AlignmentOnTree tree _ ls as) hmms model
    = (alignment_pr_top as tree hmms) / (alignment_pr_bot as tree model)
-- top: product over branches b of  P(pairwise alignment on b | branch HMM_b)
-- bot: (product over internal nodes n of lengthp(seqlen(n)))^2
```

i.e. `P(A|T,θ) = [ ∏_branches P_branch_HMM(a_branch) ] / [ ∏_internal_nodes P_len(L_n) ]^2`.
The numerator is the product of **per-branch pair-HMM path probabilities**; the
denominator removes the over-counting of internal-node sequence-length factors (each
internal node's length distribution is counted once per incident branch, so you divide
out `degree−1` copies — see `other_prior`, `src/dp/alignment-sums.cc:112`, and the
`^(1−degree)` in `alignment_prs_bot`). This is the GGI/TKF-family alignment prior.

**How the alignment enters the substitution likelihood.** The alignment defines, for
each column, which leaves/internal nodes have a residue ("homology characters"); the
Felsenstein pruning sum is taken over the residues at the internal nodes **for the
columns implied by `A`**. Concretely the per-branch substitution computation
(`peel_branch_*`, `calc_prob*` in `src/substitution/likelihood.cc`) walks the pairwise
alignments to know which parent/child residues are matched, deleted, or inserted, and
peels CLVs accordingly. **Internal-node characters are never explicit state** — they are
always summed (Felsenstein). Internal-node *gap/residue presence* (the alignment
columns) IS explicit state, but it gets re-sampled or summed by the alignment moves.

---

## 1b. The indel models (`src/imodel/imodel.cc`)

All are 5-state SMIDE-like pair HMMs `(S, M, G1=insert, G2=delete, E)` produced by
`get_branch_HMM(t)`:

| Model | `name()` | Class / fn | Notes |
|---|---|---|---|
| **RS05** | `"RS05"` | `SimpleIndelModel` (`imodel.cc:614`) | The "Redelings–Suchard 2005" single-residue-rate fragment model. Geometric fragment length via `fragmentize(Q,e)`; exit prob `t`. `lengthp` solved from a quadratic (the equilibrium length distribution). |
| **RS07** | (built by `RS07_branch_HMM_`, `imodel.cc:624`) | The current default-ish geometric-indel model. `δ` from `P_indel = 1−exp(−μt)`, `μ = D/(1−e)`; then `fragmentize(Q,e)`. This is the closest analog to **our TKF92** (geometric fragments, branch-length-dependent indel probability). |
| **TKF1** | `"TKF1"` | `TKF1`/`get_TKF1_HMM` (`imodel.cc:706`) | Exact TKF91 link/birth-death HMM. Single-residue indels (no fragments). |
| **TKF2** | `"TKF2"` | `TKF2` (`imodel.cc:813`) | TKF91 base + `fragmentize(Q,e)` → geometric fragments. **This is essentially TKF92** — our model. `lengthp` is marked `// FIXME - this is wrong; std::abort()` (so TKF2's length prior is not actually usable in their code path — a code-vs-paper discrepancy worth knowing). |
| **Long-indel / "fragment switch"** | `"FS_Transducer"` | `FS_Transducer`/`get_FS_Transducer` (`imodel.cc:1063`) | A two-class ("slow"/"fast") transducer giving non-geometric (mixture-of-geometrics) indel-length distributions — the "long indel" model. Implemented as a `PairTransducer` with silent-state elimination (`remove_silent`). |

**Key for us:** RS07 and TKF2 are the production models and both are **geometric-fragment
TKF-style** HMMs — the same family as our TKF92. So BAli-Phy's mixing success is NOT
because it uses a fundamentally easier indel model; it's the *moves*.

The `heat` mechanism: in `RS07_branch_HMM_` (and `SimpleIndelModel::get_branch_HMM`),
`delta = pow(delta, heat) * pow(f/(1+f), 1-heat)` with `f=0.1`. At `heat<1` this pulls
δ toward the "10% unaligned" value, **softening the indel prior** so proposals are scored
against a flatter alignment landscape. This is an *annealing of the indel contribution*,
applied per-branch during HMM construction; the cold (`heat=1`) posterior is the real
target. (See §5.)

---

## 2. State representation: the "A" / homology structure

### Internal data structure
Each variable-alignment data partition stores **one `pairwise_alignment_t` per directed
branch** (`src/dp/2way.{H,cc}`). A `pairwise_alignment_t` is a compact run of states from
the 2-way state set `A2::states::{S, M, G1(insert), G2(delete), E}` (`src/dp/A2_states.H`)
encoding the column-by-column M/I/D pattern between the parent and child sequence on that
branch. `convert_to_bits(a, bit_i, bit_j)` turns it into a vector of `HMM::bitmask_t`
where bit `i` = "parent has a residue here", bit `j` = "child has a residue here".

The *multiple* alignment is **implicit**: it is reconstructed from the per-branch pairwise
alignments by transitive closure of homology (`Glue_A`, `src/dp/hmm.cc:364`, and
`index-matrix.cc`/`alignment-util.cc` for the full MSA). This is the **"A" structure** —
homology is represented as a graph of pairwise correspondences, not a column matrix. It is
the direct analog of our partial-order MSA / `BranchPaths`.

### Internal-node sequences
**Internal-node residues are never stored or sampled as character states.** They are summed
out by Felsenstein every time the likelihood is touched. What *is* stored is each internal
node's **sequence length** (how many residues it has) and which columns it participates in
(via the incident pairwise alignments). So the variable state is `(topology, branch lengths,
per-branch pairwise alignments incl. internal-node lengths, params)`. When an alignment move
changes an internal node's length, it must correct the length-prior factor — that is the
`A3::correction` / `A5::correction` term (Redelings & Suchard 2007 Appendix A; see §3).

### How tree + alignment + params live together
Everything is one lazy Bayesian program (the `context`/`reg_heap`). The tree is a set of
`modifiable` branch-length and topology regs; the alignment is a set of `modifiable`
pairwise-alignment regs (`triggeredModifiableAlignment` in PhyloAlignment.hs); params are
`modifiable` reals. A move clones the context, mutates a few regs, asks the machine for the
new `probability()` (which recomputes only the dirtied factors), and accepts/rejects.

---

## 3. The full move set

Below, "top-level move" = a function registered as a transition kernel from Haskell.
Weights are the `rate` arguments in `Tree/Moves.hs` and `PhyloAlignment.hs`.

### 3.0 The schedule and weights (the proposal mixture)

`haskell/Probability/Distribution/Tree/Moves.hs`:
```haskell
addSPRMoves rate tree = do
  addMove rate       $ sampleSPRAll  tree
  addMove (rate/2)   $ sampleSPRFlat tree
  addMove (rate/2)   $ sampleSPRNodes tree
addTopologyMoves rate tree = do
  addSPRMoves rate tree
  addMove rate       $ walkTreeSampleNNIandBranchLengths tree
  addMove (2*rate)   $ walkTreeSampleNNI tree   -- cheap if alignment fixed
  addMove (0.5*rate) $ walkTreeSampleNNIandA tree
addLengthMoves rate tree = addMove rate $ walkTreeSampleBranchLengths tree
addTreeMoves rate tree = do
  addTopologyMoves (rate*2) tree
  addLengthMoves   (rate*2) tree
```
`haskell/Probability/Distribution/PhyloAlignment.hs`:
```haskell
alignment_effect (AlignmentOnTree tree n ls as) = do
  SamplingRate 1   $ add_move $ walkTreeSampleAlignments tree as
  SamplingRate 0.1 $ add_move $ realignFromTips tree as
```
Note: each `walkTree…` move is itself a **sweep** that visits every branch (in a
cache-friendly order computed by `walk_tree_path`, `src/mcmc/moves.cc:419`) and does a
per-branch sub-move. So "rate 1 for `walkTreeSampleAlignments`" means one full alignment
sweep over all branches per iteration.

### 3.1 Alignment-resampling moves (the heart of it)

These all live in `src/mcmc/` and share the DP engine in `src/dp/`. They are
**Gibbs/Metropolis-within-Gibbs from the exact conditional** computed by a pair-HMM (or
multi-way) Forward + stochastic traceback.

#### (a) 2-way single-branch resample — `sample_alignment` (`src/mcmc/sample-alignment.cc:154`)
- **Changes:** the pairwise alignment on ONE branch `b`, holding both endpoint sequences'
  lengths fixed (it samples among alignments with the *same* two sequence lengths — see
  the "SYMMETRY" comment at the top of the file, line 36). The endpoint sequences are the
  two CLV sets; one (`n2`) is the child, the other (`merge_branches` of everything behind
  `bb`) is the parent's conditional likelihood.
- **DP:** `sample_alignment_forward` builds a `DPmatrixSimple` (4 emitting states M/I/D plus
  silent S/E) over `(L1+1)×(L2+1)`. **Default boundary = `yboundaries_everything` = FULL
  rectangle** (`src/dp/dp-matrix.cc:119`). A band (`yboundaries_simple_band`) is used **only
  if `setting_exists("simple_bandwidth")`** (`sample-alignment.cc:169`). So out of the box
  this is a *full* pairwise Forward, not banded.
- **Sampling:** `Matrices->forward_band()` fills the Forward matrix with power-of-2
  rescaling (`fp_scale`), then `sample_path()` does a stochastic backward traceback
  (`src/dp/dp-matrix.cc:317`). This is an **exact Gibbs draw from `P(a_b | rest)`** over the
  represented path set.
- **Acceptance:** the move returns `Pr_sum_all_paths() / path_Q(*path)` (line 146). Because it
  is a Gibbs resample of the full conditional with the endpoint lengths fixed, the proposal
  is self-balancing; the returned ratio is a consistency/normalization factor that is 1 in
  the simple symmetric case. (In `sample-alignment.cc` the surrounding `sample_alignment`
  multiplies these and returns `total_ratio`, used by the runner's MH; the `NDEBUG` block
  is an extensive self-check that the sampling probabilities match the true posterior ratios.)

This is the move that is **closest to our `AlignSubtree`** — but note two differences even
here: (i) BAli-Phy's default is full DP, ours is banded around the current alignment; (ii)
this 2-way move is the *minority* path in `walk_tree_sample_alignments` (used ~85% of the
time, but only because the 3-way is reserved for degree-3 nodes 15% of the time — see (b)).

#### (b) 3-way "around a node" resample — `sample_tri` / `sample_node`
Two closely related forms; both **resample all three pairwise alignments incident to one
internal node `n0`, summing `n0` out**:

- **`sample_node`** (`src/mcmc/sample-node.cc:287`, via `sample_node_base`): glues the three
  branch HMMs into one,
  ```cpp
  HMM m123 = Glue(m1, Glue(m2, m3));  m123.hidden_bits.set(3);   // node 3 = the internal node, summed out
  ```
  The DP is a **`DParrayConstrained`** — a *1-D* DP indexed by the columns of the glued
  homology structure `a123` (NOT a 3-D grid; the internal node is summed analytically inside
  the HMM, and the *existing* homology of the three observed sequences constrains which
  states are allowed per column, `allowed_states_for_mask`). Forward + stochastic traceback
  resamples a joint 3-way path, from which the three new pairwise alignments are read off.
- **`sample_tri`** (`src/mcmc/sample-tri.cc:644`, via `tri_sample_alignment_base`, line 60):
  the *general* version used by NNI/SPR. It also glues three branch HMMs
  (`m123 = Glue(m1,Glue(m2,m3)); m123.hidden_bits.set(3)`), but the *two* of the three
  sequences that are on the "far" side (`n2,n3`) are pre-merged into a single CLV set
  `dists23 = get_column_likelihoods({dists2,dists3}, …)` constrained by their *current*
  alignment `a23` (held fixed). So `sample_tri` resamples the alignment of `n1`-vs-`{n2,n3}`
  through `n0`, **summing `n0`'s characters AND `n0`'s alignment columns**, while keeping the
  `n2`/`n3` sub-alignment order fixed. DP class: `DPmatrixConstrained` (2-D, full by default;
  banded only if `simple_bandwidth`).

The crucial property of (b): **it re-pairs residues across two or three branches at once,
using the leaf/CLV information on all of them**. If the current alignment has, say, a leaf
residue mis-stacked because its branch's pairwise alignment is locally wedged, the 2-way move
on that one branch may be unable to move it (moving it requires a compensating change on the
sibling branch through the internal node). The 3-way move *can*, because it resamples both
the branch and its sibling's correspondence through `n0` jointly. **This is precisely the
escape route our single-branch move lacks.**

#### (c) 5-way "around an internal branch" resample — `sample_A5` (`src/mcmc/sample-A5.cc:460`)
Resamples the **five pairwise alignments around the two internal nodes `n4,n5` of an internal
branch `b`** (`(n0,n4),(n1,n4),(n2,n5),(n3,n5),(n4,n5)`), summing **both** internal nodes out.
`A5::get_HMM` glues 5 branch HMMs; `m12345.hidden_bits` marks the two internal nodes; DP is a
`DParrayConstrained` over the glued homology columns (1-D again — the two internal sequences
are summed analytically). `sample_A5_base` reads off all five new pairwise alignments from one
sampled path. There is also a **2-D banded variant** `sample_A5_2D` (`src/mcmc/sample-A5-2D.cc`,
`DPmatrixConstrained` with `yboundaries_simple_band` when a `bandwidth` is supplied) used by
the `--A5_fraction` NNI variant for speed on long sequences.

#### (d) "cube" resample — `sample_cube` (`src/mcmc/sample-cube.cc`, `src/dp/dp-cube.{H,cc}`)
A genuine **multi-dimensional DP** (`state_matrix4`, 4-D) that, unlike (b)/(c), lets the
internal node's sequence vary more freely (it does not collapse to the 1-D glued-column form).
Enabled with probability `cube_fraction` (default 0) inside `sample_tri_multi`
(`src/mcmc/sample-tri.cc:560`) and in SPR/NNI. Heavier; used as an occasional booster.

#### The `*_multi` wrapper, `choose_MH`, and the length correction
All of (b)/(c) funnel through a `*_multi` routine (`sample_tri_multi`,
`sample_A5_multi`, `sample_node_multi`) that:
1. For each candidate `Parameters` object `p[i]` (a different topology, branch length, or just
   the same state), runs the around-node DP and forms
   `Pr[i] = rho[i] * heated_probability(p[i]) / sampling_pr(p[i]) * correction(p[i])`.
   `sampling_pr` is the probability the DP would re-sample the chosen alignment; dividing by it
   converts "Gibbs-sample the alignment then weight by posterior" into a correct MH over the
   *candidate set* (this is the Redelings–Suchard augmented-MH; the `check_sampling_probabilities`
   block, `src/dp/alignment-sums.cc:236`, asserts `π·ρ/P_sample` is constant across choices).
2. `choose_MH(0, Pr)` (`src/probability/choose.H:~135`) selects a candidate. `choose_MH` is a
   hybrid that uses MH-style accept for choices encountered before the current one and Gibbs-style
   for the rest, engineered so that `choose_MH_P(i,j,Pr)/choose_MH_P(j,i,Pr) = Pr[j]/Pr[i]`
   (detailed balance among candidates). When there's a single candidate it reduces to a plain
   Gibbs resample.
3. A final **n4/n5 length correction**: `if (uniform() > C1/C2) return -1;`
   (`sample-A5.cc:453`, `sample-tri.cc:532`, `sample-node.cc:277`). `C1/C2 =
   A3::correction(old)/A3::correction(new)` corrects for the fact that resampling changes the
   internal-node sequence lengths, which changes the dimension of the alignment space (Appendix
   A of Redelings & Suchard 2007). This is the analog of the length/Jacobian bookkeeping in our
   `rewindLogHR`.

### 3.2 Topology moves that integrate over (or carry) the alignment

This is the part most relevant to "tree moves that don't condition on one bad alignment."

#### NNI — `walk_tree_sample_NNI{,_and_branch_lengths,_and_A}` → `three_way_topology_sample`
`three_way_topology_sample` (`src/mcmc/sample-topology-NNI.cc:745`, the default 95% NNI path)
calls `three_way_NNI_sample` (line 641):
```cpp
vector<Parameters> p(3, PP);
p[1].NNI_discard_alignment(b1, b2);   // candidate NNI #1: THROW AWAY alignment on the 2 affected internal branches
p[2].NNI_discard_alignment(b1, b3);   // candidate NNI #2
// orders[i] = random node order for the 5-way DP on candidate i
int C = sample_A5_multi(p, orders, rho);   // resample the 5-way alignment for EACH candidate, then choose_MH
```
So: build 3 candidate trees `{current, NNI-left, NNI-right}`; on the two rearranged candidates
the internal-branch alignment is **discarded** and **re-derived by the 5-way DP**
(`sample_A5_multi`, §3.1c); then `choose_MH` picks among the three, each weighted by
`posterior / P_sample · correction`. **The proposed topology comes with a brand-new,
DP-sampled local alignment** — it never inherits the old (possibly wedged) one. This is the
mechanism that makes a topology change *also* a local-realignment opportunity.

Variants:
- `walk_tree_sample_NNI_and_A` (`moves.cc:605`) occasionally (`NNI+A_fraction`, default 0.01)
  routes to `three_way_topology_and_alignment_sample` → either `three_way_topology_and_A5_2D_sample`
  (5-way **2-D banded** alignment per candidate) or `three_way_topology_and_A3_2D_sample`
  (3-way per candidate). These are the heavier "resample MORE alignment per topology proposal"
  moves.
- `two_way_NNI_sample` (`moves.cc`/`sample-topology-NNI.cc:424`) and `two_way_NNI_SPR_sample`
  add branch-length proposals around the NNI; same `sample_A5_multi` core.
- For **fixed alignment** (`--imodel none`), NNI degenerates to `NNI_move` in
  `src/builtins/MCMC.cc:617`, which just `choose_MH`s among 3 topologies by
  `heated_probability` (no alignment DP — there's no alignment to resample).

#### SPR — `sample_SPR_all` → `sample_SPR_search_one` → `SPR_search_attachment_points`
Two flavors, both in `src/mcmc/sample-topology-SPR.cc`:

1. **Simple SPR** (`sample_SPR`, line 450; used by `sample_SPR_flat`, `sample_SPR_nodes`):
   prune subtree at `b1`, regraft at a chosen target `b2`, then
   `sample_tri_multi(p, nodes, {1,1})` to choose between `{old tree, new tree}` — and the new
   tree's regraft node gets a **fresh 3-way DP alignment** at the cut/graft site. Again the
   topology change carries a local realignment.

2. **SPR-with-attachment-search** (`sample_SPR_search_one`, line 1440; the default
   `sample_SPR_all` path): this is the sophisticated one.
   - `SPR_search_attachment_points` (line 1130) prunes the subtree once, then **walks it along
     every candidate attachment branch in the allowed range** (`spr_full_range`), incrementally
     moving the 3-way homology (`move_pruned_subtree`) so it never re-peels the whole tree, and
     scores each candidate edge.
   - **The scoring has two modes, controlled by `sum_out_A`:**
     ```cpp
     if (sum_out_A) {
         auto A_sampling_pr = pr_sum_out_A_tri(p2, a23_constraint, nodes_);   // SUM over alignments via 3-way DP
         Pr[target_edge] = heated_probability / *A_sampling_pr;
     } else {
         Pr[target_edge] = p2.heated_likelihood();   // score the dragged-along (homology-preserved) alignment
     }
     ```
     (`set_attachment_probability`, line 1087.) With `sum_out_A`, the attachment score
     **marginalizes the alignment** at each candidate location (this is literally "sum over
     alignments when proposing the topology"). Without it, the alignment is **dragged along**
     keeping homologies (`preserve_homology = not sum_out_A`), and only the likelihood of that
     dragged alignment scores the candidate.
   - `sum_out_A` defaults to **false**, enabled per-move with probability `spr_sum_out_A`
     (default 0, `sample-topology-SPR.cc:1454`) or wholesale via `sample_SPR_A_search_all`.
   - **Either way**, after `choose_MH` picks the target edge, the accept step
     `SPR_accept_or_reject_proposed_tree` (line 1253) calls `sample_tri_multi` to **re-sample the
     3-way alignment at the chosen regraft site** and does the final MH (with the reverse-proposal
     probability computed by a second `SPR_search_attachment_points` call on the proposed tree,
     line 1294 — full reverse-move bookkeeping for detailed balance).

**Direct answer to "does BAli-Phy's topology move analytically marginalize the alignment?":**
*Optionally, yes (SPR `sum_out_A` / `--spr_sum_out_A`), but it is OFF by default.* The
default-on behavior is subtly different and arguably more important: **the alignment is
re-derived by DP locally for whichever topology is chosen** (3-way for SPR, 5-way for NNI), so a
topology move is never scored-and-committed against a frozen bad alignment for the region it
touches. The full-marginalization `sum_out_A` mode mainly improves the *attachment-point
selection* (so it proposes good targets), at extra cost.

### 3.3 Branch-length / node / parameter moves
- **Branch lengths:** `walk_tree_sample_branch_lengths` → `sample_branch_length_`
  (`moves.cc:488`) which mostly **slice-samples** (`slice_sample_branch_length`,
  `src/mcmc/slice-sampling.cc`; `branch_slice_fraction` default 0.9) and occasionally does a
  multiplicative `change_branch_length`. Also `slide_node`/`change_3_branch_lengths` to move a
  node while keeping incident totals.
- **Node times (time-trees):** `slice_sample_node_time`.
- **Substitution & indel parameters:** sampled via generic `slice_sample` /
  `metropolisHastings (propose x dist)` over the `modifiable` reals
  (`src/builtins/MCMC.cc` `sliceSampleRaw`, `haskell/MCMC/Moves/MH.hs propose`). Indel rate,
  mean length, fragment-extension are all just real parameters with priors in `imodel.cc`.
- **Tree-length / scaling:** `scaleGroupsProposalRaw` / `scaleGroupsSliceRaw`
  (`src/builtins/MCMC.cc:486/433`) scale a group of branch lengths (and divide a complementary
  set) by a common factor — the analog of our `TreeScaling`. MH ratio `factor^(n_scaled −
  n_complement)`.
- **Combined param+alignment:** `tri_sample_alignment_and_parameter` /
  `sample_parameter_and_alignment_on_branch` — propose a parameter, then resample the 3-way
  alignment conditional on it, accept jointly. (Useful so indel-param moves don't fight the
  alignment.)

### 3.4 Gibbs / specialty moves
`gibbsSampleCategorical` (exact discrete Gibbs over a categorical modifiable),
`sum_out_coals`, `discreteUniformAvoidMH`, `incDecMH`, `interchangeEntries` (label-swap Gibbs
for partition/DP-mixture models) — all in `src/builtins/MCMC.cc`. Not central to alignment
mixing but show the pattern: wherever a conditional is cheap, BAli-Phy uses exact Gibbs.

---

## 4. How internal-node sequences are handled (and why a subtree never gets "trapped")

Two distinct sums, both done analytically inside the alignment moves:

1. **Internal-node CHARACTERS → Felsenstein.** Never sampled; always summed. In the alignment
   DP the match-state emission is the dot product of the two conditional-likelihood vectors
   (CLVs) being aligned: `DPmatrixEmit::emitMM` (`src/dp/dp-matrix.cc:424`)
   `for(t) total += m1[t]*m2[t]`. The CLVs themselves come from `peel_*` /
   `get_column_likelihoods` / `merge_branches` (`src/substitution/likelihood.cc`), which fold the
   *entire subtree behind* each side into a per-column likelihood vector. So a 3-way DP around
   `n0` already integrates over the residues at `n0` **and** propagates the full subtree
   likelihood from beyond `n1,n2,n3` via their CLVs (`shift`/`merge_branches`).

2. **Internal-node ALIGNMENT COLUMNS → summed by the DP, then re-sampled.** Because the around-node
   DP marks the internal node as `hidden_bits`, the Forward sum runs over **all ways the internal
   node's residues could align to its neighbors** (insertions at the node, deletions, etc.). The
   stochastic traceback then *re-samples* a fresh internal alignment. So the internal alignment is
   never a fixed quantity that can wedge the subtree — every around-node or topology move re-draws
   it from the conditional implied by the neighbors' (summed) sequences.

**The `other_subst` optimization** (`src/dp/alignment-sums.cc:107`,
`src/substitution/likelihood.cc:other_subst`): the substitution likelihood of all columns that
*don't* involve the resampled nodes is factored out and cached as a single multiplicative
constant carried on the CLVs (`Likelihood_Cache_Branch::other_subst_`). So an around-node move
only re-evaluates the DP over the local region; the rest of the tree's likelihood is a precomputed
scalar. This is what makes full-DP local realignment affordable inside an inner MCMC loop.

**Why this dissolves the "bad internal alignment traps a subtree" problem:** in our formulation a
subtree's internal sequence/alignment is part of the state and only one branch's pairwise alignment
moves at a time, so a locally-consistent-but-globally-wrong internal alignment can be a fixed point.
In BAli-Phy the internal sequence is *summed*, and the internal alignment is *jointly re-drawn with
its neighbors* on every around-node/topology move, so there is no persistent internal-alignment state
to get stuck in.

---

## 5. Mixing machinery

- **No MC³ / parallel tempering in the default chain.** `runMCMC` is a single chain
  (`src/builtins/MCMC.cc:1315`). (`grep` for MCMCMC / Metropolis-coupling / heated-chain swapping
  in the live `run_transition_kernels` path turns up nothing.) Historically `bali-phy` had a
  `MCMCMC`/heating option; in this codebase the orchestration that survives is single-chain.
- **Indel-prior annealing (`heat`).** The one "temperature"-like knob is per-branch indel-HMM
  softening (`RS07_branch_HMM_`/`SimpleIndelModel::get_branch_HMM`, `f=0.1`,
  `delta = δ^heat · (f/(1+f))^(1−heat)`). It flattens the indel prior used in *proposal scoring*
  so the chain can traverse intermediate alignments more freely. `heated_probability` /
  `heated_likelihood` are used throughout the `*_multi` scoring. This is a within-move device,
  not a swap-based scheme.
- **Proposal mixture / schedule (the real mixing engine).** §3.0. The combination that empirically
  works: cheap full-tree NNI sweeps (`walkTreeSampleNNI`, weight 2) that each carry a 5-way local
  realignment; a full alignment sweep (`walkTreeSampleAlignments`, weight 1) mixing 2-way (85%) and
  3-way around-node (15%) resamples; SPR sweeps (with optional alignment marginalization);
  slice-sampled branch lengths; `realignFromTips` (weight 0.1) for occasional deep restructuring.
  The **order** is randomized-interleaved by `rate` (`get_reps` + random `first_occurrence_time`).
- **Cache-aware sweep order.** `walk_tree_path` (`moves.cc:419`) orders branch visits to minimize
  how far the likelihood "root" has to move — a performance feature that makes the many full-DP
  resamples per iteration cheap, which is itself part of *why* BAli-Phy can afford to mix with
  exact resamples instead of cheap nudges.
- **What empirically makes it mix on hard alignment problems** (per the source structure + the
  Redelings–Suchard papers the code implements): the around-node Gibbs resamples (3-/5-way) that
  re-pair residues across multiple branches simultaneously, and the topology moves that re-derive
  the local alignment per candidate so topology and alignment co-move. The comment at
  `moves.cc:543-547` is telling: the 3-way NNI is preferred over 2-way precisely because "when the
  branch length is non-zero and one of the two other topologies is good while one is bad," summing
  the alignment gives it ~2× the acceptance — they observed this on the Enolase-48 dataset.

---

## 6. The DP details (compare to our SMIDE/TKF Forward)

### Engines (`src/dp/`)
- `DPmatrix` / `DPmatrixSimple` / `DPmatrixEmit` (`dp-matrix.{H,cc}`): **2-D** pair-HMM Forward.
  `DPmatrixSimple` = unconstrained (2-way `sample_alignment`); `DPmatrixConstrained` = per-column
  allowed-state restriction (used by 3-way `sample_tri` and 2-D `sample_A5_2D`, where the held-fixed
  far-side alignment pins which states each column may take).
- `DParray` / `DParrayConstrained` (`dp-array.{H,cc}`): **1-D** Forward over the columns of a glued
  homology structure. Used by `sample_node` (3-way) and `sample_A5` (5-way). **Key trick:** an
  N-way alignment with the internal node(s) summed out, *and the far sequences' mutual alignment
  held fixed*, reduces to a 1-D DP over the combined column index — exactly the dimensional collapse
  we use for our Triad HMM (1-D over the state path). BAli-Phy generalizes it to 5-way.
- `DPmatrixCube` (`dp-cube.{H,cc}`, `state_matrix4`): a genuine **4-D** DP that does NOT collapse —
  lets the internal sequence length vary against two neighbors freely. The expensive fallback,
  gated by `cube_fraction`.

### States
- 2-way: `{S, M, G1=insert, G2=delete, E}` (`A2_states.H`) — exactly our SMIDE `{S,M,I,D,E}`.
- N-way: built by `Glue(top, bottom)` (`src/dp/hmm.cc:176`), which composes two HMMs on their shared
  ("glue") sequence. Glue states are products of the component states, with bookkeeping for
  "remembered" vs "committed" residues so that the I-after-D ordering is canonicalized (the long
  comment at `hmm.cc:161-175`). The 3-way HMM has 1 silent state; the 5-way has more. This is BAli-Phy's
  analog of our 13-state Triad HMM, but constructed compositionally for arbitrary N rather than
  hand-derived.

### Banding strategy
- Default: **none** (`yboundaries_everything`, full rectangle, `dp-matrix.cc:119`).
- Optional simple diagonal band: `yboundaries_simple_band(I,J,W)` (`dp-matrix.cc:131`) — a band of
  half-width `W` around the *diagonal* (NOT around the current path), widened by `|J−I|`. Engaged by
  the global `simple_bandwidth` setting or the per-move `bandwidth` argument (e.g. `A5_2D`,
  `three_way_topology_and_A5_2D_sample`).
- **There is explicitly NO production band-around-the-current-path.** `sample_tri_multi(..., int
  bandwidth)` (`src/mcmc/sample-tri.cc:587`) tried "bandwidth around the CURRENT PATH instead of the
  diagonal," and the source says: *"It is broken"* and `std::abort()`s in the middle (line 618). The
  long comment at `sample-topology-SPR.cc:1336-1362` (BDR, 2025-05-18) records that a path-relative
  band for SPR is *hard to make reversible* and is unfinished. **This is a direct, load-bearing
  signal for us:** BAli-Phy's author deliberately uses full or diagonal-band DP and considers the
  band-around-the-current-alignment approach (which is exactly what our `AlignSubtree` does)
  reversibility-fragile and unfinished.

### Numerical scaling
Power-of-2 block rescaling per cell/column (`fp_scale::hi_cutoff/lo_cutoff`, integer `scale()` field;
`dp-matrix.cc:107-115, 585-593`). Final `Pr_total *= 2^scale · total`. This is BAli-Phy's equivalent
of our log-space / log-rescale; it works in linear space with an integer exponent per cell, which is
fast and is what their WGSL-equivalent (none here) would mirror. There is an `assert(Pr_total <= 1.0)`
sanity bound throughout (these are genuine probabilities, the Forward sum is a sub-probability).

### Complexity
- 2-way: `O(L1·L2·S)` time, `O(L_band)` memory (the `state_matrix` stores only cells inside the
  y-extents). `S = 5`.
- 3-way (`DParrayConstrained`): `O(|glued columns| · S_3)` — linear in the combined alignment length,
  because the internal node is summed analytically and the far alignment is fixed. Much cheaper than a
  true 3-D `O(L^3)` cube.
- 5-way: similarly `O(|glued columns| · S_5)` (1-D); the 2-D `sample_A5_2D` is `O(L1·L_234·S)`.
- cube: the genuine `O(L1·L2·L3·S)` blow-up; hence gated behind `cube_fraction`.

---

## 7. Implications for EvolMoves (the section to act on)

Recall our move set: **AlignSubtree** (single-subtree banded pairwise-alignment resample),
**PruneGraftAlign** (SPR + realign), **NNI/NNIAlign** (local topology ± realign), **TreeScaling**,
**BranchSliding**. And recall this repo's own empirical finding
(`doc/findings/m3-alignment-recovery-plan.md`): from a displaced start, the chain reaches the right
*topology* but sits hundreds of nats low **in the substitution term** because **leaf residues are
mis-paired** (≈80% of the gap is `dSub`, not indel), and **the alignment clock is frozen even at
D=1** while AlignSubtree accepts ~0%.

### (a) Which BAli-Phy move(s) we are MISSING

| BAli-Phy move | What it does that we lack | EvolMoves status |
|---|---|---|
| **`sample_node` (3-way around an internal node)** | Resamples ALL THREE pairwise alignments incident to an internal node **jointly**, summing the node out. Re-pairs residues across a branch *and its sibling* through the node in one Gibbs draw. | **MISSING.** Our `AlignSubtree` resamples one subtree's alignment but (per the code map) along a single branch envelope; we have no "resample the 3 alignments around node `n` together" move. |
| **`sample_A5` (5-way around an internal branch)** | Joint resample of the 5 pairwise alignments around the two internal nodes of an internal branch, both nodes summed. | **MISSING.** |
| **NNI that re-derives its own alignment per candidate** (`three_way_NNI_sample` → `sample_A5_multi`) | For each candidate topology, **discard** the affected internal-branch alignment and **re-draw it by 5-way DP**, then `choose_MH`. Topology and local alignment co-move. | **PARTIAL.** We have NNIAlign, but verify (per P1-6 in the plan) whether it re-derives the alignment *for each candidate by DP* and selects with a proper `choose_MH`, or whether it conditions on / drags one alignment. The BAli-Phy pattern is `discard → DP-resample-per-candidate → choose_MH`. |
| **SPR `sum_out_A`** (marginalize alignment over attachment points) | Score each regraft target by `posterior / P_sample` summed over alignments (`pr_sum_out_A_tri`). | **MISSING** (optional even in BAli-Phy). Lower priority. |
| **2-way default = FULL DP** | `sample_alignment` uses full rectangular Forward by default; band is opt-in. | **DIVERGENT.** We band by default *around the current alignment* — the one approach BAli-Phy's author marked "broken/unfinished" for reversibility (`sample-tri.cc:587`, `sample-topology-SPR.cc:1336`). |

### (b) Is our banded single-subtree resample fundamentally weaker than BAli-Phy's alignment move?

**Yes, in two independent ways:**

1. **Dimensionality of the conditional.** Our move resamples *one branch's* pairwise alignment given
   everything else fixed (including the internal sequence and the sibling alignment). BAli-Phy's
   workhorse around-node move resamples *all alignments incident to a node* and **sums the node's
   sequence out**. When a leaf residue is mis-paired, fixing it typically requires a *coordinated*
   change on two branches meeting at the internal node (move the residue's match column on branch A
   AND the compensating gap on branch B). A one-branch conditional resample literally cannot make that
   joint move — the other branch is held fixed — so the mis-pairing is a fixed point of the
   single-branch kernel. This matches our observed ~0% acceptance and frozen `dSub`. The 3-way move
   has the mis-pairing in its support and resamples it away.

2. **Band-around-current-alignment vs full/diagonal DP.** Banding around the *current* alignment means
   the proposal can only reach alignments within `W` columns of where we already are. If the truth is a
   large coordinated re-pairing, it is outside the band, so it's proposed with probability ~0 — exactly
   a frozen clock. BAli-Phy uses **full** (or diagonal-band, which is anchored to the *sequence
   geometry*, not the current path) DP, so the entire alignment space is reachable in one draw. The
   author's own note (`sample-tri.cc:580-618`) that the path-relative band is "broken" and
   reversibility-fragile is a strong independent warning about our default.

(One caveat to be fair to our kernel: this repo already validated `AlignSubtree`'s H-R against the exact
alignment posterior on a *small* fixture (`_stat_alignsubtree_mh_vs_exact`). That establishes the move
is *correct* (samples the right conditional in the limit), not that it *mixes* — a band-limited,
single-branch correct Gibbs move can still have astronomically long relaxation time on a coordinated
re-pairing. The plan's P1-6 is right to demand the same battery on the move that actually carries
recovery.)

### (c) Do BAli-Phy's topology moves marginalize the alignment, and is that the key?

- **They CARRY a freshly-DP-sampled local alignment for the chosen topology** (always: 5-way for NNI,
  3-way for SPR). This is the everyday mechanism and is almost certainly more important to mixing than
  full marginalization.
- **They CAN marginalize over alignments** for *attachment-point selection* (SPR `sum_out_A`), but it's
  off by default and mainly improves proposal targeting, not the fundamental ability to escape.

The key for our specific failure is **not** "marginalize the alignment in the topology move." Our chain
already finds the right topology; the problem is the *alignment given that topology* is frozen. So the
decisive BAli-Phy mechanism for us is the **around-node Gibbs realignment** (3-/5-way), which is what
re-pairs the leaf residues — whether triggered as a standalone alignment move or as the alignment
re-derivation inside an NNI. Marginalizing alignments inside topology moves would help if we were stuck
on topology, which we are not.

### (d) The 2–3 highest-leverage changes, ranked, each tied to a BAli-Phy mechanism

**1. Add a 3-way "around-a-node" alignment resample (the `sample_node` analog). HIGHEST LEVERAGE.**
   - *Mechanism:* `src/mcmc/sample-node.cc` `sample_node_base` / `src/mcmc/sample-tri.cc`
     `tri_sample_alignment_base`. Glue the three branch HMMs incident to internal node `n` into one
     (our Triad HMM is already exactly the 3-way glue for the node-splitting case), mark `n` hidden,
     run a Forward over the glued homology columns (use our existing TriadHMM / TriadGapBlock
     machinery — we already have the 1-D-over-state-path collapse), stochastic-traceback a joint
     3-way path, read off **all three** new pairwise alignments, and accept with the
     Gibbs/`choose_MH` ratio plus the `A3::correction` length term (which is the analog of our
     `rewindLogHR` length bookkeeping).
   - *Why first:* it directly attacks the observed failure — coordinated re-pairing of leaf residues
     across two branches through their internal node — which our single-branch move provably cannot
     do. This is the move BAli-Phy's own comment (`moves.cc:543`) credits with ~2× acceptance on hard
     cases. We already have most of the DP (Triad HMM, gap-block DP); the new work is the multi-branch
     traceback + the joint accept.

**2. Make NNIAlign re-derive its alignment per candidate by DP, then `choose_MH` (the
   `three_way_NNI_sample` pattern), and stop banding around the current path. HIGH LEVERAGE.**
   - *Mechanism:* `src/mcmc/sample-topology-NNI.cc:641` (`three_way_NNI_sample`) +
     `src/mcmc/sample-A5.cc` (`sample_A5_multi`) + `choose_MH` (`src/probability/choose.H`).
     For each NNI candidate, **discard** the internal-branch alignment and **re-draw** it from the
     around-branch DP, then select among `{current, NNI-1, NNI-2}` with the augmented-MH selector
     so detailed balance holds across the candidate set. Crucially, use a **full or diagonal-band**
     DP (anchored to sequence geometry), not a band around the current alignment — the latter is the
     reversibility-fragile, mixing-killing choice BAli-Phy abandoned.
   - *Why second:* it turns every topology proposal into a local realignment opportunity (so the
     chain isn't relying on a separate alignment move to later fix what the topology move committed),
     and it removes the path-relative band that is plausibly the literal cause of the frozen clock.
   - *Cheaper partial version if the full 5-way is too much:* even routing NNIAlign's realignment
     through the 3-way around-node move of (1) on the affected node(s) would capture most of the
     benefit.

**3. (If 1–2 don't fully un-stick it) Drop the band-around-current-alignment default in AlignSubtree
   in favor of full / diagonal-band DP; and/or add indel-prior annealing during proposal scoring.**
   - *Mechanism for the band:* `yboundaries_everything` vs `yboundaries_simple_band`
     (`src/dp/dp-matrix.cc:119,131`) — diagonal band keyed to `(L1,L2)`, not to the current path.
     Our envelope refactor (per `SESSION-HANDOFF.md`) is the right place; the BAli-Phy lesson is that
     the band must be anchored to sequence geometry (or absent), because a path-relative band caps the
     proposal's reach at the current alignment and is hard to keep reversible.
   - *Mechanism for annealing:* `RS07_branch_HMM_`'s `heat`/`f=0.1` (`src/imodel/imodel.cc:648`) —
     soften the *indel* contribution during proposal construction so intermediate alignments are not
     so penalized. The plan (P2) already flags indel-tempering as the right ladder variant; BAli-Phy's
     version is a per-branch within-move softening, which is simpler than a replica ladder and is
     applied exactly where the rejecting term lives. **Caveat from our own data:** ≈80% of our gap is
     *substitution*-side, so indel annealing alone is unlikely to be sufficient — it helps the chain
     *traverse* intermediate alignments, but the re-pairing power has to come from the multi-branch
     resample of (1)/(2).

### A note on what is NOT the fix
- **Not "a bigger band."** The plan already found band 24→full didn't un-stick it, and BAli-Phy
  agrees implicitly: full DP on a *single branch* is still a single-branch conditional and won't make
  the coordinated re-pairing move. The fix is the *multi-branch* resample, not a wider single-branch
  one.
- **Not parallel tempering (by itself).** BAli-Phy mixes on hard alignments with **no** MC³. If our
  around-node + per-candidate-realignment moves are added and it still doesn't mix, tempering is a
  secondary lever — but BAli-Phy's existence proof is that the *moves*, not a ladder, are what carry it.
- **Not marginalizing alignments in the topology move.** We are not stuck on topology. The leverage is
  in the alignment-conditional-on-topology, i.e. the around-node Gibbs resample.

---

## Appendix: file/symbol index for verification

| Concept | File : symbol |
|---|---|
| Main loop | `src/builtins/MCMC.cc:1315` `builtin_function_runMCMC`; `src/computation/context.cc:253` `run_transition_kernels`; `:176` `get_reps` |
| Move schedule + weights | `haskell/Probability/Distribution/Tree/Moves.hs`; `haskell/Probability/Distribution/PhyloAlignment.hs` (`alignment_effect`) |
| Move↔Haskell bridge | `src/builtins/MCMC.cc` `builtin_function_*Raw`; `haskell/MCMC/Moves/{Tree,Alignment,MH}.hs` |
| 2-way alignment resample | `src/mcmc/sample-alignment.cc:69` `sample_alignment_forward`, `:133` `sample_alignment_base`, `:154` `sample_alignment` |
| 3-way around-node | `src/mcmc/sample-node.cc:55` `sample_node_base`, `:287` `sample_node`; `src/mcmc/sample-tri.cc:60` `tri_sample_alignment_base`, `:551` `sample_tri_multi`, `:644` `tri_sample_alignment` |
| 5-way around-branch | `src/mcmc/sample-A5.cc:51` `sample_A5_base`, `:276` `sample_A5_multi`, `:460` `sample_A5`; 2-D banded `src/mcmc/sample-A5-2D.cc` |
| cube (true N-D) | `src/mcmc/sample-cube.cc`; `src/dp/dp-cube.{H,cc}` (`state_matrix4`) |
| augmented-MH bookkeeping | `src/dp/alignment-sums.{H,cc}` (`sample_A3_multi_calculation`, `check_sampling_probabilities`, `other_subst`, `other_prior`) |
| `choose_MH` selector | `src/probability/choose.H` (`choose_MH`, `choose_MH_P`) |
| MH accept | `src/computation/context.cc:764` `accept_MH`, `:804` `perform_MH` |
| NNI (default) | `src/mcmc/sample-topology-NNI.cc:745` `three_way_topology_sample`, `:641` `three_way_NNI_sample`, `:96` `two_way_topology_sample`; NNI+A `:981` `three_way_topology_and_alignment_sample`, `:853`/`:918` A5-2D/A3-2D variants |
| SPR | `src/mcmc/sample-topology-SPR.cc:450` `sample_SPR`, `:1130` `SPR_search_attachment_points`, `:1087` `set_attachment_probability` (`sum_out_A`), `:1253` `SPR_accept_or_reject_proposed_tree`, `:1440` `sample_SPR_search_one`, `:1576` `sample_SPR_all`, `:1612` `sample_SPR_A_search_all` |
| broken path-band / reversibility note | `src/mcmc/sample-tri.cc:579-618` (`std::abort()`); `src/mcmc/sample-topology-SPR.cc:1336-1362` (BDR note) |
| DP engine (2-D) | `src/dp/dp-matrix.{H,cc}` (`DPmatrixSimple`, `DPmatrixConstrained`, `forward_band`, `sample_path`, `emitMM`); banding `:119` `yboundaries_everything`, `:131` `yboundaries_simple_band` |
| DP engine (1-D glued) | `src/dp/dp-array.{H,cc}` (`DParrayConstrained`) |
| HMM glue (N-way construction) | `src/dp/hmm.cc:176` `Glue`, `:364` `Glue_A`, `:447` `get_path_unique` |
| indel models | `src/imodel/imodel.cc`: RS05 `:614`, RS07 `:624`, TKF1 `:706`, TKF2 `:813`, long-indel `:1063` |
| substitution likelihood (Felsenstein + alignment) | `src/substitution/likelihood.{H,cc}` (`peel_*`, `get_column_likelihoods`, `merge_branches`, `other_subst`, `calc_prob*`) |
| alignment-prior target factor | `haskell/Probability/Distribution/PhyloAlignment.hs` (`alignment_pr`, `alignment_pr_top/bot`) |
