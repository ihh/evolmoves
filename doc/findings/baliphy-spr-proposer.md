# BAli-Phy's SPR proposer — authoritative source reference (for EvolMoves)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

_Author: investigation agent, 2026-06-20. Pure source read (no build/run) of the
bali-phy fork at `~/baliphy/src` (files dated 2026-06-09; `sample-topology-SPR.cc`
2026-06-18). All `file:line` citations are to that working copy. This supersedes
and corrects the partial `baliphy-spr-slice-vs-our-mtm.md` (which had the default
slice/marginalisation behaviour wrong — see §0). Companion: the broader
`baliphy-mcmc-kernel-guide.md`._

---

## 0. Headline corrections to the earlier partial doc

The earlier `baliphy-spr-slice-vs-our-mtm.md` self-corrected once but two of its
claims about **defaults** are still wrong. Pinned against the live source:

1. **The "75%/25% split between around-node resample and length slice" is NOT the
   default — the length-slice variant is OFF by default.** The split is gated by
   `SPR_slice_fraction`, whose default is **`-0.25`** (`sample-topology-SPR.cc:621,
   1757`). The gate is `uniform() < p` with `uniform()` ∈ [0,1) (`util/rng.cc:68`).
   With `p = -0.25` this is **always false**, so `sample_SPR(…, slice=true)` is
   **never** reached unless the user explicitly sets a positive `SPR_slice_fraction`.
   Default behaviour of `sample_SPR_flat_one` / `sample_SPR_nodes` is therefore
   **100% the `sample_tri_multi` around-node alignment resample, 0% the slide-node
   length slice.** (The "75%" reading came from misreading `-0.25` as `0.25` and
   the inequality direction.)

2. **`sum_out_A` (full local-alignment marginalisation) defaults OFF**, but via
   `spr_sum_out_A` default **`0.0`** (`sample-topology-SPR.cc:1469`), not via a
   hard-coded `false`. `sum_out_A = sum_out_A or (uniform() < 0.0)` ⇒ stays false.

3. **`cube_fraction` default `0.0`** (`sample-topology-SPR.cc:1283`) ⇒ the A5-2D
   "cube" DP is off by default; the around-node DP is the 3-way `sample_tri_multi`.

So out-of-the-box, every bali-phy SPR move is one of two proposers — the
**search-all-edges** variant (`sample_SPR_search_one`) or the **single-target**
variant (`sample_SPR`) — **both of which DP-resample the around-node alignment**
and neither of which slice-samples lengths. The slice machinery (§5) and
`sum_out_A` (§6) are documented because they are load-bearing *when enabled* and
because the earlier doc built its whole comparison on the slice variant.

---

## 1. Where the SPR proposer lives — call chain

Two distinct SPR proposers are registered, both default-on, with different
proposal logic. Registration is Haskell-side; the algorithm is C++.

### 1a. Move registration & weights (Haskell)

`haskell/Probability/Distribution/Tree/Moves.hs:6-9`:

```haskell
addSPRMoves rate tree = do
  addMove rate     $ sampleSPRAll   tree   -- → sample_SPR_all      → sample_SPR_search_one  (search-all-edges)
  addMove (rate/2) $ sampleSPRFlat  tree   -- → sample_SPR_flat     → sample_SPR_flat_one    (single-target)
  addMove (rate/2) $ sampleSPRNodes tree   -- → sample_SPR_nodes                             (single-target, path-chosen)
```

So **`sampleSPRAll` carries 2× the weight** of each single-target variant; the
search-all-edges proposer is the dominant SPR move. For **time-trees**
(`addTimeTreeMoves`, `Moves.hs:39`) **only `sampleSPRAll` is added** (weight
`rate*2`); the flat/nodes single-target variants are not used on time-trees.

The Haskell `sampleSPR*` thunks are `TransitionKernel`s wrapping foreign calls
(`haskell/MCMC/Moves/Tree.hs:25-32`) into the C++ builtins
`builtin_function_sampleSPR{All,Flat,Nodes}Raw` (`builtins/MCMC.cc:898,920,941`),
which immediately call the C++ entry points below. There is **no extra MH wrapper**
on the Haskell side — each C++ function performs its own accept/reject internally.

### 1b. C++ entry points (`mcmc/sample-topology-SPR.cc`)

| Haskell move | C++ driver | Per-move count | Branch selection | Core proposer |
|---|---|---|---|---|
| `sampleSPRAll`   | `sample_SPR_all` (`:1591`)   | `n_SPR_moves` (`:71`) | `choose_subtree_branch_uniform2` (`:580`) | **`sample_SPR_search_one`** (`:1455`) |
| `sampleSPRFlat`  | `sample_SPR_flat` (`:1733`)  | `n_SPR_moves`         | `choose_subtree_branch_uniform` (`:556`)  | `sample_SPR_flat_one` (`:612`) → **`sample_SPR`** (`:451`) |
| `sampleSPRNodes` | `sample_SPR_nodes` (`:1748`) | `n_SPR_moves`         | `choose_subtree_branch_nodes` (`:1684`, leaf-pair path walk) | **`sample_SPR`** (`:451`) |

`n_SPR_moves` (`:71-83`): `n = floor·poisson(0.5·sqrt(n_branches)) + 1` — i.e.
each invocation does ~`0.5·sqrt(B)` SPR attempts. Returns 0 on trees too small
(`< 4` branches, or `<= 4` for time-trees).

There is also a **`sample_SPR_search_all`** driver (`:1609`) — not in the default
move set above — that walks **every** directed branch and at each one does
`slice_sample_branch_length` → `sample_SPR_search_one` → (if unchanged)
`three_way_topology_sample` → `slice_sample_branch_length` (`:1614-1618`).
`sample_SPR_A_search_all` (`:1627`) is the same with `sum_out_A=true`. These are alternative top-level
schemes, available but not wired by `addSPRMoves`.

The two proposers (§3 search-all-edges, §4 single-target) are described next.

---

## 2. The algorithm — choosing the pruned subtree and the regraft target

### 2a. Which subtree to prune

- **Search-all-edges path** (`sampleSPRAll`): `choose_subtree_branch_uniform2`
  (`:580`) picks a **directed** branch `b1` uniformly, rejecting (i) leaf-target
  branches (no attachment node), (ii) on time-trees, branches pointing away from
  the root (can't prune the root), and (iii) branches whose only attachment points
  are leaves. The pruned subtree is the one **behind** `b1`; the attachment node is
  `target(b1)` (degree-3 internal node).
- **Single-target flat path** (`sampleSPRFlat`): `choose_subtree_branch_uniform`
  (`:556`) — same but without filter (iii).
- **Single-target nodes path** (`sampleSPRNodes`): `choose_subtree_branch_nodes`
  (`:1684`) — pick two random **leaves**, walk the path between them
  (`path_to`, `:1632`), pick a subtree hanging off an interior path node, and pick
  a *nearby* branch on the path as the target via a heavy-tailed `jump()` (`:1658`,
  reflected to stay on-path). This is the only proposer that biases the target
  toward the **current neighbourhood** of the pruned subtree along a leaf-leaf path.

### 2b. Which target edge to regraft on

This is the key structural difference between the two proposers.

**Single-target (`sample_SPR`):** picks **ONE** target edge `b2` up front via
`choose_SPR_target(T1, b1)` (`:185`):

```cpp
for(int b: T1.branches()) {
    if (b inside the pruned subtree) continue;             // skip
    double L = 1.0;
    if (b touches the subtree's attachment node) L = 0.5;  // down-weight the 2 neighbours
    branch_lengths.insert({b, L});
}
int b2 = choose(branch_lengths);                            // weighted-uniform pick
```

So the target is **chosen from a flat distribution over all non-subtree edges,
with the two edges adjacent to the cut site down-weighted to 0.5** (NOT
distance-weighted, NOT branch-length-weighted). `choose` (`probability/choose.H:113`)
samples proportional to the supplied weights. Exactly one target is realised;
`do_SPR` (`:415`) then performs the move on a copy `p[1]`.

**Search-all-edges (`sample_SPR_search_one`):** does **NOT** pick one target.
It enumerates the **entire SPR range** `spr_full_range(T, b_parent)` (`:307`) — all
edges in both child subtrees of the attachment node (for time-trees, only edges
whose older endpoint is older than the pruned node's age, `:332-338`) — scores
**every** candidate edge's likelihood (§3), and then **`choose_MH` selects one
edge** proportional to score × edge-length (§3, step 8). So this proposer evaluates
the likelihood at all reachable attachment points and Gibbs/MH-selects among them.

`do_SPR` split of the broken edge (`:444-447`): when the target edge of length
`L0` is broken by inserting the attachment node, the two new sub-branches get
lengths `L0·U` and `L0·(1−U)` with `U ~ Uniform(0,1)` — **uniform split of the
target edge, total preserved**.

---

## 3. The dominant proposer — `sample_SPR_search_one` (`sampleSPRAll`)

Full sequence (`sample-topology-SPR.cc:1455-1568`):

1. **Quit guards** (`:1459-1467`): attachment node must be degree-3; on time-trees
   the pruned subtree must not contain the root.
2. `sum_out_A = sum_out_A or (uniform() < spr_sum_out_A[=0.0])` (`:1469`) ⇒ **off**.
3. **Root at the attachment node** `subtree_edge.node2` (`:1473`). This node keeps
   its name as it moves; the likelihood is always peeled up to it.
4. **`get_spr_attachment_points`** (`:1476`, def `:807`): for the **current** edge
   the attachment fraction `U` is the **actual** current split
   (`L0a/(L0a+L0b)`, `:836`, or for time-trees `(T2−T1)/(T3−T1)`); for **every other**
   candidate edge `U ~ uniform()` (`:840-841`). These `U` are fixed **once, up
   front, blindly** — not optimised, not data-conditioned.
5. **`spr_info I`** (`:1479`, ctor `:758`): enumerates `attachment_branch_pairs`
   (the candidate edges, `[0]` = current) and `relative_proposal_probs_` = each
   candidate edge's **total length** (`:797`) (or for time-trees, its **time span**
   `T2−T1`, `:792`).
6. **Per-edge nodes** for the 3-way alignment (`:1482-1490`), randomised orientation.
7. **`SPR_search_attachment_points`** (`:1502`, def `:1141`): the heart of the
   move. It prunes the subtree once, then **incrementally walks the pruned subtree
   from edge to edge** (`move_pruned_subtree`, `:998/1039`, called `:1237`), and at
   each candidate edge calls **`set_attachment_probability`** (`:1239`, def `:1097`):
   - **Default (`sum_out_A=false`):** `Pr[edge] = p2.heated_likelihood()` (`:1126`)
     — the substitution likelihood with the **homology extended/preserved** from
     the current attachment (`preserve_homology = not sum_out_A = true`,
     `regraft_subtree_and_set_3way_alignments(…, not sum_out_A)`, `:1108`). I.e.
     the pruned subtree's pairwise alignment is **carried along, not re-DP'd**,
     at the scoring stage. The alignment is held fixed; only the **likelihood** of
     attaching there is scored, exploiting incremental peeling
     (`cache`, `transition_P`, `:1177-1178, 1223`).
   - **`sum_out_A=true`:** `Pr[edge] = heated_probability / A_sampling_pr` where
     `A_sampling_pr = pr_sum_out_A_tri(...)` (`:1117-1119`, §6).
8. **`PrL[i] = Pr[i] · relative_proposal_probs[i]`** (`:1520-1522`): scale each
   edge's score by its **length** (or time-span). This is the proposal-density
   correction derived in the file's long comment (`:1402-1438`): proposing edge `x`
   has density `∝ L[x]`, so to make the **accept** probability `∝ π(x)`, you select
   `∝ π(x)·L[x]`. The lengths cancel in the final MH ratio.
9. **`C = choose_MH(0, PrL)`** (`:1528`): MH-select an attachment edge.
   `choose_MH` (`choose.H:135`) is the Metropolised independence/Gibbs hybrid:
   it never returns the current state with prob 1 unless it is the max, giving the
   move its "jump away" character. `C=0` ⇒ stayed at current edge.
10. **Realise the chosen tree** on `p[1]` (`:1541-1542`): `spr_to_index` does the
    actual prune+regraft, `set_lengths_at_location` sets the two new branch lengths
    from the pre-chosen `U` (§5b).
11. **Accept/reject with a fresh around-node DP** (`:1567`):
    `SPR_accept_or_reject_proposed_tree` (`:1263`) — see §4 — runs the 3-way
    `sample_tri_multi` DP on `{old, new}` and the reverse-proposal scan, then
    `choose_MH` over `{stay, new-tree+new-align}`. **This is where the alignment is
    actually resampled and where the topology accept is finally taken.**

So `sampleSPRAll` is a **two-stage** move: (i) likelihood-scored, length-weighted
**Gibbs selection of one attachment edge** (alignment fixed, fast incremental
peeling), then (ii) an **around-node alignment-resampling MH accept** of that
proposed tree. It evaluates the data likelihood at **every** candidate edge before
committing.

---

## 4. The single-target proposer — `sample_SPR` (`sampleSPRFlat`/`Nodes`)

`sample_SPR(P, b1, b2, slice=false)` (`:451`):

1. Root at `n1 = target(b1)` (`:465`); cache likelihood branches; make two copies
   `p[0]` (old T1), `p[1]` (new T2).
2. `do_SPR(p[1], b1, b2, nodes[0])` (`:478`): perform the prune+regraft onto the
   **single** chosen `b2`, **fusing** the pruned edge's pairwise alignment (no DP),
   uniform `U`-split of the broken edge (`:444-447`).
3. Generate randomised node orders for the 3-way DP at the attachment node on each
   of `p[0]`, `p[1]` (`:476, 484`).
4. **Default branch (`slice=false`, i.e. always by default):** `sample_tri_multi`
   (`:519`) — the around-node 3-way alignment DP — selects among
   **`{C=-1 stay, C=0 old-tree+new-align, C=1 new-tree+new-align}`** with
   `rho = {1,1}`. `if (C != -1) P = p[C]` (`:542`). **This is a joint
   (topology ∈ {old,new}, local-alignment) MH proposal**: the new topology arrives
   with a freshly DP-sampled around-node alignment, and `C=0` lets it resample the
   alignment on the *old* topology too.
5. **Slice branch (`slice=true`, OFF by default, §0):** quits at `:502-505` into
   `topology_sample_SPR_slice_slide_node(p, b1)` (§5) — the slide-node length slice
   over `{old, new}` topology with **alignment fixed**. Returns the chosen topology;
   no `sample_tri_multi`.

### 4a. `SPR_accept_or_reject_proposed_tree` (used by the search-all path, `:1263`)

This is the accept stage shared by `sample_SPR_search_one`. It:
- builds the 3-way DP (`sample_tri_multi_calculation`, or `sample_cube_multi_calculation`
  if `do_cube`, default off, `:1283-1291`), `run_dp()` (`:1296`);
- computes the **reverse** proposal probabilities by re-scanning attachment points
  on `p[1]` (`SPR_search_attachment_points(p[1], …)`, `:1304`) — needed because the
  forward and reverse attachment-selection densities differ;
- sets `rho[0] = L[0]·choose_MH_P(0,C,PrL)` (fwd) and
  `rho[1] = L[C]·choose_MH_P(C,0,PrL2)` (rev) (`:1318-1321`);
- `C2 = tri->choose()` (`:1324`) — the final `choose_MH` over `{0,1}` weighted by
  (DP alignment-marginal × `rho`). `C2=1` ⇒ topology change accepted.

So the single-target accept and the search-all accept share the **same around-node
DP `choose`**; the difference is only in how the candidate edge was selected
(one weighted-uniform draw vs likelihood-scored Gibbs over all edges).

---

## 5. The slice machinery (`slide_node_slice_function`) — OFF by default

This is the variant the earlier doc described as bali-phy's "move". It is reached
**only** if `SPR_slice_fraction > 0` (§0) and `not variable_alignment()` (i.e.
fixed-alignment runs). Documented here because it is the relevant contrast for our
length proposal and because it *is* the proposer in fixed-alignment / `--fix=alignment`
settings.

### 5a. `topology_sample_SPR_slice_slide_node` (`sample-topology-SPR.cc:161`)

```cpp
slide_node_slice_function logp1(p[0],b);   // old topology
slide_node_slice_function logp2(p[1],b);   // new topology
vector<slice_function*> logp = {&logp1,&logp2};
double w = p[0].branch_mean();             // slice width
vector<double> X0(2);
X0[0] = logp1.current_value();             // old: current node position
X0[1] = uniform()*(*logp2.upper_bound);    // new: random start in [0, x0+y0]
auto choice = slice_sample_multi(X0, logp, w, -1);   // returns (topology, position)
return choice.first;                       // which topology won
```

`branch_mean()` (`models/parameters.cc:796`) = `1/n_branches` — a small fixed slice
step `w`. `slice_sample_multi` (§5c) slice-samples **jointly over the discrete
topology choice `{old=0, new=1}` and the continuous node position**, landing on a
`(topology, position)` pair `∝` the conditional density. **The landing IS the
accept/reject** — postponed until after several length evaluations.

### 5b. `slide_node_slice_function` — the slice variable and its bounds (`slice-sampling.cc:217-260`)

This is **exactly** the "slide the connecting node, total held fixed" move:

```cpp
slide_node_slice_function(Parameters& P, int b0) {
    vector<int> b = P.t().branches_after(b0);   // the 2 child branches of the connector
    b1 = b[0]; b2 = b[1];
    x0 = branch_length(b1); y0 = branch_length(b2);
    set_lower_bound(0); set_upper_bound(x0 + y0);     // BOUNDS: [0, x0+y0]
}
void set_value(double x) {                            // the slice variable x = length of b1
    assert(0 <= x and x <= (x0+y0));
    setlength(b1, x);
    setlength(b2, y0 + (x0 - x));                     // b2 = total - x  (total x0+y0 PRESERVED)
}
```

- **Slice variable:** `x` = the length of the first child branch `b1` of the
  connecting node.
- **Bounds:** `[0, x0+y0]` — the connecting node slides anywhere between its two
  neighbours, **with the sum `x+y` held exactly at `x0+y0`**.
- It is a `context_slice_function`, so each evaluation re-scores
  `C.heated_probability_ratios(C0)` (`slice-sampling.cc:55-79`) — the **full model
  probability ratio** at the new lengths, **with the alignment FIXED, NO DP**. The
  re-score includes likelihood + priors (it is a heated *probability*, not just
  likelihood). If the move would change the number of variables it throws
  `variables_changed_exception` and the slice is abandoned (`:70-73`).

`set_lengths_at_location` (`sample-topology-SPR.cc:658`) is the **non-slice** sibling
used by the search/realise paths to place the node from a precomputed fraction `U`:
- **branch-length trees:** `L1 = L·U`, `L2 = L−L1`, `L = len(b1)+len(b2)` — uniform
  split, total preserved (`:696-704`).
- **time-trees:** `T2 = T1 + U·(T3−T1)`, `T1 = max(parent-min-age, edge-younger-age)`,
  `T3 = edge-older-age` (`:678-692`) — node placed at age fraction `U` in the valid
  age window. This is the time-tree analogue of our age window.

### 5c. The slice sampler core (`slice-sampling.cc`)

- `slice_sample_multi(X0, g, w, m)` (`:898`): draw slice level
  `logy = g[0]() − Exp(1)` (`:909`); find the interval in `g[0]` by stepping-out
  (`find_slice_boundaries_stepping_out`, `:405`) and in the other `g[i]` by an
  up-hill search (`find_slice_boundaries_search`, `:748`); then
  `search_multi_intervals` (`:840`) picks an alternative `∝` interval width
  (`choose(slice_sizes)`, `:859`), samples a point, shrinks on rejection, and
  returns the first `(C, x1)` with `g[C](x1) ≥ logy`. Single-variable `slice_sample`
  (`:680-720`) uses the doubling procedure with the `can_propose_same_interval`
  reversibility check (`:606`). The whole thing is **slice sampling conditioned on
  the data** (the re-scored `g` is the heated posterior), the defining contrast
  with our blind length draw.

---

## 6. Full-alignment marginalisation — `sum_out_A` (OFF by default)

Enabled by `spr_sum_out_A > 0` or by the `sampleSPRAll`-with-A driver
`sample_SPR_A_search_all` (`:1627`), neither default. When on
(`set_attachment_probability` `:1117-1119`, `SPR_search_attachment_points`
`:1160-1169`):

```cpp
auto A_sampling_pr = pr_sum_out_A_tri(p2, a23_constraint, nodes_);   // sum over alignments
Pr[edge] = log_double_t(p2.heated_probability()) / *A_sampling_pr;
```

`pr_sum_out_A_tri` (`sample-tri.cc:324`) runs the 3-way DP
(`tri_sample_alignment_base`, `:60`) and returns the **sampling probability of the
re-sampled alignment** (`sampling_pr / A3::correction`, `:341-342`). Dividing
`heated_probability` by it yields an **alignment-marginalised** attachment score —
a Rao-Blackwellised version of the per-edge weight. With `sum_out_A`, the homology
is **dropped** (not extended) where the path has a gap (`preserve_homology = not
sum_out_A`, see the design note at `:879-886`). The default (`false`) instead
**extends/preserves** homology with the original attachment and scores only the
substitution likelihood.

---

## 7. The around-node alignment DP — `sample_tri_multi` (`sample-tri.cc`)

**Correction (verified against source): this is NOT an unconstrained O(L³) 3-way DP.**
It is a `DPmatrixConstrained` (`sample-tri.cc:36,112`) in which the pairwise alignment
between two of the three neighbours — the node2↔node3 alignment `a23`
(`A23_constraint`, `:206–217` = `P.get_pairwise_alignment(b4)`) — is **held fixed**;
only the central node's alignment to the {2,3} group is resampled, subject to that
pinned projection (the comment at `:202–203` makes the projection explicit). So it is
effectively a **2-D constrained DP**, structurally comparable to EvolMoves'
`SplitAndAlign` (which likewise pins some pairwise projections) — not a full
three-sequence O(L³) DP. Read the "3-way" phrasing elsewhere in this doc with this
constraint in mind.

What gets resampled and summed at the accept stage (§4):

- **`sample_tri_multi_calculation`** builds, for each parameter copy `p[i]`, a
  **3-way pair-HMM** at the attachment node: glue the three branch HMMs
  `m1 ⊕ m2 ⊕ m3` incident to the central node `nodes[0]`
  (`tri_sample_alignment_base`, `:79-87`), with `hidden_bits.set(3)` marking the
  **central node as summed-out** (`:87`). The DP therefore **sums over (a) the
  central internal node's character states (Felsenstein, via the emission
  `get_column_likelihoods`, `:97`) AND (b) the alignment columns of node0 to its
  three neighbours** — i.e. the joint pendant-branch alignment marginal — in one
  matrix.
- `run_dp()` (`:350`) computes `Pr[i] = heated_probability(i) ·
  ∏ A3::correction / sampling_pr` (`:394-402`) — the alignment-marginal score for
  configuration `i`. `set_proposal_probabilities` multiplies in the `rho` proposal
  densities (`:410`), and `choose(correct)` does the final `choose_MH(0, Pr)`
  (`:422-430`).
- **Locality:** the DP touches **only the three pairwise alignments incident to the
  one attachment node** (and, for `do_cube`, a 5-way A5-2D over two adjacent nodes,
  default off). It does **not** re-DP the whole MSA; the rest of the tree's
  alignment is held fixed and its likelihood reused via caching.
- **Default DP shape is FULL** (no band) unless `simple_bandwidth` is set
  (`:1288-1289`, mirrored in `sample-tri.cc:555`, `sample-alignment.cc:170`).

So the "alignment handling around the move" is a **local around-node 3-way DP that
marginalises the connecting node's states and its three incident pairwise
alignments** — re-derived independently for the old and new topology — not a global
realignment and not a fixed carry-over (except at the fast per-edge *scoring* stage
of the search variant, §3 step 7, which preserves homology and is corrected by the
reverse-proposal scan §4a).

---

## 8. Summary of what bali-phy's SPR actually does (default config)

| Aspect | `sampleSPRAll` (search-all, weight `rate`/`2·rate` on time-trees) | `sampleSPRFlat`/`Nodes` (single-target, weight `rate/2` each) |
|---|---|---|
| Target edge | **all reachable edges scored**, one selected `∝ likelihood · length` via `choose_MH` | **one** edge, weighted-uniform (neighbours ×0.5) via `choose` |
| Per-edge scoring | likelihood, **alignment carried (homology preserved)**, incremental peeling | n/a (single edge) |
| Broken-edge split | precomputed `U` (current=actual, others `~Uniform`) | `U ~ Uniform(0,1)`, total preserved |
| Length proposal | **node-position fraction `U` fixed up front** (NOT slice-sampled by default); total preserved | uniform split, total preserved |
| Alignment at accept | **around-node 3-way DP** (sums node states + 3 incident pairwise alignments), `{stay, old+newA, new+newA}` | same 3-way DP, same 3 choices |
| Full-A marginalisation | off (`spr_sum_out_A=0`) | off |
| Length slice | n/a | off (`SPR_slice_fraction=-0.25`) |

**The branch length is never drawn from a fixed prior distribution.** In the
default proposers the node position is a fixed `Uniform`/actual fraction with the
**two-branch total held constant**, and the *acceptance* is taken over an
around-node **alignment-marginalising DP**. In the (off-by-default) slice variant
the node position is **slice-sampled conditioned on the data** with the total
**bounded `[0, x0+y0]`** and the alignment **fixed**. Either way bali-phy
**preserves the total of the two sub-branches** of the connecting node — it slides
the node, it does not draw an unbounded pendant length.

---

## 9. Implications for EvolMoves

Our reattachment move (`reattachMTM`, `ts/mcmc-runner.ts:1437`; spec
`\secref{prunegraftalign}`) and its `undatedWrapper` (`:1560-1571`) propose:

```ts
const l_lm = rng() * lTarget;                  // offset ℓ_lm ~ Uniform(0, ℓ_ln)
const l_mx = pend === 'inherited' ? lPend : drawMx();   // pendant ℓ_mx ~ Exp(rate)  [drawMx, :1475]
```

with `drawMx = expProposalSample(rng, pend.rate)` and `logQ = expProposalLogDensity`
(`:1475-1476`; helpers `:1387-1388`) — an **Exponential pendant draw**
(rate = 1/mean-branch-length), **blind**, **before** the realign DP
(`pruneGraftAlignForward`), the alignment **marginalised by a DP per candidate** and
the candidate selected `∝` that alignment-marginal (Liu–Liang–Wong over `K` tries,
`K = max(1, floor(opts.K))` at `:1461`, fed from `config.pendantTries` default 4,
`:1969`).

Concrete differences, in the two axes that matter:

1. **Length proposal: blind-Exponential pendant vs data-conditioned bounded slide.**
   - *Ours:* the pendant `ℓ_mx` is drawn from a **fixed Exp(1/mean)** independent of
     the data and of where we are attaching; the offset `ℓ_lm` is `Uniform(0, ℓ_ln)`
     on the **target** edge. The two lengths are **free** — we do not hold any
     two-branch total fixed; `ℓ_mx` is an unbounded new pendant length, and the K
     tries are K independent *blind* `(ℓ_lm, ℓ_mx)` draws.
   - *Bali-phy:* the node position is the **fraction `U` of a fixed two-branch
     total** (`x+y = x0+y0`, bounded `[0, x0+y0]`), and in the slice variant `U` is
     **slice-sampled against the heated posterior** (many length evaluations,
     each a cheap fixed-alignment re-score, landing `∝` the conditional density).
     Even the *default* (non-slice) proposers never invent an unbounded pendant —
     they slide within `[0, x0+y0]`. There is **no Exponential pendant draw anywhere**.
   - **Upshot:** when the favoured attachment needs a length far from `Exp(1/mean)`,
     our blind draw lands there only by luck (and the K tries are all equally blind),
     whereas bali-phy's slide is *confined to the relevant interval* and (slice
     variant) *pulled toward the data optimum*. This is the #103 "blind length is the
     bottleneck" finding restated against the source: bali-phy's length is **bounded
     + (optionally) data-conditioned**; ours is **unbounded + prior-blind**.

2. **Alignment: per-candidate full realign DP (ours) vs around-node 3-way DP +
   fixed-alignment edge scoring (bali-phy).**
   - *Ours:* a **full realignment DP** (`pruneGraftAlignForward`) per candidate
     `(ℓ_lm, ℓ_mx)`, giving the exact alignment-marginal `T_marg`. Cost `K × DP`.
   - *Bali-phy (search variant):* scores **all** candidate edges with the **alignment
     carried (homology preserved), no DP** (fast incremental peeling), selects one
     `∝ likelihood·length`, and only **then** runs **one** local around-node 3-way DP
     to resample the alignment and take the accept. Cost ≈ `(scan: cheap peels) + 1
     local DP`. So bali-phy gets to *look at the likelihood of every attachment point*
     for the price of peeling, and pays for exactly one alignment DP — whereas we pay
     a full DP per try and look at far fewer placements.

If we want to match bali-phy's topology acceptance (it accepts ~20–30% where ours
froze at ~0% on BB12029, full envelope — see `baliphy-topology-mixing.md`), the two
levers the source points at are: **(a) make the length proposal data-aware and
total-preserving** — port the `slide_node` slice (`slide_node_slice_function`,
bounded `[0, x0+y0]`, re-scored against the posterior) instead of the blind
`Exp`/`Uniform` draws; and **(b) reorganise the search** so the per-candidate cost is
a cheap likelihood-peel-and-carry score (homology-preserving) with a **single**
around-node alignment DP at the accept, rather than a full realign DP per try.
Both are documented above with the exact functions to mirror
(`slide_node_slice_function`, `set_lengths_at_location`, `SPR_search_attachment_points`,
`sample_tri_multi`). Any port must, per project rule, be specified in `main.tex`
first and `\cite` Redelings/BAli-Phy.

### Note on default vs slice — implication for benchmarking

Because the slice variant is **off by default**, a stock `bali-phy` run is using
the **search-all-edges + around-node DP** proposer (§3), **not** the length slice.
The earlier doc's BB12029 comparison ("bali-phy SPR-slice accepts 22–30%") was
attributing the acceptance to the wrong variant — the bar it measured was the
default `SPR (all)` proposer. The length slide is what you get under
`--fix=alignment` or an explicit `SPR_slice_fraction`. When reproducing the bar,
record which `SPR (...)` sub-move the acceptance is coming from (`SPR (all)`,
`SPR (flat)`, `SPR (path)`, `SPR (flat/slice)`, `SPR (path/slice)`, `SPR (all-sum)`
— the `SPR_inc` tags at `:1578/1580` (search-all), `:629/633` (flat),
`:1768/1772` (nodes/path)).
