# F2.5b — Dirichlet-process column clustering (cap-2 TKF-DP) for coevolution

**Status.** Updated 2026-06-11 to match the LaTeX spec landed in commit
`7a02168` (Appendix B of `doc/tex/main.tex`, `\secref{tkfdp}`).
Prerequisite F5.10 v2 landed in commit `de634b1`.

**The math is in the LaTeX.**  `\secref{tkfdp}` and its subsections
(`\secref{tkfdp-setup}`, `\secref{tkfdp-crp-prior}`,
`\secref{tkfdp-pair-ctmc}`, `\secref{tkfdp-joint-target}`,
`\secref{tkfdp-reassign}`, `\secref{tkfdp-other-moves}`,
`\secref{tkfdp-reduction}`, `\secref{tkfdp-tempering}`) are the
definitive algorithmic specification.  This plan is the engineering
guide for porting the spec into TypeScript on top of the existing F5.5
plugin architecture + F5.10 content cache.  Where this document and
the LaTeX disagree, the LaTeX is right.

**What we implement.**  The 2-component approximation of the TKF-DP of
Large & Holmes (2026) under three simplifications (see Appendix B
preamble): site-class DP truncated to a finite mixture of $N$ classes
inherited from the host $+\Gamma$ / CAT plugin; Potts-atom DP truncated
to $K_H = 1$ (single shared $k \times k$ symmetric Potts matrix
$\mathbf{H}$); key-class DP approximated by restricting MCMC
exploration to partitions whose blocks all have size 1 or 2.

**Sampled parameters introduced beyond the existing TKF92 + F2.x
substitution stack** (per `\secref{tkfdp}` §B.1.3): the single shared
Potts matrix $\mathbf{H} \in \mathbb{R}^{k \times k}$ (symmetric:
$k(k+1)/2$ entries, $10$ for DNA / $210$ for protein, i.i.d. Gaussian
prior $\mathcal{N}(0, \sigma_H^2)$) and the key-class DP concentration
$\alpha_z$ (Gamma hyperprior, optional; else fixed at 1).  **No
coupling-strength scalar** — earlier drafts of this plan invented one;
the LaTeX (matching the paper) carries the magnitude in the Potts
entries directly.

**A trained default `H` (and 8 site-class profiles) is already bundled.**
The K_c=8, K_H=1 MAP estimate from the sibling tkf-dp project is checked in
at `ts/io/potts-model.ts` (`getDefaultPottsModel()`) — the single shared
20×20 `H` plus the eight per-class equilibria, remapped to EvolMoves's PAML
AA order.  Use it to seed this `H` slot instead of a zero/random init when
this section is implemented; see `doc/potts-default-Kc8-KH1.md` for the
provenance and the per-slot integration checklist.

---
---

## 0. Scope refresh (2026-06-24)

This section supersedes the framing of the original §9 "weeks 1–8" list (which
predates the now-landed prerequisites and the Tier-1/Tier-2 split). The detailed
engineering in §§1–8 below is still current; read this section first for *where
we stand* and *what order to build in*.

**Notation (aligned with tkf-dp, 2026-06-24).** Three easily-confused symbols:

- **$K_c$** = the **number of site classes** (= tkf-dp's $K_c$). The LaTeX spec
  writes this $\nclasses$ and older parts of this plan write $N$; **all three
  are the same count**. **$K_c = 2$ for v1.** Wherever §§1–10 below say "$N$
  site classes" or "$N^2$ class-pairs", read $K_c$ / $K_c^2$. (Distinct from the
  tree-node count $N_{\mathrm{nodes}}$ and the column count $N_{\mathrm{cols}}$,
  which keep their own names.)
- **$K_H$** = the **number of distinct Potts atoms** (the Potts-atom-DP
  truncation). **$K_H = 1$ for v1** — a single Potts matrix $\mathbf H$ shared
  across all class-pairs (one of the three cap-2 approximations). A structural
  count.
- **$\sigma_H$** = the standard deviation of the i.i.d. Gaussian *prior* on the
  $k(k{+}1)/2$ entries of that single $\mathbf H$ ($H_{ab}\sim\mathcal N(0,
  \sigma_H^2)$). A prior-width **hyperparameter**, fixed at $\sigma_H = 1$ for
  v1 — **not** a count, **not** $K_H$.

### 0.1 Status: greenfield, fully unblocked

No TKF-DP code exists yet (only the bundled default Potts matrix,
`ts/io/potts-model.ts`). Everything this plan once listed as a prerequisite has
landed:

- **F5.5 framework Extensions A–G** — incl. A (named tempering axes /
  `getTempAxis`), B (`logProbDecomposed`), C (`likelihoodFactorOverrides`),
  D (`StringMap` codec). The §5.5 "three prerequisites" are DONE.
- **R7** (`onHistoryProposed` Stage-2: adopt the extra-patch on accept — the §4
  bookkeeping seam) and **R8** (the term-supplied `proposeEnvCoords` /
  envelope-pin hook — the R-1 pinned-realignment prerequisite).
- **F5.10 content cache** (the paired-likelihood amortisation of §3.3/§5.2).
- The **C-mixture (`cMixtureBlockGibbsPrior`) and MixFrag samplers** are direct
  pattern exemplars: slot/fold, `likelihoodFactorOverrides`, term+operators, the
  DB-vs-reference and SBC harnesses, and the **mixture label-switching lesson**
  (a per-cluster/per-fragtype statistic is not a valid DB/SBC statistic; use a
  label-invariant canonicalisation) all transfer to the partition.

### 0.2 Two tiers

| | What | Spec status |
|---|---|---|
| **Tier 1 — column-preserving** | fixed-alignment runs + Regime-2 (pinned realignment that churns only singletons) + edge add/remove + `reassignColumns` + Potts/`α_z` sampling | **fully specced** (`\secref{tkfdp}`); a complete, shippable model |
| **Tier 2 — column-changing** | topology/realignment that invalidates couplings, via the `region-unpair → realign → repair` composite (§4bis) | **needs a LaTeX amendment** (propose-first); the design is now *resolved* (§4bis), not just sketched |

Tier 1 is a complete deliverable: a working coevolution sampler at fixed
alignment, validated against `~/tkf-dp`. Tier 2 unlocks joint alignment+partition
sampling and is the novel/risky part.

### 0.3 Increment plan (project style — each DB/SBC-gated)

**Tier 1 (column-preserving, fully exact):**

- **DP-0 — paired Felsenstein** (`felsenstein-paired.ts`): the k²-alphabet
  column-pair CLV DP, `Q_pair` as a block over `(n₁,n₂)`. *Gate:* factorable-null
  reduction — `H=0 ⇒ p_pair = p_single + p_single` to f64.
- **DP-1 — marginal likelihoods + cache**: `p_smarg`/`p_pmarg` + `columnPairDataHash`
  + the F5.10 paired key `(pairHash,n₁,n₂,H_hash,tree_hash)`. *Gate:* marginal ==
  direct sum; cache-hit benchmark.
- **DP-2 — CRP-cap2 prior + state + override**: `cap2-crp.ts` (Ewens density +
  normaliser) + the `mix.*`-style slots (`column.partition` StringMap,
  `cluster.pottsMatrix`, `cluster.alphaZ`) + the term skeleton + the
  `substitution-felsenstein` Extension-C override (cluster-aware sum). *Gate:*
  prior normaliser (`_stat_`); all-singletons ≡ today's per-column sum.
- **DP-3 — reassignment Gibbs sweep + bookkeeping**: `cluster.reassignColumns`
  (`\algoref{tkfdp-reassign}`, marginal form; accepted via `Operator.kind:'gibbs'`,
  the landed Extension E — no runner change) + the R7 `onHistoryProposed`
  bookkeeping (preserved/new/destroyed). *Gate:* **Gibbs-invariance vs the exact
  enumerable partition posterior (≤6 columns)** — the gold DB check.
- **DP-4 — Potts + α_z sampling**: `cluster.pottsSlide` (per-entry symmetric MH,
  full pair-cache eviction) seeded from `getDefaultPottsModel()`, `N(0,σ_H²)`
  prior; optional `cluster.alphaZSlice`. *Gate:* 3-pair recovery + **SBC**
  (partition + a subset of H entries; **label-invariant** statistic).
- **DP-5 — fixed-alignment end-to-end + `~/tkf-dp` validation**: term + CLI flag,
  small protein/RNA fixture; compare pairing recovery + H entries.

**Tier 2 (column-changing — gated on a LaTeX amendment):**

- **DP-6a — region-unpair + realign + CRP-prior-draw repair** (the exact
  baseline; §4bis). *Gate:* joint-sampling DB (the prior-draw repair *proves* the
  decomposition).
- **DP-6b — annealed (tempered-transitions) repair** (the planned efficiency
  engine; §4bis / ais R-4). *Gate:* acceptance-lift measurement vs DP-6a.
- **DP-7 (optional) — `T_coup` replica ladder** (§5.4, via the landed named-axes
  registry) + WASM paired-Felsenstein port.

### 0.4 Where the risk is

1. **DP-0 cost** — paired Felsenstein is ~200× a singleton at protein scale; the
   F5.10 cache hit-rate is the #1 performance risk. De-risked early (DP-1 gate).
2. **DP-3 DB gate** — the sweep being the exact conditional is the load-bearing
   correctness check; enumerable on ≤6 columns.
3. **DP-6 (Tier 2)** — the only spec-gated item (LaTeX amendment) and the only
   genuinely novel sampler design. Now *resolved* on paper (§4bis) but unbuilt.

Starting recommendation: **build Tier 1 to DP-5 first** (a complete validated
fixed-alignment model), then decide on Tier 2. Tier 1 is unaffected by every open
Tier-2 question.

---
---

## 1. Generative model

Specified in `\secref{tkfdp}` (Appendix B), \secref{tkfdp-setup} through \secref{tkfdp-joint-target}.  Key points the TS implementation must respect:

1.  **Pair CTMC sign convention is energy-style.**  The Boltzmann modulation in \eqref{tkfdp-qpair-site-a}-\eqref{tkfdp-qpair-site-b} is `exp(-(1/2) (H[a',b] - H[a,b]))`.  A low (negative) `H[a, b]` _favours_ residue pair `(a, b)`; a high (positive) `H[a, b]` _disfavours_ it.  The stationary `pi_ab^(n1, n2) ∝ pi_a^(n1) pi_b^(n2) exp(-H[a, b])` (\eqref{tkfdp-pair-stationary}).

2.  **Pair CTMC blocky over `(n_1, n_2)`.**  The union pair-CTMC over all class-pairs has `N^2` blocks of size `k^2 x k^2`.  In practice each per-class-pair likelihood `P_pair^(n_1, n_2)(c_i, c_j)` is computed on its own `k^2 x k^2` block.  Per-class-pair Felsenstein cost is `O(N_nodes * k^4)`; at protein scale that is `~200x` more than the two independent singletons it replaces.  The F5.10 paired-lookup cache key includes `(n_1, n_2)` so individual per-class-pair likelihoods are amortised across iterations where `(c_i, c_j, n_1, n_2, H, history)` are unchanged.  The marginal `p_pmarg(c_i, c_j) = Σ_{n_1, n_2} w_{n_1} w_{n_2} P_pair^(n_1, n_2)` is computed by summing the cached per-class-pair entries at lookup time.

3.  **`H` is shared across all class-pairs.**  One Potts matrix, used for every `(n_1, n_2)` block.  Symmetric: `H[a, b] = H[b, a]`.  Diagonal allowed.  i.i.d. Gaussian prior `N(0, sigma_H^2)` on the `k(k+1)/2` independent entries.

4.  **The CRP prior is the Ewens density (\eqref{tkfdp-crp-ewens}), unchanged on cap-2 partitions.**  We do _not_ truncate the prior — we restrict only the move kernel's support.  M-H acceptance ratios cancel the `Gamma(alpha_z + M)` term; only the `alpha_z^(S+P)` ratio appears, where `S` is the singleton count and `P` the pair count.

5.  **No coupling-strength scalar.**  Just `H` and `alpha_z`.

6.  **Class assignments are marginalised, not sampled.**  Per
    `\secref{tkfdp-setup}` and `\secref{tkfdp-pair-ctmc}`, the chain
    targets the class-marginal singleton- and pair-likelihoods
    `p_smarg(c)` (eq. tkfdp-psingle-marg) and `p_pmarg(c_i, c_j)`
    (eq. tkfdp-ppair-marg) — weighted sums over the inherited
    site-class mixture.  Per-column class `n_c` is NOT a sampled state
    variable.  This is the Rao-Blackwellised slice of the joint
    sampler: per-iter compute is unchanged (each candidate partner
    still requires `N^2` paired-Felsensteins to form the marginal
    sum), but the chain mixes on a smaller state space.  (The TKF-DP
    paper itself is inconsistent across sections about whether to
    marginalise — we have chosen explicitly to marginalise throughout
    here.)

---

## 2. State representation

Lives entirely in `ChainState.extra` via the F5.5 canonical-slot registry.

### 2.1 Content-addressed cluster ids

Cluster ids are derived from the column coord-hashes alone (class
assignments are marginalised away — §1.6).  For a column with
coord-hash `h_i`:

- **Singleton.**  cluster_id = `h_i`.
- **Pair {i, j}.**  cluster_id = `sorted(h_i, h_j).join(':')`.

This means: (a) cluster identity is stable across iterations naturally — a
pair that survives a move keeps the same id because both partner hashes
survive; (b) "is this column a singleton?" reduces to `partition[h_i] === h_i`;
(c) re-pairing after a partner dies is just `partition[h_i] = h_i` (no
renumbering pass); (d) per-pair traces compare directly across iterations
for diagnostics.

Coord-hash, NOT data-hash: two columns at different MSA positions can
coincidentally have the same residue pattern, but they're different
columns and must form different clusters.  The coord-hash (`Map<Node,
SeqPos>` keyed by canonical node ids) is unique per column within an MSA
by `BuildMSA`'s construction.

### 2.2 Slots

| Slot | Kind | Owner | Notes |
|---|---|---|---|
| `'column.partition'` | `StringMap` (Map<string, string>) | `columnCRPCap2Prior` | Maps `columnCoordsHash → cluster_id` per §2.1.  Singletons map to their own coord-hash; pair partners both map to the same `sorted(h₁, h₂).join(':')` string. |
| `'cluster.pottsMatrix'` | `RealArray` | `columnCRPCap2Prior` | Length `k(k+1)/2` (symmetric Potts $\mathbf{H}$) = 210 for protein, 10 for DNA.  Sampled by `cluster.pottsSlide` operator (per-entry MH).  Energy-style sign convention per `\secref{tkfdp-pair-ctmc}`: low entries favour the residue pair. |
| `'cluster.alphaZ'` | `RealArray` | `columnCRPCap2Prior` | Length 1.  Key-class DP concentration $\alpha_z$.  Slice-sampled on `log α_z` with optional Gamma(a, b) hyperprior; else fixed at 1.  (Named `alphaZ` not `alpha` to avoid confusion with the existing TKF92 $\alpha$ in the codebase.) |

The single-site class weights `{π_n}` are NOT owned by this term — they
belong to the F2.4/F2.5 host substitution-model plugin and are read from
`extra` as a pre-existing slot.  Same for the per-class single-site rate
matrices `Q_{single}^{(n)}`.

`StringMap` is a new `StateSlot` kind to add in `ts/priors.ts` (or encode
as a serialised JSON string in a `RealArray`-adjacent slot — decide during
implementation).  The codec round-trip test for snapshot/resume goes in
the same place as the existing F5.5 codec tests.

---

## 3. CRP-Gibbs reassignment operator

Term-provided operator (per F5.5 Stage 2B): `cluster.reassignColumns`,
default weight = 1.0 (high, since it's a Gibbs move = always accepted, and
each call sweeps multiple columns).

### 3.1 Sweep schedule

Each call to the operator does one sweep:

```
// Class-marginal form per `\algoref{tkfdp-reassign}`.
//
// p_smarg(c) and p_pmarg(c_i, c_j) are class-marginal singleton
// and pair likelihoods (see `\secref{tkfdp-pair-ctmc}`).  Each
// requires summing N (resp. N²) per-class-pair likelihoods.

function p_smarg(c, history):
  acc = -inf
  for n in 1..N:
    p_n = pairLikelihoodCache.singleton.get( (data_hash(c), tree_hash, n, Q_n_hash) )
    acc = logSumExp(acc, log(w_n) + p_n)
  return acc

function p_pmarg(c_i, c_j, history):
  acc = -inf
  for n_1 in 1..N, n_2 in 1..N:
    p = pairLikelihoodCache.pair.get( (pairData_hash(c_i, c_j), tree_hash, n_1, n_2, H_hash) )
    acc = logSumExp(acc, log(w_{n_1}) + log(w_{n_2}) + p)
  return acc

for h_i in coordHashes_to_reassign:
    candidates  =  open singletons in C_{-i}   // = {h_j : partition[h_j] === h_j}
    log_W_single =  log α_z  +  p_smarg(c_i, history)
    pair_options =  []
    for each h_j in candidates:
      log_B_j   =  p_smarg(c_j, history)
      log_W_pair_j =  p_pmarg(c_i, c_j, history) − log_B_j
      pair_options.push((h_j, log_W_pair_j))

    sample option proportional to exp({log_W_single} ∪ {log_W_pair_j})
    if sampled singleton:
        partition[h_i]  =  h_i
    else if sampled pair-with-h_j:
        partition[h_i]  =  partition[h_j]  =  sorted(h_i, h_j).join(':')
```

The sweep does `(|candidates| + 1) · N²` paired-Felsenstein and
`(|candidates| + 1) · N` singleton-Felsenstein evaluations per
reassigned column.  With `N = 4` site classes and 100 candidates,
that's `101 · 16 + 101 · 4 = 2020` Felsensteins per
column-reassignment — manageable with the F5.10 cache hitting at high
hit rate.

Cache key for pair lookups: `(pairData_hash(c_i, c_j), tree_hash, n_1,
n_2, H_hash)` — same as the joint form would have used.
**Marginalisation does NOT remove the per-class-pair distinction at
the cache layer**; we cache the underlying per-class-pair
pair-Felsensteins and accumulate them into the marginal sum at lookup
time.  This keeps cache amortisation across many sweeps high (each
miss is one pair-Felsenstein, not a sum of `N²`).

Because the coord-hash is canonicalised by `canonicalizeTree` +
`columnCoordsHash`, the cluster id is invariant under MSA-column
shuffling and observed-node relabelling, and stable across iterations
whenever both partner columns survive.

`columns_to_reassign` is the union of:
- **Newly created columns** since last sweep (identified per §4).
- The partners of any deleted columns (now singletons).
- A small random subsample of the rest (default: 1% per sweep, configurable),
  for mixing within the partition manifold even when the alignment is static.

### 3.2 Why this is Gibbs and not MH

The reassignment is the exact conditional posterior `P(c_i | C_{-i}, history,
params, data)`, so the acceptance ratio is 1 — there is no M-H test to run.
**This is already provided by F5.5 Extension E:** set the operator's
`kind: 'gibbs'` and the runner accepts the proposal deterministically (the
`logHR` field is ignored) and tallies it under its own per-move-type counter.
No runner change, no `'termGibbs'` variant, no `logHR = +∞` hack. (The "small
runner addition" / "decide before implementation" framing in earlier drafts of
this plan is stale — Extension E landed it.)

### 3.3 Likelihood evaluations via the F5.10 cache

Each `p_single(x_j)` and `p_pair(x_i, x_j)` lookup keys off:
- column content hash (resp. column-pair content hash for the joint version),
- tree hash (`treeHash` with bit-exact branches),
- params hash (sub-matrix hash).

Singleton lookups already use the existing `columnDataHash`.  Paired lookups
need a new `columnPairDataHash` (concatenate two column hashes in canonical
node order), implemented in `ts/cache/canonical-hash.ts`.  Reuse the same
F5.10 LRU; bump its default capacity (was 4) to `O(N_pairs + N_singletons)`.

This is what makes the sweep tractable.  Without cache the sweep does
`|new_cols| · |open_singletons|` paired Felsensteins per iter, ≈ `10 · 100 =
1000` per iter for a 200-column MSA at 95% conserved.  At protein-paired
Felsenstein cost `~k⁴ · N_nodes` per call, that's ~5 sec per iter without
caching, ~10 ms with (under typical conservation).

---

## 4. Identifying newly-created and destroyed columns

Massively simplified by the content-addressed cluster ids of §2.1.  No
parallel `coordsHash` index slot is needed — the partition map itself is
keyed by coord-hash, so set membership + partner lookup are O(log N)
straight from `partition`.

> **Scope (corrected 2026-06-23).** This section is column *identification*
> only.  For **column-preserving** contexts — fixed alignment, and Regime-2
> realignment (which churns only *singleton* columns) — identification + a
> `reassignColumns` sweep over the affected singletons is exact.  It is **not**
> a strict sampler for **column-changing** (pair-invalidating) moves:
> deterministically re-singletoning an orphaned *pair* partner and accepting
> the move with a post-hoc sweep is a non-involutive carry of $B$ that breaks
> detailed balance and biases the chain (a π-invariant sweep cannot repair an
> already-biased acceptance).  **That approach is dropped** — see §4bis and
> `ais-partition-reinstantiation.md` R.3.  Pair-invalidating moves
> re-instantiate $B$ via AIS instead; the identification logic below is still
> needed to detect the regime and to drive that re-instantiation.

### 4.1 Bookkeeping after an accepted move

Run in the `onHistoryProposed` hook that F5.5 already wires into the
runner.  Pseudocode:

```
canon       = canonicalizeTree(history.tree, root, history.nodeName?.nodeToName)
hashes_now  = new Set( msa_after.map(col => columnCoordsHash(col, canon)) )
partition   = extra.get('column.partition')   // Map<coordsHash, clusterId>

// (a) Drop entries for columns that no longer exist in the MSA.
// (b) If a surviving column's partner died, re-singleton it.
toReassign  = new Set<string>()
for h in [...partition.keys()]:
    if not hashes_now.has(h):
        partition.delete(h)                   // column gone, drop entry
        continue
    cluster_id = partition.get(h)
    if cluster_id !== h:
        partner_h = otherHashOf(cluster_id, h)
        if not partition.has(partner_h):
            partition.set(h, h)               // partner died → become singleton
            toReassign.add(h)                 // eligible for re-pairing

// (c) New columns appear as fresh singletons, flagged for reassignment.
for h in hashes_now:
    if not partition.has(h):
        partition.set(h, h)
        toReassign.add(h)

extra.set('column.partition', partition)
schedule cluster.reassignColumns sweep over `toReassign` ∪ (random subsample of rest)
```

Cost: O(N_cols) per move (one `columnCoordsHash` per current column + one
Map iteration).  The expensive Felsenstein evaluations only happen during
the sweep, gated by the F5.10 cache.

### 4.2 The "but my coordinate vector survived AND my data changed" edge case

A column's coordinate vector can survive a move (same set of present-leaves,
same SeqPos values) but its residue content can change if the move
re-routes which residues land at those positions.  In practice the only
EvolMoves move that does this is `displaceHistory` (a recovery harness, not
sampling).  Sampling moves preserve content-given-coords by construction.
Document this invariant; assert it in dev-mode; if it breaks, treat as a
content-changed column and reassign.

---

## 4bis. Column-changing moves: the joint decomposition is the exact path

Moves that change the column set so as to **invalidate a covariant pairing**
(topology / full realignment) **cannot** use the §4 deterministic-carry-then-
sweep route: re-singletoning an orphaned pair partner is a non-involutive
transform of $B$, so accepting the move on that carried $B$ breaks detailed
balance and biases the chain (a π-invariant post-hoc sweep cannot repair a
biased acceptance). **That approach is dropped** (2026-06-23; full argument in
`ais-partition-reinstantiation.md` R.3).

**The exact path is to sample $(A,B)$ jointly** (do *not* marginalise over
$B$), with $\ell(A,B)$ the cluster-aware Felsenstein sum. A pair-invalidating
operation is **one composite MH move** decomposed as:

> **region-unpair** (deterministic: remove *every* coupling edge whose columns
> lie in the perturbed region — for a topology move, the whole sequence — since
> you cannot predict which columns a stochastic realignment will keep) →
> **realign** ($A\to A'$ at fixed, reduced $B$) → **repair** (*propose* the
> region's couplings on the new columns and accept/reject the whole
> $(A,B)\to(A',B')$ with one Hastings ratio against $\pi(A,B)$).

This is exact — **no AIS, no $\hat Z$, no carried weight** — and the repair
proposal can be **a plain CRP-prior draw**: proposing the region's couplings
from the prior makes the prior factor cancel in the Hastings ratio, leaving the
*likelihood ratio* (× the alignment-proposal ratio). It is "unlikely to be
accepted if good couplings already existed" precisely because that likelihood
ratio penalises a prior draw that discards a well-supported pairing. It differs
from the dropped baseline (§4) by being a *correctly-accepted composite*, not a
deterministic fixup after an already-accepted mis-typed realign. (Resolved
2026-06-24, IHH; this is the construction the user's `~/tkf-dp` sampler uses.)
**The full, authoritative treatment is `ais-partition-reinstantiation.md`
R.3/R.5/R.9** — read it before implementing the column-changing tier.

Earlier drafts proposed a **pseudo-marginal AIS** scheme (marginalise $B$, carry
a stored $\hat Z$); **retired** (stickiness + stale-denominator). AIS/annealing
returns **only as the repair proposal**, in tempered-transitions form (single
accept, no stored weight) — still *efficiency, not correctness*, but **expected
to be load-bearing** for any coupling-active move (the prior-draw repair accepts
near-zero when a real coupling exists). Sequence: ship the prior-draw repair
first (it proves the decomposition's DB), then add the annealed repair and
measure the lift.

**What is exact, in order of when it lands:** fixed-alignment runs (alignment
moves off) and column-preserving moves (Regime-2 realignment churns only
singleton columns; edge add/remove and `reassignColumns` at fixed alignment) —
the weeks 1–6 below all run here. Then column-changing moves via the
decomposition. **Enable joint alignment+partition sampling once the
decomposition + R-1 land**; add efficiency accelerators only where
instrumentation shows lock-in.

The supporting machinery (full detail + open questions in that doc's Appendix
R, esp. R.9) is:

- **R-1 — new F5.5 extension (term-supplied envelope-coords proposer).** The
  "realign between pinned covariant columns" sub-move is **already a tested
  core primitive** (`AlignSubtree` + `MCMCConfig.proposeEnvCoords` +
  `LocalAlignmentEnvelope`), but the proposer is a *global* `MCMCConfig`
  option chosen uniformly — there is **no plugin hook** for a term to pin
  *its* covariant columns as anchors. Add one (next free letter is Extension
  H; the old RunnerObserver "H" was stripped, so H is free). Multi-anchor
  realignment: compose single-box moves first; a multi-box envelope later
  (`CoordEnvelope` is a per-row band, not multi-box — does not give it free).
- **R-2 — membership-preservation test.** Assert each pinned covariant
  column's `columnCoordsHash` is invariant across an anchor-confined
  realignment (the existing local envelope pins anchors for the realigned
  *nodeset*; a covariant column spans *all* nodes).
- **R-3 — the "unpair" move** (decomposition, correctness). A deliberate
  edge-removal MH/RJ move with its own correct acceptance (Gibbs
  `reassignColumns` won't drop a well-supported edge, so you need an explicit
  remover). **No stored $\hat Z$ and no `'aisPseudoMarginal'` variant** — those
  belonged to the retired pseudo-marginal scheme.
- **R-4 — annealed re-instantiation** (efficiency, optional). If repair mixes
  poorly, anneal $B'$ toward the conditional given $A'$ as a within-move
  **tempered-transitions** proposal (single accept, **no stored weight**),
  reusing `cap2-crp.ts`. Distinct from the §5.4 replica $T_{\coupterm}$ axis
  (a $B$-only anneal re-instantiates $B$ but does not break a joint
  edge↔alignment lock; the ladder does).
- **R-5 — RB caveat.** No per-group parameters to integrate here: $\mathbf H$
  is global+sampled, classes already marginalised. Hold $\mathbf H$ fixed
  during the sweep.

Adding the column-changing decomposition to the definitive spec needs a
**LaTeX amendment** (`\secref{tkfdp}` currently specs only the
column-preserving moves) — propose first, await approval, per the project rule.

---

## 5. Integration with existing code

### 5.1 New files

- `ts/cluster/cap2-crp.ts` — CRP-cap-2 prior + normaliser + sweep utilities.
- `ts/cluster/column-pairing.ts` — partition bookkeeping (preserved /
  newSet / destroyed identification).
- `ts/substmodels/column-crp.ts` — the `LogTargetTerm` (`columnCRPCap2Prior`)
  + the `cluster.reassignColumns` Gibbs operator + the `cluster.pottsSlide`
  per-entry MH operator + the optional `cluster.alphaZSlice` operator.
- `ts/felsenstein-paired.ts` — paired-column Felsenstein DP on the
  joint-alphabet CLV (TS, with WASM dispatch as a follow-on).

### 5.2 Modified files

- `ts/mcmc.ts:makeTKFLogLikelihood` — when the term is active, route the
  Felsenstein column-sum through `clusterAwareSubstitutionLogL(h, partition,
  params)` instead of the current per-column sum.  The function is added in
  `ts/felsenstein-cluster.ts`; the routing is a single `if` branch keyed on
  whether the term's `'column.partition'` slot is set.
- `ts/cache/canonical-hash.ts` — add `columnPairDataHash`.
- `ts/priors.ts` — extend `slotKinds` with `'StringMap'` (`Map<string,
  string>`) for the content-addressed cluster-id partition (§2.1).
- `ts/mcmc-runner.ts` — **no change needed.** The Gibbs sweep uses the landed
  F5.5 Extension E (`Operator.kind: 'gibbs'`, deterministic accept); the
  `'termGibbs'` variant proposed in earlier drafts is unnecessary.

### 5.3 Removed files

None.  The term is purely additive; with the term unregistered the chain
behaves exactly as today.

### 5.4 Coupling-temperature ladder wiring

The third tempering axis $T_{\coupterm}$ of `\secref{tkfdp-tempering}`
needs concrete plumbing through the existing replica-exchange
machinery.  Existing infrastructure (ts/replica-mcmc.ts) already
threads two per-chain temperatures (`temperatureSub`,
`temperatureIndel`); adding the third axis follows the same pattern.

**New configuration surface.**
- `TKF92Params.temperatureCoup?: Real` — per-chain coupling temperature,
  defaults to 1 (target chain).  Lives next to `temperatureSub` /
  `temperatureIndel` in `ts/tkf.ts`.
- `ReplicaConfig.ladderCoup?: number[]` — explicit per-chain coupling
  temperatures, OR `ReplicaConfig.sCoup?: Real` — geometric-spacing
  doublings-per-rung exponent matching `sSub` / `sInd`.  Default
  `sCoup = 0` (axis disabled; coupling factor at target on every rung).

**Factor decomposition.**  The `columnCRPCap2Prior` term exposes a
synchronous accessor `f_coup(history, extra)` returning the untempered
`log P_CRP(C | α_z) + Σ_pairs Δ_coup^(n1,n2)(c_i, c_j)` value.  This is
the value the swap criterion needs (see below).  The decomposition is
matched at the runner: when `f_coup` is non-null on a registered term,
the runner subtracts it from the term's untempered `logProb` before
applying `1 / T_sub` to the rest (so the substitution-side singleton
contribution lands on the `T_sub` axis, the coupling contribution on
the `T_coup` axis, exactly as `\secref{tkfdp-tempering}` §B.8
prescribes).

**Δ_coup cache key.**  Independent of `T_coup` (per
`\secref{tkfdp-tempering}` paragraph "Cache").  Cache entries are
shared across all replicas in the ladder; each replica applies its own
`T_coup` exponent at lookup time.  The `columnPairDataHash` +
`(n_1, n_2, H_hash, tree_hash, history_hash)` key composition added by
§5.2 is unchanged.

**Files modified.**
- `ts/replica-mcmc.ts` — add `sCoup` / `ladderCoup` to `ReplicaConfig`,
  populate `temperatureCoup` per-chain at runner setup, extend
  `ReplicaSwapStats` to track per-axis accept rates.
- `ts/replica-mcmc.ts` swap-criterion function — extend the existing
  two-axis additive form to three axes:
  `Δβ_ind · Δf_ind + Δβ_sub · Δf_sub + Δβ_coup · Δf_coup`.  Pull
  `f_coup^c` for each chain `c` from the term's accessor; existing
  `f_ind` / `f_sub` paths unchanged.
- `ts/mcmc-runner.ts` — apply `1 / T_coup` exponent to the Gibbs sweep
  weights of `\algoref{tkfdp-reassign}` per the exponented expressions
  in `\secref{tkfdp-tempering}` paragraph "Reassignment under T_coup ≠
  1".  Also apply to per-iter target evaluation so that
  `f_coup(history, extra) / T_coup` enters the chain's tempered logL.
- `ts/cli/evolmoves.ts` — `--s-coup <Real>` and `--ladder-coup
  <comma-list>` CLI flags matching the existing `--s-sub` / `--s-ind`
  pattern.

**Files added.**  None beyond what §5.1 already lists.  The
infrastructure is an extension of the existing two-axis framework, not
a parallel one.

**Test additions** (also belongs in §7):
- `replica_three_axis_swap_db.test.ts` — fast — synthetic 2-chain
  ladder with known `f_coup` values; verifies the swap criterion
  pulls in the third axis term correctly and that detailed balance
  holds on each axis independently.
- `replica_coup_only_ladder_mixes.test.ts` — fast — 3-rung ladder with
  `s_sub = s_ind = 0`, `s_coup = 1.0` on a hand-rigged 4-column fixture
  where the cold chain has a strongly-locked-in pairing and the hot
  chain swaps in/out of it.  Asserts hot-chain partition entropy
  exceeds the cold chain's.
- `_stat_replica_three_axis_mixing.test.ts` — stat — full ladder with
  all three axes active on a protein fixture; asserts the canonical
  ESS-per-second improves vs an `s_coup = 0` baseline when the data
  has strong coevolution signal.

### 5.5 F5.5 plugin-framework prerequisites

Several pieces of the F2.5b machinery don't sit cleanly in the current
F5.5 plugin framework.  Rather than add term-specific hand-wired
plumbing in `ts/replica-mcmc.ts`, `ts/mcmc-runner.ts`, and
`ts/mcmc.ts:makeTKFLogLikelihood` (which would also block any future
plugin that wants the same shape — F3 relaxed clock, F2.5 CAT, etc.),
the F5.5 framework needs three additive, backward-compatible extensions
landed BEFORE F2.5b implementation begins.  Each extension is small
(~1–2 person-days), has zero impact on existing terms (decomposed
behaviour is opt-in; default scalar path unchanged), and pays for
itself the moment a second plugin wants a separable temperature axis.

**Order of work.**  All three are prerequisites for F2.5b proper —
i.e., week 0 of §9's sequencing.  Each lands as its own commit with
full fast-test-suite pass; the F2.5b weeks 1–6 then assume these
extensions are available.

#### Extension A: Named tempering-axes registry

**Problem.**  `ts/replica-mcmc.ts` hardcodes two tempering axes
(`temperatureIndel`, `temperatureSub`).  Adding `T_coup` requires
touching the swap criterion, `ReplicaConfig` schema, the per-chain
config builder, and the ladder constructor — all framework code, not
term code.  A term cannot "register a tempering axis" today.

**Extension.**  Generalise the temperature surface to a named-axes
map.  Concretely:

- `TKF92Params.temperatures: Map<string, Real>` (with built-in axes
  `'indel'` and `'sub'` preserving today's semantics).  Legacy
  `temperatureSub` / `temperatureIndel` continue to work as aliases
  during the transition; new axes (`'coup'`, `'clock'`, etc.) live in
  the map.
- `ReplicaConfig.axisLadders: Map<string, number[]>` (explicit
  per-axis ladders) OR `ReplicaConfig.axisSpacing: Map<string, Real>`
  (geometric-spacing parameters, matching today's `sSub` / `sInd`).
  Both maps default to `{ indel: ..., sub: ... }` from the existing
  fields when unset.
- Swap criterion becomes a sum over the registered axis names:
  `Σ_axes (1/T_c[axis] − 1/T_{c+1}[axis]) × (f^{c+1}_axis − f^c_axis)`.
- `ReplicaSwapStats.perAxisAcceptanceRate: Map<string, Real>` tracks
  acceptance per axis.

**Backward compatibility.**  Existing tests use `temperatureSub` /
`temperatureIndel` fields directly; these continue to work via legacy
read paths.  No existing replica test changes.

**Effort.** ~1 person-day.

#### Extension B: Decomposed `logProb` (Map<AxisName, Real>)

**Problem.**  `LogTargetTerm.logProb` returns a scalar.  F2.5b's
target contribution needs to be split into substitution-side
(class-marginal singletons, tempered by `T_sub`) and coupling-side
(CRP prior + Δ_coup excess, tempered by `T_coup`).  Today that would
require a hand-rolled side-channel accessor on the term — exactly the
`f_coup` accessor §5.4 currently specifies.

**Extension.**  Allow `logProb` to optionally return either a `Real`
(unchanged default) or a `Map<AxisName, Real>` (new decomposed form).
Concretely:

- `LogTargetTerm.logProb: (state, history) => Real | Map<string, Real>`.
- Runner reads the return: scalar treated as `{'default': r}` (tempered
  by — convention TBD; recommend always-axis-1 if `'default'` doesn't
  match any registered axis).
- Map keys must be a subset of the registered axis names (Extension A);
  validated at chain start in `validateCanonicalSlotOwnership`'s
  sibling function.
- Runner sums `Σ_axes (1 / T_c[axis]) × decomposed[axis]` to form the
  chain's tempered logProb contribution.

**Backward compatibility.**  Every existing term returns `Real`;
runner's scalar code path is unchanged.

**Effort.** ~1 person-day.

#### Extension C: Likelihood-factor override registry

**Problem.**  When F2.5b is active, the substitution-side per-column
Felsenstein sum in `ts/mcmc.ts:makeTKFLogLikelihood` has to be replaced
with a cluster-aware sum (singletons → `p_smarg`, pairs → `p_pmarg`).
Today this is shoehorned by adding an `if (term.partition slot set)
{ cluster-aware } else { default }` branch.  F2.6 (partitioned models)
would want the same dispatch shape; the `if`-branch approach
accumulates ugliness fast.

**Extension.**  Add a likelihood-factor override registry on the F5.5
side.  Concretely:

- `LogTargetTerm.likelihoodFactorOverrides?: Map<FactorName,
  OverrideFn>` where `FactorName ∈ {'substitution-felsenstein',
  'indel-pairhmm', ...}` and `OverrideFn: (history, params, extra) =>
  Real`.
- `makeTKFLogLikelihood` checks the registry first: if a term has
  registered an override for the substitution factor, it calls that
  instead of the default per-column sum.
- `validateLikelihoodOverrideOwnership(terms)` at chain start — same
  shape as `validateCanonicalSlotOwnership` — catches multi-term
  ownership conflicts (two terms can't both override the same factor).

**Backward compatibility.**  Existing terms have no `likelihoodFactorOverrides` field; default
no-override path identical to current.

**Effort.** ~1 person-day.

#### Aggregate

Three extensions, ~3 person-days total.  After they land, F2.5b's §5.4
shrinks dramatically (the swap criterion has no F2.5b-specific code;
`f_coup` is just an entry in the decomposed-logProb map; the
cluster-aware substitution sum is just a registered override).  The
framework gains a clean home for F3 relaxed clock's `T_clock` axis,
F2.6 partitioned-model factor overrides, and any future plugin that
wants separable tempering.

---

## 6. Operators

Three operators ship with the term (matching `\secref{tkfdp-reassign}` +
`\secref{tkfdp-other-moves}`):

| Operator | Kind | Default weight | Notes |
|---|---|---|---|
| `cluster.reassignColumns` | Gibbs sweep (`kind:'gibbs'`, Extension E) | 1.0 | Sweeps new + freed columns every iter; samples the class-marginal conditional `P(partner_choice \| rest)` exactly per `\algoref{tkfdp-reassign}` (Rao-Blackwellised — class assignments are marginalised away, not sampled). Deterministic accept via Extension E. |
| `cluster.pottsSlide` | MH random walk | 0.5 | Per-entry slide on `H[a, b]` (random `(a, b)` with `a <= b` chosen per call; reflected to preserve symmetry).  Invalidates ALL pair-likelihood cache entries on acceptance — see below. |
| `cluster.alphaZSlice` | Slice sampler | 0.05 | On `log α_z`; only present if `sampleAlphaZ: true` in term config. |

Site-class weights `{w_n}` and per-class single-site rate matrices
`Q^{(n)}` are sampled by the host F2.4/F2.5 substitution-model plugin —
this term doesn't ship operators for them.

The Potts-matrix operator is the chain's biggest cache-invalidator:
every accepted `pottsSlide` step changes `Q_pair^{(n_1, n_2)}` for ALL
`(n_1, n_2)`, so the F5.10 paired-lookup cache for all `H_hash`-tagged
entries must be evicted.  Mitigation: keep `pottsSlide` at modest
weight (0.5) so the cache amortises during long inter-Potts windows;
future v2 optimisation is a per-`(i, j)` mini-cache that lazily
re-validates against the current Potts entries.

---

## 7. Tests

| Test | Suite | What it asserts |
|---|---|---|
| `_stat_crp_cap2_partition_prior_normalises` | stat | Forward simulation of N_cols CRP-cap-2 draws integrates to the closed-form normaliser, within MC noise. |
| `column_crp_gibbs_invariance.test.ts` | fast | Repeated `cluster.reassignColumns` sweeps on a fixed (small) MSA + tree produce empirical partition frequencies matching the exact posterior (enumerable for ≤ 6 columns). |
| `_stat_column_crp_sbc` | stat | SBC over simulated paired-column datasets recovers the partition AND the Potts matrix entries (rank histograms uniform on a chosen subset of `H[a, b]` entries). |
| `column_crp_recovery.test.ts` | fast | On a hand-constructed 3-pair fixture, the chain finds the correct pairing within N iter. |
| `felsenstein_paired_consistency.test.ts` | fast | `p_pair(x_i, x_j | Q_pair = Q_single ⊗ I + I ⊗ Q_single)` (factorable null) equals `p_single(x_i) + p_single(x_j)` to f64 tolerance. |
| `cluster_reassign_identifies_new_cols.test.ts` | fast | After AlignSubtree / PruneGraftAlign mutations, the bookkeeping correctly identifies preserved + new + destroyed columns. |
| `column_crp_cache_hits.test.ts` | fast | The F5.10 cache hit rate on paired-column lookups within a sweep is ≥ X (verify the cache is actually amortising). |

Cross-tier: paired-Felsenstein consistency between TS and WASM tiers
(deferred until WASM `Q_pair` Felsenstein lands — see §9).

---

## 8. Validation against the user's `~/tkfdp` prior work

Once both implementations run, port one of the `~/tkfdp` toy benchmarks
(suggest: small RNA secondary-structure dataset with known WC pairings).
Compare:
- Posterior pairing recovery rate (should match within MC noise),
- Estimated Potts matrix entries `H[a, b]` (compare on the entries with the largest expected magnitude — typically the WC pairs for RNA, the inferred contact-pair residues for protein),
- Predictive log-prob on held-out columns.

This is the smoke-test that the port preserved the original's behaviour;
divergences flag either a `Q_pair` parameterisation difference or a CRP
hyperparameter difference, both of which are easier to debug after the
identical-fixture comparison than from scratch.

---

## 9. Effort + sequencing

> **Superseded by §0.3 for ordering** (2026-06-24). The increment list below
> predates the landed prerequisites and the Tier-1/Tier-2 split; build in the
> DP-0…DP-7 order of §0.3 (each DB/SBC-gated). The per-area engineering detail
> here is still accurate; "weeks" are illustrative, not a schedule.

Estimated total: **6–8 person-weeks** (revised up from 5–7 by adding the
$T_{\coupterm}$ ladder wiring of §5.4).

1. **Week 1.** `cap2-crp.ts` (normaliser + sweep skeleton) +
   `felsenstein-paired.ts` (TS reference; block-diagonal-aware DP that
   recognises `Q_pair` as a `BlockyRateMatrix`).  Tests for paired
   Felsenstein consistency against the factorable null `H = 0`.
2. **Week 2.** `column-crp.ts` term + `cluster.reassignColumns` Gibbs
   operator implementing `\algoref{tkfdp-reassign}` (joint partner +
   class-pair sweep) + partition bookkeeping + integration into
   `makeTKFLogLikelihood`.
3. **Week 3.** Potts matrix `H` parameterisation + `cluster.pottsSlide`
   (per-entry MH on the `k(k+1)/2` symmetric entries, reflected to
   preserve symmetry).  Recovery test on a hand-constructed 3-pair
   fixture with known Potts structure.
4. **Week 4.** `columnPairDataHash` + per-(class-pair, `H`-hash) cache
   key extension + cache-hit benchmark.  First end-to-end small-MSA
   chain at `N = 2`, single-axis run (`s_coup = 0`).
5. **Week 5.** `T_{\coupterm}` ladder wiring per §5.4:
   `temperatureCoup` per-chain, `f_coup` accessor on the term,
   three-axis swap criterion in `ts/replica-mcmc.ts`, CLI flags, and
   the three test additions of §5.4.  First end-to-end small-MSA chain
   at `N = 2` with `s_coup = 1.0`, 4 rungs.
6. **Week 6.** SBC harness (`_stat_column_crp_sbc`) at `N = 2` on a
   protein fixture; compare partition recovery + Potts-entry recovery
   against `~/tkfdp`.  Run twice: `s_coup = 0` vs `s_coup = 0.5` (the
   latter as the "does the coupling ladder help" comparison).
7. **Week 7 (optional).** Bump to `N = 4`; tune `σ_H` prior;
   optionally enable `α_z` slice sampler.
8. **Week 8 (deferred).** Paired-column Felsenstein WASM port.  Only
   worth doing once the TS reference confirms the model works —
   premature WASM of a model still being tuned costs more than it saves.

Dependencies: F5.5 (canonical slots + operator dispatch — done), F5.10 v2
(content cache + precompute cache — done).  No other open prerequisites.

---

## 10. Open design decisions

0. ~~**Class assignments: sampled vs marginalised.**~~ — RESOLVED 2026-06-11.
   Per `\secref{tkfdp-setup}` and `\secref{tkfdp-pair-ctmc}`, class
   assignments are marginalised, not sampled.  Reasons: Rao-Blackwellised
   chain mixes on a smaller state space; no separate class-reassignment
   move needed; cluster_ids simplify to `sorted(h_i, h_j).join(':')` (no
   `@n_1,n_2` suffix); cache amortisation unchanged (still keyed by
   `(c_i, c_j, n_1, n_2, H_hash, ...)` per-class-pair, with the marginal
   sum formed at lookup time).  Per-iter compute is identical to the
   joint-sampling form.  (The TKF-DP paper itself is inconsistent across
   sections about whether to marginalise; we have chosen explicitly to
   marginalise throughout.)

1. ~~**`'termGibbs'` runner variant vs `logHR=+∞`.**~~ — **RESOLVED 2026-06-24
   by F5.5 Extension E.** `Operator.kind: 'gibbs'` already makes the runner
   accept deterministically (no M-H test) and surfaces the Gibbs/MH split in the
   per-move-type counters. `reassignColumns` sets `kind: 'gibbs'`; no runner
   change.
2. ~~**Cluster identifier renumbering.**~~ — RESOLVED 2026-06-10.  Cluster
   ids are the canonical sorted concatenation of the cluster members'
   coord-hashes (= the column's own coord-hash for singletons; = `sorted(h_i,
   h_j).join(':')` for the pair `{i, j}`).  Stable across iterations
   automatically; no renumbering pass; cluster-trace diagnostics work
   out of the box.  See §2.1.
3. **Sweep frequency.**  Every iter (every accepted alignment move triggers
   a sweep) vs every-N iter (sweep at fixed cadence regardless of
   alignment-move acceptance).  Recommend every iter — Gibbs is cheap with
   F5.10 caching and avoids state-staleness.
4. ~~**`Q_pair` parameterisation.**~~ — RESOLVED 2026-06-11.  Spec is
   `\eqref{tkfdp-qpair-site-a}`–`\eqref{tkfdp-qpair-double}` in
   `\secref{tkfdp-pair-ctmc}`: Halpern-Bruno-style Boltzmann modulation
   `exp(-(1/2)(H[a',b] - H[a,b]))` of the per-class single-site rates
   `Q^{(n)}`, with a single shared `k x k` symmetric Potts matrix `H`
   carrying the coupling magnitude directly.  No coupling-strength scalar.
   Earlier drafts of this plan invented one (variously `λ`, `κ`, `χ`); all
   such inventions have been removed.

5. **Number of single-site classes `N` (shared with F2.4 / F2.5).**
   Reuses the host plugin's mixture; pair-cluster sweep cost scales as
   `N²`.  At `N = 4` (typical +Γ) the sweep is 16× per candidate; at
   `N = 8` it's 64×.  Recommend the F5.10 cache earns its keep for
   `N <= 4` and re-test at higher `N`.

6. ~~**Potts matrix symmetry.**~~ — RESOLVED 2026-06-11.  `H` is `k × k`
   symmetric (`H[a, b] = H[b, a]`) per `\secref{tkfdp-pair-ctmc}`;
   `k(k+1)/2` independent entries (10 for DNA, 210 for protein); diagonal
   allowed (favoured / disfavoured self-pairings).

7. **Potts prior.**  i.i.d. `N(0, σ_H²)` with fixed `σ_H = 1` for v1 (per
   `\secref{tkfdp-joint-target}`).  A horseshoe prior would let most
   entries shrink to zero (capturing the "few contacts dominate"
   structure of real Potts couplings) but adds a slab/spike hyperprior
   to sample.  Defer the horseshoe to v2.

8. ~~**`λ` vs absorption into `J`.**~~ — RESOLVED 2026-06-11.  No `λ`
   exists.  The Potts entries carry the magnitude directly per
   `\secref{tkfdp-pair-ctmc}`.  Earlier drafts of this plan introduced a
   `λ` (or `κ`, or `χ`); these inventions have been removed and the
   `cluster.couplingSlide` / `cluster.couplingFlip` operators they
   required are gone.

9. **`T_{\coupterm}` ladder.**  Separable tempering of the coupling
   factor (CRP prior + sum of coupling excesses) per
   `\secref{tkfdp-tempering}`.  Disabled by default (`s_coup = 0`).
   Enable if a `(T_indel, T_sub)`-only ladder shows mode-trapping in
   pairing structure (e.g. posterior pairing probability for a known
   contact pair stuck below the expected value).  Per-replica cache
   entries are shared because `Δ_coup` is independent of
   `T_{\coupterm}`.
