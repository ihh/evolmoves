# MUSCLE-competitive warm start — plan

**Status:** ACTIVE plan (2026-09-29). Nothing here is built yet. It extends the
source-level comparison in `doc/findings/muscle5-comparison.md`, which covers the
broader B1–B7 borrow list. This plan is narrower: it covers what MUSCLE5 does that
our `evolmoves init` warm start (`ts/fsa/`) does not, and how each technique would
fit our framework. The headline item (§4) is **position-specific column scoring**.
That is the main *model* difference from MUSCLE. The other items (refinement, model
jitter, ensembles, consistency) map naturally onto machinery we already have.

**Correctness framing.** The warm start runs *before* the chain. Nothing in this plan
touches the MCMC target or detailed balance. A heuristic that misranks something
costs only start quality. Every new stage is judged, and where possible gated, by
the **exact** log-likelihood of the finished History under the run's model. That
matters because our own benchmark (`doc/findings/warmstart-alternatives.md`) shows
that aligners tuned for alignment accuracy are *not* likelihood-optimal: the FSA
posterior/annealing aligner lost to Viterbi single-linkage by 33 nats (PFam) and
99 nats (BAliBASE) of initial TKF92 log-likelihood.

**Spec.** The warm start is specified in `doc/tex/main.tex`,
"Initial alignment and tree from unaligned sequences (FSA warm-start)"
(`\secref{warmstart}`, around line 5179). Each item below that adds a pipeline stage
needs a written LaTeX proposal and approval **before** code, per `CLAUDE.md`.

---

## 1. MUSCLE5's algorithm (source: `rcedgar/muscle`, `src/`)

`MPCFlat::Run` (`mpcflat.cpp`) does the following:

1. **Remove duplicate sequences** (`derep.cpp`). Unique sequences are aligned and the
   duplicates re-inserted at the end.
2. **Forward–Backward for every pair of sequences.** The pair HMM is trained and has
   no evolutionary time: a match state plus short and long insert states per side,
   so gap lengths follow a two-geometric mixture (`defaulthmmparams.cpp`). Match
   posteriors below 0.01 are dropped (`mysparsemx.h:3`).
3. **Pairwise distance = 1 − expected accuracy.** Expected accuracy is the best path
   score through the posterior matrix, with no gap penalty (`calcalnflat.cpp`),
   divided by min(Lx, Ly) (`calcposteriorflat.cpp:88`).
4. **Guide tree.** UPGMA with biased linkage 0.1·average + 0.9·min
   (`upgma5.cpp:242`), which is close to single linkage. The tree is built before
   consistency and only decides the merge order.
5. **Consistency, 2 rounds** (`mpcflat.h:12`, `conspairflat.cpp`, `relaxflat.cpp`).
   The new posterior for pair (x, y) is (2·P_xy + Σ_z P_xz·P_zy) / N, summed over
   every third sequence z.
6. **Progressive profile-profile alignment.** The score for pairing column i with
   column j is the sum of consistency posteriors over every cross pair of sequences.
   The alignment is the best path through that matrix, with no gap penalty
   (`alnalnsflat.cpp`). The `pprog` path samples about 2000 cross pairs
   (`pprog.h:5`).
7. **Refinement, 100 rounds** (`mpcflat.h:13`, `refineflat.cpp`). Each round splits
   the sequences into two random groups, projects the alignment onto each, realigns
   the two profiles, and keeps the result unconditionally.
8. **Ensembles** (`align.cpp`).
   - `-stratified`: 4 guide-tree variants (the original plus ABC/ACB/BCA, i.e. the
     tree cut into three clades of about a third each and rejoined in a different
     order, `permutetree.cpp`) × HMM parameters each multiplied by a random factor
     in [1−v, 1+v] (`perturbhmm.cpp`).
   - `-diversified`: 100 replicates.
   - `maxcc` keeps the replicate with the highest total column confidence.
9. **Super5 for large N** (`super5.cpp`). Cluster at expected accuracy ≥ 0.99,
   align the cluster centroids, then add the members.

**Position specificity in MUSCLE is empirical, not model-based.** A column-pair
score is a sum of pairwise posteriors from a single position-independent pair HMM,
sharpened by consistency. No per-column evolutionary process is involved.

## 2. How our warm start differs

Our pipeline is `initialAlignmentPipeline`, `ts/fsa/pipeline.ts:265`:
- A: align (the default aligner is `viterbi-sl`).
- B/C: compute distances from the MSA, then build a BioNJ tree.
- D: run Fitch presence on that tree, then assemble the History.

| | MUSCLE5 | Our warm start |
|---|---|---|
| Pair model | Trained HMM, 2 gap classes, no time | TKF92 at each pair's own τ_ML (same model family as the target) |
| Column process | One global model | One global model. **A mixture target (e.g. `-m lg-c20.json`) is collapsed to its class-averaged Q** (`getRepresentativeDense`, `ts/cli/evolmoves.ts:2512`, `ts/evolbrew/build-run.ts:547`) |
| Distance | 1 − expected accuracy (similarity, not additive) | τ_ML (additive; suits BioNJ) |
| Tree used during alignment | Biased UPGMA, built first | `viterbi-sl`: maximum spanning tree of pair log-odds (single linkage). `profile-nj`: online NJ, then discarded |
| Consistency | 2 rounds | None. `--aligner fsa` feeds raw posteriors to AMAP |
| How groups are merged | Profile-profile, over all cross pairs | `viterbi-sl`: each sequence is threaded in through **one** pairwise Viterbi. `profile-nj`: profile Viterbi with Felsenstein-peeled ancestor profiles |
| Refinement | 100 realignments of random bipartitions | None; single pass |
| Final tree | Merge order only | BioNJ built **after** alignment; the alignment never sees it |
| Starting points | Ensemble, plus best-by-confidence | One start. `--chains` differ only by seed |
| Duplicate sequences | Removed first | Not handled |

**Structural mismatch.** Fitch assigns indels on a BioNJ tree the alignment was
never built for. That inflates the number of indel events and lowers the starting
log-likelihood. Items W1 and W3 below address this.

---

## 3. Items that map naturally onto our framework

**W1 — Refine along tree edges, alternating with tree re-estimation.**
New `ts/fsa/refine.ts`, run after stage D.
- For each BioNJ edge, in postorder:
  1. Split the leaves at the edge and project the MSA onto each side, dropping
     all-gap columns.
  2. Peel each side up to the edge endpoints (the `pull` step in `profile_nj.ts`).
  3. Realign with `pairViterbiProfile` at τ equal to the edge length.
  4. Re-run Fitch, compute the exact log-likelihood
     (`makeTKFLogLikelihoodComponents`), and **keep the result only if it improves**.
- Then recompute `distancesFromMSA`, rebuild BioNJ, and repeat until the tree is
  unchanged (RF distance 0) or the log-likelihood stops improving.

Compared with MUSCLE5, this uses tree-edge bipartitions (MUSCLE3's choice; they
are exactly where a TKF92 history factorises) instead of random splits, and
accepts on log-likelihood instead of unconditionally. In effect it is a
zero-temperature `alignBranch`/`alignSubtree` using Viterbi, with no
detailed-balance bookkeeping because it runs before the chain.

**W2 — Consistency on TKF92 pair posteriors.** New `ts/fsa/consistency.ts`,
operating on the sparse output of `pairPosteriors`. We already use the same 0.01
cutoff as MUSCLE.
- Under Erdős–Rényi pair sampling, relay only through a third sequence z when both
  (x, z) and (z, y) were computed, and normalise by 2 + (number of such z).
  Consistency then also *creates* posteriors for pairs that were never computed
  directly.
- Uses, cheapest first:
  - (a) Feed the result to AMAP (`--aligner fsa`).
  - (b) Add a bonus κ·log(ε + P̄) to the profile-Viterbi match score, where κ = 0
    reproduces current behaviour; or use P̄ to define an envelope.
  - (c) Rank `viterbi-sl` links by consistency-based accuracy.
- W2 is complementary to §4. Consistency passes information *between pairs*; §4
  passes it *within a column*. The two scores add.

**W3 — Build the guide tree once, then merge profiles along it.**
- Build a guide tree once from pair τ_ML values, using near-single linkage (both
  MUSCLE and our best aligner use single linkage).
- Then do N−1 profile-profile merges. This replaces `profile-nj`'s O(N²) re-estimated
  distances with N−1 profile DPs.
- W3 is the host aligner for §4 and for W2(b).

**W4 — Turn MUSCLE's ensemble into dispersed starting points** (`init --replicates K`).
- Vary replicates by guide-tree root permutations (ABC/ACB/BCA; perturbed link order
  for `viterbi-sl`) and by model jitter (λ, μ, r and a τ scale drawn from the prior,
  or ±25% as MUSCLE does).
- Use them in two ways: best-of-K by exact log-likelihood as a single-chain start,
  and a distinct start for each of `--chains`. Over-dispersed starts are what make
  ASDSF and R-hat diagnostics honest.
- This needs `mcmc` to accept one input per chain.
- Never report the spread across replicates as uncertainty; the chains provide the
  calibrated version.

**W5 — Remove duplicate sequences.** Collapse identical sequences before the O(N²)
pair stage and re-insert them as cherries with branch length ε = 1e-3. This also
removes one source of BioNJ's zero-length-branch trap.

**W6 — Match the warm start's indel model to the run's.** `FSAModelParams` carries
only the TKF92 parameters λ, μ, r, so a `--mixfrag` run is warm-started under a
different indel model than its target.

**Do not import from MUSCLE:**
- Expected-accuracy distances (τ_ML is better and additive).
- The no-gap-penalty path objective.
- Unconditional acceptance of refinements.
- A trained pair HMM with no evolutionary time.

---

## 4. Headline: position-specific column scoring (the main model gap)

Source: internal note *"Position-specific profile scoring for statistical alignment:
a collapsed-Dirichlet ELBO via secret-destination augmentation"* (September 2026).
The original lives in `ihh/tkf-dp`, `analysis/profile_elbo/profile_elbo.tex`. Its
numerical checks are `analysis/scripts/profile_elbo_check.py` and
`profile_elbo_classes_check.py`. The recap below is meant to make this plan
self-contained.

### 4.1 The problem in our terms

Our profile emission (`ts/fsa/profile_pair.ts`, `emissions`) scores a merged column as

    logEmitM(m, n) = log Σ_a π_a · e^{cX_m[a]} · Σ_b P_ab(τ) · e^{cY_n[b]}

using one global (π, P). The log-CLVs are position-specific in *content*, but every
column is assumed to evolve under the *same process*. A K-class profile mixture
(CAT, LG-C20/C60) scored exactly needs K·A partial likelihoods per column and costs
O(K·A) per DP cell. That is 20× (C20) to 60× (C60) the current cost, and it is the
same O(L²·C·A) mixture-Forward cost that motivated `--final-target`. That is why the
warm start currently collapses the mixture instead (§2).

### 4.2 Recap of the note: the continuous model and its ELBO (§§1–4 of the note)

- **Model.**
  - Each column has its own equilibrium π ~ Dir(α) and rate r ~ Gamma(a, b).
  - All columns share a symmetric exchangeability matrix S, and
    Q_xy = r·S_xy·π_y for x ≠ y.
  - r scales S, not the column's mean rate; normalising the mean rate would break
    conjugacy.
- **Secret-destination augmentation** (Bruno 1996).
  - In state x, proposals (y, z) arrive at rate r·S_xy·π_z, and a proposal is
    accepted iff z = y.
  - Poisson thinning recovers Q exactly.
  - The complete-data density is g(h)·Π_x π_x^{N_x}·r^K·e^{−r·E}. So π enters as a
    multinomial (conjugate to the Dirichlet) and r as a Poisson (conjugate to the
    Gamma).
  - By reversibility the root can be placed anywhere, including at a leaf.
- **ELBO.**
  - q = q(path)·q(rejected | path)·q(θ).
  - The bound F needs only the expected sufficient statistics of q(path):
    - V′: root plus accepted tokens, an A-vector
    - T: dwell times, an A-vector
    - U: accepted jumps
    - C: E[log S] over accepted jumps plus the path entropy
  - Rejected proposals contribute Σ_z e^{u_z}·w̄_z, which is linear in T.
- **Fixed point.**
  - The update is β = α + V′ + V″, a′ = a + U + ΣV″, b′ = b + Σ T·σ.
  - It is monotone (by linearising e^u via convexity), and **every iterate is
    itself an ELBO**.
  - At convergence the closed form is a Dirichlet–multinomial evidence times a
    Gamma–Poisson evidence. That is the Sjölander Dirichlet-mixture column score,
    with raw counts replaced by *phylogenetically corrected expected token counts*.
- **Depth-independent summaries for progressive alignment.**
  - Each MSA column carries s = (C, V′, T, U, q_top), where q_top is the
    distribution of the state at the top node.
  - A leaf with residue x is (V′ = e_x, T = 0, C = 0, q_top = e_x).
  - Two sibling columns merge through a bridge of length t = t_A + t_B. With the
    **single-jump bridge** (one jump a→b at τ ~ U(0, t) if a ≠ b, none otherwise),
    every update is O(A), and the result is an exact expectation under a genuine
    q, so the ELBO theorem still applies.
  - Per-cell cost is O(k·A) for k fixed-point iterations, dominated by digammas and
    lgammas of A arguments.
  - Exact GTR bridges cost O(A²) per cell.
- **Invariant sites.** log(w·p₀ + (1 − w)·e^F) is still a lower bound.
- **Tightness** (A = 4, 3-leaf tree):
  - The bound held at every iterate.
  - The gap to the exact log p(D) was about 0.7–1.4 nats after iteration 1, closing
    somewhat on convergence.

**Assessment.** The continuous model is arguably the better *model*, but per DP
cell it costs k·A special-function evaluations. That is likely too slow for the
O(L²) cells of an alignment DP, so it should not be used as the DP score.

### 4.3 The part to build: discrete profile classes at O(K + A) per cell (§5 of the note)

The continuous prior is replaced by K fixed classes (π^k, r_k) with weights w_k,
e.g. C20/C60, or CAT's classes. The key steps:

1. **The per-class bound is linear in shared summaries.**
   - Use one class-free q(path) for all classes. With θ fixed there is no q(θ).
   - The rejected-token term cancels the exposure term, leaving

         log p(D | π^k, r_k) ≥ Φ_k(s) = C + Σ_x V′_x·log π^k_x + U·log r_k − r_k·Σ_x T_x·(S·π^k)_x

   - Φ_k is the expected complete-data log-likelihood plus the path entropy. **The
     secret destinations are not needed for fixed classes**; they only make a
     continuous prior conjugate.
   - Because Φ_k is linear in s and s does not depend on k, the mixture bound is
     log Σ_k w_k·e^{Φ_k(s)}.
2. **Separation.** Substituting the single-jump merge gives
   Φ_k(s_P) = a_mk + b_nk + ℓ_mᵀ·q_B + κ_k(m, n), where:
   - a_mk = Φ_k(s_A,m) − (t/2)·r_k·q_Aᵀ·S·π^k
   - b_nk = Φ_k(s_B,n) − (t/2)·r_k·q_Bᵀ·S·π^k + log r_k
   - ℓ_m = q_Aᵀ·[(log S + log t) ∘ (1 − I)]
   - κ_k(m, n) = −Σ_x q_A(x)·q_B(x)·log π^k_x − (q_Aᵀ·q_B)·log r_k

   The vectors a_m, b_n ∈ ℝ^K and ℓ_m ∈ ℝ^A are computed **once per column**, at
   O(K·A), outside the DP. With u_mk = w_k·e^{a_mk} and v_nk = e^{b_nk} (stored with a
   per-column max for underflow), the **cell score** is

       log Σ_k u_mk·v_nk·e^{κ_k(m,n)} + ℓ_mᵀ·q_B

   That is one length-K and one length-A dot product.
3. **The cross term is sparse.**
   - Each −q_A(x)·q_B(x)·log π^k_x term is ≥ 0, so dropping any subset still leaves
     a lower bound.
   - Keep only the overlap O_mn = {x : q_A(x)·q_B(x) > ε}. It is usually empty or a
     single residue, because top-state distributions are peaked.
   - When both tops are point masses on the same residue, the correction is a
     precomputed 1/π^k_x.
   - The rate part −(q_Aᵀ·q_B)·log r_k has either sign, so it cannot be dropped. It
     costs one A-dot plus K exponentials and vanishes with a single rate.
   - Net cost per cell: **O(K + A) + O(K) per overlapping residue**, versus O(K·A)
     for exact pruning.
4. **Tightness** (K = 6 random profiles with rates {0.5, 1, 2}):
   - The gap to the exact mixture log p(D) is **0.02–0.5 nats**, tighter than the
     continuous case.
   - The sparse overlap (ε = 1e-3) equals the full cross term in every case.
   - Dropping the log π cross term entirely costs about 0.5 nat exactly on conserved
     columns, where the two tops agree, so the sparse correction is worth keeping.

Open questions carried over from the note:
- Whether bound gaps differ little enough between DP cells to **preserve the
  ranking** of candidate column pairs.
- How the gap **grows with merge depth**, given the mean-field factorisation
  between x_A and x_B.
- Whether a rescaled or exact bridge would tighten a free-rate class.
- Class-specific paths: tighter, but O(K·A) summaries.
- **Gap bookkeeping** (gapped rows as missing leaves; insertion columns), which is
  not yet written out.

### 4.4 How it slots into the warm start

- **P1 — Class-bound emissions in the profile-profile aligner** (hosted by W3,
  reused by W1's edge realignment).
  - Each profile column carries the summary s = (C, V′, T, U, q_top), alongside or
    instead of the log-CLV `ProfileCol`.
  - Per column, precompute a_m / b_n / ℓ_m.
  - Scores:
    - logEmitM(m, n) = the cell score above.
    - logEmitD(m) = log Σ_k w_k·e^{Φ_k(s_A,m)}, and logEmitI(n) likewise.
  - The TKF92 transitions at τ = t and the Viterbi/FB recursions are unchanged.
  - After the path is chosen, merged columns take their summaries from the merge
    lemma (O(A) each). This replaces `pull`-peeled ancestor CLVs.
  - (t_A, t_B) come from the guide tree.
  - Log-odds built from differences of bounds are not themselves bounds. That does
    not matter for ranking-by-Viterbi, but it is exactly the "rankings" question
    the experiments must answer.
- **P2 — Score with the run's own classes.** When the target is a mixture (for
  example `-m lg-c20.json`, or classes from `--final-target`), stop collapsing it
  with `getRepresentativeDense` and pass the classes through.
  - The bound requires a **shared S**. Extracting (S, π^k, r_k) from our mixture
  JSON (per-class `subrate` + `rootprob`) needs a check that
  subrate_k = r_k·S·diag(π^k), with r_k absorbing each class's rate normaliser.
  Distinct r_k make the rate cross term necessary.
  - A fixed C20 set could also be used as a warm-start-only scoring model when the
    target is plain LG. That is a heuristic, gated by the exact log-likelihood.
- **K = 1 caveat.** For a single-class model, exact pruning is already O(A) per
  cell (with the per-column `msgY` precompute), and the bound is strictly looser.
  So **keep the exact emission for K = 1** and switch to the bound only when K > 1.
- **P3 — The continuous ELBO per finished column, not per cell.** Once columns are
  fixed there are O(L) of them, not O(L²) cells, so the continuous fixed point
  becomes affordable. Speculative uses:
  - a per-column fit or confidence signal, to target W1's realignment;
  - seeding the initial state of site-heterogeneous targets (CAT profiles and
    assignments, MutSel-sites) from the per-column Dirichlet posterior
    β = α + V′ + V″ instead of from the prior.
- **P4 — Later, outside the warm start.** The O(K + A) bound is a natural cheap
  surrogate wherever a proposal *scores* candidates and the MH step owns
  correctness:
  - the BMTR external proposal g;
  - `attachmentPolicy.candidateScorer`;
  - the proposal side of `--final-target`.

  Arbitrary weights there affect mixing, not invariance (the firewall lemma of
  `\secref{pluggableattach}`).

### 4.5 Decision gates (effectiveness is unknown until tried)

These run in order. Each gate can stop the line.

- **G0 — Does position-specific scoring help at all?**
  - Implement *exact* K-class profile emissions (O(K·A)) in the W3 aligner.
  - Compare against the collapsed representative Q on the `warmstart-bench.ts`
    families. Metrics: exact initial log-likelihood under an LG-C20 target (the
    `--final-target` rescoring path), TC/SP against the BAliBASE references, and
    wall time.
  - If exact classes do not improve the start, the bound cannot either, and the
    line stops here.
- **G1 — Fidelity of the bound.** Per cell, compare bound vs exact:
  - the gap distribution;
  - within-row rank correlation;
  - agreement of the Viterbi path and the final MSA;
  - gap growth with merge depth.
- **G2 — Speed.** Per-cell time for K = 20 and 60 against exact. The expected
  speedup is roughly K·A / (K + A), i.e. about 10× for C20 and 15× for C60 at
  A = 20. Measure it; don't assume it.
- **G3 — End to end.** P1 + W3 + W1 against the current `viterbi-sl` default:
  initial log-likelihood, and burn-in length to stationarity.

---

## 5. Suggested order

1. **W1**: the biggest structural mismatch, and it uses existing profile
   machinery.
2. **W2(a)**: cheap. Tests whether consistency alone closes the 33–99 nat gap
   between FSA and Viterbi.
3. **W3**, together with **G0**. Exact K-class emissions are just an extension of
   `profile_pair.ts`, and G0 decides whether §4 is worth building.
4. **P1/P2** behind G1/G2.
5. **W4, W5, W6** as independent small increments.

Each stage needs its `\secref{warmstart}` proposal approved before code.
