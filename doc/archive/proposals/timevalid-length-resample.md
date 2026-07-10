# Time-valid slide with height resampled conditional on the alignment — derivation

**The move (Ian's spec).** Place midpoint node `m` on edge `(l,n)`, align `x` to
`m`. Do the existing `SplitAndAlign` **up to and including `a_mx`**, at an initial
node height `t⁰` (≡ `t_m⁽⁰⁾`). Then, holding `a_mx` fixed, sample many node
heights `t_m` **conditional on `a_mx`** (pure re-score, no DP) and finalise one.
Accept/reject **after** the heights have been sampled. The height `t⁰` that
produced `a_mx` is an **auxiliary** (the heights used to make `a_mx` aren't the
ones finally used).

Mode-2 throughout: a node height `t` sets the incident branch lengths
`B = ρ·Δt`; the target is `π(H)=L(A,B)·P_coal(τ,{t})·∏g(ρ)`. Mode-1 (length in
place of height) is identical with `B` the coordinate.

---

## 1. State, auxiliaries, proposal

Write the affected coordinates of the current state as `H = (τ, a_old, t_old)`
(topology, the `x`-subtree alignment, the attachment node height); everything else
is carried. The **forward** proposal:

1. Prune `x` at `j`, contract `i–j–k → (i,k)`; draw target edge `(l,n) ~ Unif(B_valid)`.
2. Draw **auxiliary** height `t⁰ ~ q₀(·)` (the time-valid window draw, exactly as
   the single-try slide draws its height today) and the three created rates.
3. Sample `a_mx` by the PGA DP at `t⁰`: `a_mx ~ Q_A(· | τ', t⁰)`. (One DP.)
   `Q_A` is our `pruneGraftAlignForward` path-lift **without** the likelihood —
   i.e. `logProbSplit` + `logProbSampledPaths`.
4. Sample the **final** height `t_m` from the conditional `π(t_m | τ', a_mx)`
   over the time-valid window — re-score `L(a_mx,B(t')) · P_coal(…,t') · …`,
   **no DP**.
5. Propose `H' = (τ', a_mx, t_m)`.

The **reverse** mirrors it from `H'`: draw auxiliary `t̃⁰ ~ q̃₀`, DP `a_old` at
`t̃⁰`, resample `t_old ~ π(t_old | τ, a_old)`.

---

## 2. The acceptance — a FINITE multiple-try sum over lengths (NO integral)

This is the Liu–Liang–Wong **multiple-try Metropolis** with the **attachment height
as the multiple-tried variable**, conditional on `a_mx`. We do **not** integrate
the height out — that integral `∫π̂ dt'` is intractable and is *not* what this move
does. We sum over `K` discrete trial heights. (This is exactly the multiple-try Ian
proposed at the start; the "slice / marginal-Z" framing in an earlier draft of this
doc was a wrong detour — a slice would need precisely that intractable normaliser.)

**Forward**, from `H = (τ, a_old, t_old)`:
1. Prune `x`, pick edge `(l,n)`, draw auxiliary height `t⁰`, DP `a_mx` at `t⁰` (one DP).
2. Draw `K` trial heights `{t⁽¹⁾,…,t⁽ᴷ⁾} ~ q_L` (conditional on `a_mx`); weight each
   `W_k = π̂(τ',a_mx,t⁽ᵏ⁾)` (symmetric `q_L`; general LLW carries the proposal
   factor `λ`). **Re-score only, no DP.** Select final `t_m = t⁽ʲ⁾ ∝ W_j`.
   `ΣW_fwd = Σ_k W_k`.

**Reverse**, from `H' = (τ', a_mx, t_m)`:
1. Prune `x` at `m`, pick edge `(i,k)`, draw auxiliary `t̃⁰`, DP `a_old` at `t̃⁰`.
2. Draw `K−1` reference heights `~ q_L` and set the `K`-th `= the actual t_old`;
   `ΣW_rev = Σ W̃`.

**Acceptance:**

> **`A = min(1, [ΣW_fwd / ΣW_rev] · [Q_A(a_old|τ,t̃⁰) q̃₀(t̃⁰)] / [Q_A(a_mx|τ',t⁰) q₀(t⁰)] · attachment · rates)`**

`ΣW_fwd / ΣW_rev` is the **exact** DB factor for the `K`-try height move (LLW) — a
**finite sum**, not an integral and not an estimate of one. The selected height's
weight is one term of `ΣW_fwd`. The auxiliary `t⁰` (the height the DP made `a_mx`
at) enters **only** through the alignment proposal `Q_A(a_mx|τ',t⁰)` and its draw
`q₀(t⁰)` — exactly the "those lengths have to be auxiliaries" Ian flagged.

This is the move's point: the topology+alignment accept on `ΣW` — the alignment's
fit summed over `K` candidate heights — so a topology accepts whenever `a_mx` fits
at *some tried* height (the #103 cure), and the specific height is the one selected
`∝ W`.

---

## 4. What is reused verbatim, and the reduction gate

- **Alignment proposal `Q_A`** = `pruneGraftAlignForward`'s `logProbSplit(')` +
  `logProbSampledPaths(')`, evaluated **at the auxiliary height `t⁰`** (the height
  the DP ran at). The single-try slide currently bundles the likelihood `ΔlogL`
  into its `pathLift`; here we **split it out** — `ΔlogL` lives inside the
  per-candidate weights `W_k` (the re-score at each tried height), `Q_A` is the
  lift sans likelihood at `t⁰`.
- **Attachment count** `|B_valid(H)|/|B_valid(H')|`, **rate-draw** cancellation,
  and the **clock-prior cancellation** are identical to the validated single-try
  slide (`doc/findings/timevalid-slide-db-derivation.md`).
- **Reduction gate (the algebra check):** with `K=1` and the single trial height `=
  t⁰` (no resample), `ΣW_fwd = π̂(τ',a_mx,t⁰)` and `ΣW_rev = π̂(τ,a_old,t̃⁰)`, the
  `Q_A` terms re-absorb the likelihood, and `A` collapses **exactly** to the
  DB-validated single-try slide acceptance. That is the first test.

## 5. Validation plan (before trusting BB12029)
1. **K=1 identity reduction** ≡ single-try slide (bit-checkable on one move).
2. **Flux-balance DB test** on the 4-leaf timed fixture (clone
   `_stat_db_timevalid_slide`), `K>1`, max|log DB-ratio| < 0.5.
3. **Independent re-derivation** of §2 (a fresh agent, as for the single-try).
4. Only then BB12029 (single-target edge + height multi-try), vs the bali-phy bar.

## 6. LaTeX
`\secref{timevalidspr}` gets a new paragraph: the height-marginal `Z`, the auxiliary
`t⁰`, the LLW height multi-try, and the reduction. Propose-first per CLAUDE.md.

---

## 7. Peeled three-branch likelihood (the per-candidate performance optimisation)

**Status: implemented + validated, reusing the existing fast infrastructure
(Ian's steer — do not reinvent).** `makePeeledLogSub` (`ts/felsenstein.ts`) +
`makePeeledLogIndel` (`ts/mcmc.ts`), wired into `tryTimeValidSlideReattachMTM`,
gated by `EVOLMOVES_DISABLE_PEELED_LOGSUB`. Bit-identical to the full re-score
(`peeled-logsub-bit-identical.test.ts`: logSub ~2e-13, logIndel ~1e-13;
wired-kernel `logHR` equivalence `peeled-reattach-kernel-equiv.test.ts` ~5e-15).
Speedup **~8×/move, ~13×/candidate** at 12-leaf protein scale (239 columns).

**Reuse, not reinvention:**
- **Substitution profiles** come from the existing WASM/WebGPU root-PSWM code —
  `DeleteBranch(m, c, hPrime)` peels each neighbour subtree (exactly as
  `AlignNodes`/`logAlignNodesProb` already do for `seqm`/`seqx`) and
  `logHistoryRootPSWM(cSide, c, sub)` computes its profile `W_c`.  `W_c` is indexed
  by `c`'s residue position, so the joint column's `col.get(c)` selects the right
  row.  The m-absent ("static") columns are summed once via the fast
  `felsensteinMSALogLikelihood` kernel.  The only new code is the tiny three-branch
  combine at `m`.
- **Indel** is summarised by **TKF92 pair-HMM transition counts**: each fixed
  pairwise alignment's gap blocks `(fromStart, toEnd, gapX, gapY)` are tallied once
  (`gapBlockCounts`, `ts/hmm.ts`) and re-scored per candidate as a dot product
  against the length-dependent `logGapProb` (`logGapBlocksProb`).  Only the three
  branches incident to `m` are touched; the rest of the tree's gap terms and the
  whole marginal-length sum are a constant computed once.

### 7.1 The setup that makes it exact

Across the `K` forward candidates `θ_c=(t_m^{(c)},ρ_{mn}^{(c)},ρ_{mx}^{(c)})`, with
`ρ_{ik}:=ρ_{ij}` and `ρ_{lm}:=ρ_{ln}` **inherited** (constant) and `a_mx` **fixed**,
the derived branch lengths show that the ONLY branch lengths that change are the
three incident to `m=j`: `(l,m),(m,n),(m,x)`. `(i,k)=ρ_{ik}(t_i-t_k)` is constant
(`ρ_{ik},t_i,t_k` all fixed); every non-`m` branch is untouched. (Reverse: same `m`,
its ORIGINAL neighbours `i,k,x`; the three varying branches are `(i,j),(j,k),(j,x)`,
`(l,n)` constant.) So the substitution target is a function of three scalars.

### 7.2 The factorisation

`logSub = Σ_columns ColumnLogProb`. Felsenstein pruning accesses a branch `(p,c)`
only when **both** `p` and `c` are present in the column — an absent endpoint makes
the branch's contribution the transition **row-sum `=1` (`log 0`)**, independent of
its length. Since a column's present nodes form a **connected subtree**, columns
split into two kinds:

- **`m`-absent (static).** None of the three varying branches is accessible, so the
  column's `ColumnLogProb` is **constant across candidates**. Summed ONCE, rooted at
  the same `rootNode=nodes[last]` the full re-score uses → bit-identical contribution.
- **`m`-present (dynamic).** Root the column **at `m`**. The conditional-likelihood
  vectors (CLVs) at `m`'s three neighbours, looking away from `m`, are exactly the
  neighbour subtree root profiles `W_c` (the WASM `logHistoryRootPSWM` on `cSide`);
  the joint column's `col.get(c)` indexes the row.  Per candidate, redo only `m`'s
  combine:
  `ColumnLogProb = logSumExp_a [ logπ_a + init_m(a) + Σ_{c∈{l,n,x}} logSumExp_{b∈block(a)}( logP_{mc}(a,b)+W_c[col.get(c)](b) ) ]`,
  with `logP_{mc}=log exp(Qℓ_{mc})` the candidate branch matrix and `init_m` `m`'s own
  leaf init (masked iff `m` carries an observed ancestral residue this column).

`W_c[col.get(c)]` equals the Felsenstein CLV at `c` over `c`'s subtree for that
residue (the same value `computeFelsensteinMatrix` rooted at `m` would yield), with
the same block-restricted `logSumExp`.  For a reversible `Q` the `m`-rooted
dynamic-column value equals the `rootNode`-rooted value the full re-score computes —
**root-invariance**, exact up to ~1e-13 round-off per column.

### 7.3 Why it does NOT change detailed balance

This is **not a surrogate likelihood** (Ian's distinction): it is the SAME `logSub`,
rearranged. The peeled total equals `makeTKFLogLikelihoodComponents(hk).logSub` to
f64 round-off, and the MTM uses it for **both** forward and reverse weights, so the
move samples the identical target the DB-validated full-rescore kernel does (to
~1e-13). The DB flux test (`_stat_db_timevalid_reattach_mtm`, peel default-ON) is the
empirical confirmation; the analytic guarantee is bit-identicality.

### 7.4 Cost

Per move: the three neighbour profiles + the static-column sum (WASM, ≈ one full
re-score worth, once) + `2K` candidate combines (`O(M_dyn·A²)` each), vs the naive
`2K` full re-scores (`2K·O(M·N·A²)`).  The indel side is a constant baseline
(computed once) plus, per candidate, three `logGapBlocksProb` dot products over the
fixed transition counts — only the three branches incident to `m`.  Measured:
~8×/move, ~13×/candidate at 12-leaf protein scale.

### 7.5 LaTeX

The peel computes the **identical** target — it is an implementation identity, not a
spec change. Optionally `\secref{timevalidreattach}` gains a one-sentence note that
`logSub` may be evaluated by rooting at `m` and reusing the constant neighbour
profiles (an exact rearrangement). Propose-first per CLAUDE.md; not required for
correctness.
