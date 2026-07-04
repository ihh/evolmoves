# Design proposal — selective-SSM (Mamba) sequence features for the neural attachment residual

**Status:** design record + LaTeX-appendix plan (Amendment Waiver — nn-kernel appendix, approval-as-read).
**Author:** agent, 2026-07-04, from Ian's instruction "include, as features, a mamba selectssm (bidirectional)
on each alignment row (one hot)."
**Design + adversarial verification:** workflow `nn-mamba-ssm-design` (4 derivations → synthesis → adversarial
refutation). The refutation found ONE blocking defect (folded in below).

## 1. What and why

The neural attachment proposal (`\secref{nnkernel}`) scores each regraft candidate edge with an additive,
DB-safe residual on the likelihood-weighted selection logit. v-next replaces the linear residual with a
cross-attention scorer (`ts/nn-attention.ts`, shipped) and enriches the features. This proposal specifies the
**bidirectional selective state-space (Mamba) row encoder** feature group — the "full version" the queued
bag-of-k-mers was a precursor to. The nn-kernel appendix already anticipates it in prose ("a bidirectional
selective state-space (Mamba) encoder ... `\cite{GuDao2023}`"); this concretises it.

Each LEAF's **ungapped one-hot residue sequence** is encoded by a bidirectional selective SSM into a fixed-dim
embedding; embeddings are aggregated **order-free (mean over the leaf multiset)** to a subtree embedding. The
pruned-subtree (x) embedding augments the attention QUERY `g`; the candidate-region embedding augments the
attention KEY `f_c`. The dot product `q·k` then learns x↔target sequence compatibility.

**v1 scope:** the SSM projections are FIXED (deterministically seeded — a nonlinear *selective* random-feature
encoder; selection = input-dependent Δ,B,C with untrained projections). Only the attention readout (W_Q,W_K)
is REINFORCE-trained. Off-by-default: at W_K=0 the residual is 0 ⇒ bit-identical to the base policy.

## 2. The central constraint — canonicality (the sole DB gate)

The residual feeds the selection logit, so it must be a deterministic function of the CANONICAL history —
invariant under (a) child-order permutation and (b) leaf/node relabel — else the forward `q(c|H)` and reverse
`q(c'|H')` featurise the corresponding candidate differently and silently break the MH ratio (flux/DB is
provably blind to this — memory `flux-db-blind-to-selection-potential`). The invariance UNIT test is the gate.

Canonicality holds because: the per-leaf embedding reads ONLY that leaf's ungapped `SymIndex[]` (no node id,
no child order, no branch-key order); the subtree aggregation is a MEAN over the leaf SET (order-free); and
the Float64 summation is made **bit-stable** by sorting per-leaf embeddings by the **residue string** (a
relabel-invariant key) before accumulating. DB-safe for ANY params by the Extension-I firewall — this is the
*reattach* residual, which rides the MTM selection; it needs NO explicit Hastings density (unlike a source-node
or move-type head).

**Landmine (rejected, not deferred):** GAPPED-MSA-row input. Column identity + gap pattern are
alignment-state-dependent, not relabel/child-order invariant ⇒ would break canonicality. The encoder reads
`history.seqs` (ungapped) exclusively. `isValidHistory` guarantees `seqs.keys()` == the leaf set.

## 3. The blocking defect the adversarial pass caught — `sym % Din`

`history.seqs` can carry **wildcard/ambiguity indices `sym >= Din`** (the `observedSym = sym % alphabet.length`
convention, `ts/sequence.ts:283`; `ts/msa.ts:184`; the documented RASER leaf-broadcast landmine in CLAUDE.md).
Indexing the SSM projections `Win/WDelta/WB/WC[·*Din + sym]` with a RAW `sym` gives either a true out-of-bounds
read (`undefined → NaN`; the `H_MAX` clamp does NOT rescue — `Math.sign(NaN)*1e30 = NaN`) or a silent wrong-row
read. The boundary `isFinite?x:0` sanitiser then masks a wholesale-corrupted embedding to zeros — a silent
wrong-but-finite result that can differ fwd vs rev and break DB on any dataset with ambiguity codes.

**FIX (folded into the spec):** apply `const symM = sym % P.Din` before EVERY projection index; assert `sym` is
a non-negative integer at first use; add a forward-pass test feeding `sym == Din` and `sym > Din` and asserting
finite output equal to the `sym % Din` result. This is the observedSym convention the rest of the kernel uses.

## 4. The recurrence (v1, pinned)

Hyperparameters: `Dm = 4` (model width), `N = 4` (state dim), `De = 4·Dm = 16` per-row embedding
`[yMeanF | yEndF | yMeanB | yEndB]`. `Din` = alphabet size (read at construction; alphabet-agnostic). Master
seed `SSM_SEED = 0x5A11`. Separate fwd/bwd params, concatenated.

Per token `x_t` (one-hot residue, folded `symM = sym % Din`): `u_t = Win·x`, `Δ_t = softplus(WΔ·x + bΔ)`,
`B_t = WB·x`, `C_t = WC·x`; diagonal `A = -exp(logA) < 0` ⇒ `Ābar = exp(Δ·A) ∈ (0,1]` (contraction ⇒ bounded
state, no log-space); `Bbar = Δ·B`; `h_{c,n} = Ābar·h_{c,n} + Bbar·u_c`; `y_c = Σ_n C_n·h_{c,n} + D_c·u_c`.
Forward pass over t, backward over reversed t, each pooled to `(mean_t y, y_last)`. Init: Glorot `1/Din`-scaled
Gaussians (unit-variance drive, alphabet-agnostic), `bΔ = log(e-1)` (Mamba dt-bias), `logA[c,n] = log(n+1)`
(S4D-real), `D = 1`. `softplus(z) = max(z,0) + log1p(exp(-|z|))` → `ts/mathutil.ts` (overflow-safe).

## 5. Module + threading (see the synthesis for the full API)

- NEW `ts/nn-ssm.ts`: `initSelectiveSSM(Din) → BiSSMParams` (memoised per Din), `encodeRowSSM(SymIndex[], p) →
  number[16]`, `encodeSubtreeSSM(history, leafSet, p) → number[16]` (order-free, residue-string-sorted).
- `ts/mathutil.ts`: `softplus`.
- `ts/nn-features.ts`: export `prunedSubtreeLeafSet(tree,j,x)` (refactor `prunedSubtreeLeafCount` to call it);
  per-move `SSMContext.rowCache: Map<Node, number[]>` (encode each leaf ONCE — query subtree + all candidate
  key subtrees); `extractContextFeatures` appends the length-16 x-subtree embedding (Dctx 4→20);
  `extractCandidateFeatures` appends the length-16 candidate-region embedding (Dcand 8→24). Regions from
  `ctx.history.tree` via `prunedSubtreeLeafSet` (query `(j,x)`, key `(l,n)` — symmetric root-free).
- Schema `FEATURE_SCHEMA_VERSION` 3→4 (append-only; log `SSM_SEED` + `De` in the trajectory header).
- Cost: per-move `rowCache` bounds re-encoding; the per-candidate residue-string sort is O(T²·L·logT)
  worst-case on a caterpillar (bounded/polynomial — v1 OK). *Named optimisation:* sort by a precomputed
  per-leaf ordinal (rank distinct residue strings once per move) OR memoise per-region embeddings.

## 6. Open choice (defaulting, not blocking Ian)

- `De = 4·Dm` (mean CONCAT endpoint, both directions) over the leaner `2·Dm` mean-only. Endpoints are canonical
  (deterministic fn of the residue string) ⇒ DB-safe; richer terminal signal for free. **Defaulting to 4·Dm.**
  Leaner mean-only is a one-line change if preferred.

## 7. Named deferrals (NOT dropped)

End-to-end SSM training (hand-written VJP through the bidirectional selective recurrence); gapped-MSA-row input
(REJECTED — canonicality); larger capacity (Dm/N > 4, multi-layer, learned embedding); non-mean subtree pool;
per-row LayerNorm; routing the embedding into the source-node / move-type heads (those need their own explicit
Hastings density — outside the reattach firewall); the k-mer / Fitch / sinusoidal groups (separate appends).

## 8. LaTeX plan (nn-kernel appendix, Amendment Waiver)

Add `\subsection{Selective-SSM sequence features}` `\seclabel{nnssm}` under `\secref{nnnet}` in
`doc/tex/nn-kernel.tex`: the discretised selective recurrence, the bidirectional composition, the order-free
leaf-mean aggregation, one lemma (canonical invariance ⇒ MH-ratio preservation, referencing not editing
`\secref{pluggableattach}`/`\secref{nnresidual}`). `refs.bib`: `GuDao2023` (present), add `GuGoelRe2022` (S4),
`ZhuEtAl2024` (Vision Mamba — verify co-authors + arXiv:2401.09417), `VaswaniEtAl2017` (attention). Build must
stay warning-clean. Genomics-native bidirectional-SSM (Caduceus, Schiff et al. 2024) flagged as an alternative
citation for Ian.
