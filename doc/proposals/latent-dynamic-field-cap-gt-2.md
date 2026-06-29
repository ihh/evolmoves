# Plan: the cap>2 latent-dynamic-field covariation variant (second `CovariationModel`)

_Status: PLAN ONLY — no code, no LaTeX edits.  Written 2026-06-28 after the B-layer
(`CovariationModel`) extraction (#232) landed.  This is the design for the SECOND
covariation variant the extraction was built to host: a Dirichlet-process column clustering that
admits coevolving **groups of any size** ("the latent dynamic field"), distinct from the shipped
**cap-2 Potts** variant._

_Reference: `~/tkf-dp/psb-paper/supplement.tex` §"Dynamic latent-field variant"
(`\label{sec:dynamic-suppl}`), `math-paper/main.tex` Definition 2, and
`~/tkf-dp/src/tkfdp/generator.py`.  `git pull` `~/tkf-dp` before implementing._

---

## ⚠ RECONCILIATION UPDATE — 2026-06-29 (synced with `~/tkf-dp` dynfield, landed 2026-06-28)

`~/tkf-dp` shipped the full dynamic-latent-field implementation in a 20-commit burst on
2026-06-28 (`src/tkfdp/coupling/dynfield/`, `docs/dynfield_{math,design,class_chain,runbook}.md`,
`experiments/train_dynfield.py`, a `tests/dynfield/` suite).  Two of those commits **corrected the
model form AFTER this plan was written**, so the plan's *architecture* (three layers A/C reusable, B
new) and its *exactness conclusion* survive, but its *core emission math* (§1) and several *open
questions* (§6) are now STALE.  **Treat THIS section as authoritative where it conflicts with
§1 / §3-B / §6 below.**

### What changed (reference commits)
- `7bab9e9` — switched from "Interp 1 (mixture)" to **Interp 2 (no-self-jump CTMC)**: only real
  `θ→θ′` (θ≠θ′) transitions are jumps; self-jumps are NOT events ⇒ the per-half-edge no-jump
  probability is **state-dependent**, `β(θ_P)=exp(−ρ_chain·(1−ρ_{θ_P})·t/2)`.
- `1989c81` — **the cap-2 cherry joint needs a 4-case (jump/no-jump) decomposition, NOT the
  "leaf-at-stationary" simplification** this plan described.  The no-jump CTMC correlation between
  the two cherry leaves (through their shared unobserved parent) is the *dominant* part of the joint
  at typical Pfam branch lengths (`p_nj²≈0.45` at t=0.4) — discarding it (Form-0) is wrong.
- `bc8fd72` — a learned **global scalar field rate `ρ_chain`** (Gamma(1.5,5) prior + MH on `log`).
- `62a2354` — "drop ELBO language; shared field DP": the variant is **EXACT, not variational**, and
  the field DP is **one global DP** shared across all clusters/families.

### Corrected core emission (replaces §1's "instant re-equilibration ⇒ `CLV=∏clv`")
Per parent field `θ_P`, the cap-2 cherry joint is the 4-case sum (then averaged over `ρ_{θ_P}`):
```
P((Xi,Xj),(Yi,Yj) | ci,cj,t,θ_P) =
    β(θ_P)²          · Σ^(ci,θ_P)(Xi,Yi;t)·Σ^(cj,θ_P)(Xj,Yj;t)              [no-jump , no-jump]
  + β(θ_P)(1−β(θ_P)) · π^(ci,θ_P)(Xi)π^(cj,θ_P)(Xj)·J'^(ci,cj,θ_P)(Yi,Yj)   [no-jump , jump]
  + (1−β(θ_P))β(θ_P) · J'^(ci,cj,θ_P)(Xi,Xj)·π^(ci,θ_P)(Yi)π^(cj,θ_P)(Yj)   [jump    , no-jump]
  + (1−β(θ_P))²      · J'^(ci,cj,θ_P)(Xi,Xj)·J'^(ci,cj,θ_P)(Yi,Yj)          [jump    , jump]
```
with
- `α = exp(−ρ_chain·t/2)` (field-marginal half-edge decay),
- `Σ^(c,θ)(a,b;t) = Σ_p π^(c,θ)(p)·P^(c,θ)(p→a;t/2)·P^(c,θ)(p→b;t/2)` (no-jump cherry kernel),
- `J^(ci,cj)(a,b) = Σ_θ ρ_θ·π^(ci,θ)(a)·π^(cj,θ)(b)` (field-marginal joint; **marginal-consistent**
  `Σ_b J(a,b)=π^(ci)_marg(a)` by construction ⇒ **NO Sinkhorn**, unlike cap-2 A1),
- `J'^(ci,cj,θ_P)(a,b) = w_J(θ_P)·J(a,b) + w_π(θ_P)·π^(ci,θ_P)(a)·π^(cj,θ_P)(b)` (a real jump only
  PARTIALLY re-equilibrates, retaining `θ_P` mass), `w_J=(1−α)/(1−β(θ_P))`,
  `w_π=(α−β(θ_P))/(1−β(θ_P))`, `w_J+w_π=1`.

The clean `CLV(v,θ)=∏_s clv_s(v,θ)` field-Felsenstein is recovered only at the limits `ρ_chain→0`
(per-class GTR, field frozen) and `ρ_chain→∞` (J-tensor product); between them it is the
dominant-term-discarding error.  **Reductions are taken by `ρ_chain→0`, NOT `L=1`** (at `L=1` with
rate-1 self-jumps the residue still refreshes ⇒ covarion, not plain GTR).

### The "EXACT, not variational" conclusion SURVIVES — via a new derivation
Exactness now comes from the 4-case closed form + the **Hierarchical-Felsenstein pruning over the
lumped field alphabet** (`θ ∈ occupied-atoms ∪ {one tail block}`, exact by strong lumpability of
F81-on-DP), with per-node CLV factorising over sites *at each field value θ* (inter-leaf correlation
carried by `Σ` and `J′`) — NOT from "instant re-equilibration ⇒ memoryless".  Cost: field pruning
`O(edges·L² + edges·L·m·A²)`; the cap-2 cherry emission itself `O(K_c²·L·A⁴)` per unique branch
length.  "No `k^m`" still holds, but the post-correction cost is "competitive with Potts," not
strictly cheaper (drop the "crucial cheap-win difference from Potts" headline framing).

### Open questions (§6) — RESOLVED by the reference (only priority remains for Ian)
- **Q6.1 field selector → F81-on-DP, one GLOBAL DP** (not fixed-`L`; fixed-`L` is only a stepping
  stone = the `ρ_chain`-and-DP-frozen special case).  Lumping is EXACT (the "tail error" caveat is
  retracted).
- **Q6.2 emission → distinct per-(class,field) stationaries `π^(c,θ)`** (the `(K_c,L,A)` tensor;
  class-indexing is what lets coupled sites anti-correlate), with the 4-case `β`/`J′` **partial**
  re-equilibration — NOT the binary "resample from `f_s(·|θ′)`" this plan described.
- **Q6.3 coexistence → ship BOTH** behind one protocol + a `variant∈{pair,field}` registry +
  checkpoint `meta['coupling_variant']` dispatch; field at `m=2` is a peer (same `(A,A,A,A)` shape,
  different parameterisation), NOT bit-identical to Potts.  No Sinkhorn for the field variant.
- **Q6.4 single-family vs pooled → POOLED, full-corpus coordinate ascent (NOT SVI minibatch)**:
  shared-global `{π^(c,θ), ρ, tsb_betas, α_field, ρ_chain, π_class}` trained on a pooled
  sufficient-stat tensor; per-family Gibbs scratch `{cluster_id, cls, partner, η}` resampled each
  outer iter; the θ-trajectory is integrated out (never stored).  **This is the F2.8 (mode-a) regime.**
- **Q6.5 priority/scope** — still Ian's call (XL item, off the BEAST/RevBayes critical path).

### Increment deltas (§5) — what the reconciliation moves
- LF-1 (Ewens density), LF-2 (block-id codec), LF-5 (generic sampler), LF-6 (perf) — UNCHANGED.
- **LF-0 (LaTeX)** — rewrite to the D1–D9 outline: field-CTMC closed form, per-(c,θ) GTR, Interp-2
  `β`/`α`, `Σ`/`J`/`J′` building blocks, the 4-case central equation, corrected reductions,
  Hierarchical Felsenstein + strong lumpability, `ρ_chain` prior.
- **LF-3 (B, `blockLogLik`)** — MAJOR: port `emission.cherry_doublet_4case` (`β`/`J′`/`Σ` + 4
  einsums, `(0,2,1,3)` transpose), NOT the Form-0 `CLV=∏clv`.  SKIP Sinkhorn.  The equality gate
  must be **4-case-aware** (a Form-0 brute-force MC has the same bug) — port
  `tests/dynfield/test_math_precompute.py`.
- **LF-4 (B, field)** — REORDERED to the production form: F81-on-DP closed-form kernel + exact
  lumping + the new `ρ_chain` parameter/operator (Gamma+MH).
- **LF-7 (CLI/term/SBC)** — field slots own `{π_field (K_c,L,A), ρ/tsb_betas, α_field, ρ_chain,
  π_class}`; generative SBC must simulate **Interp-2** (real-jump-only, partial re-equilibration),
  not Form-0, or it validates the wrong model.

Direct port references: `~/tkf-dp/src/tkfdp/coupling/dynfield/{emission,dp_field,state,updates}.py`,
`docs/dynfield_math.md` §3–4, `experiments/train_dynfield.py`, `svi.py`, `partition_K.py`.

---

## 0. The headline (corrected)

The latent dynamic field is **exact and tractable at any cluster size** — its joint
multi-site phylogenetic likelihood is computable by a Felsenstein pruning whose cost is
**linear in the number of coupled sites** (`O(\text{edges}\cdot L^2 + \text{edges}\cdot L\cdot m\cdot k^2)`,
Prop "Hierarchical Felsenstein" in `supplement.tex`).  There is **no `k^m` blow-up, no Potts
partition function, no variational/composite approximation.**  This is the crucial difference from
a naïve "K-site Potts on `\mathcal A^K`" (whose generator has no usable eigendecomposition): the
latent field side-steps that entirely by introducing a small **categorical mediator** that makes
the coupled sites conditionally independent.

So the cap>2 variant is *not* "cap-2 minus exactness" — it is a different, equally-exact
likelihood that happens to scale to arbitrary groups.  EvolMoves keeps its "no composite /
pseudo-likelihood" stance.  The `CovariationModel` contract from #232 hosts it unchanged
(`blockLogLik(cols[])`, `maxBlockSize = Infinity`).

---

## 1. The model (categorical mediator + Hierarchical Felsenstein)

> ⚠ **SUPERSEDED in part** — the "instant re-equilibration ⇒ residues memoryless ⇒
> `CLV(v,θ)=∏_s clv_s(v,θ)`" mechanism described below is the **Form-0** abstraction the reference
> rejected on 2026-06-28.  Read the **Reconciliation Update** at the top of this file for the
> corrected Interp-2 (no-self-jump CTMC) + 4-case cherry emission.  The categorical-mediator framing
> and the exactness conclusion still hold; the carry/resample paragraph and the emission/cost claims
> do not.

**Categorical mediator (Prop, `supplement.tex`).**  Any pair joint `π(x,y)` factors as
`π(x,y) = Σ_h w_h a_h(x) b_h(y)` with a latent `h` rendering `x ⟂ y | h`.  The minimal `|h|` is the
**nonnegative rank** of the joint (≤ k; = 1 iff sites independent).  So "a Potts edge **is** a hidden
common cause": a categorical field of size nnrank that decouples the pair.  In cap-2, every edge is
its own ≤k-state mediator; the latent-field variant lifts the single shared field to a **whole
group**.

**Dynamic latent field (Prop "Hierarchical Felsenstein").**  A categorical field `θ(t)` evolves on
the tree as a *small reversible CTMC* (state space `θ ∈ {1,…,L}`, `L ≪ k^m`).  Each coupled site `s`
in the group evolves under the **field-conditioned** single-site generator `Q_s(θ)` between field
jumps and **instantly re-equilibrates** (resamples its residue from `f_s(·|θ')`) at each field jump.
Consequences:
- residues are conditionally independent across sites *and* memoryless across jumps given the
  `θ`-trajectory ⇒ the per-node conditional-likelihood vector factorises:
  `CLV(v,θ) = ∏_s clv_s(v,θ)`;
- the tree marginalisation is a **Felsenstein pruning over the field alphabet `θ`** with per-site
  factorised emissions — EXACT, cost linear in `m`;
- it is reversible (the `θ`-CTMC is reversible, residues conditionally independent given `θ` ⇒ gaps
  mask trivially) and **table-independent** (sites read the field, never a partner — so no per-pair
  cache, unlike cap-2's `pPmarg`).

**F81-on-DP field selector (the natural prior tie-in).**  Let `θ(t)` evolve by F81
(`Q(θ→θ') = ρ·w_{θ'}`) with `w` the **stick-breaking weights of a Dirichlet process**.  F81's
parent-independent mutation has the Ewens/CRP stationary allelic partition — the continuous-time
cousin of the HDP-HMM.  Tractability stays exact: a finite tree occupies finitely many atoms and
F81 is **strongly lumpable** onto `{occupied atoms} ∪ {one tail block}`, so the
occupied-atoms-plus-tail field Felsenstein is an exact collapse of the infinite-state recursion.
(Caveat the supplement is explicit about: *constant rate ⇔ bare-`w` jump ⇔ exact Ewens marginal*;
a per-state rate multiplier needs the rank-1 symmetric `S_{θθ'}=a_θ a_{θ'}` form to stay
reversible, and changes the marginal — pick the constant-rate form for the clean Ewens tie.)

**Carry vs. resample under a field jump (DB-critical, `supplement.tex`):** when `θ` jumps and resets
a site's generator, carrying the residue `x` is reversible *iff* the jump changes only **rate**, not
**equilibrium** (Tuffley–Steel covarion regime).  The expressive case changes the equilibrium, so
the construction **resamples** `x` from `f_s(·|θ')` — this is the "instant re-equilibration" above
and is what keeps the Hierarchical Felsenstein exact.  Implementation must honour it.

---

## 2. The three-layer factoring (recap + what's reusable)

The #232 extraction split the cap-2 implementation into three independent concerns; the latent
field reuses A and C and supplies a new B.

- **A — `PartitionPrior` (CRP / Ewens).**  `ts/cluster/cap2-crp.ts`.
  - `crpCap2LogDensity` is Ewens specialised to cap-2 (each block `(|C|−1)! = 1` ⇒ `αz^K …`).
    For general blocks the `(|b|−1)! = Γ(|b|)` factors return: restore a general Ewens density
    behind a `maxBlockSize` switch; cap-2 stays the bit-identical specialisation.
  - `sampleFullCRPBlocks` is ALREADY the general projective CRP sampler — reusable as-is.
  - **Elegant bonus:** if the field uses the F81-on-DP selector, the *partition* CRP (which columns
    coevolve) and the *field* DP (the mediator's state space) are the same Ewens object at two
    levels — the prior layer is conceptually unified, not bolted on.

- **B — `CovariationModel` / `BlockScorer` (the likelihood).**  `ts/cluster/covariation-model.ts`
  (NEW, #232), already block-shaped.  The latent field is a second implementor:
  `makeLatentFieldModel(...)` with `maxBlockSize = Infinity` and `blockLogLik = ` the Hierarchical
  Felsenstein (§1).  **No contract change** — that was the design intent of the extraction.

- **C — the generic partition sampler.**  `ts/cluster/reassign.ts` (Gibbs reassign sweep +
  born-only column-changing repair) + the `column.partition` slot codec.  Still cap-2-shaped
  (reciprocal `partner[]` / `Cap2Partition`); generalise to arbitrary blocks (§3-C).

The clean statement (unchanged): cap-2 is **model-declared** via `maxBlockSize`, not an independent
knob.  `maxBlockSize=Infinity` is what unlocks general blocks in C — *and here it is genuinely
unbounded* because the field likelihood is polynomial, not merely "allowed but intractable".

---

## 3. What each layer needs

### A — PartitionPrior (small)
1. General Ewens density `crpLogDensity(blockSizes[], αz) = K·log αz + Σ_b logΓ(|b|) + logΓ(αz) −
   logΓ(αz+M)`; keep `crpCap2LogDensity` as the verified `maxBlockSize=2` path (regression).
2. `sampleFullCRPBlocks` already general.

### B — CovariationModel (the new likelihood; exact, polynomial)
1. `makeLatentFieldModel(base, { field… }): CovariationModel`, `maxBlockSize = Infinity`.
2. `blockLogLik(cols[m])` = Hierarchical Felsenstein over the field:
   - per leaf, per site `s`, per field value `θ`: emission `clv_s(leaf, θ) = P(residue_s | θ)` from
     `f_s(·|θ)` (gaps → all-ones mask, conditional independence makes this trivial);
   - per internal node: `CLV(v,θ) = ∏_s clv_s(v,θ)`, then propagate up the **field-CTMC** branch
     transition `P_θ(t) = exp(Q_field·t)` (the `θ`-process; `L×L`, small);
   - root: `Σ_θ w_θ · CLV(root,θ)` (field stationary `w`).
   - With the F81-on-DP field: lump to occupied-atoms+tail (exact infinite collapse).  Cost
     `O(edges·L² + edges·L·m·k²)`, **linear in `m`**.
   - Reuse the existing single-site `felsenstein.ts` machinery for the per-site `clv_s`; the only
     new DP is the outer field-pruning loop.
3. `singletonLogLik(col)` = the plain single-site marginal (field integrated; a singleton is a
   1-site group ⇒ Hierarchical Felsenstein with `m=1` collapses to ordinary `ColumnLogProb`).
   `couplingExcess(C) = blockLogLik(C) − Σ singletonLogLik` unchanged; separable tempering
   (`f_sub`/`f_coupExcess`, `\secref{tkfdp-tempering}`) carries over with any-size blocks.
4. **Owns its coupling state** (the field): the field-CTMC params (`L` or DP weights `w`, rate `ρ`,
   per-field per-site emission `f_s(·|θ)`).  Generalise `PrepareScoringOpts` — the `H: number[][]`
   field (flagged in its doc-comment as the generalisation point) becomes a model-owned coupling
   slot read from `extra`, not a single Potts matrix.  The latent-field coupling state is its own
   `LogTargetTerm`-owned slot(s) with their own operators (field-CTMC rate/weights sampling, DP
   concentration) — mirrors how the cap-2 term owns `H` + `αz` + their slides.

### C — the generic partition sampler (structural refactor; **simpler than cap-2**)
The field model is *table-independent* (no `pPmarg` pair cache), and joining/leaving a block is a
clean incremental Hierarchical-Felsenstein recompute — so the general sampler is conceptually
simpler than the cap-2 pair bookkeeping.
1. **Partition codec.**  Replace reciprocal `partner[]`/`Cap2Partition` with a general block-id
   codec: a column maps to a block id `sorted(member coordKeys).join`; `partnerOf` → `membersOf`.
   The `column.partition` `StringMap` slot already stores arbitrary cluster ids; extend the pair id
   `sorted(h_i,h_j)` to `sorted(h_1,…,h_m)`.  Keep the lossless `columnCoordsKey` keying and the
   collision-safety invariant from #231 (diff over `colHash`, never `columnDataHash`).
2. **Reassign Gibbs sweep.**  free a column → weigh {start singleton, **join each existing block**
   (CRP predictive × `blockLogLik(block ∪ {col}) − blockLogLik(block)`), pair with each singleton}
   → reseat.  Standard DP reseat-one-customer Gibbs; the cap-2 sweep is the `maxBlockSize=2`
   restriction of it.
3. **Born-only column-changing repair (#231) generalises directly** — it was derived for "any
   symmetric re-draw set with held-fixed complement", not pairs specifically.  An orphaned
   persisting column in a size-`m` block becomes a member of the size-`(m−1)` block (not forced to
   singleton).  The `treesEqual` early-return guard and the DP-6b annealed melt/freeze logic carry
   over.
4. **Split/merge/swap** DP block moves (optional, mixing) — reversible MH with `blockLogLik` ratios.

---

## 4. Validation (the exactness makes the gates *equality* gates, not bias gates)

Because `blockLogLik` is EXACT, the small-cluster checks are true equality gates (the strongest
kind), not the bias-characterisation gates a surrogate would force:
1. **Exact joint-Felsenstein equality, small `m`.**  For a tiny alphabet (k=2,3) and small group
   (m=3), compute the EXACT joint by brute-force enumeration of the `k^m`-state coupled process and
   compare to the Hierarchical-Felsenstein `blockLogLik`.  They must agree to machine precision
   (the field construction is exact for any joint of nonnegative-rank ≤ L) — an equality gate, the
   analogue of DP-0's factorable-null gate.  Also gate `m=2` against the existing pair Felsenstein
   (`felsenstein-paired.ts`) for joints representable at the chosen `L`.
2. **Partition-sampler DB (exact oracle).**  Reuse `stat-tkfdp-column-changing-exact.ts` +
   `analyze-tkfdp-exact.ts` with a general partition enumerator (`enumerateCap2Partitions` →
   `enumeratePartitions`, capped at the test's small M): K chains, TV-to-`π̂` at floor,
   `maxLogPiDisagree` ≈ machine precision (true equality, since `blockLogLik` is exact).
3. **Topology co-sampling flux gate.**  `stat-tkfdp-topology-flux-db.ts` carries over (model-agnostic).
4. **Generative SBC** (DP-4b analogue): the simulator draws from the SAME exact field model the
   chain targets (simulate the `θ`-trajectory down the tree, resample residues at jumps) ⇒ SBC is
   valid (no surrogate caveat).

The #232 reusability win: gates 2–4 talk to the term + generic sampler, not to `pPmarg`/`pSmarg`,
so they validate the latent-field variant with minimal new code once C is generic.

## 5. Suggested increments (cold-start order)

- **LF-0 (LaTeX-first).**  Propose the EvolMoves appendix subsection: the categorical mediator, the
  dynamic latent field, the Hierarchical-Felsenstein recursion + cost, and (if used) the F81-on-DP
  lumpable selector.  This is new algorithm content in `main.tex` → propose, await approval.  (The
  `~/tkf-dp` supplement is the source; the EvolMoves spec must state it in EvolMoves notation and
  tie it to `\secref{tkfdp}` as the cap-`m` generalisation of the cap-2 `\secref{tkfdp-pair-ctmc}`.)
- **LF-1 (A).**  General Ewens density behind `maxBlockSize`; cap-2 bit-identical regression.
- **LF-2 (C, representation).**  General block-id codec + `membersOf`; migrate the
  `column.partition` reader/writer; cap-2 path bit-identical (migration-playbook golden).
- **LF-3 (B, the recursion).**  `makeLatentFieldModel.blockLogLik` = Hierarchical Felsenstein
  (fixed-`L` categorical field first).  Equality gate §4.1 (brute-force joint).
- **LF-4 (B, F81-on-DP field).**  Lumpable infinite-field selector; equality gate vs a large
  truncated-`L` field.  Ewens-marginal check.
- **LF-5 (C, sampler).**  Generalise reseat sweep + born-only repair to arbitrary blocks.
  Exact-oracle DB gate §4.2 with size-3 blocks.
- **LF-6 (perf).**  Rust/WASM port of the field-pruning loop (Ian-gated; far lighter than the cap-2
  pair CTMC since it is table-independent and `L`-small).
- **LF-7 (CLI + term + SBC).**  `--tkfdp-variant {pair,field}` selector (or `--sample-tkfdp-field`);
  field-coupling slots + operators; worker codec; generative SBC §4.4.

## 6. Open questions for Ian (resolve before LF-0)

> ⚠ **Q6.1–Q6.4 are now ANSWERED by the `~/tkf-dp` reference** (see the Reconciliation Update at the
> top): F81-on-DP one global DP (Q6.1); per-(class,field) `π^(c,θ)` with partial re-equilibration
> (Q6.2); ship both variants behind a registry (Q6.3); pooled full-corpus coordinate ascent (Q6.4).
> **Only Q6.5 (priority/scope) genuinely remains for Ian.**

(The old "which surrogate / is approximation acceptable" questions are GONE — it is exact.)
1. **Field selector:** fixed-`L` categorical field vs F81-on-DP infinite field (lumpable).  The DP
   form ties the mediator to the same Ewens object as the partition prior (elegant) and removes the
   `L` hyperparameter; the fixed-`L` form is simpler to ship first.  Recommend: fixed-`L` for LF-3,
   add F81-on-DP in LF-4.
2. **Field-conditioned emission `f_s(·|θ)`:** how the field modulates each site — distinct
   per-field stationaries `π(θ)` (expressive, requires resample-on-jump), or rate-only covarion
   (carry-on-jump, less expressive).  Sets the DB carry/resample handling (§1).
3. **Coexistence with cap-2 Potts:** ship the field as the single TKF-DP model (cap-2 becomes the
   `m≤2`, `L=nnrank` special case), or keep both as selectable variants?  Note the field at `m=2`
   represents the same pair-joint family as Potts (nonnegative-rank ≤ k) but is a *different
   parameterisation*, so it will not be bit-identical to `makePottsCap2Model` — it is a peer, not a
   drop-in.
4. **Single-family identifiability / F2.8:** whether field params are pooled across families
   (the `~/tkf-dp` regime) or single-family with a strong prior.
5. **Scope/priority** vs the rest of the roadmap (XL item; off the BEAST/RevBayes critical path).

## 7. One-line summary

The #232 `CovariationModel` extraction means the cap>2 latent-dynamic-field variant is a new EXACT
`blockLogLik` — a Hierarchical Felsenstein over a small categorical mediator field, linear in
cluster size, no `k^m` and no approximation — plus a generalisation of the partition sampler from
pairs to arbitrary blocks (a standard DP reseat sweep, *simpler* than cap-2 because the field model
is table-independent) plus the general Ewens density, validated by exact-equality and exact-oracle
DB gates once they point at the generic layers.
