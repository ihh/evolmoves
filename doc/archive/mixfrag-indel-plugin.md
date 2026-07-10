# Plan: MixFrag indel-scoring plugin (+ composition with TKF-DP column coupling)

Companion to `doc/archive/mixfrag-indel-scoring-orientation.md` (the model handoff) and
`doc/archive/f25b-dp-column-clustering.md` (TKF-DP). MixFrag = TKF92 with the scalar
fragment-extension `r` promoted to a per-fragment categorical latent ("fragtype")
`f∈{1..F}` with weight `w_f` and extension `r_f`. Pair HMM grows from 5 states to
`3F+2`; **emissions and the substitution model are fragtype-independent**; at `F=1,
w=[1]` it is exactly TKF92.

## 1. Where it plugs into evolmoves (the load-bearing fact)

The indel likelihood is **per-branch** and **already a separable factor**:

```
makeTargetLogLikelihoodComponents → logIndel
  = Σ_branches  logPairAlignGapProb(TKF92JointPairHMM_b, pairwise_alignment_b)
    − Σ_internal (deg−1)·tkf92MarginalLengthLogProb(...)        # degree correction
```

(`ts/mcmc.ts` ~1089–1125). The substitution half is a separate per-column Felsenstein
sum. The F5.5 **likelihood-factor override registry** (#157) already exposes BOTH halves
as overridable factors — `'indel-pairhmm'` and `'substitution-felsenstein'` — applied
independently in `makeTargetLogLikelihood` (indel override ~969, sub override ~1020) and
merged across terms by `buildTargetConfig` / `validateLikelihoodOverrideOwnership`.

**So MixFrag is an `'indel-pairhmm'` factor override.** No new framework surface; it
replaces the indel block with the MixFrag computation, per branch.

## 2. Preceding infrastructure — almost all already shipped

| Needed | Status |
|---|---|
| `'indel-pairhmm'` factor override path (term `likelihoodFactorOverrides` / finalTarget `indelLogL`; merged+validated) | **shipped** (#157, #160) |
| Term spec/codec for worker transport | **shipped** (`ts/term-codec.ts`) — add a `mixfrag` variant |
| Named tempering-axes registry (MixFrag tempers on `'indel'`) | **shipped** (F5.5 A) |
| Per-rung sampled `extra` + pluggable-aware replica swap criterion | **shipped** (#147/#160) |
| SMIDE/pair-HMM routing by `S/M/I/D/E` type tag (MixFrag maps `M_f→M`, `I_f→I`, `D_f→D`) | **shipped** (the DP already routes by `PairHMMStateType`) |

Nothing new is required in the **framework** — the plugin's framework footprint is nil.
The one substantial piece of new *algorithm* code is the gap-region indel DP (§3 item 3),
because MixFrag cannot reuse TKF92's closed-form hypergeometric gap probability.

## 3. New, MixFrag-specific work

1. **LaTeX spec first** (project rule). A `main.tex` section porting `mixfrag.tex`
   (`\label{sec:mixfrag}`): the `3F+2` pair HMM, the transition-matrix construction
   rule, and the fixed-alignment fragtype marginalisation. `\cite` the MixFrag source
   (per `spec-first-cite-sources`). Propose → await approval → then code.
2. **`ts/substmodels/mixfrag.ts`** — `mixfragPairTrans(λ,μ,t,{r_f},{w_f})` → `(3F+2)²`
   log-transition matrix, built on the existing TKF91 base matrix (`buildTKF91JointMatrixLog`)
   via the construction rule (out-of-emitting `×(1−r_f)`, into-emitting `×w_g`, self-loop
   `+r_f`). Plus the state-index map `(S,M0,I0,D0,E)=(0,1,1+F,1+2F,3F+1)`.
3. **Fixed-alignment indel scorer** — `logMixFragPairGapProb(mixfrag, alignment, lenA, lenB)`:
   genuinely new, and the hard part of the plugin. TKF92's `logPairAlignGapProb` sums over
   the *unobserved indel orderings* within each gap region — the relative interleaving of
   insert- and delete-runs **and** the latent fragment boundaries inside a run — in **closed
   form** via the `₂F₁` hypergeometric (`\gapprob`, sec "Gap probabilities summed over indel
   orderings"). **MixFrag breaks that closed form:** a mixture-of-geometrics fragment-length
   law admits no hypergeometric identity. So the ordering/boundary marginalisation must be
   done by an explicit **2D forward DP per gap region** — over the `(n_del × n_ins)`
   sub-lattice the fixed alignment leaves free between two match anchors, carrying the `3F+2`
   MixFrag states (this same sweep also marginalises the fragtype labels). It is the **same
   2D-forward DP shape as SMIDE** (`smide.ts: SmideForwardMatrix`), generalised from 5 to
   `3F+2` states and run **per gap region** rather than over the whole sequence pair; the
   match columns between regions are forced single steps that glue the per-region sums. Two
   things keep it cheap in practice: (a) only each region's **total** forward probability is
   needed (no traceback), so the DP is **linear-space** — a rolling row of
   `O(min(n_del,n_ins)·(3F+2))`, not the full lattice; and (b) the match columns **pin the
   alignment tightly**, so gap regions are short and the per-region lattices stay small. An
   optimised pass should exploit (b) explicitly, but the load-bearing recurrence is the 2D
   forward. Cost `O(Σ_regions n_del·n_ins·(3F+2))` — usually cheap, but **not** the
   O(1)-per-region closed form TKF92 enjoys, and **not** the 1D walk-the-columns forward an
   earlier draft of this plan wrongly assumed. Plus the MixFrag **marginal-length** analogue
   (its own small forward over one sequence's fragment structure) for the degree correction.
4. **The plugin term** — `mixfragIndelTarget(opts)`: a `LogTargetTerm` registering the
   `'indel-pairhmm'` override = `Σ_branches logMixFragPairGapProb − Σ_internal degree`.
   v1: `{r_f,w_f}` FIXED at the trained F=2 (§5 of the orientation doc, bundled file).
   v2 (optional): sample them — a MixFrag analogue of `indelRatesPrior` (Dirichlet on
   `{w_f}` + logit slides on `{r_f}`), DB-validated by SBC like the indel-rate moves.
5. **Reduce-check (cheapest correctness gate, and the DP's main validation)** —
   `mixfragPairTrans(λ,μ,t,[r],[1])` ≡ the TKF92 5×5 transition matrix (bit-for-bit); and
   `mixfragIndelTarget(F=1)` ≡ base `logIndel` to numerical tolerance on a fixture. The
   latter is the load-bearing gate: it validates the new gap-region 2D forward against
   TKF92's hypergeometric closed form (DP vs `₂F₁` — equal in math, so agreement to ~1e-10
   confirms the ordering/boundary marginalisation is correct).
6. CLI (`--mixfrag <params.json>`), the bundled trained F=2 params, the worker spec.

**Units caveat (real).** The trained `λ,μ` are TKF rates at FastTree-`lg` branch-length
units with LG substitution; they transfer verbatim ONLY if evolmoves uses the same
time unit + Q. `{r_f},{w_f}` are dimensionless and transfer regardless — so a safe v1
samples/keeps evolmoves' own `λ,μ` and adopts only the fragtype mixture.

**Effort:** ~1.5–2 weeks. The **gap-region 2D forward DP (item 3) is the bulk of it** —
it is genuinely new code (the hypergeometric closed form does not carry over) and its
correctness is what the F=1 reduce-check gates. The rest (transition matrix + wiring +
tests) is light. Still far smaller than TKF-DP (6–8 wk) because the override registry,
tempering, and per-rung-extra infra already exist and **emissions are inherited unchanged
(only the indel DP is new)**.

## 4. Scope boundary — scoring vs proposals (the MixFrag limitation)

- **Scoring** (this plugin): the indel TARGET is MixFrag; **proposals stay TKF92** (the
  Triad-based AlignSubtree/alignNode). That is VALID M-H (proposal ≠ target; the H-R
  corrects), just possibly lower acceptance.
- **MixFrag-aware proposals** are a separate, bigger, and *limited* lift: MixFrag has
  **no WFST** (orientation doc §1) → it CANNOT build the Triad HMM (the 3-sequence node
  composition behind `alignNode`/`SamplePaths`/`SampleMidpoint`). MixFrag-aware proposals
  would be **pairwise-only** (a MixFrag pair-HMM forward+traceback ≈ `alignBranch`); the
  3-star node moves would remain TKF92-proposed. Don't promise fragtype-aware Triad moves.

## 5. Does it compose with a TKF-DP column-coupling plugin? — YES, cleanly

TKF-DP (`f25b`) is a **substitution-side** coupling: CRP cap-2 column pairing + a shared
Potts matrix `H`, overriding `'substitution-felsenstein'` with a cluster-aware sum
(singletons → `p_smarg`, pairs → `p_pmarg` over a `k²×k²` joint CTMC). Its latents are
the per-column class (marginalised) and the partition (sampled).

MixFrag overrides `'indel-pairhmm'`. **The two override ORTHOGONAL factors of the exact
factorisation** `P(history)=P_indel(A | indel)·P_sub(residues | A,tree,sub)`:

- Framework: `buildTargetConfig` merges `{indel-pairhmm: MixFrag, substitution-felsenstein:
  TKF-DP}` into one map; `validateLikelihoodOverrideOwnership` passes (different factors);
  both apply independently. **No conflict, no refactor.**
- Latents: MixFrag's fragtype (per-fragment, indel side) vs TKF-DP's class+partition
  (per-column, sub side) never share a state variable; both marginalise/sample
  independently.
- Slots: disjoint (`{r_f,w_f}` vs `column.partition`/`cluster.pottsMatrix`/`cluster.alphaZ`).
- Operators: disjoint; the runner dispatches both terms' operators.
- Tempering: separable on the named-axes registry — `'indel'` (MixFrag), `'sub'`
  (TKF-DP singletons), `'coup'` (TKF-DP Potts). Three axes, one framework.
- Shared dependence on the alignment `A`: a move that changes `A` changes both factors;
  each plugin recomputes ITS factor (transitions vs emissions — no double-counting). A
  match column feeds MixFrag (its indel transition) AND TKF-DP (its residue pair) via
  *different* factors.

**Conclusion: scoring composes cleanly with zero framework refactoring** — the
factor-override split (#157) was, in effect, designed for exactly this.

## 6. What the composition demands (and what it does NOT)

**Composing MixFrag-scoring with TKF-DP-coupling demands no refactoring** — see §5. The
only composition-level items below are TKF-DP's OWN machinery (which it needs with or
without MixFrag) plus a cache convention. NONE of this plan proposes MixFrag-driven
proposals.

> **Explicitly NOT in scope / NOT demanded: joint MixFrag-aware proposals.** This is a
> SCORING plugin — proposals stay TKF92 (§4). A *future, separate* plugin that wanted
> MixFrag to *drive* alignment proposals would hit the no-WFST/Triad wall (pairwise-only,
> or a fragtype-augmented Triad that `mixfrag.tex` says does not exist). That ceiling is
> a property of MixFrag alone; it is independent of TKF-DP and is not required by this
> plan or by the composition. (It was mis-listed here in an earlier draft as a
> "refactoring the composition demands" — it is not.)

1. **TKF-DP column-changing moves with MixFrag active.** TKF-DP needs the
   `unpair→realign→repair` decomposition (its partition `B` is sampled state coupled to
   `A`; `ais-partition-reinstantiation.md` R-1..R-5). The `realign` sub-move uses
   `AlignSubtree`+`proposeEnvCoords` (the proposed F5.5 Extension H). When MixFrag is
   also active that sub-move's TARGET simply includes the MixFrag indel factor — and its
   PROPOSAL is still TKF92-Triad (per §4). M-H stays correct; no new refactor beyond the
   Extension-H realign-anchor hook TKF-DP already requires. **MixFrag adds no sampled
   state coupled to `A`, so it does not complicate the decomposition.**
2. **Cache namespacing (convention, not refactor).** TKF-DP keys the F5.10 content cache
   per-column-pair; MixFrag would key per-branch-pairwise-alignment. Different
   namespaces — just keep the indel-override and sub-override cache keys disjoint.

## 7. Recommended sequencing

1. MixFrag scoring plugin standalone (§3), reduce-check + a Pfam held-out logL replay of
   the orientation doc's "+~9,900 nats, all indel" claim → smoke that the port matches.
2. Run it as the indel target under the existing replica machinery (it tempers on
   `'indel'`; nothing else changes).
3. Only then consider MixFrag + TKF-DP jointly — by then TKF-DP's Extension H + the
   `unpair/realign/repair` decomposition are the gating work, not MixFrag, and the
   composition is the clean factor-override merge of §5.
