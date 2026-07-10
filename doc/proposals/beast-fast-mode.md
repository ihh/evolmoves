# Design proposal: BEAST-compatible fast mode (fixed alignment, indels off, gaps as missing data)

**Status:** OPEN design proposal — scoping + blast radius + recommendations. Not
yet approved or implemented.
**Author:** drafted 2026-07-10.
**Scope:** a new run mode in which the alignment is held fixed, gaps are treated as
missing data, the indel likelihood is switched off, and all realigning proposals
are disabled — so that a run is a plain "fixed alignment + tree" Bayesian analysis
whose per-iteration cost approaches BEAST/RevBayes.

---

## 1. Motivation

EvolMoves's defining capability is that it **co-samples the multiple sequence
alignment jointly with the tree** under a statistical-indel (TKF92) model. That is
also its defining *cost*: every likelihood evaluation scores an indel factor per
branch, and the alignment moves run SMIDE Forward DPs. BEAST and RevBayes do
neither — they take the alignment as fixed, treat gaps as missing data, and only
do Felsenstein pruning + tree/parameter moves.

For the large community of users who *want* the standard fixed-alignment analysis
(and to make EvolMoves a drop-in for a BEAST/RevBayes workflow, per
`doc/beast-compatibility-matrix.md`), we want a mode that:

1. **Treats gaps as missing data** (sum over all states at a gapped tip → that tip
   contributes likelihood 1), exactly as BEAST/RevBayes do.
2. **Turns off the indel likelihood** — no TKF92 gap factor, no marginal-length
   correction.
3. **Makes all proposals non-realigning** — the alignment is frozen; only tree
   topology, branch lengths, and model parameters move.
4. **Runs at BEAST/RevBayes-class speed.**

Today the BEAST importer only advises zeroing the *move weights*
(`--weight-align 0 …`, `ts/io/beast-import.ts:24-29`). **That is not enough**: a
fixed-alignment run today still scores every gap under TKF92 (the indel factor is a
first-class term in the likelihood), and gaps are treated as *absence* with a
contracted subtree — not as missing data. This proposal closes that gap.

---

## 2. Background: how EvolMoves handles gaps and indels today

Three facts from the codebase drive everything below.

- **A gap is an *absence*, not missing data.** An `MSAColumn` (`ts/msa.ts:14`) is a
  `Map<Node, SeqPos>` holding *only* nodes that have a residue in that column; gap
  characters `-`/`.`/`~` parse to `-1` (`ts/iupac.ts:27,156`) and are never stored.
  `ColumnLogProb` (`ts/felsenstein.ts:369-380`) then peels over
  `SubtreeRoot(ColumnNodes(...), root, tree)` — the **minimal subtree spanning the
  present nodes** — so an absent leaf *contracts the tree* rather than contributing
  an ambiguous tip. This is the indel-model-consistent restricted Felsenstein.

- **The indel likelihood is a first-class factor.** The target
  (`makeTargetLogLikelihood`/`makeTKFLogLikelihood`, `ts/mcmc.ts:965-1153`)
  accumulates an **indel block** (`1022-1049`: per-branch `TKF92JointPairHMM` +
  `logPairAlignGapProb`, minus per-node marginal-length terms) and a
  **substitution block** (`1050-1147`: `BuildMSA` → `precomputeFelsensteinParams`
  → per-column `ColumnLogProb`). The clean split is
  `makeTKFLogLikelihoodComponents` → `computeLogIndel` (`1190-1209`) +
  `computeLogSub` (`1241-1249`). **`computeLogSub` is exactly the BEAST-equivalent
  core** (`Σ_columns ColumnLogProb`).

- **The "sum over all states = likelihood 1" machinery already exists.** In
  `computeFelsensteinMatrix` (`ts/felsenstein.ts:273-337`): a node *not* in the
  column's residues is initialised to log-1 across all states (line 282) — i.e.
  fully ambiguous, summed out — which is exactly BEAST's missing-data treatment,
  and is what every **internal** node already gets. IUPAC wildcards (`N`/`X`/`?`)
  already light up multi-state leaf vectors via `buildObservationMap`
  (`21-34`) + `extendedObservedAlphabet`. A full `?` already means "any state".

The upshot: **the missing-data kernel path exists; we are not missing math.** We
are missing (a) a seam to zero the indel factor, and (b) a column-construction
variant that presents gapped leaves as summed-out observations on the *full* tree
rather than absences on a contracted subtree.

---

## 3. The three orthogonal changes

### (a) Turn the indel factor off — *trivial, seam exists*

The `indel-pairhmm` factor override already "replaces the entire base indel block"
(`ts/mcmc.ts:1022-1026`, override machinery `806-928`, registered via
`finalTargetToFactorOverrides`). Two clean options:

- **Preferred:** add `TargetConfig.indelOff?: boolean` (`TargetConfig` ~`ts/mcmc.ts:841-850`)
  that skips lines `1022-1049` entirely. This also skips *building* a
  `TKF92JointPairHMM` per branch — so the cost genuinely vanishes, not just its
  contribution.
- Alternative: supply an `indelLogL: () => 0` override. Trivially
  temperature-safe (consistent with the `invT_indel` convention at `1024`), but
  still constructs the per-branch HMM unless short-circuited.

Recommend the `indelOff` config flag for the cost win.

### (b) Gaps as missing data — *the one genuinely new piece*

This is a **data-representation change, not a kernel change.** Build fixed columns
in which each `msaColumn` includes **all leaves** (gapped leaves omitted from
`colResidues` only), so that:

- line 282 gives each gapped leaf an all-ones (summed-out) vector,
- line 295 (`if (!msaColumn.has(node)) continue;`) keeps it in the traversal,
- the peel root becomes the **full tree root** at every column (not a contracted
  subtree).

Two implementation routes:

1. **A missing-data column builder** — a variant of `BuildMSA`/`ColumnResidues`
   that emits full-node, root-spanning columns from the fixed input alignment,
   gated on the mode. Cleanest; keeps the existing indel-path column builder
   untouched.
2. **Map `-` → the IUPAC wildcard symbol** at parse time (mode-gated) so the
   existing degenerate-tip path fires and each gap becomes an all-states leaf.
   Smaller diff, but conflates "gap" and "unknown residue" in the data model and
   risks leaking into non-BEAST-mode paths — prefer route 1.

**Critical:** this representation must **bypass** the `SubtreeRoot` contraction
(the entire point of the current representation). BEAST-mode wants columns whose
`ColumnNodes` include the root. Gate the builder strictly on the mode so the indel
path is never fed these columns.

### (c) Disable realigning moves — *scaffold exists; new disabled set*

`ts/mcmc-runner.ts` already classifies every `MoveType` (enum `767-796`;
effect-class selectors `1416-1451`). The fixed-alignment substitution plugins
(`--sample-cat`, `--sample-site-omega`, `--sample-raser-persite`,
`--branch-site-omega`) already zero the realigning + topology moves in
`ts/run-analysis.ts:192-306` — **this is the exact template.** BEAST-mode differs
in one way: it should **keep the non-realigning topology moves** (BEAST *does*
search topology), disabling only the realigning subset.

| Move(s) | Realigning? | BEAST-mode |
|---|---|---|
| `alignSubtree`, `alignBranch`, `alignNode`, `alignBranchFull`, `alignNodeFull` (`ALIGNMENT_MOVES`) | Yes | **disable** |
| `pruneGraftAlign`, `nniAlign`, `slideNodeAlign`, `reattachMtm`, `batchReattach`, `timeValidSlideMtm`, `tkfdpTopology` | Yes (topology + realign) | **disable** |
| `pruneGraft` (carried-homology SPR, `mcmc-runner.ts:503-505`), `nni`, `slideNode`, `timeValidSlide` | No | **keep** (BEAST tree search) |
| `treeScale`, `branchSlide` (`MODE1_BRANCH_LENGTH_MOVES`) | No | **keep** |
| `termOperator` (GTR/Γ/clock/tree-prior params) | No | **keep** |

The disabled set = `ALIGNMENT_MOVES` ∪ {realigning topology moves}. A BEAST-mode
block slots into `ts/run-analysis.ts:173-190` right beside the existing plugin
blocks, with a stderr note.

---

## 4. Blast radius, by area

| Area | File(s) | Change | Size |
|---|---|---|---|
| Likelihood: indel off | `ts/mcmc.ts` (`TargetConfig` ~841-850, indel block 1022-1049) | new `indelOff` config, guarded skip | small |
| Likelihood: missing-data columns | `ts/felsenstein.ts` (already supports it), a new column builder near `BuildMSA` / `msa.ts` | new mode-gated builder emitting full-node columns | **medium (the real work)** |
| Move forcing | `ts/run-analysis.ts:173-306` (+ mirror at `ts/cli/evolmoves.ts:2458-2471`) | new disabled-set block | small (copy of `--sample-cat`) |
| Config plumbing | `ts/mcmc-runner.ts` (`MCMCConfig` ~954), `ts/priors.ts:60` | thread a `beastMode`/`fixedAlignment` flag | small |
| CLI flag | `ts/options-spec.ts` (shape like `--gtr` at 158), `ts/cli/evolmoves.ts` (implication note pattern 710-732) | one boolean flag | small |
| Docs | `doc/beast-compatibility-matrix.md`, `README.md`, CLI help | announce the mode | small |

**Not touched:** the Felsenstein kernel, the pruning recurrence, WASM/WGSL tiers
(they compute `computeLogSub` already), the substitution models, the tree priors.
All of those work unchanged on the missing-data columns.

---

## 5. Correctness subtleties (the risks)

1. **Gap semantics are load-bearing.** Every likelihood, move, and the indel
   factor assume gap = absence + contracted subtree. Missing-data columns are a
   *parallel* representation — do **not** retrofit them onto the indel path. Gate
   the column builder on the mode.

2. **Non-realigning topology moves are the highest-risk integration point.**
   `pruneGraft` (carried-homology) and `nni` manipulate the `History`'s per-branch
   pairwise alignments and internal `seqLen`s, and their Hastings ratios /
   internal-length bookkeeping assume the indel model is *live*. With indels off
   and fixed leaf columns we must ensure these moves (a) never mutate the leaf
   columns and (b) don't feed the (disabled) indel factor. **Required validation:**
   a detailed-balance / consistency check that the tree posterior under
   indel-off + fixed leaf columns matches an independent Felsenstein-only reference
   (e.g. a small tree enumerated, or cross-checked against a known-correct
   fixed-alignment sampler). This is the make-or-break test.

3. **Branch-length moves are safe** — `treeScale`/`branchSlide` change only `Q·ℓ`
   (the substitution term), matching the existing fixed-alignment plugins.

4. **`sliceBranch` caveat (inherited):** the plugins disable `sliceBranch` because
   its peeled-likelihood fast path bypasses factor overrides
   (`ts/run-analysis.ts:202-205`). Keep it disabled in BEAST-mode unless verified
   against the missing-data path.

5. **Tempering / MC³:** the indel-off value must be consistent with the
   `invT_indel`/`invT_sub` convention (`ts/mcmc.ts:1024,1062`). `indelOff` (return
   nothing) or `indelLogL: () => 0` are both temperature-safe.

---

## 6. The speed story — what's free, and the real BEAST-parity lever

**What vanishes immediately** (with indels off + realigning moves disabled):

- The **indel factor** cost — per-branch `TKF92JointPairHMM` construction +
  `₂F₁` hypergeometric gap probabilities (`ts/mcmc.ts:1036-1039`) — gone.
- The **SMIDE Forward DP** (`ts/smide.ts`, `O(L_x·L_y·5)` per branch) — only ever
  invoked by realigning moves and PGA/reattach realign weights — never called.

The theoretical per-iteration cost then reduces to `computeLogSub` alone:
`Σ_columns` Felsenstein pruning + per-move branch-matrix exponentials. **That is
BEAST's cost profile.**

**The remaining gap to BEAST: incremental CLV caching.** EvolMoves has three
caches (persistent branch-exp cache `ts/cache/felsenstein-cache.ts`; intra-eval
column dedup `ts/cache/column-cache.ts`; cross-eval column memo
`ts/cache/column-memo.ts`). But the cross-eval memo is keyed by *all* branch
lengths + topology (`column-memo.ts:6-18`), so **any tree or branch-length move
invalidates the whole memo** — it only helps alignment moves (which are off here).

There is **no BEAST-style partial-likelihood / dirty-node CLV cache** — the thing
that lets BEAST recompute only the `O(depth)` conditional likelihood vectors on the
root-path of a changed branch and reuse the rest. Without it, a fixed-alignment
EvolMoves recomputes *all* columns' full pruning on every accepted tree/branch
move. **This is the single highest-value optional extension** and is what actually
delivers "speed approaches BEAST" past the constant-factor wins above.

Recommendation: treat the CLV cache as a **separate, follow-on** work item (it is a
substantial, correctness-critical caching refactor touching `felsenstein.ts`), not
part of the minimal correct-semantics MVP.

---

## 7. Recommendations & phasing

**Phase 1 — correct BEAST semantics (MVP).** Ship the mode with correct
likelihood/gap/move semantics, accepting the constant-factor speedups (no indel,
no realign DP) but *not* yet incremental CLV caching:
1. `TargetConfig.indelOff` seam (`ts/mcmc.ts`).
2. Missing-data column builder (route 1) gated on the mode (`felsenstein.ts`/`msa.ts`).
3. BEAST-mode move-disabling block (`ts/run-analysis.ts`, mirror in `evolmoves.ts`).
4. `--beast-mode` (or `--fixed-alignment`) CLI flag (`options-spec.ts`), threaded
   into `MCMCConfig`.
5. **The detailed-balance / Felsenstein-only reference validation** (subtlety #2).
6. Update `doc/beast-compatibility-matrix.md` (the "add `--weight-align 0 …`"
   advice becomes "add `--beast-mode`") + README + CLI help.

**Phase 2 — BEAST-class speed (optional, high value).** Incremental dirty-node CLV
cache in `felsenstein.ts`, invalidated per-node on tree/branch moves. Separate
proposal; correctness-gated by the same reference test plus a per-move CLV-reuse
equivalence check.

**Naming:** prefer `--beast-mode` as the user-facing umbrella (it forces indel-off
+ missing-data + non-realigning moves together) with the compatibility matrix
pointing at it. `--fixed-alignment` alone is ambiguous (the current fixed-alignment
plugins keep indels on).

**Open questions for the author:**
- Should `--beast-mode` also default gaps-as-missing-data on, or should
  gaps-as-missing-data be an independently-toggleable `--gaps-missing`? (Some users
  may want fixed-alignment-with-indel-scoring, which the current plugins already
  give.) Recommendation: `--beast-mode` bundles all three; expose the pieces only
  if a user asks.
- Is Phase 2 (CLV cache) in scope for the first release, or a fast-follow? The MVP
  is already a correctness + moderate-speed win; CLV caching is where the real
  engineering (and revalidation) lives.

---

## 8. Relationship to existing work

- `doc/beast-compatibility-matrix.md` — this mode is the missing piece behind the
  "to reproduce BEAST's fixed-alignment semantics" advice; once shipped, that
  advice collapses to a single flag.
- `doc/plans/compatibility-by-default.md` — the `validateComposition` layer should
  learn that `--beast-mode` is exclusive with the statistical-alignment moves and
  the indel-rate samplers.
- The fixed-alignment substitution plugins (`--sample-cat` etc.) are the wiring
  template but **not** the gap-semantics template (they keep gap = absence).
