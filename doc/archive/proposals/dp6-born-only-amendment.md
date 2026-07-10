# Proposed amendment: born-only column-changing repair (`\secref{tkfdp-column-changing}`)

**Status: PROPOSED — awaiting approval. No `main.tex` or kernel edits until approved.**

## Summary

Change the DP-6 column-changing repair from **region-based** (unseat *every* column in the
realigned region `𝒲`, re-draw all of them) to **born-only** (keep persisting columns' Dirichlet-
process keys; unseat only the columns the move *destroys*; the repair seats only the columns the
move *creates*). DB-equivalent, but leaner and generative-faithful, and **necessary** for topology
co-sampling (where `𝒲` = whole sequence, so region-based re-draws the entire partition every move).

## Rationale

1. **Generative faithfulness.** A column's coevolution key is drawn i.i.d. at the column's *birth*
   and persists for its lifetime. A move that leaves a column's content intact should leave its key
   intact. Region-based gratuitously re-draws unchanged columns' keys, dissolving good couplings.
2. **The 1.56× skew was a different bug.** The earlier "hash-diff" attempt broke not because it
   kept persisting keys, but because it *re-seated orphaned partners* (drew them new keys when their
   partner died). Born-only does NOT do that: an orphaned persisting column keeps its key and
   becomes a singleton. (Memory: [[tkfdp-column-changing-repair-region-W]].)
3. **Essential for topology (`#230`).** For a topology change `𝒲` is the whole sequence, so
   region-based unseats EVERY column → re-draws the entire partition from the prior every move →
   discards all coevolution → ~0 acceptance. Born-only re-draws only the columns the move created,
   leaving the rest of the partition intact → topology co-sampling can actually mix.
4. **Simpler wiring.** Born-only is a content-hash diff of `H` vs `H'` (created/destroyed/persisting);
   the realigned NODE-set region no longer needs threading kernel→hook.

## Why it is detailed-balanced (the same proof as region-based, different held-fixed set)

The CRP prior cancels for **any** re-draw set `S` chosen symmetrically with its complement held
fixed: `P_CRP(C')/P_CRP(C) = P_CRP(S' | complement)/P_CRP(S | complement)`, and the apex proposal
ratio is its inverse. Region-based takes `complement` = columns outside the region. Born-only takes
`complement` = **persisting** columns (present in both `A` and `A'`, keys carried over unchanged) and
`S` = **created** columns (`hashes(H')∖hashes(H)`); the reverse's `S` = **destroyed**
(`hashes(H)∖hashes(H')`). The persisting partition `C_red` (pairs with both members persisting
survive; a pair with a destroyed member re-singletons its surviving member) is identical computed
from `C` or `C'`, so the complement's keys match forward/reverse and the cancellation holds. The
coupling-excess correction `(1/T_coup)·[fCoupExcess(H',C') − fCoupExcess(H,C)]` is unchanged
(it already recomputes the full likelihood, incl. persisting pairs whose `pPmarg` shifts under a new
tree). The accept equations eq:tkfdp-column-changing-accept and eq:tkfdp-annealed-R are unchanged in
FORM — only the definitions of `𝒲`, `C_red`, and `Q_rep` change.

## Exact passages to amend + proposed new text

### (1) "Unpair" paragraph (currently ~line 6301)

QUOTE (current):
> A stochastic realignment can keep or destroy any given column, so the columns it will invalidate
> are not known in advance; only the perturbed *region* `𝒲` is (for a topology change, `𝒲` is
> generally the whole sequence). The forward move deterministically removes every coupling edge of
> `C` both of whose columns lie in `𝒲`, reducing `C` to `C_red` in which every column of `𝒲` is
> *unseated*: its Dirichlet-process key is withdrawn, to be redrawn by the repair. This is a
> deterministic map (no proposal density); the same reduction defines the reverse move's
> intermediate state.

PROPOSED (new):
> A column's coevolution key is drawn i.i.d. at the column's birth and persists for its lifetime, so
> the unpairing is by column *identity*, not by region. Write the post-realignment columns as the
> disjoint union of those that *persist* (present, with identical residues, in both `A` and `A'`),
> those the realignment *destroys* (in `A`, not `A'`), and those it *creates* (in `A'`, not `A`).
> The reduced partition `C_red` keeps every persisting column's key: a coupling edge survives iff
> *both* its columns persist; an edge with a destroyed endpoint re-singletons its surviving
> (persisting) endpoint; destroyed columns' keys are withdrawn. This is a deterministic map (no
> proposal density), symmetric under the move's reverse (created and destroyed swap; persisting is
> shared), and leaves the persisting couplings — the bulk of the coevolution structure — untouched.

### (2) "Repair" paragraph (currently ~line 6349, "propose the region's couplings")

QUOTE (current): "On the realigned columns of `𝒲`, propose new couplings … seat the `𝒲` columns
from the CRP predictive conditional on the partition outside `𝒲` …"

PROPOSED: "On the *created* columns, propose new couplings `C'_created ∼ Q_rep(· | H', C_red)` …
seat the created columns from the CRP predictive conditional on `C_red` (the persisting partition)
…" (the rest of the paragraph, incl. eq:tkfdp-column-changing-accept, is unchanged: `Q_rep` = the
CRP prior draw, the prior cancels).

### (3) "Why the prior cancels" paragraph (currently ~line 6373)

Replace "outside `𝒲`" / "the `𝒲` columns" with "the persisting columns" / "the created columns";
the chain-rule cancellation argument is verbatim with `complement = persisting` (projectivity of
the CRP makes the persisting marginal identical forward/reverse).

### (4) "Annealed repair" paragraphs (currently ~line 6392, eq:tkfdp-annealed-R)

The ladder anneals only the *changed* columns: the up-pass MELTS the *destroyed* columns' couplings
under `A`; the apex realigns and draws the *created* columns from the CRP prior; the down-pass
FREEZES the *created* columns under `A'`. Persisting couplings are not melted. eq:tkfdp-annealed-R is
unchanged in form (`f_β` over the annealed columns); replace "the region couplings
`C_𝒲`" with "the created/destroyed columns' couplings", and note the up-pass acts on destroyed
columns, the down-pass on created columns.

## Downstream impact (TS + tests; after LaTeX approval)

- `ts/cluster/reassign.ts`: `reduceToCred` → compute created/destroyed/persisting by content-hash
  diff of `H` vs `H'` (drop `inRegion`/node-set region); `C_red` = persisting partition (= what
  `reassignBookkeeping` already builds: drop dead, re-singleton orphans). `apexCredDraw` seats the
  CREATED columns. `repairBookkeeping` / `annealedRepairBookkeeping` drop the `region: Set<Node>`
  param (or ignore it). DP-6b up-pass melts destroyed columns, down-pass freezes created.
- `ts/cluster/column-crp.ts` / `ts/priors.ts` / `ts/mcmc-runner.ts`: the `realignedRegion` thread to
  `onHistoryProposed` becomes unnecessary (the hook diffs the histories itself) — simplify or keep
  the arg ignored. The pinned-realign (S-1) path is unaffected (it's partition-preserving anyway).
- **Re-validate** on the exact oracle (the DP-6a + DP-6b gates) — born-only must match exact π̂ to
  the n=0 baseline floor (the derivation says it will; we re-gate given the derivation-vs-gate gap
  seen this session). Then the topology task (#230) builds on it.
- n=0 born-only is NOT bit-identical to the old region-based n=0 (different re-draw set) — the
  existing n=0-equivalence unit test (annealedRepairBookkeeping n=0 ≡ repairBookkeeping) STAYS valid
  (both born-only), but the golden TV from the region-based gates is superseded.
