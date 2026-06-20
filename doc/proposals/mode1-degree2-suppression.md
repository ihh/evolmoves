# Proposal: suppress degree-2 nodes in Mode-1 (undated) trees

**Status:** proposed — awaiting human sign-off.

**Two separate problems, do not conflate them.** Building the `nn` (NNI) move
surfaced TWO independent issues. This proposal addresses only the SECOND; the first
needs a different fix.

1. **NNI selection asymmetry (the balance issue).** This is a property of the
   *selection scheme*, NOT of the degree-2 root. `proposeAttachmentPoint`'s node-first
   count `(d_i−1)+(d_k−1)` (over `j`'s non-`x` neighbours) is asymmetric because a
   neighbour can be a leaf (degree 1 → 0) one way and internal (degree 3 → 2) the
   other. **Suppression does NOT fix this** — leaves stay degree-1, so node-first
   selection stays asymmetric on an all-degree-3-internal tree. The fix is a symmetric
   *selection* reparameterization: **root-first / aunt-swap** (pick a random root for
   the move, swap a node with its aunt → count `d(parent)−2`, move-invariant → ratio
   1) or edge-first (uniform internal edge × 1-of-2 rearrangements → count `2(n−3)`,
   constant). That is a separate change (the "NNI reparam" task), tracked alongside
   this one but not solved by it.

2. **Root-slides + hidden small-tree edges (this proposal).** The degree-2 root `R`
   sits *on* an unrooted internal edge, splitting it structurally (`P–R`+`R–Q`). This
   (a) hides that edge so NNI can't change a 4-leaf topology at all (verified: `nn`
   reaches 1 of 3 topologies, full SPR reaches all 3), and (b) makes root-touching
   moves produce likelihood-neutral **root-slides**.

**The fix for (2)** (Ian's call) is to **remove degree-2 nodes from the
representation** for Mode 1, rather than teach every move to see through them. Mode 1
is genuinely unrooted — TKF92 is reversible, so the likelihood doesn't see root
position — so this loses nothing but an arbitrary root placement. Mode 2 (dated) keeps
its meaningful degree-2 root (the MRCA with an age).

**How the two fixes relate.** They are orthogonal and both needed for clean NNI.
Suppression does not make selection symmetric (that's fix 1). But it is what makes the
symmetric selection *clean*: a degree-2 "knuckle" has a single child, so aunt
relationships around it are degenerate — removing knuckles makes root-first/aunt-swap
well-defined and uniform at every internal node, with no degree-2 special-casing in
the kernel. So: **suppression (here) + root-first/aunt-swap selection (separate) ⇒
symmetric, useful NNI with no count-ratio term.**

## What the recon found (file:line)

The kernel is already far more degree-agnostic than expected. **Not blockers:**
- **Tree rep** (`tree.ts`): undirected branch set; root chosen per-call as
  `max(nodes)` (Mode 1) or `tree.root` slot (Mode 2). Navigation (`Children`,
  `Parent`, `Descendants`, `degree`, postorder) imposes no degree constraint.
- **Felsenstein** (`felsenstein.ts:191-245, 284-287`): postorder over a node's
  children with `children.length` unconstrained; the root equilibrium term
  (`logPi + rootProfile`) works at any root degree. `makePeeledLogSub`
  (`felsenstein.ts:419-508`) already explicitly handles a degree-3 node `m`.
- **Newick I/O** (`tree.ts:423-581`): parser builds edges with no forced
  bifurcation; serializer emits `(c1,…,cn)name` for any child count.
- **Simulator** (`simulator.ts:384-449`): degree-agnostic BFS.
- **`proposeAttachmentPoint`** (`mcmc-runner.ts:158-189`): selects `degree ≥ 3`
  nodes — a degree-3 root is selected fine.
- **Mode-1/2 dispatch** (`tree-state.ts:183-200`): clean, via state slots
  (`isTimeTreeMode`).

**Empirically RE-SCOPED (2026-06-19) — the recon's "main blocker" was wrong:**
1. **`AlignSubtreeRecordSplits` is NOT a blocker for production callers.** The realign
   peel roots Parent/Children at the SUBTREE's `rootNode`, and `SampleSubtree` always
   returns a PERIPHERAL node (degree-1 within the subtree — trees have no cycles). With
   a peripheral root + binary tree, every node has `|sibs|≤1`, so the `|sibs|≥2` throw
   never fires — verified on 4/6/8-leaf suppressed trees, ~1600 AlignSubtree runs, zero
   throws. The throw IS reachable by an *adversarial* caller passing a non-peripheral
   (internal degree-3) root (verified: it throws); and the one-line `else if |S|=0`→`else`
   fix is INSUFFICIENT (verified — it just relocates the throw to the
   `|sibs|=1 ∧ Parent(root)=null` case). The correct general fix is a 3-star `AlignNodes`
   at the realign root — deferred (no current move needs internal-rooted realign). For
   now: an **entry guard** in `AlignSubtree` rejects a non-peripheral `rootNode` with a
   clear message + documents the invariant (option B, committed). The TKF92 indel
   likelihood perturbation from merging two branches is the accepted CK-approximation
   ([[tkf92-not-chapman-kolmogorov]]), not a blocker.
2. **Root selection = `max(nodes)`** (`history.ts:230,393,…`). After suppression
   `max` could be a leaf → a degree-1 "root". Under reversibility that is still correct,
   but pick an internal (degree-≥3) node by convention / to avoid untested leaf-root
   paths.

(Mode-2 time-valid moves at `mcmc-runner.ts:1440,1693,1847` enforce binary non-root
internals, but they're Mode-2-only and keep the dated root — **not touched**.)

## Plan (as built — CLI-level, narrow)

The application point was settled empirically. Suppressing **inside `runMCMC`** breaks
15 tests: the CALLER builds prior terms / config / captured roots against the ORIGINAL
history (referencing the root `R` and its branches), then `runMCMC` removes `R`
underneath → stale references → NaN `logHR` and `SubtreeRoot(R)` throwing. (Pure-move
tests only get hash mismatches; the move kernel itself is fine on suppressed trees —
4/6/8-leaf chains run clean.) So suppression must happen **where the history is first
created, before terms/config**. Ian's call: do it at the **CLI** (narrow), not a global
parse-level migration.

1. **`suppressDegree2Nodes` primitive** (`history.ts`, committed 77862be): merge every
   degree-2 node via `MergeBranches` (compose alignments + sum lengths); no rng,
   idempotent, preserves surviving node ids. Unit-tested.
2. **`AlignSubtree` peripheral-root guard** (committed 35eceb2): the realign peel needs
   a peripheral root; the `|sibs|≥2` throw is unreachable for `SampleSubtree` callers,
   guarded loudly for any internal-rooted caller (the 3-star-root fix deferred).
3. **CLI application** (`cli/evolmoves.ts`): suppress right after parse, before prior
   terms + time-tree setup, gated on `!opts.timeTree`. Production (CLI) un-roots Mode-1;
   Mode-2 keeps its dated root. `cli.test.ts` asserts both (test.stk root merged 7→6
   nodes; `--time-tree` keeps 7).
4. **Existing substmodels/priors tests keep their degree-2 fixtures** — they exercise
   substitution models / priors (orthogonal to topology) directly through `runMCMC`, not
   the CLI, so they are unaffected. The NNI/reattachMTM DB tests suppress their OWN
   fixtures to exercise the unrooted move.
5. **`AlignSubtreeRecordSplits` needs NO change** — the recon's "main blocker" was wrong
   (peel uses the subtree's peripheral root; verified).
6. **Then NNI as the separate "reparam" task** — symmetric root-first / aunt-swap (or
   edge-first) selection, on the now-unrooted CLI trees, with no degree-2 special-casing
   and no count ratio. This is the *balance* fix (problem 1); CLI suppression is the
   prerequisite that makes it clean.

## Posterior invariance (why this is safe)

Suppressing a degree-2 node integrates out an internal point on a branch. For
**substitution**, `exp(Qℓ_ar)·exp(Qℓ_rb) = exp(Qℓ_ab)` — exact. For **indels**,
TKF92 is reversible/CTMC-composable, so the marginal likelihood is root-invariant
(pulley principle). The equilibrium root-length prior applies at whatever internal
node we root at, and reversibility makes `likelihood × root-prior` root-invariant.
So the Mode-1 posterior is unchanged; we only drop a redundant latent root node.
**This is the one claim to double-check against the TKF92 spec before committing.**

## Risks / open questions

- **`AlignSubtreeRecordSplits` rewind** is the delicate part (alignment-move
  reversibility). Needs a careful fix + DB test, not a quick patch.
- **Existing goldens / bit-identical regressions** (e.g.
  `branch-length-migration-bit-identical`) will change if the Mode-1 init topology
  changes (degree-2 node removed) — they must be re-baselined deliberately, with the
  diff explained.
- **LaTeX**: `\tree`/`\rootnode` may want a "Mode-1 trees are unrooted" note — a
  propose-first amendment, separate from this code change.
- **I/O round-trip**: a tree read then written may come back with a different
  (canonical) root — expected and fine for unrooted Mode-1; document it.

## Scope estimate

Bounded: 2 real kernel changes (suppression at init; `AlignSubtreeRecordSplits`),
1 small change (root selection), + validation + golden re-baseline. NOT a rewrite —
the recon shows Felsenstein/IO/simulator/most moves already cope with degree-3 roots.
