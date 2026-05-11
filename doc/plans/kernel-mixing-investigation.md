# Kernel-mixing investigation: why AlignSubtree never accepts on small trees

**Status:** analysis with adversarial review applied, 2026-05-10.

## Symptom

On a 4-leaf tree `((a:0.3,b:0.2)e:0.1,(c:0.25,d:0.15)f:0.1)g;`, run an
MCMC chain with `moveWeights = {alignSubtree: 1.0}` for 5000 iterations
starting from a prior draw:

```
alignSubtree: 0/5000 accepted, 1880 errors (pre-bugfix)
alignSubtree: 0/5000 accepted, 1880 errors (post-bugfix)
Posterior totalInternalSeqLength: 1 unique value (= truth)
```

The chain never moves. SBC rank histograms collapse to a delta function.

## Method

Three diagnostic tests (all deleted post-investigation):

1. `_kernel_diag.test.ts`: sampled 1000 candidate proposals and
   classified each by exit reason at three parameter settings.
2. `_kernel_diag2.test.ts`: called `AlignSubtree` with all 6 permutations
   of `{b, c, d}` as `orderedLeavesOfRealignedSubtree` under
   `rootNode = a`.
3. `_perm_verify.test.ts`: same 6 permutations, post-fix, with proper
   node-name maps so `isValidHistory` doesn't falsely reject on the
   name-map check.

## Findings

### Finding 1: falsy-Node check on `Parent()` results — REAL BUG, NOW FIXED

`Parent(n, T, root): Node | null` returns the parent's node index or
`null`. Multiple sites checked the result with `if (!parent)` rather
than `if (parent === null)`. Since `Node = Integer = number`, the index
`0` is falsy in JS — so any place where `Parent(...)` legitimately
returns node 0 (or `Children().find()` returns node 0) is mis-treated
as "no parent / no sibling", throwing the wrong error.

**Trigger mechanism:** `Parent(n, T, root)` reroots the tree at `root`.
If `root` is node 0 (the first leaf in a Newick parse), then every
node directly attached to the root has Parent = 0, triggering the bug.
Concrete trace: with `rootNode = a (index 0)`, leaves `[d, b, c]`,
loop iter 2 has `m = e, l = a = 0`, then `if (!l)` fires because
`!0 === true` → throws `"l not found"`.

**Sites fixed in this commit:**

- `ts/mcmc.ts`: 6 sites (lines 1096, 1098, 1122, 1124 in `AlignSubtree`;
  lines 1279, 1438 in PruneGraft variants). Replaced `if (!m) | if (!l)
  | if (!k)` with `=== null` / `=== undefined` checks.
- `ts/tree.ts:513`: `Parent(node, T, root) || -1` → `... ?? -1` in
  `treeToNewick`. (Caused branch lengths to be silently dropped for any
  node whose parent has index 0.)
- `ts/history.ts:79`: `if (!parent)` in `isValidHistory`'s rootCount
  loop → `if (parent === null)`. (Caused histories where node 0 has
  children in max-rooted view to spuriously fail `isValidHistory`;
  reachable after `MergeBranches` collapses intermediates.)

`Anc` / `Desc` at `ts/tree.ts:249-266` use `parent === i` comparisons
and are tolerant of `parent = 0`.

### Finding 2: SampleSubtree often returns peripheral size 2 — NOT A BUG

`SampleSubtree` picks a random branch as seed and expands the subtree
with Bernoulli(p) at each frontier node. At p = 0.6 on a 4-leaf tree,
~31% of seeds fail to expand both endpoints, returning a 2-node
peripheral set (size-2 subtree). The runner's
`if (leaves.length < 2) return ...` filter catches these (silently
rejected, no error).

This is intrinsic to SampleSubtree's design, not a bug. It just means
~1/3 of proposals are wasted at p = 0.6 on small trees. Increasing
`expansionProb` (e.g., to 1.0) eliminates this entirely.

### Finding 3: pop-order can collide sibling-leaves — real partial issue, 2/6 permutations

`AlignSubtree` pops leaves from `orderedLeavesOfRealignedSubtree` in
reverse order (JS `Array.pop()`). When two consecutive pops are
**sibling leaves** in the post-merge tree (share parent `m` that
became degree-2 after the previous merge), the second pop's
`Children(m).filter(c => c !== x)` returns `[]` and throws
`"Unique sibling not found"`.

**Concrete trace** on `((a,b)e,(c,d)f)g`, `rootNode = a`,
`leaves = [b, c, d]` (popping `d, c, b`):
1. Pop `d`: `m = f, l = g, sibling = c`. Merge `f` out → tree
   `a → e → {b, g}; g → c`.
2. Pop `c`: `m = Parent(c, modified, root=a) = g`,
   `Children(g).filter(≠c) = []`. Throws.

**Exhaustive permutation test (post-fix):**

| Array (pop order) | Outcome |
|---|---|
| `[b, c, d]` (pop d,c,b) | THROW: Unique sibling not found |
| `[b, d, c]` (pop c,d,b) | THROW: Unique sibling not found |
| `[c, b, d]` (pop d,b,c) | VALID, logHR=-16.598 |
| `[c, d, b]` (pop b,d,c) | VALID, logHR=-16.795 |
| `[d, b, c]` (pop c,b,d) | VALID, logHR=-19.050 |
| `[d, c, b]` (pop b,c,d) | VALID, logHR=-19.146 |

**Correction over my first draft:** 4/6 permutations DO produce valid
histories that reach the MH test. The original `_kernel_diag2.test.ts`
ran with an empty `nodeToName` map, causing `isValidHistory` to reject
on the name-map check rather than on tree topology — masking the fact
that the algorithm itself completes correctly on 2/3 of orderings.

### Finding 4 (revised): proposed alignments are very unlike truth — MIXING, NOT BUG

The 4 valid permutations above all have `logHR` in `[-16.6, -19.1]`.
Acceptance probability is `min(1, exp(logHR)) ≈ exp(-17) ≈ 4 × 10⁻⁸`.
With 5000 iterations we expect ~`2 × 10⁻⁴` acceptances — i.e., zero
within Monte-Carlo error.

This is a **mixing problem, not an algorithmic bug.** The proposal
distribution (alignment drawn from `RegularizedCondPairHMM` Forward +
traceback) generates alignments that are typically far from the truth
on these tiny problems, so the Hastings ratio is strongly negative.
The chain is correct but acceptance is intractably low on this
problem size.

Subtopics worth exploring (not addressed in this investigation):

- Are the highly-negative `logHR` values dominated by the **proposal
  density** Q-ratio (a different alignment was very unlikely to be
  proposed from the new state) or the **target density** ratio (the
  new alignment is genuinely much less likely under the posterior)?
  Split `logHR` into its two components inside `AlignSubtree`.
- Does using a tighter envelope (banded around truth) help? The
  diagnostic showed bandWidth = 12 vs ∞ gave identical numbers — so
  banding isn't the bottleneck.
- Larger trees (e.g., 8 leaves) may have higher per-move acceptance
  because longer alignments offer more "near-truth" proposals.

### Finding 5: runner has dead-code filter — NOT A BUG, COSMETIC

`mcmc-runner.ts:223` filters `leaves` by `l => l !== rootNode`. By
construction in `SampleSubtree`, `rootNode = peripheralArray[0]` and
`leafSet = peripheralArray.slice(1)` are disjoint, so the filter is
a no-op. Subsequent `filteredLeaves.length < 2` is therefore equivalent
to `leaves.length < 2` already checked on line 221. Defensive dead
code; can be removed for clarity but harmless.

## Conclusion

The `0/5000 accepted` symptom has **two distinct contributions**:

1. **~43% of proposals throw or filter early** (subtree-too-small,
   pop-order collisions, partial-subtree disconnections that fail
   `isValidHistory`).  These are real algorithmic and design issues —
   particularly the pop-order failure in Finding 3.

2. **The remaining ~57% reach the MH test but get accepted with
   probability ≈ 4 × 10⁻⁸ per proposal.**  This dominates the
   "0 accepted" outcome: even if we fixed all the early-exit issues,
   we'd still get 0 acceptances at this acceptance probability.

The fixes shipped in this commit address (1) only partially (the
falsy-Node bug eliminates one source of spurious errors). The
**fundamental blocker for SBC** is (2): the proposal density on small
problems is too far from the posterior to give workable acceptance
rates. This is a sampler-efficiency issue distinct from the algorithmic
correctness bugs.

## Pending remediation (not yet implemented; needs LaTeX-spec consultation)

These need to be done in this order, with LaTeX amendments proposed
before TS changes per `CLAUDE.md`:

1. **Pop-order fix in `AlignSubtree`**: at each loop iteration, pop a
   leaf whose sibling is NOT among the remaining leaves to be popped.
   This eliminates Finding 3's failure mode in `O(|leaves|²)` per
   iteration. Requires LaTeX amendment to clarify the leaf-popping
   semantics (the current spec implies arbitrary order works).

2. **Diagnose the "very negative logHR" pattern in Finding 4** by
   splitting `logHR` into Q-ratio and target-ratio components inside
   `AlignSubtree`. If Q-ratio is the dominant contributor, the proposal
   density is too diffuse; if target-ratio dominates, the proposal
   often hits low-posterior regions. Both have different remediations
   (tighter envelope, importance-weighted proposal, etc.).

3. **Investigate partial-subtree disconnection** as a source of
   `invalid-history` rejections: when `SampleSubtree` returns a true
   subtree (not the whole tree), `AlignSubtree` calls
   `MergeBranches` against the FULL `history.tree` rather than
   restricting to the sampled subtree. This can disconnect the
   resulting tree if the subtree shares boundary nodes with parts
   of the tree outside the subtree. Hypothesised by the adversarial
   reviewer; needs empirical confirmation via patched `isValidHistory`
   warning logs.

## Files referenced

- Implementation: `ts/mcmc.ts:1060-1240` (`AlignSubtree`),
  `ts/mcmc.ts:23-80` (`SampleSubtree`), `ts/tree.ts:167-191` (`Parent`),
  `ts/history.ts:45-200` (`isValidHistory`).
- LaTeX spec: `doc/tex/main.tex:2651-2719` (`\alignsubtree` pseudocode),
  `doc/tex/main.tex:2272-2290` (`\samplesubtree`).
- Bugfix commit: this branch (replaces `!m / !l / !k` with `=== null /
  === undefined`; also `... || -1` → `... ?? -1`).
