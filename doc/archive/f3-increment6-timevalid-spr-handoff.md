# F3 increment 6 — time-valid subtree-slide (Wilson–Balding): handoff

**STATUS: DONE — the move LANDED and is DB-validated (commit `cac8113`).** The
move `tryTimeValidSlideMove` (`ts/mcmc-runner.ts`) follows this plan; the kernel
hooks (optional `t_mn` in `SampleMidpoint`/`SplitAndAlign`, `{l_mn,l_ik}` in
`pruneGraftAlignForward`) are Mode-1 bit-identical. DB test
`_stat_db_timevalid_slide` passes: max |log DB-ratio| = 0.208 over 48 reliable
(topology,alignment) cell pairs at 120k iters, 41.9% topology acceptance. One
deviation from this plan: 3 created rates (not 4) — the `(m,x)=(j,x)` edge
PERSISTS (`m=j` is reused), so its rate is preserved (re-deriving only its
length); equally DB-correct and simpler. Self-edge exclusion (forward `(i,k)`,
reverse `(l,n)`) keeps the destroyed-rate set well-defined + preserves
reversibility. The original integration plan below is retained for reference.

**Remaining (productionization, NOT done):** (1) wire `tryTimeValidSlideMove`
into the runner move-dispatch — a `BuiltinMoveType` `'timeValidSlide'`, a
`MoveWeights` entry, the dispatch switch in `runMCMC`, and the acceptance-count
struct in mcmc-runner + multichain-mcmc + replica-mcmc (mirror `spraPendantMtm`);
the move needs the UCLN `(M,σ)` — read them from the `uclnClockTerm` in
`config.priorTerms` (add a small accessor or pass via config). (2) a `--weight-
timevalid-slide` CLI flag. (3) the Wilson–Balding root case (attach above the
root, exponential age). (4) benchmark on BB12029 vs the BAli-Phy bar
([[baliphy-topology-mixing]]).

This is the Mode-2 TOPOLOGY move and the one that re-attacks BB12029 / real
divergent-protein topology mixing (see memory `baliphy-topology-mixing`).

## Spec

`doc/tex/main.tex` `\secref{timevalidspr}`, acceptance `\eqref{eq:timevalidspracc}`:

The move is EXACTLY `\prunegraftalign` (`\secref{prunegraftalign}`,
`pruneGraftAlignForward` in `ts/mcmc.ts:1798`) run under a time-valid attachment
proposal instead of the Mode-1 uniform-offset attachment. ALL of PGA's machinery
is reused verbatim — the auxiliary path sampling (`SamplePaths`), the realignment
of the moved subtree (`SplitAndAlign`), and the path-lift Hastings densities
`h1,h2,p1,p2` (which already carry the likelihood ratio via `logSplitAndAlignProb`).
Only the attachment sub-proposal changes, and with it the ONE Mode-1 factor it
contributed — the position/offset Jacobian.

Acceptance:

```
A = min(1,  (h2/h1)(p1/p2)                         # PGA path-lift, VERBATIM (carries the LL ratio)
          · |B_valid(H)| / |B_valid(H')|           # valid-edge counts (NOT symmetric → don't cancel)
          · (t_l − max(t_x,t_n)) / (t_i − max(t_x,t_k))   # height density reverse/forward (window widths)
          · P(tree',{t}') / P(tree,{t})            # tree-prior (coalescent) ratio
       )
```

The clock-prior ratio is **1** by the cancellation principle: the four created
edges `(l,m),(m,n),(m,x),(i,k)` get rates drawn from the clock prior, so each
created rate's proposal density equals its prior factor and they cancel
(symmetrically the destroyed edges cancel against the reverse draws).

## What's done (committed)

`ts/timetree/topology.ts`:
- `timeValidEdges(tree, nodeTimes, root, xAge)` → the `B_valid` set: every
  non-root edge `(parent l, child n)` with `t_l > max(xAge, t_n)`, each with its
  age window `(max(xAge,t_n), t_l)` and width.
- `sampleTimeValidAttachment(rng, edges)` → draw edge uniformly, then age
  uniformly in its window; returns `{edge, age, logDensity = −log(|edges|·width)}`.
- `timeValidAttachmentLogDensity(edges, chosen)` → the same density, for the
  reverse-move term.

These give `|B_valid|` and the window widths for BOTH the forward and reverse
attachment factors in the acceptance ratio above.

## Integration plan (the remaining work)

1. **New move `tryTimeValidSlideMove` in `ts/mcmc-runner.ts`** (sibling of
   `tryPruneGraftMove`). It is a Mode-2-only move (guard on `isTimeTreeMode`).

2. **Prune + contract** as in PGA: pick the sliding node `j` and pruned child
   `x` (the same `(i,j,k,x)` selection PGA uses), giving the contracted tree
   `T'` (i–k direct) with `x` floating. Compute `xAge = nodeTimes.get(x)`.

3. **Forward attachment:** `edges = timeValidEdges(T', nodeTimes', root', xAge)`;
   `sampleTimeValidAttachment(rng, edges)` → target edge `(l,n)` + new node age
   `t_m`. Draw the four created-branch rates `ρ_{lm},ρ_{mn},ρ_{mx},ρ_{ik}` from
   the clock prior's marginal (UCLN: `exp(N(M,σ²))`; see the rate-resampling hook
   below). DERIVE the branch lengths `l_lm = ρ_lm·(t_l − t_m)`,
   `l_mx = ρ_mx·(t_m − t_x)` and pass them to `pruneGraftAlignForward` — which is
   Mode-AGNOSTIC: it only ever uses `l_lm, l_mx` as numbers. So no change to
   `pruneGraftAlignForward` itself for the m-incident edges.

4. **The branch-length GOTCHA (the crux).** `pruneGraftAlignForward` builds
   `h_prime` whose branch lengths on the UNTOUCHED edges are inherited and on the
   merged `i–k` edge are set by `MergeBranches` as the Mode-1 SUM `l_ij + l_jk`.
   In Mode 2 EVERY branch length must be the DERIVED `ρ·Δt`. So after the kernel
   returns `h_prime`, OVERRIDE `h_prime.branchLength` with
   `deriveBranchLengths(proposedExtra, h_prime.tree)` where `proposedExtra` carries
   the new `tree.nodeTimes` (j removed → m added with age `t_m`) and
   `tree.clockRates` (destroyed edges removed, the four created rates added).
   The m-incident lengths you passed in (step 3) MUST equal the derived ones — they
   will, by construction. The `i–k` rate `ρ_ik` is a fresh prior draw, so
   `l_ik = ρ_ik·(t_i − t_k)` replaces the Mode-1 sum.
   - Subtlety: `pruneGraftAlignForward` computes the path-lift densities
     (`logProbSplit`, `logProbSampledPathsPrime`, `logLHPrime`) FROM the branch
     lengths it holds. For the LL + path densities to be consistent with the
     derived lengths, the kernel must see the DERIVED `l_ik` too — so either pass
     a pre-derived `history` whose `i–k`-relevant inputs match, or refactor the
     kernel to take the merged-edge length explicitly. Cleanest: add an optional
     `mergedEdgeLength?` parameter to `pruneGraftAlignForward`/`MergeBranches`
     path so Mode 2 can inject `ρ_ik·(t_i−t_k)` instead of the sum. This is the
     one real kernel edit; keep it behind the optional param so Mode-1 PGA stays
     bit-identical (pinned by `branch-length-migration-bit-identical`).

5. **Hastings ratio.** Take PGA's `(logProbSplitPrime − logProbSplit) +
   (logProbSampledPathsPrime − logProbSampledPaths) + (logLHPrime − logLHistory)`
   (the `(h2/h1)(p1/p2)` × LL ratio, verbatim) and ADD:
   - `log|B_valid(H)| − log|B_valid(H')|` (forward valid-edge count over reverse;
     reverse = `timeValidEdges` on the PROPOSED contracted tree for the reverse
     prune of `m`),
   - `log(t_l − max(t_x,t_n)) − log(t_i − max(t_x,t_k))` (forward window width over
     reverse — note this is the RECIPROCAL of the density ratio, because the
     acceptance has reverse-density/forward-density and density = 1/width),
   - `tree-prior ratio` = `coalescentLogDensity(new) − coalescentLogDensity(old)`
     (the runner already adds `Σ term.logProb` deltas if you route this as a
     term-op; if it's a built-in, add it explicitly),
   - clock-prior ratio = 0 (cancellation).
   Double-check the SIGN of the width term against `\eqref{eq:timevalidspracc}`:
   the equation lists "height density (reverse/forward) =
   (t_l−max(t_x,t_n))/(t_i−max(t_x,t_k))" as a MULTIPLIER in A, i.e. forward
   window width over reverse window width. Match that exactly.

6. **Mode-2 slot maintenance.** Return `proposedExtra` with updated
   `tree.nodeTimes` (− j, + m@t_m) and `tree.clockRates` (− destroyed edges, +
   the four created rates). The runner's term-op accept path adopts it and the
   coalescent term reads the new times for the prior ratio automatically.

7. **Rate-resampling hook (deferred from increment 4).** Implement
   `uclnClockTerm.onHistoryProposed(oldState, proposedHistory, rng)`: for each
   branch in `proposedHistory.tree` NOT in `oldState.history.tree`, draw a rate
   `exp(M + σ·N(0,1))` and patch `tree.clockRates`; return `logHR` = (sum of
   reverse-draw log-densities of the DESTROYED branches' rates) − (sum of
   forward-draw log-densities of the CREATED rates). Under the marginal-draw =
   prior cancellation this `logHR` exactly offsets the clock-prior ratio, netting
   0 — which is WHY the clock prior drops out. Alternatively, draw the rates
   inside `tryTimeValidSlideMove` directly (simpler; the hook is only needed if
   you also want generic Mode-1 topology moves to work in Mode 2, which they
   should not). Recommend: draw in the move, skip the hook.

## Wilson–Balding root case (defer or include)

Attaching `x` ABOVE the current root (new oldest node) has an unbounded age,
drawn from an exponential above `max(t_x, t_root)` whose rate enters the height
density. `timeValidEdges` deliberately omits this. Reversibility: the move set is
still DB-correct WITHOUT the root case as long as forward and reverse are matched
(you never propose attaching above the root, and the reverse never requires it) —
i.e. restrict both directions to internal-edge attachments. This loses the
ability to change the root's age/identity via this move, but `times-only scaling`
+ `up-down` already move the root height. Start WITHOUT the root case; add it once
the internal-edge move is DB-green.

## DB test design (`_stat_timetree_timevalid_spr.test.ts`)

Mirror `_stat_db_spra_pendant_mtm` / the Mode-1 per-move DB suite:
- **Smallest non-degenerate fixture:** 4 leaves (so there's a non-trivial set of
  valid attachment edges and a real topology change), DNA, short sequences, a
  fixed-Ne coalescent + UCLN, `betaPower` free (real likelihood) OR prior-only.
- **DB ratio check:** for a forward move H→H' and its reverse H'→H, accumulate
  `max | log[ π(H')q(H'→H) / (π(H)q(H→H')) ] |` over many proposals and assert it
  is ~0 to MC tolerance (the augmented-MH involution makes this exact in
  expectation). The cleanest is the enumerated-posterior TV gate on a tiny tree
  (n=4), like `_stat_alignsubtree_mh_vs_exact`: run the chain with ONLY the
  time-valid slide (+ alignment Gibbs for the alignment dimension) and compare the
  sampled topology+time posterior to an exact/near-exact reference.
- **Cross-check** the valid-edge counts and window widths against
  `timeValidEdges` (already unit-tested) so a DB failure localizes to the
  augmented-MH wiring, not the attachment density.
- Watch the branch-length-derivation gotcha (step 4): a mismatch between the
  passed `l_lm,l_mx` and the derived lengths, or a stale Mode-1 `i–k` sum, is the
  most likely DB break.

## Why this is the payoff move

Memory `baliphy-topology-mixing`: on real divergent protein our Mode-1 topology
moves accept ~0% (SPR 0/154, SPRA 0/174, NNI 0/342) while alignment Gibbs accepts
100%. The time-valid slide proposes topology changes that are time-consistent and
whose realignment is handled by the reused PGA machinery — the hypothesis is that
clock-/time-constrained reattachment plus the better attachment density gives a
non-zero topology acceptance where uniform-offset SPRA collapses. Once DB-green,
benchmark it on BB12029 against the BAli-Phy bar.
