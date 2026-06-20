# Plan: restore the alignment-MARGINAL multi-length SPR move, remove the alignment-SAMPLING version, then apples-to-apples vs bali-phy

Recorded 2026-06-19 at the user's explicit direction.  Execute faithfully, in order.

## Background (the mistake this plan corrects)
- bali-phy's topology move **`sample_SPR_search_one`** (`~/baliphy/src/mcmc/sample-topology-SPR.cc`): for each candidate
  attachment branch it samples ONE length (`get_spr_attachment_points`: home = current fraction `L0a/(L0a+L0b)` line 826,
  others = `uniform()` line 831) and scores each by the **exact sum-over-pendant-alignment marginal**
  (`SPR_search_attachment_points` → `pr_sum_out_A`, line 1487), then selects ∝ that marginal (`choose_MH`, line 1513).
- The agent earlier **incorrectly** told the user bali-phy was NOT doing the sum-over-alignment marginal.  As a result we
  built the **alignment-SAMPLING version** (`gibbsSPRMove` / `gibbsCandidateWeight`, `ts/mcmc-runner.ts`): weight
  `W = π(H'_b)/q^F` that conditions on ONE *sampled* pendant alignment (`logProbSplit`) and **discards** the marginal.
- EvolMoves **already computes** the sum-over-pendant-alignment marginal: `SplitAndAlign` (`ts/mcmc.ts:1477`) returns
  `logAlignMarginal` via `AlignNodes` → `getLogForward` (`ts/mcmc.ts:641, 1497`), but every SPR consumer discards it
  (`_logAlignMarginal` at `ts/mcmc.ts:1546, 1574, 1954`).
- We had a move/scorer that used the marginal; it was abandoned for the π/q sampling version (tasks #81/#82, memory
  `gibbsspr-piq-already-marginal`).  This plan restores the marginal version and removes the sampling version.

## Steps (in order)
1. **Git archaeology (past 72h).** Review every commit; summarise new moves/functions and whether they drifted.
   Specifically trace what happened to the alignment-marginal SPR scorer (#81 getLogForward thread, #82 "dedicated
   marginal scorer") — find the commit where it was replaced by the π/q alignment-sampling weight, and why.
2. **Restore/build the alignment-marginal multi-length SPR move** — samples a length per candidate, scores each by the
   `logAlignMarginal` forward DP sum (NOT π/q), selects ∝ marginal.  **Mode 1 AND Mode 2.**
3. **Remove the alignment-sampling (π/q) version** from code AND LaTeX.  LaTeX edits are propose-first per CLAUDE.md
   (`doc/tex/main.tex` is the spec — written proposal, await approval, then edit, then code).  Do this only after the
   marginal version is validated, so we never leave the kernel without a topology move.
4. **Apples-to-apples breakdown** — a single *equilibrated* topology-changing move, bali-phy vs the restored marginal
   move, step-by-step, WITH code references, confirmed to be the same kind of move.

## Step 1 archaeology findings (2026-06-19)
The marginal move was never abandoned by deletion — it was **never finished**.  Timeline (all 2026-06-15):
- `c517dff` 21:45 — threaded `logAlignMarginal` (= `getLogForward` Forward sum over the pendant alignment) out of
  `AlignNodes`/`SplitAndAlign`.  This is the marginal plumbing; it still exists (`ts/mcmc.ts:641,1497,1499`).
- `5aeaefc`/`7a55ebc`/`34cae24` 22:05–22:12 — "keystone" claim: π/q^F is *already* the alignment-marginal ⇒ "no dedicated
  marginal scorer needed".
- `f72c911` 23:33 — implemented `gibbsSPRMove` with the **π/q^F sampling weight** (`logProbSplit`), discarding
  `logAlignMarginal`.  `ac4fa78` 23:41 wired it into runner+CLI.
- Everything since (SlideNode family `56d7729`; time-valid Mode-2 slides `cac8113`/`7d54332`/`940d83a`/`efed83e`) inherited
  the π/q sampling weight (`SlicedSlideNodeAlign` is "reach-d gibbsSPR"; the Mode-2 MTM is "gibbsSPR-in-Mode-2").
- **Why the keystone is not apples-to-apples with bali-phy:** π/q^F marginalises ONLY the pendant alignment φ_mx, while
  still SAMPLING the auxiliary paths (`logProbSampledPaths`) → it conditions on sampled auxiliary state.  bali-phy's
  `pr_sum_out_A` is an explicit DP sum.  So restoring the explicit-marginal scorer (select ∝ `logAlignMarginal`) is the
  real apples-to-apples, and is a small change on top of existing plumbing.

## Step 2 design — what the marginal rewrite actually requires (2026-06-19, grounded in code)
EvolMoves's `SplitAndAlign` (`ts/mcmc.ts:1492`) = `SampleMidpoint` + `AlignNodes`:
- `SampleMidpoint` (`ts/mcmc.ts:425`): `fwd = new TriadForwardMatrix(elimHMM, StripPath(phi_ln)); fwd.traceback(rng)` —
  **samples the m-attribution** of the (l,n) indels (which gaps fall l–m vs m–n).  This is the sampled column
  structure of node m.  `TriadForwardMatrix` has only `.traceback()` (`ts/tkf.ts:1609`) — **no `.getLogForward()`**, so
  the midpoint marginal is not even computed today.
- `AlignNodes` (`ts/mcmc.ts:641`): samples the (m,x) pendant but already returns `logAlignMarginal` = its Forward total.

The pendant marginal is **nested inside** the m-attribution sum (the pendant aligns to m's profile, whose columns ARE the
m-attribution).  So the exact attachment marginal is `Σ_{m-attr} P(m-attr|l,n)·pendant_marg(m-attr)` — bali-phy computes
this as ONE combined DP (`pr_sum_out_A_tri`).  Matching it = a **combined attachment-marginal DP** (weave the pendant
Forward into the triad Forward), NOT a one-line swap.  Pieces needed:
1. add `TriadForwardMatrix.getLogForward()` (Forward total; mirror `SmideForwardMatrix`),
2. a combined DP that, per triad cell, folds in the pendant Forward marginal, returning the attachment marginal `M_b`,
3. rewrite the PGAG candidate weight to `W_b = M_b·ℓ_ln / p_2` (no `h_1` sampled-density term),
4. Mode-2 variant (derived lengths, same `M_b`).
This needs a `\secref{pgag}` LaTeX amendment FIRST (propose-first), then code, then DB-validate, then remove the π/q
version (step 3).

## CORRECTION (2026-06-19): the move was found — it's `gibbsSPRMove`
Earlier I wrongly said "the marginal move was never built, only plumbing."  Wrong framing.  The MOVE exists and is
committed: `gibbsSPRMove` (`ts/mcmc-runner.ts:2282`), default-off (`--weight-gibbs-spr`).  It is the "~40× DP"
multiple-try SPR (scores every branch → ~2|B′|≈42 Forward DPs/move, proposal §5) — the version IH remembers.  Per
`doc/proposals/gibbs-spr.md §9`, the design had two weight variants: **sampled-alignment (cheap, IH-approved 2026-06-16)**
vs **alignment-marginal (`getLogForward`, "better mixing")**.  We shipped the SAMPLED weight; the MARGINAL weight is the
road not taken.  The "40×/1000× slower" cost claim that drove that choice was RETRACTED and is bogus — bali-phy's
`sample_SPR_search_one` also scores every attachment (~|B| evals), so the move is comparable cost, not 40× worse.

⇒ Step 2 is NOT "build a new move."  It is: **swap `gibbsCandidateWeight`'s per-candidate weight from the sampled `π/q`
to the exact alignment-marginal** (the combined attachment-marginal DP, since bare `getLogForward` is the wrong marginal
per the keystone and the midpoint is still sampled), keeping the `gibbsSPRMove` MTM structure.  Mode 1 then Mode 2.

## Archaeology of the "log-Forward exposure" (2026-06-19, IH-prompted)
IH recalled deciding that AlignNodes/AlignNodesProb/SplitAndAlign/SplitAndAlignProb should EXPOSE their computed
log-Forward (marginal) to callers, and that it's gone.  Verdict after full git+transcript search:
- **Discussed heavily** (transcript 88ab5d87, 06-06→06-19): `getLogForward` 1758×, `SplitAndAlignProb` 1830×,
  `AlignNodesProb` 1720×, "Forward total" 543×.
- **Code: done for 2 of 4, STILL LIVE.** `AlignNodes` (`ts/mcmc.ts:641,645`) and `SplitAndAlign` (`:1499`) return the
  Forward total (c517dff / task #81, whose title names only those two).  `logAlignNodesProb`/`logSplitAndAlignProb`
  return a single `Real` — never exposed.
- **LaTeX: never, for any of the 4.**  `git log --all -G '\Return.*forwardlikelihood'` and `-G '\Return.*h_2|\Ensure.*forward'`
  on `doc/tex/main.tex` are EMPTY across all refs+reflog.  c517dff touched only `ts/mcmc.ts`.  `AlignNodesProb`'s
  `h_2←\forwardlikelihood(F)` is a pre-existing internal normaliser (782cbbb/6ed7b54), not a return.
- **Not reverted — abandoned.**  The reflog rebases/reset were cache/NNI/MEA work; the 20 dangling commits include none
  about this.  The keystone (5aeaefc, ~20 min after c517dff) declared it unnecessary, so the `*Prob` exposure + consumer
  + LaTeX were dropped mid-stream.
⇒ Recovery is constructive: finish #81 (expose from all 4) + consume in `gibbsCandidateWeight` + write the 4 `\Return`s
into the LaTeX, as part of the marginal-weight rewrite.  **Re-examine the keystone claim** (π/q already = marginal) — that
is the decision that killed the marginal direction and the crux of whether the rewrite changes behaviour.

## Guardrails (the agent keeps drifting — hold to these)
- The EvolMoves side of every comparison is the MARGINAL move (sum-over-pendant-alignment DP), never the π/q sampling move.
- Fully-equilibrated data for any numbers.
- Propose-first for any `doc/tex/` edit.
- Have an independent agent verify deliverables match this plan.
