# The "EvolMoves mixes topology worse than BAli-Phy" claim is a recurring false alarm (2026-09-24)

**Status: CANONICAL.** Read this before you write, repeat, or act on any claim that EvolMoves' topology
moves accept less often or mix worse than BAli-Phy's. Every older finding that makes that claim now has a
pointer at its top leading here. `CLAUDE.md` §"Recently resolved" carries the one-paragraph version.

## Verdict

Every investigation that has actually traced BAli-Phy's code and our code has found the same thing:
**the two samplers use the same algorithm, and their per-attempt topology-change rates are comparable.**
No gap in acceptance rate or in move design has ever survived inspection.

- **Same algorithm.** BAli-Phy's SPR (`sample_SPR_search_one` → `SPR_search_attachment_points`) and our
  reattach move / BMTR are both Gibbs-∝-likelihood SPR. Both enumerate every edge, score each candidate
  by the *same quantity* (the full-tree Felsenstein substitution likelihood of the carried regraft; our
  `scoreCarriedEdgeSub` is not a surrogate for it), select in proportion to the score, and marginalize the
  alignment at accept (BAli-Phy with a 3-way DP; us with AlignNodes or the deferred Rao-Blackwellized
  pendant). Sources: `baliphy-spr-proposal-2026-07-13.md`, `doc/proposals/incremental-subst-clv.md` §0.
- **Comparable per-attempt rates.** On globins, our topology-changing rate per topology *attempt* is about
  1.3–3.6%, depending on the move mix (`topology-mixing-gap-2026-07-13.md` §1,
  `baliphy-movesec-timing-2026-07-14.md`). BAli-Phy's NNI accepts about 2.6% (BB12029; its NNI statistic has
  not been audited the way SPR's has below). Its SPR figures are **not** topology-change rates (see
  mechanism 1 below).
- **The one real, measured difference is cost per attempt.** On globins BAli-Phy produces about 8× more
  RF change per *wall-second* (4.6 vs 0.59 RF/s). That is entirely runtime: BAli-Phy caches per-branch
  CLVs, so scoring a candidate costs an incremental delta, while we re-peel whole subtrees for every
  candidate (`baliphy-movesec-timing-2026-07-14.md` "ROOT CAUSE"). The fix is engineering
  (`doc/proposals/incremental-subst-clv.md`, probability-space kernels, the Rust engine in
  `doc/plans/rust-port.md`), **not** a new move or a new proposal.

Small, honest differences in proposal *shape* do exist. They are worth single-digit to tens of percent,
not multiples: an attachment temperature of β=0.1 versus BAli-Phy's 1 (β≈0.3 lifted combined topology
acceptance only from 1.32% to 1.65%), and edge-length weighting with a uniform split point versus our fixed
geometric midpoint. See `topology-mixing-gap-2026-07-13.md` §3–5. These are tuning knobs, not a gap.

## Why the claim keeps coming back: five mechanisms, each with a rule

### 1. BAli-Phy's SPR "accept rate" (`X0`) does not measure topology change
BAli-Phy's `SPR_stats` (`src/mcmc/sample-topology-SPR.cc`) records `totals[0] = success` for **every**
move that goes to its proposed state. It counts topology change separately, in a distance bin
(`counts[1+dist]`, where dist=0 means the unrooted topology is unchanged and dist=1 means it changed):

- **SPR (path)** draws its target by `delta = wrap(jump(), …)`, and delta can be 0, i.e. an attachment
  next to the prune point. **SPR (flat)** (`choose_SPR_target`) gives the two neighbouring branches
  combined weight 1 and labels them *"the same no-op attachment"*. Both then re-sample branch lengths and
  the local alignment (`sample_tri_multi`). An accepted no-op therefore counts toward `X0` without
  changing the topology.
- **SPR (all)** sets `accepted = true` when the chosen attachment is the current one (C == 0). That is why
  its `X0` was about 0.945 and had to be excluded by hand.

So the "BAli-Phy SPR accepts 22–30%" figure in `baliphy-instrumented-move-bar-bb12029.md` is the rate of
**any accepted move**, including branch-length and alignment-only changes. It was set against our
**topology-change** rate (0–1%). Those are different quantities.
**Rule:** BAli-Phy's per-attempt topology-change rate = `totals[2] / counts[0]` (the dist ≥ 1 bin over all
attempts). From the forked dump (`move, stat, accept_rate, trials`), that is
`accept_rate(X2) × trials(X2) / trials(X0)`. Never use `X0`.

### 2. A BAli-Phy "iteration" and an EvolMoves "iteration" are different units
One BAli-Phy iteration is a **full sweep**: every alignment, branch and parameter move, plus
`n_SPR_moves = round(0.5·√#branches) + 1` SPR (all) attempts, SPR (path)/(flat) attempts and NNIs. One
EvolMoves iteration is **a single proposal**, and `-t` thins by proposals. The BB12029 "lag-1 RF 0.016
vs 0.437 (~28×)" comparison (`bb12029-diagnosis-plan.md`) set one full BAli-Phy sweep against 5 of our
single moves (`baliphy-bench.sh` runs with `-t 5`). The F4.5 report's "ESS per 1,000 iterations" table
has the same flaw across tools. Its header now carries a warning, and a column spells out what one
iteration is for each tool.
**Rule:** compare tools **per topology attempt**, or **per wall-second** (RF/s, ESS/s). Never per sample,
and never per tool-defined iteration.

### 3. A per-second gap gets misread as an acceptance gap
"BAli-Phy mixes topology N× faster" is true per wall-second on globins (about 8×). But the per-attempt
rates match, so the entire factor is runtime. Improving the move cannot close it; caching and kernel
speed can.
**Rule:** break any per-second gap into (attempts/s) × (topology change per attempt) before saying
anything about moves.

### 4. Early or confounded measurements get repeated as current facts
- The BB12029 "0%" figures (June 2026) come from the June kernel and move mix. The move-bar finding itself
  notes that one of our traces was band-frozen (`ourtrace`). Later globins runs show roughly 1.3–3.6% per
  attempt, and one seed visited 21 topologies.
- The model is not matched: our TKF92 with fixed parameters versus BAli-Phy's RS07 with sampled
  parameters. The divergent-family (SYFA) marginal rankings are dominated by this confound
  (`topology-mixing-gap-2026-07-13.md` §6).
**Rule:** when you quote a number, give its date, commit, data set, model and move mix. A finding older
than the kernel changes it depends on is history, not current state.

### 5. The guards lived where later work couldn't see them
- The memories that recorded the resolution (`STOP-baliphy-is-not-magic`, `baliphy-topology-mixing`)
  were **machine-local** agent memory. They are cited from findings and proposals but are absent on at
  least one development machine, so an agent there reads only the older, alarming findings.
- Long-lived branches fork before a correction lands. For example, `fix/open-issues-2026-09` forked on
  2026-07-12, one day before the 2026-07-13/14 corrections. Work on such a branch sees only the stale
  docs.
**Rule:** the canonical statement lives **in the repo**: this file, plus the `CLAUDE.md` "Recently
resolved" entry that every session loads. Memory entries may point here but must never be the only
record.

## How to make a valid EvolMoves-vs-BAli-Phy topology comparison
1. Same data and the same substitution model. State the indel-model difference (TKF92 vs RS07) and
   whether parameters are fixed or sampled.
2. Ours: topology-changing accepts per topology attempt. Use `--diagnostics-json` `topoChanges` per move,
   not raw accept rate.
3. BAli-Phy: the dist ≥ 1 bin from `SPR_stats` (mechanism 1), per move type. Before comparing NNI, audit
   what its statistic counts, the same way.
4. Throughput: RF/s or topology ESS/s from matched wall-clock runs on an otherwise idle machine
   (`baliphy-movesec-timing-2026-07-14.md` method).
5. Report both numbers, attempts/s and change-per-attempt, with commit hashes, and link the result here.

## Open item (the check that would settle it completely)
We have not yet computed BAli-Phy's per-attempt topology-change rate from the dist ≥ 1 bin, because the
forked-BAli-Phy MoveStats dump is not on this machine. Recomputing it on BB12029 and globins (instrumented
fork `github.com/ihh/BAli-Phy`, branch `move-instrumentation`, `$BALIPHY_MOVE_STATS`) and appending the
numbers here would close the question for good. Until then, the parity rests on the algorithm identity
above and on the per-attempt figures we do have: BAli-Phy NNI 2.6% (BB12029) against our 1.1–1.4% NNI and
1.3–3.6% for all topology moves (globins). These are different families, so this is indicative, not
proof. Nothing we have measured supports a multiple-fold per-attempt gap.
