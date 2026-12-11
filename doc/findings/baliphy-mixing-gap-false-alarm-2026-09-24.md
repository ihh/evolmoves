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

## Open item — CLOSED 2026-12-10, and the answer is the one above

The check this section said "would settle it completely" has been run. ✔ The instrumented fork IS on
this machine after all (`~/baliphy/inst/bin/bali-phy`, VERSION 4.2, `HEAD -> move-instrumentation`,
commit 3033caf), `$BALIPHY_MOVE_STATS` dumps correctly, and the dump is PERIODIC, so a `timeout` kill —
the usual way a fixed-wall benchmark ends — still leaves a current file. The sentence above
("not on this machine") was the only thing keeping the question open.

**Measurement.** BB12029 (12 sequences, 5339 residues), 600 s per sampler, LG08 on BOTH sides, idle box,
`scripts/aws/balibase/baliphy-bench.sh`. Both tiers' trees scored by BAli-Phy's OWN `trees-distances`.

| | EvolMoves | BAli-Phy | ratio |
|---|---|---|---|
| topology attempts | 3943 (6.55/s) | 64726 (107.9/s) | **16.5x theirs** |
| accepted topology changes | 22 | 59 | 2.7x theirs |
| accepted change per attempt | 0.56 % | 0.091 % | **6.1x OURS** |
| RF/s, whole chain | 0.093 | 0.330 | 3.5x theirs |
| all move attempts | 5715 (9.5/s) | 146000 (243/s) | 26x theirs |

**⇒ The verdict in this document is CONFIRMED by direct measurement, not merely argued from algorithm
identity. The entire per-second gap is ATTEMPT THROUGHPUT. Per attempt our move is about SIX TIMES
better.** Mechanism 3 in its purest form: stopping at "BAli-Phy made 59 topology changes to our 22"
yields a mixing-gap conclusion that the decomposition destroys.

**★ A move-MIX fact that is ours to act on, not a BAli-Phy advantage.** 53550 of BAli-Phy's 64726
topology attempts (83 %) are NNI — its cheapest topology move. Our benchmark mix sets
`--weight-nni 0` and runs the REALIGNING `nniAlign` instead, so we spend every attempt on an expensive
move. Part of the 16.5x is therefore a weighting choice we control, not engine speed. Re-running with
`--weight-nni > 0` is the obvious next measurement and has NOT been done.

**⚠ Two limits on the table, stated rather than buried.** (1) The denominators are not symmetric: our
3943 counts every topology attempt INCLUDING proposals that do not change the topology, while BAli-Phy's
X2 is already filtered to `dist >= 1`. So 0.56 % is a LOWER bound on our per-topology-proposal rate and
the 6.1x advantage is, if anything, understated. Closing this needs the `topoChanges` counter that T4.2
deferred. (2) The indel models still differ (TKF92 at fixed rates vs RS07 with sampled per-branch
rates), so this remains a joint sampler+model comparison.

**★ A SEPARATE result, independent of BAli-Phy, and the one worth acting on.** Four EvolMoves chains from
the SAME warm start (seeds 1-4, 300-600 s) ended on FOUR DIFFERENT topologies, pairwise RF 4-12 (by
`trees-distances matrix`; a 12-taxon tree has 9 internal bipartitions). Seed 1 made its last topology
change 38 % through and then held one topology for ~370 s while its logL sat flat at about -12810.
⛔ The flat logL reads like convergence and is not: four chains cannot be converged to four topologies.
This is slow topology mixing with long dwell times, measured on our own sampler with no reference to
BAli-Phy, and it is not evidence about the per-attempt comparison above.

**Bin semantics, decoded from source so nobody has to guess again** (this file's rule, re-derived
independently and found to agree): `SPR_stats` in `src/mcmc/sample-topology-SPR.cc` builds a Result of
`2+bins` slots - `counts[0]` is X0, EVERY attempt, with "success" counting a move that STAYED PUT;
`counts[1+i]` is X(1+i), the `dist == i` bin, and `dist` is only ever 0 or 1. So **X1 = topology
unchanged, X2 = topology changed**. The dump writes `accept_rate = totals[i]/counts[i]` and
`trials = counts[i]` (`src/mcmc/result.cc`).
⚠ **NNI uses a DIFFERENT convention and must not be read the same way**: `sample-topology-NNI.cc` builds
`Result(2)` whose `totals[1]` is the mean BRANCH LENGTH before accepted swaps, so NNI's X1 is a length,
not a bin. Read NNI from X0 and never sum it into an SPR distance total.
