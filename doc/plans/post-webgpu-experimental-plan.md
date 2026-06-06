# Post-WebGPU experimental plan

## Context

Phase 4 of the WebGPU port closed 2026-06-06.  All seven MCMC move
types run end-to-end through `runMCMCAsync`; SMIDE Forward, banded +
local envelopes, Felsenstein, gap-block, triad transfer-build +
prefix-scan are all WGSL-accelerated.  Linear-space stochastic
Forward sampling is implemented in TS, Rust, and WGSL with
distributional-parity tests passing.  The `forwardMemoryBudget`
config field is plumbed through to all alignment-proposal kernels.

What's *not* validated yet: that any of this actually produces
correct posterior samples at protein scale, that the mixing is
acceptable, or that the alignments it produces match the
BAliBASE reference.  Those three things are the focus of this plan
in that order.

## Goals (in priority order)

1. **Verification of correctness.**  SBC + per-state DB + three-tier
   numerical parity at protein scale, with `forwardMemoryBudget`
   exercised at both ∞ and a finite cap.  No experiment in subsequent
   phases starts until these gates close.
2. **Tuning the mixing.**  Replica-ladder Phase E followups,
   move-weight LHS, adaptive operator scaling — find the
   hyperparameter setting that maximises ESS-per-second on
   representative fixtures.
3. **BAliBASE alignment accuracy.**  Run on RV11 / RV12 reference
   alignments, score SP and CS, compare to BAli-Phy / MAFFT.  This
   is the headline benchmark for the writeup.

## Hardware inventory and the default-allocation rule

| Box | GPU(s) | VRAM | Role |
|---|---|---|---|
| `lambda.biowiki.org` | 2 × RTX 2080 Ti | 11 GB each | **Default worker.**  All compute lands here unless the plan explicitly says otherwise. |
| `ada.biowiki.org` | 2 × RTX A6000 | 48 GB each | **Auxiliary worker.**  Activated only for tasks the plan flags as `[ada]`: parallel splits of long-running phases (V3, B2), or workloads whose VRAM requirement exceeds what Lambda offers (B3). |
| `macOS dev` (user's local) | Apple GPU via Metal | — | **Plans + LaTeX + writeup only.**  No compute on long-running experiments. |

**Rule.** Every task in this plan is tagged `[lambda]`, `[ada]`, or
`[macos]`.  No task is tagged "either box".  When two boxes
collaborate (V3, B2), the plan splits the work into separate tagged
sub-tasks (`[lambda]: R=500` + `[ada]: R=500`).

## Single-site-class constraint

**All experiments below use a single site class** (i.e. dense rate
matrix, no Γ-distributed rate variation or mixture-class
substitution model).  The site-class mixture machinery shipped in
`d8b3205`/`278af3c`/`971b3a8`/`e6b0f93` is backward-compatible with
the single-class path (verified by the existing tests), so no code
freeze is required — single-class is reached by setting
`nClasses = 1` (the existing default).  Multi-class adoption is
deferred until after the first BAliBASE evaluation in Phase B.

## Phase V — Verification of correctness  (~36 hr wall-clock with Ada parallel split at V3, **$0 AWS**)

Sequential mini-experiments, each unlocks the next.  All steps run
on Lambda except for the V3 parallel split (`[ada]` sub-task).

### V1. Linear-space MCMC integration check  `[lambda]`  (~30 min)

**Goal.** Confirm that setting `forwardMemoryBudget < |envelope|`
produces the same chain target as `forwardMemoryBudget = ∞`.

**Procedure.** Pick an existing 4-leaf DNA SBC config from
`ts/__tests__/_stat_sbc.test.ts` or `ts/experiments/configs/`.  Run
two SBC harnesses in parallel:

- `forwardMemoryBudget = Infinity` (current default; full-matrix
  path)
- `forwardMemoryBudget = 1024` (forces linear-space recursion at
  every alignment proposal)

R = 30 each.  Compare per-scalar rank histograms and chi² uniformity
values.  Both should agree within Monte-Carlo error
(chi² difference well under the per-replicate noise floor).

**Pass criterion (CORRECTED 2026-06-06, Lambda).** The original
"|chi²_∞ − chi²_1024| < 5" is statistically unsound for this fixture:
~half the κ=0.98 Exp-prior draws are saturated (signalGap<0), so the
truth-rank distribution is non-uniform, the one-sample uniformity χ²
grows ≈linearly in N, and the *between-arm difference* neither is small
nor shrinks with R (its variance grows ~√N).  Use instead a **paired /
two-sample distributional test** of the two arms' truth-ranks — the arms
share truths via a common seedBase, so each truth's rank is a paired
observation; pass = no scalar's paired-t / Wilcoxon / KS rejects
"same distribution".  The *decisive* gate, though, is the kernel-parity
suite `ts/__tests__/smide.test.ts` (linear-space normalizer ≡ full-matrix;
traceback distribution-match; reverse-cut density proper Σ_π exp=1 every
budget ⇒ the linear-space MH proposal is detailed-balance-exact) — it
directly tests the two failure modes named under Fail rescue, so if it
passes the SBC differential is only confirmatory.

**Result (2026-06-06, Lambda): PASS.**  smide.test.ts 48/48; paired SBC
(R=30, pure-TS, budget ∞ vs 1024, seedBase 20260606) gave max
|mean Δrank| = 0.064 with all paired-t/Wilcoxon/KS p ≥ 0.09.  For the
record the old |Δχ²| were logL 4.0, truthVsNull 4.0, treeHeight 2.7,
totalBL 7.3, meanPWI 7.3, alnLen 9.3 — 3/6 over the old "<5" but all ≪
the ~20 noise floor; totalBL (moved only by TreeScaling, which never
invokes the recursion) at 7.3 pins the noise floor above logL's 4.0.
Full record: `doc/handoff/v1-results.md`.

**Fail rescue.** If the arms genuinely diverge, the bug is in the
linear-space MCMC plumbing (#174) — not in the kernel parity (which
#173 covers).  Likely candidates: H-R reverse-density term not
matching between paths, or seed-dependent cut sampling drifting in
the recursion.

### V2. DNA SBC re-baseline through WGSL  `[lambda]`  (~4 hr)

**Goal.** Confirm the WGSL path doesn't shift the SBC histogram for
the existing 4-leaf DNA κ=0.98 case (where the chain target should
be unchanged).

**Procedure.** Re-run the Tier 1.6 R=1000 4-leaf DNA bl=0.3 SBC
config (task #118, previously passing on the CPU pipeline).  Use
`EVOLMOVES_DISABLE_WGSL=0` (default) so the GPU kernels engage above
threshold.  Run R=1000 on Lambda, two GPUs in parallel (R=500 each).

**Pass criterion (CORRECTED 2026-06-06, Lambda).** Per-scalar pooled
chi²(rank) within ±20% of the previous CPU-only result, now recorded in
`doc/findings/sbc-bl-saturation-2026-06-04.md` (R=950): **logL χ²≈47.4,
totalBranchLength≈27.0, treeHeight≈42.4**.  alignmentLength≈1956 and
meanPairwiseIdentity≈1972 are tie-collapse artifacts of the
low-divergence regime (~53% of ranks fall in the median bin), not
calibration failures — judge those two loosely.  The earlier "chi² for
logL should remain in the 4–10 range" was an ERROR: the real CPU
baseline is logL χ²≈47.4 at R≈950 (the residual is the saturated-prior
tail, not a kernel issue — see V1).  seedBase=20260604 reproduces the
baseline's truths exactly, so the WGSL run is directly comparable.

### V3. Protein SBC at scale  `[lambda + ada]`  (~15 hr wall-clock; first activation of Ada)

**Goal.** First-ever SBC at protein scale.  Validates the entire
stack — WGSL kernels at L≥256 (multi-block scan), linear-space
recursion (use `forwardMemoryBudget = 1e5` to actually exercise it),
triad transfer-build, Felsenstein at A=20.

**Procedure.** R=1000, 4-leaf LG-protein (single site class),
L_leaf ≈ 100, treeHeight 1.5 (moderate divergence, not the κ=0.98
stress regime which is a different question).

Split:
- `[lambda]` shard `R=500` (shardIndex 0, seedBase 20260606): two
  GPUs in parallel via the existing SBC fan-out pattern.
- `[ada]` shard `R=500` (shardIndex 1, seedBase 20260606): two
  GPUs in parallel.

Both shards push their `records.jsonl` + `truths.jsonl` to S3
`s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/`
(existing pattern from memory `feedback_check_s3_before_declaring_data_gone`).
Lambda aggregates the two shard outputs at the end and computes the
pooled chi².

`forwardMemoryBudget = 1e5` cells.  This forces linear-space at the
larger protein envelopes (200² = 40K cells fits, 300² = 90K does
not; the chain will hit recursion on the longer alignments).

**Pass criterion.** Pooled chi² for logL ≤ 10 (relative to the
critical value at K=5 bins).  Failure means either the protein
kernels have a bias the DNA kernels don't, or the linear-space
recursion has a subtle target-shift at scale.  *(Caution, per the
V1/V2 saturation finding: this absolute-χ² criterion inflates with N if
the draws are saturated — check the per-rep signalGap distribution
first.  treeHeight 1.5 / L≈100 is chosen to be unsaturated so this
should hold, but if it doesn't, the robust check is a paired CPU-vs-WGSL
comparison at shared seedBase, not the absolute χ².)*

**Fallback.** If V3 fails, drop to the DNA-scale comparison: re-run
V2's exact config but at `forwardMemoryBudget = 1024` to localise.
If THAT fails too, the linear-space recursion has a bug; if THAT
passes, the bug is protein-specific (LG matrix, A=20 Felsenstein
GPU path) and #160's Felsenstein dispatcher needs a closer look.

### V4. Per-state DB diagnostic suite  `[lambda]`  (~1 hr)

**Goal.** All five move types pass per-state DB on the bimodal
direct-repeat fixture under both `forwardMemoryBudget` settings.

**Procedure.** `ts/__tests__/_stat_per_state_db.test.ts` covers all
five moves.  Re-run twice: once with budget Infinity, once with
1024.  Both should pass with the same 0 violations they had pre-port.

**Pass criterion.** Zero visit-ratio violations on every move ×
every state.

### V5. Three-tier numerical parity  `[lambda]`  (~30 min)

**Goal.** TS f64 ↔ Rust+WASM f64 ↔ WGSL f32 agree on the kernel
outputs across the standard fixture set.

**Procedure.** `npm run test:gpu` (Lambda's #164 target).  All
parity scripts pass.  This is a CI-grade check, not a long
experiment — re-run after every kernel change.

**Pass criterion.** All scripts exit 0.

---

**Phase V gate: V1–V5 all pass.**  Until then, do not start Phase M.
If V3 fails specifically at protein scale, fix the bug and re-run
V1–V5 in order.

## Phase M — Tuning the mixing  (~24 hr wall-clock with both boxes, **$0 AWS**)

Three sub-phases.  M1 (diagnostic upgrades) is code-only and gates
M3 (the hyperparam screen) — you can't tune for "fast convergence"
if your convergence test under-detects non-convergence.  M2
(replica-ladder protein followup) and the M1 code work run in
parallel: M1 doesn't tie up the GPU, so the Lambda agent can
interleave it with M2 or with V-phase tasks running in the
background.

**The figure of merit throughout Phase M is ESS_LL/sec** —
effective sample size of the log-likelihood trace divided by
wall-clock seconds.  Combines mixing rate (numerator) with per-iter
cost (denominator) into a single number.  The mcmc-runner already
tracks `wallClockByMoveType` (sum + sumOfSquares per move), so we
can decompose ESS_LL/sec into per-move-type contributions: faster
moves get more iterations per second; higher-impact moves
contribute more samples per iteration; the product is what
matters.

### M1. Burn-in + convergence diagnostic upgrades  `[lambda]`  (~1 day, code-only)

**Goal.** Make the convergence diagnostics trustworthy enough that
M3's tuning results are interpretable.  Without this, M3 risks
selecting hyperparameter settings that *look* converged but aren't.

**Procedure.** Add to `ts/diagnostics.ts`:

- **Geweke sliding-window burn-in test.**  For each scalar trace,
  compare the mean of the first 10% to the mean of the last 50%
  via a t-statistic; flag the trace as not-yet-stationary if
  `|t| > 2` (per Geweke 1992; equivalent BEAST diagnostic).
- **Vats-Knudson 2021 multivariate R̂.**  Replaces the existing
  1992 Gelman-Rubin variance estimator.  Single-chain-usable and
  more reliable on heavy-tailed posteriors than the classical
  form.  Per `competitive-platform-roadmap.md` §F1.4.
- **Auto-burn-in.**  Chop the trace at the first iteration where
  Geweke says "stationary from here forward".  Falls back to
  `drop first 10%` if no stationary region detected.  Opt-in via
  `--auto-burn-in`.
- **Alignment-trace ESS** as a first-class diagnostic output.
  Existing `diagnostics.ts` has the symmetric-difference-
  autocorrelation primitive; just needs to be wired through the
  trace + reported per chain.

Validate against the existing 4-leaf DNA κ=0.98 fixture (where we
know what the converged answer looks like) and on the bimodal
direct-repeat fixture (where we know what *non*-convergence looks
like).

**Pass criterion.** Geweke flags non-convergence on a chain that's
been deliberately truncated mid-burn-in; clears it on a chain past
the known stationary point.  Vats-Knudson R̂ matches the classical
form to within ~5% on well-mixed chains and diverges (higher value)
on heavy-tailed cases where the classical form is over-optimistic.

### M2. Replica-ladder Phase E protein followups  `[lambda]`  (~12 hr)

**Goal.** Resume the paused Phase E (task #96, in_progress) at
protein scale, now that GPU kernels make it affordable.  Test
whether replica machinery pays off at protein L_leaf ≈ 100–200
where the basin separation in the joint alignment-topology landscape
is plausibly worse than at DNA L≈55.

**Procedure.** Run 4 configs back-to-back on Lambda:

- E.1. Protein 4-leaf, no replica, kernel-mix (AS:PGA:PG:TS:BS) =
  (1:1:1:0.5:0.5), R=4, 5000 iter, burnIn=1000, thin=50.
- E.2. Same but with sub-only replica ladder T_sub = [1, 1.5, 2.25,
  3.4], swapInterval=50.
- E.3. Same but with model-wide ladder T = [1, 1.5, 2] +
  `maxInternalSeqLenRatio = 2`.
- E.4. Same but with `forwardMemoryBudget = 1e5` (i.e. force
  linear-space in chains; verify it doesn't degrade mixing).

Diagnostic: pTopo (posterior probability on the true topology),
R̂_LL (Gelman-Rubin on logL across replicates), swap acceptance
rates per pair.

**Pass criterion (informative, not gating).** E.2 or E.3 strictly
beats E.1 on pTopo or R̂_LL.  If neither does, the conclusion is
the same as memory `project_replica_value_likely_at_scale` predicted:
replica machinery is overhead-only at this scale too.  E.4 should
match E.1 within Monte Carlo noise.

### M3. Multi-stage hyperparam screen on simulated controls  `[lambda]`  (~10-12 hr; depends on M1)

Runs on Lambda's two GPUs in parallel.  At 4-leaf protein and 8-leaf
F-big, 11 GB VRAM is sufficient.  The 12-leaf F-holdout in Stage 3
is small (~4 finalist points × 1 fixture); fits Lambda.  Ada is
NOT needed for M3.

**Goal.** Find the hyperparameter setting that maximises ESS_LL/sec
across a span of fixture sizes, with explicit universality checks.

Simulated controls beat real-data fixtures here because the
simulator gives us truth, so we can score pTopo (posterior
probability on the true topology) directly and don't need to
proxy via BAli-Phy posterior.  BAliBASE and Pfam stay held-out
for Phases B0 and B.

**Fixture set (all 4-leaf protein LG simulations unless noted):**

| Fixture | $L_{\mathrm{leaf}}$ | treeHeight | nLeaves | Role |
|---|---|---|---|---|
| F-easy   | ~80   | 0.5 | 4  | Sanity baseline |
| F-std    | ~150  | 1.0 | 4  | Main discriminating fixture |
| F-hard   | ~250  | 2.0 | 4  | Stress: heavy indels, multimodal alignments |
| F-big    | ~150  | 1.0 | 8  | Tree-size interaction (see also #7 below) |
| F-holdout (Stage 3 only) | ~150 | 1.0 | 12 | Universality check |

**Stage 1 — coarse screen (~2 hr).**  Plackett-Burman-style
fractional factorial: **12 design points** at the 7 hyperparameters,
each at high/low.  Fixture: F-std only.  R=2 chains × 2000 iter
(short).  Output: marginal effect per axis, sorted by |effect| /
chain-to-chain noise.  Throw out dimensions whose effect on
ESS_LL/sec is within the noise floor.  Typically reduces 7 axes to
2-3.  **Subtree-expansion × tree-size interaction** (question 7) is
captured automatically: if `subtreeExpansionProb` survives Stage 1
on F-std, it goes into Stage 2 and gets tested across F-easy,
F-std, F-hard, F-big — the latter being the 8-leaf fixture that
should reveal any "bigger-tree benefit" of expanded subtrees.

**Stage 2 — focused sweep (~6-8 hr).**  On the 2-3 surviving axes,
a 5×5 (or 4×4×4) grid.  R=4 chains × 5000 iter each.  Run on F-easy
+ F-std + F-hard + F-big.  Output ranked by ESS_LL/sec **and** by
pTopo against simulator truth; take top 3 candidates on the joint
Pareto frontier (no dominated points).

**Stage 3 — robustness check (~2-4 hr).**  Top 3 finalists on
F-holdout (12-leaf).  Pass criterion: the ranking shouldn't change.
If it does, hyperparams are NOT universal; flag explicitly, pick
the most robust (smallest variance in rank across fixtures), and
mark "tuning is fixture-sensitive at this scale; adaptive M-extension
worth doing" as a deferred task.

### M4. DEG-exclusion test  `[lambda]`  (~half day code + ~4 hr experiment)

**Goal.** Test the hypothesis that the DEG variant of AlignSubtree
— aligning to a dangling internal node with no siblings, whose
parent is informed only by random evolution from the grandparent
— is mixing-fragile enough to be worth excluding.  Concern raised
in memory `project_deg_iter_log_h2_mismatch_2026_05_29` (root-caused
2026-05-30, fix landed) but the *productivity* of DEG iterations
in the chain was never directly measured post-fix.

**Procedure.**

1. Add `excludeDegRewindCuts: boolean` to MCMC config; when true,
   `AlignSubtreeRewindSplits` skips DEG cuts and rejects the
   proposal if no STD cut is available for the sampled subtree.
2. Verify DB still holds: re-run the existing per-state DB
   diagnostic suite (`ts/__tests__/_stat_per_state_db.test.ts`) on
   the bimodal direct-repeat fixture with `excludeDegRewindCuts =
   true`.  Pass = zero visit-ratio violations.
3. Run the comparison: F-std + F-hard, each at R=4 chains × 5000
   iter, default vs DEG-excluded.  Report ESS_LL/sec, pTopo, and
   the rejection-rate increase (DEG-only-subtrees become rejects).

**Interpretation.**

- If DEG-excluded mixes *faster* on F-hard (where the concern is
  sharpest), the fragility hypothesis is supported; either keep
  DEG-excluded as default, or develop a more careful DEG variant.
- If DEG-excluded mixes *slower* or wastes too many proposals
  via the rejection path, DEG is paying its way and the worry is
  unfounded.
- If neutral, document and move on.

Cost is small relative to the rest of Phase M and the answer is
useful regardless of direction.  Schedule after M3 so we know which
hyperparameter setting to use for the comparison.

---

**Phase M gate: M1 + M2 done; M3 top-3 hyperparameter sets
identified; M4 result documented.**  Phase B0 (intermediate Pfam
check) and Phase B (BAliBASE) use the top-3 settings.

## Phase B0 — Intermediate Pfam validation  `[lambda]`  (~6-8 hr, **$0 AWS**)

**Goal.** Bridge the simulated-control tuning of Phase M to the
real-data accuracy benchmark of Phase B *without* spending BAliBASE
evaluation budget.  Pfam answers "does the M3-tuned setting
transfer to real protein domains" using a clan-aware split whose
training subset deliberately excludes any sequence with BAliBASE
overlap.

**Resource.** `~/bio-datasets/data/pfam/seed/splits/v1.json` on
ada and lambda; this is a clan-aware Pfam-Seed split whose
training partition excludes BAliBASE-overlapping families.  The
manifest is local to this repo too; the actual sequence data is
fetched by `~/bio-datasets/scripts/` rather than tracked in this
repo.

**Procedure.**

1. Sample 8-12 Pfam families from the training-split manifest
   spanning small (L≈80) / medium (L≈150) / large (L≈250) and
   shallow / deep clans.
2. For each family, run M3's top hyperparameter setting at 4
   chains × 10⁶ iter.
3. Score against Pfam's existing seed-alignment annotation (SP /
   CS, same metrics as BAliBASE).  Use as a baseline-quality check
   only — not a definitive accuracy claim.

**Pass criterion (informative).** SP score on the held-out Pfam
families should be in the same ballpark (≥ 0.7 of the SP achieved
on simulated F-std at the same hyperparameter setting).  Big drops
flag a simulator/real-data mismatch we'd otherwise discover only
when Phase B numbers came in.

**Fall-through.** If the M3 setting visibly underperforms on Pfam,
that's information *before* committing to BAliBASE: either the
M3 fixture set was unrepresentative (in which case re-run M3 Stage
2 with a Pfam-derived fixture instead of F-std, then re-Stage-3 on
the same holdout), or there's a real-vs-simulated artifact in the
likelihood model (e.g. LG matrix being a worse fit on diverged
Pfam clans than on the simulator).  Diagnose before launching B.

## Phase B — BAliBASE alignment accuracy  (~5 days, **$0 AWS**)

### B1. Harness setup  `[lambda]`  (~1 day, code-only)

- Download BAliBASE 3.0 reference set, RV11 (4-leaf representative
  subset) and RV12 (full multi-leaf).
- Implement SP score (sum-of-pairs) and CS score (column score)
  against the BAliBASE reference.  Both standard; about 200 lines
  TS.  Live in `ts/experiments/balibase.ts`.
- Implement BAliBASE-input → EvolMoves-Stockholm conversion.

### B2. Run on RV11 (4-leaf subselection)  `[lambda + ada]`  (~1 day with Ada split, ~2 days Lambda-only)

For each of ~20 RV11 families:

- Pick 4 most-divergent sequences (per BAliBASE family annotation).
- Run 4 chains × 10⁶ iter × top-3 hyperparameter set from M3 (single
  site class, LG matrix).
- Output MAP alignment + posterior-marginal column reliability.
- Score SP/CS against the BAliBASE reference.

Split:
- `[lambda]` shard: 10 families (RV11 indices 0–9), 2 chains per
  GPU × 2 GPUs = 4 chains in parallel, all 4 chains for one family
  at a time.
- `[ada]` shard: 10 families (RV11 indices 10–19), same parallelism
  pattern.

~20 families × 1.5 hr per family × 4-way parallelism per box = ~7.5
hr per box → ~1 day with overhead, both boxes active.

### B3. Run on RV12 (full multi-leaf, 8-12 sequences)  `[ada]`  (~3 days)

This is the only phase Ada owns exclusively.  Lambda is **NOT**
used here — the 11 GB VRAM is insufficient for the 8-12-leaf
trees with longer alignments + persistent buffer caches needed
to keep the per-chain wall-clock reasonable.

For each of ~20 RV12 families:

- Use all sequences in the family (typically 8–12).
- Run 4 chains × 2×10⁶ iter (longer because more leaves) × top-3
  setting.
- Score SP/CS against reference.

Ada only (more VRAM needed for the longer chains and 8–12-leaf
trees).  While B3 runs on Ada, the `[lambda]` agent runs the
comparison-tool baselines (MAFFT / BAli-Phy / BAliBASE consensus)
on RV11 + RV12 families in parallel, so that B4's comparison table
has all rows ready when EvolMoves' B3 finishes.

### B4. Compare and write up  `[macos]`  (~1 day, no compute)

For each family, comparison table:

| Family | EvolMoves SP | BAli-Phy SP | MAFFT SP | BAliBASE consensus SP |
| ... | ... | ... | ... | ... |

Pareto plot of (mean SP, ESS-per-second) by hyperparameter setting.
This is the headline figure for the paper.

## Agent separation protocol

We have potentially three agents running at once (Lambda, Ada,
macOS).  The user is the human in the loop.  Rules:

### Communication channel: `main` branch on GitHub

All three agents push to `git@github.com:ihh/evolmoves.git#main`.
Conflicts are resolved by rebasing — the Lambda + macOS pattern
established earlier this week works fine.  No long-lived branches.

### Status files

Each compute box keeps a status file the user can read at a glance:

- `doc/handoff/lambda-status.md` — Lambda agent updates: current
  experiment, ETA, GPU load (`nvidia-smi --query-gpu=...
  --format=csv,noheader` snippet), next queued task.
- `doc/handoff/ada-status.md` — Ada agent, same format.

Update on every long-running command's start + finish.  These are
ground truth for "what's the state of the experiments right now".

### Commit-message convention

Every commit body ends with one of:

- `[lambda]` — committed by the Lambda agent.
- `[ada]` — committed by the Ada agent.
- `[macos]` — committed by the macOS dev session.

Lets us audit who-did-what without spelunking through reflog.

### Task ownership

Agents claim a task before starting by setting `owner: <box>` on
the task in the project tracker.  Two agents must never own the
same task concurrently.  When releasing (done or stuck), clear
the owner.  The macOS dev session does NOT own running-compute
tasks — only planning, LaTeX, code-only fixes.

### Compute boundary

- Lambda: Phases V1–V5, M1.
- Ada: M2, B1–B3.
- macOS: B4, doc updates, any LaTeX changes (with explicit per-edit
  user approval per CLAUDE.md).

If the Ada agent isn't running (user hasn't spun up that session),
Lambda picks up Ada's work in series — total wall-clock roughly
doubles but no coordination required.

### LaTeX rule (unchanged from CLAUDE.md)

`doc/tex/main.tex` is amended only by the macOS dev (me), and only
with per-change written approval from the user.  Agents on Lambda
and Ada must not edit `doc/tex/`.  Algorithmic discoveries that
should land in the LaTeX are pushed by the compute agents as
proposals (in a `doc/proposals/<topic>.md` file the user reviews
asynchronously), not as direct LaTeX edits.

## AWS escape hatch

Only switch to AWS if:

- A specific experiment is **time-critical** (deadline-driven), AND
- Existing local hardware can't meet the deadline.

In that case the right pattern is **GPU AWS** (`g5.xlarge` spot, A10G,
~$0.30/hr), not CPU AWS — see prior cost analysis.  The
`scripts/aws/launch-sbc.sh` candidate list needs g5/g6 entries
before this path is usable; that's a half-day of plumbing the user
can do when the moment comes.

Estimated AWS cost for any individual experiment in this plan: **$0**
if patient (use Lambda + Ada), **$15–50** if hurried (g5 fan-out).

## Sequencing summary

```
Day 0 [lambda]:        V1 V2                                 (~5 hr)
Day 1 [lambda]:        V3 dispatch  (R=500 on Lambda shard)
Day 1 [ada] starts:    V3 shard  (R=500 on Ada shard)         ← FIRST ADA ACTIVATION
Day 1 [lambda]:        V4 V5  while V3 runs                   (~2 hr)
Day 2 [lambda]:        V3 aggregation + M1 code               (~1 day)
Day 3 [lambda]:        M2 replica-ladder                      (~12 hr)
Day 3 [ada]:           IDLE (V3 done; next call-in is B2)
Day 4 [lambda]:        M3 stages 1-3 + M4                     (~14-16 hr)
Day 5 [lambda]:        B0 Pfam validation                     (~6-8 hr)
Day 6 [lambda]:        B1 BAliBASE harness setup              (~1 day)
Day 7 [lambda + ada]:  B2 RV11 (10 families each)             (~1 day)
Day 8 [ada]:           B3 RV12 starts                         (~3 days)
Day 8 [lambda]:        Comparison-baselines (MAFFT, BAli-Phy) (~1-2 days)
Day 11 [macos]:        B4 writeup                             (~1 day)
```

**Total: ~12 days end-to-end, $0 AWS budget consumed**, with both
boxes running.  Lambda-only variant: ~16 days (V3 serial: 30 hr
instead of 15; B2 serial: 2 days instead of 1; B3 has no Lambda
fallback — would need to truncate to 6-leaf, accepting a worse
benchmark).  Rerun budget: add ~3 days for one V3 or M3 do-over.

**When to spin up each agent:**

- **Lambda: immediately.**  Start the agent now, claim V1, begin.
- **Ada: when Lambda is half-way through V2 (~2 hr in).**  Ada
  pre-warms by pulling, running `npm run test:gpu` for its own
  sanity check, fetching Pfam data via `~/bio-datasets/scripts/`,
  then waits for V3 to be ready.  Ada's first compute task is the
  V3 R=500 shard; everything before that is setup.
- Ada then sits idle from end-of-V3 (~Day 1 end) until B2 starts
  (~Day 7).  Either keep it running or shut down + bring back up
  at B2.  Long idle periods incur no cost (GPU box is owned, not
  rented), so simpler to keep running.

## Agent assignments — definitive table

| Phase | Owner | Reason |
|---|---|---|
| V1 | `[lambda]` | First check; smallest dependencies; warm Lambda's task tracker |
| V2 | `[lambda]` | DNA SBC re-baseline; verifies the existing 4-leaf path under WGSL |
| V3 | `[lambda]` (R=500) + `[ada]` (R=500) | Protein SBC R=1000 split for 2× wall-clock; first Ada activation |
| V4 | `[lambda]` | Per-state DB on bimodal fixture; small |
| V5 | `[lambda]` | `npm run test:gpu` — kernel parity smoke |
| M1 | `[lambda]` | Code-only (Geweke / Vats-Knudson / auto-burn-in / alignment ESS); no GPU contention with M2 running in background |
| M2 | `[lambda]` | Replica-ladder Phase E follow-ups |
| M3 | `[lambda]` | Hyperparam screen; Lambda's 2 × 2080 Ti is enough VRAM for all M3 fixtures (4-leaf, 8-leaf, 12-leaf protein with single site class fit comfortably in 11 GB) |
| M4 | `[lambda]` | DEG-exclusion; small experiment + per-state-DB re-run |
| B0 | `[lambda]` | Pfam intermediate validation; data available at `~/bio-datasets/data/pfam/seed/splits/v1.json` on Lambda |
| B1 | `[lambda]` | BAliBASE harness code; no compute |
| B2 | `[lambda]` (RV11 0-9) + `[ada]` (RV11 10-19) | Family-parallel; Ada call-in #2 |
| B3 | `[ada]` | 8-12-leaf full RV12; needs A6000 VRAM |
| B3-baselines | `[lambda]` | MAFFT / BAli-Phy / consensus on RV11+RV12, in parallel with Ada's B3 |
| B4 | `[macos]` | Aggregation + plotting + writeup |

**Non-overlap rule.** Every compute task above is owned by exactly
one agent.  No task is shared in the "either box could do it" sense;
when two boxes collaborate (V3, B2), the work is decomposed into
distinct tagged sub-tasks with disjoint inputs (R-shards, family-
index shards).

## Resolved questions

1. **Is `ada` reachable?** Yes — `ada.biowiki.org`, 2FA-gated, has
   Claude installed; user starts a session locally there.  Plan
   accommodates both-boxes-active.
2. **Pfam vs BAliBASE.** BAliBASE is for accuracy benchmarking only
   (Phase B; held-out).  Pfam is used for the intermediate Phase B0
   validation (real-data sanity check on the M3-tuned setting).
   Hyperparameter tuning (M3) uses simulated controls — that's the
   regime where we have truth.
3. **Protein matrix.** LG is the default everywhere (V3, M, B0, B).
   No further confirmation needed.

## Notes on questions raised during plan revision

- **ESS_LL/sec is the M3 figure of merit.**  Numerator: ESS of the
  log-likelihood trace (already in `diagnostics.ts`).  Denominator:
  wall-clock seconds.  Per-move-type decomposition available via
  `trace.wallClockByMoveType` × per-move acceptance rate × the
  contribution of that move to the LL-trace autocorrelation.
- **Subtree-expansion × tree-size interaction** is captured in M3
  Stage 2 by including F-big (8-leaf) alongside the 4-leaf
  fixtures.  If `subtreeExpansionProb` survives Stage 1 screening,
  Stage 2 reveals whether its optimum shifts with nLeaves.
- **DEG-exclusion** is its own small experiment (M4) rather than
  baked into M3, because the DB-validity check (`per_state_db.test.ts`
  re-run) must precede any chain-level claim.
