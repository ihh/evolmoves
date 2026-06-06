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

## Hardware inventory

| Box | GPU(s) | VRAM | Owns which phase |
|---|---|---|---|
| `lambda.biowiki.org` | 2 × RTX 2080 Ti | 11 GB each | Phase V (verification), Phase M Part 1 (replica-ladder) |
| `ada` (host TBD) | 2 × RTX A6000 | 48 GB each | Phase M Part 2 (LHS sweep), Phase B (BAliBASE) |
| `macOS dev` (host the user is on) | Apple GPU via Metal | — | Plans, LaTeX (with permission), small bug fixes; never running benchmarks |

Total available parallelism: 4 GPUs without touching AWS.  Per-axis
allocation rationale:

- **Lambda** has been exercising the WGSL stack and is known-working
  through Vulkan.  It already has the tkf-gpu AWS profile + the
  current dev-loop muscle memory.  Owns the smaller-VRAM workloads
  (4-leaf DNA, 4-leaf protein up to L≈300).
- **Ada** has 4× the VRAM per GPU.  Owns workloads where individual
  jobs need more memory — 8-leaf protein, BAliBASE families that
  push past L≈500, persistent buffer caches across long MCMC chains.
- **macOS** is the planning host.  No long-running compute on it.

## Phase V — Verification of correctness  (~1 week, **$0 AWS**)

Sequential mini-experiments, each unlocks the next.  Owner: Lambda
agent.

### V1. Linear-space MCMC integration check  (Lambda, ~30 min)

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

**Pass criterion.** Per-scalar pooled |chi²_∞ − chi²_1024| < 5 (much
less than the typical noise floor of ~20 for R=30).

**Fail rescue.** If chi² values diverge, the bug is in the
linear-space MCMC plumbing (#174) — not in the kernel parity (which
#173 covers).  Likely candidates: H-R reverse-density term not
matching between paths, or seed-dependent cut sampling drifting in
the recursion.

### V2. DNA SBC re-baseline through WGSL  (Lambda, ~4 hr)

**Goal.** Confirm the WGSL path doesn't shift the SBC histogram for
the existing 4-leaf DNA κ=0.98 case (where the chain target should
be unchanged).

**Procedure.** Re-run the Tier 1.6 R=1000 4-leaf DNA bl=0.3 SBC
config (task #118, previously passing on the CPU pipeline).  Use
`EVOLMOVES_DISABLE_WGSL=0` (default) so the GPU kernels engage above
threshold.  Run R=1000 on Lambda, two GPUs in parallel (R=500 each).

**Pass criterion.** Per-scalar pooled chi²(rank) within ±20% of the
previous CPU-only result (memory `project_sbc_bl_saturation_2026_06_04`
documents the previous outcome).  Specifically chi² for logL should
remain in the 4-10 range; outside that, regress.

### V3. Protein SBC at scale  (Lambda + Ada, ~30 hr)

**Goal.** First-ever SBC at protein scale.  Validates the entire
stack — WGSL kernels at L≥256 (multi-block scan), linear-space
recursion (use `forwardMemoryBudget = 1e5` to actually exercise it),
triad transfer-build, Felsenstein at A=20.

**Procedure.** R=1000, 4-leaf LG-protein, L_leaf ≈ 100, treeHeight
1.5 (moderate divergence, not the κ=0.98 stress regime which is a
different question).  Split: R=500 on Lambda (2 × 2080 Ti), R=500 on
Ada (2 × A6000).  Each box runs two shards in parallel.

`forwardMemoryBudget = 1e5` cells.  This forces linear-space at the
larger protein envelopes (200² = 40K cells fits, 300² = 90K does
not; the chain will hit recursion on the longer alignments).

**Pass criterion.** Pooled chi² for logL ≤ 10 (relative to the
critical value at K=5 bins).  Failure means either the protein
kernels have a bias the DNA kernels don't, or the linear-space
recursion has a subtle target-shift at scale.

**Fallback.** If V3 fails, drop to the DNA-scale comparison: re-run
V2's exact config but at `forwardMemoryBudget = 1024` to localise.
If THAT fails too, the linear-space recursion has a bug; if THAT
passes, the bug is protein-specific (LG matrix, A=20 Felsenstein
GPU path) and #160's Felsenstein dispatcher needs a closer look.

### V4. Per-state DB diagnostic suite  (Lambda, ~1 hr)

**Goal.** All five move types pass per-state DB on the bimodal
direct-repeat fixture under both `forwardMemoryBudget` settings.

**Procedure.** `ts/__tests__/_stat_per_state_db.test.ts` covers all
five moves.  Re-run twice: once with budget Infinity, once with
1024.  Both should pass with the same 0 violations they had pre-port.

**Pass criterion.** Zero visit-ratio violations on every move ×
every state.

### V5. Three-tier numerical parity  (Lambda, ~30 min)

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

### M1. Burn-in + convergence diagnostic upgrades  (any agent, ~1 day, no compute)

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

### M2. Replica-ladder Phase E protein followups  (Lambda, ~12 hr)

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

### M3. Multi-stage hyperparam screen on simulated controls  (Ada or Lambda, ~10-12 hr; depends on M1)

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

### M4. DEG-exclusion test  (Lambda or Ada, ~half day code + ~4 hr experiment)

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

## Phase B0 — Intermediate Pfam validation  (Ada or Lambda, ~6-8 hr, **$0 AWS**)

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

### B1. Harness setup  (Ada, ~1 day, no compute)

- Download BAliBASE 3.0 reference set, RV11 (4-leaf representative
  subset) and RV12 (full multi-leaf).
- Implement SP score (sum-of-pairs) and CS score (column score)
  against the BAliBASE reference.  Both standard; about 200 lines
  TS.  Live in `ts/experiments/balibase.ts`.
- Implement BAliBASE-input → EvolMoves-Stockholm conversion.

### B2. Run on RV11 (4-leaf subselection)  (Lambda + Ada split, ~1.5 days)

For each of ~20 RV11 families:

- Pick 4 most-divergent sequences (per BAliBASE family annotation).
- Run 4 chains × 10⁶ iter × top-3 hyperparameter set from M2.
- Output MAP alignment + posterior-marginal column reliability.
- Score SP/CS against the BAliBASE reference.

Split: 10 families on Lambda (2 chains per GPU × 2 GPUs = 4
chains in parallel, all 4 chains for one family at a time), 10
families on Ada (same pattern but A6000s).

~20 families × 1.5 hr per family × 4-way parallelism per box = ~7.5
hr per box → 1 day with overhead.

### B3. Run on RV12 (full multi-leaf, 8-12 sequences)  (Ada, ~3 days)

For each of ~20 RV12 families:

- Use all sequences in the family (typically 8–12).
- Run 4 chains × 2×10⁶ iter (longer because more leaves) × top-3
  setting.
- Score SP/CS against reference.

Ada only (more VRAM needed for the longer chains and 8–12-leaf
trees).  Lambda runs Phase B comparison code (MAFFT / BAli-Phy /
consensus) in parallel.

### B4. Compare and write up  (macOS, ~1 day, no compute)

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
Day 0 (Lambda):     V1 V2                          (~5 hr)
Day 1 (Lambda):     V3 V4 V5                       (~30 hr; mostly V3 overnight)
Day 2 (Lambda):     M2 (~12 hr) + M1 code in parallel
Day 2 (Ada starts): M1 finalisation + Pfam fetch   (~1 day; M1 code is shared)
Day 3 (Ada):        M3 stages 1+2 (~8-10 hr)       (Lambda picks up M4 ~half day)
Day 4 (Ada):        M3 stage 3 + B0 (~6-8 hr each, sequential)
Day 5 (Ada):        B1 (~1 day, no compute)
Day 6 (both):       B2                              (~1.5 days, split across both)
Day 8 (Ada):        B3                              (~3 days)
Day 11 (macOS):     B4                              (~1 day, writeup)
```

**Total: ~12 days end-to-end, $0 AWS budget consumed**, with both
boxes running.  Single-box (Lambda only) variant: ~22 days because
M3 / B2 / B3 go serial.  Rerun budget: add ~3 days for one V3 or
M3 do-over.

## Agent ownership matrix (clear separation per user §1)

| Phase | Owner | Why this owner |
|---|---|---|
| V1–V5 | **Lambda** | GPU-validated, dev-loop muscle memory, has tkf-gpu creds |
| M1 (diagnostics code) | **Lambda OR macOS** | Code-only, no compute; can interleave with M2 or run on macOS |
| M2 (replica-ladder) | **Lambda** | Continues V-phase momentum |
| M3 (hyperparam screen) | **Ada** | Memory-heavy (8-leaf, 12-leaf protein); 48 GB VRAM matters |
| M4 (DEG-exclusion) | **Lambda** | Self-contained, small scale; fits Lambda's stride |
| B0 (Pfam intermediate) | **Ada** | Already has Pfam data + manifest |
| B1 (BAliBASE harness) | **Ada** | Code-only; setup work |
| B2 (RV11 4-leaf) | **Lambda + Ada split** | Families distribute trivially |
| B3 (RV12 full) | **Ada** | Long chains; needs A6000 VRAM |
| B4 (writeup) | **macOS** | No compute; aggregation + plotting |

**Non-overlap rule.** Any compute task in this matrix is owned by
exactly one agent at a time.  Code-only tasks (M1, B1, B4) can be
done by any agent, but the owner *of record* claims the task before
starting via the project task system (`owner: lambda` etc.).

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
