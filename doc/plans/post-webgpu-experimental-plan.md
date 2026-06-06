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

## Phase M — Tuning the mixing  (~1 week, **$0 AWS**)

Two parallel tracks: replica/length-cap followups on Lambda, LHS
hyperparam sweep on Ada.  No dependency between them; they can run
concurrently.

### M1. Replica-ladder Phase E protein followups  (Lambda, ~12 hr)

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

### M2. LHS hyperparam sweep over move weights + envelope  (Ada, ~36 hr)

**Goal.** Find the hyperparameter setting that maximises
ESS-per-second on a representative 8-leaf protein fixture, before
running BAliBASE.

**Procedure.** Latin hypercube design over:

- `weight-align` ∈ [1, 10]
- `weight-spra` ∈ [0.5, 5]
- `weight-spr` ∈ [0.5, 5]
- `weight-scale` ∈ [0.25, 2]
- `weight-slide` ∈ [0.5, 4]
- `expansion-prob` ∈ [0.4, 0.8]
- `band-width` ∈ {12, 20, 32, 48}

64 design points × R=4 chains × 5000 iter each.  Fixture: 8-leaf
protein, treeHeight 1.5, L_leaf simulator-drawn ≤ 200.

Run 4 chains per design point in parallel on Ada (2 GPUs × 2 jobs
per GPU = 4 concurrent).  64 design × 4 chains = 256 chains; at ~30
min per chain → 64 chain-hours per GPU = 32 hours.

**Output.** Pareto frontier of ESS_LL/sec vs ASDSF.  Top 3 design
points carried forward to Phase B.

### M3. Adaptive operator scaling (deferred)

The Roberts-Rosenthal adaptive-scaling pass (F5.6 in
`competitive-platform-roadmap.md`) is genuinely new work and not
required for Phase B.  Skip for now; revisit after BAliBASE results
land.

---

**Phase M gate: M1 finished + M2 top-3 hyperparameter sets
identified.**  Phase B uses those settings.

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
Day 0 (Lambda):     V1 V2     (~5 hr)
Day 1 (Lambda):     V3 V4 V5  (~30 hr; mostly V3 overnight)
Day 2 (Lambda):     M1        (~12 hr)
Day 2 (Ada starts): M2        (~36 hr in parallel with M1)
Day 4 (Ada):        B1        (~1 day)
Day 5 (both):       B2        (~1.5 days, split across both boxes)
Day 7 (Ada):        B3        (~3 days)
Day 10 (macOS):     B4        (~1 day, writeup)
```

**Total: ~11 days end-to-end, $0 AWS budget consumed**, assuming
both boxes are running and no rerun is required.  Rerun budget:
add ~3 days for one V3 or M2 do-over.

## Open questions for the user (please flag before starting)

1. Is `ada` reachable as a host the user can ssh into and start a
   Claude session?  If not, all work goes serial on Lambda and the
   total wall-clock doubles (~22 days) but the plan is otherwise
   unchanged.
2. Pfam vs BAliBASE for Phase B: the original plan mentioned a
   "Pfam 8-leaf hyperparam sweep" (task #120).  Pfam is a domain
   database; BAliBASE is a structural-alignment benchmark.  This
   plan does BAliBASE because that's the standard alignment-
   accuracy benchmark.  If the user wanted Pfam specifically for
   the hyperparam sweep (M2), let me know — the harness is
   different.
3. The protein substitution matrix choice (LG, WAG, JTT) for Phase
   V3 and M.  LG is the modern default; the existing code path uses
   it via `experiments/oracle/` infrastructure (memory
   `feedback_apply_replica_exchange_lesson`).  Confirm before V3.
