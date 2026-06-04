# AWS execution plan: SkyPilot-orchestrated Tier-2 and Tier-3 experiments

Status: draft (2026-06-04).  Companion docs: `experimental-plan.md`
(tier definitions), `replica-ladder-and-kernel-mix-survey.md` (the
Tier-3.4 PT-ladder slice already done locally), `competitive-platform-roadmap.md`
(downstream phases F1-F6 — out of scope for this plan).

## 1. Goal and non-goals

**Goal.** Run the experiments under §3 (Tier 2 — effectiveness)
and §4 (Tier 3 — hyperparameter optimisation) of
`doc/plans/experimental-plan.md` on AWS instead of the user's
laptop, exploiting the **embarrassingly parallel** structure of
the workload across `(config × replicate)` pairs.

The motivations are two:
1. **Shift compute off the home machine.**  The laptop is needed
   for development and for everyday browsing without fan noise.
2. **Speed up the experiments where parallelism allows.**  Tier
   3.1 (full hyperparameter LHS) and Tier 2.2 (BAliBASE) and
   Tier 2.6 (full SBC) are all currently *impractical* on a
   laptop in any reasonable wall-clock; with cloud fan-out they
   become hours-to-days, not weeks.

**Non-goals.**
- No new orchestration boilerplate beyond what SkyPilot already
  provides.  No AWS Batch.  No Step Functions.  No IAM-as-code.
- No re-architecture of the TS recovery harness — the existing
  `ts/experiments/benchmarks/run-recovery.ts` + `recovery-worker.ts`
  is shipped as-is to the worker.
- No GPU.  All AWS work is CPU-only for now; the WebGPU / Rust+wgpu
  GPU paths are tracked under `webgpu-port.md` / `rust-port.md`
  and are not coupled to this plan.

## 2. Parallel structure of the workload

The recovery harness's existing process model already exposes the
parallelism we want to exploit.

| Axis | Independent? | Reason | Granularity |
|---|---|---|---|
| Across configs (different JSON files) | yes, trivially | Different fixtures, different seeds, no shared state | minutes to hours per job |
| Across replicates within a config | yes, trivially | Each replicate gets its own truth via the simulator + its own seed | minutes to hours per job |
| Across chains in a replica-MC³ tower | **no** | Chains swap state at `swapInterval` iterations | (don't try; one tower = one job) |
| Within a chain (across MCMC iterations) | **no** | Markovian | (single-threaded by V8, no way to parallelise within) |

The natural unit of work is one **`(config_name, replicate_idx)`**
running an entire replica-MC³ tower internally.  That's what
`recovery-worker.ts` already does.  We just need to schedule many
such jobs in parallel on AWS.

## 3. Orchestration: SkyPilot via direct `sky launch` (no managed-jobs controller)

The user previously used SkyPilot (live evidence in S3 — buckets
prefixed `skypilot-filemounts-yam` — and a stopped sky-jobs-
controller instance in us-east-1).  The installation is not
currently present (`~/.sky` is gone); we reinstall.

**Hard-won lesson from prior use: avoid `sky jobs launch`.**  The
managed-jobs controller (the persistent EC2 instance that
`sky jobs launch` provisions to coordinate submissions) has
historically gotten wedged in this account.  We use `sky launch`
**directly per cluster** instead.  Each independent
`(config, replicate)` job becomes its own `sky launch ...`
invocation, launches one spot cluster (1 node), runs the job,
auto-terminates on completion.  Embarrassing parallelism comes
from running N `sky launch` invocations in parallel from the
local shell, not from any controller-side orchestration.

**Why SkyPilot rather than raw `aws ec2 run-instances` + bash.**
1. Spot lifecycle (preempt, retry, replace) handled by SkyPilot
   per cluster, no controller needed.
2. File sync to/from S3 handled by SkyPilot's "file_mounts" /
   "workdir" / "storage" abstractions; we don't have to write
   rsync glue.
3. The orchestration model is a thin YAML file per task type — far
   less bash than a hand-rolled `launch.sh` would require.
4. The user already has IAM access keys configured for the
   `tkf-gpu` AWS profile.

**Why not Batch or Step Functions.**  Both require an extensive
boilerplate the user judged premature for this stage.  Direct
`sky launch` is enough to fan out `O(100)` independent jobs from
a local shell loop or GNU `parallel`.

### 3.1 Job template — one cluster per job, no controller

A SkyPilot task YAML per experiment, launched with `sky launch`
**directly** (NOT `sky jobs launch`):

```yaml
# launch/run-config.yaml — parameterised by --env CONFIG=<name>
name: evolmoves-run

resources:
  cloud: aws
  region: us-east-1                # match existing skypilot buckets
  cpus: 16                         # c7i.4xlarge equivalent
  use_spot: true
  spot_recovery: auto              # SkyPilot-cluster-level recovery

num_nodes: 1                       # one config per cluster; parallelism
                                   # comes from launching multiple clusters

envs:
  CONFIG: ""                       # passed via --env CONFIG=<name>

workdir: .                         # syncs the evolmoves repo

file_mounts:
  /outputs:
    name: evolmoves-results
    store: s3
    mode: MOUNT

setup: |
  curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
  sudo apt-get install -y nodejs
  npm install --omit=dev

run: |
  set -euo pipefail
  ./node_modules/.bin/tsx \
    ts/experiments/benchmarks/run-recovery.ts \
    ts/experiments/benchmarks/configs/${CONFIG}.json \
    > /outputs/${CONFIG}-$(date +%s).log 2>&1
  # Copy the checkpoint directory to S3 too:
  cp -r ${TMPDIR:-/tmp}/recovery-ckpt-${CONFIG} /outputs/ckpt-${CONFIG}-$(date +%s)/ || true
```

Launch from local shell:

```bash
sky launch --cluster c-${CONFIG} --env CONFIG=${CONFIG} \
  --down --detach-setup -y launch/run-config.yaml
```

`--down` terminates the cluster on completion; `--detach-setup`
returns the shell once the cluster is provisioned (we don't wait
for setup or run to finish before launching the next).

For N parallel jobs:

```bash
for cfg in survey-{E3a,E3b,...}; do
  sky launch --cluster c-${cfg} --env CONFIG=${cfg} \
    --down --detach-setup -y launch/run-config.yaml &
done
wait
```

Each cluster is independent.  Failures or wedges in one cluster
don't affect the others — and there's no shared controller to
wedge in the first place.

### 3.2 Pulling results

```bash
aws --profile tkf-gpu s3 sync s3://evolmoves-results/<task-id>/ /tmp/results/
python3 ts/experiments/benchmarks/paired-analysis.py /tmp/results/... A B
```

The existing analyser (`ts/experiments/benchmarks/paired-analysis.py`)
consumes the same stdout-style output, no changes needed.

## 4. Workload prioritisation by Tier

Where the existing canonical numbering lives in
`doc/plans/experimental-plan.md`.

### 4.1 Immediate (this week)

| Tier task | Description | Why on AWS | Estimated time | Estimated cost (spot) |
|---|---|---|---|---|
| **Tier 2.6 full** | SBC, R≈1000 synthetic problems, all moves enabled, multi-scalar rank histogram + χ² test. Currently blocked locally as "weeks of compute". | The single highest-value test we haven't run; rejects whole classes of kernel bias. | ~1 day on one c7i.16xlarge, or ~half-day with fan-out (10× c7i.4xlarge) | ~$5–20 |
| **Tier 3.1 partial — LHS over move weights** | Latin-hypercube over `(w_align, w_pga, w_pg, w_ts, w_bs)`, ~32–64 design points at the well-mixing 8-leaf fixture. Tier 3.1 in `experimental-plan.md` §4.1. | Currently sequential ≈ weeks; with fan-out, hours. | ~hours with 32–64 parallel jobs | ~$10–50 |

### 4.2 Near-term (next 1–2 weeks)

| Tier task | Description | Why on AWS | Time | Cost |
|---|---|---|---|---|
| **Tier 3.4 cleanup** — re-run Phases B/D/E on AWS post-A+B-perf-refactor | Same configs, new (faster) kernel; confirm previously-reported pTopo numbers reproduce, sanity-check the pipeline | Convenience; frees the Mac; 10–50× wall-clock vs sequential local | ~30 min to a few hours | ~$1–3 |
| **Tier 2.2 BAliBASE** | ~20 families × 4 chains × 10⁶ iter (`experimental-plan.md` §3.2). First real-data benchmark. | Weeks locally; ~days remotely; fan out per family | ~1–2 days w/ fan-out | ~$5–15 |
| **Tier 2.3 posterior-predictive checks** | After-burn-in simulation from posterior, summary-stat agreement with observed data (`experimental-plan.md` §3.3). | Embarrassingly parallel across (problem-size × scalar). | ~hours w/ fan-out | ~$5–15 |
| **Tier 2.4 burn-in characterisation** | 8-chain "starting points" sweep per problem size (`experimental-plan.md` §3.4). | Embarrassingly parallel across (size × start-point). | ~hours | ~$5 |

### 4.3 Later (Tier 3 hyperparameter optimisation full grid)

| Tier task | Description | Why on AWS | Time | Cost |
|---|---|---|---|---|
| **Tier 3.1 full** | 64-point LHS × all hyperparameter axes × all problem sizes from `experimental-plan.md` §3.1 | The headline Tier-3 number; prohibitive locally | ~half-day with hundreds of parallel jobs | ~$30–100 |
| **Tier 3.2 adaptive proposal scaling** | Roberts-Rosenthal / Atchadé adaptive scaling during burn-in; one design per problem-size | Modest parallelism over problem sizes | ~hours | ~$5 |
| **Tier 3.3 BO over hyperparameters** | Bayesian optimisation over `(w_*, p_expand, bandWidth, logScaleBound, ladder)` | Requires sequential decision-making but each candidate evaluation parallelises | ~day | ~$50 |

## 5. Total expected cost

For all of the above (Immediate + Near-term + Later), running once
each: **<$300**, well under any meaningful budget threshold.  Even
several iterations of Tier 3.1 stay <$1000.  Engineering cost is the
larger commitment.

## 6. Setup steps (work plan)

1. **Install SkyPilot.**
   ```bash
   pip install 'skypilot[aws]'
   sky check        # verify AWS access via tkf-gpu profile
   ```
   ~5 min.  Verifies the `tkf-gpu` IAM user, the spot-fleet role,
   and S3 access.

2. **Create the results bucket** if it doesn't exist.
   ```bash
   aws --profile tkf-gpu s3 mb s3://evolmoves-results --region us-east-1
   ```
   ~1 min.

3. **Write one SkyPilot task YAML per Tier task**, in
   `launch/`:
   - `launch/tier-2.6-sbc-full.yaml`
   - `launch/tier-3.1-lhs-moveweights.yaml`
   - `launch/tier-3.4-phaseE3-redux.yaml`  (smoke test for the
     pipeline)
   - ...
   ~30 min per YAML, mostly copy-paste from the template in §3.1
   above.

4. **Smoke test on a tiny job first.**  Take an existing fixture,
   e.g. `survey-E2c-8leaf-k0.9-no-ladder.json` (which took ~7
   minutes locally), and submit it via SkyPilot.  Verify the
   end-to-end flow:
   - SkyPilot launches a spot instance.
   - The instance pulls the repo, installs Node, runs the
     harness.
   - Output lands in `s3://evolmoves-results/<task-id>/`.
   - Local `aws s3 sync` pulls it back; the paired-analysis
     script reads it.
   ~30 min, ~$0.05.

5. **Tier 3.4 redux** (low-stakes warm-up): re-run E.3a/E.3b on
   AWS, paired comparison against the current local in-progress
   E.3b run.  Confirms that A+B perf changes didn't perturb the
   recovered pTopo distribution.  ~30 min, ~$0.50.

6. **Tier 2.6 full SBC**: the first real win.  R=1000 synthetic
   problems, multi-move (AS + PGA + PG + treeScale + branchSlide),
   logL + tree-RF + alignment-column rank scalars.  Fan out 100
   jobs of 10 reps each.  ~1 day, ~$10.

7. **Tier 3.1 partial — LHS over move weights**: 32 design points
   × 4 reps × 5000 iter at the 8-leaf κ=0.98 fixture.  Pareto
   frontier of ESS-per-second against ASDSF.  ~hours, ~$10.

Steps 1-5 today (this session); steps 6-7 as soon as smoke
passes.

## 7. Risks and when to keep work local

- **Single chain on AWS is no faster than local.**  The MCMC inner
  loop is single-threaded by V8; spinning up a spot instance to
  run one chain wastes money and adds latency.  Don't do this for
  interactive debugging.
- **Spot preemption.**  A 30-minute job may get preempted at the
  29-minute mark; SkyPilot retries, but at the cost of wall-clock.
  Mitigation: use `auto` spot_recovery in the YAML; for the
  longest jobs (Tier 2.2 BAliBASE, ~hours), consider on-demand
  instances (~5× the cost; still trivial).
- **AWS-region drift.**  The existing SkyPilot file-mount buckets
  are in us-east-1; pin all new jobs to the same region to avoid
  cross-region transfer fees.
- **Forgetting to terminate.**  SkyPilot defaults to terminate-on-
  finish for spot tasks; verify this in `sky status` after the
  smoke test.  An idle spot c7i.4xlarge costs ~$5/day if left
  running.
- **Output sprawl.**  S3 is cheap but unbounded.  After each Tier
  task completes and is analysed locally, set a lifecycle policy
  (`aws s3api put-bucket-lifecycle-configuration ...`) to expire
  old objects after 30 or 90 days.

## 8. Decision points awaiting user

1. **Region.**  Default to **us-east-1** (where existing SkyPilot
   buckets live).  Alternative: us-west-2 if user has a closer
   region preference.  Defaulting unless user objects.
2. **Spot vs on-demand for the long jobs.**  Tier 2.2 BAliBASE
   chains run ~hours each; spot preemption could thrash.  Default
   to **spot with `auto` recovery**; user can switch to on-demand
   in the YAML if preemption rate is problematic.
3. **Concurrency cap.**  Default to **32 parallel jobs** per
   `sky launch` invocation to stay well below the AWS spot-quota
   default (typically 384 vCPUs).  Bumpable per-task.
4. **Phase E.3b finish locally or migrate?**  E.3b is currently
   running on the Mac (~2 hr remaining as of 2026-06-04 morning).
   Default: **let it finish locally** for the clean baseline,
   then move to AWS for the *next* job.  Alternative: kill it,
   restart on AWS.  Defaulting to "let it finish".

## 9. Renamings: drop "Phase A/B/C/D/E" labels, use canonical Tier-N.M

The recovery survey's internal "Phase A → E" labels were
sub-structure of Tier 3.4 (PT-ladder selection) and Tier 3.1
(synthetic recovery sweep).  Going forward in this plan we use
the canonical numbering from `experimental-plan.md`:

| Old label | Canonical |
|---|---|
| Phase A (shallow DNA baselines) | Tier 3.1 / 3.4 baseline |
| Phase B (4-leaf κ=0.98 multimodal) | Tier 3.4 ladder selection (4-leaf) |
| Phase C (4-leaf protein) | Tier 3.4 protein-alphabet pilot |
| Phase D (6/8-leaf scaling) | Tier 3.4 at-scale |
| Phase E.1-E.3 (8-leaf paired R=8, longer-chain) | Tier 3.4 at-scale firm-up |
| Phase E.4 (LHS over s_sub, s_indel) | subset of Tier 3.1 |
| Phase E.5 (adaptive PT implementation) | Tier 3.2 (adaptive scaling) |
| Phase E.6 (PG empirical-HR) | Tier 2.5(c) (extend empirical-HR coverage) |
| Phase E.7 (SBC re-attempt) | Tier 2.6 smoke (done, passed) |
| Phase E.8 (indel-rate sensitivity) | subset of Tier 3.1 |

Future planning artefacts and commit messages use the canonical
labels.
