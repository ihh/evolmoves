# AWS execution plan: plain-CLI orchestrated Tier-2 and Tier-3 experiments

Status: draft (2026-06-04).  Companion docs: `experimental-plan.md`
(tier definitions), `replica-ladder-and-kernel-mix-survey.md` (the
Tier-3.4 PT-ladder slice already done locally), `competitive-platform-roadmap.md`
(downstream phases F1-F6 — out of scope for this plan).

## 2026-06-04 pivot — SkyPilot dropped, plain `aws ec2` instead

The original draft of this plan (still preserved in §3 below) used
**SkyPilot** for orchestration.  In practice SkyPilot wedged: its
persistent API-server daemon cached invalid credentials (loaded from
shell env-vars present at first install) and refused to refresh them
even after `aws sts get-caller-identity --profile tkf-gpu` confirmed
the profile-based identity was correct.  AMI lookups failed with
`Image not found in region`, even for AMIs explicitly verified
available by the same boto3-equivalent calls run outside SkyPilot's
api-server.  This matches the prior history the user warned about:
"the controller has always gotten wedged when you've tried to use it".

The pivot: **plain `aws ec2 run-instances` driven by a small bash
script**, `scripts/aws/launch-config.sh`.  Every SkyPilot failsafe is
replicated in <10 lines of bash; observability is lost, safety is not.
See §3.1 below for the new template.  The original SkyPilot YAML is
archived at `launch/run-config.yaml.skypilot-archived` for reference
and is not used.

| What SkyPilot was giving us | Plain-AWS equivalent |
|---|---|
| Auto-terminate on job exit (`--down`) | `InstanceInitiatedShutdownBehavior=terminate` at launch + `shutdown -h now` in user-data |
| Idle auto-stop (`--idle-minutes-to-autostop`) | `trap 'shutdown -h now' EXIT` in user-data + `/etc/cron.d/evolmoves-watchdog` cron that powers off after `MAX_RUN_SECONDS + 30min` slack |
| 4h hard wall-clock cap | `timeout 14400 ...` wrapping the harness — already there |
| Spot recovery (`failover`) | Not actually wanted for our use; if a replicate is preempted we relaunch it and S3-stored checkpoints survive |
| `sky status` cluster registry | `aws ec2 describe-instances --filters "Name=tag:Project,Values=evolmoves"` |
| `sky cost-report` | AWS Cost Explorer or `aws ce get-cost-and-usage` |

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
   Tier 1.6 (full SBC) are all currently *impractical* on a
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

## 3. Orchestration: plain `aws ec2 run-instances` via `launch-config.sh`

(The original SkyPilot-based section is preserved in §3-archived
at the bottom of this file.)

Each independent `(config, replicate)` job becomes one invocation of
`scripts/aws/launch-config.sh <config-name>`.  The script:

1. Scrubs stale AWS env-var credentials, forces `AWS_PROFILE=tkf-gpu`,
   and verifies `aws sts get-caller-identity` returns account
   `618647024028`.  Aborts loud if not.
2. Looks up the latest Canonical Ubuntu 22.04 amd64 AMI dynamically.
3. Bundles the working tree via `git archive HEAD --format=tar.gz`
   and uploads to `s3://tkf-mixdom-gpu-618647024028/evolmoves/repo-bundles/`.
4. Composes user-data inline (with `trap 'shutdown -h now' EXIT` and
   `/etc/cron.d/evolmoves-watchdog` for redundant termination paths).
5. Calls `aws ec2 run-instances` with spot pricing, the existing
   `skypilot-v1` IAM instance profile, `InstanceInitiatedShutdownBehavior=terminate`,
   and a candidate-list fallback over instance types until one has
   spot capacity.

Embarrassing parallelism comes from invoking the script N times in
parallel from the local shell (or via GNU `parallel`).  No controller
is involved.

**Why not SkyPilot.**  See the 2026-06-04 pivot note at the top of
this file.  The persistent api-server caches credentials and is
hard to reset; in practice it was repeatedly wedging.

**Why not Batch or Step Functions.**  Both require extensive
boilerplate the user judged premature for this stage.  The bash
launcher is enough to fan out `O(100)` independent jobs from a
local shell loop or GNU `parallel`.

### 3.1 Job template — one EC2 instance per job

See `scripts/aws/launch-config.sh` for the live script.  Key
parameters embedded:

- **Region:** `us-east-1` (matches existing project buckets).
- **Instance types (in fallback order):** `c6i/c5/c6a/c7i.4xlarge`
  then `m6i/m5/m6a/m7i.4xlarge` (16 vCPU, 32+ GiB).  Cheapest first;
  fall through on `InsufficientInstanceCapacity`.
- **AMI:** latest `ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*`
  resolved by `aws ec2 describe-images` at launch time.
- **IAM:** existing `skypilot-v1` instance profile (S3FullAccess +
  EC2FullAccess).  Reused, not reinstalled.
- **Spot:** `--instance-market-options "MarketType=spot,
  SpotOptions={MaxPrice=0.40,InstanceInterruptionBehavior=terminate,
  SpotInstanceType=one-time}"`.  No auto-recovery (we relaunch
  manually on preempt; the harness checkpoints to S3).
- **Storage:** ephemeral 30 GiB gp3 root, `DeleteOnTermination=true`.
- **Repo sync:** `git archive HEAD --format=tar.gz | aws s3 cp -`
  uploads a per-launch tarball; user-data downloads and extracts.
- **Output:** `s3://tkf-mixdom-gpu-618647024028/evolmoves/<config>/<ts>/`
  containing `stdout.log`, `stderr.log`, `ckpt/`, `user-data.log`.

Launch one config:

```bash
scripts/aws/launch-config.sh survey-E2c-8leaf-k0.9-no-ladder
```

For N parallel jobs:

```bash
for cfg in survey-{E3a,E3b,...}; do
  scripts/aws/launch-config.sh "$cfg" &
done
wait
```

Each instance is independent; failures in one don't affect others.

### 3.2 Pulling results

```bash
aws --profile tkf-gpu s3 sync \
  s3://tkf-mixdom-gpu-618647024028/evolmoves/<config>/<ts>/ /tmp/results/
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
| **Tier 1.6 full** | SBC, R≈1000 synthetic problems, all moves enabled, multi-scalar rank histogram + χ² test. Currently blocked locally as "weeks of compute". | The single highest-value test we haven't run; rejects whole classes of kernel bias. | ~1 day on one c7i.16xlarge, or ~half-day with fan-out (10× c7i.4xlarge) | ~$5–20 |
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

6. **Tier 1.6 full SBC**: the first real win.  R=1000 synthetic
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
| Phase E.6 (PG empirical-HR) | Tier 1.5(c) (extend empirical-HR coverage) |
| Phase E.7 (SBC re-attempt) | Tier 1.6 smoke (done, passed) |
| Phase E.8 (indel-rate sensitivity) | subset of Tier 3.1 |

Future planning artefacts and commit messages use the canonical
labels.
