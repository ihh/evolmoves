# Session handoff — 2026-06-04 (TS H-R bug, prior architecture, AWS migration, perf refactor, tier-doc reorg)

## ⚠️ CRITICAL BUG FOUND TODAY: `TreeScaling` Hastings ratio formula

The `TreeScaling` (TS) move's H-R formula has been wrong since the initial
implementation.  The old formula `(6 − 2 · nBranches) · logα` traced to
a LaTeX derivation in `doc/tex/main.tex` that assumed `|tree| = nseqs − 2`,
which is not the actual branch count for either the rooted or unrooted
binary tree conventions used in code.

The correct formula is **`n · logα` where n = nBranches**.

The chain's state lives in n-D branch-length space.  Even though TS is
a singular proposal (only moves along the 1-dim diagonal ray from any
starting state), detailed balance requires the M-H ratio to be DB-correct
w.r.t. the n-D target.  For an iid Exp(rate)^n prior on branch lengths,
the marginal of `total = Σ b_e` is Gamma(n, rate), whose density has an
extra `total^{n-1}` factor compared to a single-variable exponential.
That `n-1` exponent shows up as an α^{n-1} factor in the kernel HR
beyond the bare q-ratio α; combined: kernel HR = n · logα.

**Why missed for so long:** existing per-state DB diagnostics
(`_ultrastat_per_state_db`, `_stat_db_mixed_labeled_brlen`, etc.) bin
discrete state space and are insensitive to the branch-length marginal.
The proper-prior SBC ran today (`sbc-4leaf-k0.95-r10`) exposed it
immediately — chain consistently visited shorter bls than truths in 10/10
reps, all 5 calibration scalars failing.

**Diagnostic:** `ts/__tests__/_diag_ts_prior_marginal.test.ts` and
`ts/experiments/diag-ts-bs-chain.ts` — pure-TS and TS+BS chains with
~constant likelihood + Exp(rate) prior; chain should converge to iid
Exp(rate) per branch (total ~ Gamma(n, rate)).
- Old `(6 − 2·n)·logα = −6·logα`: SBC R=10 catastrophic.
- K=n=nBranches (correct): TS+BS chain converges to mean(bl)=1/rate=2,
  mean(total)=n/rate=12, 0% diagonal samples. Pure-TS-on-diagonal:
  mean(bl)=1/rate=2 (since total ~ Gamma(n, rate) and bl=total/n).
- K=1 was an incorrect intermediate fix; see commits dc18a62 (K=1) and
  0c231bc (K=n correction).

**LaTeX impact:** the §"Tree-scaling move" derivation needs amendment
(the old `α^{6−2n}` formula is incorrect).  Will propose in a separate
edit pending user approval.

**Re-validation needed:** all existing tests that involve TS — DB tests,
empirical-HR tests, the survey, the SBC machinery — should be re-run
with the fix to verify nothing regresses.  Per-state DB tests should
still pass (TS preserves the discrete state-binning structure even with
a wrong K — that's why they didn't catch the bug originally).

**SBC R=10 result with K=n fix** (2026-06-04 ~14:30 PDT):

| Scalar | Pre-K=n χ² (df=4) | Post-K=n χ² | p-value |
|---|---|---|---|
| logLikelihood | 7.0 | 7.0 | 0.14 |
| meanPairwiseIdentity | **40.0** | 7.0 | 0.14 |
| treeHeight | **31.0** | 5.0 | 0.29 |
| totalBranchLength | **40.0** | 4.0 | 0.41 |
| alignmentLength | **40.0** | 1.0 | 0.91 |

All χ² below the α=0.05 critical value (9.49); kernel **appeared** calibrated.

**BUT — R=910 κ=0.98 AWS SBC reveals the R=10 result was underpowered.**
With 91 finished shards × 10 reps = R=910, all 5 scalars chi²(df=9) > 998
(p≈0).  Histograms are bin-0 heavy: chain consistently has higher logL /
longer bl / longer alignment than the truth.  Chain drifts AWAY from
truth and never returns.  The R=10 κ=0.95 histograms ALSO had this
bin-0 bias ([5,2,1,0,2] etc) — the chi² < critical "pass" was statistical
noise at low R.

**Root cause:** the SBC used `runMCMC` (single chain), not
`runReplicaMCMC`.  At κ ≥ 0.95 — the survey's documented mixing-stress
regime — single-chain fails to bridge posterior modes even with TS+BS,
per memory `project_replica_value_likely_at_scale`.  See newly-saved
memory `feedback_apply_replica_exchange_lesson`.

**Current status:** RE has been wired through `runReplicaMCMC` →
`sbc.ts` → `run-sbc.ts` (`replicaLadder` JSON field).  Two R=2 local
pilots are running with the survey's T=[1, 1.5, 2] ladder, swapInterval
50:
- `sbc-4leaf-k0.95-R2-RE.json`
- `sbc-4leaf-k0.98-R2-RE.json`

If their rank histograms look healthier than the no-RE result, the
next step is a smaller, targeted R≈40-80 AWS run with RE.  Cost: TBD
(RE multiplies per-shard wall time by ladder length ≈ 3×).  **Do NOT
relaunch R=1000 without confirming the pilot.**

---

# Session handoff — 2026-06-04 (AWS migration + perf refactor + tier-doc reorg)

This supersedes the prior 2026-05-24 AlignSubtree-investigation handoff
(the bugs it described — AS direct-repeat bias, PG/PGA length-correction
sign, ComposeTriadPath J/I ambiguity, TKF92 γ Taylor threshold — have
all been resolved; the old handoff body is recoverable from git
history).

## What's in flight right now (2026-06-04 ~10:30 PDT)

### 1. Phase E.3a / E.3b — DONE ✓ (2026-06-04 PDT morning)
- E.3a (no-ladder, 10K iter): mean pTopo_T = 0.625 ± 0.046, pTopo_D = 0.072 ± 0.058
- E.3b (ladder T=[1,1.5,2], 10K iter): mean pTopo_T = 0.578 ± 0.046, pTopo_D = 0.102 ± 0.098
- Paired (n=6): no significant difference (Wilcoxon p=1.00 on pTopo_T, p=0.625 on pTopo_D).
  At 10K iter with longer chains, ladder doesn't help on the 8-leaf κ=0.98 fixture.
- Consistent with prior memory note (`project_replica_value_likely_at_scale.md`):
  replica value likely real at larger problem sizes, not detectable here.
- Raw output: `/private/tmp/claude-501/-Users-yam-evolmoves/.../tasks/bx4vez7rv.output`

### 2. WeaveAlign DAG-MEA decoder — DONE ✓ (2026-06-04 PDT morning)
- Agent ID: `a90e674b93b33d992`
- Files committed: new `ts/consensus.ts` + `ts/__tests__/consensus.test.ts`
  (20/20 tests pass, full suite still at 391/391).
- Implementation: Herman/Novák/Lyngsø/Szabó/Miklós/Hein 2015 BMC
  Bioinformatics 16:108, doi:10.1186/s12859-015-0516-1.  Reference
  implementation: WeaveAlign (Java) at https://statalign.github.io/WeaveAlign
- Used downstream for: Tier 2.2 BAliBASE benchmark + any "give me one MSA"
  use case.  See `decodeMEA()` in `ts/consensus.ts`.
- Subtle algorithmic choice noted in source: observed-adjacency rule for
  edges (not paper's coordinate-encoded f_S=f_P rule) — matches WeaveAlign's
  effective behaviour and is simpler from `MSAColumn` input.  Kahn's
  algorithm catches cycles explicitly.

### 3. AWS migration — pivoted to plain AWS CLI; smoke iterating
- **SkyPilot dropped 2026-06-04** after its persistent api-server
  cached invalid env-var credentials (account `410987773811`, not
  the tkf-gpu account `618647024028`) and refused to refresh from
  the profile.  Confirmed via `sky check aws` reporting the wrong
  account.  Same controller-wedge phenomenon the user warned about.
- **New approach: `scripts/aws/launch-config.sh <config-name>`**.
  Pure bash, calls `aws ec2 run-instances` with spot pricing +
  instance-type fallback list (c6i/c5/c6a/c7i/m-family 4xlarge).
  Three-layer failsafe (trap+poweroff, instance-init terminate
  behavior, cron-watchdog).  See `doc/plans/aws-execution.md`
  §"2026-06-04 pivot" for the full justification + failsafe table.
- Files now in tree:
  - `scripts/aws/launch-config.sh` — main launcher
  - `scripts/aws/preflight.sh` — spend cap + concurrent-instance cap
  - `scripts/aws/kill-stale.sh` — watchdog (any evolmoves-tagged
    instance > 6h old → terminate)
  - `launch/run-config.yaml.skypilot-archived` — old YAML, kept for reference
- AWS profile: `tkf-gpu`.  IAM user: `claude-orchestrator` in account
  618647024028.  Instance profile reused: `skypilot-v1`
  (S3FullAccess + EC2FullAccess; trust policy allows ec2.amazonaws.com).
- Bucket: `s3://tkf-mixdom-gpu-618647024028/evolmoves/...`.
- **Critical workflow rule**: always run `aws`/`sky` from a subshell
  with `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN;
  export AWS_PROFILE=tkf-gpu`.  The launcher does this internally, but
  any ad-hoc check must do it too — otherwise stale env-var creds
  override the profile.
- Smoke iterations (all 4 done 2026-06-04 ~11:00 PDT):
  1. **#1 (i-0e0f3bec27b24077b)** — terminated 2 min, no S3 output.
     Root cause: Ubuntu 22.04 base AMI has no `aws` CLI; trap
     couldn't upload.  Fix: `apt-get install -y awscli` first.
  2. **#2 (i-0edca91102d911480)** — `tsx: No such file or directory`
     at harness invocation.  Root cause: `npm install --omit=dev`
     skipped `tsx` (devDependency).  Fix: drop `--omit=dev`.
  3. **#3 (i-0b6dbc76af2f0b459)** — `TypeError: bk.startsWith is not
     a function` in `recovery.ts:458`.  Root cause: `git archive HEAD`
     shipped the committed tree, but the BranchKey refactor
     (commits 168dbe5/e9a81d0) left `recovery.ts` still using
     string `startsWith`; the user's working tree had the fix
     uncommitted.  Fix: ship working tree via `tar` not `git archive`.
  4. **#4 (i-00936208464c2ab61)** — **PASSED ✓**.
     141.3s on c6i.4xlarge, 4 reps × ~36s.  All outputs at
     `s3://tkf-mixdom-gpu-618647024028/evolmoves/survey-E2c-8leaf-k0.9-no-ladder/20260604T175244Z/`.
     Instance auto-terminated cleanly via the EXIT trap.

### 4. Security incident — IMPORTANT
- 2026-06-04: I leaked an AWS access key + secret to chat by running
  `env | grep AWS_` and printing the output.  The user rotated the
  key.  The leaked credential was for a DIFFERENT IAM identity than
  `tkf-gpu` (env-var source still unknown — somewhere in user's
  shell startup).  Rules I'm now following:
  1. Never run `env`, `printenv`, `set`, `cat` on credential files,
     or `echo` of credential env vars.
  2. Use only `aws sts get-caller-identity` (returns identity, not
     key material) and `aws configure list` (masks secret bodies to
     last 4 chars) for credential introspection.
  3. Never type any portion of any access-key ID or secret in prose,
     even prefixes.  Refer to keys by description ("the tkf-gpu key",
     "the leaked key") only.
- Future agents must follow the same rules.

## Plans (canonical refs)

| Plan | What it covers |
|---|---|
| `doc/plans/experimental-plan.md` | Tier framework (Tier 1 correctness, Tier 2 effectiveness, Tier 3 hyperparam-opt). The canonical "where are we" reference. |
| `doc/plans/replica-ladder-and-kernel-mix-survey.md` | The recovery-survey Phase A–E sub-structure (= Tier 3.4 PT-ladder + part of Tier 3.1). |
| `doc/plans/aws-execution.md` | AWS execution plan (this session). |
| `doc/plans/competitive-platform-roadmap.md` | Long-tail BEAST/RevBayes-competitive features (F1-F6, ~48-82 PM, 3-5 calendar years).  **Currently deferred.** |
| `doc/plans/rust-port.md` | Rust → WASM + native CLI port; reframed today to put WASM-acceleration as the immediate goal, CLI as follow-on, GPU via wgpu calling shared WGSL shaders. |
| `doc/plans/webgpu-port.md` | WGSL/WebGPU port (new today).  4 hot kernels, three hosts (TS-browser, TS-Node, Rust+wgpu) on one shader source. |
| `doc/plans/jax-port.md` | JAX port; **reframed today as research/extensibility port, not primary reference**.  Optional. |

## Implementation tier hierarchy (project-local override of global standard)

Per `CLAUDE.md` §"Implementation tier hierarchy" (committed today):

| Role | Implementation | Status |
|---|---|---|
| Definitive correctness reference | **TypeScript** | The arbiter when tiers disagree |
| Production acceleration (paired) | **WebGPU/WGSL** + **Rust+WASM** | Planning; first kernels next |
| Research / batch / TPU port | **JAX** | Optional; not on critical path |
| Native-Rust CLI | (deferred) | Until a deployment niche demands |

**First-port kernel set (same for WebGPU and Rust)**:
1. Felsenstein pruning (easiest; subby's `~/subby/subby/webgpu/shaders/upward_step.wgsl` is the template)
2. SMIDE 2D Forward (machineboss anti-diagonal wavefront for Pattern A; cooperative-workgroup Pattern B for later optimisation)
3. Triad gap-block 2D Forward (variant of SMIDE)
4. Triad 1D Forward (Hillis-Steele prefix scan in log-semiring; machineboss `prefix-scan.wgsl` template)

## Remaining experiments

Use canonical Tier-N.M numbering (NOT "Phase A-E" — that's sub-
structure inside Tier 3.4).  Ordered by value:

### Immediate (waiting for AWS smoke to pass)
- **Tier 1.6 full SBC**: R≈1000 synthetic problems, all moves enabled,
  multi-scalar rank histogram.  Currently blocked locally as "weeks";
  AWS makes it ~1 day, ~$5-20.  Smoke-test passes → kick off.
- **Tier 3.1 partial — LHS over move weights**: 32-64 design points
  at the 8-leaf κ=0.98 fixture.  Pareto frontier of ESS-per-second
  against ASDSF.  AWS: hours, ~$10-50.

### Near-term (after the AWS layer stabilises)
- Tier 3.4 cleanup: re-run Phase B/D/E configs on AWS post-A+B-perf-
  refactor (BranchKey → number / directedMap memoise, 1.83× win).
- Tier 2.2 BAliBASE: ~20 families × 4 chains × 10⁶ iter.  Reads
  `balibase-bundle/` from s3://tkf-mixdom-gpu-618647024028.
- Tier 2.3 posterior-predictive checks.
- Tier 2.4 burn-in characterisation.

### Later
- Tier 3.1 full LHS sweep (64 LHS × all problem sizes).
- Tier 3.2 adaptive proposal scaling (Roberts-Rosenthal / Atchadé).
- Tier 3.3 BO over hyperparameters.

## Today's perf-refactor results (for context)

- **Phase A (BranchKey: string → packed integer)**: commit `168dbe5`.
  `parseBranch` was 22% of MCMC CPU on a 4-leaf workload; eliminated.
- **Phase B (directedMap memoisation)**: commit `e9a81d0`.
  `buildDirectedMap` was 16% of CPU; cached per (Tree, root) via WeakMap.
- **Combined apples-to-apples wall-clock win**: 1.83× on 4-leaf
  κ=0.98 numIter=2000 (41.6s → 22.7s).  Numerical kernels (SMIDE DP +
  Felsenstein + logSumExp + exp) now ~50% of CPU; tree-traversal
  hotspots gone.

## Yesterday's kernel bug fix (also relevant for the survey)

- **TKF92 γ catastrophic cancellation** at small `(μ-λ)·t`: commit
  `3113111`, 2026-06-03.  Threshold for the Taylor regime widened
  from `μ·t < 1e-8` to `(μ-λ)·t < 1e-6` with a two-term Taylor.
  LaTeX §"Calculations in log space" updated.  Regression test at
  `ts/__tests__/_diag_triad_logT_underflow.test.ts`.

## Memory notes that matter

- `memory/project_tier_hierarchy_override.md` — project-local
  override of the global "reference algorithm" standard.
- `memory/project_replica_value_likely_at_scale.md` — empirical
  picture of replica-PT's value at scale.
- `memory/feedback_no_wild_guess_hypotheses.md` — strict no-
  wild-guess policy.
- `memory/feedback_say_what_you_do.md` — never announce one action
  then quietly take another.
- `memory/feedback_dont_pipe_long_tasks_to_tail.md` — `| tail -N`
  buffers stdout until producer exits.
- `memory/feedback_always_use_checkpoint_resume.md` — every long
  MCMC test MUST use checkpoint/resume.

## Recent commits (last 24h)

```
a8898bd AWS execution: SkyPilot direct-cluster harness + safety scripts
c065adc Add AWS execution plan (SkyPilot-orchestrated Tier 2/3 experiments)
22d0958 Project-local tier hierarchy: override global "reference algorithm" standard
f142296 Reframe Rust port + add WebGPU port plan
571f944 Add in-process MCMC CPU-profile worker
e9a81d0 B: directedMap memoisation for Tree navigation
168dbe5 BranchKey: string → packed integer (Phase A of profile-driven perf fix)
59e1194 Paired-statistics analyzer for recovery harness runs
2b1143a Phase E.3: longer-chain saturation test at 8 leaves
4e49ea5 Phase E: expanded plan + configs (E.1 firm-up, E.2 κ-sweep)
bba6cf1 Add competitive platform roadmap
16b0dd7 Add Phase D survey configs (D.1-D.4): 6/8-leaf at-scale tests
76b3375 isValidHistory: enriched failure reasons in runner guards
3113111 Fix TKF92 γ catastrophic cancellation at small (μ-λ)·t
```

## Methodology rules (still active)

- **LaTeX is primal.** `doc/tex/main.tex` is the authoritative spec.
  Don't edit without explicit user permission (propose first).
- **Don't churn production code on speculation.**  Diagnostic tests
  go under `ts/__tests__/_*.test.ts` during investigations.
- For MCMC convergence-failure investigations: follow
  `doc/mcmc-diagnostic-protocol.md` — 8-phase sequential protocol.
- No bucketing, no Eureka claims without quantitative validation,
  NaN-guard everywhere.
