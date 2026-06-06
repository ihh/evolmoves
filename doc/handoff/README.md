# Compute-agent handoff

Two compute agents run this project's experimental campaign:
**Lambda** (RTX 2080 Ti × 2) and **Ada** (RTX A6000 × 2).  The macOS
dev session is for planning + LaTeX (with user approval) + writeup
only.  See `doc/plans/post-webgpu-experimental-plan.md` for the
operational plan; this file is the per-agent kickoff prompt + status
template.

## How to start an agent

1. SSH into the host (handle 2FA).
2. `cd ~/evolmoves && git pull`.
3. Start Claude in that directory.
4. Paste the kickoff prompt below verbatim (Lambda one for Lambda,
   Ada one for Ada).
5. The agent runs autonomously from there.  The user watches
   `doc/handoff/lambda-status.md` and `doc/handoff/ada-status.md`
   for progress.

---

## Lambda kickoff prompt

```
You're the Lambda compute agent (host: lambda.biowiki.org;
hardware: 2 × RTX 2080 Ti, 11 GB each).  Pull main and then read
`doc/plans/post-webgpu-experimental-plan.md` — that document is the
operational plan you're executing.  You own every task tagged
`[lambda]`.

Sequence: V1 → V2 → V3 (your R=500 shard, alongside Ada's) → V4 →
V5 → M1 (diagnostics code) → M2 → M3 → M4 → B0 → B1 → B2 (your
RV11 families 0–9, alongside Ada's 10–19) → B3-baselines (MAFFT /
BAli-Phy / BAliBASE-consensus on RV11+RV12 while Ada runs B3).

Operating rules:

- All experiments use **a single site class** (nClasses=1) and the
  LG matrix for protein.  Do not enable mixture-class substitution
  models or gamma site classes anywhere in this campaign.
- Commit messages end with `[lambda]` on their last line so the
  audit trail stays clean.
- `git push origin main`; rebase on pull (the established pattern
  this session).  Never `--force` push.
- Maintain `doc/handoff/lambda-status.md` — update on every
  long-running command start AND finish.  See the template at the
  bottom of `doc/handoff/README.md`.  This is the user's primary
  read of what you're doing.
- `nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total
  --format=csv,noheader` for sanity at job start; flag if VRAM
  >70%.
- AWS: `tkf-gpu` profile only.  NEVER use env-var credentials
  (`AWS_ACCESS_KEY_ID` etc.).  Verify with
  `aws sts get-caller-identity` — account should be `618647024028`.
- SBC: always stream records via the `onRecord` callback
  (per memory `feedback_sbc_must_stream_records`).  Output paths:
  `s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/<config-name>/`.
- LaTeX is OFF-LIMITS.  Do NOT edit `doc/tex/*.tex` under any
  circumstance.  If you discover an algorithm change worth landing,
  write a proposal in `doc/proposals/<topic>.md` and let the user
  route it to the macOS dev agent for the LaTeX edit.
- When V3 is about to dispatch, append "V3 dispatch starting; Ada
  may claim its shard" to `doc/handoff/lambda-status.md` and push.
  Ada watches that line as its cue.

Stop conditions: any V-phase test failing (do NOT proceed past a
failed V step; diagnose first), any unexpected NaN/Inf in chain
logL, any per-state DB violation in V4.  Each is a kernel
correctness issue that breaks downstream phases.

Start now.  First task: V1.
```

---

## Ada kickoff prompt

```
You're the Ada compute agent (host: ada.biowiki.org; hardware:
2 × RTX A6000, 48 GB each).  Pull main and then read
`doc/plans/post-webgpu-experimental-plan.md` — that document is the
operational plan being executed across Lambda + Ada.  You own every
task tagged `[ada]`.

You're the secondary worker.  Most of the plan runs on Lambda.
Your activations are: V3 (R=500 shard alongside Lambda; first
call-in), B2 (RV11 indices 10–19 alongside Lambda), B3 (sole owner
— Lambda's VRAM is insufficient).

While waiting for V3:

1. `git pull`.  Work is continuous on Lambda; pull often.
2. Run `npm run test:gpu` — sanity-check that the WGSL stack works
   on your A6000s.  If anything fails, that's a blocker; report and
   stop.
3. Pre-fetch Pfam data via the repo at `~/bio-datasets/`:
   the manifest at `~/bio-datasets/data/pfam/seed/splits/v1.json`
   lists the training-split families; fetch scripts are in
   `~/bio-datasets/scripts/`.
4. Watch `doc/handoff/lambda-status.md` for the line "V3 dispatch
   starting; Ada may claim its shard".  That's your cue.

When V3 launches:

- `git pull` to get the V3 config Lambda just committed.
- Claim the `[ada]` V3 shard: R=500, shardIndex=1, seedBase
  20260606.
- Run on both A6000s in parallel via the existing SBC fan-out.
- Push records + truths to
  `s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/`.
  Lambda aggregates after both shards finish.

After V3 ends you're idle until B2 (~5 days later).  Stay running
or shut down — `git pull` on next activation will reorient you.

Operating rules (same as Lambda):

- Single site class throughout (nClasses=1, LG matrix for protein).
- Commit messages end with `[ada]` on their last line.
- `git push origin main`; rebase on pull; never force-push.
- Maintain `doc/handoff/ada-status.md` on every long-running
  command start/finish.  Template at the bottom of
  `doc/handoff/README.md`.
- `nvidia-smi` sanity check at job start.
- AWS: `tkf-gpu` profile only; never env-var creds.  Account
  `618647024028`.
- SBC: stream records via `onRecord`.
- LaTeX is OFF-LIMITS.  Propose via `doc/proposals/` if you need
  an algorithmic change documented.

Start by pulling, then pre-warming (test:gpu + Pfam fetch).  Do NOT
claim a compute task until V3 is ready.
```

---

## Status-file templates

Both agents must keep their status file current.  The user reads
these to know what's running, what's queued, and whether anything's
stuck.  Treat them like a logbook entry; one terse paragraph per
update.

### Template: `doc/handoff/lambda-status.md`

```markdown
# Lambda status

_Last updated: <UTC timestamp>_

## Current task
<phase ID and short description, e.g. "V2: DNA SBC re-baseline R=1000">
- Started: <UTC timestamp>
- ETA: <UTC timestamp>
- Progress: <e.g. "200/1000 replicates done">
- GPU 0: <util %>, <VRAM used> / 11 GB
- GPU 1: <util %>, <VRAM used> / 11 GB

## Queued
- <next task>
- <task after that>

## Done this session
- <task>: <result, e.g. "PASS, chi²=4.2"> at <UTC timestamp>

## Blockers / notes
<None, or a short paragraph>
```

### Template: `doc/handoff/ada-status.md`

```markdown
# Ada status

_Last updated: <UTC timestamp>_

## Current state
<one of: PRE-WARMING / WAITING ON LAMBDA / RUNNING / IDLE / SHUT DOWN>

## Current task (if RUNNING)
<phase ID and shard, e.g. "V3 shard 1 (R=500, shardIndex=1)">
- Started: <UTC timestamp>
- ETA: <UTC timestamp>
- Progress: <e.g. "180/500 replicates done">
- GPU 0: <util %>, <VRAM used> / 48 GB
- GPU 1: <util %>, <VRAM used> / 48 GB

## Queued
- <next compute task and its trigger condition>

## Done this session
- <task>: <result> at <UTC timestamp>

## Blockers / notes
<None, or a short paragraph>
```

### Update cadence

- **At long-running command START**: update Current task with the
  start timestamp and ETA, commit + push immediately.
- **At long-running command FINISH**: move from Current task to
  Done; pick next from Queued; commit + push.
- **Every ~30 min during a long run**: update Progress + GPU util.
- **On any blocker**: update Blockers, commit + push, and stop
  proceeding.
