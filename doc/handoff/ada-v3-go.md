# Ada — V3 GO (single runbook)

You are the **Ada** compute agent. This file is your *complete* V3 instruction —
you need no other. It **supersedes** the original kickoff's V3 entry (the
"shardIndex=1, R=500, two GPUs" plan is dead).

## 1. Run this

```
cd ~/evolmoves && git pull
npm install                                   # idempotent; safe to run
scripts/run-sbc-local.sh v3-protein-4leaf-r1000 20 39 /tmp/evolmoves-v3
```

That launches **your half of V3** — shardIndex **20–39** (global replicates
500–999) — as 20 parallel CPU processes (one per core). **~15–20 hr.**
Resume-safe: if it dies, re-run the *exact same command* — it skips completed
reps. **Never wipe `/tmp/evolmoves-v3`.**

## 2. Back up to S3 (start right after launching)

```
AWS_PROFILE=tkf-gpu aws sts get-caller-identity        # expect account 618647024028
nohup bash -c 'while true; do sleep 900; AWS_PROFILE=tkf-gpu aws s3 sync /tmp/evolmoves-v3 s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/ada/ --exclude "*/config.json" --no-progress; done' >/tmp/evolmoves-v3/s3sync.log 2>&1 &
```

## 3. While it runs

- `nvidia-smi` once. This box's node has a Dawn adapter, so you'll likely see
  **GPU 0 with some Dawn memory + low util (0–13%)** — that's Felsenstein/triad
  offloading to the otherwise-idle GPU. **This is fine** (f32, parity-tested →
  SBC-valid; appears help-or-neutral). `forceCpuForward` only gates the SMIDE
  Forward, not these. Only force all-CPU (`export EVOLMOVES_DISABLE_WGSL=1` +
  relaunch) if GPU mem climbs toward the card limit under the 20 processes.
- Maintain `doc/handoff/ada-status.md`: set state RUNNING + start time; every
  ~30 min update progress:
  `cat /tmp/evolmoves-v3/shard-*/truths.jsonl | wc -l`  (target **500**).
- A single kernel exception drops+logs that one replicate and continues
  (DB-safe). **Blocker** = `nChainErrors` climbing across shards, or any
  `unreachable`/OOM/NaN in a `run.log` → stop and report.

## If your run is ALREADY going (GPU showing activity)

If your swarm is already running with GPU activity (Dawn mem/util on GPU 0),
that's Felsenstein/triad offloading to the idle GPU — **fine and SBC-valid** (f32,
parity-tested; Lambda's half runs f64 on CPU since its node lacks a Dawn adapter,
and pooling disjoint replicate ranges across f32/f64 is OK). **Let it run.** Only
force all-CPU (`export EVOLMOVES_DISABLE_WGSL=1` + relaunch fresh) if GPU mem
climbs toward the card limit — and note a *resume* after that mixes f32/f64 within
a shard, so only do it if actually needed.

## 4. When done

Note completion in `doc/handoff/ada-status.md`. Lambda (running shards 0–19,
syncing to `.../v3-protein-r1000/lambda/`) aggregates both halves:
`python3 scripts/sbc/aggregate.py s3://tkf-mixdom-gpu-618647024028/evolmoves/sbc/v3-protein-r1000/`.
Pass = pooled χ²(logL) ≤ 10 after confirming the per-rep `signalGap` distribution
is unsaturated on the full R=1000 (probe says 0% saturated).

## What V3 is (one paragraph, for context only)

First protein-scale SBC. 4-leaf LG protein, single site class (nClasses=1).
Regime: κ=0.95 (λ=0.475, μ=0.5), r=0.9 → mean leaf L≈141 (max ~485); treeHeight
1.0 via Exp(rate 6.0) → unsaturated. Full envelope (config omits `bandWidth` ⇒
K=Infinity so r=0.9 indels aren't clipped); `forwardMemoryBudget=1e5` ⇒
linear-space recursion on the big reps. CPU only (`forceCpuForward`). Config:
`ts/experiments/sbc-configs/v3-protein-4leaf-r1000.json`, seedBase 20260606
(shared with Lambda ⇒ paired truths).

## Hard rules
Single site class (nClasses=1, LG) only. Never edit `doc/tex/*`. Commit messages
end with `[ada]`. `git push`; rebase on pull; never force-push.
