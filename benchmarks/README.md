# Cross-tool benchmarks (F4.5)

Side-by-side comparison of EvolMoves against **BEAST2**, **RevBayes**, and **BAli-Phy** on two axes:

- **Performance** — effective samples per second (ESS/s), scored with EvolMoves's own
  `effectiveSampleSize` over each tool's trace, reported per quantity and as the bottleneck.
- **Consistency** — do the tools agree on the *posterior*? For each shared quantity (log-likelihood,
  tree length, tree height, κ, α, …) the harness compares each pair of tools' posterior means scaled by
  Monte-Carlo standard error, `|Δmean| / √(MCSE_a² + MCSE_b²)`. A z within a few units = agreement within
  MC error; a large z flags a genuine disagreement (mismatched model or a bug), not slow mixing.

The unifying trick: **all four tools write a Tracer-readable tab-delimited `.log`** (BEAST `tracelog`,
RevBayes `mnModel`, BAli-Phy `C1.log`, EvolMoves `--trace`), so one parser + one ESS estimator compare
them apples-to-apples.

## Layout

```
benchmarks/
  cases/            # BenchmarkCase specs (JSON) — the shared, tool-neutral model description
  datasets/         # input alignments (FASTA)
  fixtures/         # sample Tracer logs from each tool (parser tests)
  results/          # run outputs + emitted configs (gitignored)
ts/benchmarks/
  spec.ts           # BenchmarkCase type + validation
  tracer-log.ts     # the shared Tracer-format parser
  metrics.ts        # ESS/second + posterior-consistency stats
  adapter.ts        # the ToolAdapter contract
  adapters/*.ts     # one adapter per tool (emit config + command, declare column map)
  run.ts            # the driver (emit → run installed tools → parse → compare)
  report.ts         # Markdown report (machine-tagged)
  index.ts          # CLI entry + adapter registry
```

## Running

```bash
# Prepare + run a case (runs the tools whose binaries are on PATH; emits configs for the rest):
npm run bench -- benchmarks/cases/globins-fixed-lg.json --out report.md

# Smoke test (runs EvolMoves end-to-end through the harness; the externals are emitted + skipped):
npm run bench:smoke
```

EvolMoves runs via the in-repo `tsx` CLI (no global install needed). BEAST2 / RevBayes / BAli-Phy run
only if their binary (`beast` / `rb` / `bali-phy`) is on `PATH`; otherwise their config is emitted into
`benchmarks/results/<case>/` and they're reported as *skipped — config emitted*, so you can prepare a
case on one machine and run it on another.

## Adapter status

| Tool | fixed-alignment | joint alignment+tree | emitter | validated against a live run |
|---|:--:|:--:|---|:--:|
| EvolMoves | ✓ (`--electric-monk`) | ✓ | full | ✓ (smoke) |
| BAli-Phy | ✓ (`--imodel=none`) | ✓ | v1 | ✗ — not yet run here |
| BEAST2 | ✓ | — (cannot co-sample the MSA) | v1 XML | ✗ — XML template needs live confirmation |
| RevBayes | ✓ | — | v1 Rev | ✗ — Rev template needs live confirmation |

The three external emitters produce best-effort configs with correct trace-column maps; they have **not**
yet been run to completion against the actual tool (none is installed on the dev box). Hardening them —
confirming each config runs and its logged column names — is the open follow-up. A `BenchmarkCase` with
`fixedAlignment:false` (joint) applies only to BAli-Phy + EvolMoves; BEAST2/RevBayes are skipped as N/A.

## Adding a tool

Implement `ToolAdapter` (`ts/benchmarks/adapter.ts`): `emit(case, ctx)` returns the config files, the run
command(s), the produced `logFile`, and a `columnMap` from shared quantities to that tool's log columns.
Drop a sample log under `fixtures/` and add a parser assertion. That's it — ESS/s, consistency, and the
report are all tool-agnostic.
