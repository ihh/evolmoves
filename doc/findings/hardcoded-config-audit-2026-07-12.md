# Audit: hidden / hardcoded config defaults & overrides (2026-07-12)

**Principle (Ian):** every default or override should be a **documented CLI/manifest option with a
documented default**. **Do NOT bury hardcoded defaults or overrides.** **API usage must match CLI &
manifest** (a direct-API caller that omits an option gets the SAME default the CLI documents).

This audit (two agents, whole `ts/` tree) is processed against that pattern. Each item is tagged:
- **EXPOSE** — permits the pattern: add/point a `--flag` (options-spec) + manifest key, documented default.
- **ALIGN** — the option already exists; a code path uses a DIFFERENT hardcoded default/override → make
  it honor the option (and make the API default match the CLI default).
- **EXCEPTION** — does NOT fit "documented CLI option": a correctness guard / self-tuning start / bit-
  identical perf crossover / should-throw-not-cap. Rationale given. (Still must not silently alter a
  user-relevant result.)

Trigger: the `--max-seconds` wall cap was `?? 1800` in six places with NO options-spec default — the
exemplar. Now fixed (no default cap). This audit finds the rest.

---

## APPLIED (2026-07-13)

All items dispositioned per Ian's pattern ("documented CLI/manifest option with a documented default;
API must match CLI"). Validated by the fast suite (no new failures beyond the pre-existing
ledger-sqlite native-binding, mcp-SDK, spec.ts jest-match, and tracer-log-fixture reds).

- **H1 — EXPOSED.** `--max-internal-seq-len-ratio <r>` (default 2) + `--max-seq-length <n>` (Infinity) +
  `--max-branch-length <t>` (Infinity), all in `options-spec.ts`, wired through `run-analysis.ts` to the
  existing `MCMCConfig` cap fields. The hidden `?? 2` is now a documented default.
- **M2 — ALIGNED.** Runner fallbacks now match the documented CLI defaults: `essMetric ?? 'alignment'`
  (mcmc-runner.ts:4448, replica-mcmc.ts:1023), `logScaleBound ?? 0.1` (mcmc-runner.ts:3936),
  `reattachAttachBeta ?? 0.1` (mcmc-runner.ts:3848 — was `?? 1`, inconsistent with its own sibling at :3837).
  CLI callers were already shielded (the CLI passes every value); this fixes direct-API callers.
- **M1 — ALIGNED.** The Mode-2 node-time + clock-rate scaling moves now honor `--scale-bound`
  (run-analysis.ts:1285-1286, was hardcoded 0.5). `--scale-bound` help updated to say it covers both modes.
- **M4 — EXPOSED.** `--indel-kappa-max <k>` (default 1 = the full natural support U(0,1)); wired into
  `indelRatesPrior`'s `kappaRange` (run-analysis.ts:603). Default preserves the current prior (no silent
  reshaping); a user can lower it to avoid the κ→1 length-runaway tail. (The H1 length cap is the actual
  runaway guard for MCMC.)
- **M5 — EXPOSED.** `--dynfield-arch-conc <a>` (default 0.5, deliberately sparse) → `dynOpts.alphaPrior`
  (run-analysis.ts:1059). The load-bearing 0.5 is no longer buried in column-dynfield.ts.
- **E4 — THROW + self-sizing window.** `simulator.ts:ForwardSampleBranch` no longer silently truncates the
  descendant-length tail. The window now GROWS until the boundary-cell mass < 1e-12 (a self-sizing generous
  maxYLen), and only THROWS if even a 200k window stays binding (a true κ→1 runaway with no finite mean
  length). Bit-neutral for any seed whose length quantile fell inside the old window.
- **M3 — DOCUMENTED.** `--diagnostic-interval` help now states the minimum-8 clamp.
- **H2 — EXPOSED (benchmark schema).** `BenchmarkPriors` + `resolvePriors(c)` added to
  `ts/benchmarks/spec.ts`; `branchLengthMean`/`gammaShapeMean`/`kappaLog{Mean,Sd}`/`birthRate`/`popSize`,
  all documented defaults. Threaded into the RevBayes (`bl`/`alpha`/`kappa` priors), BEAST (birth
  rate/pop size/κ-median/γ-shape init), and EvolMoves (`--bl-prior-rate`) adapters; the BAli-Phy adapter
  documents its branch-length-prior residual (its `--branch-prior` spelling is version-dependent + the
  emitter is unvalidated) instead of diverging silently.
- **E1–E3, E5 — LEFT INTERNAL** (as recommended): numerical floors, self-tuning adaptive-RW starts,
  bit-identical kernel-dispatch crossovers, and hands-free convergence cadences. None buries a
  user-relevant result; a CLI knob would be meaningless-to-dangerous.
- **Bonus (pre-existing branch gap, fixed alongside):** the F4.5 benchmark harness (`ts/benchmarks/`) was
  tripping `kernel-firewall-guard` (index.ts/run.ts import `fs`). Added `benchmarks/` to the firewall
  exempt list — it's an orchestration/IO boundary tier like `experiments/`, not the kernel closure.

---

## HIGH

### H1. `maxInternalSeqLenRatio ?? 2` — hidden 2× cap on ancestral sequence length
`ts/mcmc-runner.ts:4001` (`const ratio = config.maxInternalSeqLenRatio ?? 2; lengthCap = ratio*maxLeafLen`).
No CLI flag, no options-spec entry. Silently **reverts** any accepted proposal whose internal (ancestral)
sequence exceeds 2× the longest leaf (`result.lengthCapRejections`) — it **reshapes the target** (worse
than the wall cap). Every default CLI run gets it; the CLI config never sets it (`run-analysis.ts` omits
`maxInternalSeqLenRatio`/`maxSeqLength`/`maxBranchLength`).
→ **EXPOSE.** `--max-internal-seq-len-ratio <r>` (+ manifest key), documented default (2, or more
generous). Permits the pattern cleanly. `maxSeqLength`/`maxBranchLength` already default to Infinity
(no cap) — expose them as optional flags too for completeness, but they don't currently bury anything.

### H2. Benchmark adapters hardcode DIVERGENT priors → tools aren't sampling the same posterior
`ts/benchmarks/spec.ts` has no field for branch-length prior / birth rate / pop size / parameter priors,
so each adapter bakes its own: RevBayes `bl ~ dnExponential(10.0)` (revbayes.ts:64); BEAST fixed-rate Yule
`birthDiffRate=1.0` + `RandomTree popSize=1.0` (beast.ts:67,82); RevBayes `kappa~dnLognormal(0,1)`,
`alpha~dnExponential(1)`, `pi~dnDirichlet` (estimated) vs BEAST `kappa=2`, `gammaShape=1`, empirical freqs
(beast.ts:55-58, revbayes.ts:19-20). This is why *likelihood* agrees across tools but *prior/posterior*
don't — the comparison conflates the tool with its adapter's prior.
→ **EXPOSE** (benchmark-case schema, not the mcmc CLI): lift branch-length prior / birth rate / parameter
priors into `BenchmarkCase` so every adapter emits the SAME prior. Permits the pattern (documented
benchmark-case fields).

---

## MEDIUM

### M1. `--scale-bound` silently IGNORED in Mode-2 (`--time-tree`)
`ts/run-analysis.ts:1285-1286` hardcodes `logScaleBound: 0.5` for the Mode-2 node-time + clock-rate scaling
moves, overriding the user's `--scale-bound` (spec default 0.1, applied only to the Mode-1 move at :1566).
`--scale-bound 0.05 --time-tree` silently gets 0.5.
→ **ALIGN.** Honor `--scale-bound` for the Mode-2 moves (or add a scoped `--time-scale-bound` with a
documented default and fix the help to say `--scale-bound` is Mode-1). Permits the pattern.

### M2. Runner fallbacks DISAGREE with the documented CLI defaults (API ≠ CLI)
- `essMetric ?? 'logL'` (mcmc-runner.ts:4448, replica-mcmc.ts:1023) — options-spec default is **`alignment`**.
- `logScaleBound ?? 0.5` (mcmc-runner.ts:3936) — CLI feeds `cfg.scaleBound` default **0.1**.
- `reattachAttachBeta ?? 1` (mcmc-runner.ts:3848) vs sibling `?? 0.1` (:3837) and spec default **0.1**.
CLI users are shielded (the CLI always passes the value), but a **direct-API caller that omits the field
gets the wrong default** — a direct violation of "API usage must match CLI & manifest."
→ **ALIGN.** Change the runner fallbacks to the documented defaults (`'alignment'`, `0.1`, `0.1`). Pure
bug-fix; permits the pattern.

### M3. `diagnosticInterval` silently floored at 8
`run-analysis.ts:204`, `cli/evolmoves.ts:770` (`Math.max(8, cfg.diagnosticInterval || 50)`). `--diagnostic-
interval 4` → 8, no message; help states no minimum.
→ **EXPOSE (document the clamp).** This is a *clamp*, not a default. Fit: document "minimum 8" in the help
(and warn if the user's value was raised). Permits the pattern as "documented behavior."

### M4. `kappaRange ?? [0,1]` — indel fragment-extension default admits the runaway regime
`ts/substmodels/indel-rates.ts:118`. `r→1` gives ∞-length proposals / OOM ([[measure-heap-dont-wait-for-oom]]);
the in-code default is the unconstrained `[0,1]`. Exposed via `--sample-indel` machinery (verify).
→ **EXPOSE / ALIGN.** Ensure the range is a documented option with a SAFE default (not the pathological
`[0,1]`). Permits the pattern.

### M5. dynfield archetype Dirichlet concentration `alphaPrior ?? 0.5` — undocumented, result-shaping
`ts/cluster/column-dynfield.ts:150,245,258`. The sparse **0.5** is load-bearing (α≥1 collapses the
archetype vocabulary — CLAUDE.md), but it's NOT in the dynfield `optionKeys` (factor-registry.ts:189) and
has no CLI flag, unlike siblings (`--cat-aux-classes`, `--site-omega-conc`).
→ **EXPOSE.** `--dynfield-arch-conc <a>` documented default 0.5. Permits the pattern.

---

## The EXCEPTIONS — do NOT fit "documented CLI option" (and WHY)

These are the cases your default answer should NOT apply to as-stated. None *buries a user-relevant
result override* — they're guards / self-tuning / bit-identical — but they warrant a different treatment:

### E1. Numerical safety floors / clamps — keep internal (they preserve correctness, not configure it)
`1e-300` (block-gibbs.ts:143), `1e-150` (holmes-rubin.ts), `clamp01`/`muSafe` (tkf.ts:749,771),
density-arg floor `1e-12` for α<1. These prevent NaN/underflow and are DB-documented. Exposing them as
CLI options would be meaningless-to-dangerous (a user setting `1e-300 → 0` reintroduces the NaN). **Not a
buried override** — they don't change a user-relevant result. → Keep internal; document in code only.

### E2. Adaptive-RW starting step sizes — self-tuning ⇒ result-invariant
`initialSigma ?? 0.3` (goldman-yang, raser, nucleotide, bdsky, epiinf, …). ARR-adapted, so the *converged*
posterior is invariant to the start. A CLI knob for a self-erasing start is noise. → Keep internal (or a
single global `--adapt-initial-sigma` at most, low priority). Not a buried override.

### E3. Kernel-dispatch crossovers — bit-identical, performance-only
`ts/forward-thresholds.ts:51` (`rowscanAntidiagGeoMean 1000`, `linSpaceBaseCaseCells 1<<20`), the
GPU/CPU/WASM tier thresholds. They select a kernel; **results are bit-identical**. Already run-scoped via
`setForwardThresholds`. Exposing as CLI = perf-tuning bloat, not correctness. → Keep as the run-scoped API;
optional `--perf-*` flags only if profiling wants them. Not a buried override.

### E4. Simulator descendant-length cap — should THROW, not be a "default"
`ts/simulator.ts:164` (`Ly = maxYLen ?? Math.max(50, Lx*10+20)`) SILENTLY TRUNCATES the exact TKF92
generative process — biasing SBC/synthetic ground truth toward shorter descendants. Contrast the sibling
root-length cap (`:50 maxLength=10000`) which THROWS on overflow. → The right fix is **throw on overflow**
(surface it, per the "a throw is a bug signal" methodology), OR a documented, generous `maxYLen`. "Silent
truncation with a hidden default" is the one shape to eliminate. Does not fit "documented default" as-is —
prefer the throw.

### E5. Internal convergence-check cadences — candidates, low priority
`essCheckIntervalSamples ?? 50`, `essMinSamples ?? 50`, `asdsfCheckEverySamples ?? 50`,
`asdsfBurnInFraction ?? 0.25`, `asdsfMinPostBurnInSamples ?? 20`, ladder-adapt constants (replica-mcmc.ts).
No user option; they tune the hands-free machinery. → COULD be exposed (like `--diagnostic-interval`
already is), but low value; not result-shaping in a hidden way. EXPOSE only if a user needs them.

---

## Summary (recommended order)
1. **H1** `--max-internal-seq-len-ratio` — the top hidden target-reshaping cap. EXPOSE.
2. **M2** align the three runner fallbacks to the documented CLI defaults — pure API≠CLI bug. ALIGN.
3. **M1** honor `--scale-bound` in Mode-2 (or scoped flag). ALIGN.
4. **M4/M5** expose `kappaRange` safe default + `--dynfield-arch-conc`. EXPOSE.
5. **H2** lift benchmark priors into `BenchmarkCase` for comparability. EXPOSE (benchmark schema).
6. **E4** simulator: throw-on-overflow instead of silent truncation.
7. **M3** document the `diagnostic-interval` floor.
8. **E1–E3, E5**: leave internal (documented in code) — do NOT bloat the CLI; none is a hidden
   user-relevant override.

**Answer to "any cases that do NOT permit the pattern?":** Yes — **E1 (numerical floors), E2 (self-tuning
starts), E3 (bit-identical perf crossovers)** should stay internal (making them CLI options is meaningless
or dangerous, and they don't bury a user-relevant result). **E4 (simulator cap)** needs a *throw*, not a
documented default. Everything else (H1, H2, M1–M5) fits your pattern directly.
