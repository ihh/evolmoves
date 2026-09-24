# BAli-Phy instrumented move-level bar — BB12029 (2026-06-18)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

The move-level topology-mixing bar, from an **instrumented** BAli-Phy build (our fork
[github.com/ihh/BAli-Phy](https://github.com/ihh/BAli-Phy), branch
`move-instrumentation`).  This is the "bar we have to beat, and the detailed
reference to compare to" for the F3 time-valid-slide MTM (#111/#112).

## The instrumentation

Stock bali-phy's modern builtin move wrappers (`src/builtins/MCMC.cc`) each build a
LOCAL `MCMC::MoveStats`, run the move, and **discard** it — so per-transition-kernel
acceptance is computed every call and thrown away, never exposed (its `C1.log` is
per-*iteration* params only).  The fork patches the single choke point
`MCMC::MoveStats::inc` (`src/mcmc/result.cc`) to tee every move's `Result` into a
process-global accumulator and dump it (TSV: `move, stat, accept_rate, trials`) to
`$BALIPHY_MOVE_STATS`, **periodically** (every 2000 inc) so a `timeout`/SIGTERM kill —
how a fixed-wall benchmark ends — still leaves a current file.

Build (Ubuntu-20.04 system gcc 9 is too old for C++23): conda `bali-build` env =
`gxx_linux-64 meson ninja pkg-config boost-cpp cairo eigen nlopt cereal` (gcc 15.2),
`meson setup build` → `ninja -C build` → `ninja -C build install` →
`~/baliphy/inst/bin/bali-phy`.  Recipe in memory `baliphy-move-level-bench-harness`.

## The bar — BB12029 (12 protein seqs, L 265–502), `-S lg08`, RS07 indel, ~40k iters

Per-move acceptance (X0 = accept rate; `[trials]`; aggregated over bali-phy's "heat" rungs):

| BAli-Phy move | accept | trials |
|---|---:|---:|
| SPR (path)            | 0.295 | 1078 |
| SPR (flat)            | 0.221 | 1102 |
| NNI (3-way)           | 0.026 | 19810 |
| NNI (2-way, variants) | ~0.02 | ~1000 |
| NNI (3-way) + A       | 0.000 | 32 |
| branch-length (log/slice/plain) | 0.28–0.55 | thousands |
| realign_from_tips     | 1.000 | 22 |

(`SPR (all)` reported X0≈0.945 — treated as a non-acceptance statistic, excluded.)

## Reading

- **BAli-Phy is NOT frozen on BB12029**: its SPR moves accept **~22–30%**, NNI ~2.6%.
  This is the live refutation of "the BB12029 posterior is just peaked" — there is real,
  readily-sampled topology uncertainty; a good move accepts a quarter of its SPRs.
- Our Mode-1 topology froze at ~0–1% ([[baliphy-topology-mixing]]) — the gap to close is
  to ~25% SPR acceptance.  bali-phy gets there via (a) **every topology move re-derives
  the local alignment by DP** (around-node, never a frozen alignment dragged across) and
  (b) heavy branch-length resampling around the regraft (its branch moves accept 28–55%);
  see `doc/findings/baliphy-mcmc-kernel-guide.md`.  The F3 time-valid-slide MTM targets
  exactly (b) — free merged/split/age lengths selected by realign-marginal weight.

## Next

Drive OUR side at the move level: init-warm-start (NOT the band-frozen `ourtrace`) +
`mcmc --band-width Infinity --diagnostics-json` → our gibbsSPR / spraPendantMtm /
timeValidSlideMtm accept% on BB12029, tabulated against this bar.  The Mode-2
`timeValidSlideMtm` needs CLI Mode-2 wiring (time-tree init + coalescent + UCLN terms)
to run through the same path; the `--weight-timevalid-slide-mtm` flag already exists.
