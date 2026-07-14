# Rescaled probability-space DP conversion — parity + perf, and the consolidation decision (2026-07-13)

The log-space SMIDE Forward / Felsenstein kernels spend ~36 transcendental (exp/ln) ops per DP cell
(`doc/findings/kernel-perf-profile-2026-07-13.md`). Rescaled **probability-space** kernels run the same
recurrence with the profiles exponentiated ONCE (per-cell = mul-add, zero transcendentals) + a per-row/
per-node rescale (running log-scale). This documents the conversions, their parity, their measured
speedups, and the keep-prob/delete-log consolidation decision that follows.

## Conversions done (CPU tiers — every one machine-precision-parity + hot-loop-clean)

| kernel | tier | file | parity vs log-space | speedup (protein) |
|---|---|---|---|---|
| Forward, full-matrix (result) | TS | `ts/smide-probspace.ts` | 0–1e-13 | 2.6–8.4× |
| Forward, linear-space (result) | TS | `ts/smide-probspace.ts` | 0–8e-14 | 2.5–8.2× |
| Forward, band-compact (enveloped) | TS | `ts/smide-probspace-band.ts` | 0–3.4e-13 | 1.9–3.3× |
| Felsenstein pruning | TS | `ts/felsenstein-probspace.ts` | ~7e-15 | 5.1× |
| D&C traceback (sampling) | TS | `ts/smide-probspace-traceback.ts` | 1.1e-13; same-seed path 100% | 3.2–8.8× (full), 1.9–3.8× (banded) |
| Forward, full-matrix | Rust | `rust/src/smide_probspace.rs` | 4.5e-13 | 6.6× |
| Forward, linear-space | Rust | `rust/src/smide_probspace.rs` | 4.5e-13 | 6.65× |
| Forward, band-compact | Rust | `rust/src/smide_probspace_band.rs` | 4e-13 / 1.6e-12 | 1.9× |
| Felsenstein pruning | Rust | `rust/src/felsenstein_probspace.rs` | 1.8e-15 | 2.64× |
| D&C traceback (sampling) | Rust | `rust/src/smide_probspace_traceback.rs` | 1.07e-14; same-seed path 100% (5600/5600) | 3.42× |

Speedups grow with alphabet + length (the log cost is the per-cell `logSumExp` over the alphabet). Each has
a committed parity gate; the traceback's is the DB-safe one (same-seed path identity ⇒ the rescaling is a pure
numerical change that leaves every sampling choice probability unchanged). Every DP hot loop is free of per-cell
`envelope.visits()` (per-lane/`coordBounds` bounds read once), per-iteration allocation, and per-cell `logSumExp`.

## Remaining: WGSL tier
The GPU kernels (`smide_forward_strip`/`rowscan`/`antidiag`/`scalar_batched`, felsenstein) are f32 + log-rescale
and NOT yet converted. The GPU path is a minority (large-data threshold), so this is lower ROI than the CPU
tiers; it needs a dedicated GPU batch (f32 range ⇒ rescaling is even more load-bearing; parity to ~1e-3 f32).

## The consolidation decision (Ian's "hard decision" — NOT made unilaterally)
Probspace is machine-precision-equal to log-space but **NOT bit-identical** (~1e-13). The reproducibility
firewall + the ledger's `wasm-f64` tier are BIT-EXACT. So switching production from log to prob is a one-time
bit-change that re-baselines every ledger chain. Options:
- **A. Switch to probspace, re-baseline.** Delete the log kernels; wire probspace into the dispatch/callers.
  Biggest speedup (the whole point), simplest final state. Cost: one-time ledger re-baseline; a full
  re-validation of the wired kernels in situ.
- **B. Probspace as the default fast path, keep log as the bit-exact reference/audit tier.** No re-baseline
  needed for the reference; probspace used where bit-exactness isn't required (perf-critical scoring). Keeps
  two impls (less consolidation).
- **C. Keep log, delete probspace.** No — defeats the purpose.

Recommendation to discuss: **A**, if the ledger can absorb a re-baseline (the probspace result IS more accurate
— rescaling avoids the log-underflow guards), else **B**. Either way: any SURVIVING log kernel must be
retro-fixed to drop its per-cell `envelope.visits()` (the log-space `SmideForwardMatrix` / `forwardLikelihoodLinearSpace`
/ strips still call it per cell — the same waste we removed from the probspace ones).

Also to resolve at consolidation (a PRE-EXISTING bug the traceback work surfaced, not introduced): the log-space
band-compact Forward and the log-space full-matrix Forward disagree by ~1e-3 on a TRANSPOSED banded envelope
(a staircase-vs-`visits` convention gap). Pick one convention when the winners are chosen.
