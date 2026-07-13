# Why EvolMoves' per-iteration DP is slow — a systematic profile (2026-07-13)

Ian pushed back on the unearned claim "EvolMoves is slow because BAli-Phy is C++". This is the data.
Method: instrumented perf counters (`ts/perf-counters.ts`) + per-branch tier markers, NOT `--cpu-prof`
(which under tsx misleads — it reports ~91% "idle" because it cannot attribute WASM/async time).
Fixture: globins, 10 taxa × 159 aa, LG, joint alignment move (`pruneGraftAlignForward`).

## Layer 1 — WASM was never loading (FIXED, commit 586456f)
92.5% of a move is `forward` (SMIDE) + `fels-primary/secondary` (Felsenstein) DP. But those "WASM" spans
were hitting `path:tsfallback` — the pure-TS reference — because the Node WASM loader used a bare
`require('module')` that throws under tsx's ESM loader, so `wasmAvailable()` was false and the whole CLI /
every benchmark silently ran TypeScript. Fix = ESM-safe `process.getBuiltinModule` fallback.
Impact: `pruneGraftAlignForward` 210 → 93 ms/call (2.25×); end-to-end CLI 182 → 125 ms/iter (1.46×);
BYTE-IDENTICAL output. See `wasm-silently-off-under-tsx` (memory) + the noisy-fallback / firewall-lint work.

## Layer 2 — the WASM DP kernels themselves are transcendental-bound (the residual)
With WASM on, the move is still ~93 ms. Breakdown (per call, 60-move run):

| span | ms/call | calls/move | note |
|---|---|---|---|
| `forward` (SMIDE Forward) | 15.0 | ~1.8 | of which `fwd:wasmdp` = 13.9 (93%); setup/marshalling `fwd:pack` = 0.09 |
| `fels-primary` | 12.7 | ~1.8 | Felsenstein pruning |
| `fels-secondary` | 9.4 | ~3.5 | Felsenstein pruning |

So the residual is the WASM DP compute itself (not JS/marshalling): the SMIDE Forward is **~110 ns per
DP cell** on a 159×159×5 grid (~14 ms). That is slow for Rust f64 — and the cause is in the kernel:

**The SMIDE Forward runs in LOG-SPACE with a per-cell `log_sum_exp` over the alphabet** (`rust/src/smide.rs`).
Per DP cell (M/I/D):
- match emission `log_sum_exp(&buf)` over `alphabet_size` (**20** for protein) = **20 `exp` + 1 `ln`**;
- 3× `log_sum_exp(&[4])` for the M/I/D recurrence = **12 `exp` + 3 `ln`**.

≈ **36 transcendental ops per cell**. At ~3 ns each ≈ 108 ns/cell — matching the measured 110 ns/cell.
Felsenstein has the same shape (`felsenstein.rs:221` `log_sum_exp` over the block per node×column×state).

## The lever (measured, not asserted): scaled linear-space DP
BAli-Phy (and most fast phylo-DP) runs the DP in **scaled probability space**: exponentiate the profiles
ONCE (O(L·A) `exp`s), then the per-cell emission is a plain **20-flop dot product with ZERO transcendentals**,
and the M/I/D recurrence is mul-add with a **periodic rescale** (a running `log_scale`, rescaled once per
row/strip) for numerical range. That removes ~36 per-cell transcendentals → an estimated **~10-30× on the
DP** (`exp`/`ln` are ~20-40× a mul-add). The Forward + Felsenstein are ~80% of a move, so this is the
dominant remaining lever after the WASM-load fix.

**The technique already exists in this codebase** — `rust/src/dynfield.rs` runs its CLV in scaled space with
`mm_rescale` + a running `log_scale` ("Felsenstein rescale: factor max(rho1,s) into log_scale; axes stay
normalised"). It is simply not applied to the hot SMIDE Forward / main Felsenstein kernels.

## Honest scope
This is a substantial kernel rewrite (new numerically-equivalent code path in Rust + WASM rebuild + a fresh
parity/precision gate — it is NOT bit-identical to the log-space reference, so it needs its own validation
tier, like the existing TS→WASM→WGSL audit chain). It is the right next step for closing the speed gap to
BAli-Phy, but it should be a scoped, reviewed piece of work, not a drive-by. The WASM-load fix + the
noisy-fallback/firewall-lint prevention (this session) are the free, verified wins already banked.
