# WASM Everywhere — bit-identical state transition for the verifiable ledger

**Status (2026-07-06):** M0 (determinism gate) ✓ · M1 (deterministic `exp(Qt)`) ✓ · **M2 (rest of the
minimal critical path) ✓ — the cross-engine gate flipped 275 → ∞ (NONE) on the minimal config: the
North-Star number moved for the first time.** · **ForkedRng** ✓ (async-RNG-interleaving hazard eliminated as a
compile-time class — every async RNG consumer requires a `ForkedRng`, gate stayed ∞) · **ExecMode\<T\>** ✓
(prototype — compile-time bit-exactness tier; a `gpu-f32` chain can't reach `auditTierClaim`; NOT yet wired
through runMCMC) · **native-transcendental linter** ✓ (`detmath-seam-guard.test.ts` — full 22-transcendental
set, no-new-holes ratchet, 79-file widening backlog). · **WIDENING COMPLETE (2026-07-06)** — all 79 backlog
files migrated `Math.*`→`Util.*`; the linter passes with an EMPTY backlog ⇒ every chain-eligible file's
transcendentals are deterministic. Full det-math substrate (all 22 transcendentals via Rust libm). Fast suite
2152/2152. **Remaining: the config-sweep determinism gate (prove each manifest bit-reproducible cross-engine) +
ExecMode→runMCMC wiring + `bitExactMode()` WASM-presence assertion.** **Decision (Ian):** make the whole accepted-state trajectory a deterministic
function of the compiled kernel + the (already cross-engine-deterministic) MT19937 stream, so
`hashChainState(state)` after N iterations is byte-identical across V8 / JSC / any wasm runtime. The
ledger's `H(state)` becomes bit-provable (anyone re-runs the pinned engine and checks), not merely
corroborated. The TS kernel stays the readable oracle — it just stops being what you *sign* with.

Supersedes the tiered-verifiability plan (GPU mass tier + WASM audit tier): the GPU gave no significant
speedup for the sequential per-forward workload (profiling, 2026-07-06), so it does not enter the trust
model. It stays a pure local accelerator.

## The load-bearing refinement — it's the transcendentals, not the arithmetic

The original framing ("port the full state transition to Rust") is **sufficient but heavier than
necessary.** The determinism requirement is far narrower:

- **IEEE-754 basic arithmetic is already bit-identical across engines, by spec.** ECMAScript mandates
  binary64 with round-to-nearest-even and fixed left-to-right operand evaluation, so `+ − × ÷` are
  correctly-rounded and identical on V8, JSC, SpiderMonkey **and** wasm. `√` is correctly-rounded on all
  real IEEE-754 hardware. So dot products, matrix multiplies, `logSumExp`'s max-and-sum, any fixed-order
  reduction — **already deterministic.** Porting them to Rust changes nothing about determinism.
- **The `Math.*` transcendentals are the ONLY cross-engine leak.** `exp, log, log2, log10, log1p, expm1,
  pow, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh, cbrt, hypot` (and anything built on them,
  e.g. `hypergeom2F1`) are "implementation-approximated" in the spec — NOT correctly-rounded-guaranteed —
  so each engine's libm differs in the last ULP. (Plus `Math.random`/`Date.now`, which we don't use — the
  RNG is integer MT19937.)

So "make the state transition deterministic" = **make the transcendentals deterministic, and leave the
arithmetic alone.** That splits into two flavors with two different fixes:

1. **Scalar transcendentals** (the indel likelihood's `exp`/`expm1`/`log1p`, `hypergeom2F1`, the priors'
   `log`/`exp`, the accept-test `log`): a **deterministic libm suffices** — keep the surrounding arithmetic
   in JS, swap only the primitive. The deterministic libm is either (a) a **pure-JS software libm**
   (fdlibm/musl port — deterministic *because* it is only IEEE-754 arithmetic + integer bit-twiddling, no
   libm call; ~5–20× slower than native), or (b) a **Rust-libm-via-WASM** call (deterministic; per-call
   boundary cost). **Do NOT need to port the computation** — only its transcendental calls.
2. **Iterative linear algebra** (mathjs `eigs`/`expm`): the nondeterminism is the **QR iteration itself**
   (convergence path, eigenvector ordering/signs), not a scalar `exp`. You cannot det-libm your way out —
   you must replace the **algorithm** with a deterministic one. This is exactly why M1 was a full Rust port
   (`ReversibleExp`), not a libm swap.

### The refined port strategy (per component, not "everything")

| Component kind | Fix | Why |
|---|---|---|
| Basic arithmetic (`+−×÷√`, reductions, matmuls) | **nothing** | already bit-identical by IEEE-754 |
| Iterative linear algebra (`exp(Qt)`, any future eig/svd) | **Rust algorithm** (`ReversibleExp`, done) | iteration nondeterminism, not a scalar libm |
| Transcendental-HEAVY hot path (indel likelihood: many `exp`/`log`/`hypergeom` per eval) | **Rust port** | one wasm boundary amortizes N transcendentals; a slow JS software libm × many calls hurts |
| Transcendental-LIGHT long tail (~40 prior `logProb` files: a few `log`/`exp` each) | **det-math substrate** (deterministic libm + call-site sweep + lint) | far lighter than 40 Rust ports; few calls ⇒ software-libm cost negligible |

**The one honest cost:** deterministic transcendentals are inherently slower than native `Math.*` (native
*is* the nondeterministic thing). You pay it either as a software libm or as wasm-boundary crossings — an
argument for keeping the surrounding arithmetic native/JS rather than dragging it into wasm too.

## The all-or-nothing insight (unchanged, now confirmed empirically)

The cross-engine divergence-iteration does NOT move smoothly as modules port. The accept test
(`Math.log(rng()) < logAccept`) amplifies any last-ULP difference into a structural divergence within ~10
iters, so the gate stays put until the *last* transcendental on a critical path is deterministic, then jumps
to ∞. **Confirmed by M1:** making `exp(Qt)` deterministic moved the cross-engine gate by **exactly 0** (275 →
275) because the indel likelihood + accept-test `Math.log` are still JS. Plan around **closing one complete
accept-critical path for a minimal config to first-green**, then widening.

## What is already deterministic, chain-affecting

- SMIDE Forward (full / band / **linear-space**) + linspace stochastic traceback — the alignment
  **likelihood** AND the alignment **proposal density** (`rust/src/kernels/smide.rs`). RNG stays TS-authoritative
  via a `js_sys::Function` callback ⇒ bit-identical path stream (the pattern for RNG-across-boundary).
- Felsenstein pruning-sum (`felsenstein.rs`); Felsenstein-paired (internal Rust eig-exp).
- **`exp(Qt)` — DONE (M1).** `matexp.rs` `ReversibleExp` (nalgebra `symmetric_eigen`) exposed via
  `DenseReversibleExpWasm`; `submat.ts` `DenseRateMatrix.exp` routes to it for reversible Q (mathjs is the
  fallback + oracle). `BlockyRateMatrix`/`TabulatedRateMatrix` delegate, so one seam covers all subst exps.
- MixDom / dynfield / Holmes-Rubin inner kernels; envelopes; `tkf92_triad_log_transition`.
- Init-only (chain-affecting only via the seeded start): all FSA warm-start / BioNJ / AMAP.
- **MT19937 RNG** — integer, cross-engine deterministic. Keep the loop + RNG in TS; only their reductions
  (log/exp) need det-math.

## Milestone 0 — determinism GATE ✓ DONE

North-Star metric: first-divergence iteration of `hashChainState` (the shipped hex-f64 digest) between
engines on a pinned fixture. Shipped:
- `ts/ledger/determinism-harness.ts` (`runDeterminismHashVector` + `firstDivergence`) — the pinned MCMC,
  hashed every K iters; used by BOTH legs so the only variable is the engine.
- **Control** (`ts/__tests__/ledger-determinism-gate.test.ts`, Node, CI-blocking): same engine twice →
  byte-identical (**-1**). Catches per-engine nondeterminism (Map order, `Date.now`, `Math.random`,
  chunk-dup module state — the class of bug that hit us 3× this session).
- **Cross-engine** (`web/playwright/determinism-gate.spec.ts`, Chromium V8 vs WebKit JSC): the browser
  harness runs the kernel on the page + reports the first divergent iter. **Baseline: iter 275.**
- (Deferred) fold the cross-engine leg into CI (webkit project) once it can flip green on a minimal config;
  optionally add SpiderMonkey as a third witness.

## Milestone 1 — the keystone `exp(Qt)` ✓ DONE

M1a exposed + validated the deterministic Rust reversible exp (parity vs mathjs ~1e-14, bit-identical
across Rust re-runs). M1b wired it into `DenseRateMatrix.exp`; the two bit-pinned golden trajectories
re-baselined (the expected ~1e-14 shift), 2121 fast tests green, drift catcher green. Gate result: control
**-1**, cross-engine **275 (unchanged)** — necessary-not-sufficient, exactly as predicted.

**Follow-up (small):** the M1a parity test now compares Rust-vs-Rust (Q.exp uses the Rust path); add an
`EVOLMOVES_DISABLE_WASM` guard to `reversibleExpWasm` so a forced-mathjs oracle comparison restores the
standing Rust-vs-mathjs check.

## Milestone 2 — close the minimal critical path to first-green (NEXT)

The minimal config (fixed topology + TKF92 alignment sampling, no substitution/tree-param priors) has its
accept test touching exactly: `exp(Qt)` (done) + the **indel likelihood** + the **accept-test reductions**.
Two pieces:

**M2a — det-math substrate** (`ts/detmath.ts`): deterministic `exp / log / log1p / expm1 / pow` + a
deterministic `hypergeom2F1` on them. **Recommended implementation: route to the Rust libm via WASM** —
expose Rust's `f64::{exp,ln,ln_1p,exp_m1,powf}` (the `libm` crate compiled into the wasm binary — a pure
software libm, deterministic across wasm runtimes) as scalar `#[wasm_bindgen]` fns, with `Math.*` as the
non-signed oracle fallback. This is *simpler* than a fresh fdlibm/musl JS port AND gives **one libm
everywhere** — a `detmath.log` in a JS prior is bit-identical to an `f64::ln` inside a Rust port, so no
JS↔Rust boundary inconsistency. (A pure-JS fdlibm port is the alternative — no per-call boundary, faster for
heavier use — but it must bit-match Rust's `libm` for that same consistency, a harder guarantee; reserve it
if the scalar wasm-call overhead ever bites on the light tail, which it should not.) Plus a **lint rule**
(eslint `no-restricted-properties` or a custom check) banning raw `Math.{exp,log,log2,log10,log1p,expm1,pow,
sin,…}` in chain-affecting modules, so a missed call site is a build error, not a silent nondeterminism hole
(the gate is the backstop). Validate each `detmath.*` against `Math.*` to ~1 ULP + assert determinism.

**M2b — indel likelihood** (transcendental-heavy ⇒ **Rust port**, one boundary): `ComputeTKFProbs`
(`tkf.ts:708`, α/β/γ), the joint/cond matrix build, `logGapProb`/`hypergeom2F1` (`hmm.ts`), the length
probs. WASM-parity-tested bit-equivalent against the TS oracle; re-baseline any golden it shifts.

**M2c — accept-test reductions** (transcendental-light ⇒ det-math): the `logHR` assembly + `logSumExp` +
`Math.log(rng()) < logAccept` sites (`mcmc-runner.ts:3224/3237`, `acceptAlignProposal:1663`) use
`detmath.log`/`detmath.exp`.

When M2a+b+c land, the **minimal-config cross-engine gate flips 275 → ∞** — the first milestone where the
North-Star number moves. Flip that gate leg to CI-blocking on the minimal config.

**M2 DONE (2026-07-06).** Delivered as an all-det-math substrate (not the M2b Rust port — the indel likelihood
stays JS, routed through `Util.*`): the `Util.{exp,log,log1p,expm1,pow}` seam in `ts/mathutil.ts` now dispatches
to `detmath` (Rust-libm-via-WASM), and every chain-affecting transcendental in `mathutil.ts`, `tkf.ts`,
`hmm.ts`, `felsenstein.ts` (via `Util.log`), `mcmc.ts`, `mcmc-runner.ts`, `envelope.ts` calls the seam instead
of raw `Math.*`. Result: **cross-engine gate 275 → NONE (∞)** on the minimal config (V8 vs JSC bit-identical
for the full 500-iter pinned trajectory); control gate still −1; TS-vs-WASM drift catcher (`mcmc.test`) green;
DB intact (`_stat_alignsubtree_mh_vs_exact` TV 0.0544 < 0.10, maxDev 0.0303 < 0.035 — the ~1e-14 libm shift is
purely numerical). The two bit-pinned goldens (branch-length-migration, attachment-proposal) were re-baselined.
A source-scanning guard (`ts/__tests__/detmath-seam-guard.test.ts`, the repo's eslint-less "lint rule") makes a
future raw `Math.{exp,log,log1p,expm1,pow}` in those modules a build failure; the self-contained `RUtil`
software-libm namespace is the one documented exception. Note `Math.cos` in the Box-Muller `standardNormal`
(mcmc-runner) is NOT on the minimal path (only UCLN-style rho moves use it) and has no det-substrate counterpart
yet — it gets one when those configs are widened into the gate (M3+).

## Then — widen (Milestones 3+)

Each additional det-math'd term *widens* the config for which the gate is green: fixed-tree → sampled branch
lengths → +GTR → +Γ → time-tree priors → CAT/TKF-DP. The long tail is the **79-file `WIDENING_BACKLOG`** (the
model/prior/cluster/substmodels/timetree ecosystem — tracked by the transcendental linter, which fails on any
NEW hole and shrinks as each file swaps `Math.*` → `Util.*` and is deleted from the backlog). Widening is now a
lint-and-sweep, **not** 40 rewrites — the `Util.*` seam does the work; each migrated file just gets a per-config
gate widening. Transcendental-HEAVY proposal densities still in TS (triad Forward DP; full-matrix
`SmideForwardMatrix.traceback`) may want Rust ports.

**Named M3 dependencies uncovered by this session:**
- **det-cos / det-sin substrate** — Box-Muller `standardNormal` (mcmc-runner, UCLN-rho only) + `geometric-gap-target`
  use `Math.cos`; no det-`cos` in the substrate yet. Needed before the gate reaches relaxed-clock configs.
  (Currently a documented `GUARDED_EXCEPTIONS` entry in the linter — off the minimal accept path.)
- **FastMode det-math toggle** — det-math has a real per-call WASM-boundary tax (it tipped heavy MCMC tests
  over their timeouts under parallel load). Only the *signing* path needs it; add a mode that routes `Util.*`
  back to native `Math.*` for `gpu-f32`/exploratory runs. Naturally unified with **ExecMode\<T\>**: `bitExactMode`
  = det-math + WASM f64; `acceleratedMode` = native + GPU.
- **Wire ExecMode `TaggedRun<E>` through `runMCMC`** — the prototype (`ts/ledger/exec-mode.ts`) is proven but
  standalone; thread `<E>` through the runner's result type so `signBlock`/`auditTierClaim` gate on it end-to-end.
- **`ts/experiments` fork gap** — those diagnostics call async moves un-forked (excluded from typecheck + Jest,
  so off the guarantee surface, but they won't compile if typechecked).

## Interim ledger (Strategy B) — unblock crowdsourcing NOW

Ship corroboration-among-identical-wasm-runners while the port completes:
- Add a **`kernelHash` field to the manifest M** pinning the exact wasm binary a signed run used.
- Verify by **N-fold redundancy on the same pinned engine**: independent contributors on identical wasm
  agree bit-for-bit (the control gate proves per-engine determinism), so a block is trusted when ≥N runners
  corroborate `H(state')`. Weaker than cross-engine bit-proof, but works TODAY, no port needed. Bit-provable
  cross-engine verification arrives as the minimal-config gate (and then wider configs) flips green.

## Risks

- **Completeness of the det-math sweep:** a single missed `Math.exp` in a chain-affecting path leaves the
  cross-engine gate red. Mitigate with the lint rule (build error) + the gate (the empirical backstop).
- **Software-libm perf:** fdlibm scalars are ~5–20× native `Math.*`. Fine for the transcendental-light long
  tail; the reason the transcendental-heavy indel likelihood is a Rust port instead.
- **det-math correctness:** the fdlibm/musl ports must match the reference to ≤1 ULP AND be deterministic;
  both are well-trodden (fdlibm is the reference implementation). Test each against `Math.*` + for
  cross-engine identity.
- **RNG threading:** every ported move that consumes randomness uses the `js_sys::Function` callback so the
  MT19937 stream stays TS-authoritative and identical (proven by the linspace traceback).
- **Oracle lockstep:** each port re-baselines the TS golden to the Rust/det-math result + keeps the parity
  test green (`mcmc.test` drift-catcher discipline). Golden re-baselines are safe only while the statistical
  DB tests still pass (correctness preserved, not just re-pinned).
