# WASM Everywhere — bit-identical state transition for the verifiable ledger

**Status:** planning → milestone 0. **Decision (Ian, 2026-07-06):** commit to Strategy A —
pin the WASM kernel as the canonical signing engine by completing the full Rust/WASM state
transition, so `hashChainState(state)` after N iterations is byte-identical across V8 / JSC /
any wasm runtime. The ledger's `H(state)` becomes bit-provable (anyone re-runs the pinned
wasm + the deterministic MT19937 stream and checks), not merely corroborated. The TS kernel
stays the readable oracle — it just stops being what you *sign* with.

Supersedes the tiered-verifiability plan (GPU mass tier + WASM audit tier): the GPU gave no
significant speedup for the sequential per-forward workload (profiling, 2026-07-06), so there
is no reason to keep it in the trust model. The GPU stays available as a pure local accelerator
that never enters signing.

## The load-bearing insight — determinism is all-or-nothing per critical path

The recorded measurement (`doc/findings/ledger-determinism-measurement-2026-07-05.md`) shows V8
and JSC diverge at **iter ~9**: `logL` differs immediately (not a last ULP — `c0a3b840…` vs
`c0a3e485…`), and by sample 1 the **MSA width flips 159→160**. That structural flip is an
*accept decision* tipping on a last-ULP difference in `logAccept`, then MCMC chaos amplifying it.

Consequence: **the cross-engine divergence-iteration does not move smoothly as we port modules.**
It stays at ~9 until the *last* transcendental feeding the accept comparison is deterministic,
then jumps to ∞. So milestones must be planned around **closing one complete accept-critical path
for a minimal config to first-green**, then *widening* the green config as more terms port. Do
NOT expect per-milestone movement of the number until a whole path is closed.

## What is already deterministic (in Rust/WASM), chain-affecting

- SMIDE Forward (full / band / **linear-space**) + linspace stochastic traceback — covers the
  alignment **likelihood** AND the alignment **proposal density** (`rust/src/smide.rs`,
  `wasm_api.rs`). RNG stays authoritative in TS via a `js_sys::Function` callback ⇒ bit-identical
  path stream (the pattern for RNG-across-boundary in the whole port).
- Felsenstein pruning-sum (`felsenstein.rs`) — **but fed pre-exponentiated `log exp(Qt)` from TS**
  (the keystone leak below).
- Felsenstein-paired: **internal Rust eig-exp** (`ReversibleExp`, `felsenstein_paired.rs:194`) —
  the reversible matrix-exp already exists in Rust and is parity-tested. The keystone is ~90% built.
- MixDom / dynfield / Holmes-Rubin inner kernels; envelopes; the single `tkf92_triad_log_transition`.
- Init-only (not per-iteration; chain-affecting only via the seeded start): all FSA warm-start /
  BioNJ / AMAP.
- **MT19937 RNG is already cross-engine deterministic** (integer ops) — keep the loop + RNG in TS;
  only their *reductions* (log/exp) must become deterministic.

## Remaining chain-affecting TS surface — ranked (leverage × 1/effort)

| # | Surface | Effort | Notes |
|---|---|---|---|
| **1 (keystone)** | `exp(Qt)→log` — `submat.ts` `expBlocks` (mathjs `eigs`/`expm`) | **Low** | Rust `ReversibleExp`+`sym_eig`+nalgebra Padé already built & parity-tested; wire `submat.ts` to it. Necessary-not-sufficient (moves the gate by 0 alone). |
| **2** | Deterministic scalar-math substrate (`det_log/exp/expm1/log1p`; later `hypergeom2F1`) | Low-med | The keystone-under-the-keystone; every other milestone depends on it. Land in M0. Reuse `rust/src/math.rs` (`log_sum_exp` etc.). |
| **3** | Indel likelihood — `ComputeTKFProbs` (`tkf.ts:708`), joint/cond matrix build, `logGapProb`+`hypergeom2F1` (`hmm.ts`), length probs | Med-high | `hypergeom2F1` is a genuine special-function port; the other half of `logL`. |
| **4** | logL/logHR combination + **accept test** (`mcmc-runner.ts:3224/3237`, `acceptAlignProposal:1663`, all `Math.log(rng())<logAccept`) | Low (after #2) | The amplifier. Closing this + #1 + #3 gives the **first green cross-engine gate** on a minimal (no-prior) config. |
| **5** | Proposal densities / Hastings — triad Forward DP (TS!), `AlignNodes`, `SplitAndAlign`, full-matrix `SmideForwardMatrix.traceback`, attachment `logZ` | High | Triad Forward DP is the big piece; only the linspace traceback is WASM today. |
| **6** | ~40 prior/term `logProb` files (indel/subst params, all time-tree priors, phylogeo, cluster/TKF-DP Gibbs orchestration) | Very high (long tail) | Each ported term *widens* the green config. Parallelizable. Inner kernels already WASM; the `logProb`/Gibbs/accept is TS. |
| 7 (skip) | Runner loop + RNG | — | Already deterministic; keep in TS. |

## Milestone 0 — the determinism GATE (build first)

North Star metric: **first-divergence iteration** of `hashChainState(state)` between engines on a
pinned fixture (Globins, seed 42, default moves). Target = ∞. Use the shipped bit-exact digest
`ts/ledger/state-digest.ts:hashChainState` (hex-f64, sorted keys) — NOT the reverted ad-hoc
logL/width probe.

- New spec `ts/ledger/playwright/determinism-gate.spec.ts` + a worker debug hook: run N iters at
  fixed seed, `hashChainState(state)` every K iters, return the hex vector.
- Add `webkit` (JSC) + `firefox` (SpiderMonkey) projects to `playwright.config.ts` (today Chromium
  V8 only). Playwright ships headless WebKit/Firefox for Linux CI.
- Three assertions, three maturities:
  - **Control (CI-blocking NOW):** Chromium twice → identical H(state). Cheap regression guard vs
    hidden nondeterminism (Map order, `Date.now`, `Math.random`, unstable sort). Also catches the
    class of bug from this session (iOS "used before init", chunk-dup).
  - **Cross-engine (tracked-red North Star):** V8 vs JSC → binary-search the first divergent iter;
    report it. `xfail` until Strategy A closes a critical path, then flip to blocking on the minimal
    config, widening as terms port.
  - (optional) V8 vs SpiderMonkey as a third witness.

## Milestone 1 — close the minimal critical path to first-green

Port, in this order, everything the accept test of a **minimal config** (fixed topology + TKF92
alignment sampling, no substitution/tree-param priors) touches: the det-math substrate (M0.2) →
`exp(Qt)` into Rust (M1: wire `submat.ts`→`ReversibleExp`) → the indel likelihood (`ComputeTKFProbs`
+ `logGapProb`/`hypergeom2F1`) → the accept-test reductions. When the last of these lands, the
minimal-config cross-engine gate flips **~iter 9 → ∞** (first green). Each piece is WASM-parity-tested
bit-equivalent against the TS oracle (f64) so the oracle stays in lockstep.

## Then — widen (Milestones 2+)

Each additional ported term (proposal densities #5, then the ~40 prior files #6) *widens* the config
for which the cross-engine gate is green: fixed-tree → sampled branch lengths → +GTR → +Γ → time-tree
priors → CAT/TKF-DP. The long tail is parallelizable (independent term files, each with its own
parity test).

## Interim ledger (Strategy B) — unblock crowdsourcing NOW, before the port lands

Ship corroboration-among-identical-wasm-runners while Strategy A completes:
- Add a **`kernelHash` field to the manifest M** pinning the exact wasm binary a signed run used.
- Verification = **N-fold redundancy on the same pinned engine**: independent contributors running
  the identical wasm agree bit-for-bit (control gate proves per-engine determinism), so a block is
  trusted when ≥N runners corroborate `H(state')`. Weaker anti-cheat than cross-engine bit-proof,
  but it works TODAY and needs no port. Bit-provable cross-engine verification arrives as Strategy A
  milestones close.

## Risks

- **Iterative eig determinism:** the Rust `ReversibleExp` must be deterministic across wasm runtimes
  (it is — pure Rust `sym_eig`/Padé, no platform libm) and correct; it does NOT need to match the TS
  mathjs eig bit-for-bit — the TS oracle is re-baselined to the Rust result once wired.
- **Breadth of priors (#6):** the long tail is the bulk of the effort; parallelize, and note that
  until a term ports, any config using it stays cross-engine-red (all-or-nothing per config).
- **RNG threading:** every ported move that consumes randomness uses the `js_sys::Function` callback
  so the MT19937 stream stays TS-authoritative and identical (proven by the linspace traceback).
- **Keeping the oracle in lockstep:** each milestone re-baselines the TS golden to the Rust result +
  keeps the WASM-parity test green (the `mcmc.test` drift-catcher discipline).
