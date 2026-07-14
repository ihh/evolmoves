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

## WGSL tier — probspace REJECTED for f32 (keep log-space); already `visits()`-free
Measured on the RTX 2080 Ti: a probspace-f32 SMIDE forward strip is **numerically unviable AND not faster**.
- **Numerics:** a single forward-strip row spans **230–1158 nats** at protein scale (~2.3 nats/col); f32 holds
  only ±88 nats from one exponent frame, so a per-row rescale (however computed — even carried in the scan)
  anchors the row max while everything >88 nats below underflows to 0 → −∞, with genuine 28-nat mismatches at
  L=300. Exact only for L≤12. The CPU probspace works solely because f64 has ~±700 nats. Carrying the scale
  finely enough to hold the spread = a per-cell exponent = **log-space** — which the current WGSL already is. So
  log-space IS the optimal f32 representation for this wide-dynamic-range DP.
- **Perf:** the strip is a single 256-thread workgroup, barrier/scan-bound (Hillis-Steele I-scan), NOT
  ALU-bound, so removing exp/log is cancelled by the added rescale reduction: **1.05–1.23× LOSS at L=200**,
  wash at L=500, ~13% win only at L=1000.
- **`visits()`:** the log-space WGSL forward kernels already do NOT consult a per-cell envelope predicate — they
  use band-bound integer comparisons (`j0/j1/Ly`, read once); the `#158 envmask` anti-pattern was already
  removed. GPU parity green (maxAbs 2.9e-6 strip, ≤1e-3 protein).

**Decision: keep the log-space WGSL for the GPU tier unchanged** (correct f32 representation, already
`visits()`-free). Only the CPU tiers move to probspace.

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

**RESOLVED-AS-DOCUMENTED (2026-07-14).** The convention decision: **`env.visits()` is canonical** (used by the
full-matrix `SmideForwardMatrix` reference AND the D&C traceback `makeProbCtx`, which scans `visits` once into
per-LANE `[lo,hi)` bounds — the only representation that expresses a transposed band's I↔D lane swap). The
coordBounds `(begin,end,reach)` band-compact is a valid fast path for NON-TRANSPOSED (coordBounds) envelopes
ONLY — its production contract. The ~1e-3 gap is DOUBLY LATENT / unreachable: (1) `makeSmideForward` only ever
feeds the band-compact a non-transposed `MakeEnvelope` coordBounds envelope (on every one of which it agrees
with the full matrix to ~1e-13 — the committed band parity gates), and (2) the traceback's internal transpose
uses a pure `visits()` wrapper (`transposeEnvelopeVisits`) carrying NO coordBounds, so a transposed envelope
can NEVER reach the band-compact — the `!coordBounds` guard THROWS rather than silently mis-scoring. Documented
at the guard sites in `ts/smide-probspace-band.ts` + `ts/smide.ts` (`SmideForwardBandCompact`). No code fix
needed (structurally guarded). The band-compact→probspace retain-cell SWAP + DELETING the surviving log CPU
kernels are DEFERRED (named) — the banded path is discouraged in production (full envelopes are the default,
[[no-band-for-hard-alignments]]), so the swap buys only a rare-path perf win; Ian scoped this window to
"document gap only, defer band swap" (2026-07-14).

## Consolidation progress (Option A — staged, one kernel-family per window)

Chosen: **A** (switch production CPU to probspace, re-baseline, delete log). Staged because it is DB-critical +
re-baselines the live ledger; each window swaps ONE kernel-family end-to-end (TS + Rust/WASM), validated by the
existing parity gates (which PROVE probspace == log to ~1e-12 ⇒ the swap is DB-safe: fwd + rev of every move use
the same kernel, so the target is perturbed only by ~1e-13), then re-baselines the local trajectory goldens.

**Window 1 — Felsenstein / `ColumnLogProb` → probspace. DONE (2026-07-13).**
- TS: `ColumnLogProb` now delegates to `columnLogProbProbspace` (felsenstein.ts) — all ~36 TS callers + the
  felsenstein-wasm TS fallback loop inherit it. The per-symbol PSWM profile path (`ColumnLogProfile` /
  `logRootProfile`) stays log-space (it is an INPUT to the SMIDE forward, consistent fwd/rev; a probspace profile
  variant is a later increment when the log Felsenstein is deleted).
- Rust/WASM: `felsenstein_batch_columns_log_prob` + `felsenstein_column_log_prob` (wasm_api.rs) loop
  `column_log_prob_probspace` (exp the per-branch log-matrices + π ONCE, per-node mul-add + rescale). Rebuilt.
  This is the tier the default jest suite actually runs, so it is what moves the substitution likelihood.
- Det-seam fix (a PRE-EXISTING red the earlier probspace commits left): the probspace kernels used raw `Math.exp`/
  `Math.log`; now that `felsenstein-probspace.ts` is chain-affecting they route through the `Util.*` det seam
  (Util.exp wraps Math.exp ⇒ ZERO value change; the seam is the cross-platform-determinism indirection point). All
  four `*-probspace*.ts` seamed + added to `GUARDED_MODULES`; `benchmarks/` (harness tooling, like `experiments/`)
  exempted in the detmath guard.
- Parity re-anchor: `felsenstein-probspace.test.ts` used `ColumnLogProb` as its log oracle — now that ColumnLogProb
  IS probspace, it anchors against `ColumnLogProfile` (still log-space) instead. Still green (protein max|Δ| 7e-15).
- Re-baseline: the 2 trajectory goldens (`branch-length-migration`, `attachment-proposal`) regenerated. **Clean
  signature**: only the `logHR_bits` shifted in their LOW byte (~1e-13); ZERO accept/reject flips ⇒ ZERO trajectory
  divergence in these fixtures. Confirms the swap is a pure precision refinement with no behavioural impact.
- Fast suite: 2859 pass; the only failures are pre-existing/env — `ledger-sqlite-store` (native binding),
  `mcp-server` (missing SDK dep), `benchmarks` (missing `benchmarks/fixtures/*.log`), `ts/benchmarks/spec.ts`
  (a non-test file matched by the glob). NONE from the swap.

**Window 2 — SMIDE result-only forward (reattach-marginal deferred-pendant weights) → probspace. DONE (2026-07-13).**
- Swapped the THREE pure-marginal full-matrix result forwards in `reattach-marginal.ts` — `marginalReattachWeight`
  (line 231, the deferred-pendant peel-reuse weight) and `tsBatchForward` (line 304, the batched deferred weights) —
  from `new SmideForwardMatrix(...).getLogForward()` to `smideProbspaceLogForward(...)`. TS-only (these sites
  construct the TS full-matrix class directly, bypassing the wasm shim), FullEnvelope, RESULT-ONLY (a pendant
  marginal summed over paths, used symmetrically in the fwd + rev BMTR candidate sets — no traceback pairing).
- DB-safe by the ~1e-13 argument (parity gate PROVES probspace == log): the deferred weight `getLogForward −
  rootLengthProb` is perturbed ~1e-13, so BMTR selection/acceptance is perturbed ~1e-13. NO score/path coupling
  (the marginal is not a sampled-path density; the winner's pendant is a SEPARATE AlignNodes Gibbs Forward).
- Validation — NO golden needed re-baselining: `deferred-reattach-weight-identity` still 1.4e-14 vs reattachMTM
  (1e-8 bar); `deferred-reattach-weight-gapped` marginal 2.84e-14; `batched-deferred-weights` `.toBe` bit-identity
  holds (self-consistency — batched vs unbatched of the SAME now-probspace impl); **`deferred-reattach-batched`
  fingerprint `f080dd86d7b80843` UNCHANGED** (the ~1e-13 shift is below the trace's `toFixed(10)` resolution and
  flipped no selection/accept); `deferred-reattach-move`/`-protein` pass; both trajectory goldens
  (`branch-length-migration`, `attachment-proposal`) pass unchanged (they don't exercise the deferred path);
  Felsenstein parity 7e-15; detmath-seam-guard green (no new raw `Math.*`).
- **DEFERRED with reasons (NOT dropped):** (a) `tkf92PairForward` (alignment-auxiliary) — it is algebraically
  bound into the summed-out identity `summedOut_B(h) + tkf92Conditional_A_total(h) == base_explicit(h)` and the
  `Σ_a q(a|x,y)==1` normalizer (`alignment-auxiliary.test.ts`, ≤1e-8 / ≤1e-12); swapping ONLY its forward while
  `base_explicit`/`summedOut_B` stay log would degrade those below-1e-12 margins, so it moves TOGETHER with a
  coordinated summed-out forward swap, not piecemeal — AND it unlocks no deletion (the traceback sites keep
  `SmideForwardMatrix` alive until Window 3 regardless). (b) `forwardLikelihoodLinearSpace` — coupled to the
  linear-space traceback (`LinearSpaceBackedForward`/`GpuLinSpaceBackedForward` pair `getLogF(E,internal)` with
  `smideForwardTracebackLinearSpace`); the normalizer + the sampled-path density must come from ONE forward
  (score/path self-consistency), so it swaps WITH the traceback in Window 3.
- **The precise framing (an imprecision Ian caught):** "ported to probspace" ≠ "wired into production". The
  linear-space DP `smideProbspaceLogForwardLinear` EXISTS + is parity-tested, but production `reattachWeight` →
  `pruneGraftAlignForward` → AlignNodes still runs the LOG `forwardLikelihoodLinearSpace`/`SmideForwardMatrix`.
  So the `batch-reattach-reduction` (sampled-pendant) tests are unaffected by Window 2 because Window 2 did not
  touch `reattachWeight`'s (still-log, traceback-coupled) forward — NOT because `reattachWeight` avoids DP.

**Window 3 — SMIDE traceback → probspace. FULL-MATRIX + LINSPACE PATHS + COORDINATED SET DONE (2026-07-14). The DB-critical window; NOT a wiring swap.** (Only the DEFERRED band-compact swap + log-kernel deletion remain — the banded/local paths stay on the log kernels by decision; see "Remaining" below.)
- **The discovery that reshaped it:** the DEFAULT production forward path is the FULL MATRIX
  (`forwardMemoryBudget = Infinity`, `smide-wasm.ts:189`) — its traceback is a MATERIALISED-MATRIX backward
  walk (`SmideForwardMatrix.traceback` → `smideTraceback`), with its own RNG-draw order. The probspace
  traceback that already existed (`smideProbspaceForwardTraceback`) is the D&C LINEAR-SPACE sampler — a
  DIFFERENT cut/RNG structure ⇒ it samples DIFFERENT paths ⇒ it is NOT a drop-in for the full-matrix walk.
  So Window 3 is not a wiring swap; the default path needed a NEW probspace FULL-MATRIX traceback.
- **The DB structure (why sampler + normalizer swap together, and no separate scorer is needed):** for the
  sync/wasm path the REVERSE density (`logAlignNodesProb`, mcmc.ts:712+) is NOT a re-traceback — it is
  `logPathProb(π) − getLogF(Lx,Ly,E,internal)`. So the only self-consistency to preserve is
  `traceback().logProb == logPathProb(π) − forwardInternal`, with the traceback and the `getLogF(E,internal)`
  normalizer read off the SAME forward. Swap the traceback AND the `getLogForward`/`getLogF(E)` normalizer
  together per backing; the direct `logPathProb(π)` is backend-independent.
- **Part 1 (TS reference kernel) DONE:** `smide-probspace.ts` `smideProbspaceForwardMatrixTraceback` — reuses
  the retained probspace `F`/`cumScale` (the matrix build extracted to `buildProbspaceForwardMatrix`, shared
  with `smideProbspaceLogForward`) and calls the IDENTICAL log-space walk `smideTraceback` with a `getLogF`
  closure = `log(F[i][j][s]) + cumScale[i]`. Same control flow + rng-draw order as the log full-matrix walk ⇒
  **path-bit-identical** (validated 0% mismatch DNA+protein, same seed) + logProb self-consistent to <1e-8
  (`smide-probspace-matrix-traceback.test.ts`). FULL-envelope only. NOT yet wired into production (pure
  reference-tier addition; no behaviour change).
- **Part 2 (full-matrix production path — both backings) DONE (2026-07-14).** The full-matrix SMIDE forward is
  now probspace at BOTH of its `makeSmideForward` backings, sampler + normalizer swapped together per backing:
  - **TS fallback** (`!wasmAvailable()`, FULL envelope): a new `ProbspaceBackedForward` (`ts/wasm/smide-wasm.ts`)
    — builds `buildProbspaceForwardMatrix` ONCE; `getLogForward`/`getLogF(E)` read `logForwardInternal`,
    `traceback` reuses `smideTraceback` over the probspace `F` (= `smideProbspaceForwardMatrixTraceback`'s
    construction). Banded/local/minimal TS fallback stays on the log `SmideForwardMatrix` (probspace band-compact
    is the next window). Wired only for `K === Infinity && envCoords === null`.
  - **WASM full path** (the tier jest actually runs): a new Rust `build_probspace_forward_matrix` (retains
    `f`+`cum_scale`; `probspace_log_forward_full` now delegates to it) + a wasm_bindgen struct
    `SmideProbspaceForwardMatrixWasm` (lazy `get_log_f` = `ln(F)+cum_scale`, only the O(path) traceback cells pay
    a log ⇒ forward stays transcendental-free; `get_log_forward`/`lx`/`ly` identical to the log struct) + the
    factory `smide_probspace_forward_full_wasm`. `makeSmideForward`'s full-envelope branch calls it; the SAME
    `WasmBackedForward` wraps it (traceback stays TS via `smideTraceback` reading `get_log_f`) — so no Rust
    backward-walk was needed. `npm run build:wasm` done.
  - **Validation (DB-safe):** Rust lib parity (`probspace_full_and_linear_match_logspace_{dna,protein}`) green;
    `mcmc.test.ts` (the canonical WASM↔TS Forward drift catcher) + `_diag_wasm_getlogf_parity` (WASM-probspace vs
    TS-probspace, 9 dp) green; fast suite 2872 pass (only the 4 pre-existing env fails). **Both trajectory
    goldens re-baselined CLEAN**: over the full 30- and 40-move chains — moveType diffs 0, ACCEPT FLIPS 0, post-move
    branch-length (state) diffs 0, new-NaN 0, max|ΔlogHR| = **8.9e-16 / 1.8e-15** (last ~1 ULP). I.e. the entire
    trajectory is byte-identical except the insignificant bits of logHR — the currently-bit-exact-self-consistent
    full-matrix path becomes ~1e-15 self-consistent, parity-proven DB-safe ([[reason-dont-experiment-for-db]]).
- **Part 2c (finite-budget LINSPACE path — both CPU backings) DONE (2026-07-14).** The `forwardMemoryBudget`-finite
  linear-space path is now probspace for the FULL envelope at both CPU backings (banded/local stay on the log kernels
  until the band-compact window — they carry the transposed-banded convention gap above):
  - **TS fallback** (`LinearSpaceBackedForward`, `ts/wasm/smide-wasm.ts`): gained a `probspace` flag (set to
    `K === Infinity && envCoords === null` by `makeCpuLinSpaceForward`); when set, `getLogForward`/`getLogF(E)` call
    `smideProbspaceLogForwardLinear(...,{internal})` and `traceback` calls `smideProbspaceForwardTraceback` (the D&C
    probspace sampler); else the log `forwardLikelihoodLinearSpace`/`smideForwardTracebackLinearSpace`.
  - **WASM path** (`WasmLinSpaceBackedForward`, the tier jest runs): the Rust D&C `smide_probspace_forward_traceback_linear_space`
    (already existed, NOT wasm-exported) is now wasm-exported via a new struct `SmideLinSpaceProbspaceForwardWasm`
    (`get_log_forward`/`get_internal_forward` → `probspace_log_forward_linear` [given a new `internal: bool` param],
    `traceback` → the D&C recursion over a `FullEnvelope`) + factory `smide_probspace_linspace_forward_full_wasm`;
    `buildWasmLinSpace`'s full-envelope branch calls it, the SAME `WasmLinSpaceBackedForward` wraps it (identical TS
    surface: `get_log_forward`/`get_internal_forward`/`traceback`). Banded/local still call the log factories. `npm run build:wasm` done.
  - **DB structure:** same as Part 2 — the reverse density is `logPathProb(π) − getLogF(E,internal)`, so sampler
    (traceback) + normalizer (`getLogF(E)`) are both probspace on this backing ⇒ `Q_used == Q_actual`.
  - **Validation:** Rust lib parity green; NEW direct parity block in `smide-linspace-wasm-parity.test.ts` — the WASM
    probspace factory's `get_log_forward`/`get_internal_forward` match the TS LOG reference to 1e-9 (probspace ≡ log)
    over 4 fixtures × {∞,4} budgets, and its same-seed traceback is path-bit-identical to the TS PROBSPACE D&C sampler
    (400 draws/fixture) with logProb self-consistent + coverage ≥0.85; the shim linspace block (forced-TS → probspace
    full-env) + the mcmc-runner `forwardMemoryBudget` block (WASM probspace end-to-end AlignSubtree chains, finite +
    deterministic) + `mcmc.test` drift catcher all green. Trajectory goldens byte-identical (default budget = ∞ ⇒
    full-matrix path, unchanged by the linspace swap). Parity-proven DB-safe ([[reason-dont-experiment-for-db]]).
- **Window 3 coordinated set — `tkf92PairForward` → probspace: DONE (2026-07-14, 44bbc29e).** The last summed-out
  result-only log Forward (`alignment-auxiliary.ts:tkf92PairForward`) now calls `smideProbspaceLogForward`. KEY
  simplification vs the window-2 deferral framing: `summedOut_B`/Service B does NOT own a separate Forward — it
  routes through `tkf92SummedOutParts → AlignmentAuxiliaryForwardCache.forward → tkf92PairForward`, the SAME
  function the tkf92-conditional Service A denominator uses. So the acceptance identity
  `summedOut_B + tkf92AlignmentAuxTotal == base_explicit` keeps EXACT cancellation (one Forward, appears +/−) and
  `base_explicit` uses `logPairAlignProb` (not a DP Forward), untouched. Result-only marginal ⇒ DB-safe by the
  ~1e-13 parity argument (no traceback pairing). Gates (`alignment-auxiliary.test`): ≤1e-8 identity 5.68e-14
  (unchanged), ≤1e-12 normalizer 1.02e-14 (NOT degraded — the window-2 "would degrade below 1e-12" concern was
  conservative; probspace ≈ true forward to ~1e-14 at these small L), `Σ_anc exp(base_explicit) ==
  makeTKFLogLikelihood` 3.55e-15. Goldens byte-identical (default sampler doesn't use the summed-out target).
  Fast suite 2872 pass. **Straggler (named, out of scope, result-only):** `webgpu/dispatchers/batched-deferred-forward.ts:37`
  (`new SmideForwardMatrix(...).getLogForward()`, a BMTR deferred-pendant descendant-marginal TS fallback) is a
  separate result-only Forward that could go probspace like window 2 — low-risk, deferred.
2. Band-compact swap + the transposed-banded convention gap — **convention gap RESOLVED-AS-DOCUMENTED
   (2026-07-14)**; the retain-cell probspace swap for banded/local/minimal is now **DONE (2026-07-14)** —
   Ian un-deferred it to unblock deleting the log kernels.
   - **The kernel:** ONE `visits()`-gated retain-cell probspace matrix (`buildProbspaceForwardMatrixEnveloped`,
     TS `ts/smide-probspace.ts` + Rust `build_probspace_forward_matrix_enveloped`, `rust/src/smide_probspace.rs`)
     mirrors `SmideForwardMatrix`'s DP EXACTLY (outer-i, inner-j, per-cell `env.visits(i,j,state)`, odds-ratio
     match emission, per-row rescale), retaining `F`+`cumScale` so `getLogF(i,j,s)=log(F)+cumScale[i]` serves the
     `smideTraceback` walk. Because it uses the CANONICAL `visits()` convention it reproduces ANY envelope —
     full/banded/local/**disconnected minimal-realign** — bit-for-bit vs the log matrix (this is what makes it a
     single kernel for all three non-full paths + resolves the transposed-band gap by construction).
   - **Wiring:** the TS `ProbspaceBackedForward` gained a `full` flag (full → the faster no-`visits()`
     `buildProbspaceForwardMatrix`; banded/local/minimal → the `visits()`-gated builder); ALL TS-fallback
     dispatch sites in `ts/wasm/smide-wasm.ts` (full, banded, local, minimal-realign, wasm-rejected fallback) now
     route through it — `SmideForwardMatrix` is no longer constructed anywhere in the TS forward dispatch. WASM:
     new factories `smide_probspace_forward_banded_wasm` / `smide_probspace_forward_local_wasm` (wasm_api.rs) build
     the SAME `AlignmentBandedEnvelope` / `LocalAlignmentEnvelope` and call the enveloped builder, wrapping the
     retained matrix in the existing `SmideProbspaceForwardMatrixWasm` (identical `get_log_forward`/`get_log_f`/
     `lx`/`ly` surface ⇒ the SAME `WasmBackedForward` + TS `smideTraceback`). `makeSmideForward`'s banded/local
     branches call them. `npm run build:wasm` done.
   - **Retirement / perf tradeoff (NAMED):** the analytic-delete `SmideForwardBandCompact` (O(band)) is OUT of the
     production dispatch; a narrow banded envelope now pays the dense O(Lx·Ly) visits() DP (minus the ~36
     transcendentals/cell — still a win over the log band-compact per-cell, but not O(band)). Acceptable because
     banded is discouraged (full-envelope default, [[no-band-for-hard-alignments]]); the win the swap buys is
     UNBLOCKING deletion + one convention. The local path was ALREADY dense (`SmideForwardMatrix`), so it is a
     strict win there.
   - **Validation (DB-safe by parity):** TS `smide-probspace-enveloped.test.ts` (enveloped builder vs
     `SmideForwardMatrix` on banded+local: scalar + internal odds normalizer + **traceback PATH bit-identical**
     same-seed; + the WASM banded production path vs the log oracle to 7 dp + finite traceback); Rust
     `probspace_enveloped_matches_smide_matrix_banded` (banded, DNA+protein); `smide-local-envelope-parity`
     (WASM local factory) + `smide-forward-shim` + `smide-wasm` + `_diag_wasm_getlogf_parity` green; `mcmc.test`
     drift catcher + both trajectory goldens byte-identical (default = full envelope, unchanged).
3. Delete the dead log-space CPU DP kernels — **PARTIALLY DONE (2026-07-14): the band-compact family is DELETED**;
   `SmideForwardMatrix` + the log linear-space kernels are KEPT (Ian's scoping: "delete redundant, keep oracle").
   - **Deleted (the retired band-compact family, TS + Rust + wasm):** the log `SmideForwardBandCompact`
     (`ts/smide.ts` + `rust/src/smide.rs` struct/impl/tests), the never-wired probspace band-compact
     `smideProbspaceBandLogForward` (`ts/smide-probspace-band.ts`, deleted file) + `probspace_band_log_forward`
     (`rust/src/smide_probspace_band.rs`, deleted module + `lib.rs` entry), the retired log wasm factory
     `smide_forward_banded_wasm` + the `SmideFwdInner::Band` variant (`rust/src/wasm_api.rs`), and the dedicated
     tests (`smide-bandcompact.test.ts`, `smide-probspace-band.test.ts`, `experiments/smide-probspace-band-check.ts`,
     the Rust band-compact tests). All retired by the band swap (production dispatch is 100% probspace). Rust lib
     65 tests pass, wasm rebuilt, fast suite green.
   - **KEPT as the definitive reference / oracle (per Ian):** `SmideForwardMatrix` (TS + Rust) — the LaTeX-faithful
     full-matrix log DP that ~18 test files validate probspace against + one production CPU fallback (the GPU
     batched-deferred-forward's `tsBatchDeferredForward` oracle/fallback). Cheap insurance; not dead. The log wasm
     full/local factories (`smide_forward_full_wasm`/`smide_forward_local_wasm` → `SmideFwdInner::Full`) are kept to
     exercise it via WASM.
   - **DEFERRED (named, still load-bearing):** the log linear-space `forwardLikelihoodLinearSpace` /
     `smideForwardTracebackLinearSpace` — still used by the banded/local FINITE-BUDGET linspace path (the probspace
     linspace FORWARD `smideProbspaceLogForwardLinear` is full-envelope-only; a probspace ENVELOPED linspace forward
     is the prerequisite). + a probspace Felsenstein PROFILE variant so the log `computeFelsensteinMatrix` can also go.
4. **LIVE-LEDGER operational re-baseline (NOT a code change — flagged for the human).** The ledger content-addresses
   the MANIFEST (`manifestDigest`), not a forward-likelihood value, so no LOCAL test hard-pins a kernel value
   beyond the 2 trajectory goldens (re-baselined here). BUT api.evolbrew.org is live: recomputing an EXISTING block
   from its manifest now yields a ~1e-13-divergent sampled state ⇒ the block's bit-exact re-verification fails.
   Deciding the migration (grandfather old blocks? version/code-hash bump? redeploy all clients atomically?) is an
   operational decision on a live production system, not a blind autonomous step — surface it before executing.
