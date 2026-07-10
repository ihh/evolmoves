# Batched multi-try reattachment (BMTR) — design, implementation, testing & integration plan

**Status:** Phase I SHIPPED + DB-validated + Phase-II Forward kernel GPU-validated, 2026-07-07
(branch `batched-multitry-reattachment`). Increments **1, 2, 3, 4, 5, 7, 8, 9, 10 done**; the
LaTeX amendment is applied (Appendix N, `\secref{batchreattach}`).
- **Inc 5 (WGSL batched linear-space Forward) DONE + GPU-validated** on 2× RTX 2080 Ti:
  N candidates' full scalar Forward in ONE dispatch match `forwardLikelihoodLinearSpace` to
  maxAbs 2.5e-5 < 1e-3 (`webgpu/kernels/wgsl/smide_forward_scalar_batched.wgsl`,
  `ts/webgpu/dispatchers/smide-batched.ts`, `run-smide-batched-parity.ts`). The probe (inc 4)
  sizes N by the linear footprint (measured `suggestedBatchN=6979` vs quad `101` on the live
  device — ~69× more candidates/dispatch).
- **Inc 6 (candidate-batched Felsenstein combine) + the deep BMTR hot-loop integration —
  named DEFERRAL.** Reasoning: (a) Felsenstein is ALREADY column-batched + carried-CLV-amortised
  (the candidate-independent up-down sweep — the dominant cost — is computed once; only the O(A²)
  combine is per-candidate), so a candidate-batched combine kernel has materially smaller upside
  than the Forward; (b) wiring the batched kernels into `batchReattachMTM`'s weight loop is a
  DB-critical refactor of the w_z weight path (currently each candidate samples its alignment via
  `pruneGraftAlignForward`; a batched-selection restructure would need re-validation of every BMTR
  + reattachMTM DB gate). The batched Forward kernel is the reusable prerequisite building block,
  now delivered + validated. Phase III (approach-A in-place unification) remains optional.

**Delivered (file map):** `ts/mcmc-runner.ts` `batchReattachMTM` (Mode-1 + Mode-2 dated) +
`BmtrOpts`; the 5-place move wiring (`--weight-batch-reattach` / `--bmtr-*`); `ts/webgpu/
probe-batch-capacity.ts` (linear-space N sizing). Tests: `batch-reattach-{reduction,dated-
reduction,trajectory,wasm-parity,runmcmc}.test.ts`, `probe-batch-capacity.test.ts`,
`_stat_db_batch_reattach{,_dated}.test.ts`. **Linear-space Forward** (Ian, 2026-07-07): BMTR's
per-candidate weight uses the SCALAR realign-marginal Forward, which already routes through the
linear-space (rolling-strip, O(Ly)) backend across all tiers (`forwardLikelihoodLinearSpace` /
`smide_linspace_forward_*` / `smide-linspace` WebGPU); the probe sizes the batch by that linear
footprint (N ~Lx× larger than a quadratic-dp batch).

**Original plan status:** plan, 2026-07-07. Branch `claude/kernel-moves-gpu-forward-tmm5lo`.
**Goal:** a **generalization of the existing `reattachMTM` move** (not a new algorithm) that evaluates
**many** joint reattachment configurations
`(reattachment branch, midpoint split, pendant length, clock rates)` per proposal, selecting among
them by their **exact realign-marginal target weight**, with the candidate set drawn/weighted by an
**externally-supplied proposal** (default = the carried-homology substitution-only surrogate). Its
distinguishing feature is that **all the candidates' Forward-algorithm evaluations are computed at
once** — a single batched GPU dispatch (with a CPU/WASM ledger-safe tier and a TypeScript reference),
sized by a GPU-capability probe run before sampling begins.
**Applies to both Mode 1 (free branch lengths) and Mode 2 (dated time-tree).**
**Alignment:** generalises the single-target `reattachMTM` engine (`doc/archive/reattach-rewire-handoff.md`),
consumes the pluggable attachment seam (`\secref{pluggableattach}`, `doc/archive/proposals/likelihood-guided-attachment.md`),
reuses the carried-CLV surrogate (`ts/carried-clv.ts`, `doc/findings/carried-attachment-determinism.md`),
and builds the deferred WebGPU "batch/vmap dispatch" item (`doc/plans/webgpu-port.md` §11).

---

## 0. TL;DR

Today every reattachment move (`PG`/`PGA`/`slide`/`NNI`, Mode-2 `timeValidSlide{,Mtm}`) routes through
**one** engine, `reattachMTM` (`ts/mcmc-runner.ts`). That engine is *single-target*: an attachment
policy `\proposal_att` picks **one** branch, then `K` Liu–Liang–Wong length-tuple trials are run on
that one branch. Which branch to try is decided by a cheap surrogate (the bali-phy carried-homology
substitution score), and only *after* selecting a branch is the expensive realign-marginal Forward
computed — once, for the chosen branch's `K` trials.

BMTR removes the "pick one branch first" bottleneck. It treats the **whole product space**
`(branch, split, pendant, rates)` as the multiple-try trial set: draw `N` trial configurations, compute
**all `N`** realign-marginal Forward + Felsenstein weights *in one batched dispatch*, select `∝ W`, form
the matched-reverse reference set, and accept with the standard MTM ratio `min(1, ΣW/ΣW̃)`. The
externally-supplied proposal shapes *which* configurations get tried (mixing only); Metropolis–Hastings
against the true target owns correctness (the arbitrary-weights firewall of `\secref{pluggableattach}`).

`N` is fixed before sampling — chosen by a new GPU-capability probe so the batch fills the device — and
the batch is split into sub-dispatches if it would exceed GPU memory.

**This is a generalization of an existing move, delivered without modifying it in place.** BMTR reuses
`reattachMTM`'s primitives (`reattachWeight`, `pruneGraftAlignForward`, the timing wrappers, the
carried-CLV surrogate) **verbatim**; it is shipped as a **sibling entry point** first (small blast
radius), with an optional later in-place unification into `reattachMTM`. See §0bis.

---

## 0bis. Modify-vs-new decision and delivery sequencing

**Mathematically BMTR *is* `reattachMTM`, generalized along the branch axis.** The existing engine varies
the length tuple on **one** policy-selected branch (`M=1`, `K` length trials). BMTR additionally varies
the **branch** (`M>1`). The fully-unified engine is the `M×K` product; today's `reattachMTM` is exactly
its `M=1` corner — which is the **bit-identical reduction anchor**. Same per-candidate weight, same
forward constructor, same accept algebra (`logZF − logZR`), same surrogate.

**But "modify the engine in place" and "reuse the engine's parts" are two very different blast radii,**
because `reattachMTM` (`ts/mcmc-runner.ts:2169`) is the *single* engine that `PG`, `PGA`, `slide`, `NNI`,
and both Mode-2 slides dispatch through. It is pinned by **five DB gates** —
`_stat_db_reattach_mtm` (4 gates), `_stat_db_nni`, `_stat_db_slidenode`, `_stat_db_timevalid_slide`,
`_stat_db_timevalid_slide_mtm` (the two dated gates ~30 min each) — and **two bit-exact goldens**
(`attachment-proposal-golden.json`, `branch-length-migration-golden.json`).

| Approach | What changes | Blast radius |
|---|---|---|
| **A. In-place** — teach `reattachMTM`'s loop to range over branches (the `M×K` engine, the reattach-rewire "one engine" ideal) | the engine body: forward trial loop, reverse reference-set construction, fold `logAttach` into the weight | **Large** — must keep all 5 DB gates + 2 goldens bit-identical (achievable, the reattach-rewire pattern, but the expensive careful kind of change) |
| **B. Sibling `batchReattachMTM`** — reuse `reattachWeight`/`pruneGraftAlignForward`/wrappers/`carried-clv` verbatim | one new function + its own gates; existing engine byte-untouched, new dispatch behind a default-0 weight | **Small** — shared primitives read-only; matches how every prior move was added |

**Decision: B first, then optionally A as a later bit-identical-gated unification pass.** Approach B gets
a correct, DB-validated, both-modes move at small blast radius without re-risking the five existing gates;
folding it into `reattachMTM` afterwards (the "unify every reattachment move onto one engine" directive of
`reattach-rewire-handoff.md`) is a self-contained refactor gated on keeping every existing golden/DB test
bit-identical. The reused primitives are **not** modified under either approach — only the trial-loop /
reference-set orchestration differs.

**Effort / risk (focused engineering).**
- **CPU-complete, correct, both modes: ~2–3 weeks** (increments 1–3, 7–10 below) — the move is fully
  functional and DB-validated on WASM/TS with **no GPU**.
- **+ GPU batched kernels: ~4–6 weeks total** (increments 4–6) — the WGSL batched Forward is the long
  pole and the only irreducibly-new surface (the deferred batch/vmap item exists in no tier yet). GPU is
  **pure speedup**; it lands after the CPU tiers are green and never gates correctness (the `wasm-f64`/
  `gpu-f32` ledger firewall keeps f32 out of any bit-exact claim).
- **Highest risk:** the multi-branch reverse reference-set + surrogate-normaliser DB bookkeeping (where
  the reattach-rewire bugs lived). Contained by the `M=1`→`reattachMTM` bit-reduction, the
  uniform-surrogate reduction, the flux-DB gate, and the exact-posterior topology calibration.

---

## 1. What already exists (reuse, do not rebuild)

| Component | Location | Role for BMTR |
|---|---|---|
| Unified reattachment engine (single-target LLW-MTM) | `ts/mcmc-runner.ts` `reattachMTM` (~:2169) | BMTR is its multi-branch generalisation; the accept algebra `logZF − logZR + logAttach + hook` is inherited |
| Per-candidate forward construction (all factors decomposed) | `ts/mcmc.ts` `pruneGraftAlignForward` (:2422) / `pruneGraftForward` (:2548) → `PGAForwardBreakdown` (:2391) | the reference (f64) per-candidate weight producer; the batched kernels must reproduce its `logLHPrime`, `logProbAlignFwd`, lift sums, `logProbMidFwd` |
| Per-candidate weight assembly (`\reattachweight`) | `ts/mcmc-runner.ts` `reattachWeight` (:2384) | reused verbatim; BMTR only changes how `logQ`/`logQTilde` fold in the branch-selection density |
| w_z augmented-target marginal (`\eqnref{pgamtmweight}`) | `SplitAndAlign`/`AlignNodes` Forward marginal (`ts/mcmc.ts:619,1950`) | the "Forward algorithm step" that GPU batches: `AlignNodes`' `getLogForward()` per candidate |
| Carried-homology substitution surrogate (β-less `s_sub`) | `ts/mcmc-runner.ts` `scoreCarriedEdgeSub` (:540); batched up–down `makeCarriedCLVScorer` (`ts/carried-clv.ts`) | the **default external proposal** `g(b) = exp(β·s_sub(b))`; already deterministic/RNG-free and DB-symmetric |
| Externally-supplied proposal seam | `AttachScorerCtx` + `attachmentPolicy.candidateScorer` (`ts/priors.ts:508,563`); `withResidual`/`scoreAll` (`ts/mcmc-runner.ts:592,606`) | the additive residual `f_θ`; BMTR's external proposal is exactly `g(b)=exp(β·s_sub+Σf_θ)` |
| Firewall lemma (arbitrary weights → mixing, not correctness) | `\secref{pluggableattach}` (`main.tex:3599`); `doc/tex/nn-kernel.tex` | the DB argument BMTR's external proposal rests on |
| Mode-2 dated wrapper (age × rate → 4 lengths) | `ts/mcmc-runner.ts` `makeDatedWrapper` (:2420); `timeValidEdges` (`ts/timetree/topology.ts:57`) | clock-rate coordinate axis + time-valid candidate set |
| WGSL SMIDE Forward + Felsenstein | `webgpu/kernels/wgsl/smide_forward_rowscan.wgsl`, `felsenstein_upward.wgsl`; dispatchers `ts/webgpu/dispatchers/{smide,felsenstein}.ts` | the DP kernels BMTR adds a batch axis to |
| GPU host + buffer/pipeline caches | `ts/webgpu/host.ts` (`tryGetHost`, `storageBuffer`, `readBufferF32`) | reused verbatim; extended with the capability probe |
| WASM f64 Forward/Felsenstein shims | `ts/smide-wasm.ts` (`makeSmideForward`), `ts/felsenstein-wasm.ts` | the ledger-safe (audit-tier) batch backend |
| Ledger tier typing | `ts/ledger/exec-mode.ts` (`bitExactMode`/`acceleratedMode`, `auditTierClaim`), `ts/ledger/epoch.ts` | `wasm-f64` = bit-exact/replayable; `gpu-f32` = statistical — BMTR obeys this split |
| Geometric bin padding {8,16,…,4096} | `doc/plans/webgpu-port.md` §6 | the batching enabler (uniform `(Lx,Ly)` per bin ⇒ one compiled pipeline covers the batch) |
| Trajectory logger / features (NN training data) | `ts/nn-trajectory-logger.ts`, `ts/nn-features.ts` | BMTR emits the same per-candidate trace (now with `N` real branches, not one) |

**Key inheritance:** BMTR is a strict generalisation. `N=1` (single candidate) must reduce
**bit-identically** to today's `reattachMTM`; that is the load-bearing regression gate.

---

## 2. The move — mathematics

Notation follows `main.tex` (§"Multiple-try reattachment", `\seclabel{prunegraftalign}`): prune node
`j`, pruned child `x`, contracted-tree neighbours `i,k`, candidate target branch `(l,n)` with `l` on
`j`'s side, midpoint `m`. A **configuration** `c = (b, u, ℓ_mx, ρ)` is a target branch `b=(l,n)`, a split
`u∈(0,1)` (with `ℓ_lm = u·ℓ_ln`), a pendant length `ℓ_mx`, and — Mode 2 only — the created-edge clock
rates `ρ = (ρ_lm, ρ_mn, ρ_mx, ρ_ik)`. Let `H'_c` be the realigned regraft it induces
(via `SplitAndAlign` at the midpoint) and `𝒞(H)` the feasible candidate-branch set of `H`.

### 2.1 The external proposal over the trial set

An **external proposal** supplies a strictly-positive per-branch weight
```
g(b | H) = exp( β · s_sub(b | H) + Σ_θ f_θ(b | H) ),     b ∈ 𝒞(H)
```
where `s_sub(b|H)` is the **carried-homology substitution-only log-likelihood** (the deterministic,
RNG-free `\prunegraft` regraft with the current homology carried through the near endpoint — the
`scoreCarriedEdgeSub`/`makeCarriedCLVScorer` surrogate) and `f_θ` are the optional additive residuals of
the pluggable seam (`candidateScorer`). The **reference proposal** is `f_θ ≡ 0`, i.e.
`g(b) = exp(β·s_sub(b))` — the bali-phy edge selection at `β = 0.1` (the validated sweet spot,
`--reattach-attach-beta`). `g` is **substitution-only** and computed on the **carried** (unrealigned)
alignment, so it is cheap and identical forward/reverse.

Two regimes for turning `g` into `N` trials:

- **Exhaustive** (`N ≥ |𝒞(H)|`, the common case on small/medium trees): try **every** feasible branch
  once, one coordinate draw `(u, ℓ_mx, ρ)` per branch. `g` then only shapes the (deferred) coordinate
  proposal and **drops out of correctness** — every candidate is in the trial set, exactly as today's
  `scoreAll` enumerates all candidates.
- **Surrogate-subsampled** (`N < |𝒞(H)|`, large trees): draw `N` branches i.i.d. `∝ g` (with
  replacement) — `g` importance-samples the trial set, and its normaliser ratio `Z_g(H')/Z_g(H)`
  enters the acceptance (the firewall). Reach-`d` restriction of `𝒞(H)` composes here (symmetric ⇒
  DB-exact local variant), exactly as `distanceWeightedAttachmentProposal`.

### 2.2 Per-candidate weight (`\reattachweight`, unchanged core)

For each trial `c_k`, the importance weight is the existing augmented-target `reattachWeight`
```
log W_k = [ logL(H'_k) − logProbAlignFwd_k ]        # w_z alignment-marginal target (\eqnref{pgamtmweight})
        + logPrior(H'_k, extra'_k)                   # Mode-1 branch-length prior OR Mode-2 coalescent+clock terms
        + destLiftSum_k − logProbMidFwd_k            # path lifts − midpoint indel density
        − logQ_k                                     # coordinate proposal density (Jacobian folded)
```
with the **only** BMTR change being that `logQ_k` folds in the branch-selection density of the external
proposal:
```
logQ_k = logQ_coords(u_k, ℓ_mx,k, ρ_k)   +   [ log g(b_k | H) − log Z_g(H) ]
                                              └───── present only in the subsampled regime ─────┘
```
`logQ_coords` is exactly today's undated (`offset u ~ U(0,1)`, pendant `ℓ_mx ~ Exp` or inherited) or
dated (`age t_m ~ U(window)`, rates `ρ ~ lognormal(M,σ)`) density. In the exhaustive regime the
`log g − log Z_g` term is omitted from **both** sides and cancels identically.

### 2.3 Selection, reference set, acceptance (standard MTM, unchanged shape)

1. Compute all `N` forward weights ⇒ `logZF = logSumExp_k(logW_k)`.
2. Select `k* ∝ W_k`; the proposed state is `H'_{k*}`.
3. Reference set at `H'_{k*}`: the **home stratum** `W̃_home` (the reverse trial that regenerates `H`,
   scored at its reverse densities `logLHistory − logProbAlignRev + logPrior(H) + srcLiftSum −
   logProbMidRev − logQTilde`) plus, in the subsampled regime, `N−1` fresh reverse trials drawn from
   the reverse proposal on `H'_{k*}`'s candidate set (grafting `x` back onto `(i,k)` etc.); in the
   exhaustive regime, the reverse trial set is the full `𝒞(H'_{k*})` scored once each. ⇒ `logZR`.
4. Accept `min(1, ΣW/ΣW̃)`:
```
logA = logZF − logZR   (+ hook.logHR)
```
The surrogate-normaliser ratio `Z_g(H'_{k*})/Z_g(H)` is carried inside `logQ`/`logQTilde` and appears in
`logA` automatically (the importance-selection Hastings, now unified into the weight rather than a
separate `\proposal_att(rev)/\proposal_att(fwd)` factor).

### 2.4 Reductions (the correctness anchors)

- **The `M=1` corner** (single policy-selected branch, `K` length trials — no branch variation) ⇒
  **bit-identical** to today's single-target `reattachMTM` (`log g − log Z_g = 0`; the separate
  `\proposal_att` Hastings reappears). This is the primary regression gate and the anchor for a later
  in-place unification (§0bis approach A).
- **`g` uniform, exhaustive** ⇒ a pure product-space MTM with no surrogate — DB-exact by LLW with a
  deterministic trial set; cross-checks the firewall term is inert.
- **Mode 2, `N=1`** ⇒ today's `timeValidSlide` (dated wrapper); **`N` reach-`d`** ⇒ today's
  `timeValidSlideMtm`.
- Turning the external residual `f_θ ≡ 0` off ⇒ the reference (carried-CLV) proposal — bit-identical to
  the `β·s_sub` policy (`candidate-scorer-bit-identical.test.ts` pattern).

### 2.5 Why detailed balance holds (inherited, not new)

BMTR is Liu–Liang–Wong MTM (`\cite{LiuLiangWong2000}`) with the trial set = configurations in the
product space and the augmented-target marginal weight of `\pgamtm` (whose per-state flux DB is validated
to `maxDev 0.079`, `_stat_db_pga_mtm_wz`). The external proposal `g` enters **only** through the
symmetric selection normaliser `Z_g(H)`/`Z_g(H')`, applied identically forward and reverse ⇒
`\targetdistribution` invariant for **any** strictly-positive `g` (the arbitrary-weights firewall,
`\secref{pluggableattach}`). The one obligation the external proposal owes is **canonical-history
invariance** of `g` (child-order + leaf-relabelling), the same sole gate the NN residual owes
(`\secref{nnresidual}`) — inherited free from the carried-CLV surrogate (content-keyed, order-free) and
enforced by the existing featuriser-invariance machinery for any `f_θ`.

---

## 3. The GPU batch — "all Forward steps at once"

### 3.1 What is batched

Per candidate `c_k`, the expensive quantities are:
- **the realign-marginal Forward** `T_marg,k = AlignNodes` Forward likelihood (`getLogForward()`) of the
  pendant `x` against the ancestral profile at `m` over an envelope band — a 2D SMIDE Forward DP, and
- **the Felsenstein substitution likelihood** `logL_sub(H'_k)` — a per-column tree peel.

Both are independent across `k` ⇒ a batch axis over `k`. The batched kernels:

- **`smide_forward_batched.wgsl`** — `smide_forward_rowscan.wgsl` with a leading batch dimension.
  Bind group gains a per-candidate stride: `dp` buffer sized `N·(Lx+1)(Ly+1)·3`, `log_match` sized
  `N·Lx·Ly`, per-candidate `(Lx_k, Ly_k) ≤ (LX_bin, LY_bin)` with out-of-range cells masked to `NEG_INF`.
  Dispatch `dispatchWorkgroups(rowscanGroups, N, 1)` (the `y`/batch axis). Reads back only the `N` scalar
  `logForward` values (`readBufferF32` partial readback).
- **`felsenstein_upward_batched.wgsl`** — the existing column-parallel peel with an added candidate axis;
  or, preferred, reuse the **carried-CLV up–down amortisation**: the contracted-tree directional CLVs
  (`down`/`restAtP`) are candidate-independent (computed once), so only the `O(A²)` attachment-node
  combine + the `O(L)` surgery are per-candidate — a batched combine kernel `felsenstein_attach_combine_batched.wgsl`
  over `(N, columns)`.

### 3.2 Bin padding and sub-batching

Per `doc/plans/webgpu-port.md` §6: pad each candidate's `(Lx_k, Ly_k)` to the geometric series
`{8,16,32,64,128,256,512,1024,2048,4096}`. Candidates are **grouped by bin** so each batched dispatch has
uniform `(LX_bin, LY_bin)` ⇒ one compiled pipeline (cached by `(LX,LY)` per the existing dispatcher
caches) covers the group. `N` candidates spanning `B` distinct bins ⇒ `B` dispatches (each still batched),
not `N`. The pruned pendant `x` is the same across all candidates (only the ancestral profile at `m` and
the band shift), so `Ly` (the `x` axis) is a single bin; `Lx` (the ancestral profile length at `m`) bins
by the target branch's local column count.

### 3.3 GPU-capability probe (new, sized before sampling)

A new module `ts/webgpu/probe-batch-capacity.ts`:
```ts
export interface GpuBatchCapacity {
  maxStorageBinding: number;   // device.limits.maxStorageBufferBindingSize
  maxBufferSize: number;       // device.limits.maxBufferSize
  maxWorkgroupsPerDim: number; // device.limits.maxComputeWorkgroupsPerDimension
  maxInvocationsPerWG: number; // device.limits.maxComputeInvocationsPerWorkgroup
  maxWgStorage: number;        // device.limits.maxComputeWorkgroupStorageSize
  // derived:
  suggestedBatchN(binLx: number, binLy: number, cols: number, A: number): number;
}
export async function probeGpuBatchCapacity(): Promise<GpuBatchCapacity | null>;
```
`suggestedBatchN` computes the per-candidate byte footprint of the largest bin in play — the SMIDE `dp`
buffer `(binLx+1)(binLy+1)·3·4` + `log_match` `binLx·binLy·4` + the Felsenstein combine buffers
`cols·(A+1)·4` — and returns `N = floor( usable / footprint )` clamped by `maxWorkgroupsPerDim` on the
batch axis, with `usable = 0.8 · min(maxBufferSize, maxStorageBinding)` (the `0.8` headroom mirrors
`profile-forward.ts:125`'s existing `suggestedGpuCellLimit`). This runs **once at sampler start**
(`runMCMC` init), yielding the fixed `N` used for every BMTR proposal that session; **batches larger than
one dispatch are split** into `ceil(N_wanted / N_capacity)` sub-dispatches accumulated on host. On no-GPU
(`tryGetHost()===null`) or `bitExactMode()`, `N` falls back to a CLI default (`--bmtr-candidates`, e.g.
32) run on the WASM/TS tier.

### 3.4 Ledger-safe tier discipline (hard constraint)

Per `ts/ledger/exec-mode.ts` + `webgpu-port.md` §5: **GPU f32 is a statistical tier; the M-H acceptance
ratio must be f64.** BMTR therefore uses the GPU batch to compute the `N` weights that drive
**selection** and the **acceptance sum** in the `gpu-f32` (accelerated) tier — a statistically-equivalent
chain — while the `wasm-f64` (audit/bit-exact) tier computes the **same** `N` weights via the batched
WASM f64 Forward. `bitExactMode()` (`setGpuPolicy('neither')`) forces the WASM path; a `gpu-f32` BMTR
result can never compile into an `auditTierClaim` (the `TaggedRun<'wasm-f64'>` gate blocks it statically).
This mirrors the existing SMIDE/Felsenstein tier split exactly — BMTR adds no new ledger semantics, only a
batched backend behind the same `LedgerTier` firewall.

---

## 4. The three tiers (parity chain TS → WASM f64 → WGSL f32)

| Tier | Backend | Precision | Role |
|---|---|---|---|
| **TypeScript reference** | loop `pruneGraftAlignForward` over the `N` candidates | f64 | definitive correctness; the parity oracle |
| **WASM f64 (ledger-safe)** | batched `makeSmideForward` (f64) per candidate + batched WASM Felsenstein | f64 | production CPU + audit/bit-exact tier; parity vs TS `atol 1e-12` |
| **WGSL f32 (accelerated)** | `smide_forward_batched.wgsl` + `felsenstein_attach_combine_batched.wgsl` | f32 + log-rescale | production GPU; parity vs TS `atol 1e-3`; selection/accept-sum only, never a bit-exact claim |

The **weight-assembly and acceptance arithmetic live once, on host f64** (TS/WASM), consuming a
`Float64Array`/`Float32Array` of the `N` per-candidate `T_marg` and `logL_sub` values from whichever
backend produced them. Only the DP *reads* come from the batched backend; `reattachWeight`, `logSumExp`,
the selection draw, and `logA` are shared f64 code. This is the same "keep M-H on f64" discipline the
existing async shims follow.

---

## 5. Implementation increments (each independently green)

This realises **Approach B** (§0bis): a sibling `batchReattachMTM` reusing the existing engine's
primitives, so every step keeps `npm test` (fast suite) + `npm run typecheck` green and — critically —
the five existing gates (`_stat_db_reattach_mtm`, `_stat_db_nni`, `_stat_db_slidenode`,
`_stat_db_timevalid_slide{,_mtm}`) + the two goldens (`attachment-proposal`, `branch-length-migration`)
**bit-identical** throughout, because `reattachMTM` itself is not touched. BMTR is inert until its
`--weight-batch-reattach` (default 0) is set.

**Phase I (CPU-complete, ~2–3 wk):** increments 1–3, 7–10 — a correct, DB-validated, both-modes move on
WASM/TS with no GPU. **Phase II (GPU, ~2–4 wk):** increments 4–6, pure speedup behind the ledger firewall.
**Phase III (optional):** increment 11 — fold BMTR into `reattachMTM` (Approach A) as a later
bit-identical-gated unification, only if the "one engine" ideal is worth the larger blast radius.

1. **TS reference `batchReattachMTM` (Mode 1), N-candidate loop, no GPU.**
   New `ts/mcmc-runner.ts` `batchReattachMTM(rng, history, params, …, opts: BmtrOpts, currentExtra, terms)`.
   `BmtrOpts = { realign, N, pendant, external: 'carried' | AttachmentScorerList, reach?, dated? }`.
   Reuses `reattachWeight` + `pruneGraftAlignForward` per candidate; builds the product-space trial set
   (exhaustive when `|𝒞|≤N`, `∝g` subsample otherwise), selects, forms the reference set, accepts.
   Gate: **`N=1` reduces bit-identically to `reattachMTM`** (a direct differential test) + a `runMCMC`
   `strictMoves` smoke.
2. **DB gate (Mode 1).** `ts/__tests__/_stat_db_batch_reattach.test.ts` — flux-balance
   (`maxDev < 0.5`) on the lumped `(topology, alignment)` cells; plus the `g`-uniform-exhaustive and
   `N=1` reductions. Also an **exact-posterior topology calibration** differential vs
   `reattachAttach='uniform'` (the `topo-calibration.ts` harness) confirming no selection bias for
   `β>0` (inherited from `likelihood-guided-attachment.md`'s Mode-1 calibration).
3. **WASM f64 batched backend.** Route the `N` per-candidate Forward evaluations through
   `makeSmideForward` (f64) and the batched WASM Felsenstein; parity harness
   `ts/__tests__/batch-reattach-wasm-parity.test.ts` vs the TS reference (`atol 1e-12`). Ledger-tier
   check: BMTR result under `bitExactMode()` is byte-identical across two runs
   (`determinism-harness.ts` pattern).
4. **GPU capability probe.** `ts/webgpu/probe-batch-capacity.ts` (+ unit test with a mocked `device.limits`).
   Wire the probe into `runMCMC` init to fix `N` for the session; log the chosen `N` and sub-batch count.
5. **WGSL batched Forward kernel.** `webgpu/kernels/wgsl/smide_forward_batched.wgsl` +
   dispatcher `ts/webgpu/dispatchers/smide-batched.ts`; bin-group + sub-batch on host. Parity script
   `ts/webgpu/scripts/run-smide-batched-parity.ts` (template `run-smide-parity.ts`, `atol 1e-3`,
   `SKIP` on no-GPU) wired into `npm run test:webgpu`.
6. **WGSL batched Felsenstein combine kernel.** `felsenstein_attach_combine_batched.wgsl` +
   dispatcher; parity script vs `ColumnLogProb`/carried-CLV (`atol 1e-3`). Reuse the carried-CLV
   directional-CLV amortisation (contracted-tree peel once, per-candidate combine batched).
7. **Mode 2 (dated).** Add the clock-rate coordinate axis + `timeValidEdges` candidate set to
   `batchReattachMTM` (the `opts.dated` branch, mirroring `makeDatedWrapper`); the batched Forward is
   mode-agnostic (per-candidate branch lengths derived from age×rate feed the same kernels). Gate:
   `_stat_db_batch_reattach_dated.test.ts` flux DB (`maxDev < 0.5`) + `N=1`→`timeValidSlide` reduction +
   the `β=0` reduction to the count-ratio path.
8. **CLI + move wiring.** `--weight-batch-reattach`, `--bmtr-candidates <N>`, `--bmtr-external
   carried|uniform`, `--bmtr-realign`, `--bmtr-reach`; the 5-place move registration
   (`MoveType` union, options-spec rows ×2 commands, weight read, `mwInitial` + selector line, execute
   branch). Golden `--help` snapshot + a `strictMoves` all-arms smoke.
9. **Trajectory logging.** Emit the `N`-candidate `ReattachTrace` (already the logger's format;
   `candBranches` now has `N` entries). No chain perturbation (`logTrajectory` off ⇒ bit-identical).
10. **Docs sync (the CLAUDE.md ⚑ checklist).** LaTeX↔TS cross-ref row, README capability line, roadmap
    audit flip, plugin-guide note (BMTR as the batched-proposal consumer of the attachment seam),
    CLAUDE.md "Current state" landmark + test count bump.
11. **(Phase III, optional) In-place unification (Approach A).** Fold `batchReattachMTM` into
    `reattachMTM` so a single `M×K` engine covers every reattachment move, retiring the sibling. Gated on
    re-confirming all five existing DB gates + both goldens **bit-identical** (the `M=1` corner is the
    proof), plus the BMTR gates. Only worth it for the "one engine" ideal of `reattach-rewire-handoff.md`;
    the larger blast radius is why it is sequenced last, not first.

---

## 6. Testing & parity plan

- **Reductions (bit-exact, `Object.is`/differential):** `N=1`→`reattachMTM` (Mode 1) and
  →`timeValidSlide` (Mode 2); `g`-uniform-exhaustive→pure product-space MTM; `f_θ≡0`→carried-CLV policy;
  Mode-2 `β=0`→count-ratio path.
- **DB gates (`_stat_*`, flux-balance `maxDev < 0.5`):** `_stat_db_batch_reattach` (Mode 1),
  `_stat_db_batch_reattach_dated` (Mode 2). Flux DB is selection-target-blind
  (`flux-db-blind-to-selection-potential`) ⇒ selection-correctness of `β>0`/`f_θ` is inherited from the
  Mode-1 exact-posterior topology calibration + the shared-code argument.
- **Tier parity:** TS↔WASM `atol 1e-12` (`batch-reattach-wasm-parity.test.ts`); TS↔WGSL `atol 1e-3`
  (`run-smide-batched-parity.ts`, `run-felsenstein-attach-batched-parity.ts`); ledger byte-identity under
  `bitExactMode()`.
- **Canonical-invariance:** the external proposal `g` must be order-free (extend
  `nn-features-invariance.test.ts` to the BMTR candidate context) — the sole selection-correctness gate.
- **Effectiveness (not correctness):** ESS/second and lag-1 RF vs single-target `reattachMTM` on BB12029
  and a 12–18-leaf holdout; the go/no-go is whether the batched Forward's throughput beats
  `N`× single-target (the `webgpu-port.md` H2 cost/benefit question).

---

## 7. Proposed LaTeX amendment

BMTR **generalises the core `\pgamtm` move** (`main.tex` main body, `\seclabel{prunegraftalign}`), so its
spec is not covered by the phylodynamics/substitution/NN standing exemptions. Per CLAUDE.md the amendment
is **propose-first**: the full draft lives in
**`doc/proposals/batched-multitry-reattachment-latex-amendment.md`** (a new quarantined appendix
`doc/tex/batch-reattach.tex`, `\input` by `main.tex`, that **references** `\secref{prunegraftalign}` and
`\secref{pluggableattach}` without editing them — the nn-kernel.tex pattern). **No `doc/tex/` edits are
made until the author approves.** The amendment defines `\seclabel{batchreattach}`, the batched trial-set
weight (folding `\eqnref{pgamtmweight}`'s `1/(h^mid q)` with the surrogate normaliser), the `N`-way
selection/reference/acceptance, the `N=1` reduction to `\pgamtm`, and the batched-Forward remark (tier
firewall, bin padding), citing `\cite{LiuLiangWong2000, RedelingsSuchard2005}`.

---

## 7bis. Marginal (deferred-pendant) path — M1–M4 SHIPPED (2026-07-07)

A layer for the NN kernel: evaluate the reattachment weight *marginally over the pendant alignment*
(no pendant sampled) from ONE peel, with the coordinate proposal `(u, ℓ_mx[, ρ])` supplied from
OUTSIDE.  `ts/reattach-marginal.ts`:

- **M1/M2** `insideOutsideMessages` (`carried-clv.ts`) + `midpointColumnPSWM` — midpoint-node PSWM at
  split u from one inside×outside peel (parity vs per-candidate re-peel, 1e-9).
- **M3a** `marginalReattachWeight` = `getLogForward + Σ_{cols invisible to both m,x}logSub +
  logIndel(h_m)`.  The m-invisible term is the non-obvious correction (`getLogForward` scores only
  m/x-present columns; `reattachMTM` sidesteps it via full `logLHPrime`).  It is a **proposal weight**,
  tracking the true marginal to a near-constant baseline offset (~3.5 nat, the joint-HMM m-from-eq term
  that cancels in `AlignNodes`' H-R).  Oracle `reattach-marginal-weight.test.ts` (brute-force
  `logSumExp_φ logTarget` over all pendant alignments) pins `M − W` near-constant (spread 0.10 nat).
- **M4** `peelEdge`/`midpointPSWMFromPeel`/`marginalReattachWeightsForEdge` — peel once per edge, eval an
  externally-supplied `CoordinateTry[]` list (the coordinate-axis analogue of the branch-axis
  `candidateScorer`; the NN reads the peeled quantities without re-peeling).

DB firewall unchanged (w_z consistency; the weight affects mixing not correctness).  **M3b** (the
deferred two-stage acceptance: select by `W`, then sample only the winner's pendant) is NOT wired —
until then the DB-exact path is `reattachMTM`'s sampled-pendant `reattachWeight`.  Handoff:
`doc/archive/bmtr-marginal-nn-handoff.md`.

## 8. Non-goals (v1) / deferred (named, not dropped)

- **Alignment-conditioned batching** — BMTR's weight is the alignment-*marginal* w_z; a fixed-alignment
  batched variant is the antithesis (`reattach-rewire-handoff.md` decision #2, "they don't mix"). Not built.
- **Batching across the pruned subtree `x` choice** — v1 fixes `(j,x)` per proposal (one prune, many
  regrafts); batching over multiple prunes is a later increment.
- **Sampled-ancestor / FBD-degree-2 targets** — the time-valid candidate set follows `timeValidEdges`; SA
  moves are orthogonal (deferred with F3 SA).
- **burn-wgpu / native-Rust batch** — the Rust `wgpu` host consumes the same WGSL later
  (`rust-port.md`); v1 is TS-host WebGPU + WASM.
- **Learned external proposal `f_θ`** — the seam is wired (`candidateScorer`); training is the NN-kernel
  program (`doc/plans/nn-kernel-kickoff.md`), which BMTR now feeds richer `N`-branch trajectories to.
- **Substitution-model params as extra co-sampled state** — v1's "other relevant state" is the Mode-2
  clock rates only; folding GTR/indel params into the trial tuple is a later composition.
- **Cross-eval per-candidate column cache reuse across moves** (F5.10) — the within-move carried-CLV
  amortisation is v1; a persistent cache is deferred.

---

## 9. Risks & mitigations

- **DB bookkeeping** (the reverse home-stratum + surrogate-normaliser folding) is the error-prone spot —
  the `N=1` bit-reduction to `reattachMTM` and the `β=0`/uniform reductions are the guards, plus the flux
  DB gate. Comparable risk to the original `reattachMTM` rewire (`reattach-rewire-handoff.md`).
- **GPU f32 leaking into a bit-exact claim** — statically blocked by `auditTierClaim`/`TaggedRun`; the
  ledger determinism harness is the backstop.
- **Batch memory blowup** — the capability probe + sub-batching bound it; the `0.8` headroom + per-bin
  grouping cap the footprint. Log the chosen `N` and sub-batch count for reproducibility.
- **Worktree-subagent stale base** — do BMTR's DB-critical kernel edits on the working branch directly,
  not in an `isolation:'worktree'` subagent (`reattach-rewire-handoff.md` gotcha).
- **WASM rebuild drift** — any `rust/src/` change needs `npm run build:wasm` before the parity tests
  (CLAUDE.md ⚠), or the batched WASM path scores against a stale binary.

---

## 10. Cross-references

- Engine being generalised: `doc/archive/reattach-rewire-handoff.md`, `ts/mcmc-runner.ts` `reattachMTM`.
- Surrogate proposal: `doc/archive/proposals/likelihood-guided-attachment.md`,
  `doc/findings/carried-attachment-determinism.md`, `ts/carried-clv.ts`.
- Firewall + external-proposal seam: `\secref{pluggableattach}` (`main.tex:3599`),
  `doc/tex/nn-kernel.tex`, `doc/plans/nn-kernel-kickoff.md`.
- GPU tier + batching convention: `doc/plans/webgpu-port.md` (§5 rescale, §6 bins, §11 deferred batch/vmap),
  `ts/webgpu/host.ts`, `ts/webgpu/dispatchers/{smide,felsenstein}.ts`.
- Ledger tiers: `ts/ledger/exec-mode.ts`, `ts/ledger/epoch.ts`, `doc/plans/wasm-everywhere.md`.
- Mode-2 dated wrapper: `ts/mcmc-runner.ts` `makeDatedWrapper`, `ts/timetree/topology.ts` `timeValidEdges`,
  `doc/archive/f3-timevalid-slide-mtm.md`.
- LaTeX amendment: `doc/proposals/batched-multitry-reattachment-latex-amendment.md`.
