# WebGPU port: shared-WGSL GPU acceleration tier (browser + Node + Rust)

Status: draft (2026-06-04).  Companion docs: `experimental-plan.md`,
`jax-port.md`, `rust-port.md`, `competitive-platform-roadmap.md`.

## 1. Hierarchy and role of this tier

Per the project-local tier hierarchy in `CLAUDE.md` §"Implementation
tier hierarchy" (which overrides the global "reference algorithm"
standard for this project), EvolMoves has four implementation tiers
with distinct roles:

| Tier | Role | Plan |
|---|---|---|
| **TypeScript** | **Definitive correctness reference.**  Line-for-line LaTeX mirror; every other tier validates against it. | (this repo, `ts/`) |
| **WebGPU (this plan)** | **Production GPU acceleration.**  Three hosts share one set of WGSL shader source files: browser (`navigator.gpu`), Node (`webgpu` npm wrapping Google's Dawn), and Rust (`wgpu` crate).  Paired with Rust+WASM (below) — together they cover all hardware/browser combinations. | this document |
| **Rust → WASM + native CPU** | **Production CPU acceleration + universal fallback.**  Same crate compiles to WASM (in-browser CPU fallback when WebGPU absent; faster TS-equivalent everywhere) and native CLI/server (when GPU unavailable).  Single-crate dual-target. | `rust-port.md` |
| **JAX** | **Research / extensibility port.**  Optional.  For users who need autograd, TPU access, or to extend the model from a Python notebook.  Not on the critical correctness path; not the definitive reference. | `jax-port.md` |

The four tiers are complementary by design.  TS is the arbiter when
tiers disagree.  WebGPU + Rust together are the **production
acceleration** path: WebGPU when a GPU is available, Rust+WASM
otherwise.  JAX is optional and parallel to the production path,
serving the research/TPU/notebook audience that the production path
doesn't naturally cover.

**Why a WebGPU tier rather than CUDA-through-JAX + WebGL-through-TS?**
Without a shared shader source the user would maintain two GPU code
paths: a server-side one (CUDA via JAX or Rust+wgpu) and a
browser-side one (WebGL/WebGPU).  Adopting WGSL via wgpu/Dawn lets
all three hosts (browser, Node, Rust) consume the **same shader
source files** verbatim.  The dispatchers are thin wrappers; the
heavy lifting lives in `kernels/wgsl/*.wgsl` and is reusable.

This pattern is borrowed from two reference projects:
- **subby** (`~/subby/subby/webgpu/`): WGSL Felsenstein pruning + sub-matrix
  computation; ~16 shaders; ~1500-line JS dispatcher.  Documented
  browser-and-Node usage in `~/subby/docs/api/webgpu.md`.
- **machineboss** (`~/machineboss/js/webgpu/`): WGSL forward/backward/Viterbi
  over weighted FSTs; demonstrates Hillis-Steele prefix scan in
  log-semiring (`shaders/prefix-scan.wgsl`), anti-diagonal 2D wavefront
  (`shaders/wavefront-forward.wgsl`), and cooperative-workgroup fused
  HMMER+transducer kernels (`shaders/fused-plan7-single.wgsl`).
  Documented browser/Node coverage in `~/machineboss/docs/webgpu.md`.

These two projects between them already exhibit every shader idiom
the EvolMoves kernel set needs.  This plan adapts those idioms; it
does **not** invent new GPU programming techniques.

## 2. What to port first (kernel priorities)

The four numerical inner loops are the same as in the Rust and JAX
plans (see `rust-port.md` §2 and `jax-port.md` §2), and the cross-
reference index in `CLAUDE.md` §"Dynamic Programming Shapes" describes
their JAX vectorisation.  Each kernel gets a recommended WGSL
pattern, anchored to a concrete subby or machineboss precedent.

### 2.1 Felsenstein pruning — drop-in adaptation of subby

TS reference: `ts/felsenstein.ts` (`ColumnLogProfile`, `ColumnLogProb`,
`logRootProfile`, `logHistoryRootPSWM`; built on
`computeFelsensteinMatrix` and `precomputeFelsensteinParams`).

Subby's `~/subby/subby/webgpu/shaders/upward_step.wgsl` (54 lines) is
the template.  One dispatch per branch in tree-postorder; `@workgroup_size(64)`;
each thread handles one MSA column.  The shader performs:
1. `parent[c, b] *= sum_j submatrix[b, j] * child[c, j]` (lines 32-38).
2. Rescale row to unit max, accumulate `log(max)` into `logNormU`
   (lines 41-53).

For EvolMoves this maps directly: `child` and `parent` correspond to
node Felsenstein vectors, `subMatrix` is `expm(Q·ℓ_branch)`, `A` is
the alphabet size (4 for DNA, 20 for protein, 61 for sense codons).
The shader uses linear-space arithmetic with per-row rescaling and a
log-space accumulator — exactly the convention the rust-port plan
adopts (`rust-port.md` §7.7 — "stack-allocated small alphabets") and
that the TS `computeFelsensteinMatrix` ports faithfully in its
log-space form.

Differences from subby that need adaptation:
- subby's parent-multiplied accumulator is rooted at a single tree;
  EvolMoves' tree changes per proposal.  The shader stays unchanged;
  the dispatch order changes per call.  See §3 below on how the host
  passes a per-proposal postorder.
- subby has no PSWM-at-root concept (`logRootProfile` /
  `logHistoryRootPSWM`); add a separate small shader that consumes
  the final Felsenstein vector and emits the equilibrium-weighted log
  column probability.  This is one workgroup per column,
  `@workgroup_size(64)`, dot-product over `A`.

Per-dispatch cost on subby (documented in `~/subby/docs/api/webgpu.md`):
fast for `R ≳ 8`, `C ≳ 500`, `A = 20`.  Below those, CPU is competitive
because of dispatch overhead.

### 2.2 SMIDE 2D Forward — two patterns, two precedents

TS reference: `ts/smide.ts` (`SmideForwardMatrix`).  Recurrence shape
matches `jax-port.md` §10: per cell, M and D depend on row `i-1`
(parallel across `j`); I has an affine within-row dependence
`I(i, j) = u_j ⊕ v_j ⊗ I(i, j-1)` (the JAX plan's associative-scan
target).  States `{S, M, I, D, E}`, alphabet up to 20 (protein) or 61
(codon).  **Odds-ratio emission convention**: see
`jax-port.md` §10 and `CLAUDE.md` §"Key Technical Detail" — match
cells store `e_M / (e_D · e_I)`, insert/delete cells have no internal
emission, the `logDelTotal + logInsTotal` boundary term is added
once at the end.

**Pattern A: anti-diagonal wavefront.**  Machineboss's
`~/machineboss/js/webgpu/shaders/wavefront-forward.wgsl` (125 lines) is
the template.  One dispatch per diagonal `d = i + j ∈ [0, L_x + L_y]`;
each thread computes one cell independently from its `(i-1, j-1)`,
`(i-1, j)`, `(i, j-1)` predecessors (lines 38-49 for thread mapping;
lines 60-99 for the three-predecessor LSE).  Uses
`@workgroup_size(1)` and `logaddexp` from `shaders/logmath.wgsl`.
Recurrence depth is `O(L_x + L_y)`, total work `O(L_x · L_y · S²)`
spread across `min(L_x, L_y)` threads per diagonal.

Trade-offs:
- (+) Direct port of an existing shader.  No shared memory, no
  `workgroupBarrier`; per-cell kernel is short.
- (+) Handles arbitrary state-graph topology (the I-recurrence is
  not exploited; M, I, D, E, and silent transitions are all treated
  uniformly via the propagate-silent-transitions step,
  `wavefront-forward.wgsl:102-119`).
- (–) Sub-optimal GPU utilisation: `@workgroup_size(1)` means one
  thread per workgroup, leaving most of the warp idle.
- (–) `O(L_x + L_y)` dispatches; each dispatch incurs ~50-200µs of
  overhead (see §8).  Acceptable when `L_x ≈ L_y ≈ 1000` (1 ms × 2000 =
  2 s vs ~5-30 s on CPU); marginal for `L < 64`.

**Pattern B: row-scan with intra-row Hillis-Steele scan for the I-recurrence.**
This is the JAX-style approach (`jax-port.md` §10, `lax.scan` over rows
wrapping `associative_scan` over columns).  Use a cooperative-workgroup
kernel modelled on
`~/machineboss/js/webgpu/shaders/fused-plan7-single.wgsl`.  Per row `i`:
1. Phase 1 (parallel across threads, one per `j`): compute M and D
   contributions from the cached row `i-1` (loads to shared memory,
   `workgroupBarrier`).
2. Phase 2 (Hillis-Steele scan in shared memory across `j`): solve
   the affine I-recurrence `I(i, j) = u_j ⊕ v_j ⊗ I(i, j-1)`.  This is
   `O(log L_y)` parallel depth; the same compose-pair binop as
   `jax-port.md`'s `log_affine_compose` (see §10 there).
3. Phase 3 (parallel): write back `F[i, j, *]` and move to row `i+1`.

Trade-offs:
- (+) Better GPU utilisation: one workgroup of `@workgroup_size(L_y_padded)`
  threads (capped at the device's `maxComputeInvocationsPerWorkgroup`,
  typically 256).  `O(L_x · log L_y · S²)` work; only `L_x` dispatches.
- (+) Smaller dispatch-overhead share; better for short sequences.
- (–) More code: needs a `workgroupBarrier`-laden cooperative kernel
  like `fused-plan7-single.wgsl` (~280 lines for that one).
- (–) `L_y_padded ≤ 256` is a hard limit; longer sequences need
  multi-workgroup partitioning or fall back to Pattern A.

**Recommendation.**  Start with Pattern A.  It mirrors machineboss
verbatim and is the lowest-risk port.  Pattern B is the optimised
path that buys ≈ 2-10× GPU utilisation; defer until profiling
justifies the engineering cost.  Both patterns can coexist with a
length-based dispatch heuristic (see §8).

### 2.3 Triad 1D Forward — Hillis-Steele prefix scan over 13×13 transfer matrices

TS reference: `ts/tkf.ts` (`TriadForwardMatrix`, built from the
`TriadHMM` constructor's 13-state log-form transition matrix).
Recurrence (`jax-port.md` §11): per step `t`, the cumulative forward
vector left-multiplies by a per-step transfer matrix in the log
semiring.  Composition is associative → `jax.lax.associative_scan`.

Machineboss's `~/machineboss/js/webgpu/shaders/prefix-scan.wgsl` (90 lines)
is the template.  Lines 38-90 are a generic Hillis-Steele scan in the
log-semiring matmul: `prefix[p] = M[0] @ M[1] @ ... @ M[p]`.  `S` is
an `override` (compile-time specialised); for the EvolMoves triad,
`S = 12` after `TriadElim` (Schur eliminates the ID null state; see
`jax-port.md` §6 and the LaTeX `\eliminatestates` macro) and the
shader specialises once.  Number of passes: `⌈log₂(L)⌉`, with
double-buffered storage between `input_mats` and `output_mats`
(machineboss's `forward-1d.mjs` lines 102-130 shows the host-side
flip-flop).

The reduce op (machineboss `prefix-scan.wgsl:27-36`) is a generic
log-add-exp; for Viterbi-style backtraces this would be `max` (the
`USE_MAX` override).  EvolMoves needs only logsumexp.

What needs porting beyond the shader:
- The host side has to build the per-step transfer matrices.  In TS
  this is `TriadHMM`'s log-form `t_log` masked by the per-step
  emission for the mid-alphabet symbol `out[t] ∈ {M, I, D}`.  See
  machineboss's `shaders/transfer-build.wgsl` for the equivalent
  pre-scan-build pass.  In WGSL this is a per-step shader that reads
  the input symbol and a base `12×12` matrix and emits a masked
  `12×12` matrix; one dispatch over `T` workgroups, `@workgroup_size(1)`
  (or `(144)` for cooperative).
- Padding to geometric bins (`8, 16, 32, ...`) so that the number of
  compiled kernel variants stays small.  See §6.

Parallel depth: `O(log T)` GPU passes, vs `O(T)` CPU.  Wins at
`T ≳ 16`; marginal below.

### 2.4 Triad gap-block 2D Forward — variant of SMIDE 2D, smaller K, dummy alphabet

TS reference: `ts/tkf.ts` (`TriadGapBlockMatrix`, built from
`buildTriadGapHMM`).  Recurrence: same 2D shape as SMIDE Forward
over a smaller (`K ∈ {9, 11}`) state set with a dummy alphabet (no
PSWM emissions); see `jax-port.md` §12.  No M-type emitter — MM is
always anchored, so the diagonal `(d-1, s-1)` lookup is absent and
the within-row scan is purely affine in `s` (`jax-port.md`
§12: "the within-row scan is purely affine in `s` (linear-time via
`jax.lax.associative_scan`)").

Same Pattern A / Pattern B choice as SMIDE 2D (§2.2).  Differences
from SMIDE:
- Smaller `K` (max 11 vs 5 for SMIDE — wait, SMIDE is 5 and the gap
  block is up to 11, so the inner `K²` loop is heavier per cell).
- No alphabet × profile lookups.  Each cell's transition `log_t` is
  precomputed once for the entire `(d_max, s_max)` block (no per-cell
  emission masking).  Simpler shader.
- Per-bucket reuse pattern is the most important optimisation: for
  one `logSampledMidpointAlignProb` call, fill the matrix once per
  `(X, Y)` bucket sized to the largest `(d, s)` in that bucket, then
  do O(1) lookups for the actual block sizes.  See `jax-port.md` §12
  "per-bucket reuse" — the same applies here.

Recommendation: same as SMIDE.  Start with Pattern A, migrate
selectively to Pattern B if profile shows justified speedups.

## 3. Host dispatchers — three hosts, one WGSL source

The WGSL shader source files live in a single directory and are
consumed by three host dispatchers without forking:

```
webgpu/
  kernels/
    wgsl/
      logmath.wgsl                   # shared logaddexp + NEG_INF (see machineboss precedent)
      felsenstein_upward.wgsl        # §2.1
      felsenstein_root_pswm.wgsl     # §2.1
      smide_forward_wavefront.wgsl   # §2.2 Pattern A
      smide_forward_rowscan.wgsl     # §2.2 Pattern B (deferred)
      triad_prefix_scan.wgsl         # §2.3
      triad_transfer_build.wgsl      # §2.3 (build per-step matrices)
      gapblock_forward_wavefront.wgsl  # §2.4 Pattern A
      gapblock_forward_rowscan.wgsl    # §2.4 Pattern B (deferred)
  ts/
    dispatcher_browser.ts            # navigator.gpu, browser entry
    dispatcher_node.ts               # webgpu npm wrapping Dawn
  rs/
    dispatcher.rs                    # wgpu crate; shares core/ with the rust-port
```

The dispatchers each:
1. Resolve `device` from the appropriate host (`navigator.gpu` in
   browser; `webgpu` npm in Node; `wgpu::Instance` in Rust).
2. Load each WGSL file as a string (`fetch` in browser, `fs.readFile`
   in Node, `include_str!` in Rust).
3. Create one `ComputePipeline` per shader, keyed on the compile-time
   `override` constants (state count, length bin, alphabet size — see
   §6 on tiling).
4. Allocate persistent buffers for the per-likelihood DP state;
   reuse across calls.
5. Encode + submit + read back the result.

Subby's `~/subby/subby/webgpu/phylo_gpu.js` is the template for steps
1-5; it's a 1500-line JS class that handles pipeline caching, buffer
reuse, and shader loading.  Adapt the same pattern in TypeScript with
proper types.

For browser/Node parity: `webgpu` npm wraps Google's Dawn and exposes
the same `GPUDevice` interface as `navigator.gpu`.  Both subby (per
its `package.json`) and machineboss (per `docs/webgpu.md:293-296`)
demonstrate this two-host pattern working today.

For Rust: `wgpu` consumes the same WGSL source via `include_str!` and
`Device::create_shader_module`.  Cross-validates against the WASM CPU
path in the same Cargo crate (`rust-port.md` §4 defines the workspace).

### Shader source as fixture

The WGSL files are the single source of truth.  Test fixtures and
oracle harnesses (see §4) check that all three dispatchers, fed
identical inputs, produce bit-identical f32 outputs.  Any difference
is a bug in one of the dispatchers (a buffer-layout error, a
parameter-marshalling bug, etc.) — not in the shader.

## 4. Cross-implementation validation

Three-way diff at every kernel:

| Pair | Tolerance | Reason |
|---|---|---|
| TS reference (f64) ↔ Rust+WASM (f64) | `atol = 1e-12` | Both f64; only LSE-ordering ULPs differ. |
| TS reference (f64) ↔ JAX (f64) | `atol = 1e-12` | (See `jax-port.md` §19.) |
| TS reference (f64) ↔ WGSL (f32 + log-rescale) | `atol ≈ 1e-3` (kernel-dependent) | f32 has ~7-decimal precision; LSE accumulation over long sequences drifts further.  Machineboss documents `~0.5` for very long Plan7 sequences (`~/machineboss/docs/webgpu.md:309`); EvolMoves' kernels are shorter-tailed but the same precision floor applies. |
| Rust+WASM (f64) ↔ Rust+wgpu (f32) | `atol ≈ 1e-3` | Same shader source; the wgpu dispatcher's f32 path drifts from the WASM f64 path by precision, not by logic. |

Fixture format mirrors `rust-port.md` §5: per-kernel JSON files
under `experiments/oracle/<kernel>_<case>.json`, generated once from
the TS reference and regression-checked nightly.  The Rust runner
pattern from `~/machineboss/t/rust/check_tkf92_triad.py` (`cargo
build --example <name>` + parse stdout + diff at `atol=1e-12`) is the
model; for WGSL we use Playwright + `@webgpu/types` for the browser
path and `node --experimental-webgpu` (with the `webgpu` npm package)
for the Node path.  See `~/machineboss/docs/webgpu.md:272-283` for the
Node + Playwright recipe machineboss uses.

Per-kernel test cases:
- Felsenstein: pick the 4 fixtures in `experiments/oracle/`
  (`tree_AB_unary_id`, `tree_AB_binary_jc`, `tree_AB_dna_jc`,
  `tree_ABC_binary_jc`) and assert `|logZ_wgsl − logZ_ts| < 1e-3`.
- SMIDE Forward: same fixture set plus random-history fixtures from
  the simulator (Tier 1.1 in `experimental-plan.md`).
- Triad 1D Forward: random `out ∈ {M, I, D}^T` sequences of length
  `T ∈ {8, 16, 32, 64, 128, 256, 512, 1024}`; check Pattern A vs
  Pattern B vs TS at each length.
- Triad gap-block: random `(d, s)` requests for each anchor set;
  check K=9 (numerator) and K=11 (denominator) separately.

For the long-tail edge cases (extreme branch lengths where TKF92 γ
underflows to f32 0 but holds in f64), the WGSL path defers to the
CPU path via the dispatch heuristic in §8 — there's no point trying
to maintain f32 fidelity below the floor where it's mathematically
unrepresentable.

## 5. Precision tiering and rescaling

WGSL f32 has ~7 decimal digits of precision.  EvolMoves' DPs
accumulate many log-sum-exp terms over long sequences; without
rescaling, the f32 path will silently underflow on extreme cases.

Two rescaling patterns, both proven in production:

**Pattern 1: per-row max rescaling (subby's Felsenstein).**
Each row of the parent vector is divided by its max, with the log of
the max accumulated into a separate `logNormU` buffer.  Cited:
`~/subby/subby/webgpu/shaders/upward_step.wgsl:41-53`.  Reads as:

```wgsl
var max_val: f32 = likelihood[parent_base];
for (var b = 1u; b < A; b = b + 1u) {
    max_val = max(max_val, likelihood[parent_base + b]);
}
max_val = max(max_val, 1e-30);
for (var b = 0u; b < A; b = b + 1u) {
    likelihood[parent_base + b] /= max_val;
}
let child_ln = logNormU[child * params.C + c];
logNormU[parent * params.C + c] += child_ln + log(max_val);
```

This pattern applies directly to EvolMoves' Felsenstein kernel
(§2.1).  Subby's Rust CPU path uses the identical pattern (cited in
`rust-port.md` §7 as a precedent); the WGSL and Rust-CPU paths
produce bit-identical f32 outputs.

**Pattern 2: NEG_INF guards in logaddexp (machineboss's Forward).**
The 1D and 2D forward DPs accumulate in log-space directly, using
`logaddexp` (`~/machineboss/js/webgpu/shaders/logmath.wgsl:7-12`):

```wgsl
fn logaddexp(a: f32, b: f32) -> f32 {
  if (a <= NEG_INF) { return b; }
  if (b <= NEG_INF) { return a; }
  let m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}
```

This pattern applies to SMIDE 2D Forward (§2.2), Triad 1D Forward
(§2.3), and Triad gap-block 2D Forward (§2.4).  The `NEG_INF`
constant (`-3.402823466e+38f`, the negation of `f32::MAX`) is used as
a saturating sentinel — multiplications and additions against
NEG_INF remain NEG_INF, avoiding the NaN-from-`exp(-inf)` trap.

### When f32 is **not** acceptable

The WGSL path's `~1e-3` tolerance against f64 oracle is acceptable
for **proposal-density evaluations** (the proposal Q distribution is
not normalised by integration; small relative errors in `logQ` are
absorbed into M-H rejection rates without bias).

It is **not** acceptable for **direct M-H acceptance ratios** when
the chain is sensitive to fine-grained detailed balance.  See
`CLAUDE.md` §"Open issues surfaced by the new tests" and the MCMC
diagnostic protocol — chain DB at low-π states is sensitive to
1e-4-scale errors compounding over thousands of proposals.

**Mitigation.**  Hot loops calling WGSL kernels (a) round-trip f64
→ f32 carefully at the host/device boundary, accepting the precision
loss for the kernel itself but storing every external state in f64;
or (b) use the CPU path (Rust+WASM f64 or TS f64) for the small set
of acceptance-ratio sites where DB sensitivity matters.

This is a real design tension.  Honest framing: WebGPU acceleration
is a clear win for the hot inner kernels at protein-scale sequence
lengths, but the M-H runner itself must stay on the CPU.  Don't move
acceptance-ratio computation to f32 GPU.

## 6. Workgroup sizing and tiling

WGSL exposes workgroup size as a compile-time `override`.  Each
shader gets specialised per-binning-decision combination, so the
number of compiled pipelines is `O(log L_max)` per axis (mirroring
the JAX recompilation cost in `jax-port.md` §8).

| Kernel | Workgroup pattern | Cited precedent |
|---|---|---|
| Felsenstein upward step (§2.1) | `@workgroup_size(64)`, one thread per MSA column.  Dispatch `ceil(C / 64)` workgroups. | `~/subby/subby/webgpu/shaders/upward_step.wgsl:17` |
| Felsenstein root PSWM (§2.1) | `@workgroup_size(64)`, one thread per column.  Dispatch once per likelihood. | (analogous; small custom shader) |
| SMIDE Pattern A wavefront (§2.2) | `@workgroup_size(1)`, one thread per cell per diagonal.  Sub-optimal but simple. | `~/machineboss/js/webgpu/shaders/wavefront-forward.wgsl:37` |
| SMIDE Pattern B rowscan (§2.2) | `@workgroup_size(K_PADDED)` (default 256), one workgroup per row.  Cooperative shared-memory scan. | `~/machineboss/js/webgpu/shaders/fused-plan7-single.wgsl:73` |
| Triad 1D prefix scan (§2.3) | `@workgroup_size(1)`, `⌈log₂(T)⌉` passes, `T` workgroups per pass.  Specialise on `S = 12`. | `~/machineboss/js/webgpu/shaders/prefix-scan.wgsl:38` |
| Triad transfer-build (§2.3) | `@workgroup_size(64)` if cooperative, else `(1)`; one thread per step. | `~/machineboss/js/webgpu/shaders/transfer-build.wgsl` |
| Gap-block Pattern A (§2.4) | Same as SMIDE Pattern A but `K_PADDED ∈ {9, 11}`. | (analogous) |
| Gap-block Pattern B (§2.4) | Same as SMIDE Pattern B but `K_PADDED ∈ {9, 11}`. | (analogous) |

Binning:
- Sequence lengths `L_x, L_y, T` → next power of 2 in `{8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}`.
- MSA column count `C` → same series.
- Triad gap-block `(d_max, s_max)` → smaller series `{4, 8, 16, 32}` (most blocks are small).

Mask-only-where-needed convention from `jax-port.md` §8: pad to bins,
read out at the actual `(L_x, L_y)` index, and emissions outside the
real region are set to `-inf` so they cannot contaminate the answer.

## 7. Browser vs native — single shader source, three hosts

Same WGSL source files compile under all three host runtimes:

| Host | Runtime | Source loading | WGSL feature support |
|---|---|---|---|
| Browser | `navigator.gpu` (Chrome stable since 2023; Edge same; Firefox behind flag; Safari partial since 17.4 per `~/machineboss/docs/webgpu.md:286-294`) | `fetch('shader.wgsl')` | Full (the spec's tracking target) |
| Node | `webgpu` npm package (wraps Dawn). | `fs.readFile('shader.wgsl')` | Full (Dawn tracks the spec) |
| Rust native | `wgpu` crate. | `include_str!("shader.wgsl")` (compile-time) | Full (wgpu emits SPIR-V/Metal/HLSL under the hood; WGSL frontend is the same) |

No shader forks.  Subby and machineboss have both maintained this
invariant in production: their WGSL files compile in browser and in
Node without modification.  EvolMoves' WebGPU plan adopts the same
discipline.

### Browser fallback policy

The browser entry point must feature-detect `navigator.gpu` and fall
through to the Rust+WASM CPU path when absent.  Subby's
`~/subby/subby/webgpu/index.js` is the template:

```js
if (typeof navigator !== 'undefined' && navigator.gpu) {
  return { engine: new PhyloGPU(...), backend: 'webgpu' };
}
// Fall through to WASM CPU
return { engine: new PhyloWASM(...), backend: 'wasm' };
```

Subby maintains the same async API across both backends, so callers
don't need to branch.  EvolMoves' browser API should follow the same
pattern; the dispatcher exposes a uniform `forward()` / `triad()` /
`felsenstein()` / `gapblock()` interface and the backend selection is
invisible above that line.

### Browser-vs-Node test parity

Both subby and machineboss run their test suites against both hosts
in CI: Playwright + Chromium for the browser path, `node
--experimental-webgpu` for the Node path.  EvolMoves' WebGPU CI must
do the same; see §4 fixture validation.

## 8. Performance expectations (with uncertainty bars)

Based on subby's and machineboss's reported speedups, plus
first-principles reasoning from the kernel shapes:

| Kernel | M-series integrated | Discrete NVIDIA | Notes |
|---|---|---|---|
| Felsenstein pruning (§2.1) | 10-50× | 20-100× | Cited from subby; embarrassingly parallel over MSA columns × tree depth. |
| SMIDE 2D Forward, Pattern A (§2.2) | 5-15× | 10-30× | Wavefront has `O(L_x + L_y)` dispatches; overhead is significant at small L. |
| SMIDE 2D Forward, Pattern B (§2.2) | 10-30× | 20-80× | Cooperative kernel reduces dispatch count to `L_x`; better at small L. |
| Triad 1D Forward (§2.3) | 3-10× | 5-20× | Hillis-Steele has only `⌈log₂(T)⌉` passes; very efficient. |
| Triad gap-block 2D Forward (§2.4) | depends on `(d, s)` | depends on `(d, s)` | Most calls have `d ≲ 16`, `s ≲ 16` — small enough that CPU is often competitive. |

### End-to-end MCMC: Amdahl's gate

The kernels above account for ~25% of MCMC wall-clock at the
4-leaf small-tree profile (per `rust-port.md` §3 and the same CPU
profile in `jax-port.md` §3).  Tree-traversal overhead is ~40%; the
balance is allocator churn, history bookkeeping, and small-array
ops.

**Implication.**  With the four kernels at infinite acceleration,
end-to-end MCMC speedup is bounded by ~2× at the small-tree profile.
At protein-scale lengths (`L ≳ 300`, `M ≳ 500`, `|T| ≲ 30`), the
numerical kernels dominate and the speedup ceiling lifts to 5-20×.

Both the Rust port and the JAX port have the same Amdahl ceiling at
small-tree workloads, so the choice between them at that scale is
driven by integration cost, not by raw kernel performance.

A deferred follow-up — keeping MCMC state resident on the GPU
between iterations, with a small number of host-side operations for
tree-topology changes — would lift this ceiling further.  Out of
scope for the initial port (§11 deferred work).

### Small-input crossover

For small inputs, CPU is often faster than GPU due to per-dispatch
overhead (~50-200µs in browser, ~10-50µs in Node, ~5-20µs in Rust).
Empirically:
- `L_x, L_y < ~64`: CPU faster.
- `T < ~16` (triad path length): CPU faster.
- `C < ~500` (MSA columns at Felsenstein): CPU competitive.
- `d_max + s_max < ~16` (gap block): CPU faster.

The dispatcher must implement a workload-size heuristic to choose
between CPU and GPU paths.  Subby's documented stance: "fast for
`R ≳ 8, C ≳ 500, A = 20`; below those, CPU is competitive"
(`~/subby/docs/api/webgpu.md` — paraphrasing the per-kernel guidance).
Calibrate per-machine via the §10 benchmark harness; tune thresholds.

## 9. Risks

### 9.1 f32 precision drift in long-sequence MCMC

DB-sensitive M-H acceptance can be biased by 1e-4-scale errors
compounding over thousands of proposals.  EvolMoves has historical
experience with this (NaN-in-logHR auto-rejects, σ-invariance
investigations; see `MEMORY.md` for the documented history).

**Mitigation.**
- f64 CPU oracle stays in scope for every kernel; nightly statistical
  regression tests on representative fixtures.
- Workload-size heuristic (§8) routes small-input M-H computations
  through CPU; only the inner DPs go to GPU.
- For chains running long enough that f32 drift accumulates
  observably, mandate the CPU path for the M-H acceptance step
  itself; only the proposal-density and target-density evaluations
  use the GPU.

### 9.2 Per-dispatch overhead

WebGPU dispatches incur ~50-200µs in browser, ~10-50µs in Node, ~5-20µs
in Rust.  An MCMC move with many short kernel calls — especially
Triad 1D Forward at short path lengths and gap-block at small `(d, s)` —
may be slower on GPU than CPU.

**Mitigation.**
- Workload-size heuristic (§8).
- Kernel fusion across multiple stages of a move (e.g. a single
  fused dispatch for Triad transfer-build + prefix-scan + extract).
- Persistent buffers reused across MCMC iterations.

### 9.3 WebGPU spec is still officially "Working Draft"

WebGPU shipped in Chrome stable in 2023 but the spec is "Working
Draft" status.  WGSL syntax has moved across wgpu major versions
(notably the move from `[[block]]` annotations to `var<storage>`).

**Mitigation.**
- Pin to a known-good wgpu crate version in `Cargo.toml`.
- Track Dawn release channel for Node.
- Browser-side, accept that WGSL syntax may shift; keep shaders
  simple and avoid bleeding-edge features.

### 9.4 Safari WebGPU support is partial

Per `~/machineboss/docs/webgpu.md:292`, Safari has had partial WebGPU
since 17.4.  Many Safari-using researchers will land on the WASM
fallback.

**Mitigation.**
- The Rust+WASM CPU path must remain a first-class deployment
  target.  See `rust-port.md` for the WASM crate plan.
- No browser-WGSL feature should be required for correctness; the
  WGSL kernels are accelerators on top of a fully functional WASM
  CPU implementation.

### 9.5 wgpu / Dawn version skew across hosts

Even though all three hosts consume the same WGSL source, the WGSL
frontends in browser (Chromium's Tint), Dawn-via-node, and Rust's
wgpu may track the spec at different paces.

**Mitigation.**
- Three-way validation (§4) catches any divergence at CI time.
- When a shader compiles in one host but not another, treat as a
  spec-version mismatch and pin all three to a common baseline.
- Document the supported version ranges in the dispatcher README.

### 9.6 Dispatch-overhead at small scales obscuring GPU win

Without the workload-size heuristic, a naive port may show worse
performance than the CPU baseline at small-tree fixtures, leading to
incorrect "WebGPU is slower" conclusions.

**Mitigation.**
- Build the dispatch heuristic from day 1 (§8).
- Benchmark across the geometric series of input sizes at
  initialisation (§10) and persist the chosen thresholds.
- Document the crossover sizes in the README so users don't
  benchmark with mis-tuned defaults.

## 10. Suggested order of execution

Mirror the Rust plan's ordering (`rust-port.md` §13), specialised to
WebGPU:

1. **Math + shared utilities.**  Write `logmath.wgsl` (logaddexp,
   NEG_INF constants); cross-check against
   `~/machineboss/js/webgpu/shaders/logmath.wgsl`.  Build a
   minimal three-host dispatcher harness (browser stub + Node stub +
   Rust stub) that compiles and runs an identity kernel.  Validate
   three-way bit-identical f32 outputs.
2. **Felsenstein pruning.**  Adapt subby's `upward_step.wgsl` and
   add a `root_pswm.wgsl` for the equilibrium-weighted root profile.
   Validate against TS reference on the 4 oracle fixtures
   (`tree_AB_*`, `tree_ABC_*`).  This is the easiest kernel — one
   shader, embarrassingly parallel, well-documented precedent.
3. **Triad 1D Forward (prefix scan).**  Adapt machineboss's
   `prefix-scan.wgsl` + `transfer-build.wgsl`.  Specialise on
   `S = 12` (post-TriadElim).  Validate against TS reference on
   random `out ∈ {M, I, D}^T` sequences of varied length.
4. **SMIDE 2D Forward — Pattern B (cooperative row-scan).**  Adapt
   machineboss's `fused-plan7-single.wgsl` cooperative kernel idiom
   with Hillis-Steele scan for the affine I-recurrence.  Specialise
   on `S = 5` (SMIDE states).  Validate against TS reference at all
   four oracle fixture sizes.  **Note:** Pattern A wavefront kernels
   were prototyped and then replaced with Pattern B (rowscan) after
   benchmarks showed Pattern B is consistently faster on
   `max(Lx, Ly) ≥ 64`.  See §2.2 + the deleted Pattern A shaders in
   git history.
5. **Triad gap-block 2D Forward — Pattern B.**  Adapt the SMIDE
   Pattern B shader to the dummy-alphabet + smaller-K setting.
   Validate at K=9 (numerator anchor set) and K=11 (denominator).
6. **Host integration.**  Wire the WGSL shaders into the three host
   dispatchers.  TS in browser via `navigator.gpu`; TS in Node via
   `webgpu` npm; Rust via wgpu.  As of 2026-06-05, only the **SMIDE
   TS Node** dispatcher is production-wired
   (`ts/webgpu/dispatchers/smide.ts`).  Felsenstein / gap-block /
   prefix-scan TS dispatchers and browser dispatchers for all four
   remain — tracked as follow-up items in the project task list.
7. **Async-aware end-to-end stack (Phase 4 — completed 2026-06-05).**
   Build `runMCMCAsync` (`ts/mcmc-runner-async.ts`) and
   `runReplicaMCMCAsync` (`ts/replica-mcmc-async.ts`) so the per-iter
   GPU dispatches can land.  Migrate CLI (`ts/cli/evolmoves.ts`) and
   SBC harness (`ts/experiments/sbc.ts`) to `await` the async runners.
   All seven MCMC move types (AS/PGA/PG/NNI/NNIAlign/TS/BS), prior
   terms, snapshot/resume (bit-identical for AS-only), length +
   wall-clock caps, full MCMCTrace, per-iter callbacks,
   envelope-coords proposer, and replica-MC³ are at feature parity
   with the sync runners.
8. **Three-way equivalence test infrastructure.**  Per §4: nightly
   regression tests cross-validating TS reference (f64) vs Rust+WASM
   (f64) vs WGSL (f32 across all three hosts).  CI matrix runs
   Playwright (browser), `node --experimental-webgpu` (Node), and
   `cargo test` (Rust) on a Linux + macOS + Windows matrix.
9. **CPU/GPU dispatch heuristic.**  Per §8: at dispatcher
   initialisation, run microbenchmarks on the local device to
   determine the crossover sizes; persist thresholds.  Currently
   hard-coded at `max(Lx, Ly) ≥ 64` for SMIDE; per-device tuning is
   a future optimisation.

## 11. Decision points, deferred work, and open questions

Same shape as `rust-port.md` §13/§17 and `jax-port.md` §18.

### Decision points (for the user)

1. **Pattern A vs Pattern B for the 2D DPs.**  Recommend Pattern A
   first.  Migrate to Pattern B only after profiling shows justified
   speedups, and only for the kernels where it matters (SMIDE Forward
   at long protein sequences).  **User decides whether to fund the
   Pattern B engineering effort once Pattern A data is in.**
2. **Adaptive-PT integration with GPU dispatch.**  Replica-exchange
   MCMC (`ts/replica-mcmc.ts`) runs multiple chains.  Putting all of
   them on one GPU is contention-prone; putting each on its own
   device (one chain per GPU) requires multi-GPU coordination.
   Recommendation: keep replica-PT on CPU for the initial port;
   investigate `device.queue` multiplexing as a follow-up.  **User
   decides whether multi-GPU is in or out of scope.**
3. **f32 vs f64 GPU path.**  WebGPU 2.0 may support f64 in some
   implementations.  Recommendation: stay on f32 for portability;
   re-evaluate if f64 becomes broadly available (and if EvolMoves's
   bias-sensitivity floor warrants it).  **User decides whether
   future f64-GPU paths should be planned.**
4. **Browser-deployed MCMC chain.**  With the Rust+WASM CPU path
   plus the WGSL GPU path both shipped, EvolMoves could run a small
   chain entirely client-side at `evolmoves.org`.  Recommended in
   `competitive-platform-roadmap.md` §6.1 as a distinguishing
   feature.  **User confirms whether browser-MCMC is a target use
   case for the initial WebGPU release.**

### Deferred work (after initial port lands)

- **Felsenstein-on-GPU with tree-batch.**  Process multiple proposed
  histories in parallel on the same dispatch.  Useful for SBC
  pipelines and posterior-predictive sweeps; defer until single-tree
  case is solid.
- **Multi-buffering for overlapped dispatch + readback.**  Three-stage
  pipeline of (build emissions) + (run scan) + (extract result) so
  that the GPU is never idle.  Performance tuning, defer.
- **Persistent MCMC state on GPU.**  Currently every iteration round-
  trips f64 history through the host.  Keeping history resident on
  the GPU between iterations would lift the Amdahl ceiling (§8) but
  requires architectural changes to the MCMC runner.  Out of scope
  for the initial port.
- **Codon alphabet (`A = 61`) Felsenstein.**  Subby's kernel
  generalises trivially to `A = 61`; the only concern is shared-
  memory footprint per workgroup (`A · A · f32 = 14.8 KiB`, well
  under the typical 32 KiB limit).  Defer until codon models land
  in the TS reference (Phase F2.3 of
  `competitive-platform-roadmap.md`).
- **PSWM-input Felsenstein.**  Subby and machineboss both support
  PSWM inputs alongside categorical residues.  Useful for
  uncertainty-weighted leaf observations.  Defer until PSWM inputs
  are exposed in the TS reference API.
- **Batch / vmap dispatch for multi-chain.**  When running replica-
  PT or independent chains, batch multiple `History` objects through
  the same kernel invocation.  Requires uniform `(L_x, L_y, M)` per
  batch — the bin-padding convention from §6 supplies this naturally.
  Deferred follow-up.

### Open questions

- **Triad gap-block kernel: worth porting at all?**  The TS profile
  shows gap-block calls are small (`d, s ≲ 16` for most blocks).
  Per §8, CPU may dominate at this size.  If profiling shows gap-block
  is `< 5%` of wall-clock, defer or skip the GPU port for it.
- **How should the Rust dispatcher share code with the WASM CPU
  path?**  Both live in the same Cargo crate per `rust-port.md` §4.
  The wgpu dispatcher is feature-gated (`feature = "wgpu"`); the
  WASM build excludes it.  Audit whether the same DP-orchestration
  code can drive both backends (CPU loop vs GPU dispatch) without
  forking.
- **Subby is not yet under EvolMoves' control.**  We borrow its WGSL
  shaders by example.  If subby's API drifts away from the patterns
  we adopt here, we may need to vendor-copy the relevant shaders
  rather than depend on subby as a library.  Same for machineboss.
  Recommended: vendor-copy from day 1, attribute in shader headers,
  track upstream for bug fixes.

## 11.bis. Phase 4 architecture (added 2026-06-05)

The Phase 4 async runner stack is the integration layer that makes
WGSL dispatches reachable from production MCMC.  Architecture:

```
                  +----------------------------------+
                  |  ts/cli/evolmoves.ts (await)     |
                  |  ts/experiments/sbc.ts (await)   |
                  +-----------------+----------------+
                                    |
                  +-----------------v----------------+
                  |  runMCMCAsync                    |
                  |  runReplicaMCMCAsync             |
                  |  (ts/mcmc-runner-async.ts,       |
                  |   ts/replica-mcmc-async.ts)      |
                  +-----------------+----------------+
                                    |
              +---------------------+---------------------+
              |                                           |
+-------------v---------+              +------------------v-------+
| Move kernels (async)  |              | Target distribution      |
| AlignSubtreeAsync     |              | makeTKFLogLikelihood     |
| PruneGraftAlignAsync  |              | (sync today; async fn    |
|  + sync TS/BS/PG/NNI  |              |  available for #160 swap)|
+-----------+-----------+              +------------------+-------+
            |                                             |
+-----------v--------------------------+   +--------------v---------+
| WASM shims with async wrappers       |   | Felsenstein WASM /     |
| ts/wasm/smide-wasm.ts                |   | gap-block WASM         |
|   makeSmideForwardAsync ─┐           |   | (felsenstein-wasm.ts,  |
| (WGSL > WASM > TS)        \          |   |  triad-gap-wasm.ts)    |
+----------------------------\---------+   +------------------------+
                              \
                               v
                  +----------------------------------+
                  | ts/webgpu/dispatchers/smide.ts   |
                  | (production-wired)               |
                  | + Felsenstein / gap-block /      |
                  |   prefix-scan dispatchers (#160) |
                  +----------------------------------+
```

Key invariants:
- Async runner returns AsyncMCMCResult — semantically equivalent to
  sync MCMCResult on the trace fields each consumer needs.
- WGSL dispatch is gated on workload-size heuristic AND
  `EVOLMOVES_DISABLE_WGSL` env var.  Falls through to WASM/TS cleanly.
- M-H accept on f64 CPU; only the Forward DP read at the final cell
  comes from WGSL (f32-converted-to-f64).
- Snapshot/resume in async runner uses the same cigartree+rngCallCount
  pattern as sync; bit-identical for AS-only chains.

## 12. Cross-references

- `rust-port.md` — Rust + WASM CPU path that is the WebGPU
  fallback.  Shares Cargo workspace, fixture format, oracle
  infrastructure.
- `jax-port.md` — JAX primary reference.  Provides the kernel
  recurrence specifications and the JAX-style associative-scan
  pattern that Pattern B WGSL kernels adapt.
- `experimental-plan.md` — Tier 1 correctness experiments,
  oracle harness, simulator-based fixture generation.  WGSL
  validation reuses the same fixtures.
- `competitive-platform-roadmap.md` — F5.1 (the WebGPU/JAX/Rust
  port suite) and F6.1 (web-app deployment) place this plan in the
  broader project trajectory.
- `CLAUDE.md` — Project conventions; "Dynamic Programming Shapes"
  table cross-references TS files to per-kernel vectorisation notes.

## 13. Reference precedents (citation table)

| Pattern | EvolMoves use | Reference file | Reference lines |
|---|---|---|---|
| Felsenstein upward step | §2.1 | `~/subby/subby/webgpu/shaders/upward_step.wgsl` | 1-54 |
| Per-row max rescaling | §5 Pattern 1 | `~/subby/subby/webgpu/shaders/upward_step.wgsl` | 41-53 |
| Anti-diagonal 2D wavefront | §2.2 Pattern A, §2.4 Pattern A | `~/machineboss/js/webgpu/shaders/wavefront-forward.wgsl` | 1-125 |
| Hillis-Steele prefix scan | §2.3 | `~/machineboss/js/webgpu/shaders/prefix-scan.wgsl` | 1-90 |
| `logaddexp` + NEG_INF idiom | §5 Pattern 2 | `~/machineboss/js/webgpu/shaders/logmath.wgsl` | 1-18 |
| Per-step transfer-matrix build | §2.3 | `~/machineboss/js/webgpu/shaders/transfer-build.wgsl` | (entire) |
| Cooperative workgroup w/ barriers | §2.2 Pattern B, §2.4 Pattern B | `~/machineboss/js/webgpu/shaders/fused-plan7-single.wgsl` | 1-280 |
| `navigator.gpu` browser entry | §3, §7 | `~/subby/subby/webgpu/phylo_gpu.js` | 17-80 |
| WebGPU-or-WASM feature detect | §7 | `~/subby/subby/webgpu/index.js` | 29-75 |
| `device.createComputePipeline` + bind groups | §3 | `~/subby/subby/webgpu/phylo_gpu.js` | 74-100, 200-280 |
| Three-way GPU/CPU agreement test | §4 | `~/machineboss/docs/webgpu.md` | 250-256, 272-283 |
| Node `--experimental-webgpu` recipe | §4 | `~/machineboss/docs/webgpu.md` | 272-283 |
| Browser/Node coverage table | §7 | `~/machineboss/docs/webgpu.md` | 286-296 |
| f32 long-sequence drift documented | §5 | `~/machineboss/docs/webgpu.md` | 309 |

---

End of plan.
