# JAX port: research / extensibility implementation, GPU-accelerated DP kernels

Status: draft (revised 2026-06-04).  Companion docs:
`experimental-plan.md`, `rust-port.md`, `webgpu-port.md`,
`roadmap.md`.

## 1. Tier in the EvolMoves implementation hierarchy

**The project-local tier hierarchy in `CLAUDE.md` overrides the
global "reference algorithm" standard.**  Under the global standard,
JAX would be the primary reference.  For EvolMoves specifically,
JAX is **not** the primary reference — TypeScript is.  The rationale
is in `CLAUDE.md` §"Implementation tier hierarchy"; the headline:
EvolMoves's MCMC kernel doesn't need autodiff, and Rust+`wgpu` now
lets a single WGSL shader source run from TS-in-browser,
TS-in-Node, and Rust natively (collapsing the GPU-portability
advantage that previously justified JAX-as-primary).

EvolMoves's four-tier hierarchy:

| Tier | Role | Status |
|---|---|---|
| **TypeScript** | Definitive correctness reference (LaTeX-spec-faithful).  Arbiter when tiers disagree. | Production-active |
| **WebGPU/WGSL + Rust+WASM** | Production acceleration, paired.  Cover all hardware/browser combinations. | Planning + first kernels |
| **JAX (this plan)** | Research / extensibility port.  Optional; not on the critical correctness path. | Planning |
| Native-Rust CLI | Deferred until a deployment niche demands it. | Deferred |

### When is the JAX port worth doing?

1. **TPU-only users.** Researchers running large-scale MCMC on TPU
   (Anthropic/Google etc.).  Niche but real.  Neither WebGPU nor
   Rust+wgpu currently targets TPU.
2. **Researchers extending the model.** New mixture models, codon
   models, alternative indel processes — easier to prototype in a
   JAX-friendly Colab notebook than to write WGSL.  Also easier to
   add gradient-based parameter inference later (we don't need it
   for the MCMC kernel, but a future variational / MAP extension
   could).
3. **As a sanity check.** Independent third implementation that
   sometimes catches bugs the TS reference and the Rust port both
   share.  Less compelling now that WebGPU + Rust + TS already give
   us a three-way diff.

The JAX port is **not** required for the production deployment of
the MCMC kernel.  It's a parallel research/extensibility track.

## 2. What to port first (kernel priorities)

The four numerical inner loops below dominate wall-clock at any
production sequence length.  **Port these first**, in this order,
before tackling the MCMC outer loop:

1. **SMIDE Forward** — 2D DP over `(L_x+1) × (L_y+1)`, 5 states.
   Implemented in TS as `SmideForwardMatrix` in `ts/smide.ts`.  Hot
   inner loop of `AlignNodes`, `SplitAndAlign`, and every AS/PGA/PG
   move; called once per branch per proposal.  JAX recurrence (§8):
   `jax.lax.scan` over rows wrapping `jax.lax.associative_scan` over
   columns; the within-row I-recurrence is affine and the canonical
   associative-scan target.
2. **Triad Forward** — 1D DP over a sampled mid-alphabet sequence,
   13 states.  Implemented in TS as
   `TriadForwardMatrix` in `ts/tkf.ts`.  Although the triad models
   three sequences, the DP is **not 3D**: it is conditioned on a
   sampled state path through the joint pair HMM and runs as a
   single-sequence HMM whose output is that path's mid-alphabet
   symbols.  JAX recurrence (§9): `jax.lax.associative_scan` in the
   log semiring.  See LaTeX §"The TKF92 triad HMM" and
   §"Single sequence HMM adapter".
3. **Triad gap-block 2D Forward** — 2D DP over `(d+1) × (s+1)` for
   gap-block probabilities, `≤ 11` emitting states + S^gap + E^gap,
   dummy alphabet (no PSWM emissions).  Implemented in TS as
   `TriadGapBlockMatrix` (built from `buildTriadGapHMM`) in
   `ts/tkf.ts`.  Used by `logSampledMidpointAlignProb` for both the
   numerator (anchor set `{MM, MD, IM, ID}` → K=9) and denominator
   (anchor set `{MM}` → K=11) factors.  See LaTeX §"Triad gap
   subgraph as a Pair HMM".  Same JAX pattern as SMIDE Forward but
   with a smaller, dummy-alphabet state set.
4. **Felsenstein pruning** — tree-postorder DP per column, vectorised
   across MSA columns.  Implemented in TS as `ColumnLogProfile`,
   `ColumnLogProb`, `logRootProfile`, `logHistoryRootPSWM` in
   `ts/felsenstein.ts`.  Shape per call: `(N_nodes, M_cols, |alph|)`.
   JAX recurrence (§11): `jax.lax.scan` over a static postorder
   schedule, batched matmul per branch via `jnp.einsum`.  Recompile
   only when topology changes.

The MCMC outer loop, history bookkeeping, Stockholm I/O, and tree-
topology operations stay in Python on the host.  Rewriting them in
JAX is non-goal — they are graph-structured, mutate at every
iteration, and don't benefit from JIT.

## 3. Where the wall-clock actually is (June 2026 profile)

A CPU profile of the TS implementation at a 4-leaf workload
(`/tmp/mcmc.cpuprofile`) showed that **~40 % of MCMC wall-clock is
in tree-traversal helpers** (`parseBranch` 22 %, `buildDirectedMap`
16 %, `Children` 2 %) due to string-keyed branches and repeated
full-tree BFS rebuilds.  The four numerical kernels above account
for only ~25 % at this small-tree workload.

The TS tree-traversal refactor landed 2026-06-04 (`BranchKey`
packed to a number, `buildDirectedMap` memoised — 1.83× wall-clock
win, kernels now ~50% of CPU).  At protein-scale lengths
(`L ≳ 300`, `M ≳ 500`), the four numerical kernels become the
dominant cost and any acceleration tier (JAX, WebGPU, or
Rust+WASM) is a meaningful lever — though the production
acceleration path is WebGPU + Rust+WASM, not JAX (see §1).

The JAX port still delivers value for TPU users, ML-extensibility
researchers, and as a sanity check.  The kernel-level wins are
independent of and complementary to the WebGPU + Rust path; the
JAX port also offers properties (differentiable, GPU-parallel,
JIT-compilable, TPU-targetable) that the TS port cannot.

## 4. Typing toolchain

Pin these as direct deps:

| Dep | Role |
|---|---|
| `jaxtyping` | `Float[Array, "bx by 3"]`-style array annotations, runtime-checkable |
| `beartype` | Cheap runtime type enforcement (microseconds; on in dev, off in prod) |
| `equinox` | `eqx.Module` for JIT-friendly frozen typed dataclasses, valid PyTrees |
| `pydantic` v2 | Validated config / model JSON loading (`prot1-4.json`, `lg.json`) |
| `mypy --strict` + `pyright --strict` | Static typing in CI; both run, they disagree on edge cases |

`pyproject.toml` enforces `strict = true` for both checkers, plus
`disallow_any_explicit = true`.  No `Any`, no `# type: ignore`
without a tracking comment.

## 5. Module layout

```
jax/
  evolmoves_jax/
    __init__.py
    types.py            Newtypes + jaxtyping aliases (§6, §7)
    bins.py             LengthBin enum + ceil_to_bin + mask helpers (§8)
    pairhmm.py          ComputeTKFProbs (α, β, γ; γ via the branch-free
                         expm1 identity of §15 — NOT a Taylor switch);
                         buildTKF91JointMatrixLog;
                         buildTKF91CondMatrixLog; TKF92JointPairHMM
                         (boundary-preserving r-correction); 13-state
                         TriadHMM (built via TKF91 × TKF91 product)
    smide_forward.py    2D Forward (jit, static-bin shape), with traceback (§9)
    triad_forward.py    1D Forward (jit, static-bin shape), with traceback (§10)
    triad_gap.py        2D Forward over gap subgraph (§11)
    felsenstein.py      Tree-postorder DP, batched over MSA columns (§12)
    root_pswm.py        logHistoryRootPSWM port
    likelihood.py       makeTKFLogLikelihood + makeTKFLogLikelihoodComponents
                         (separable indel/sub temperature; see §6)
    pydantic_io.py      Validated loaders for model JSON (§13)
    bridge/             Python ↔ TS interop (NDJSON over stdin/stdout for early
                         prototyping; see §17)
    tests/
      test_parity.py    Cross-check vs TS reference on existing fixtures (§18)
      test_bin_mask.py  Edge cases: L=0, L=bin, L=bin+1
      test_grad.py      jit/grad smoke (correctness check; MCMC doesn't need grads)
      test_oracle.py    Cross-check vs Machine-Boss Rust oracle (existing
                         experiments/oracle/rust-oracle/* binaries)
```

## 6. Semantic newtypes for scalars

JAX scalars are all `Array` at runtime, so we use `NewType` (zero-
cost) plus jaxtyping aliases for static distinction:

```python
from typing import NewType, Final
from jaxtyping import Array, Float, Int, Bool

LogProb       = NewType("LogProb",       Float[Array, ""])
LogLikelihood = NewType("LogLikelihood", Float[Array, ""])
LogHastings   = NewType("LogHastings",   Float[Array, ""])
NormLogProb   = NewType("NormLogProb",   Float[Array, ""])  # in (-inf, 0], summing to 0
LogWeight     = NewType("LogWeight",     Float[Array, ""])

BranchLength  = NewType("BranchLength",  Float[Array, ""])  # substitutions/site
InsRate       = NewType("InsRate",       Float[Array, ""])  # lambda
DelRate       = NewType("DelRate",       Float[Array, ""])  # mu
FragExt       = NewType("FragExt",       Float[Array, ""])  # r in [0, 1)

# Separable tempering (see LaTeX §"Tempered MCMC and replica exchange"):
# the indel-side and substitution-side temperatures are independent
# fields on TKF92Params.  Legacy "temperature" scalar acts as a
# model-wide fallback.
TempSub       = NewType("TempSub",       Float[Array, ""])  # T_sub
TempIndel     = NewType("TempIndel",     Float[Array, ""])  # T_indel

SeqLen   = NewType("SeqLen",   Int[Array, ""])
SeqPos   = NewType("SeqPos",   Int[Array, ""])
NodeId   = NewType("NodeId",   Int[Array, ""])
BranchId = NewType("BranchId", Int[Array, ""])
StateIdx = NewType("StateIdx", Int[Array, ""])
SymIdx   = NewType("SymIdx",   Int[Array, ""])

ALPHABET_AA: Final[int]      = 20
ALPHABET_DNA: Final[int]     = 4
SMIDE_STATES: Final[int]     = 5      # S, M, I, D, E
TRIAD_STATES: Final[int]     = 13     # SS, sI, MM, mI, MD, IM,
                                       #  iI, ID, Ds, Dm, Di, Dd, EE
TRIAD_STATES_ELIM: Final[int]= 12     # after TriadElim removes ID null state
TRIAD_GAP_STATES_NUM: Final[int] = 9  # numerator anchor set {MM,MD,IM,ID}:
                                       #  7 gap states (sI, mI, iI, Ds, Dm,
                                       #  Di, Dd) + S^gap + E^gap = 9.
                                       #  ID stays as anchor (no elimination).
TRIAD_GAP_STATES_DEN: Final[int] = 11 # denominator anchor set {MM}: 9 gap
                                       #  states (sI, mI, MD, IM, iI, Ds, Dm,
                                       #  Di, Dd) + S^gap + E^gap = 11.
                                       #  ID Schur-eliminated by TriadElim.
```

`add(branch_length, mu_rate)` is a static type error.  Cheap wins.

The triad is 13 states; construction is TKF91-joint × TKF91-
conditional WFST + boundary-preserving r-correction (§7 below).  The
TS code used to ship a 14-state form and a separate 6-state
conditional pair HMM with a `J = pre-immortal-link insert` state;
those were dropped in June 2026 and shouldn't appear in the JAX
port.

## 7. Shape-aware array types via jaxtyping

```python
LogProfile      = Float[Array, "L A"]            # log-space PSWM
LogSubMat       = Float[Array, "A A"]
LogTransSmide   = Float[Array, "5 5"]            # S, M, I, D, E
LogTransTKF91J  = Float[Array, "5 5"]            # TKF91 joint pair HMM
LogTransTKF91C  = Float[Array, "5 5"]            # TKF91 conditional WFST
LogTransTriad   = Float[Array, "13 13"]          # 13-state triad (no per-symbol axis;
                                                  #  per-symbol indexing is via
                                                  #  state-to-mid-symbol decomposition)
LogTransTriadElim = Float[Array, "12 12"]        # after TriadElim
LogTransGapNum  = Float[Array, "9 9"]            # triad gap HMM, numerator anchor set
LogTransGapDen  = Float[Array, "11 11"]          # triad gap HMM, denominator anchor set
EnvelopeMask    = Bool[Array, "Lx Ly"]
ColumnResidues  = Int[Array, "Mcol Nnodes"]      # -1 for missing/padded
PaddedSymbols   = Int[Array, "Tbin"]             # values in {0, 1, 2} (M, I, D)
```

Shape variables like `"L A"` are checked across a single `@jaxtyped`
boundary: if a function takes `Float[Array, "Lx A"]` and
`Float[Array, "Ly A"]`, the `A`s must agree at runtime.  Mismatches
raise at function entry, before JIT tracing.

## 8. Bins as a typed enum

```python
import enum
class LengthBin(enum.IntEnum):
    B8 = 8; B16 = 16; B32 = 32; B64 = 64; B128 = 128
    B256 = 256; B512 = 512; B1024 = 1024; B2048 = 2048; B4096 = 4096

@jaxtyped(typechecker=typed)
def ceil_to_bin(length: int) -> LengthBin:
    for b in LengthBin:
        if length <= int(b):
            return b
    raise OverflowError(f"length {length} exceeds maximum bin {int(LengthBin.B4096)}")
```

`LengthBin` is hashable, so it serves as a JIT cache key segment.
Number of distinct compiled SMIDE kernels = `len(LengthBin)^2 ≈ 100`;
warm them lazily.  For Felsenstein the bin axis is the MSA column
count; tree-topology shape is its own cache key.

For triad gap-block DP (§11) bins are `(d_max, s_max)` and live on a
smaller series (e.g. `4, 8, 16, 32`).  Same recompilation rule.

If 2× worst-case waste per axis matters, refine to
`(8, 12, 16, 24, 32, ...)` (factor √2).  Don't over-refine: each new
bin = one more JIT compile.

**Bin/mask convention.**  Pad lengths to bins; mask only where
required.  The Forward likelihood is read at exactly `(L_x, L_y)`,
not at the bin boundary, so within-bin "phantom" cells beyond the
real sequence end never feed into the answer **provided emissions
outside the real region are `-inf`**.  For envelope-restricted DPs,
confining the envelope indicator to `[1..L_x] × [1..L_y]` is
sufficient; no extra masking pass is needed.

## 9. Frozen typed PyTrees

```python
import equinox as eqx

class TKF92Indel(eqx.Module):
    insrate: InsRate
    delrate: DelRate
    fragext: FragExt
    def __check_init__(self) -> None:
        assert self.insrate.shape == ()
        assert self.delrate.shape == ()
        # lambda < mu enforced at the Pydantic loading boundary (§13)

class TKF92Params(eqx.Module):
    indel: TKF92Indel
    log_sub: LogSubMat
    log_eqm: Float[Array, "A"]
    # Separable tempering (see LaTeX §"Tempered MCMC and replica
    # exchange").  Legacy "temperature" scalar collapses to both fields.
    temperature_sub:   TempSub      # default 1.0; scales Q + Felsenstein column-prob
    temperature_indel: TempIndel    # default 1.0; scales joint pair HMM transitions
                                     #   + triad HMM transitions + marginal-length

class SmideHMM(eqx.Module):                     # built per-branch
    log_trans: LogTransSmide
    log_emit_match: LogSubMat
    log_emit_ins: Float[Array, "A"]
    log_emit_del: Float[Array, "A"]

class TriadHMM(eqx.Module):                     # built per-(ellY, ellZ) pair
    t_log: LogTransTriad                         # 13×13 log-space transition matrix,
                                                  #  built from TKF91-joint(ellY) ×
                                                  #  TKF91-cond(ellZ) + boundary-
                                                  #  preserving r-correction

class PaddedProfile(eqx.Module):
    log_profile: LogProfile                      # [L_bin, A], padded with -inf
    length: SeqLen                               # actual L ≤ L_bin
    bin_size: int = eqx.field(static=True)       # static so it's a compile-time const

class Envelope(eqx.Module):
    mask: EnvelopeMask                           # [Lx_bin, Ly_bin]
    bin_x: int = eqx.field(static=True)
    bin_y: int = eqx.field(static=True)

class TreeTopology(eqx.Module):
    n_nodes: int   = eqx.field(static=True)
    n_leaves: int  = eqx.field(static=True)
    root: int      = eqx.field(static=True)
    postorder:    Int[Array, "Nnodes"]
    children_idx: Int[Array, "Nnodes 2"]         # -1 for leaves
    parent_idx:   Int[Array, "Nnodes"]           # -1 for root
    leaf_mask:    Bool[Array, "Nnodes"]
    branch_of:    Int[Array, "Nnodes"]           # -1 for root
```

`eqx.field(static=True)` flags compile-time constants; the JIT cache
key includes them — exactly the geometric-bin behaviour we want.
Branch lengths and matrices are *not* on `TreeTopology` — they're
separate so the topology PyTree can be cached across iterations
where only branch lengths change.

## 10. SMIDE Forward — the 2D DP

Recurrence (log-space, with `D` and `M` from row `i-1`, `I`
recurrent within row `i`):

- `M(i, j) = e_M(i, j) + LSE_k[ F(i-1, j-1, k) + log_t[k, M] ]`
- `D(i, j) = e_D(i)    + LSE_k[ F(i-1, j,   k) + log_t[k, D] ]`
- `I(i, j) = e_I(j)    + LSE_k[ F(i,   j-1, k) + log_t[k, I] ]`

Within row `i`, `M` and `D` are pure functions of row `i-1`, parallel
across `j`.  `I` has the affine recurrence
`I(i, j) = u_j ⊕ v_j ⊗ I(i, j-1)` in (log-sum-exp / sum) semiring,
where `u_j` collects start + M + D contributions and
`v_j = log_t[I, I] + e_I(j)`.

**Odds-ratio emission convention.**  The TS `SmideForwardMatrix`
stores match emissions in odds-ratio form:
`oddsEmit(i, j) = e_M(i, j) / (e_D(i) · e_I(j))`.  Insert and
delete cells have no emission in the internal DP; their contribution
is added once at the end as `logDelTotal + logInsTotal`.  This is
what `getLogForward()` returns.  The JAX port must reproduce this
convention.  Concretely:

- `e_M(i, j)` in the recurrence above is the log-odds-emit; the
  match cell stores `internalLogF[M] = LSE_k[ ... ] + log_oddsEmit`.
- `e_I(j) = 0` (insert cell has no internal emission).
- `e_D(i) = 0` (delete cell has no internal emission).
- `getLogForward() = internalLogF[Lx, Ly, E] + logDelTotal + logInsTotal`.

See LaTeX §"Forward algorithm with envelope" and the project CLAUDE.md
§"Key Technical Detail: SmideForwardMatrix Odds-Ratio Convention".

Implementation sketch (typed signature first):

```python
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def smide_forward(
    x: PaddedProfile,
    y: PaddedProfile,
    hmm: SmideHMM,
    env: Envelope,
) -> tuple[
    Float[Array, "{x.bin_size} {y.bin_size} 3"],  # full internal Forward cells (M, I, D)
    LogLikelihood,                                  # getLogForward = internal + logDelTotal + logInsTotal
]:
    # 1. Precompute log-odds emissions on the static shape (bx, by);
    #    apply length + envelope masks.
    # 2. jax.lax.scan over rows; inside each row:
    #    - Compute M and D in parallel from F_prev_row (vectorized over j).
    #    - Solve I via jax.lax.associative_scan over j with log_affine_compose.
    # 3. End cell: LSE over (M, I, D) at (Lx, Ly) plus log_t[*, E].
    # 4. Add logDelTotal + logInsTotal (the odds-emission boundary terms).
    ...
```

The associative-scan binop:

```python
@jaxtyped(typechecker=typed)
def log_affine_compose(
    pair:  tuple[Float[Array, "..."], Float[Array, "..."]],
    other: tuple[Float[Array, "..."], Float[Array, "..."]],
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """For per-cell affine (u, v): I_j = u_j ⊕ v_j ⊗ I_{j-1}.
    Compose:  (u', v') ∘ (u, v) = (u' ⊕ v' ⊗ u, v' ⊗ v)"""
    u, v = pair; up, vp = other
    return jnp.logaddexp(up, vp + u), vp + v
```

Numerical care: `LSE(a, b) = max + log(exp(a-max) + exp(b-max))`;
pure JAX ops, no `jax.scipy.special.logsumexp` inside the scan binop
because it allocates per call.

Envelope: for `AlignmentBandedEnvelope(K)` the mask is
`|i − j·(L_x/L_y)| ≤ K` — encode as a precomputed `Bool[bx, by]`.
For `LocalAlignmentEnvelope`, masks vary per call; pass the mask as
a runtime tensor of static `(bx, by)` shape.

Traceback for stochastic Forward: keep `F_all_rows` in HBM (it's
`O(bx·by·3)` floats); traceback walks `O(bx + by)` steps, each a
4-way categorical sample.  Stays on device with
`jax.random.categorical`.  Returns the path as `Int[Array, "Lpath"]`
padded plus `SeqLen` actual length.

## 11. Triad Forward — the 1D DP

Input: a sequence of mid-alphabet symbols `out ∈ {M, I, D}^T` of
length `T = |statepath_ln|`.  The triad HMM has 13 states; for
inference we typically work with `TriadElim`'s 12-state output
(after eliminating the ID null state).  Transitions are a `12 × 12`
log-space matrix `log_t[from, to]`, with the per-step symbol
emission factored in via the state's mid-alphabet output (see
`TriadStateToYZ` for the decomposition).

Recurrence:
`F[t, k] = e_k(out[t]) + LSE_{k'} F[t-1, k'] + log_t[k', k]`

This is left-multiplication by a per-step matrix in the log
semiring.  Composition is associative → `jax.lax.associative_scan`:

```python
@jaxtyped(typechecker=typed)
def log_semiring_matmul(a: LogMatrix, b: LogMatrix) -> LogMatrix:
    """(a · b)[i, k] = LSE_j (a[i, j] + b[j, k]).  Hot loop."""
    return jax.nn.logsumexp(a[:, :, None] + b[None, :, :], axis=1)

@jaxtyped(typechecker=typed)
@eqx.filter_jit
def triad_forward(
    out: PaddedSymbols,
    T: SeqLen,
    hmm: TriadHMM,                                # 13-state log-form
) -> tuple[Float[Array, "{out.bin_size} 12 12"], LogLikelihood]:
    # 1. Eliminate the ID null state (TriadElim) — produces a 12x12 transition matrix.
    # 2. Per-step matrix M_t = elim_log_t restricted to out[t]'s allowed transitions.
    # 3. Mask padded steps to identity (-inf off-diag, 0 on-diag).
    # 4. M_cum = associative_scan(log_semiring_matmul, M).
    # 5. Likelihood = LSE(v_T + log_to_end).
    ...
```

Traceback: 1D, sample `k_{t-1}` given `k_t` from a per-step
posterior computed from a backward pass run as another associative
scan over the reversed sequence.  Both forward and backward fit in a
single device buffer of shape `[bin_T, 12, 12]`.

The TS reference is `TriadForwardMatrix` in `tkf.ts`, working on the
13-state log-space transition matrix `t_log` constructed by the
`TriadHMM` constructor.

## 12. Triad gap-block Forward — the 2D DP for `\samplemidpointalignprob`

Input: a triad gap-subgraph Pair HMM (built by `buildTriadGapHMM`
from the 13-state triad HMM, an anchor set, and an entry/exit anchor
pair `(X, Y)`); a maximum block size `(d_max, s_max)`; a dummy
alphabet (no PSWM emissions).  Output: log Pr(gap block of size
`(d, s)`) for all `(d, s)` in `[0..d_max] × [0..s_max]`.

Recurrence (mirrors SMIDE Forward over a smaller, dummy-alphabet
HMM, *without* an M-type emitter — MM is always anchored):
- `F[d, s, k]` for D-type emitters: `LSE_{k'} F[d-1, s, k'] + log_t[k', k]`
- `F[d, s, k]` for I-type emitters: `LSE_{k'} F[d, s-1, k'] + log_t[k', k]`
- `F[d, s, E^gap]`: `LSE_{k'} F[d, s, k'] + log_t[k', E^gap]` (no emit)
- `F[0, 0, S^gap] = 0`; all other `F[*, *, S^gap] = -inf`.

State count: `9` for the numerator anchor set `{MM, MD, IM, ID}`
(after internal Schur-complement elimination of ID-as-null; for this
anchor set ID is itself an anchor and so stays in), and `11` for the
denominator anchor set `{MM}` (after Schur-eliminating ID).

```python
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def triad_gap_forward(
    log_t: Float[Array, "K K"],          # K ∈ {9, 11}, includes S^gap (idx 0) and E^gap (idx K-1)
    state_types: Int[Array, "K"],        # 0 = S, 1 = D, 2 = I, 3 = E
    d_max: int,                          # static-bin
    s_max: int,                          # static-bin
) -> Float[Array, "{d_max + 1} {s_max + 1} K"]:
    K = log_t.shape[0]
    NEG_INF = jnp.full((), -jnp.inf)
    # Allocate F initialised to -inf, set F[0, 0, 0] = 0.
    F = jnp.full((d_max + 1, s_max + 1, K), NEG_INF).at[0, 0, 0].set(0.0)
    # Two associative scans: outer over rows d, inner over columns s.
    # Within a row, D-type cells depend only on row d-1 (parallel across s);
    # I-type cells extend along s with an affine recurrence (associative scan);
    # E^gap depends on the same (d, s) cell only.
    # Implementation closely follows smide_forward (§10) with state-type masks.
    ...
    return F
```

Key vectorisation choices:
- **Per-bucket reuse.**  For a given `\samplemidpointalignprob` call,
  the alignment yields at most `|anchor_set + 1|² = 25` distinct
  `(X, Y)` buckets (numerator) or `≤ 4` (denominator).  Build one
  `triad_gap_forward` matrix per bucket, sized to the maximum
  `(d, s)` seen in that bucket; per-block lookup is then
  `F[d, s, K-1]`.  Total cost per align-prob call:
  `O(Σ_buckets d_max(b) · s_max(b) · K²)`.
- **Cross-call reuse.**  Within a single MCMC sweep, branch lengths
  `(ℓ_lm, ℓ_mn)` are constant for many proposals on the same triad.
  Cache the gap-HMM `log_t` matrices keyed on
  `(ℓ_lm, ℓ_mn, anchor_set, X, Y)`; recompute only when branch
  lengths change.
- **Static bins** for `(d_max, s_max)`: pad to the next geometric
  bin (e.g. `4, 8, 16, 32`).  Same recompilation-amortisation rule
  as SMIDE.
- **No M-type emitter** simplifies the recurrence: the diagonal
  `(d-1, s-1)` lookup is absent, so the within-row scan is purely
  affine in `s` (linear-time via `jax.lax.associative_scan` with the
  same `(α, β)` semiring used in `smide_forward`).

The TS reference is `TriadGapBlockMatrix` in `tkf.ts`, which does
the DP straightforwardly without exploiting reuse across buckets.
The JAX port is the appropriate place to add bucket-reuse and bin-
padding optimisations.

## 13. Felsenstein DP — vectorised over MSA columns

Static-per-history info: postorder, parent-of, branch-of,
children-of, leaf-mask, padded column count `bin_M`.  Compile keyed
on tree topology.

```python
@jaxtyped(typechecker=typed)
def felsenstein_logprob(
    column_residues: ColumnResidues,                       # [Mcol Nnodes]
    valid_col_mask: Bool[Array, "Mcol"],
    topology: TreeTopology,                                # static fields
    branch_logmat: Float[Array, "Nnodes A A"],             # log expm(Q ℓ) per branch
    log_eqm: Float[Array, "A"],
    temperature_sub: TempSub,                              # scales column-prob factor
) -> LogLikelihood:
    init = init_leaf_profiles(column_residues)             # [Mcol Nnodes A]
    def visit(profiles, n):
        c0, c1 = topology.children_idx[n, 0], topology.children_idx[n, 1]
        prop0 = jax.nn.logsumexp(profiles[:, c0, :, None]
                + branch_logmat[c0][None, :, :], axis=1)
        prop1 = jax.nn.logsumexp(profiles[:, c1, :, None]
                + branch_logmat[c1][None, :, :], axis=1)
        return profiles.at[:, n, :].set(prop0 + prop1), None
    final, _ = jax.lax.scan(visit, init, topology.postorder)
    log_col = jax.nn.logsumexp(final[:, topology.root, :] + log_eqm[None, :], axis=-1)
    inv_t_sub = jnp.where(temperature_sub == 1.0, 1.0, 1.0 / temperature_sub)
    return inv_t_sub * jnp.where(valid_col_mask, log_col, 0.0).sum()
```

Notes:
- The postorder scan is sequential in tree depth (`O(log N)`
  balanced, `O(N)` worst).  Each step is a `(bin_M × A × A)` einsum,
  GPU-friendly.
- `branch_logmat = log expm(Q · ℓ)`.  For symmetric reversible Q
  (LG, etc.), diagonalize once on host: `Q = V D V^{-1}`, then
  `expm(Q ℓ) = V exp(D ℓ) V^{-1}` is cheap on device.
- For BlockyRateMatrix (immutable site classes), each block is
  independent → `vmap` over blocks.
- Substitution-side tempering (per LaTeX §"Tempered MCMC and replica
  exchange"): the column-prob factor is scaled by `1/T_sub`.  Match
  emissions in the joint pair HMM are tempered separately inside
  `TKF92JointPairHMM`.

## 14. Pydantic for the I/O boundary

Model JSONs cross from untrusted text into typed core.  Pydantic v2
is the validation airlock; once past it, every value has the right
type and shape.

```python
from pydantic import BaseModel, Field, model_validator

class TKF92ParamsJSON(BaseModel, frozen=True):
    alphabet: str
    insrate: float = Field(gt=0)
    delrate: float = Field(gt=0)
    insextprob: float = Field(ge=0, lt=1)
    rootprob: dict[str, float]
    subrate: dict[str, dict[str, float]]
    temperature_sub:   float | None = Field(default=None, gt=0)  # default 1
    temperature_indel: float | None = Field(default=None, gt=0)  # default 1
    temperature:       float | None = Field(default=None, gt=0)  # legacy fallback

    @model_validator(mode="after")
    def _tkf92_constraint(self) -> "TKF92ParamsJSON":
        if self.insrate >= self.delrate:
            raise ValueError("TKF92 requires insrate < delrate")
        if abs(sum(self.rootprob.values()) - 1.0) > 1e-6:
            raise ValueError("rootprob must sum to 1")
        return self

    def to_jax(self) -> TKF92Params:
        # All conversions happen here; the rest of the codebase only sees TKF92Params.
        # Resolve separable tempering: explicit T_sub/T_indel win over legacy T.
        t_sub   = self.temperature_sub   if self.temperature_sub   is not None else (self.temperature or 1.0)
        t_indel = self.temperature_indel if self.temperature_indel is not None else (self.temperature or 1.0)
        ...
```

The TS CLI silently rescales `mu = lambda * 1.1` for bad inputs
(`ts/cli/evolmoves.ts:47-58`).  The strongly-typed Python loader
refuses with a precise error pointing at the field.  Right default
for a reference implementation.

## 15. Numeric-stability invariants encoded in types

```python
def normalize_log_weights(w: Float[Array, "K"]) -> Float[Array, "K"]:
    return w - jax.nn.logsumexp(w)

@jaxtyped(typechecker=typed)
def categorical_sample(key: PRNGKey, log_p: NormLogProb) -> StateIdx:
    ...   # asserts at the boundary that log_p was explicitly normalized
```

Type system flags any traceback step that would feed unnormalised
weights into a categorical sampler.

### Special-case: γ catastrophic cancellation at small `(μ-λ)·t`

⛔ **The two-term Taylor switch this section used to prescribe is RETIRED
(2026-11-20, tasks #193/#196).  Do not implement it.**  Earlier revisions gave
the recipe verbatim — `gamma_taylor_threshold = 1e-6`,
`correction = (5*mu + 2*lambda)*t/6`, `log_1m_gamma = log1mexp(-log_gamma)` —
and instructed this tier to reproduce it "with the same threshold and the same
Taylor coefficients".  That instruction is how a retired scheme propagated into
a third tier (`webgpu/kernels/wgsl/triad_transfer_build.wgsl` carried a copy
until it was ported on 2026-11-21).  The code block is gone; the fragments are
named above only so a reader can RECOGNISE a surviving copy in some other tier,
not as something to transcribe.

**The authority is `doc/tex/main.tex` §"Calculations in log space"
(`\secref{logspace}`) — read it, not this file, and not another tier's source.**
In outline, with `d = μ−λ`, `α = e^{−μt}`, `e1 = −expm1(−dt)`,
`D = d + λ·e1` and `φ(x) = eˣ − 1 − x`:

```
S          = d·φ(λt) + λ·φ(−dt)                 # two NON-NEGATIVE terms
log γ      = log α + log S − log D − log(1−α)
log(1−γ)   = log μ + log e1 − log D − log(1−α)
```

There is **no branch on `(μ−λ)t` and no fitted constant.**  The two `O(t)`
terms `dλt` and `−λdt` cancel *symbolically* inside `S`, so nothing cancels in
floating point; the retired form instead evaluated `1 − μβ/(λ(1−α))`, a
difference of two nearly-equal numbers, and the threshold existed only to hide
that — at the cost of switching to an expression accurate just to `O(t²)`, i.e.
moving the ANSWER discontinuously across the threshold.  `log(1−γ)` needs no
`φ` at all and must NOT be recovered as `log1mexp(−log γ)`, which would inherit
γ's error.

Boundary values are exact-zero tests on computed quantities, not epsilon
guards: `S == 0 ⟹ log γ = −∞` (this subsumes the old explicit `t == 0` case),
and `e1 == 0 ⟹ log(1−γ) = 0`.

Two implementation obligations a new tier must decide **explicitly**, because
both bite at the format's own limits rather than at the model's:

* `φ` needs its own cancellation-free implementation (`expm1(x) − x` would
  re-introduce the cancellation, since `expm1(x) → x`).  See
  `ts/mathutil.ts expm1MinusX` / `rust/src/numerics/math.rs exp_m1_minus_x`:
  the Maclaurin series `Σ_{n≥2} xⁿ/n!` for `|x| < 1`, the direct difference
  otherwise.  These are two representations of one analytic function and agree
  throughout the overlap — unlike a Taylor cliff.
* `S` contains `e^{λt}` and therefore **overflows** (f64 at `λt > 709.78`, f32
  at `88.72`), and `log(+∞) = +∞` yields a log-probability ABOVE ZERO with the
  true limit's sign inverted — silent, and invisible to any differential gate
  that compares two tiers sharing the expression (that was #196).
  ⛔ **Do NOT fix it with the bounded real-space identity**
  `α·S = d·(e^{−dt} − α(1+λt)) + λ·α·φ(−dt)`.  That was the first repair and it
  is RETIRED: it forms the PRODUCT `α·S`, which UNDERFLOWS, so past the onset it
  returns `log γ = −∞` for a value log space represents perfectly well (measured
  at `λ = 0.01`, `μ/λ = 1.1`, `t = 1e6`: `α·S = 0` against a true
  `log γ = −1002.397895`).  #196's `+∞` was simply traded for a `−∞`.
  The f64 tiers instead never form the product: where `S` is not finite they
  evaluate `log S` directly as
  `logsumexp(log d + log φ(λt), log λ + log φ(−dt))` with
  `log φ(x) = x + log1p(−(1+x)e^{−x})` for `x ≥ 1`, and assemble
  `log γ = log α + log S − log D − log(1−α)`; `log α = −μt` is exact at every
  `t`, so the result is finite wherever `log γ` is.  The f32 WGSL tier keeps the
  same separated form but takes `log S = log d + λt` asymptotically past its
  boundary (f32 cannot use the bounded product at all — `α·S` is *subnormal*
  there), and selects on the INPUTS rather than on `is_finite`, because WGSL
  leaves an overflowed f32 indeterminate.  Pick per format and write down which,
  with the error argument.  ⚠ The authority is `\secref{logspace}`, which
  explicitly warns against any expression that first forms `α·S`.

Regression tests: `ts/__tests__/tkf-log-probs.test.ts` and
`ts/__tests__/_diag_triad_logT_underflow.test.ts` (TS),
`rust/src/kernels/tkf92.rs` unit tests + the `tkf91-joint-log` cell of the
high-precision kernel oracle (`rust/tests/golden_kernel.rs`, which has an
mpmath reference independent of every tier), and the `near-equal κ→1` /
`long branch λt≫ln(f32 max)` cells of
`ts/webgpu/scripts/run-triad-transfer-parity.ts` (WGSL).  Per the project's
bug-propagation policy a tier-local test exists in every tier — but note that
the differential ones cannot see a defect the tiers SHARE, which is why the
mpmath cell is the one that caught this class.

## 16. Runtime checking strategy

`@jaxtyped(typechecker=beartype.beartype)` does shape and dtype
checks only at function boundaries, only outside JIT tracing
(jaxtyping disables itself inside a traced region).  Cost is one
Python-level dict lookup per call.

For development:
```python
jax.config.update("jax_check_tracer_leaks", True)
jax.config.update("jax_debug_nans", True)
```

For production benchmarks: `JAXTYPING_DISABLE=1`.  Annotations still
serve mypy and pyright; only the runtime guard turns off.

## 17. CI matrix

`.github/workflows/jax-typecheck.yml`:

```yaml
- name: pyright
  run: pyright --warnings src/evolmoves_jax tests/
- name: mypy
  run: mypy --strict src/evolmoves_jax tests/
- name: pytest with runtime jaxtyping
  env: { JAXTYPING_DISABLE: "0", JAX_PLATFORMS: cpu }
  run: pytest -q
- name: pytest no-runtime-checks
  env: { JAXTYPING_DISABLE: "1", JAX_PLATFORMS: cpu }
  run: pytest -q -k "not slow"
```

Both runtime modes pass before merge.  Catches the case where a
`@jaxtyped` decoration silently masks a real shape bug.

## 18. Bridging Python and TypeScript (staged delivery)

**Stage 1 — correctness.**  Port only the four §2 kernels.  Expose
via a long-running Python subprocess that the Node MCMC kernel talks
to via length-prefixed NDJSON over stdin/stdout.  Per-iteration
overhead is the only cost; for problems where the DP dominates this
is a net win even without changing the outer loop.  Run the Tier 2
benchmarks in this configuration to validate parity.

**Stage 2 — throughput.**  Reimplement `mcmc-runner` in Python on
top of the Stage-1 kernels, keeping the move logic line-for-line.
Run a chain entirely on one device.  Mirror the TS auto-checkpoint
infrastructure (commit `18ed654`) and the replica-MC³ orchestration
in `ts/replica-mcmc.ts`.

**Stage 3 — parallelism.**  `jax.pmap` for independent chains
across multiple GPUs (one chain per device).  For Metropolis-coupled
MCMC, use `jax.lax.all_gather` for swap proposals.

## 19. Numerical-correctness CI

`tests/test_parity.py`: load each TS test fixture (existing
`__tests__/__data__/*.stk` and `lg.json` files), run both the TS
reference (via `npx tsx`) and the JAX port, assert
`|ll_jax − ll_ts| < 1e-5`.

`tests/test_oracle.py`: load the Machine Boss-derived Rust oracle
fixtures from `experiments/oracle/fixtures/cases/`.  These pin
log-Z to ~1e-9 via the codegen'd Rust binaries under
`experiments/oracle/rust-oracle/`.  Assert
`|ll_jax − log_z_exact| < 1e-7`.  This is the same oracle the TS
suite uses (`ts/__tests__/oracle.test.ts`) and is the gold-standard
exact-marginal cross-check.

## 20. Risks and mitigations

- **Associative-scan numerical precision.**  Log-semiring matmul
  accumulates many LSEs.  Compare against a hand-rolled sequential
  scan on toy sizes; if precision is insufficient at fp32, switch
  the scan accumulation to fp64 only.  Note that the TS codebase
  was recently refactored to log-space storage (commit `bfd13cf`)
  specifically to avoid catastrophic underflow at extreme branch
  lengths; the JAX port inherits this concern and must run the same
  underflow-regression tests.
- **Recompilation pressure.**  A chain whose tree topology changes
  every iteration would recompile every step.  Mitigation: a single
  "max-N-nodes" Felsenstein graph that statically allocates for the
  largest expected tree, with topology changes encoded in runtime
  `children_idx` / `postorder` arrays.  Trades a constant-factor
  compute waste for zero recompile.
- **Geometric bin granularity.**  2× worst-case waste per axis → up
  to 4× wasted DP cells.  If this matters, refine to factor √2;
  don't over-refine.
- **What types won't catch.**  The semantic value range of
  `PaddedSymbols ∈ {0, 1, 2}` isn't enforced by `Int[Array, "Tbin"]`;
  add an `assert_value_range` helper used at debug-mode boundaries.
  Branch-length quantisation for the matrix-exponential cache is
  similarly out of scope for the type system.
- **Triad / conditional pair HMM state counts.**  The triad is 13
  states, the conditional pair HMM is 5 states, and there is no J.
  The TS reference briefly carried a 14-state triad + 6-state
  conditional pair HMM with a `J = pre-immortal-link insert` state;
  those were dropped in June 2026 (commit `7bc29b1` and predecessors)
  and shouldn't appear in the JAX port.

## 21. Reference signature index

```python
# pairhmm.py
def compute_tkf_probs(params: TKF92Params, t: BranchLength) -> TKFProbs: ...
def build_tkf91_joint_matrix_log(probs: TKFProbs) -> LogTransTKF91J: ...
def build_tkf91_cond_matrix_log(probs: TKFProbs) -> LogTransTKF91C: ...
def make_smide_hmm(params: TKF92Params, branch_length: BranchLength) -> SmideHMM: ...
def make_triad_hmm(params: TKF92Params, ell_y: BranchLength, ell_z: BranchLength) -> TriadHMM: ...

# smide_forward.py
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def smide_forward(
    x: PaddedProfile, y: PaddedProfile, hmm: SmideHMM, env: Envelope,
) -> tuple[Float[Array, "{x.bin_size} {y.bin_size} 3"], LogLikelihood]: ...

@jaxtyped(typechecker=typed)
def smide_traceback(
    fwd: Float[Array, "Lx Ly 3"], hmm: SmideHMM, env: Envelope, key: PRNGKey,
) -> tuple[Int[Array, "Lpath"], SeqLen, NormLogProb]: ...

# triad_forward.py
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def triad_forward(
    out: PaddedSymbols, T: SeqLen, hmm: TriadHMM,
) -> tuple[Float[Array, "{out.bin_size} 12 12"], LogLikelihood]: ...

# triad_gap.py
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def triad_gap_forward(
    log_t: Float[Array, "K K"], state_types: Int[Array, "K"],
    d_max: int, s_max: int,
) -> Float[Array, "{d_max + 1} {s_max + 1} K"]: ...

def log_triad_gap_block_prob(
    triad_hmm: TriadHMM, anchor_set: frozenset[int],
    x: StateIdx, y: StateIdx, d: int, s: int,
) -> LogProb: ...

# felsenstein.py
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def felsenstein_logprob(
    column_residues: ColumnResidues, valid_col_mask: Bool[Array, "Mcol"],
    topology: TreeTopology, branch_logmat: Float[Array, "Nnodes A A"],
    log_eqm: Float[Array, "A"], temperature_sub: TempSub,
) -> LogLikelihood: ...

# root_pswm.py
@jaxtyped(typechecker=typed)
@eqx.filter_jit
def root_pswm(
    history: HistoryArrays, root: NodeId, params: TKF92Params,
) -> Float[Array, "Lroot A"]: ...

# likelihood.py
def make_tkf_log_likelihood(params: TKF92Params) -> Callable[[HistoryArrays], LogLikelihood]: ...
def make_tkf_log_likelihood_components(
    params: TKF92Params,
) -> Callable[[HistoryArrays], tuple[LogLikelihood, LogLikelihood]]:  # (log_indel, log_sub)
    """Returns the untempered indel and substitution components separately,
    for the two-component replica-MC³ swap criterion (see LaTeX §"Tempered
    MCMC and replica exchange")."""
```

`HistoryArrays` is a pure-array bridge (`eqx.Module`) used at the JAX
boundary; the host-side `History` (still mostly Python-side dicts
and graph operations) marshals into it once per likelihood call.
