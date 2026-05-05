# JAX port: strongly typed, GPU-accelerated DP kernels

Status: draft. Companion docs: `experimental-plan.md`, `rust-port.md`.

## 1. Goals and non-goals

**Goal.** GPU-accelerated reimplementation of the inner loops:
- Forward DP for the joint and conditional TKF92 pair HMMs (SMIDE 2D).
- Forward DP for the Triad HMM (1D over the input mid-alphabet sequence —
  it is *not* 3D DP; the triad HMM is conditioned on a sampled state path
  through the joint pair HMM and runs as a single-sequence HMM whose output
  is that path's mid-alphabet symbols. See LaTeX §"TKF92 triad HMM" and
  §"Single sequence HMM adapter").
- Forward DP for the Triad gap subgraph (2D over `(d+1) × (s+1)`, ≤9
  emitting gap states + virtual S^gap/E^gap; dummy alphabet, no PSWM
  emissions). Used by `\samplemidpointalignprob` for both numerator
  (anchor set `{MM, MD, IM, ID}`) and denominator (anchor set `{MM}`)
  factors. See LaTeX §"Triad gap subgraph as a Pair HMM".
- Felsenstein column likelihoods (tree-postorder, batched over MSA columns).
- Root-PSWM construction.

The MCMC outer loop, history bookkeeping, Stockholm I/O, and tree-topology
operations stay in Python on the host.

**Non-goal.** Rewriting `BuildMSA`, `AddBranch`, `SubtreeBranches`, etc.
These are graph-structured, mutate at every iteration, and don't benefit
from JAX.

## 2. Typing toolchain

Pin these as direct deps:

| Dep | Role |
|---|---|
| `jaxtyping` | `Float[Array, "bx by 3"]`-style array annotations, runtime-checkable |
| `beartype` | Cheap runtime type enforcement (microseconds; on in dev, off in prod) |
| `equinox` | `eqx.Module` for JIT-friendly frozen typed dataclasses, valid PyTrees |
| `pydantic` v2 | Validated config / model JSON loading (`prot1-4.json`, `lg.json`) |
| `mypy --strict` + `pyright --strict` | Static typing in CI; both run, they disagree on edge cases |

`pyproject.toml` enforces `strict = true` for both checkers, plus
`disallow_any_explicit = true`. No `Any`, no `# type: ignore` without a
tracking comment.

## 3. Module layout

```
jax/
  evolmoves_jax/
    __init__.py
    types.py            Newtypes + jaxtyping aliases (§4, §5)
    bins.py             LengthBin enum + ceil_to_bin + mask helpers (§6)
    pairhmm.py          TKF92 alpha/beta/gamma; joint+cond transition matrices
    smide_forward.py    2D Forward (jit, static-bin shape), with traceback (§8)
    triad_forward.py    1D Forward (jit, static-bin shape), with traceback (§9)
    triad_gap.py        2D Forward over gap subgraph (§10)
    felsenstein.py      Tree-postorder DP, batched over MSA columns (§11)
    root_pswm.py        logHistoryRootPSWM port
    likelihood.py       makeTKFLogLikelihood port
    pydantic_io.py      Validated loaders for model JSON (§12)
    bridge/             Python ↔ TS interop (NDJSON over stdin/stdout for early prototyping)
    tests/
      test_parity.py    Cross-check vs TS reference on the existing fixtures (§17)
      test_bin_mask.py  Edge cases: L=0, L=bin, L=bin+1
      test_grad.py      jit/grad smoke (free correctness check, MCMC doesn't need grads)
```

## 4. Semantic newtypes for scalars

JAX scalars are all `Array` at runtime, so we use `NewType` (zero-cost) plus
jaxtyping aliases for static distinction:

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

SeqLen   = NewType("SeqLen",   Int[Array, ""])
SeqPos   = NewType("SeqPos",   Int[Array, ""])
NodeId   = NewType("NodeId",   Int[Array, ""])
BranchId = NewType("BranchId", Int[Array, ""])
StateIdx = NewType("StateIdx", Int[Array, ""])
SymIdx   = NewType("SymIdx",   Int[Array, ""])

ALPHABET_AA: Final[int]      = 20
ALPHABET_DNA: Final[int]     = 4
SMIDE_STATES: Final[int]     = 5      # S, M, I, D, E
TRIAD_STATES: Final[int]     = 13
TRIAD_STATES_ELIM: Final[int]= 12     # after TriadElim removes ID null state
TRIAD_GAP_STATES_NUM: Final[int] = 9  # numerator: 7 emitting gap states + S^gap + E^gap
TRIAD_GAP_STATES_DEN: Final[int] = 11 # denominator: 9 emitting gap states + S^gap + E^gap
```

`add(branch_length, mu_rate)` is a static type error. Cheap wins.

## 5. Shape-aware array types via jaxtyping

```python
LogProfile      = Float[Array, "L A"]            # log-space PSWM
LogSubMat       = Float[Array, "A A"]
LogTransSmide   = Float[Array, "S S"]            # S = 5
LogTransTriad   = Float[Array, "T T 3"]          # T = 12; indexed by mid-symbol
LogTransGapNum  = Float[Array, "9 9"]            # triad gap HMM, numerator anchor set
LogTransGapDen  = Float[Array, "11 11"]          # triad gap HMM, denominator anchor set
EnvelopeMask    = Bool[Array, "Lx Ly"]
ColumnResidues  = Int[Array, "Mcol Nnodes"]      # -1 for missing/padded
PaddedSymbols   = Int[Array, "Tbin"]             # values in {0, 1, 2}
```

Shape variables like `"L A"` are checked across a single `@jaxtyped`
boundary: if a function takes `Float[Array, "Lx A"]` and
`Float[Array, "Ly A"]`, the `A`s must agree at runtime. Mismatches raise at
function entry, before JIT tracing.

## 6. Bins as a typed enum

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

`LengthBin` is hashable, so it serves as a JIT cache key segment. Number of
distinct compiled SMIDE kernels = `len(LengthBin)^2 ≈ 100`; warm them
lazily. For Felsenstein the bin axis is the MSA column count; tree-topology
shape is its own cache key.

If 2× worst-case waste per axis matters, refine to `(8, 12, 16, 24, 32, ...)`
(factor √2). Don't over-refine: each new bin = one more JIT compile.

## 7. Frozen typed PyTrees

```python
import equinox as eqx

class TKF92Indel(eqx.Module):
    insrate: InsRate
    delrate: DelRate
    fragext: FragExt
    def __check_init__(self) -> None:
        assert self.insrate.shape == ()
        assert self.delrate.shape == ()
        # lambda < mu enforced at the Pydantic loading boundary (§12)

class TKF92Params(eqx.Module):
    indel: TKF92Indel
    log_sub: LogSubMat
    log_eqm: Float[Array, "A"]

class SmideHMM(eqx.Module):                     # built per-branch
    log_trans: LogTransSmide
    log_emit_match: LogSubMat
    log_emit_ins: Float[Array, "A"]
    log_emit_del: Float[Array, "A"]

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

`eqx.field(static=True)` flags compile-time constants; the JIT cache key
includes them — exactly the geometric-bin behavior we want. Branch lengths
and matrices are *not* on `TreeTopology` — they're separate so the topology
PyTree can be cached across iterations where only branch lengths change.

## 8. SMIDE Forward — the 2D DP

Recurrence (log-space, with `D` and `M` from row `i-1`, `I` recurrent within
row `i`):

- `M(i, j) = e_M(i, j) + LSE_k[ F(i-1, j-1, k) + log_t[k, M] ]`
- `D(i, j) = e_D(i)    + LSE_k[ F(i-1, j,   k) + log_t[k, D] ]`
- `I(i, j) = e_I(j)    + LSE_k[ F(i,   j-1, k) + log_t[k, I] ]`

Within row `i`, `M` and `D` are pure functions of row `i-1`, parallel
across `j`. `I` has the affine recurrence
`I(i, j) = u_j ⊕ v_j ⊗ I(i, j-1)` in (log-sum-exp / sum) semiring, where
`u_j` collects start + M + D contributions and `v_j = log_t[I, I] + e_I(j)`.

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
    Float[Array, "{x.bin_size} {y.bin_size} 3"],  # full forward DP cells
    LogLikelihood,                                  # log-Forward at end cell
]:
    # 1. Precompute emissions at static shape (bx, by); apply length + envelope masks.
    # 2. jax.lax.scan over rows; inside each row:
    #    - Compute M and D in parallel from F_prev_row (vectorized over j).
    #    - Solve I via jax.lax.associative_scan over j with log_affine_compose.
    # 3. End cell: logsumexp over (M, I, D) at (lx, ly) plus log_t[*, E].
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

Numerical care: `LSE(a, b) = max + log(exp(a-max) + exp(b-max))`; pure JAX
ops, no `jax.scipy.special.logsumexp` inside the scan binop because it
allocates per call.

Envelope: for `AlignmentBandedEnvelope(K)` the mask is
`|i − j·(L_x/L_y)| ≤ K` — encode as a precomputed `Bool[bx, by]`. For
`LocalAlignmentEnvelope`, masks vary per call; pass the mask as a runtime
tensor of static `(bx, by)` shape.

Traceback for stochastic Forward: keep `F_all_rows` in HBM (it's
`O(bx·by·3)` floats); traceback walks `O(bx + by)` steps, each a 4-way
categorical sample. Stays on device with `jax.random.categorical`. Returns
the path as `Int[Array, "Lpath"]` padded plus `SeqLen` actual length.

## 9. Triad Forward — the 1D DP

Input: a sequence of mid-alphabet symbols `out ∈ {M, I, D}^T` of length
`T = |statepath_ln|`. After `TriadElim`, 12 transitive states; transitions
are a `12 × 12 × 3` tensor `log_t[from, to, sym]`.

Recurrence:
`F[t, k] = e_k(out[t]) + LSE_{k'} F[t-1, k'] + log_t[k', k, out[t]]`

This is left-multiplication by a per-step matrix
`M_t[k, k'] = log_t[k', k, out[t]]` in log-semiring. Composition is
associative → `jax.lax.associative_scan`:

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
    hmm_log_trans: LogTransTriad,
    hmm_log_init: Float[Array, "T"],
    hmm_log_to_end: Float[Array, "T"],
) -> tuple[Float[Array, "{out.bin_size} 12 12"], LogLikelihood]:
    # Per-step matrix: M_t = hmm_log_trans[out[t]]
    # Mask padded steps to identity (-inf off-diag, 0 on-diag).
    # M_cum = associative_scan(log_semiring_matmul, M)
    # Likelihood = logsumexp(v_T + log_to_end)
    ...
```

Traceback: 1D, sample `k_{t-1}` given `k_t` from per-step posterior computed
from a backward pass run as another associative scan over the reversed
sequence. Both forward and backward fit in a single device buffer of shape
`[bin_T, 12, 12]`.

## 10. Triad gap-block Forward — the 2D DP for `\samplemidpointalignprob`

Input: a triad gap-subgraph Pair HMM (built by `\triadgaphmm` from the
triad HMM, an anchor set `\anchorset`, and an entry/exit anchor pair
`(X, Y)`); a maximum block size `(d_max, s_max)`; a dummy alphabet
(no PSWM emissions). Output: log Pr(gap block of size `(d, s)`) for all
`(d, s)` in `[0..d_max] × [0..s_max]`.

Recurrence (mirrors SMIDE Forward over a smaller, dummy-alphabet HMM,
*without* an M-type emitter — MM is always anchored):
- `F[d, s, k]` for D-type emitters: `LSE_{k'} F[d-1, s, k'] + log_t[k', k]`
- `F[d, s, k]` for I-type emitters: `LSE_{k'} F[d, s-1, k'] + log_t[k', k]`
- `F[d, s, E^gap]`: `LSE_{k'} F[d, s, k'] + log_t[k', E^gap]` (no emit)
- `F[0, 0, S^gap] = 0`, all other `F[*, *, S^gap] = -inf`.

State count: `9` for the numerator anchor set `{MM, MD, IM, ID}` (after
internal Schur-complement elimination of any null states; for this anchor
set the only null is ID itself, kept as anchor), and `11` for the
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
    # Allocate F initialized to -inf, set F[0, 0, 0] = 0.
    F = jnp.full((d_max + 1, s_max + 1, K), NEG_INF).at[0, 0, 0].set(0.0)
    # Two associative scans: outer over rows d, inner over columns s.
    # Within a row, D-type cells depend only on row d-1 (parallel across s);
    # I-type cells extend along s with an affine recurrence (associative scan);
    # E^gap depends on the same (d, s) cell only.
    # Implementation closely follows smide_forward (§8) with state-type masks.
    ...
    return F
```

Key vectorization choices:
- **Per-bucket reuse.** For a given `\samplemidpointalignprob` call, the
  alignment yields ≤ `|anchor_set + 1|² = 25` distinct `(X, Y)` buckets
  (numerator) or `≤ 4` (denominator). Build one `triad_gap_forward` matrix
  per bucket, sized to the maximum `(d, s)` seen in that bucket; per-block
  lookup is then `F[d, s, K-1]`. Total cost per align-prob call:
  `O(Σ_buckets d_max(b) · s_max(b) · K²)`.
- **Cross-call reuse.** Within a single MCMC sweep, branch lengths
  `(ℓ_lm, ℓ_mn)` are constant for many proposals on the same triad. Cache
  the gap-HMM `log_t` matrices keyed on `(ℓ_lm, ℓ_mn, anchor_set, X, Y)`;
  recompute only when branch lengths change.
- **Static bins** for `(d_max, s_max)`: pad to the next geometric bin
  (e.g. `4, 8, 16, 32`). Same recompilation-amortisation rule as SMIDE.
- **No M-type emitter** simplifies the recurrence: the diagonal
  `(d-1, s-1)` lookup is absent, so the within-row scan is purely
  affine in s (linear-time scan via `jax.lax.associative_scan` with the
  same `(α, β)` semiring used in `smide_forward`).

The TS reference implementation (`tkf.ts: TriadGapBlockMatrix`) does the
DP straightforwardly without exploiting reuse across buckets; the JAX
port is the appropriate place to add the bucket-reuse and bin-padding
optimisations.

## 11. Felsenstein DP — vectorized over MSA columns

Static-per-history info: postorder, parent-of, branch-of, children-of,
leaf-mask, padded column count `bin_M`. Compile keyed on tree topology.

```python
@jaxtyped(typechecker=typed)
def felsenstein_logprob(
    column_residues: ColumnResidues,                       # [Mcol Nnodes]
    valid_col_mask: Bool[Array, "Mcol"],
    topology: TreeTopology,                                # static fields
    branch_logmat: Float[Array, "Nnodes A A"],             # log expm(Q ℓ) per branch
    log_eqm: Float[Array, "A"],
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
    return jnp.where(valid_col_mask, log_col, 0.0).sum()
```

Notes:
- The postorder scan is sequential in tree depth (`O(log N)` balanced,
  `O(N)` worst). Each step is a `(bin_M × A × A)` einsum, GPU-friendly.
- `branch_logmat = log expm(Q · ℓ)`. For symmetric reversible Q (LG, etc.),
  diagonalize once on host: `Q = V D V^{-1}`, then
  `expm(Q ℓ) = V exp(D ℓ) V^{-1}` is cheap on device.
- For BlockyRateMatrix (immutable site classes), each block is independent
  → `vmap` over blocks.

## 12. Pydantic for the I/O boundary

Model JSONs cross from untrusted text into typed core. Pydantic v2 is the
validation airlock; once past it, every value has the right type and shape.

```python
from pydantic import BaseModel, Field, model_validator

class TKF92ParamsJSON(BaseModel, frozen=True):
    alphabet: str
    insrate: float = Field(gt=0)
    delrate: float = Field(gt=0)
    insextprob: float = Field(ge=0, lt=1)
    rootprob: dict[str, float]
    subrate: dict[str, dict[str, float]]

    @model_validator(mode="after")
    def _tkf92_constraint(self) -> "TKF92ParamsJSON":
        if self.insrate >= self.delrate:
            raise ValueError("TKF92 requires insrate < delrate")
        if abs(sum(self.rootprob.values()) - 1.0) > 1e-6:
            raise ValueError("rootprob must sum to 1")
        return self

    def to_jax(self) -> TKF92Params:
        # All conversions happen here; the rest of the codebase only sees TKF92Params.
        ...
```

The TS port silently rescaled `mu` for bad inputs (`cli/evolmoves.ts:52-58`).
The strongly-typed Python loader refuses with a precise error pointing at
the field. Right default for a research tool.

## 13. Numeric-stability invariants encoded in types

```python
def normalize_log_weights(w: Float[Array, "K"]) -> Float[Array, "K"]:
    return w - jax.nn.logsumexp(w)

@jaxtyped(typechecker=typed)
def categorical_sample(key: PRNGKey, log_p: NormLogProb) -> StateIdx:
    ...   # asserts at the boundary that log_p was explicitly normalized
```

Type system flags any traceback step that would feed unnormalized weights
into a categorical sampler.

## 14. Runtime checking strategy

`@jaxtyped(typechecker=beartype.beartype)` does shape and dtype checks only
at function boundaries, only outside JIT tracing (jaxtyping disables itself
inside a traced region). Cost is one Python-level dict lookup per call.

For development:
```python
jax.config.update("jax_check_tracer_leaks", True)
jax.config.update("jax_debug_nans", True)
```

For production benchmarks: `JAXTYPING_DISABLE=1`. Annotations still serve
mypy and pyright; only the runtime guard turns off.

## 15. CI matrix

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

Both runtime modes pass before merge. Catches the case where a `@jaxtyped`
decoration silently masks a real shape bug.

## 16. Bridging Python and TypeScript (staged delivery)

**Stage 1 — correctness.** Port only `smide_forward`, `triad_forward`,
`felsenstein_logprob`. Expose via a long-running Python subprocess that the
Node MCMC kernel talks to via length-prefixed NDJSON over stdin/stdout.
Per-iteration overhead is the only cost; for problems where the DP
dominates, this is a net win even without changing the outer loop. Run the
Tier 2 benchmarks in this configuration to validate parity.

**Stage 2 — throughput.** Reimplement `mcmc_runner` in Python on top of the
Stage-1 kernels, keeping the move logic line-for-line. Run a chain entirely
on one device.

**Stage 3 — parallelism.** `jax.pmap` for independent chains across multiple
GPUs (one chain per device). For Metropolis-coupled MCMC, use
`jax.lax.all_gather` for swap proposals.

## 17. Numerical-correctness CI

`tests/test_parity.py`: load each TS test fixture (existing `__data__`
files), run both the TS reference (via `npx tsx`) and the JAX port, assert
`|ll_jax − ll_ts| < 1e-5`. Regression net for the port; worth the
engineering cost.

## 18. Risks and mitigations

- **Associative-scan numerical precision.** Log-semiring matmul accumulates
  many LSEs. Compare against a hand-rolled sequential scan on toy sizes;
  if precision is insufficient at fp32, switch the scan accumulation to
  fp64 only.
- **Recompilation pressure.** A chain whose tree topology changes every
  iteration would recompile every step. Mitigation: a single
  "max-N-nodes" Felsenstein graph that statically allocates for the largest
  expected tree, with topology changes encoded in runtime
  `children_idx` / `postorder` arrays. Trades a constant-factor compute
  waste for zero recompile.
- **Geometric bin granularity.** 2× worst-case waste per axis →
  up to 4× wasted DP cells. If this matters, refine to factor √2; don't
  over-refine.
- **What types won't catch.** The semantic value range of
  `PaddedSymbols ∈ {0, 1, 2}` isn't enforced by `Int[Array, "Tbin"]`; add an
  `assert_value_range` helper used at debug-mode boundaries. Branch-length
  quantization for the matrix-exponential cache is similarly out of scope
  for the type system.

## 19. Reference signature index

```python
def make_smide_hmm(params: TKF92Params, branch_length: BranchLength) -> SmideHMM: ...
def make_triad_hmm(params: TKF92Params, l1: BranchLength, l2: BranchLength) -> TriadHMM: ...

@jaxtyped(typechecker=typed)
@eqx.filter_jit
def smide_forward(
    x: PaddedProfile, y: PaddedProfile, hmm: SmideHMM, env: Envelope,
) -> tuple[Float[Array, "{x.bin_size} {y.bin_size} 3"], LogLikelihood]: ...

@jaxtyped(typechecker=typed)
def smide_traceback(
    fwd: Float[Array, "Lx Ly 3"], hmm: SmideHMM, env: Envelope, key: PRNGKey,
) -> tuple[Int[Array, "Lpath"], SeqLen, NormLogProb]: ...

@jaxtyped(typechecker=typed)
@eqx.filter_jit
def triad_forward(
    out: PaddedSymbols, T: SeqLen, hmm: TriadHMM,
) -> tuple[Float[Array, "{out.bin_size} 12 12"], LogLikelihood]: ...

@jaxtyped(typechecker=typed)
@eqx.filter_jit
def felsenstein_logprob(
    column_residues: ColumnResidues, valid_col_mask: Bool[Array, "Mcol"],
    topology: TreeTopology, branch_logmat: Float[Array, "Nnodes A A"],
    log_eqm: Float[Array, "A"],
) -> LogLikelihood: ...

@jaxtyped(typechecker=typed)
@eqx.filter_jit
def root_pswm(
    history: HistoryArrays, root: NodeId, params: TKF92Params,
) -> Float[Array, "Lroot A"]: ...
```

`HistoryArrays` is a pure-array bridge (`eqx.Module`) used at the JAX
boundary; the host-side `History` (still mostly Python-side dicts and graph
operations) marshals into it once per likelihood call.
