# Rust port: WASM-first CPU acceleration tier

Status: draft (revised 2026-06-04).  Companion docs:
`experimental-plan.md`, `jax-port.md`, `webgpu-port.md`.

## 1. Goals and non-goals

**Tier in the reference-algorithm hierarchy.**  Per the project's
reference-algorithm standard, four implementations coexist by design,
each with a distinct role — they are complementary, not redundant:

| Tier | Role | Audience |
|---|---|---|
| **TS** | Primary correctness reference; runs everywhere; the read-and-port-from source | JS ecosystem users, browser default, researchers |
| **JAX** | Differentiable training, batch jobs on TPU / Apple Silicon, gradient-based analyses | Researchers running parameter learning |
| **Rust → WASM + native CPU** (this plan) | Faster CPU than V8 from TS; **universal CPU fallback in browsers without WebGPU**; future native CLI / server / library | Web UIs that can't use GPU; production users; embedders |
| **WGSL / WebGPU** (separate plan: `webgpu-port.md`) | GPU acceleration via the same shader source from TS, Node, **and Rust** (`wgpu` crate) | Browser GPU users, server GPU users, Rust host calling WGSL |

The global "reference algorithm" standard lists JAX first.  EvolMoves
overrides that — see `CLAUDE.md` §"Implementation tier hierarchy".
For this project the **TypeScript implementation is the definitive
correctness reference**.  Rust validates against TS; WGSL validates
against TS (and Rust); JAX is an optional research/extensibility
port, not on the critical correctness path.

**Immediate goal (this plan):** WASM-acceleration callable from TS so
the same MCMC kernel runs faster everywhere — in-browser, in Node, in
diagnostic / benchmark scripts — without any user-facing config
change.  The hot inner kernels (Felsenstein pruning, SMIDE 2D
Forward, Triad 1D Forward, Triad gap-block 2D Forward) replace their
TS implementations with WASM calls; everything else stays TS.

**Eventual goal:** native CLI / library, sharing the same crate.
Subby's pattern (`~/subby/subby/wasm/`) shows this can be a single
Cargo crate with `crate-type = ["cdylib", "rlib"]` — the same Rust
source compiles to WASM and to native via different cargo invocations.
**The CLI is a downstream consumer, not the headline.**

**GPU.**  Rust does not implement its own GPU kernels.  Instead, the
Rust crate **dispatches the same WGSL shaders** that the WebGPU port
defines, via the `wgpu` crate, when running natively with GPU access.
The "Rust doesn't play well with GPU" assumption is outdated: modern
Rust+GPU means *Rust host calling WGSL shaders*, not Rust-native CUDA
kernels.  See `webgpu-port.md` §3 for the cross-host story.

## 2. What to port first (kernel priorities)

The four numerical inner loops dominate per-sample wall-clock once
non-numerical overhead is removed (see §3 on the current TS profile).
**Port these first**, in this order, before tackling the higher-level
machinery (history bookkeeping, MCMC moves, simulators, CLI):

1. **SMIDE Forward DP** — `SmideForwardMatrix` in `ts/smide.ts`.
   Innermost 2D DP, `O(L_x · L_y · 5 states)` per call, invoked once
   per branch by `AlignNodes`, `SplitAndAlign`, and by extension every
   AS/PGA/PG move.  Inputs: padded log-profile pair (`x`, `y` in
   log-space), a log-form transition matrix, an envelope mask, and the
   precomputed log-emission helpers (`logSub`, `logIns`, `logDel`,
   `logOdds`, `xOdds`, `logInsTotal`, `logDelTotal`).  Outputs: the
   internal forward matrix `logF[Lx][Ly][3]` and the total
   `getLogForward() = logF[Lx][Ly][E] + logDelTotal + logInsTotal`.
   The internal matrix already uses the **odds-ratio emission
   convention** (match cells store `e_M / (e_D · e_I)`; insert/delete
   cells have no internal emission; the row/column totals are added
   once at the end).  The Rust port must reproduce this convention
   bit-for-bit.
   - Companion port: `SmideForwardMatrix.traceback`.  Stochastic
     traceback returns a `StatePath` and its `logProb`.  Follow-on
     to the Forward fill; not strictly hotter, but needed to make
     the kernel useful inside the MCMC moves.
2. **Triad HMM transition-matrix construction** — `TriadHMM`
   constructor in `ts/tkf.ts`.  Runs once per branch length pair
   `(ellY, ellZ)` and feeds both the triad DP and the triad gap-block
   DP.  **13 states** (`SS, sI, MM, mI, MD, IM, iI, ID, Ds, Dm, Di,
   Dd, EE`).
   The matrix is constructed **directly in log space**: build TKF91
   joint matrix at `ellY` and TKF91 conditional WFST at `ellZ` via
   `buildTKF91JointMatrixLog` and `buildTKF91CondMatrixLog`, take the
   13×13 log-sum (`Rule 3`) / pass-through (`Rules 2 and 4`) product,
   then apply the boundary-preserving `r`-correction: every non-zero
   TKF91 self-loop on a non-terminal state `i` becomes
   `logsumexp(log r, log(1-r) + logTKF91[i][i])`; every off-diagonal
   transition is scaled by `(1-r)`.  Each construction does an
   `O(N_states²) = O(169)` pass plus the r-correction; not a per-cell
   inner loop but called once per branch length.
3. **Triad gap-block 2D Forward** — `TriadGapBlockMatrix` in
   `ts/tkf.ts`, built from `buildTriadGapHMM`.  Used by
   `logSampledMidpointAlignProb` for two factors:
   - numerator anchor set `{MM, MD, IM, ID}`: K=9 (7 gap states +
     S^gap + E^gap; ID is itself an anchor so no Schur elimination);
   - denominator anchor set `{MM}`: K=11 (9 gap states + S^gap +
     E^gap; ID Schur-eliminated by `TriadElim`).
   Same DP shape as SMIDE Forward but a smaller state set and a
   dummy alphabet (no PSWM lookups).  Reusable per `(X, Y)` anchor
   pair: fill once over the maximum `(d, s)` seen in that bucket,
   then O(1) per-block lookup via `TriadGapBlockMatrix.getLogProb(d,
   s)`.
4. **Felsenstein pruning** — `ColumnLogProfile`, `ColumnLogProb`,
   `logRootProfile`, `logHistoryRootPSWM` in `ts/felsenstein.ts`,
   built on `computeFelsensteinMatrix` and
   `precomputeFelsensteinParams`.  Tree-postorder DP per column;
   vectorisable across MSA columns.  `precomputeFelsensteinParams`
   currently caches `BranchMatrixLogExponentials` (elementwise
   `log(expm(Q·ℓ))`) and the inverted observation map per call.

The remaining algorithms (`SamplePaths`, `AlignNodes`,
`SplitAndAlign`, `AlignSubtree`, `PruneGraftAlign`, `PruneGraft`, the
simulator, the runner, replica-MC³) sit on top of these four kernels
and should be ported only after the kernels are parity-validated.

## 3. Where the wall-clock actually is (June 2026 profile)

A CPU profile of a 4-leaf workload (`/tmp/mcmc.cpuprofile`) showed
that **roughly 40 % of MCMC wall-clock is in tree-traversal
helpers**, not in the numerical DPs:

| Helper | Approx. share | Cause |
|---|---|---|
| `parseBranch` | ~22 % | Splits the canonical-form `"min,max"` BranchKey string on every call.  Called from `Children`, `Parent`, `Descendants`, `SubtreeRoot`, `BuildMSA`, and the Felsenstein postorder. |
| `buildDirectedMap` | ~16 % | Eager full-tree BFS rebuilt every call (no memoisation).  `Children` is `buildDirectedMap(...).get(n) ?? []`, so every `Children` call is `O(|T|)`. |
| `Children` (excl. `buildDirectedMap`) | ~2 % | Map lookup overhead. |

The four numerical kernels above account for the remaining ~25 % of
wall-clock at this small-tree workload (the balance is allocator
churn, history bookkeeping, and small-array ops).

The user is in the middle of a TS-only refactor to flatten this:
`BranchKey: string` is being packed into `BranchKey: number` (a
`u64`-encoded `(min, max)` pair via a 32-bit-shift packer), and
`buildDirectedMap` is being memoised against a topology version
counter.  These changes do **not affect the Rust/JAX port surface** —
they change only the TS-internal representation of `Tree`,
`BranchLengthMap`, and `History`, and they leave every
function-public-API in the cross-reference index unchanged.

**Implication for the Rust port.**  At small-tree workloads, a Rust
SMIDE-Forward kernel by itself (with the TS overhead unchanged) saves
only ~15 % of wall-clock.  Most of the win is on the TS side and
happens before the Rust port lands.  But:

- The TS tree-traversal overhead scales as `O(n_moves · |T|)`
  regardless of sequence length, while the four numerical kernels
  scale as `O(L²)` (SMIDE / gap-block) or `O(M · |T| · A²)`
  (Felsenstein).  At protein-scale sequence lengths (`L ≳ 300`,
  `M ≳ 500`, `|T| ≲ 30`), the numerical kernels become the dominant
  cost and a Rust port becomes the dominant lever.
- The Rust port doesn't have the TS string-keyed-BranchKey overhead
  built in.  We pack BranchKey to `(u32, u32)` from day 1 (§4); no
  intermediate "string BranchKey" generation is needed.
- The user's tree-traversal TS fix and the Rust kernel ports are
  independent and parallel-tractable.

## 4. Crate layout

**Single crate, dual target** — copying subby's pattern verbatim
(`~/subby/subby/wasm/Cargo.toml`).  Avoid a workspace until split
publication, split dependency graphs, or split GPU host code
demands one.  The same `.rs` source compiles to WASM via
`wasm-pack build --target nodejs` (the Node TS loader uses `require()`;
see the build-commands section below) and to native via `cargo build
--release`.

```
rust/
  Cargo.toml          # crate-type = ["cdylib", "rlib"]; wasm-bindgen behind a feature
  README.md
  src/
    lib.rs            # High-level API + wasm_api module (#[wasm_bindgen]
                      #   wrappers).  Contains both stateless free functions
                      #   and stateful structs.  Subby's pattern: per-kernel
                      #   functions for one-shot calls, EvolmovesSmideForward /
                      #   EvolmovesFelsenstein structs for amortised multi-query
                      #   workflows (e.g. AlignSubtree calls Forward.fill once
                      #   then traces back many times from the same matrix).
    math.rs           # log_sum_exp, log1mexp, expm, hypergeom2F1.
                      # No third-party numerical dep (in-tree, per subby).
    tree.rs           # Topology as a flat parent-index array; never a Tree<Node> object
    sequence.rs       # Alphabet, AlphabetMapping
    pairalign.rs
    msa.rs
    submat.rs         # RateMatrix trait, Dense, Blocky.  Eigendecomposition in-tree
                      # (subby has a 200-line in-tree QR; the WASM-size argument
                      # for in-tree numerics applies here too).
    hmm.rs            # PairHMM trait, gap-prob helpers, alignment traceback
    smide.rs          # SmideForwardMatrix (§2.1 hot kernel); SIMD via std::simd
    tkf.rs            # ComputeTKFProbs, TKF92JointPairHMM, TriadHMM (13-state),
                      # buildTKF91*MatrixLog, buildTriadGapHMM, TriadGapBlockMatrix
    envelope.rs       # FullEnvelope, AlignmentBandedEnvelope, LocalAlignmentEnvelope
    felsenstein.rs    # computeFelsensteinMatrix, ColumnLogProfile, ColumnLogProb,
                      # logRootProfile, logHistoryRootPSWM
    history.rs        # AddBranch / DeleteBranch / SplitBranch / MergeBranches /
                      # MakeSubtree / MakePairGuide / BuildMSA
    mcmc.rs           # SamplePaths, SampleMidpoint, AlignNodes, SplitAndAlign,
                      # AlignSubtree, PruneGraftAlign, PruneGraft,
                      # makeTKFLogLikelihood, makeTKFLogLikelihoodComponents
    simulator.rs      # forward TKF92 transducer simulation (mirrors ts/simulator.ts)
    replica.rs        # MC³ ladder + swap criterion (mirrors ts/replica-mcmc.ts)
  examples/
    check_smide.rs    # External test driver: parse JSON fixture from stdin,
                      #   run a kernel, print result for diff against TS oracle.
                      #   Pattern from ~/machineboss/t/rust/check_tkf92_triad.py.
    cli.rs            # Native CLI binary (downstream consumer; see §9).
  tests/              # cargo test: inline property tests (subby's pattern) +
                      # JSON-fixture parity tests against TS reference.
  benches/            # criterion benchmarks (§10).
```

```toml
[package]
name = "evolmoves"
version = "0.1.0"
edition = "2021"

[lib]
crate-type = ["cdylib", "rlib"]

[features]
default = []
wasm = ["dep:wasm-bindgen", "dep:js-sys"]
gpu  = ["dep:wgpu"]           # opt-in: enables Rust host dispatching WGSL kernels

[dependencies]
wasm-bindgen = { version = "0.2", optional = true }
js-sys       = { version = "0.3", optional = true }
wgpu         = { version = "*",   optional = true }
serde        = { version = "1.0", features = ["derive"] }
serde_json   = "1.0"           # only for fixture-driven equivalence tests

[profile.release]
opt-level = "s"   # size — matters for .wasm
lto       = true
```

Builds:
- WASM:    `wasm-pack build rust --target nodejs --features wasm`
  (out-dir = `rust/pkg`, gitignored.  **Must be `--target nodejs`**, NOT
  `--target web`: the TS loader `ts/wasm/*-wasm.ts` uses CommonJS `require()`
  on `rust/pkg/evolmoves.js`; a `--target web` build emits an ESM module that
  `require()` cannot load → silent "WASM module not available" + TS fallback.)
- Native:  `cargo build --release` (no GPU)  /  `--features gpu` (with wgpu)
- CLI:     `cargo build --release --example cli` (downstream of the lib)

**No third-party numerical crate dependencies in the core.**  Subby
gets by with zero (no `ndarray`, no `nalgebra`, no `rayon`); the
Jacobi eigendecomposition and Lanczos gamma function are in-tree.
This keeps `.wasm` small (subby ships at ~250 KB gzipped).  Add
mature crates (`faer`, `nalgebra-lapack`) only when measured WASM
size loss is acceptable for the speedup gained.

**No `evolmoves-core` / `evolmoves-wasm` / `evolmoves-cli` split.**
That's premature workspace plumbing.  Subby validates the single-crate
form even at ~5.7k LOC with both WASM and native targets, multiple
public APIs, and inline tests.

## 5. Cross-implementation consistency tests

EvolMoves's reference-algorithm standard demands a **three-way diff**
across TS, Rust+WASM, and WGSL (see `webgpu-port.md`) for every kernel.
The TS implementation is the correctness reference (it implements every
algorithm in the LaTeX spec).  Rust validates against TS at f64
precision; WGSL validates against both TS and Rust at f32 precision.

Subby's Rust port has only inline property tests (no automated
TS↔Rust diff).  Machineboss has codegen-emit + diff at `atol=1e-12`
via `cargo build --example check` + parse stdout.  **EvolMoves
should do better** — full three-way fixture parity, automated, in CI.

### Test architecture

Per kernel, one JSON fixture pack (e.g.
`experiments/oracle/smide_forward_*.json`) is generated once from TS,
frozen in the repo, and read by three runners:

1. **TS Jest** — current `_stat_*.test.ts` framework.  Reads fixture,
   runs the TS reference, asserts the recorded outputs.
2. **Rust `cargo test`** — reads the same JSON via `serde_json`,
   runs the Rust port, asserts against the recorded outputs at
   `atol=1e-12` (f64 vs f64).  Also runs against the externally-driven
   check pattern (`cargo build --example check_smide` + Node script
   parses stdout + diffs) for end-to-end smoke.
3. **WGSL runner** — Playwright in Chromium for browser dispatch and
   `node --experimental-webgpu` for native; both read the same JSON,
   dispatch WGSL, compare to fixture at f32-appropriate tolerance.
   See `webgpu-port.md` §4.

Reuse the existing `ts/__tests__/__data__/*.stk` fixtures and the
`lg.json` rate matrix verbatim, plus the **Machine Boss-derived Rust
oracle** under `experiments/oracle/rust-oracle/` (codegen'd exact-LSE
Forward binaries for `tree_AB_unary_id`, `tree_AB_binary_jc`,
`tree_AB_dna_jc`, `tree_ABC_binary_jc`) which already bind TS log-Z
to ~1e-9.

### Tolerances per kernel class

| Kernel | TS↔Rust tol (f64) | TS↔WGSL tol (f32) | Notes |
|---|---|---|---|
| SMIDE Forward log-Z | `< 1e-9` | `< 1e-3` | LSE ordering ULPs vs f32 + log-rescale |
| Triad transition matrix entry | `< 1e-9` | `< 1e-4` | Pure formula reads + log-sum-exp r-correction |
| Triad gap-block log-Z | `< 1e-9` | `< 1e-3` | Same DP shape as SMIDE, smaller K |
| Felsenstein column log-Prob | `< 1e-9` | `< 1e-3` | Postorder LSE accumulation; large MSAs amplify ULP drift |
| Boss-oracle exact log-Z | `< 1e-9` | `< 1e-3` | Machine Boss codegen reference |
| Deterministic helpers (parseBranch, postorder, BuildMSA) | bit-equal | n/a (no GPU port) | Integer logic |

The f32 WGSL tolerance is realistic per machineboss
`docs/webgpu.md:309` ("~0.5" for Forward with logsumexp accumulation
in f32 over large state spaces).  For DB-sensitive M-H acceptance
where 1e-4 errors compound across thousands of proposals, the
**Rust+WASM CPU path is the production path; WGSL is the fast path
for proposal-density evaluation only**.  Document this split.

## 6. Type translations

| TS | Rust |
|---|---|
| `Real` (= TS `number` = f64) | `f64` (alias `Real`) |
| `Node = Integer` | `u32` (interned dense; see §7) |
| `BranchKey = string` (canonical `"min,max"`) | `BranchKey` = `u64` packed as `((min as u64) << 32) \| (max as u64)`.  Free `Hash` and `Eq`; no string parsing. |
| `Tree = Set<BranchKey>` | `FxHashSet<BranchKey>` (`rustc_hash::FxHashSet`) plus an eagerly-maintained directed adjacency cache `Vec<Vec<u32>>` indexed by parent node id |
| `BranchLengthMap = Map<BranchKey, Real>` | `FxHashMap<BranchKey, f64>` |
| `Map<Node, X>` | `Vec<X>` of size `n_nodes`, indexed by interned `u32` |
| `Set<Node>` | `FxHashSet<u32>` or `BitSet<u32>` (chosen per use site) |
| `History` | `struct History { tree: FxHashSet<u64>, branch_length: FxHashMap<u64, f64>, seq_len: FxHashMap<u32, u32>, seqs: FxHashMap<u32, Vec<u8>>, pairwise: FxHashMap<u64, PairwiseAlignment>, node_name: NodeNameMap, directed_cache: DirectedCache }` |
| `TriadHMM` (13 states) | `struct TriadHMM { t_log: [[f64; 13]; 13] }` (stack-allocated; no heap) |
| `TKF92Params` | `struct TKF92Params { sub: Box<dyn RateMatrix>, indel: TKF92IndelParams, temperature_sub: f64, temperature_indel: f64 }` |
| `TKFProbs` | `struct TKFProbs { alpha, beta, gamma, kappa, nu: f64, log_alpha, log_1m_alpha, log_beta, log_1m_beta, log_gamma, log_1m_gamma: f64, alphabet, pi, exp_qt }` |
| `RandomNumberGenerator` (`() => number`) | `rand::Rng` trait; `rand_xoshiro::Xoshiro256StarStar` is the production default; `rand_mt::Mt64` for parity with TS Mersenne-Twister fixtures (see §11) |
| Throw + try/catch | `Result<T, MoveError>` — no exceptions; the MCMC runner explicitly handles each error variant (`NoTracebackPathError`, `InvalidHistoryError`, `NaN` guards) |

Triad state counts (matching the current TS spec):
- Triad HMM: 13 states (enum `TriadStateIndex { SS, sI, MM, mI, MD,
  IM, iI, ID, Ds, Dm, Di, Dd, EE }`; `NUM_STATES = 13`).
- `TriadGapHMM`: 9 states for the numerator anchor set (ID kept as
  anchor) and 11 for the denominator anchor set (after `TriadElim`
  removes ID).
- The TS reference also used to ship a 14-state triad and a separate
  6-state conditional pair HMM with a `J` pre-immortal-link state;
  those forms were dropped in June 2026 and shouldn't appear in the
  Rust port.

## 7. Performance: differences from the TS reference

The TS code is correctness-first; the Rust port keeps correctness
while removing allocations and indirections that are hot-path:

1. **Intern `Node` and `BranchKey`.**  `Node` is a dense `u32`;
   `BranchKey` is a packed `u64`.  `Vec<X>` of size `n_nodes` replaces
   `HashMap<Node, X>` everywhere in hot loops.  **The biggest single
   win.**  Eliminates the `parseBranch`/`buildDirectedMap` hot path
   that dominates the TS profile (§3).
2. **Eager directed-adjacency cache.**  `History` holds a
   `DirectedCache { adj: Vec<Vec<u32>>, parent: Vec<i64>, postorder:
   Vec<u32>, version: u64 }` updated in-place by every history-
   mutating operation (`AddBranch`, `DeleteBranch`, `SplitBranch`,
   `MergeBranches`).  `Children(n)` becomes one array-of-Vec
   dereference.  `Parent(n)`, `Descendants(n)`, `postorder()` all
   read from the cache.
3. **Reuse DP buffers.**  `SmideForwardMatrix` allocates
   `Lx · Ly · 3` log-floats per call in TS.  In Rust, hold a thread-
   local `Vec<f64>` resized to the geometric bin size and reused
   across thousands of calls.  Same for `TriadGapBlockMatrix`: a
   `(d_max+1) · (s_max+1) · K` 3D buffer (`K ∈ {9, 11}`) allocated
   once per `(X, Y)` anchor pair per `logSampledMidpointAlignProb`
   call, filled over the maximum `(d, s)` seen in that bucket, then
   read back for each gap block.
4. **SIMD log-sum-exp.**  AVX2/NEON 4-wide via `std::simd`; stream
   over the inner `j` loop.  The TS code repeatedly builds
   `Array(n).fill(-Infinity)`; in Rust we keep one buffer and
   `slice.fill(f64::NEG_INFINITY)`.
5. **Branch-matrix expm cache.**  `BranchMatrixLogExponentials` is
   rebuilt on every likelihood call in TS
   (`precomputeFelsensteinParams` allocates a fresh map).  Cache by
   `(branch_id, branch_length_quantized)` with eviction on history
   mutation.  Saves the dominant cost for small alphabets too.
6. **Scratch envelope.**  `AlignmentBandedEnvelope` builds a closure
   in TS; in Rust make it `struct Envelope { bx: u32, by: u32, mask:
   BitVec }` with O(1) `visits()` and one contiguous bitset.  Reused
   across calls.
7. **Stack-allocated small alphabets.**  For DNA (`A=4`), use `[f64;
   4]` everywhere instead of `Vec<f64>`.  Generic over `const A:
   usize` where it helps; specialised to 4 and 20 for the public
   API.  For the Felsenstein matrix exponential `expm(Q · ℓ)`,
   binary/JC (A=2), DNA (A=4), and protein (A=20) all fit in
   `[f64; A·A]` on the stack.
8. **Specialised triad gap DP.**  Like the SMIDE kernel, the triad
   gap-block 2D Forward (`tkf.rs: TriadGapBlockMatrix`) deserves a
   dedicated implementation rather than reusing a generic Pair HMM
   Forward.  Reasons: (a) the dummy alphabet eliminates emission
   lookups and PSWM multiplications from the inner loop; (b) the
   state set is small (`≤ 11`) and the state types are known
   statically (no M-type, because MM is always an anchor), so the
   per-cell update specialises to two cheap LSE-of-row-products plus
   an E^gap collector; (c) the bucket-keyed reuse pattern (one DP
   fill per `(X, Y)` per align-prob call, sized to the max `(d, s)`
   in that bucket) is cleanly expressed when the kernel owns its own
   scratch buffer.  The TS reference in `tkf.ts: TriadGapBlockMatrix`
   already does the DP straightforwardly and is a faithful starting
   point for the Rust port; the port should layer on the bucket
   cache and the specialised inner loop.
9. **Log-space construction throughout.**  Every Pair-HMM and Triad
   HMM transition matrix is now stored in log space in TS (commit
   `bfd13cf`, "Refactor all Pair-HMMs to log-space storage", May
   2026).  The Rust port follows the same convention: `t_log:
   [[f64; N]; N]`, never a real-space transition matrix in
   production.  Critical for extreme branch lengths where individual
   matrix entries underflow in real-space float64 but are
   representable in log.  See `doc/tex/main.tex` §"Calculations in
   log space" for the threshold analysis (`(μ - λ) · t < 1e-6`
   triggers the two-term Taylor regime for γ, recently fixed in
   commit `3113111`).

## 8. Concurrency model

- Single chain, single thread for the inner DP (CPU-bound and
  contiguous; threading the inner loop costs more than it saves below
  `L ≈ 10000`).
- Multiple chains in parallel via `rayon::join` — one chain per OS
  thread, no shared mutable state.  The runner orchestrates and joins
  traces.
- For Metropolis-coupled MCMC (replica-MC³, mirrors
  `ts/replica-mcmc.ts`), use `crossbeam::channel` for swap proposals
  between chain threads.  The two-component swap criterion needs the
  untempered indel and substitution likelihood components computed
  per-chain; cache them on each chain's `LikelihoodCache` keyed on
  history version.

## 9. Public API: WASM-callable + future native CLI

### 9.1 WASM-callable API (immediate goal)

The primary deliverable is a `#[wasm_bindgen]` module that TS can
import and call.  Per subby's `~/subby/subby/wasm/src/lib.rs` pattern,
there are two granularities:

**Per-kernel stateless free functions** for one-shot calls.  Example:

```rust
#[wasm_bindgen]
pub fn smide_log_forward(
    x_log_profile: &[f64],   // (Lx * A) row-major
    y_log_profile: &[f64],   // (Ly * A) row-major
    trans_log:     &[f64],   // (5 * 5)
    envelope_mask: &[u8],    // (Lx+1) * (Ly+1)
    lx: usize, ly: usize, a: usize,
) -> f64 { /* fill + return logZ */ }
```

**Stateful structs** for amortised multi-query workflows (AlignSubtree
runs many tracebacks from one Forward fill; Felsenstein root-PSWM
reuses column profiles across many AlignNodes calls).  Example:

```rust
#[wasm_bindgen]
pub struct EvolmovesSmideForward { /* private */ }

#[wasm_bindgen]
impl EvolmovesSmideForward {
    pub fn fill(
        x_log_profile: &[f64], y_log_profile: &[f64],
        trans_log: &[f64], envelope_mask: &[u8],
        lx: usize, ly: usize, a: usize,
    ) -> Self { /* ... */ }

    pub fn get_log_forward(&self) -> f64 { /* ... */ }
    pub fn traceback(&self, seed: u32) -> JsValue {
        /* returns { path: Uint32Array, log_prob: f64 } */
    }
}
```

TS calls these via wasm-bindgen's automatic `Float64Array` /
`Int32Array` / `Uint32Array` marshalling.  No NAPI, no Buffer
protocol, no JSON for numerical data.  Subby's TS dispatcher
(`~/subby/subby/webgpu/phylo_wasm.js:50-85`) is the template.

### 9.2 Native CLI (follow-on, not headline)

A `cargo build --release --example cli` binary is a downstream
consumer of the same library API.  When the native CLI exists it
should read the same `model.json` / Stockholm formats and produce
byte-identical output to `ts/cli/evolmoves.ts` for deterministic
seeds.  A `simulate` example binary (mirroring `ts/simulator.ts`)
is similarly downstream.

Until the immediate WASM-acceleration goal is met, the CLI is
**deferred**.  TS already has a working CLI; duplicating it in Rust
adds maintenance burden without speeding up the MCMC inner loop.

## 10. Benchmarks (tagged by machine architecture)

Per the reference-algorithm standard, benchmarks must be tagged by
machine architecture and reported with tables and plots.

`benches/` (Criterion benches in the single crate) covers:
- Single-call kernel cost for each of the four §2 kernels at
  geometric sequence/MSA bin sizes `8, 16, 32, 64, 128, 256, 512,
  1024, 2048`.
- One end-to-end MCMC sweep at the four protein/DNA, balanced/
  unbalanced fixture sizes from `__tests__/__data__/`.

Tagging:
- `target.cpu` (e.g. `x86_64-v3`, `aarch64-apple-m`).
- `git rev-parse HEAD`.
- `RUSTFLAGS` (especially `-C target-cpu=...` and
  `-C target-feature=+avx2`).

Output format: a `criterion-cmp.json` per run, post-processed into a
markdown table + a matplotlib plot.  Mirror the TS instrumentation
output (`mcmc-runner.ts` already emits per-thinning sequence lengths
and per-move wall-clock stats — see commit `96b47ea`).

## 11. Risks

- **`expm` for arbitrary rate matrices.**  The TS code uses `mathjs`
  for matrix exponentiation.  Rust has `nalgebra`'s
  eigendecomposition.  For symmetric reversible Q, eigendecomp is
  stable.  For non-reversible models, use Padé scaling + squaring;
  `nalgebra` doesn't ship this directly, so vendor a small
  implementation (well-trodden — Higham 2005).  Validate against the
  TS reference matrix exponent on the `lg.json` matrix in
  `ts/__tests__/__data__/`.
- **Mersenne-Twister parity with TS tests.**  TS uses the
  `mersennetwister` npm package (Matsumoto–Nishimura MT19937) as the
  default `seededRNG` (see `ts/rng.ts`).  `rand_mt::Mt64` is a
  different MT variant (64-bit MT19937); it does **not** byte-match
  by default.  Two options:
  (a) Use `rand_mt::Mt19937GenRand32` for parity with the TS package.
  (b) Fall back to fixture-based testing where the TS reference
       produces a JSON of expected outputs and Rust consumes them
       rather than re-rolling random numbers.
  Option (b) is more robust against future RNG-library drift; prefer
  it for the parity test infrastructure.
- **`Map` iteration order.**  The TS code occasionally relies on
  insertion order (e.g., iterating `history.pairwise`).  Use
  `IndexMap` / `IndexSet`, not `HashMap` / `HashSet`, in any hot path
  where insertion-order iteration matters.  `FxHashMap` is unordered;
  audit each callsite.
- **Mathematica-only bits.**  `doc/mathematica/` has analytical
  derivations (e.g. `hypergeom2F1`, used by `mathutil.ts`) used by
  the TS code.  The Rust port needs an audited port of
  `hypergeom2F1` against the Mathematica reference values; pin known
  test vectors.
- **WASM-specific concerns.**  In the WASM build:
  - `wasm-bindgen` boundaries copy data each call.  Pass entire
    histories across the boundary in one call, not per-branch.
  - `f64` arithmetic in WASM matches the IEEE 754 spec, but the
    `expm` path may need to avoid `simd128`-specific intrinsics that
    aren't yet stable in `wasm-bindgen`.
  - No native threads; the multi-chain rayon strategy doesn't apply
    in the browser.  WASM EvolMoves runs single-chain.

## 12. Bug-propagation policy

Per the reference-algorithm standard: when a bug is caught and fixed
in one implementation, add a regression test for it in **all**
implementations.

Concretely, the Rust port must include regression tests for the bugs
recently fixed in TS (and presumably for the equivalent bugs in
JAX/WebGPU when they exist):

| TS commit | Bug | Where to test in Rust |
|---|---|---|
| `3113111` | TKF92 γ catastrophic cancellation at small `(μ-λ)·t` (use two-term Taylor when `(μ-λ)·t < 1e-6`) | `tkf.rs: compute_tkf_probs`, with the same threshold and the same Taylor coefficients |
| `bfd13cf` | Pair-HMMs stored in real-space underflowed transition entries at extreme branch lengths | `tkf.rs: TKF92JointPairHMM`, `TriadHMM`; assert every transition matrix entry is `f64::NEG_INFINITY` or in the representable log range |
| `c25f524` | AlignmentBandedEnvelope connectivity violations | `envelope.rs: AlignmentBandedEnvelope`; reuse the TS regression fixture |
| `16a5a59` | `ComposeTriadPath` J/I ambiguity (produced NaN logHR; auto-rejected silently) | `tkf.rs: compose_triad_path`; NaN guard returns `Result::Err`, not `f64::NAN` |
| `b5a39b0` | NaN in logHR auto-rejected (NaN compares false), causing chain to stick at low-π states | All `*_log_hastings` returners assert `is_finite()` or return `Err` |
| `19807f5` | PG/PGA topology-selection length-correction sign (RJMCMC Jacobian: `ℓ_ln / ℓ_ik`, not the inverse) | `mcmc.rs: prune_graft`, `prune_graft_align` |
| `7a6db4d` | AS rewind passed peel-time composed `phi_ln` to `SplitAndAlign`; LaTeX wants the accumulating `\statepath_{ln}` | `mcmc.rs: align_subtree`, σ-invariance round-trip test |
| `347b32a` | Simulator unary-exactness test was using marginal HMM where joint pair HMM was correct | `simulator.rs`, unary-alphabet exactness regression |

## 13. Suggested order of execution

The order below mirrors the TS layering and prioritises the four §2
kernels.

1. **Math + types**: `math.rs` (with `hypergeom2F1` + parity test
   against Mathematica), `tree.rs` (interned `Node`/`BranchKey` +
   directed cache), `sequence.rs`, `pairalign.rs`, `msa.rs`,
   `submat.rs`.  All structural; equivalence-tested against TS
   fixtures.
2. **Kernel 1 — SMIDE Forward**: `hmm.rs`, `smide.rs`,
   `envelope.rs`.  Equivalence-tested on existing TS fixtures; also
   tested against the Boss-derived Rust oracle for the four
   committed topologies (`tree_AB_unary_id`, `tree_AB_binary_jc`,
   `tree_AB_dna_jc`, `tree_ABC_binary_jc`).
3. **Kernel 2 — TKF92 / Triad transition construction**:
   `tkf.rs` (`ComputeTKFProbs`, `TKF92JointPairHMM`, `TriadHMM`,
   `buildTKF91JointMatrixLog`, `buildTKF91CondMatrixLog`).
4. **Kernel 3 — Triad gap-block 2D Forward**: `tkf.rs`
   (`buildTriadGapHMM`, `TriadGapBlockMatrix`, `logTriadGapBlockProb`).
   Parity-test against the TS reference on a randomly chosen set of
   `(triad branch lengths, anchor set, X, Y, d, s)` tuples.
5. **Kernel 4 — Felsenstein**: `felsenstein.rs`.  Validate against
   the TS test outputs and (separately) against the JAX port if it
   lands first.
6. **History bookkeeping**: `history.rs`.  Mostly bookkeeping; the
   `BuildMSA` order matters.  Test that every TS history-manipulation
   call (`AddBranch`, `DeleteBranch`, `SplitBranch`, `MergeBranches`,
   `MakeSubtree`, `MakePairGuide`, `BuildMSA`) returns a structurally
   identical Rust `History` for the same input.
7. **MCMC moves**: `mcmc.rs`.  Each move ported with a per-move
   equivalence test that runs identical RNG draws against the TS
   implementation (or, once JAX lands, against JAX).  Pay special
   attention to the AS/PGA/PG full-MH log-acceptance ratio
   convention: the move returns the full M-H ratio, and the runner
   accepts directly via `log(u) < log_hr`.  Do **not** re-introduce
   the double-count bug (see CLAUDE.md §"Open issues surfaced by the
   new tests" for the resolved case).
8. **Replica MC³**: `replica.rs` mirroring `ts/replica-mcmc.ts`.
   Two-component swap criterion uses untempered indel and
   substitution components separately, per LaTeX §"Tempered MCMC and
   replica exchange".
9. **Simulator**: `simulator.rs`.  Mirror of `ts/simulator.ts`.
10. **WASM bindings**: `lib.rs` `#[wasm_bindgen]` wrappers.  Per
    subby's pattern these live in the same crate, not a separate
    one.  This is the **primary deliverable** — once the four hot
    kernels are WASM-callable from TS, the immediate goal of the
    port is met.
11. **GPU host (optional)**: with `--features gpu`, add `wgpu`-based
    dispatchers that call the same WGSL shaders defined in
    `webgpu-port.md`.  This gives the native Rust crate a GPU path
    too, sharing the kernel source with browser+Node TS users.
12. **CLI** (downstream of all the above): `examples/cli.rs` and
    `examples/simulate.rs`.  Native-only.  Parity with
    `ts/cli/evolmoves.ts` is nice-to-have but not the headline.

## 14. Open questions

- The TS `BranchKey: string → number` refactor landed 2026-06-04
  (packed `u32 << 26 | u32`, 26 bits per node).  The Rust port should
  use packed `u64` (`u32 << 32 | u32`, 32 bits per node) for
  future-proofing — JS doesn't have native u64, so the FFI marshalling
  converts via two `u32`s or via a `f64` carrying the lower 53 bits.
- The simulator's "myopic" cursor renormalisation (see CLAUDE.md
  §"Implementation Status") is sufficient for prior-predictive checks
  but not for exact-marginal comparisons.  The Rust port should
  replicate the myopic behaviour exactly for fixture parity; an
  improved (path-density-aware) simulator is out of scope for the
  port and tracked separately in `experimental-plan.md`.
- The protein-alphabet TKF92 builder (commit `b33a61b`) adds a
  protein-specific code path.  The Rust port should expose the same
  builder API from `submat.rs`.
- The replica-exchange machinery's true value at scale is still
  open per `MEMORY.md` ("Replica-exchange value provisional pending
  scale tests").  The Rust port carries the machinery for parity but
  doesn't bet on its production importance.
