# Rust port: high-throughput CPU implementation

Status: draft. Companion docs: `experimental-plan.md`, `jax-port.md`.

## 1. Goals and non-goals

**Goal.** A single-binary, dependency-light, high-throughput CPU
implementation. Target use cases:
- Long single-chain runs on workstations without GPUs.
- Embedded use as a library by other phylogenetics tooling.
- Distribution as a Cargo crate.

**Non-goal.** GPU. That is what the JAX port is for.

## 2. Crate layout

```
rust/
  Cargo.toml          [workspace]
  evolmoves-core/     # types + algorithms; no_std + alloc where possible
    src/
      lib.rs
      math.rs         # log_sum_exp (SIMD-aware), expm, hypergeom2F1
      tree.rs         # Tree, Node, BranchKey
      sequence.rs     # Alphabet, AlphabetMapping
      pairalign.rs
      msa.rs
      submat.rs       # RateMatrix trait, Dense, Blocky
      hmm.rs          # PairHMM trait
      smide.rs        # SmideForwardMatrix; SIMD via std::simd
      tkf.rs          # TKF92Joint, TKF92Cond, Triad, TriadGapHmm + TriadGapBlockMatrix
      envelope.rs
      felsenstein.rs
      history.rs      # AddBranch / DeleteBranch / SplitBranch / etc.
      mcmc.rs         # SamplePaths, AlignNodes, AlignSubtree, etc.
      simulator.rs    # forward TKF92 transducer simulation (mirrors ts/simulator.ts)
  evolmoves-cli/      # binary; mirrors ts/cli/evolmoves.ts feature-for-feature
    src/main.rs
  evolmoves-py/       # PyO3 bindings (optional; for Tier-2 analysis notebooks)
  evolmoves-bench/    # criterion benchmarks
```

`evolmoves-core` is `no_std + alloc` so it can be embedded in WASM. The CLI
crate adds `std`, `clap`, `serde_json`, `flate2`, etc.

## 3. Type translations

| TS | Rust |
|---|---|
| `Real` (f64) | `f64` (alias `Real`) |
| `Map<BranchKey, X>` | `IndexMap<(u32, u32), X>` (preserves insertion order; keys are `(min, max)` tuples — no string parsing) |
| `Set<BranchKey>` | `IndexSet<(u32, u32)>` |
| `Set<Node>` | `IndexSet<u32>` |
| `History` | `struct History { tree: BTreeSet<(u32, u32)>, branch_length: BTreeMap<(u32, u32), f64>, seq_len: BTreeMap<u32, u32>, seqs: BTreeMap<u32, Vec<u8>>, pairwise: BTreeMap<(u32, u32), PairwiseAlignment>, node_name: NodeNameMap }` |
| `RandomNumberGenerator` (`() => number`) | `rand::Rng` trait; `rand_xoshiro::Xoshiro256StarStar` is the production default; `rand_mt::Mt64` for parity with TS Mersenne-Twister fixtures |
| Hot-loop `Map<...>` | `Vec<X>` indexed by interned `u32` IDs (see §4) |
| Throw + try/catch | `Result<T, MoveError>` — no exceptions; the MCMC runner explicitly handles each error variant |

## 4. Performance: differences from the TS reference

The TS code is correctness-first. Rust keeps correctness while removing
several allocations and indirections that are hot-path:

1. **Intern `Node` and `BranchKey` to dense `u32`.** Replace
   `Map<Node, X>` with `Vec<X>` of size `n_nodes`. `BranchKey` is
   `(u32, u32)` (canonical, smaller first); an interned dense
   `BranchId: u32` indexes `Vec`s. **Biggest single win.**
2. **Reuse DP buffers.** `SmideForwardMatrix` allocates `Lx × Ly × 3` per
   call. In Rust, hold a thread-local `Vec<f64>` resized to the bin size
   and reused across thousands of calls. The same applies to
   `TriadGapBlockMatrix` (the smaller `(d_max+1) × (s_max+1) × K` 3D buffer
   for the triad gap subgraph DP, with `K ∈ {9, 11}` depending on anchor
   set): allocate once per `(X, Y)` anchor pair per
   `\samplemidpointalignprob` call, fill over the maximum `(d, s)` seen in
   that bucket, then read back for each gap block.
3. **SIMD log-sum-exp.** AVX2/NEON 4-wide via `std::simd`; stream over the
   inner `j` loop. The TS code repeatedly builds `Array(n).fill(-Infinity)`
   — in Rust we keep one buffer and `slice.fill(f64::NEG_INFINITY)`.
4. **Branch-matrix expm cache.** `BranchMatrixLogExponentials` is rebuilt
   on every likelihood call (`mcmc.ts:763`). Cache by
   `(branch_id, branch_length_quantized)` with eviction on history mutation.
   Saves the dominant cost for small alphabets too.
5. **Scratch envelope.** `BandedEnvelope` builds a closure in TS; in Rust
   make it `struct Envelope { bx: u32, by: u32, mask: BitVec }` with O(1)
   `visits()` and one contiguous bitset. Reused across calls.
6. **Stack-allocated small alphabets.** For DNA (`A=4`), use `[f64; 4]`
   everywhere instead of `Vec<f64>`. Generic over `const A: usize` where it
   helps; specialized to 4 and 20 for the public API.
7. **Specialized triad gap DP.** Like the SMIDE kernel, the triad gap-block
   2D Forward (`tkf.rs: TriadGapBlockMatrix`) deserves a dedicated
   implementation rather than reusing a generic Pair HMM Forward. Reasons:
   (a) the dummy alphabet eliminates emission lookups and PSWM
   multiplications from the inner loop; (b) the state set is small
   (≤ 11) and the state types are known statically (no M-type), so the
   per-cell update specializes to two cheap LSE-of-row-products; (c) the
   bucket-keyed reuse pattern (one DP fill per `(X, Y)` per
   align-prob call, sized to the max `(d, s)` in that bucket) is cleanly
   expressed when the kernel owns its own scratch buffer. The TS
   reference implementation in `tkf.ts: TriadGapBlockMatrix` does the DP
   straightforwardly and is a faithful starting point for the Rust port,
   but the port should layer on the bucket cache and the specialized
   inner loop.

## 5. Critical equivalence tests

Every Rust port of a TS function gets a parity test against the TS reference
output:
- Generate `1000` random small histories from a deterministic seed using
  the simulator (Tier 1.1 in the experimental plan).
- For each, dump `History` to JSON; run the TS function via a small Node
  script; capture output.
- Rust test reads the same JSON, runs Rust, asserts equivalence.

Tolerances: `|x_rs − x_ts| < 1e-9` for deterministic functions, `< 1e-6`
for log-likelihoods (logsumexp ordering can flip ULPs).

Reuse the existing `__tests__/__data__/*.stk` and `lg.json` fixtures
verbatim.

## 6. Concurrency model

- Single chain, single thread for the inner DP (CPU-bound and contiguous;
  threading the inner loop costs more than it saves below `L ≈ 10000`).
- Multiple chains in parallel via `rayon::join` — one chain per OS thread,
  no shared mutable state. The runner orchestrates and joins traces.
- For Metropolis-coupled MCMC, use `crossbeam::channel` for swap proposals
  between chain threads.

## 7. Public API: CLI parity

The Rust CLI reads the same `model.json` and Stockholm formats and accepts
the same flags as `ts/cli/evolmoves.ts`. Output bytes should be byte-
identical for deterministic seeds (modulo log-likelihood precision noted
in §5).

A second binary `evolmoves-simulate` (mirrors the planned
`ts/simulator.ts`) emits a Stockholm history given
`(tree.newick, model.json, --seed N, --root-length-mean M)`. This is the
fastest way to feed the Tier 2 benchmark sweeps.

## 8. Risks

- **`expm` for arbitrary rate matrices.** The TS code uses `mathjs`. Rust
  has `nalgebra`'s eigendecomposition. For symmetric reversible Q,
  eigendecomp is stable. For non-reversible models, use Padé scaling +
  squaring; `nalgebra` doesn't ship this directly, so vendor a small
  implementation (well-trodden — Higham 2005). Validate against the TS
  reference matrix exponent on the LG matrix.
- **Mersenne-Twister parity with TS tests.** TS uses `mersennetwister`
  (Matsumoto–Nishimura). `rand_mt::Mt64` should match for the same
  seed/byte stream; verify on a shared trace before assuming equivalence.
  If parity is unattainable, fall back to fixture-based testing where the
  TS reference produces a JSON of expected outputs and Rust consumes them
  rather than re-rolling random numbers.
- **`Map` iteration order.** The TS code occasionally relies on insertion
  order (e.g., iterating `history.pairwise`). Use `IndexMap` / `IndexSet`,
  not `HashMap` / `HashSet`, in hot paths to keep determinism.
- **Mathematica-only bits.** `doc/mathematica/` has analytical
  derivations (e.g. `hypergeom2F1`) used by the TS code. The Rust port
  needs an audited port of `hypergeom2F1` against the Mathematica reference
  values; pin known test vectors.

## 9. Suggested order of execution

Tier-by-tier mirror of the TS layering:
1. `math.rs` (with `hypergeom2F1` + parity test against Mathematica).
2. `tree.rs`, `sequence.rs`, `pairalign.rs`, `msa.rs`, `submat.rs`. All
   structural; equivalence-tested against TS.
3. `hmm.rs`, `smide.rs`, `envelope.rs`. The first numerically interesting
   modules; equivalence-tested on the existing fixtures.
4. `tkf.rs` (including `TriadGapHmm` + `TriadGapBlockMatrix`),
   `felsenstein.rs`. Validate against the TS test outputs and (separately)
   against the JAX port if it lands first. For `TriadGapBlockMatrix`
   specifically, parity-test against the TS reference on a randomly chosen
   set of `(triad branch lengths, anchor set, X, Y, d, s)` tuples.
5. `history.rs`. Mostly bookkeeping; the `BuildMSA` order matters.
6. `mcmc.rs`. Each move ported with a per-move equivalence test that runs
   identical RNG draws against the TS implementation.
7. `simulator.rs`. Mirror of `ts/simulator.ts` once that exists.
8. `evolmoves-cli`. Last, after the kernel is parity-validated.
