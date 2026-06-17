# Cheaper column-dedup key flips the column cache to a net win (2026-06-17)

**Question.** The column-result cache (#63) was reverted as a net loss: "the cost
of building the column key ate into the savings" (it hashed a sorted `{id,sym}`
list with FNV-1a + a hex digest, after a tree canonicalisation pass). Can a
cheaper key make column dedup pay off — and does it unlock the DNA case the old
key's cost had excluded?

**What the dedup is.** `felsensteinMSALogLikelihoodAsync` groups identical MSA
columns, runs the (WASM) Felsenstein kernel once per *unique* column, and
re-weights by multiplicity. The substitution likelihood is `Σ_cols
ColumnLogProb`, and conserved alignments repeat column patterns, so skipping the
per-column DP for duplicates is free accuracy-wise. It shipped ON for
protein/codon only (`DEDUP_MIN_BLOCK_SIZE = 16`) because the old key cost more
than the cheap per-column DP for DNA (a measured 3.2× slowdown at DNA k=4).

**The cheap key (#98).** `columnLeafKeyPacked` packs present leaf residues into a
fixed-length byte vector indexed by raw `Node` id (`scratch[node] = residue+1`,
0 = absent), decoded latin1 to a string. It is:
- **lossless** (a packing, not a hash → no false collisions, unlike FNV),
- **~6× cheaper** to build (no per-leaf object, no sort, no FNV arithmetic, no
  hex digest), and
- **canonicalisation-free** — within a single eval the `Node` ids are already
  fixed and distinct, which is all within-call grouping needs (the old key's
  `canonicalizeTree` pass mattered only for a *persistent cross-eval* cache,
  which neither production path uses).

It induces **exactly the same partition** as the old `columnDataHash` key
(unit-tested + benchmark-verified bit-identical grouping → identical
representatives, multiplicities, and summation order → bit-identical logL).

## Measurements (`ts/experiments/benchmarks/column-key-bench.ts`, LG, F-holdout)

Per-column key build, old vs packed:

| scale | old µs/col | packed µs/col | speedup |
|---|---|---|---|
| protein n=12 | 2.78 | 0.43 | 6.5× |
| protein n=16 | 3.42 | 0.59 | 5.8× |
| protein n=20 | 5.33 | 0.89 | 6.0× |
| DNA n=12 | 2.63 | 0.44 | 6.0× |

End-to-end eval (WASM), dedup-off → dedup with the **old** key → dedup with the
**packed** key (all bit-identical logL):

| scale | redundant | off→old | off→packed |
|---|---|---|---|
| protein n=12 | 34% | 27% | **31%** |
| protein n=16 | 29% | 22% | **25%** |
| protein n=20 | 16% | 10% | **13%** |
| protein n=12 (h0.5) | 5% | 0% | **4%** |
| DNA n=12 | 66% | 33% | **58%** |
| DNA n=20 | 53% | 24% | **46%** |
| DNA n=12 (h0.5) | 43% | 3% | **32%** |

The cheaper key recovers the ~4 points the old key's build cost had been eating
on protein, and **flips marginal/low-redundancy cases from a wash to a win**.

**DNA is the headline.** DNA's 4-letter alphabet makes columns repeat far more
(43–66% here), and its per-column DP is cheap, so the *key cost* was exactly what
made dedup unprofitable. With the packed key, DNA dedup is a large net win, so
the gate was lowered to `DEDUP_MIN_BLOCK_SIZE = 2` (any real alphabet). The
historical worst case — DNA k=4 **cols=2000**, where the old key gave a 3.2×
*slowdown* — is now a **12.7× speedup** (kernel 152 ms → 12 ms,
`wasm-bottleneck-breakdown.test.ts`).

## "Move it into WASM" — not needed

The other half of the suggestion was to move the key/lookup into WASM. The cheap
TS key makes that unnecessary: at DNA cols=2000 the *entire* dedup (key build for
2000 columns + kernel on the unique set) is 12 ms, of which the TS key build is
~0.9 ms (~7%); the per-column DP saving dominates. Moving the key into Rust would
save at most that ~0.9 ms at the cost of real kernel-interface complexity. The
key is no longer the bottleneck, so it stays in TS.

## Correctness / risk

- **Bit-identical grouping** to the old key (lossless packing; same partition →
  same reps/mults/order). Pinned by `cache-canonical-hash.test.ts`.
- **Production-path parity** (dedup-on total == dedup-off total, protein + the
  newly-gated DNA) pinned by `wasm-felsenstein-dedup-parity.test.ts`.
- Dedup sums `Σ mult·v`; no-dedup sums `Σ v` expanded — these agree only to
  floating-point summation order (~1e-12), **inherent to dedup and pre-existing
  for protein**, now extended to DNA. Negligible for every downstream use
  (MCMC accept ratios are O(1); SBC compares ranks). The two DNA bit-identical
  goldens are insensitive (their tiny fixtures have no duplicate columns) — the
  full fast suite is green (92 suites, 854 tests).

## Bottom line

The column dedup is a net win once the key is cheap. Shipped: the packed key on
both the WASM dedup path and the TS column-cache path, plus DNA enablement. This
is the "cheaper realign-marginal" lever the SlideNode mixing study flagged
(`slidenode-mixing-2026-06-16.md`): a faster likelihood eval helps every
move equally. The remaining bigger lever is #35 (incremental Felsenstein over
*changed* columns only).
