# Incremental column likelihood via a context-gated memo (#35, 2026-06-17)

**Goal.** Make the per-column Felsenstein substitution likelihood incremental:
for an alignment move (tree + branch lengths unchanged), reuse the unchanged
columns' values instead of recomputing them. The cheap dedup key (#98) made this
affordable; this is the "cheaper realign-marginal" lever.

**Design (chosen over the explicit per-kernel hook).** A persistent memo
`Map<contextHash, Map<residueKey, value>>`:
- `contextHash = (memoParamsHash(params.sub), rawTreeHash(tree, branches), root)`
  — resolved once per eval (O(branches)).
- `residueKey = columnLeafKeyPacked` (the #98 key).
- value = **untempered** `ColumnLogProb` (== the WASM per-rep `out`), so it is
  temperature-independent and shared safely across replica rungs.

It extends the within-eval dedup: group columns, look up each rep in the memo,
send only **misses** to the kernel, store results back, reduce `Σ count·value` in
the existing group order. Lives entirely in `felsensteinMSALogLikelihoodAsync`
(`ts/wasm/felsenstein-wasm.ts`) + `ts/cache/column-memo.ts`; the WGSL path (a
scalar on-device reduction) bypasses it. No kernel, runner, or detailed-balance
changes. `EVOLMOVES_DISABLE_COLUMN_MEMO=1` to disable; default ON.

**Correctness is inherited.** "leaf-residue-pattern ⇒ ColumnLogProb given fixed
(params.sub, tree, branches, root)" is exactly the assumption the shipped dedup
already relies on. The memo adds only the cross-eval context gate. The `root` is
keyed explicitly because `nodes[last]` is not a stable function of topology (the
prefels-cache-root-orientation hazard).

## Bit-identicality (gating)

The memo stores the kernel's returned f64 verbatim and reduces `Σ count·value`
over groups in insertion order, so it is **byte-for-byte identical** to dedup-ON
(and ~1e-9 vs no-dedup, exactly as dedup-ON already is). Pinned by
`column-memo.test.ts`: memo-ON cold + warm == memo-OFF (`Object.is`, protein +
DNA). Full fast suite green with the memo default-ON (93 suites, 863 tests),
including the DNA bit-identical goldens (`branch-length-migration`,
`attachment-proposal`) — confirming end-to-end byte-identicality.

## Measured eval speedup (`column-memo-bench.ts`, LG protein, F-holdout, WASM)

| scale | full eval (memo off) | warm re-eval, 0% changed | 5% cols changed | 10% | 25% |
|---|---|---|---|---|---|
| n=12, 319 cols | 19.5 ms | **2.5 ms (7.8×)** | 77% | 72% | 41% |
| n=16, 1054 cols | 85.6 ms | **3.6 ms (23.6×)** | 86% | 75% | 51% |
| n=20, 94 cols | 15.2 ms | **3.0 ms (5.1×)** | 77% | 73% | 42% |

(% = substitution-eval time saved vs a full recompute.)

**Two regimes, both realized per alignment proposal:**
- *Warm re-eval (0% changed)* is the `logTarget(history)` that every proposal
  recomputes today. After the first proposal from a given current state, the
  current state's columns are all warm, so this drops to near-free (5–24×). Since
  chains reject most proposals, runs of proposals from one state make
  `logTarget(history)` essentially free.
- *k%-changed proposed eval* is `logTarget(h_prime)` for a realignment touching
  that fraction of columns — 72–86% faster for the small-footprint moves
  (`alignBranch`/`alignNode`/local `AlignSubtree`) that dominate the mix.

So both halves of an alignment proposal's substitution likelihood are slashed;
the combined per-proposal substitution-eval cost drops ~75–90% for local moves.

## End-to-end MCMC timing (`column-memo-e2e.ts`, CLI move mix, banded-24)

Same seeded chain, memo OFF then ON; the chains are **bit-identical** (final
logL + total accepts match exactly), so the wall-clock delta is the pure memo
effect on a whole chain:

| n | MSA size | memo OFF | memo ON | end-to-end |
|---|---|---|---|---|
| 12 | large (sim draw) | 199.4 s | 165.6 s | **1.20× (17% faster)** |
| 16 | smaller | 20.9 s | 18.4 s | **1.14× (12% faster)** |

So the 5–24× per-eval substitution speedup dilutes to **~1.14–1.20× whole-chain**:
the indel pair-HMM term, the banded proposal Forward DP, and traceback are
untouched, and ~5/16 of the moves (treeScale/branchSlide/nni/pruneGraft) are
branch/topology moves that change the context → full recompute. Larger
alignments reuse more columns, so the gain grows with MSA size (consistent with
the GPU-Felsenstein finding: a 10× Felsenstein gain was ~1.2× end-to-end). A
real but modest whole-chain win — and free, being bit-identical. Node-level
partial-likelihood caching (BEAST-style) is the deferred lever for the
branch/topology moves the memo can't help.

## Files
- `ts/cache/column-memo.ts` (new) — the memo store, context hash, LRU, telemetry.
- `ts/cache/canonical-hash.ts` — `rawTreeHash` (canonicalisation-free tree hash).
- `ts/wasm/felsenstein-wasm.ts` — `felsensteinMSALogLikelihood` computes only the
  memo-miss columns; `...Async` resolves the context + threads the memo.
- `ts/__tests__/column-memo.test.ts`, `ts/experiments/benchmarks/column-memo-bench.ts`.
