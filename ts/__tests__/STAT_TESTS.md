# Statistical consistency test suite

Long-running MCMC tests that validate kernel correctness empirically:
detailed-balance diagnostics, chain-vs-oracle comparisons, finite-K
stress tests, and likelihood / proposal-density verification.

These are **excluded from `npm test`** (the per-commit run) because
each test takes minutes to hours. They run via:

```
npm run test:stat      # only _stat_*.test.ts files
npm run test:all       # everything (regular + stat)
```

## Current suite

| File | What it checks |
|---|---|
| `_stat_makeTKFLogLikelihood_vs_boss.test.ts` | Deduplicated brute-force enumeration of evolmoves Histories matches boss `--tkf92-*` and `--evolmoves-*` oracles to ~3 mn for log Z. |
| `_stat_sigma_invariance.test.ts` | `Compose(\psi_{lm}, \psi_{mn}) = Compose(\statepath_{lm}, \statepath_{mn})` as SMIDE state paths — the σ-invariance that makes the augmented-MH involution work. |
| `_stat_kernel_q_density.test.ts` | `SamplePaths`, `SampleMidpoint`, and `AlignNodes` empirical sampling frequencies match their analytical `log p` formulas. |
| `_stat_alignnodes_gibbs.test.ts` (= `_stat_atomic_alignnodes_gibbs`) | Atomic single-branch `AlignNodes` Gibbs chain converges to the ν-singlet evolmoves-preset oracle. |
| `_stat_alignsubtree_hr_consistency.test.ts` | The kernel's returned `logHastingsRatio` matches the LaTeX formula component-by-component to numerical noise (1e-9). |
| `_stat_alignsubtree_always_accept.test.ts` | `AlignSubtree`-as-Gibbs (M-H disabled): chain stationary close to the proposal distribution. |
| `_stat_involution_per_iter_density.test.ts` | Per-iter `log h_2` evaluated by the code at `splits[i].history_0` equals the per-iter density at the manually-constructed matched-reverse state (Δ = 0). |
| `_stat_db_3leaf_Kinf.test.ts` | Full DB diagnostic on 3-leaf 01v10v1 fixture, K=∞, 200k iter: N(i→j_acc) ≈ N(j→i_acc) at marginal and per-rootNode. |
| `_stat_db_3leaf_finiteK.test.ts` | Length-8 binary 3-leaf, K=2/4/∞: DB ratios at top cell pairs all close to 1 (model-free). |
| `_stat_chain_vs_oracle_3leaf.test.ts` | Direct-chain π_emp matches target oracle on top cells + DB at top pair on 01v10v1 fixture. |

## What "DB diagnostic" means

For a Markov chain at stationary π satisfying detailed balance:

```
π(a) · P(a → b) = π(b) · P(b → a)
```

Empirically, over N iterations:

```
N(a → b accepted)  ≈  N(b → a accepted)
```

(because both sides are ≈ N · π(a) · P(a→b) by stationarity).

So the DB-diagnostic tests record `N(i→j accepted)` for top
state-pairs and check the ratio is close to 1. This is
**model-independent**: it doesn't require an oracle, just enough
chain iterations to get tight Monte Carlo error on the counts.

The advantage: a DB violation at the empirical level signals a
kernel bug regardless of mixing speed, target distribution, or
fixture choice. The disadvantage: it only fails on bugs that
break detailed balance (which is most kernel bugs but not all —
e.g., a wrong target distribution that the kernel correctly
samples from would pass DB but fail chain-vs-oracle).

## When to run

- Locally: before merging anything that touches `AlignSubtree`,
  `AlignNodes`, `SampleMidpoint`, `SamplePaths`, `logSplitAndAlignProb`,
  `logSampledMidpointPathProb`, `MakePairGuide`, `MakeEnvelope`, or
  the H-R machinery in `mcmc.ts`.
- CI: nightly or on PRs tagged `mcmc-touched`.

## Adding a new statistical test

1. Name it `_stat_<topic>.test.ts` (the underscore + `_stat_` prefix
   keeps it out of the default `npm test`).
2. Document the seed, iter count, fixture, and expected runtime at
   the top of the file.
3. Prefer DB-style assertions (model-independent) over chain-vs-oracle
   assertions (which require an oracle and are sensitive to mixing).
4. If you need a chain-vs-oracle assertion, document the finite-N
   limitations and use bounds wide enough to accommodate Monte Carlo
   noise + slow mixing.
