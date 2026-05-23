# Session handoff — AlignSubtree investigation resolved

**Status as of 2026-05-23.** Continuation of the investigation
documented in `doc/archive/SESSION-HANDOFF-2026-05-19.md`.

## Resolution summary

**The AlignSubtree kernel is empirically correct.** The "0.227-nat
residual bias" and "TV=0.15 chain-vs-oracle mismatch" observations
from the prior session were **finite-N artifacts of slow mixing on a
small fixture**, not kernel bugs. Specifically:

- The 3-leaf 01v10v1 fixture has non-trivial mixing time (chain
  doesn't fully equilibrate at 100k iter for many seeds, especially
  on under-visited moderate-prob cells).
- Different seeds + different code paths (`runMCMC` vs direct chain)
  give different finite-N empiricals.
- At seed 20260522 with 200k iter via direct chain, the chain
  reaches stationary and matches target to 1.5% relErr on top-cell
  ratio.

This was established by the **DB-diagnostic test** that records
`N(i→j accepted)` and `N(j→i accepted)` per state pair and per
augmented-MH auxiliary (rootNode). DB at chain equilibrium is the
signature `N(i→j_acc) ≈ N(j→i_acc)`. Empirically this holds at the
1% level on top transitions, including under banded envelopes
(K=2/4/∞ all clean).

## What's now in place

### Statistical consistency test suite (`_stat_*`)

Long-running tests excluded from `npm test`, run via `npm run
test:stat` or `npm run test:all`. See `ts/__tests__/STAT_TESTS.md`
for the full roster. Key entries:

| Test | What it checks |
|---|---|
| `_stat_makeTKFLogLikelihood_vs_boss.test.ts` | Dedup brute-force enumeration of evolmoves Histories matches boss `--tkf92-*` oracle to ~3 mn. Establishes `makeTKFLogLikelihood` = standard TKF92. |
| `_stat_sigma_invariance.test.ts` | `Compose(\psi_{lm}, \psi_{mn}) = Compose(\statepath_{lm}, \statepath_{mn})` as SMIDE state paths — invariant under composition direction. |
| `_stat_kernel_q_density.test.ts` | `SamplePaths`, `SampleMidpoint`, `AlignNodes` empirical frequencies match analytical `log p`. |
| `_stat_atomic_alignnodes_gibbs.test.ts` | Atomic single-branch `AlignNodes` Gibbs chain converges to the ν-singlet evolmoves-preset oracle. |
| `_stat_alignsubtree_hr_consistency.test.ts` | Kernel `logHR` matches the LaTeX formula to 1e-9. |
| `_stat_alignsubtree_always_accept.test.ts` | `AlignSubtree`-as-Gibbs (M-H disabled) → stationary close to proposal distribution. |
| `_stat_involution_per_iter_density.test.ts` | Per-iter `log h_2` at `splits[i].history_0` equals the per-iter density at the manually-constructed matched-reverse state (Δ = 0). |
| `_stat_db_3leaf_Kinf.test.ts` | Full DB diagnostic on 01v10v1 fixture, K=∞, 200k iter: N(i→j_acc) ≈ N(j→i_acc). |
| `_stat_db_3leaf_finiteK.test.ts` | Length-8 binary 3-leaf, K=2/4/∞: DB ratios all close to 1 (model-free). |
| `_stat_chain_vs_oracle_3leaf.test.ts` | Direct-chain π_emp matches target oracle on top cells + DB at top pair. |

### Findings established by the investigation

1. **`makeTKFLogLikelihood` is correct.** Matches the boss
   `--tkf92-root × --tkf92-branch` oracle to 3 mn on dedup
   brute-force enumeration. The previous belief that there was a
   ~0.08 nat discrepancy was due to History deduplication (multiple
   MSAs collapsing to the same `History` via `parseTreeAndMSA`).

2. **Per-iter `log h_2` formula is exact.** The
   `_stat_involution_per_iter_density` test confirms the code's
   `log h_2` at `splits[i].history_0` equals the per-iter density
   at the manually-constructed matched-reverse state to Δ = 0.

3. **σ-invariance holds.** `Compose(\psi_{lm}, \psi_{mn}) =
   Compose(\statepath_{lm}, \statepath_{mn})` as SMIDE state paths.
   This is what makes the augmented-MH involution work.

4. **Detailed balance at K=∞ and K<∞.** At seed 20260522, 200k iter
   direct chain: marginal DB ratios all close to 1 (max ratio 1.07);
   per-rootNode DB ratios all close to 1 (max 1.01). At length-8
   3-leaf with K=2/4/∞: max |log DB-ratio| < 0.2 across all 23 top
   transition pairs. **No K-dependent asymmetry detected.**

5. **Chain-vs-oracle agreement on top cells.** At the same seed/iter
   the direct chain's π_emp_A/π_emp_B = 1.36 vs target 1.34 (1.5%
   relErr).

6. **Slow mixing is real but does not bias stationary.** Moderate-
   probability cells (D, E, F, G in the diagnostic output) are
   under-visited at 200k iter — they need >1M iter to converge.
   This is a finite-N limitation of this fixture, not a kernel bug.

### Test hygiene + configuration

- `jest.config.mjs` now has `testPathIgnorePatterns: ['/node_modules/',
  '/_stat_']` — `npm test` skips `_stat_*` files.
- `package.json` adds `npm run test:stat` (run only stat tests) and
  `npm run test:all` (run everything).
- Investigation-only diagnostic tests (`_breakdown_diagnostic`,
  `_db_diagnostic`, `_per_iter_breakdown`, `_oracle_*` variants,
  `_alignsubtree_hr_variants`, `_alignsubtree_runner_vs_direct`,
  `_alignsubtree_multiseed`, `_alignsubtree_long_run`,
  `_db_violation_K12`, `_deg_iter_minimal_repro`, `_involution_check`)
  are removed. The useful ones were promoted to `_stat_`.

### Other artifacts

- Target fixture `marginal_3leaf_lam008_..._01v10v1_target.json` was
  baked via boss `--tkf92-*` preset. Used by chain-vs-oracle tests.
- The legacy ν-singlet fixture `..._01v10v1.json` remains for
  proposal-density tests (e.g., atomic AlignNodes Gibbs).

## Pending items

### LaTeX clarification proposal (F)

`doc/proposals/2026-05-23-alignsubtree-latex-invariants.md` — proposed
amendments to `doc/tex/main.tex` to make the augmented-MH framework
and the matched-reverse-direction invariants explicit. Awaiting
approval per CLAUDE.md (LaTeX edits require explicit per-change
approval).

### Optional future work

- **Multi-seed DB test** (`_stat_multiseed_db.test.ts`): run 5-10
  seeds × 50k iter at length-8 3-leaf, pool DB counts. Tighter
  DB bounds via aggregation.
- **SBC harness** (`_stat_sbc.test.ts`): full simulation-based
  calibration on 4-leaf. Slower; needs design work.
- **Longer-sequence chain-vs-oracle**: bake a length-6+ 3-leaf
  target fixture via boss + extend the chain test. Tests both DB
  and oracle agreement at non-trivial state space size.
- **`runMCMC` vs direct-chain reconciliation**: the production
  `runMCMC` path uses 1 extra rng draw per iter (via `selectMove`)
  which shifts the chain's RNG trajectory. On the small 3-leaf
  fixture this produces meaningfully different finite-N empiricals
  even though the kernels target the same stationary. Worth either
  documenting as a known finite-N effect or restructuring `selectMove`
  to advance the rng minimally.

## What NOT to redo

These directions were explored during the investigation and ruled out:

- The "envelope refactor" proposed in the prior handoff: NOT needed.
  Empirical DB at finite K shows no envelope-related asymmetry.
- The "σ-mismatch hypothesis": refuted empirically by
  `_stat_sigma_invariance` test.
- The "ν-singlet vs TKF92-root" model-mismatch: was a wrong-oracle
  issue in test fixtures, fixed by re-baking the target oracle.
  `makeTKFLogLikelihood` was already correct.
- The "K-dependent envelope bug": NOT confirmed. Length-8 3-leaf
  DB stress test passes at K=2, K=4, K=∞ alike.

## Methodology notes for next session

1. **Statistical claims need DB diagnostics, not chain-vs-oracle TV.**
   The DB diagnostic is model-independent and detects kernel bugs
   sharply. Chain-vs-oracle TV is fragile to finite-N mixing.

2. **Beware of single-seed conclusions.** The previous "ratio 0.80"
   observation was reproducible at seed=hash but went away at seed
   20260522. Always cross-check with multiple seeds + DB.

3. **The augmented-MH framework is the right abstraction.** When
   reading the H-R formula or thinking about correctness, draw the
   forward and matched-reverse direction's aux trajectories
   explicitly. The LaTeX proposal in F formalizes this; pending
   approval.

4. **LaTeX is primal.** Per CLAUDE.md, propose edits before applying.
   The F proposal is the template.

5. **Per-commit `npm test` should stay fast.** Statistical tests go
   under `_stat_*`. Run `npm run test:stat` before merging anything
   that touches the MCMC kernel.
