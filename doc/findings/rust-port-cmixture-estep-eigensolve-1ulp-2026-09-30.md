# C-mixture `mixProfileGibbs` — a 1-ULP logHR residual traced to the Holmes-Rubin E-step CLASS WEIGHT (2026-09-30)

## Status: RESOLVED — the real cause was `getClassWeight`, not the eigensolve (a red herring)

C-mixture (`--sample-cmixture`, the immutable site-class profile mixture / LG+C) was ported to the Rust engine
(§A0, task #79). Slice 1 (likelihood + prior + bl-move) shipped bit-identical (commit `6b758db1`). Slice 2
(the three data-informed block-Gibbs moves — `mixWeightGibbs` / `mixProfileGibbs` / `mixExchGibbs`) was
trajectory-bit-identical to runMCMC (0 selection/accept mismatches, final params + branch lengths bit-identical
to ~1 ULP) EXCEPT a **~2–3e-13 logHR residual isolated to `mixProfileGibbs`**.

## Root cause — `BlockyRateMatrix.getClassWeight` is a RECOMPUTED sum, not the raw weight

The Holmes-Rubin mixture E-step forms, per class, `terms_c = log_w_c + logZ_c`, mixes
`logZmix = logSumExp(terms)`, and the responsibility `γ_c = exp(terms_c − logZmix)`. The move proposal
densities read the γ-weighted stats (`classMass = Σ_cols γ_c` for `mixWeightGibbs`; `root_occ = Σ_cols
γ_c·normRoot` via `uniformizationAlpha` for `mixProfileGibbs`).

TS `prepClass` takes the per-class weight from **`blocky.getClassWeight(c)`**, which does NOT return the raw
mixing weight — it **recomputes the block's total weighted-equilibrium mass** from the stored eqmProbs:

```
getClassWeight(c) = Σ_i eqmProbs[c·A+i] = Σ_i (weights[c] · π^c_i)   // submat.ts BlockyRateMatrix
```

For `π^c` summing to ~1 this equals `weights[c]` mathematically, but the **floating-point sum over A terms
rounds ~1 ULP away** from the raw `weights[c]`. The engine's `cmixture_estep` was passing the **raw
`rs.weights[c]`** as `class_w`, so `log_w_c` differed by 1 ULP → `terms_c` → `logZmix` → `γ_c`.

**Why it was invisible everywhere until C-mixture's `classMass`:** `ti`/`nij` are built from the branch
weights `w_b = exp(br.scale + log_w − logZmix)`, where the weight offset in `log_w` and in `logZmix` cancels
— so a 1-ULP weight wobble rounds away in the (large) VGV sum. `γ_c = exp(terms_c − logZmix)` is a direct
responsibility with no such cancellation. The GTR/+Γ/CAT-GTR E-step gates only check `ti`/`nij` (weight-robust),
so the latent raw-vs-recomputed-weight mismatch never surfaced; C-mixture's `mixProfileGibbs` is the first move
to read a γ-weighted stat (`root_occ`) under genuinely distinct per-class π.

## The fix (rust/src/engine.rs `cmixture_estep`)

Pass `class_w[c] = Σ_i (weights[c]·π^c_i)` (accumulated in i-order, mult-first) instead of the raw
`weights[c]`, matching TS `getClassWeight` bit-for-bit. Drives `mixProfileGibbs` logHR, `classMass`, and
`root_occ` to **0.00e+0** (gates §A0-CMixture-B/2 + DIAG). The GTR mixture E-step
(`engine_holmes_rubin_estep_gtrmix`) still passes the raw rate-class weight — it carries the SAME latent
1-ULP but is masked by its ti/nij-only gates; left as-is (its moves never read a γ-weighted stat). If a
future GTR move reads `classMass`/`root_occ`, it needs the same `getClassWeight` treatment.

## The eigensolve red herring (and why option (a) was still adopted)

The residual first *looked* like the Holmes-Rubin E-step eigensolve — the one eigensolve still unshared between
tiers: TS `symEig` used mathjs `math.eigs` while the engine used `nalgebra::SymmetricEigen`. Routing TS `symEig`
through the engine's nalgebra eigensolve via `ts/wasm/symeig-wasm.ts` (`engine_sym_eig_full`, option (a)) was
implemented first — but it changed NOTHING (the chain logHR stayed byte-identical: nalgebra and mathjs agree
bit-for-bit on these matrices). A per-column dump then showed per-class `logZ`/`zRoot`/`rootScale` were already
0.00e+0 identical and only `logZmix` differed by 1 ULP → the WEIGHT, not the eigensolve.

Option (a) is nonetheless **kept** as a standalone determinism hardening: it removes the last
cross-engine-nondeterministic mathjs `math.eigs` from the ledger-relevant E-step logHR (the same
"WASM-everywhere" determinism the reversible `exp(Q·t)` already provides for the likelihood via
`ts/wasm/submat-wasm.ts`). It is byte-identical to the mathjs path for current matrices, with a mathjs
fallback when WASM is unavailable (fresh checkout / browser pre-init). (Per the "bit-match vs perf" rule:
it adds one eigensolve WASM crossing per class per E-step — negligible beside the per-column peel, and the
determinism guarantee is a real ledger benefit.)

Gates (all 0.00e+0, DNA/protein/protein-8): §A0-CMixture-A (likelihood) + B/1 (bl-only chain) + B/2 (all three
block-Gibbs moves, N=120 with adaptation) + DIAG (engine E-step `ti`+`classMass` == TS over 30 random per-class π).

## Validation + adversarial review (2026-10-01)

- **Attribution settled by a direct experiment**: with option (a) DISABLED (TS `symEig` forced back to mathjs)
  but the `class_w` fix kept, B/2 + DIAG stay **0.00e+0**. So `class_w` is the sole correctness fix; (a) is not
  needed for bit-identity. (An adversarial reviewer argued the opposite a priori — that (a) was necessary —
  reasoning that `class_w` would move `ti`; the experiment + the DIAG2 dump [per-class `logZ`/`zRoot` identical,
  only `logZmix` 1-ULP] refute that: `ti` is robust to the weight via the `w_b` cancellation.)
- **Full validation**: engine-logsub-parity 441/441 (every maxHRΔ 0.00e+0); E-step consumers (gtr-blockgibbs,
  holmes-rubin, cat, mutsel, mixdom, cmixture) 157/157; kernel-drift (mcmc.test + substmodels) 171/171.
- **Option (a) kept** — no production perf cost (the production engine is native Rust and never calls TS
  `symEig`; (a) only affects the TS-reference / in-browser E-step), a genuine determinism improvement there,
  and the user's explicit choice. Findings 3/4 (per-E-step WASM crossing on the TS path; WASM-present-vs-absent
  1-ULP divergence via the mathjs fallback) match the accepted `reversibleExpWasm` stance.
- **DEFERRED-BY-NAME (canary-hygiene, not an active residual)**: the GTR rate-mixture E-step
  (`engine_holmes_rubin_estep_gtrmix`) still passes the raw block weight, inconsistent with this `class_w` fix.
  Its gate is **0.00e+0** today (for +Γ/+I the shared π makes `Σ_i(w_c·π_i)` round exactly to `w_c`), so there
  is no active residual — but for consistency + robustness it should be switched to the `getClassWeight` sum and
  its gate tightened from `<1e-9` to `toBe(0)`. Tracked.
- **Pre-existing (NOT introduced here)**: `npm run typecheck` reports 26 errors in
  `engine-logsub-parity.test.ts` (a stale `engine_handle_new` typed decl + `qFlatAndPi(base.sub)` RateMatrix↔
  DenseRateMatrix loose typing) — identical on HEAD; this change is typecheck-neutral. Tracked as test-file debt.
