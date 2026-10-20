# TKF-DP cap-2 lg-c10 native-CLI divergence — ROOT CAUSE: C-mixture model indel rates ignored

**Status:** RESOLVED (2026-10-20). The native-CLI `mcmc --sample-tkfdp -m lg-c10.json` divergence vs the
TS CLI was **NOT** the ~1.4e-14 ULP first suspected (a §A1-h WASM-diag red herring) — it was a **gross
~0.95-nat logIndel difference at iteration 0**.

## The bug
A C-mixture model file (lg-c10.json etc.) carries its OWN TKF92 indel rates — `insrate: 0.01`,
`delrate: 0.01`, `insextprob: 0.66`, `delextprob: 0.66`. TS `build-run.ts loadModel` reads these for
**every** model file (λ=insrate??0.01, μ=delrate??λ·1.1 with the `λ≥μ ⇒ μ=λ·1.1` guard ⇒ μ=0.011,
r=insextprob??delextprob??0.5 ⇒ 0.66). The native binary's `resolve_model_with_rates` (main.rs) returned
`model_indel = None` for a C-mixture (an explicit deferral comment: "None for ... C-mixture"), so the run
fell back to the modelless DEFAULT λ/μ/r (≈0.05/0.06/0.4). Native λ/μ/r = (0.05,0.06,0.4) vs TS
(0.01,0.011,0.66) ⇒ logIndel off by ~0.95 nats → different accepts downstream → divergent final tree.

## Why the §A1 probes all passed (the trap)
- `engine_tkfdp_sub_logl` (the SUBSTITUTION factor) **is** bit-identical to TS — singleton + pair, constant
  + variable columns, h0 + ×3 bls all = 0.00e+0. The bug was entirely in the INDEL, which the sub probe
  never exercised.
- The §A1-h WASM `engine_move_chain` diag fed the tkfdp config directly (correct indel baked into the
  config), so it matched — only the native binary's `resolve_model_with_rates` path mis-read the model indel.
- Diagnosis route: `--trace --thinning 1` showed the tree trajectory bit-identical for iters 1–8 (the
  ~constant offset cancels in bl-move accepts) but logL offset ~0.94; an init-`cur_ll` eprintln showed native
  −70.7596 vs TS −69.8132 (Δ 0.946); `lg-c10.json` carries insrate/delrate/insextprob ⇒ root cause.

## The fix
`rust/src/main.rs`: `resolve_model_with_rates` now reads a C-mixture file's indel fields via a new
`read_model_indel_fields` (an exact port of TS `loadModel` lines 179–192) and returns `Some((λ,μ,r))`.
Threads into `model_indel` → `cfg.lambda/mu/r` (main.rs:3340 / stepping-stone 3750). Fixes `--sample-tkfdp`,
`--sample-cmixture`, AND a plain `-m <C-mixture>` run. No regression: native-cli-parity uses built-in NAMEs
(`jc69`/`lg`, not files ⇒ `is_file()` false ⇒ unaffected); resume gates compare native-vs-native (same indel).

## Lesson
A model FILE's embedded indel rates (insrate/delrate/insextprob/delextprob) must be read for a C-mixture
file, not only a dense single-char file — the "None for C-mixture" deferral was a real bug for any model
whose indel rates differ from the modelless default. [[faithful-port-no-narrowed-scope]]

## Named deferred residuals (the `--trace` TSV is NOT yet fully byte-identical to TS; the `-o` IS)
With the gross indel bug fixed, two FINE residuals remain in the native `--trace` diagnostic columns.
NEITHER affects the sampled trajectory — the `-o` Stockholm is byte-for-byte identical (no accept flips) —
so they are trace-diagnostic-only. The gate compares `-o` byte-exact + the trace `log_likelihood` within
1e-9 (catches the ~0.95-nat gross regression, tolerates these):
1. **`log_likelihood` ~2.84e-14 at evolved states — ROOT-CAUSED + RESOLVED via `detgemm` (2026-10-20,
   #132/#133): a NATIVE-x86-BLAS vs WASM-scalar 1-ULP in `ReversibleExp`'s matmul. FIXED (default
   reproducible detgemm, `--fast` opt-in); native==wasm achieved for the sampled state.**
   The earlier "singleton Σ pSmarg / `column_log_prob_probspace` vs `columnLogProbRescaled`" reading was a
   MIS-ATTRIBUTION — the probspace peel is bit-identical native-vs-wasm (it uses only `DetMath` `.dexp`/`.dln`
   = `libm`, no cfg gate). Systematic bisection (not speculation) nailed it upstream of the peel:
   - **The native binary is self-consistent** (`cur_ll` == its own fresh `engine_likelihood` at every iter —
     no carried-value drift) and the dumped iter-12 collapsed `HistoryData` is STRUCTURALLY IDENTICAL to TS's
     (edges/bl/seqs/pairwise). So it is neither a sum-accumulation drift nor a suppressDegree2/node-id diff.
   - Feeding the engine's `engine_tkfdp_sub_logl` the native's EXACT dumped history + EXACT `cmixture_json`
     (weights/freq/class_q all bit-identical to TS; `load_model_dense_json` == TS `denseRateMatrixFromJSON`)
     STILL gave the WASM value (−…228), while the native in-process `rs.log_sub` gave −…225 ⇒ same function,
     same inputs, different RESULT ⇒ a native-codegen-vs-wasm-codegen divergence.
   - **Minimal repro** (`matexp.rs` strip-down, since deleted): `ReversibleExp::log_exp_at` for lg-c10
     class-0 at t=0.58154 → native `[5][7]`=`…19e5` / bitsum `…9668` vs wasm `…19e2` / `…96a8` (1–3 ULP).
     Discriminator: nalgebra's `*` matmul differs from a scalar triple-loop at **333/400 cells (worstΔ
     1.11e-16)** on native ⇒ nalgebra dispatches to the `matrixmultiply` AVX/blocked kernel on x86-64 (a
     different accumulation order) but a scalar kernel on wasm32. A scalar loop reproduced the WASM bytes
     EXACTLY.
   - **Why only the native binary diverges:** TS routes `exp(Q·t)` through the WASM handle (P0.3
     `RateMatrix.logExpBlocks` → `dense_reversible_exp_wasm`), so TS==wasm; the native binary is the lone tier
     compiling `ReversibleExp` natively. It is a GENERAL native-binary trait (every reversible-exp model), not
     TKF-DP-specific — latent because the #127 capstone checked only the `-o` (which doesn't carry the ULP),
     not the per-iter trace logL (the native-cli-tkfdp gate added this session is the first to compare it).
   - **Resolution (Ian reversed the initial keep-fast call, 2026-10-20): build `detgemm` — a portable-SIMD
     deterministic matmul (`wide::f64x4` lanes + a FIXED horizontal-combine, no FMA/`reduce_add`), bit-identical
     native⇔wasm BY CONSTRUCTION** (`rust/src/detgemm.rs`; validated by the `detgemm_fingerprint` wasm export ==
     the native cargo fingerprint for n∈{4,20,61,200,400}, and the full `exp_at` eigensolve+matmul == wasm).
     Wired into `ReversibleExp::exp_at` behind an **ExecMode switch** (`detgemm::is_reproducible()`): default
     REPRODUCIBLE (detgemm, ledger-safe), `--fast` opt-in (nalgebra, GPU-precedent ledger-unsafe). **Measured:
     reproducible is FREE for protein/codon/mixture** (the matmul is a negligible run fraction — detgemm is even
     marginally faster than nalgebra at n=20), and only **~2.5× on the 400-state TKF-DP pair peel** (so the
     native-cli-tkfdp gate runs `--fast`). The earlier "~4×+ / blows the timeout" was an isolated-400×400
     microbench, not a real-run cost. GATES: `native-cli-parity` 67/67 (the de-facto native-vs-wasm bit-diff
     across DNA/protein/cmixture) + `native-cli-tkfdp` 6/6. Also fixed the two other audit-found live traps
     (`main.rs` replica ladder `powf`→`dpowf`; `engine.rs` SEIR `ln`→`dln`). The lingering native-cli-parity
     N9-cmixture failure was NOT a trap — a **stale test cfg** (wasm cfg indel 0.05/0.06/0.4 vs the lg-c10 file's
     0.01/0.011/0.66 that the S32 fix made the native read); matched → full 60-iter cmixture run byte-identical
     native==wasm. **NO residual in the ledger (reproducible) mode: native == TS is EXACTLY 0.00e+0 including
     the per-iter trace logL** — DIRECTLY VERIFIED on the lg-c10 TKF-DP fixture (30-iter reproducible native vs
     TS: trace maxΔ=0.000e+0, -o byte-identical). The `native-cli-tkfdp` gate asserts this exactly (`toBe(0)`,
     reproducible mode, no `--fast`). The ~2.84e-14 seen EARLIER was purely because an interim gate ran native
     `--fast` (nalgebra) for speed — `--fast` is the ledger-UNSAFE mode by design (the GPU precedent) and is NOT
     what the gate guards. See [[native-wasm-bit-identity]].
2. **`total_tree_length` sum-order ULP** — a DOCUMENTED capstone deferral (engine.rs trace_total_tree_length:
   native sums Σbranch-lengths in canonical ascending-BranchKey order for native==wasm reproducibility; TS
   sums in branchLength-Map insertion order). Byte-match needs TS's totalTreeLength sum canonicalised.
