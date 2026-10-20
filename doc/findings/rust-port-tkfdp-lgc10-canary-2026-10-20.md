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
1. **`log_likelihood` ~2.84e-14 at some evolved states — PRECISELY LOCALIZED (2026-10-20, task #132).**
   Decomposition (ts/experiments probes): the INDEL is bit-identical (`engine_log_indel` vs TS
   `makeTKFLogLikelihoodComponents` over 48 bl-sets = 0.000e+0); the divergence is the **SINGLETON Σ pSmarg**
   (C-mixture per-column Felsenstein), 1.421e-14 at specific RAND bl-sets (not h0/×scales). Per-column (1-col
   history) engine vs TS `pSmarg` ≤ **8.88e-16 (1 ULP)** at CONSTANT cols (0,4), 0 elsewhere; and
   `fullΣ == Σ(1-col)` **EXACTLY** in BOTH tiers ⇒ NOT scratch-reuse / column-order / fSub sum-order — the
   per-column peel 1-ULP is **AMPLIFIED through the Σ** (ULP of the ~−69 total). ROOT: engine
   `column_log_prob_probspace` vs TS `columnLogProbRescaled` differ by 1 ULP on the C·A block-diagonal mixture
   peel at certain columns/bls — **BROADER than tkfdp** (the same peel drives `--sample-cmixture`; the §A0
   cmixture gate's bls didn't hit it). FIX (focused follow-up, #132): align the two probspace-Felsenstein
   recurrences' float-op order bit-for-bit + a cmixture per-column parity gate sweeping bls. Per
   [[machine-precision-residual-is-a-canary]] this should reach 0.00e+0 — NOT closed.
2. **`total_tree_length` sum-order ULP** — a DOCUMENTED capstone deferral (engine.rs trace_total_tree_length:
   native sums Σbranch-lengths in canonical ascending-BranchKey order for native==wasm reproducibility; TS
   sums in branchLength-Map insertion order). Byte-match needs TS's totalTreeLength sum canonicalised.
