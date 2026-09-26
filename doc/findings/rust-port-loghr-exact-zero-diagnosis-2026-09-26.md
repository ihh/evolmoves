# GTR block-Gibbs logHR ~1e-14 — exact-source diagnosis (2026-09-26)

**Question:** why is the engine-vs-`runMCMC` per-move logHR ~1e-14 (not 0) on the GTR block-Gibbs
moves — and, since the same floor appears on single-class GTR (shipped) and every substitution-param /
align / topology gate, on essentially every move?

**Answer (fully pinned + empirically confirmed):** two sources, **both pure floating-point
summation association** — no algorithmic, transcendental, or model difference. The per-term values
(logSub, gap probs, transition matrices, 2F1, logGammaPdf, the Holmes-Rubin E-step) are all
byte-identical between the tiers.

## Method

Instrumented both tiers to decompose each term-op's logHR into `op_log_hr / target_delta /
prior_delta` (+ the raw `new_full` / `cur_ll`), on a single-class GTR exch+freq chain with **no
branch-length moves** (so logIndel is constant and cannot enter via a BL change) and byte-identical
sampled params. Then compared `logSub` / `logIndel` directly, and swept `logSub` over 30 random
(exch, freq).

## Findings

| component | Δ | exact cause |
|---|---|---|
| `op_log_hr` (gammaBlockLogQ / freqSubSimplexLogQ / uniformizationAlpha) | **0.00e+0** | byte-identical |
| samplers (Gamma, Dirichlet), Holmes-Rubin E-step, `lgamma` | **0.00e+0** | byte-identical |
| `logSub` | **0.00e+0** | byte-identical — **swept 30 random (exch,freq), all 0** |
| **`logIndel`** | **3.553e-15** | **summation ORDER** |
| **GTR prior delta** | **2.22e-15** | **summation STRATEGY** |

### logIndel — summation ORDER (the dominant source)

`log_indel_history` (`rust/src/engine.rs`) iterates `h.pairwise.iter()` (an **`FxHashMap`** →
deterministic-but-arbitrary hash order) for the per-branch gap-prob sum, and
`get_tree_nodes(...).iter()` (an **`FxHashSet`** → hash order) for the per-node marginal-length sum.
TS `computeLogIndel` (`ts/mcmc.ts:1214`) iterates `history.pairwise` (an insertion-ordered `Map`) and
`GetTreeNodes` (an insertion-ordered `Set`). `logIndel += …` is order-dependent in f64.

**Confirmed:** summing the 6 per-branch gap-probs (DNA-4 fixture) in sorted-forward vs sorted-reverse
order differs by **7.105e-15** — larger than the observed logIndelΔ of 3.553e-15, so summation order
*alone* fully accounts for it.

Neither order is canonical: TS's insertion order is **build-history-dependent** (a latent
resume-safety defect, same class as `[[rust-port-child-order-byte-identity]]`), and `FxHashMap` order
is **not stable across hashbrown/rustc versions**.

### How 3.55e-15 becomes ~1.4e-14 in the logHR (catastrophic cancellation)

Every move's target is `logSub + logIndel ≈ −69` (dominated by the two ≈ −31 / −37 terms). The
logHR's likelihood term is computed as `new_full − cur_ll` — a **(big − big)** subtraction. When the
delta is **small** (|Δ| ≲ 1, e.g. a freq move at 0.97), the sub-ULP logIndel-order difference (which
rounds `logSub+logIndel` to *adjacent doubles* on the two tiers) surfaces as ~1 ULP-of-69 ≈ 1.4e-14
and fails to cancel; when the delta is **large** (move 6, −18.8), it's absorbed → dTgt = 0. That
size-dependence is the proof.

### GTR prior — summation STRATEGY

Appears only on **exch** moves (0 on freq). Engine (`engine.rs` exch arm):
`prior_delta = Σ_block [ log_gamma_pdf(new_e) − log_gamma_pdf(old_e) ]` (per-element delta). TS
(`mcmc-runner.ts:4503`): `newPrior − currentPrior = sumPrior(proposed) − sumPrior(current) =
(Σ_all log_gamma_pdf(new)) − (Σ_all log_gamma_pdf(old))` (sum-then-subtract; the freq/Dirichlet part
cancels exactly). Same math, different f64 association. The engine's per-element form is both more
natural *and* more numerically stable (avoids near-equal-sum cancellation).

## Fix (scheduled after the safe re-baseline wins)

Impose a **canonical, content-derived summation order** (sorted branch-key for the gap sum, sorted
node-id for the marginal sum, sorted index for the exch prior) on **both** tiers, and unify the prior
delta to the per-element `Σ(new−old)` form. This is *correct*, not a parity hack: deterministic,
version-stable, resume-safe, and byte-identical. Decision-preserving golden re-baseline (same math,
different f64). Sequenced (per the 2026-09-26 plan) AFTER the audit's Theme F hygiene + the
align→probspace switch. See `doc/findings/rust-parity-awkwardness-audit-2026-09-26.md`.

## Note

The ~1e-14 floor on *all* the parity gates is the same phenomenon (non-canonical summation order in
the shared indel/target path). Canonicalizing it should collapse the logIndel-dominated gates toward
exact 0. The align/topology moves also carry the align-density machine-precision (~1e-13, the
ReversibleExp eigensolve), a separate item.

## UPDATE 2026-09-26 — RESOLVED for the param-move class (commit 561a9256)

Two Phase-1 fixes landed, both bit-neutral to accepts (185/185 parity + full fast suite 3106 green):

1. **Prior-grouping accept restructure.** `engine_full_target` folded the prior into the likelihood
   target, so a param move computed `(L+P)_new − (L+P)_cur` and lost ~1e-14 to catastrophic
   cancellation. Split into `engine_likelihood` (carried as `cur_ll`) + `engine_prior` (recomputed per
   move); every move now assembles `logHR = op + (newLL − curLL) + (newPrior − curPrior)` exactly like
   the runner (`mcmc-runner.ts:4503`). Align moves skip the prior delta (provably 0), topology moves
   already scored bl_prior via `reattach_weight`. Drove **engine-indel 5.7e-14→0.00e+0**,
   **engine-subparam/gtr-exch/gtr-freq/gtr-mix ~1e-14→0.00e+0 on protein-6/8**.

2. **bl-prior summation order.** `log_bl_prior` / `exponentialBranchLengthPrior` summed in map-iteration
   order (Rust FxHashMap arbitrary, TS Map insertion-order — neither canonical), the same class as the
   logIndel fix (a840f559). Canonicalized both to sorted-BranchKey order → **engine-blprior
   1.4e-14→0.00e+0 on all fixtures**. (Also resume-stable, per the checkpoint-resume-safety class.)

**Remaining residuals (every gate still passes at <1e-9):**

1. **★ The align/topology floor (~2–5.7e-14) — CORRECTED DIAGNOSIS 2026-09-26.** This was earlier
   mislabeled "the ReversibleExp eigensolve, mathjs vs nalgebra" — **that was WRONG.** The eigensolve /
   `exp(Q·t)` is already bit-identical (TS routes it through the same Rust nalgebra via WASM, P0.3): the
   components that USE it — `log_history_root_pswm` and `log_sub_history` — are exactly `0.00e+0`. By
   elimination the only non-zero components are the align-density SMIDE forward marginal (`align_nodes`
   logFwd ≤7e-15, `log_align_nodes_prob` ~1.8e-15, measured single-class). The engine's align forward is
   LOG-space (`new_blocky`) vs TS's PROBSPACE (`smide_probspace_forward_full_wasm`) — a real tier difference,
   BUT **converting it was TESTED and REFUTED (2026-09-26):** swapping `align_nodes`'s `get_log_forward` +
   `log_align_nodes_prob`'s `get_log_f` to probspace left the +Γ mix-align gates at exactly 5.68e-14
   (unchanged) ⇒ not the source; reverted. The exact source is STILL OPEN — the floor is present single-class
   (~1.4e-14) + larger under +Γ (~5e-14), in an align-density component the swap didn't touch. NEXT (no more
   guessing): instrument ONE diverging align move's logHR components (log_h1/log_h2/log_rev/log_fwd/newLL−curLL)
   engine-vs-TS, isolate the ~e-14 component, drill in. Two hypotheses refuted: eigensolve + align-forward
   log-vs-probspace. Full record: rust-port.md §18 [D-ulp]. Priority raised:
   a floor this size masks any sub-5e-14 bug in a future align/topology chunk.
2. **DNA-4 small-tree, mixture-logSub gates (~1.4–2.8e-14):** the mixture `logSumExp` reduction hits a ULP
   boundary on that one fixture where protein does not — possibly an association-order match, possibly
   irreducible. Lower priority. Tracked in `doc/plans/rust-port.md` §15 [D-ulp], not as a GitHub issue.
