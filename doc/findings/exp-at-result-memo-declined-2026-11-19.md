# The `exp_at` result memo (#192): measured, then DECLINED — and the share figure it corrects (2026-11-19)

**Status: DECLINED by Ian after measurement, with the evidence kept deliberately so the question is
not re-opened on the same wrong premise.** Nothing was built. The measurement is the deliverable.

## What was proposed, and why it looked good

`numerics/matexp.rs reversible_exp_cached` caches the O(n³) *eigendecomposition* per `(q, pi)`, but
every call still pays the O(n³) `exp_at` *reconstruction*. An earlier instrumented pass found
**7.7–9.7× reuse** of `exp_at` results in fixed-generator chains, suggesting ~90% of calls ask for a
matrix the run already built. Ian approved trying it.

## ★ The correction that killed it: the SHARE, not the hit rate

The ceiling on any cache is `share-of-runtime × hit-rate`. The share figure in circulation — and the
one I put in the #192 brief and in CLAUDE.md — was **wrong by 3–10×**, in the direction that mattered.

| | quoted (back-solved) | **measured, AUDIT** | **measured, production default (FAST)** |
|---|---|---|---|
| A=4 | ~3–4% | **0.34%** | 0.28% |
| A=20 | ~10% | **3.2%** | 2.6% |
| A=61 | ~33% | **17.6%** | 9.6% |

Measured two independent ways that agree within 15% (mostly <10%): differenced wall clock with
startup removed, and `(calls/iter × µs/call) / (ms/iter)`, which share no arithmetic. Consistent with
this repo's own 2026-10-25 callgrind profile, where `exp_at` is not a top item at A=20 (the 27.4%
"exp.rs" there is ~77% `pull_up_prob`'s inlined exp, which INC-O2e has since hoisted).

⚠ Note the FAST column is the **production CLI default** (nalgebra BLAS makes `exp_at` cheaper, so
its share is *smaller*); the lib default is Audit, so wasm/TS and the whole gate suite see the larger
column.

**Saying it the way it should have been said the first time:** "7.7–9.7× reuse" describes CALLS, not
TIME. 9.7× reuse of a line item worth 3% of the chain is worth 3% of the chain.

## The reuse premise itself: TRUE, and not inflated by the key conflation

The prior figure keyed on `(n, t)`, which conflates distinct generators of the same size. Re-measured
on true `(Q, t)` pairs, with exact LRU reuse distances (Fenwick tree ⇒ hit rate at *every* capacity):

| config | n | calls | distinct (Q,t) | hit rate | capacity for ≥99% of it | memory there |
|---|---|---|---|---|---|---|
| dna8-base | 4 | 40 027 | 4 043 | 0.899 | 64 | 8 kB |
| prot18-base | 20 | 12 205 | 1 191 | 0.902 | 64 | 205 kB |
| prot18-gtr | 20 | 13 025 | 1 366 | 0.895 | 64 | 205 kB |
| prot18-+Γ4 | 20 | 55 548 | 5 916 | 0.894 | **256** | 819 kB |
| prot18-cat | 20 | 27 772 | 17 137 | **0.383** (ceiling) | 64 | 205 kB |
| codon6-gy | 61 | 29 544 | 6 794 | 0.770 | 128 | 3.8 MB |
| tkfdp pair | **400** | 1 000 | 500 | 0.500 | **512** | **655 MB** |

So the premise holds at A=4/A=20 (89–90%) and is genuinely lower for sampled-generator chains
(77% codon, 38% CAT). Combining the two columns:

| config | achievable AUDIT | achievable FAST |
|---|---|---|
| dna8 | 1.003× | 1.003× |
| prot18-base / -gtr | 1.029× / 1.028× | 1.023× / 1.022× |
| prot18-+Γ4 | 1.026× (only 1.009× at C=64) | 1.020× |
| prot18-cat | 1.063× | 1.052× |
| codon6-gy | **1.156×** | 1.078× |
| tkfdp n=400 | 1.000× | 1.000× |

**In 6 of 8 cells the ceiling is under 1.03×**, and A=20 — the main workload — lands at 1.02–1.03×,
which is precisely the band where this repo has **already measured three consecutive
allocation-shaped refactors as NEUTRAL and reverted them** (history-overlay B1/B2b, and an `exp_at`
hygiene pass that was bit-neutral and A/B neutral at 23.1 vs 22.5 ms). Against prior Phase-2 wins of
2.18× (INC-O2d) and 1.39× (INC-O2e), this is not in the same class.

## Three findings worth keeping independently of the decision

**1. ★ A new silent-wrong-answer hazard the design would have introduced.** `exp_at_inner` branches
on `detgemm::is_reproducible()` — detgemm vs nalgebra BLAS, different accumulation order, **different
bytes** — and the mode is mutated MID-PROCESS by `ExecModeGuard` at 6 sites (`engine/tests.rs` ×4,
`kernels/felsenstein_probspace.rs`, plus `golden.rs` calling `set_reproducible(true)` after dispatch
already set it). A memo keyed on `(gen_id, t)` alone would hand Audit bytes to a Throughput caller.
Any future caching of a value downstream of `is_reproducible()` **must carry an exec-mode tag in its
key.** This generalises beyond `exp_at`.

**2. CAT is the second-best case, not the loss I predicted.** I warned its 983 generators per 120
iterations would thrash the cache to ~zero benefit. The thrash is real (62% cold misses, and the
0.379 ceiling does **not** improve with capacity — C=64 gives 0.3789, C=16384 gives 0.3829, so it is
structural, not a sizing problem) — but CAT has the **highest `exp_at` share at A=20 (15.7%)** because
it rebuilds a per-class F81 generator per occupied DP class: 231 calls/iter vs 102 for fixed LG, on a
chain 2× cheaper per iteration. A 38% hit on a 15.7% share beats a 90% hit on a 3.2% share.
**Lesson: hit rate is the seductive number; share is the binding one.**

**3. The n=400 TKF-DP pair path is cache-hostile in BOTH layers.** It is by far the largest share
measured (**≥68.5% of its chain**, a lower bound — measured under contention), at 31.03 ms *per call*.
But its reuse distances are **entirely** in bucket [256,512), so the hit rate is **exactly 0.000** at
every capacity up to 256 and only reaches 0.500 at C=512 = **655 MB**. Worse, `felsenstein_paired.rs:222`
calls `ReversibleExp::new` **directly** — that path has no decomposition cache at all — yet a
decomposition cache would not help either, because the pair Q tracks the sampled coupling field, giving
~100 distinct generators over ~100 calls. **If the n=400 path is ever worth attacking, it needs a
different algorithmic idea, not a cache.** Recorded as the one place where the runtime actually is.

## The design, recorded in case it is ever revisited

Derived from measurement, not taste, so a future attempt does not rediscover it:
1. Memoise **`log_exp_at`, not `exp_at`** — all 7 CLI configs are 100% `log_exp_at` (`exp=0`); the
   only `exp_at` consumer is the n=400 path that must be bypassed anyway. It also captures the n²
   `dln()` loop.
2. Return a flat row-major **`Rc<[f64]>`, never an owned `DMatrix`** — a hit must be a refcount bump
   (~2–4% of the saving), not a ~420-element allocation at n=20. That allocation is **exactly** what
   the existing decomposition cache's own comment records as having sunk its first cut and regressed
   protein-8.
3. Key = **(content-fingerprint generation id, `t.to_bits()`, exec-mode tag)**. Content fingerprint,
   NOT an insert counter — an evict/rebuild of the same `(q,pi)` would otherwise mint a fresh id and
   orphan its entries, which bites precisely in the thrashing CAT case. `t.to_bits()` not `t`, since
   `==` collapses ±0.0 and fails on NaN. Exact id, not a hash ⇒ no collision risk.
4. **Byte-budgeted capacity per n, plus a hard bypass above ~n=100.** A flat entry count is not merely
   wasteful at n=400, it is the difference between a useless cache and 655 MB; a byte budget alone
   yields ~6 entries there, still paying bookkeeping for a guaranteed-zero hit rate.

## Method note

The workflow was built so it could refuse itself: phase 1 measured the premise and the pipeline
stopped on a `decline`/`build-narrowed` verdict before any code was written. That is the outcome that
happened, and it cost one measurement phase instead of an implementation plus a full re-baseline.
Worth repeating for any perf item whose case rests on a quoted figure nobody has re-measured —
**especially when the quoted figure came from a back-solve rather than a direct measurement**, as the
3–10×-too-high share did here.
