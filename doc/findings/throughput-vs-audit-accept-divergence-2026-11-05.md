# Is a Throughput-vs-Audit ACCEPT divergence reachable? — measurement (2026-11-05, resolved 2026-11-19)

**Status: the central question is RESOLVED; one claim below is superseded.** Read the
§"Resolution (2026-11-19)" section at the end before using any verdict in the body — the body is
preserved as the record of what was measured on 2026-11-05, including a reading of mine that later
turned out to be wrong, but two of its conclusions have since moved:

1. The open question in Result 1 — *conditioning or a mis-scoring?* — is **settled: conditioning**,
   by a high-precision reference. Neither tier is wrong at `t ~ 1e-13`.
2. Result 2's "0 of ~79 realistic-bl pairs diverged" is **superseded**: a realistic-branch-length
   accept divergence was subsequently found. But see the resolution for why that hit probably does
   *not* mean what it appears to, and why task #190 may remove it.

The original sweep was killed mid-flight (CPU contention), so the agents returned nothing and the
numbers below are read off their on-disk output by hand. Every figure is a file comparison I
performed directly; nothing here is inferred from an agent's report. The workflow is resumable:
`Workflow({scriptPath: '…/workflows/scripts/t41-rust-native-stat-tier-wf_5cc208db-c83.js',
resumeFromRunId: 'wf_5cc208db-c83'})` — the Build agent replays from cache, the four Reach agents
re-run.

## Why the question matters

T4.1's unique job (`doc/plans/rust-port-ts-retirement.md`) is to guard the tiers where exactness is
DELIBERATELY abandoned, because golden fixtures cannot apply there by construction. The native
binary's DEFAULT is `ExecMode::Throughput` (reassociated / `wide::f64x4` SIMD); `--reproducible`
selects `Audit`. The plan's measured baseline was: on all four frozen golden cells the per-move
trajectory digest differs 4/4, `trace.tsv` differs 2/4, and **`out.sto` differs 0/4** — the tiers
disagree in `log_hr` bits WITHOUT flipping an accept. If that holds generally, a state-based flux
re-proof is VACUOUS and job 2 has no CPU half.

## Result 1 — a genuine ACCEPT divergence EXISTS, in the degenerate branch-length regime

Four cells (the sweep agent named them `HIT_*`/`HITP_*` itself) under
`scratchpad/work/`: `HIT_prot4_blE13_pinned_n1500_s{2,3,19}` and
`HITP_prot4_blE13_blprior_n1500_s2`. Fixture: the 4-taxon LG protein `amp_lg_prot4` family with
**every branch length pinned to ~1e-13**; 1500 iterations.

**The control passes in all four:** each tier is self-reproducible (`aud_a` == `aud_b` and
`thr_a` == `thr_b`, byte-for-byte), and Audit != Throughput. So these are genuine tier differences
in the sampled state, not run-to-run nondeterminism.

**Strongest available evidence — accept COUNTS differ** (`HIT_prot4_blE13_pinned_n1500_s19`,
`--move-stats`, accepted/proposed):

| move | Audit | Throughput |
|---|---|---|
| alignNode | 88 / 198 | 77 / 198 |
| alignSubtree | 77 / 337 | 65 / 337 |
| reattachMtm | 8 / 772 | 10 / 772 |

Final logL after 1500 iterations: **−231.49989460927924 (Audit) vs −244.38533464677963
(Throughput)** — ~12.9 nats apart. At **iteration 1** the logL already differs by ~0.109 nats
(−392.3439180160857 vs −392.23524769948517), which is far above ULP scale.

⚠ **That 0.109-nat gap at iteration 1 does NOT have the reassociation signature** by this project's
own rule of thumb ([[audit-bit-identity-depends-on-inlining]]: a large early gap means a different
QUANTITY is being scored, not a reordered sum). The competing explanation, which is specific to
this regime, is **catastrophic cancellation**: at `t ~ 1e-13`, `exp(Q·t) → I` and the peel sums
quantities that nearly cancel, so a reordered sum can have a large RELATIVE error legitimately.
**These two readings are not distinguished by the data here, and the distinction matters** — if it
is a mis-scoring rather than conditioning, it is a Throughput-tier bug, not a reproducibility gap.
Resolving it needs a high-precision reference at those branch lengths, not another chain.

## Result 2 — at REALISTIC branch lengths the divergence stays at trace-ULP and flips no accept

★ **This corrects my own first reading of the ladder, which was wrong.** The agent built an
amplification ladder (`amp_<model>_<exp>.sto` with `.t0`/`.t1` outputs, exponent = the pinned
branch-length scale). I initially read `amp_lg_prot4` "differing at every rung including exp 0" as
a state divergence at normal branch lengths. It is not: **those `.sto.t0`/`.t1` files are TRACES**,
and the differences are ~1 ULP in `log_likelihood` with the structural columns
(`tree_height`, `total_tree_length`, `alignment_length`) BYTE-IDENTICAL. E.g. `amp_lg_prot4_0`
(normal lengths 0.1/0.3/0.2/0.4/0.2/0.1), rows 1-3:
`-94.8598061439308` vs `-94.85980614393078`, `-92.83396375724294` vs `-92.83396375724296`.
That is exactly the known reassociation baseline.

Ladder summary (`.t0` vs `.t1`, trace-level):

| family | verdict across exponents 0…16 |
|---|---|
| `amp_lg_prot4` (LG protein, 4 taxa) | differs at EVERY rung (~1 ULP logL, structure identical) |
| `amp_c10_globins` (C10 profile mixture) | identical at every rung |
| `amp_dna_gtr` | identical at every rung |
| `amp_ecm_gy` (codon GY94) | identical except exponent 4 |

Across the whole sweep: **83 complete Audit/Throughput `out.sto` pairs compared, 4 differing** —
and all 4 are the pinned-~1e-13 cells of Result 1. No realistic-branch-length cell produced a
state divergence before the sweep was killed.

## What this does and does not establish

**Established:** a Throughput-vs-Audit accept divergence is REACHABLE, with the
self-reproducibility control passing and accept counts as the witness. So the Throughput tier can
in principle escape the golden tier, and job 2 is not vacuous *as a matter of possibility*.

**NOT established** (and must not be reported as if it were):
- That it is reachable at branch lengths anyone actually runs. 0 of ~79 realistic-bl pairs diverged.
  Per [[a-null-measurement-proves-less-than-you-think]] that is "0 at the scale run" (chains of
  1500–50000 iterations, a handful of seeds per family), NOT "cannot happen".
- Whether the 1e-13 divergence is conditioning or a mis-scoring. Named above; unresolved.
- Anything about the GPU-f32 tier, which is separately bounded in the T4.1 plan entry: `--gpu` on a
  `--features cli` build sets the mode, offloads nothing, and is byte-identical to Throughput — a
  false null that looks like a clean run.

**The design consequence**, when T4.1 resumes: a harness whose non-vacuity is keyed ONLY to the
pinned-1e-13 family would be guarding a regime users do not run, while the golden tier already
covers realistic configs (identical `out.sto`). Either find a realistic-bl hit with longer chains,
or scope job 2 honestly as covering the degenerate regime plus whatever the GPU half can be made to
cover. Both options are legitimate; silently gating the easy regime and calling it tier coverage is
not.

## Provenance

Branch `rust-port-p0-kernel-gaps`; binary built `--release --features cli` (exit 0 verified), Audit
digests on all four frozen golden cells byte-equal to their minted goldens 4/4, which independently
confirms `--reproducible` is the path the goldens were minted under. The on-disk sweep outputs live
under the session scratchpad and will not survive it; the fixture recipe (take a 4-taxon LG protein
Stockholm, pin every branch length to the target scale) regenerates them.

---

# Resolution (2026-11-19)

## 1. The 1e-13 divergence is CONDITIONING, not a mis-scoring

Settled by the instrument Result 1 said it needed — an **80-digit (mpmath) reference** at those
branch lengths, rather than another chain. Three independent signatures, all measured:

- Absolute error in `exp(Q·t)` is **flat at ~2e-15 across sixteen decades of `t`, in BOTH tiers**.
  Both are backward-stable; relative error on the off-diagonals is therefore exactly ∝ `1/t`.
- At the logL level **`err × t` is constant** (1.65e-14 … 4.82e-14, a factor of 2.9 over twelve
  decades). A fixed mis-scored term predicts `err` constant instead, i.e. `err × t` spanning 1e16.
  The data sits on the conditioning prediction and 1e16 away from the defect prediction.
- At `t = 1e-13` **both tiers are 0.44–0.48 nats from truth while differing from each other by
  0.041** — each ~11× further from truth than from the other, so neither can be called wrong.
  Throughput is the closer tier at 7 of 8 rungs and the entry-level split is 5/5, a coin flip,
  which is what conditioning predicts and the opposite of a mis-scoring.

**Mechanism.** `ReversibleExp::exp_at` forms `P = U·diag(e^{λt})·Uᵀ`, which tends to the identity as
`t → 0`. For `i ≠ j` the true entry is O(t) but is computed by **cancelling** `n = 20` terms of
magnitude O(1), so the condition number is ∝ `1/t`. Audit routes that matmul through `detgemm`
(fixed combine, no FMA); Throughput uses nalgebra BLAS (AVX + FMA).

★ **My ⚠ note in Result 1 was reasoning from a rule of thumb outside its domain**, and the
correction is worth more than the result. The rule — *a large gap at an early iteration means a
different QUANTITY is being scored, not a reordered sum* — tacitly assumes a **well-conditioned**
computation, so that reassociation perturbs by ~1 ULP. Under condition number `1/t` it is false:
reassociation legitimately moves logL by `eps/t`, which is large and appears immediately, mimicking
a defect exactly. Usable test before invoking the heuristic: **is the quantity obtained by
subtractive cancellation?** Cheap discriminator needing no reference: **does the gap scale with
`1/t`?** Recorded as [[early-large-gap-heuristic-has-a-conditioning-exception]].

## 2. The same pathology has a SECOND route, and that one WAS a live silent wrong answer

The `t → 0` route above is benign (both tiers near-truth, no user runs 1e-13 branches). The same
pathology reached through the **equilibrium frequency** was not. In the de-symmetrisation step

```
P_ij = (1/√π_i) · P_sym_ij · √π_j
```

the `1/√π_i` amplifies `P_sym`'s *absolute* noise by `1/√π_min`. A sampled CAT profile component at
**3.3e-61** turned ~1e-16 of round-off into `exp(Q·t)` entries of **8.4e13** — not a probability —
a per-column log of **+32 nats**, and a `--sample-cat` chain on the globin benchmark reporting
**logL = +4817** (seed 1) / **+15045** (seed 10) while **exiting 0**. Confirmed to be a genuine
return value, not a reporting artefact, by checkpoint/resume. Shared TS+Rust defect (both tiers call
the same Rust eigensolve). That is task **#189**: fixed, validated, and the reason `log_exp_at`'s
`max(v, 0)` clamp made it silent rather than loud.

So the two routes are **one phenomenon — fixed absolute round-off against a vanishing signal** —
and task **#190** reformulates to kill both at source (symmetrised-basis peel so `1/√π` leaves the
recursion; identity-explicit `expm1` form so no O(t) result is obtained by cancelling O(1) terms),
retiring #189's `PI_COND_FLOOR` stopgap and the `max(v, 0)` clamp with them.

## 3. Result 2 is superseded — but the replacement is weaker than it looks

A realistic-branch-length accept divergence between the tiers **was** subsequently found
(`--sample-cat`, globin benchmark, seed 202), and the lever turned out to be **data size, not chain
length** — which is why the original sweep's long chains on small fixtures missed it.

⚠ **Do not read that as "well-conditioned configs diverge."** The hit was found with
`--sample-cat`, which is precisely the owner whose sampled profiles reach `π ~ 1e-61` — i.e. the hit
is plausibly the **same conditioning pathology by the π route**, at ordinary branch lengths, rather
than independent evidence that a well-conditioned computation can diverge. That distinction is not
yet resolved by measurement, and it has a concrete consequence: **#190 may remove this hit**, since
it removes the amplification that (on this reading) produces it.

**Therefore T4.1's job-2 non-vacuity question is OPEN again, and should be re-measured AFTER #190
lands, not before.** The honest statement today is: the only Throughput-vs-Audit accept divergences
ever measured are in configurations where the peel is ill-conditioned, and the reformulation that
fixes the ill-conditioning is in flight. If after #190 no divergence is reachable at any realistic
configuration, then a CPU state-based flux re-proof is **vacuous by construction** and job 2 should
be scoped to the GPU-f32 half and said so plainly — not gated on a regime nobody runs.

Per [[a-null-measurement-proves-less-than-you-think]], none of this licenses "cannot happen": it is
"not reachable at the scales measured."
