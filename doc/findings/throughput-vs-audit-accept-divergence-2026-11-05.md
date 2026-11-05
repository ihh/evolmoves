# Is a Throughput-vs-Audit ACCEPT divergence reachable? — partial measurement (2026-11-05)

**Status: PARTIAL.** The sweep that produced this was killed mid-flight (CPU contention), so the
agents returned nothing and these numbers are read off their on-disk output by hand. Every figure
below is a file comparison I performed directly; nothing here is inferred from an agent's report.
The workflow is resumable: `Workflow({scriptPath:
'…/workflows/scripts/t41-rust-native-stat-tier-wf_5cc208db-c83.js', resumeFromRunId:
'wf_5cc208db-c83'})` — the Build agent replays from cache, the four Reach agents re-run.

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
