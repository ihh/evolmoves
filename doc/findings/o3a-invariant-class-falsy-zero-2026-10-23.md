# O3A — RESOLVED: the +I carried-CLV divergence was a falsy-zero bug in the log-space Felsenstein peel (2026-10-23)

**Status: ROOT-CAUSED + FIXED.** The O3A divergence between the fast carried-CLV scorer and the exact
per-candidate carried logSub was a **genuine core correctness bug** in `ts/felsenstein.ts`, not the
"root-invariance re-derivation" first hypothesised. One character:

```ts
// ts/felsenstein.ts, inside computeFelsensteinMatrix's per-node block sum:
- const logTransitionProb = flatMat[rowBase + (childSymIndex - blkStart)] || -Infinity;   // BUG
+ const logTransitionProb = flatMat[rowBase + (childSymIndex - blkStart)] ?? -Infinity;   // FIX
```

A log-transition of **exactly 0** is `log 1` — a *certain* transition. The rate-0 **+I invariant class**
has an IDENTITY branch matrix, so its log-diagonal is exactly 0; likewise any zero-length branch. In JS
`0` is falsy, so `0 || -Infinity === -Infinity`: the bug silently replaced that legitimate 0 with −∞,
**killing the invariant class** the moment it propagated through a PRESENT INTERNAL node. `?? -Infinity`
keeps a real 0 and still maps genuine out-of-bounds reads (`undefined`) to −∞. This was the ONLY such
`|| -Infinity` in the TS kernel (swept — a one-off, not a class).

## Scope and blast radius
- **LOG-space `computeFelsensteinMatrix` only** → its consumers `ColumnLogProfile` / `logRootProfile` /
  `logHistoryRootPSWM` / the carried-CLV `peelX` pendant leg = the **PSWM + align/attach PROPOSAL** path.
- **+I and +I+Γ only.** +Γ-alone is immune (no rate-0 class, so no identity-diagonal to kill).
- **DB-SAFE.** The production column likelihood is the PROB-space kernel `columnLogProbRescaled`
  (= `ColumnLogProb`, `ts/felsenstein-probspace.ts`), which multiplies the identity (probability 1)
  straight through and was always correct. So **+I posteriors were correct**; the bug only distorted
  alignment/attachment *proposal* densities (mixing, never the stationary law).
- **Rust engine: unaffected, no fix.** `peel_x`'s non-trivial-subtree leg routes through
  `rust/src/felsenstein.rs::column_log_profile_into`, which reads the log-transition DIRECTLY
  (`matrix[...] + lbm[row_base+k]`, no falsy coercion → keeps the identity 0); and
  `engine.rs::log_history_root_pswm` is PROB-space (`column_log_profile_probspace_into`). Both were always
  correct. So the Rust engine was MORE correct than the TS "spec" here — the fix brings TS up to Rust.

## Why every TS↔Rust gate stayed green pre-fix (and the fix is cross-tier-safe by construction)
Every `native-cli-*` and `engine-logsub-parity` gate was green, i.e. TS == Rust on its fixtures. The fix
changes TS output **only** on columns where the invariant class is CONSISTENT (all present leaves share a
residue) AND propagates through ≥1 present internal node. Had any gate fixture contained such a column, TS
(buggy, −∞) would have diverged from Rust (correct, finite) → that gate would have been RED pre-fix.
All green ⇒ no gate fixture hits the buggy path ⇒ the fix is invisible to every currently-green gate.
This is exactly the coverage hole that let the bug survive the whole port: no test directly compared the
log-space peel against the prob-space peel on a +I shared-residue multi-leaf column. (Distinct-residue
columns are immune: the invariant class is −∞ with or without the diagonal, so they never exposed it.)

## The earlier "root-invariance" diagnosis was wrong
A mid-investigation note framed this as the m-rooted carried-CLV combine being non-root-invariant with
the subtree-rooted `ColumnLogProb` for the rate-0 class. That was a mis-read: the probe's `CORE-vs-SCORER`
check showed `computeFelsensteinMatrix` disagreed with `ColumnLogProb` **at the subtree root too**, not
just at `m` — so rooting was never the issue. The real cause is `computeFelsensteinMatrix` dropping the
invariant class at ANY root. (Per the canary rule, a ~1e-14-style "machine-precision floor" read was never
accepted; here the gap was 0.6–31 nats, decisively a structural omission, and it is now exactly 0.)

## Reproduction / gates
- Repro: `ts/experiments/o3a-probe.ts` (evolved 8-taxon +I histories). Worst +I `scoreEdge` vs exact
  `scoreCarriedEdgeSub`: **31.5 nats → 3.4e-13** after the fix. +Γ unchanged (was already 3.4e-13).
- Permanent regression gate: `ts/__tests__/felsenstein.test.ts` →
  `"+I invariant class survives the log-space Felsenstein peel (ColumnLogProfile == ColumnLogProb)"`.
  Minimal deterministic fixtures (2-leaf `(1,2)3`; 3-leaf `((1,2)4,3)5`) with a shared column; asserts
  `logSumExp(logPi + ColumnLogProfile) == ColumnLogProb` to 1e-9. **Teeth-proven**: reverting to `||`
  fails it by 0.64 nats (2-leaf, 1 internal) — single-class and distinct-residue cases are immune (the
  shared-residue cases are the teeth).

## Consequence for O3A perf (now a bounded, tractable increment) — TWO DISTINCT guards, do NOT conflate
There are two separate "use exact on a mixture" guards that the O3A perf win wants to drop. They have
DIFFERENT code paths and DIFFERENT root causes; this fix only touches one of them:

1. **The SELECTION fallback — UNBLOCKED by this fix.** `historyIsAttachDegenerate` (`scoreAll` line 820 +
   the batch path) forces the D3 carried-CLV attach SELECTION (`scoreEdge`) to the exact
   `scoreCarriedEdgeSub` on degenerate multi-class hosts. Its ONLY justification was "`scoreEdge` diverges
   from the exact per-edge score" there — i.e. THIS bug (`scoreEdge`'s `peelX` leg is the log-space
   `computeFelsensteinMatrix`). Post-fix `scoreEdge == exact` to **3.4e-13** on those hosts, the same
   log-vs-prob floor it has on every non-degenerate host, so this fallback is now justification-less and
   removable.

2. **The reattach-WEIGHT fast-path gates — a SEPARATE question, NOT touched by this fix.** `usePeel`/
   `usePeelBatch`/`useFastLogSub` (`mcmc-runner.ts` ~3166) are gated on `subIsSingleClass` because the
   **prob-space up-down `logLHPrime` peel** (`reattach-peel-probspace.ts` `insideProbspace`/`outside...`, a
   DIFFERENT path from the log-space `computeFelsensteinMatrix`) was found to "mis-score the INVARIANT class"
   by ~4 nats under +I (the +I+Γ finding's Bug 1). The `||` fix is in the log-space peel, so it does NOT
   automatically fix the up-down peel's invariant handling. Whether that mis-scoring shares this root cause
   (e.g. if the weight peel routes any leg through `computeFelsensteinMatrix`) or is an independent prob-space
   incremental-CLV limitation is UNKNOWN and must be re-investigated — do not assume removable.

**O3a-perf plan** (`doc/plans/rust-port-optimization-phase.md`): Part 1 removes guard (1) on both tiers —
expected 0.00e+0 cross-tier but UNVERIFIED (the fast peel never ran on a degenerate host in any gate, since
the fallback always pre-empted it; a residual there would be a new canary), and it moves the reference
PROPOSAL trajectory (fast-vs-exact logits differ at ~1e-13 ⇒ occasional selection flips, bit-identical
between tiers but not vs the fallback-ON goldens). Part 2 is the independent investigation of guard (2).
Both are gated across +I/+I+Γ × {4,6,8}-taxon × {DNA,protein} + backstop.
