# O3A — carried-CLV fast peel vs exact: the +I divergence is a root-invariance failure of the m-rooted combine for the rate-0 class (2026-10-23)

**Status: DIAGNOSED, fix DEFERRED to a dedicated increment.** The fast carried-CLV up-down scorer
(`makeCarriedCLVScorer.scoreEdge` / `.scoreExternalHPrime`, `ts/carried-clv.ts`; engine twin
`CarriedClvScorer::score_edge` in `rust/src/engine.rs`) diverges from the exact per-candidate carried
logSub (`scoreCarriedEdgeSub` → `ColumnLogProb`) by up to **31.5 nats** on **evolved +I (or +I+Γ) histories**,
but is **bit-identical (≤3.4e-13) under +Γ-alone** on the same histories. The current production guard
`historyIsAttachDegenerate` (whole-move exact fallback under a multi-class mixture on degree-2 / empty-seq
histories) is CORRECT and makes the live chain exact; this finding is why the FAST path can't simply be
re-enabled (the O3A perf win: ~40% of a +Γ reattach move is this amortizable selection scoring).

## Reproduction
`ts/experiments/o3a-probe.ts` (committed). Evolves degenerate histories with a cheap single-class
alignBranch+reattachMtm chain (5 seeds × 50 iters → 80 distinct visited histories), then scores each under a
fixed +I / +Γ mixture via the REAL production scorers. Worst +I case: hist idx 44, candidate j=6 x=9 l=2 n=7,
`scoreEdge = −188.773` vs `scoreCarriedEdgeSub = −157.305` (gap 31.5). +Γ worst on the same 80: 3.4e-13.
`npx tsx ts/experiments/o3a-probe.ts`.

## Mechanism (pinned, independently, two ways)
On the worst diverging both-present column (col 24: T′ present {0,1,2,10,12} with 0/1/10=residue-10 and 2,12
present-but-empty internals, pendant x present {8,9}, edge endpoint **v=7 ABSENT**):

- `scoreEdge`'s per-column combine `logSumExp_s(logPi[s] + downMsg[s] + restMsg[s] + xMsg[s])` (inside⊗outside
  over the contracted T′, pulled to the attachment node **m**, ⊗ pendant) reconstructs the column CLV **rooted
  at m**, and matches `computeFelsensteinMatrix(h′ rooted at m)[m]` **per block**. So the sweep is internally
  self-consistent with an m-rooted full peel.
- BUT the exact reference `ColumnLogProb` roots at the column's **SubtreeRoot (≠ m)** and returns **−4.604 ≈
  log(w_inv·π(residue-10))** — the column is carried by the **rate-0 invariant class** (all present residues
  are residue-10; the pendant kills the variable class, `xMsg` block = −∞ there). The m-rooted combine gives
  the WRONG invariant-class contribution (diffuse / −∞) → total −11.588 on this column, 31.5 nats over all.
- **So root-invariance FAILS**: for the rate-0 class, rooting the per-column peel at m vs at the subtree root
  are NOT equivalent on a column whose alignment connectivity is broken by indels (edge endpoint v absent /
  present-empty internals / m-adjacent gaps). For rate>0 classes the substitution process smooths this out
  (root-invariant as usual — hence +Γ is bit-clean); the rate-0 identity block cannot, so its "all nodes
  equal" constraint propagates differently per root and the m-rooted combine mis-scores it.
- Both the fast sweep AND `computeFelsensteinMatrix`-at-m share this; only the subtree-rooted `ColumnLogProb`
  is correct. (The probe's `computeFelsensteinMatrix(prefelsTp, restricted-col)` calls ALSO showed spurious
  −∞ on present-empty nodes — a restriction/rooting artifact of the same family; do not chase those as a
  separate `insideProbspace` bug. The real `insideProbspace` `down[v]` is correct; the T′-only
  `inside[v]⊙restAtP[v]⊙logPi` == exact `ColumnLogProb(T′)` to 0.00e+0, variable-class-dominated.)

## Why the fix is non-trivial (both the fork over 2 rounds and a direct follow-up converged here)
A correct 0.00e+0 fix is a genuine **root-invariance re-derivation** of the per-column combine so the rate-0
class is scored consistently with the subtree-rooted exact peel on indel-disconnected columns — in BOTH tiers,
kept bit-identical TS↔Rust, gated across the +I / +I+Γ × {4,6,8}-taxon × {DNA,protein} matrix, then removing
BOTH fallbacks (the D3 selection scorer `scoreAll`/`candidate_logits_for_host` AND the reattach-weight
`useFastLogSub`/`usePeel`/`usePeelBatch` fast-paths, which share the sweep). It is NOT the bounded
residual-chase of Classes A–F.

## Options for the dedicated increment
1. **Root-invariance re-derivation** of the combine (root each column's peel where `ColumnLogProb` does, or
   score the rate-0 class by its closed form — invariant column likelihood = `w_inv·π(r)` iff all present
   residues share `r`, else 0 — and the variable classes via the fast combine; closed-form carries a
   bit-identity risk vs the peel's identity-propagation that must be checked).
2. **Per-column exact fallback** inside `scoreEdge`: use exact `ColumnLogProb(h′ column)` for the (minority)
   indel-disconnected columns, fast combine for the rest. GUARANTEED 0.00e+0 for any over-broad degenerate-
   column predicate `D ⊇ {cols where fast≠exact}` (fast==exact off D). Downside: needs a per-candidate
   `prefelsHp` for the fallback columns (erodes the amortization), and on heavily-evolved histories (many
   empty internals) D can be most columns ⇒ little win — measure the degenerate-column fraction first.

## Recommendation
Keep the current (correct) `historyIsAttachDegenerate` fallback. Schedule O3A as its own focused increment
grounded in the up-down-peel spec, not reverse-engineered from probes at a session tail. The ~40% ceiling is
real but mixture-only; the fix is a central-scorer root-invariance derivation that deserves a clean session.
