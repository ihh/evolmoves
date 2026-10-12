# CAT moving-alignment repair (§A2 INC-1): alignBranch SHIPPED; alignNode + alignSubtree DEFERRED-BY-NAME

**Date:** 2026-10-11. **Status:** alignBranch-CAT bit-identical + committed (`979f616e`); the multi-branch
realign CAT repair (alignNode, alignSubtree) is deferred pending a native-repro debug of a hook under-correction.

## What shipped (INC-1a, committed `979f616e`, pushed)

The CAT (F2.5) moving-alignment born-only column repair (`onHistoryProposed`, port of
`ts/cluster/cat-repair.ts` `catColumnChangingRepair`) for **alignBranch** — the primary (Holmes-Bruno
Gibbs) CAT realign move. Bespoke arm `align_branch_move_cat` + `cat_realign_fold` + `cat_column_changing_repair`
+ `draw_by_weights` (linear subtractive CRP sampler) in `rust/src/engine.rs`. Gate `§A2-CAT`
(treeScale+branchSlide+alignBranch + reassign/profile/alpha, N=120, full envelope, DNA-4/protein-6/-8,
NON-codon): CAT-Poisson + CAT-GTR + CAT-Poisson+Exp(10)-blPrior — **9/9, maxHRΔ = 0.00e+0**, final z-map +
profiles + K + α + ρ + branch lengths bit-identical, non-vacuous (alignBranch fires 13–30× all accepted,
K up to 5 ⇒ real born-seat corrections). The non-telescoped base-cancellation (plan landmine #3) reproduces
runMCMC bit-for-bit.

## What's deferred (alignNode + alignSubtree CAT)

An attempt to extend the repair to `align_node_move` / `align_subtree_move` (bespoke `cat_arm`/`cat_mode2`
divert into the shared `cat_realign_fold`) surfaced a real bug and was NOT landed:

- **alignSubtree-CAT: confirmed ~6.8-nat logHR divergence** from runMCMC. At the first divergent
  alignSubtree (DNA-4, iter 10): TS `logAccept = kernel(−6.948) + hook(−6.539) + prior(0.021) = −13.466`;
  the engine produced `−6.714` (≈ kernel + prior + hook **≈ +0.21**). So the engine's **hook under-corrects**:
  its born-repair produces a near-base z' (lCatNew ≈ lBaseNew) where TS produces a real CAT correction
  (lCatNew − lBaseNew = −2.23 at that column set).
- **rng stays synced** (mtMis = 0): the per-move child rng is a **discarded fork**, so the alignSubtree
  proposal + born-seat can diverge *inside* a move without desyncing the chain — only that move's logHR/accept
  differs (accMis = 3 where the ~6.8-nat gap crosses the accept threshold).
- **alignNode-CAT was only weakly validated**: the isolated alignNode-only run passed (maxHRΔ = 0.00e+0) but
  all its alignNode moves had hooks ≈ 0 (none exercised a real born-seat correction — all rejected). So
  alignNode-CAT may share the same latent under-correction; it is deferred alongside alignSubtree.

Since `align_branch_move_cat` uses the **same** `cat_realign_fold` + `cat_column_changing_repair` and is
exact (K=5, 30 accepts, real corrections), the divergence is **multi-branch-realign-proposal-specific**
(alignNode 3-star / alignSubtree general recursion), not in the shared repair/fold. Root cause unresolved:
either the engine's multi-branch h_prime / born-persisting split differs from TS, or an alignSubtree-specific
input to the fold (rewind_hr / base-target) differs.

## Why it's hard to debug now (needs a native repro)

WASM has **no stdout** (`eprintln!`/`println!` don't surface) and Rust **panic messages are lost** (they
appear only as `RuntimeError: unreachable`). So the engine's internal components (kernel / hook / lCat / lBase
/ born-persisting split / h_prime) cannot be dumped from the WASM parity gate. Debugging requires a **native
cargo test** (`println!` works) that reconstructs the gate fixture (DNA-4 gapped history + CAT resident) in
Rust and dumps `cat_realign_fold`'s components for the first divergent alignSubtree, compared against a TS
`catColumnChangingRepair` dump. This is a focused follow-up.

## Operational incident (lesson)

The ~300 lines of uncommitted alignNode/alignSubtree engine.rs work were **clobbered** mid-session — a
background agent sharing the working tree (a comprehension workflow reader and/or the parked runner fork)
restored engine.rs to the committed `979f616e`, silently discarding the uncommitted diff. No real loss (the
code wasn't validated), but the lesson stands: **commit engine.rs edits immediately after `cargo check` passes,
before launching background workflows or long gates.** Don't leave large uncommitted engine work in a tree
shared with background agents.

## Next steps (the deferred follow-up)

1. Native cargo repro dumping `cat_realign_fold` components for alignNode + alignSubtree CAT.
2. Localize: does the engine's multi-branch h_prime match TS (full pairwise, incl. internals)? Does the
   born-persisting coord-key split match?
3. Fix to 0.00e+0, with a STRONGER gate that forces alignNode/alignSubtree moves to exercise a real born-seat
   correction (nonzero hook, accepts), not just ~0-hook rejects.
