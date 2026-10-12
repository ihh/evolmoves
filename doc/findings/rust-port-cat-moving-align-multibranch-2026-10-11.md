# CAT moving-alignment repair (§A2 INC-1): alignBranch + alignNode + alignSubtree ALL SHIPPED (#109 CLOSED)

> **RESOLVED 2026-10-12 (commits `68f255c7` + `8b067163`).** The root cause was NOT a hook under-correction
> but a latent TS **`canonicalizeTree` ledger-reproducibility bug** (it iterated the `Tree` Set in insertion
> order, not content order — the #12 class). Fixed in one line (`68f255c7`, full fast suite 342/0 bit-neutral);
> with it, the alignNode/alignSubtree-CAT diverts wire BIT-IDENTICALLY (`8b067163`, §A2-CAT-NS 6/6 0.00e+0,
> non-vacuous: alignNode 7 + alignSubtree 9 nonzero-hook accepts, K→4/7; independently re-verified 56/0).
> The whole CAT realign-move family (alignBranch + alignNode + alignSubtree) is now bit-identical to runMCMC.
> The original deferral narrative below is retained for the debugging record.

---

# (ORIGINAL, superseded by the resolution above) CAT moving-alignment repair — alignBranch SHIPPED; alignNode + alignSubtree DEFERRED-BY-NAME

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

## ★ ROOT CAUSE — PRECISELY LOCALIZED (2026-10-11, update): internal-node canonical-id divergence in the multi-branch realign surgery

The "~6.8-nat hook under-correction" framing was imprecise. A WASM-readable breakdown channel (thread-local +
getter) over the re-added alignSubtree-CAT divert established, with evidence:

- **The hook / fold / born-seat are CORRECT for multi-branch too** — the FIRST alignSubtree repair is
  bit-identical to TS (`hook=−1.479403, lCatNew=−33.591259, lBaseNew=−31.358084, lCatOld=lBaseOld=−33.374497,
  repairR=2.545531, fwdD=1.791759, revD=0, nPersist=12, nBorn=6, nOccNew=2`). So `cat_realign_fold` +
  `cat_column_changing_repair` + `draw_by_weights` are exact for multi-branch, not just alignBranch.
- **The divergence is in the rebuilt h_prime's INTERNAL node id.** Diffing the full repair sequence
  (CAT-Poisson DNA, tri-move): repairs 0, 1, 3 match exactly; **only repair 2's NEW coord-keys differ** —
  TS `K3,1.0,2.0,6.0…` vs engine `K3,1.0,2.0,5.0…`: identical column CONTENT + seqPos, but ONE internal node
  is labelled **canonical 6 (TS) vs 5 (engine)**. The OLD keys match (input state synced).
- `canonicalize_tree` + `column_coords_key` are correctly ported (alignBranch-CAT, TKF-DP, §A7, reattach all
  pass bit-identically using them). So the divergence means **the engine's multi-branch realign surgery
  (`split_branch` / `add_branch` / `merge_branches` in the alignNode 3-star / alignSubtree general rebuild)
  rebuilds that h_prime with a different internal-node raw-id / local topology than TS**, which
  `canonicalize_tree` (post-order from the max-id root) then renders as 5 vs 6.
- It is **LIKELIHOOD-INVARIANT** (a node relabel) ⇒ the hook, lCat/lBase, counts, AND every non-CAT leaf-MSA
  gate (mix-align, base alignSubtree) stayed bit-identical — so it was invisible EVERYWHERE except the CAT
  coord-key's born/persist accounting. The relabel at repair 2 → a silent state divergence → the first TRACE
  divergence at iter 26 (an alignBranch samples a carried path, logHR 0.0, where TS realigns, logHR −1.9768).

So #109 is a genuine **Phase-1 bit-identity bug in the engine's multi-branch realign node-id assignment**
(currently surfaced ONLY by CAT coord-keys — leaf-observable likelihoods don't care about internal ids). It
gates ALL multi-branch reconcile work (CAT alignNode/subtree, INC-3 alignNode, INC-2 alignNode/subtree — see
`doc/plans/rust-port-onhistoryproposed-consumers.md` §2 risk matrix).

## Next steps (the deferred follow-up — now well-understood)

1. Dump h_prime's **raw** node-id set (engine vs TS — a native cargo repro or a `history_json` export) at the
   divergent multi-branch move; confirm surgery-vs-canonicalize and identify the exact `split`/`add`/`merge`
   that assigns the differing raw id.
2. Align the engine's multi-branch realign node-id assignment to TS's convention. This is SHARED surgery also
   feeding the committed alignBranch-CAT / TKF-DP / §A7 / reattach coord-key gates ⇒ a carefully-revalidated
   increment (re-run ALL those gates + the non-CAT align gates), NOT a quick patch.
3. Then the multi-branch CAT (INC-1b) + the multi-branch variants of INC-2/INC-3 unblock at once, with a
   STRONGER gate forcing nonzero-hook alignNode/alignSubtree accepts (not ~0-hook rejects — the weak-validation trap).

**The independent (non-multi-branch) onHistoryProposed consumers do NOT need this fix** and are done first per
the consumers plan: INC-4 standalone ancestral (logHR≡0), INC-3 alignBranch, INC-2 generic-seam refactor.
