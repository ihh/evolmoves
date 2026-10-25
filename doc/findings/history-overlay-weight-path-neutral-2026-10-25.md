# History-overlay weight path (B2) is perf-neutral — reverted (2026-10-25)

INC-O2 item 10 (the history-overlay) aimed to eliminate the per-candidate `History` deep-clone on the
reattach / BMTR / align hot path. It was staged A1 → B1 (selection path) → B2 (weight path) → B3 (align).
**B1 shipped (a modest measured win). B2 (the weight-path overlay) was implemented bit-identically, measured
perf-NEUTRAL at every tree/length tested, and REVERTED.** This records why, so it is not re-attempted blindly.

## What B2 did (and that it was correct)

B2 made the realigning `split_and_align` emit its candidate `h′` as a lightweight `HistoryOverlay` diff
(tombstone the `(l,n)` split edge + 3 realign-sampled add-edges over `Rc` bases) instead of the materialized
`add_branch` surgery, retyped `PgaBreakdown.h_prime → enum CandidateHistory { Concrete, Overlay }`, and
materialized only the SELECTED winner — so a reattach move's 2K candidates would stay cheap diffs.

It was **bit-identical**: the full `engine-logsub-parity` backstop was **1012/1012 at exactly 0.00e+0**, a
per-trial debug guard proved `overlay.materialize() == add_branch surgery` field-for-field on every real
realign overlay, and cargo `--features cli` was 161/161 (parallel + serial).

## The measurement (CPU-isolated criterion `engine_chain`, A/B B2+cache vs B2a)

| config | B2a (pre-overlay) | B2+edges-cache | verdict |
|---|---|---|---|
| dna4  L=20  | 41.09 ms | 41.44 ms | ~neutral (+0.9%) |
| dna8  L=30  | 126.26 ms | 126.78 ms | ~neutral (+0.4%) |
| protein6 L=20 | 289.52 ms | 289.28 ms | neutral (−0.08%) |
| protein8 L=24 | 515.38 ms | 515.21 ms | neutral (−0.03%) |
| **protein8 L=160** | 1.3595 s | 1.3525 s | **no sig. diff** (change `[-0.89%, +0.52%, +2.03%]`, **p=0.50**) |

(The first B2 pass, WITHOUT the `edges()` cache, was ~2% SLOWER — the overlay's `edges()` rebuilt an
`FxHashSet` on every reader call; caching the merged tree once in `from_parts` recovered that, landing at
neutral. The neutrality is therefore not an un-optimized-overlay artifact.)

## Why it's neutral — the physical reason (the item-10 premise was wrong)

A per-candidate `History` clone is **bulk memcpy** of the pairwise/seqs `Vec`s — a few µs even at L=160
(~56 candidate clones over the chain × ~2k pairs each ≈ a 2 MB memcpy out of a 1.35 s chain). It was never a
significant cost. The overlay eliminates that memcpy but adds per-read indirection: every `pairwise(bk)` /
`branch_length(bk)` is a 3-element add-scan + tombstone check + two chained map lookups vs one lookup on a
concrete `History`. Crucially the reattach **weight** path READS each candidate ~4× (`log_sampled_paths_prob`,
`log_sub_history_mix` / `score_external_hprime`, `log_indel_history`, the reverse density), so the
indirection is paid ~4× and offsets the single `add_branch` clone it saved. Net ≈ 0.

This is the asymmetry with B1: B1's **selection** path replaced an expensive multi-allocation surgery
(`build_carried_hprime` = delete+merge+split+add) read **once** (build_msa + the up-down peel) ⇒ a real win.
B2's **weight** path replaced a cheap single `add_branch` combine read **many times** ⇒ no win. And in the
mixed chain the dominant cost is the Felsenstein peel + align Forward, not the history clone — so even a real
clone saving would be diluted.

## Decision

Reverted the unpushed B2b commit (`git reset --hard` to B2a). **Kept** A1 + B1 (the measured selection-overlay
win) + B2a (the bit-neutral `HistoryRead` reader genericization — harmless infra, already pushed, and
reasonable groundwork). Kept two independently-useful bits from the B2 effort: this large-L macro-bench
(`protein8_len160_n40`) and a fix for a pre-existing parallel-`cargo test` race (the `exec_mode` global-mode
mutation test vs `engine_move_chain_runs_natively`'s reproducibility self-check — now serialized by a shared
`EXEC_MODE_TEST_LOCK`).

**Do not re-attempt the weight-path overlay for perf.** If B3 (align family) is pursued, measure FIRST — the
align moves resemble B1 (heavy surgery) more than B2, so an overlay there *might* win, but only a measurement
justifies the complexity. The real reattach-weight lever is the Felsenstein/align COMPUTE (INC-O3), not the
history clone.
