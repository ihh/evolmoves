# Rust-port Phase 0b — up-down sweep in Rust — SHIPPED

Date: 2026-09-24. Branch: `rust-port-p0-kernel-gaps`. Plan: `doc/plans/rust-port.md` §5 (P1);
`doc/proposals/incremental-subst-clv.md` §8b.

## What

The regraft-candidate peel's inside+outside (up-down) sweep — the ~25% "regraft peel" self-time in the
2026-09-24 profile (`rust-port.md` §2) — now runs in the Rust crate. This is the first "P1 in Rust"
increment: it ports the dense numeric core of `ts/reattach-peel-probspace.ts` (`insideProbspace` +
`outsideProbspaceRestAtP`) while the column-keying / reuse orchestration stays in TS, exactly as §8b
prescribed.

- **Rust** (`felsenstein_probspace.rs`): the INSIDE pass is P0.1's shared `prune_column_probspace_into`
  (fills the per-node CLV = `down`). Added `updown_column_probspace_into` — the OUTSIDE pass, mirroring the
  TS `outsideProbspaceRestAtP` node-for-node (preorder over the reversed postorder; per-child `pullUp`
  cache; `restAtP[c] = above ⊙ Π_{c2≠c} childUp[c2]`, rescaled; all-ones root mask — the
  `contentKeyedWholeTreePeel` convention) — and reads BOTH messages out in log space
  (`ln(prob)+logScale`, −∞ for 0). New `FelsensteinUpDownScratch` (inside CLV + outside `A_out`/`restAtP`/
  `childUp` buffers, allocate once).
- **WASM** (`wasm_api.rs`): `felsenstein_batch_updown` — ONE dispatch over all columns, returns a single
  `2·n_columns·n_nodes·A` buffer (`down` block then `restAtP` block). Same input marshalling as
  `felsenstein_batch_columns_log_prob`, with a single `root` replacing per-column subtree roots.
- **TS** (`ts/wasm/felsenstein-wasm.ts` `felsensteinBatchUpDown`): builds the flat buffers, returns
  `{ downFlat, restFlat, nNodes, A, nCols }`; `null` when WASM is unavailable. `reattach-marginal.ts`
  `contentKeyedWholeTreePeel` calls it (TS-sweep fallback via `setRustUpDownDisabled`), and builds
  `logExpMap` LAZILY so the Rust path skips the per-branch mathjs `.toArray()`.

## Correctness — BYTE-IDENTICAL

The Rust probspace sweep and the TS probspace sweep are the SAME algorithm (same exp'd transitions via the
wasm `f64::exp` = `det_exp`, same left-to-right rescale order), so the messages match **bit-for-bit**:

- `felsenstein-updown-rust-parity.test.ts`: Rust `down`/`restAtP` per column per node vs the TS
  `insideProbspace`/`outsideProbspaceRestAtP`, gapped DNA + gapped protein — **maxDown = maxRest = 0.00e+0**.
- `reattach-wholetree-peel.test.ts`: `forEdge(l,n)` (now Rust whole-tree sweep) == `contentKeyedEdgePeel`
  (still TS sweep — the independent reference) edge-by-edge — passes unchanged.
- BMTR reductions, the `attachment-proposal` / `branch-length-migration` / `deferred-reattach-batched`
  goldens, reattach/carried-clv/mcmc (22 suites / 101 tests), and the full fast suite — all green, **no
  re-baseline** (byte-identical ⇒ the DB gates cannot move; `reason-dont-experiment-for-db`).
- Rust unit `updown_inside_matches_profile_and_outside_finite`: `down_log[root]` == the standalone probspace
  profile (P0.1 inside), outside finite/no-NaN.

`contentKeyedEdgePeel` was deliberately left on the TS sweep so it remains the independent reference the
whole-tree-peel gate pins the Rust sweep against.

## Speed

Microbench, `contentKeyedWholeTreePeel`, 8-leaf protein, 150 columns, Rust vs TS sweep (CPU-isolated):
**TS 128.6 ms/peel → Rust 35.0 ms/peel = 3.67×** — matching the §8b estimate (~3× on the sweep, the
bottleneck). This is the ~25% "regraft peel" hot spot; the sweep is amortised across all BMTR candidates,
so the win lands per topology move.

## carried-CLV scorer — the SAME Rust sweep was tried and MEASURED SLOWER → reverted

The obvious next byte-identical win was to route the carried-CLV SELECTION scorer's T′ up-down
(`makeCarriedCLVScorer` → `getUpDown`) through the same `felsenstein_batch_updown` kernel. It was
implemented (eager batch precompute of every distinct contracted column, populating `upDownCache`), proven
**byte-identical** (A/B `Object.is` on `scoreEdge`, protein + DNA), and MEASURED — **1.45× SLOWER**
(build + score-all-edges, 8-leaf protein 150 cols: TS 16.4 ms → Rust 23.9 ms). Root cause:

- The scorer sweeps the CONTRACTED tree T′ (x pruned, path merged) — SMALLER than the full tree, and its
  columns dedup heavily by content key — so the per-column TS probspace sweep (`getUpDown`, already the fast
  tier since incremental-subst-clv Phase 0) is cheap.
- The eager batch sweeps ALL distinct contracted columns (the lazy `getUpDown` computes only the ones
  actually queried), and adds the crossing + the per-column-per-node output copy. On a small contracted tree
  that overhead exceeds the sweep saving.

So the carried-CLV scorer STAYS on the TS probspace sweep; only `contentKeyedWholeTreePeel` (the full-tree
BMTR peel, where the batch amortises over the whole tree) gets the Rust sweep. This is the plan's "measure
before wiring — it's bitten three times" discipline (incremental-subst-clv §8 risk #1) doing its job. The
`setRustUpDownDisabled`/`rustUpDownEnabled` toggle now lives in `felsenstein-wasm.ts` (with the kernel shim).

## Next

- Wire the Rust sweep into `contentKeyedEdgePeel` too (the single-edge peel; a smaller, similar change) —
  optional, and it would remove the current TS cross-reference, so keep one TS reference. (Likely to lose
  for the same small-tree reason the carried-CLV batch did — measure first.)
- Phase 1 reverse-density (the deferred `logSplitAndAlignProbDecomposed` acceleration) and Phase 2
  (carried-scored weight, realign winner — DB-relevant) remain — see `incremental-subst-clv.md` §9.
