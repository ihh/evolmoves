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

## Next

- Wire the Rust sweep into `contentKeyedEdgePeel` too (the single-edge peel; a smaller, similar change) —
  optional, and it would remove the current TS cross-reference, so keep one TS reference.
- Phase 1 reverse-density (the deferred `logSplitAndAlignProbDecomposed` acceleration) and Phase 2
  (carried-scored weight, realign winner) remain — see `incremental-subst-clv.md` §9.
