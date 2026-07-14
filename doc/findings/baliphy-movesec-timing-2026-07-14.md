# Moves/sec + per-move-type timing vs BAli-Phy (globins, 2026-07-14)

One matched, CPU-isolated run to (a) establish our mean wall-time per move type and (b) place our
moves/sec + topology-mixing/sec against BAli-Phy.  After this, rely on **ESS/move + the per-move-type
time calibration below** rather than re-timing (reattachMtm cost is ∝ K, batchReattach ∝ N).

## Setup
- **Data:** BAli-Phy's own `Globins/10-globins-Lunter.fasta` — 10 protein seqs, ~159 residues/seq (real
  data, not simulated; the fixture I instrumented BAli-Phy's SPR with, `baliphy-spr-is-gibbs-instrumented`).
- **Model:** LG08 both sides (indel: ours fixed TKF92, BAli-Phy RS07 — so this is sampler+model jointly,
  substitution matched).  Full band (`--band-width Infinity`).  Warm-started (BioNJ+Viterbi).
- **Budget:** ~122 s wall each, nothing else running (`timed-ab-needs-cpu-isolation`).  WASM-f64 engaged.
- **Ours:** `--weight-align 2 --weight-branch 3 --weight-node 1 --weight-spra-pendant-mtm 3
  --weight-batch-reattach 1 --weight-slice-branch 2 --weight-scale 1`.

## Per-move-type mean wall time (ours, L≈159, full band)
| move | ms/move | notes |
|---|---|---|
| batchReattach | **2056** | N=32 candidates × realign-marginal Forward ⇒ ~64 ms/candidate (∝ N) |
| reattachMtm | **876** | K=4 tries ⇒ ~219 ms/try (∝ K; K=1 ≈ frozen-pendant SPRA cost) |
| alignNode | 90 | |
| alignSubtree | 80 | |
| sliceBranch | 65 | peeled 1-branch length Gibbs |
| alignBranch | 59 | Holmes-Bruno Gibbs |
| branchSlide | 11 | |
| treeScale | 11 | best logL-mixer/ms (ESJD/s 70) |

The two topology movers ate **~95 % of the wall-clock** while being ~48 % of proposals.  reattachMtm ∝ K
and batchReattach ∝ N are confirmed by the per-try / per-candidate figures — so ESS/sec at other K/N is
`ESS/move(K) / (K·219 ms)`, no re-timing needed.

## Head-to-head
| | moves-or-iters/s | topology mixing | driver |
|---|---|---|---|
| **Ours** | 1.6 moves/s (194 moves) | RF-jump **0.59/s**; 7 topo-accepts (3.6 %/proposal) | 95 % of wall in the 2 O(L²) realign topology movers |
| **BAli-Phy** | 4.6 iters/s (565 sweeps) | lag-1 RF ≈ 1.0/iter ⇒ **~4.6 RF/s** | ~1 CLV-cached SPR/sweep, no per-candidate O(L²) realign |

**BAli-Phy mixes topology ~8× faster per wall-second (≈4.6 vs 0.59 RF/s).**  The gap is entirely
**per-attempt RUNTIME**, not acceptance and not any BAli-Phy cleverness (`STOP-baliphy-is-not-magic`,
`baliphy-topology-mixing`): our per-attempt net topology-change rate (~3.6 %) is comparable to BAli-Phy's,
but each of our topology attempts costs 0.9–2.1 s (the realign-marginal Forward over the whole pendant on
159-residue seqs), so we get only ~0.76 topology-attempts/s vs BAli-Phy's ~4.6 SPR/s.  BAli-Phy's SPR
scores candidates by CLV-cached full Felsenstein (cheap), not a per-candidate realign DP.

## Takeaways / levers (cost, not acceptance)
- The bottleneck is the **O(L²) realign-marginal Forward per topology attempt**, confirmed quantitatively.
  Levers: the GPU-batched Forward for batchReattach (the whole point of BMTR's batched path — on CPU N=32
  is 2 s/move); a CLV-cached carried-likelihood attach score instead of a full realign per candidate
  (`carried-clv-scorer`, already ~3× and DB-safe, not yet the default topology scorer); reducing the
  realigned span (F2.10 minimal envelope is default-on but full-band was used here).
- Reproducibility side effect now landed: this whole comparison is bit-identical across checkpoint/resume
  (the 2026-07-14 resume-safety fix), so a long globins run can be killed/resumed without perturbing it.

## Caveats
- Single run (as requested — "just one run"); ESS/second is proxied by RF-jump/s (topology is the mixing
  bottleneck).  Indel model differs (TKF92 vs RS07).

## ⚠ ROOT CAUSE of the per-move cost — a PERF BUG, not inherent O(L²) (Ian: "pathologically slow")
The 0.9–2.1 s/topology-attempt is NOT the inherent realign cost — it is a specific un-optimised hot path.
Profiled decomposition (globins, L≈150), each isolated:
- `exp(Q·t)` (`logExpMatrixBlocks`): **0.2 ms** — fine.  Full-tree likelihood (`logTarget`): **7.7 ms** — fine.
- reattachMtm cost is ~linear in K: K=1(inherited) 71 ms, K=2 193, K=4 447, K=8 946 ⇒ **~125 ms per candidate**.
- Per candidate does **~6 `TriadForwardMatrix` DPs and ZERO `smideProbspaceLogForward`** ⇒ **~29 ms per triad
  Forward** — for a 1-D 13-state HMM over ~300 path-length that should be **sub-millisecond** (~30–100× too slow).
- **Cause:** `tkf.ts:TriadForwardMatrix` inner loop is
  `logF[pos][j] = logSumExp(allStates.map(i => logTrans[i][j] + logF[pos-1][i]))` — it **allocates a fresh
  13-element array (`.map`) AND runs `logSumExp` (13 `exp()` + a `log()`) PER CELL**, plus a per-cell
  `logEmitFunc` closure call.  ~3000 cells × 13 `exp()` ≈ 39k transcendentals + 3000 allocations per Forward.
  This is exactly the anti-pattern the probspace conversion eliminated everywhere else
  (`probspace-dp-conversion`: "NO per-cell visits()/alloc/logSumExp") — but the TRIAD / realign DP was never
  converted, so it runs in pure-TS log-space and never touches WASM.  It is the realign hot path (≈6×/move),
  so it dominates every topology move — and IS the ~8× BAli-Phy gap (BAli-Phy's 3-way alignment DP is optimised).
- **Fix (queued):** probspace-convert `TriadForwardMatrix` (+ its traceback) — rescaled multiply-add, no
  per-cell exp/log/alloc — expected ~10–30× on the realign, closing most of the topology-mixing/s gap.  It
  feeds stochastic traceback, so it changes bits ~1e-12 ⇒ re-validate the reattach DB gates + re-baseline the
  trajectory goldens.  A smaller bit-identical micro-opt (hoist the alloc/emit-mask, keep log-space) gives only
  ~1.5–2× because the per-cell `exp()` count is unchanged.
- The earlier BB12029 numbers (reattachMtm 4.6 s, batchReattach 20 s at L≈445) are the SAME bug, worse at
  larger L (the per-cell overhead × more cells) — NOT evidence that the algorithm is inherently that costly.
