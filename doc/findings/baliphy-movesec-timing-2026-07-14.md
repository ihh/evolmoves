# Moves/sec + per-move-type timing vs BAli-Phy (globins, 2026-07-14)

> **Canonical summary (2026-09-24):** `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`, which confirms this finding's conclusion: the gap is runtime per attempt, not acceptance. The memories cited below are machine-local and may be missing; that file is the in-repo record.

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

## ROOT CAUSE of the per-move cost — REDUNDANT per-candidate recompute, not one hot DP (Ian: "pathologically slow")
The 0.9–2.1 s/topology-attempt is NOT inherent — but (correcting a first wrong guess) it is NOT one pathological
DP either.  Profiled decomposition (globins, L≈150), cumulative timers, K=4 move = 445 ms:
| phase | ms/move | % | what |
|---|---|---|---|
| `logHistoryRootPSWM` (subtree Felsenstein PROFILE PEEL, ×2 in AlignNodes) | 116 | 27 | peel m's + x's subtree profile, PER CANDIDATE, fwd AND reverse |
| `logSplitAndAlignProbDecomposed` (reverse density) rest | ~110 | 25 | its own `BuildMSA(h')` + `logAlignNodesProb` (another peel) |
| `SplitAndAlign` rest | ~55 | 12 | SampleMidpoint triad + `StatePathToPairAlign` |
| `logTarget` ×2 (full-tree likelihood) | 97 | 22 | logLHPrime + **logLHistory (REDUNDANT — same value every candidate)** |
| WASM realign Forward (`makeSmideForwardAsync`) | 22 | 5 | this part is already WASM + fast |
| single `exp(Q·t)` 0.2 ms; one full-tree likelihood 7.7 ms — both fine | | | |

So the cost is **genuine work recomputed redundantly per candidate with no CLV caching**, spread across profile
peels + the reverse density + the likelihood — NOT a single 10–30× hot loop.  (A first pass blamed
`TriadForwardMatrix`'s per-cell `logSumExp`+alloc and probspace-converted it; measured win was only ~5%, so that
change was REVERTED — the triad forward is a small slice, not the bottleneck.  Lesson: profile with cumulative
timers before claiming a bottleneck.)

**BAli-Phy is ~8× faster here because it CLV-caches** the Felsenstein/alignment DPs and scores candidates
incrementally; we re-peel whole subtrees per candidate.  This is the same finding as `regraft-branchlen-bottleneck`
and the `carried-clv-scorer` (an incremental peel that is ~3×, DB-safe, but NOT wired into the realign weight).

**Realistic bit-IDENTICAL levers (no DB re-validation; ~ combined 25–35%):**
- **Hoist `logLHistory`** out of the per-candidate `reattachWeight` — it is `logTarget(history)` (fwd trials) /
  `logTarget(hPrime)` (reverse trials), the SAME value for every candidate in its stratum.  ~11%.
- **Cache the x-side profile** `logHistoryRootPSWM(hx, x)` across a move's K length-tries — x (the pruned
  subtree) is candidate-INVARIANT within a single-target move, so its profile is identical.  ~13%.
- The m-side profile does change per candidate (depends on the split lengths l_lm/l_mn) — only a real CLV cache
  (reuse the fixed l-/n-side CLVs, re-propagate only the split branch) removes it; that is the larger
  `carried-clv`-style architecture change for full BAli-Phy parity.
- BB12029 (reattachMtm 4.6 s, batchReattach 20 s at L≈445) is the SAME redundancy, worse at larger L.

## P3 CLV amortization — primitive built + validated, single-target wiring REGRESSED (2026-07-14)
Built the amortized peel (`reattach-marginal.ts`: `contentKeyedEdgePeel` + `midpointColumnPSWMForSplitFromPeel`)
that produces m's PSWM `seqm` for a SAMPLED (gapped) midpoint from ONE peel of the contracted tree — bit-for-bit
== `logHistoryRootPSWM(h_m, m)` (parity-pinned ~7e-15 incl. gapped columns, `reattach-marginal-gapped.test.ts`,
COMMITTED). The linchpin: every m-column with m removed is content-identical to one contracted column, so
content-key the directional messages. This is the correct P2/P3 primitive Ian remembered.
- **Wiring it into the SINGLE-TARGET reattachMtm weight MEASURED a 2.4× REGRESSION** (476 → 1129 ms/move, K=4,
  globins) — REVERTED. Two reasons: (1) single-target has only K candidates on ONE edge, but the wiring builds
  **4 full peels/move** (fwd+rev edge × forward-stratum + reverse-stratum) — amortizing one peel over K=4 tries
  can't pay for the extra up-front peels; (2) the `midpointColumnPSWMForSplitFromPeel` APPLY is NOT cheaper than
  the re-peel it replaces — it does `BuildMSA(h_m)` + a per-column **sorted-string content key** + two
  (uncached) `logExpMatrixBlocks` matrix-exps + `pullUp` per column. The string-keyed column lookup is the killer.
- **Where amortization CAN pay (not built):** the BATCHED BMTR path (N≈32 candidates on N DIFFERENT edges) peeled
  with the WHOLE-TREE up-down cache (`makeCarriedCLVScorer`'s `insideOutsideMessages`, already used for the
  *selection* surrogate) — peel once, reuse for ALL edges — PLUS a cheap (integer-indexed, not string-keyed) apply.
  That's the genuine lever, but it's the batched (non-default) move and needs the cheap-apply rewrite. Lesson
  (third failed perf premise this session): the peel-once idea only wins with MANY candidates per peel AND a
  genuinely cheap apply — verify both by measurement before wiring.

## Crossover K — derived, then MEASURED (constants worse than idealized; 2026-07-14)
Op-count model (L cols, b branches, A alphabet): C_repeel ≈ L·b·A²; C_peel ≈ 2·L·b·A² (inside+outside);
C_apply ≈ 2·L·A² (no factor b, IF the per-column lookup is O(1)). ⟹ **crossover K > 2b/(b−2) ≈ 2–3,
alphabet-INDEPENDENT** (A² cancels). The v1 apply's per-column SORTED-STRING key (O(N log N)) made
C_apply ≈ C_repeel ⇒ no crossover; the O(1) packed leaf key (`columnLeafKeyPacked`, bit-parity kept)
dropped C_apply to 0.35× C_repeel.
- **MEASURED (globins b=17, L=159, A=20):** C_repeel **17.9 ms**, C_peel **133 ms (7.5×!)**, C_apply
  **6.2 ms (0.35×)** ⟹ real crossover **K ≈ 11**, not 2–3.
- **Why 7.5× not 2×:** outside `insideOutsideMessages` 81 ms + inside `computeFelsensteinMatrix` 39.5 ms
  + precompute 2.3 ms. Two compounding factors: (1) inside+outside ≈ 2×; (2) the peel runs the SLOW TS/mathjs
  Felsenstein while the `logHistoryRootPSWM` it replaces uses the FAST probspace/WASM path (~2× more: raw
  `computeFelsensteinMatrix` 39.5 ms is itself 2× the 17.9 ms fast re-peel). The `.toArray()` conversion
  (0.15 ms) is NOT the issue.
- **Implication:** needs >11 candidates PER PEEL. Single-target reattachMtm (K=4 on ONE edge) LOSES; per-edge
  peel for BMTR (1 candidate/edge) LOSES; only BMTR **whole-tree up-down** (N≈32 over ONE inside-outside pass)
  crosses (32>11) — ~1.5× on seqm, and not built.
- **Lever to make it broadly worthwhile (crossover→~3):** reimplement the inside-outside peel in the FAST
  probspace path (the `probspace-dp-conversion` remaining work on the up-down cache) + drop the apply's
  redundant `BuildMSA(h_m)`. Substantial, DB-critical. BANKED (committed): the validated gapped primitive +
  the O(1) leaf key — not wired (would regress at any K<11).

## A: probspace peel + K-switch WIRED (single-target) — WASM note (2026-07-14)
Probspace-converted the amortized peel (ts/reattach-peel-probspace.ts) ⇒ C_peel 7.5×→1.9× C_repeel,
crossover 11→**2.3** (matches theory 2b/(b-2)=2.27). Wired into single-target reattachMtm gated by
K≥kStar(b)=ceil(2b/(b-2)) (globins kStar=3). Net WIN vs the re-peel: K=4 482→438, K=8 1012→801,
K=16 1998→1522 ms/move (grows with K). Bit-parity ~8e-15 (drop-in), reattach DB gate PASS,
resume-invariance + goldens + full fast suite (2887) green.
- **WASM:** the re-peel (`logHistoryRootPSWM→logRootProfile`) IS WASM (C_repeel 17.7 ms wasm vs 52.8 ms ts;
  shim loads under tsx via the getBuiltinModule fix). The amortized peel/apply are pure TS probspace. The
  amortization wins ANYWAY against the WASM re-peel (a 2.5 ms TS apply replaces a 17.7 ms WASM re-peel per
  candidate). WASM-ing the peel would push crossover <1 — a follow-up lever, biggest for BMTR (one
  whole-tree peel over N≈32 candidates ⇒ ~5× on seqm already in TS).

## A2: BMTR whole-tree peel WIRED — measured ~1.2× (seqm is ~20% of the move; 2026-07-15)
The branch-axis amortization anticipated above. `contentKeyedWholeTreePeel` (reattach-marginal.ts) does
ONE inside+outside probspace sweep of the contracted tree (rooted at the max-id node); `forEdge(l,n)`
reads back the per-edge {@link ContentKeyedEdgePeel} — a **6e-15 drop-in** for a direct per-edge
`contentKeyedEdgePeel` call, BOTH orientations, incl. gapped `[lm-]`/`[-mn]` m-columns
(`reattach-wholetree-peel.test.ts`), so the downstream `pruneGraftAlignForward` `peels` seam is
UNCHANGED and the whole batch inherits the single-target validation.
- **The complementary-offset subtlety:** the raw lSide/nSide differ from the per-edge peel by a
  per-column constant (the two rootings split the total log-scale differently between the edge's two
  messages); it CANCELS in seqm = pullUp(lSide)+pullUp(nSide) (pullUp is log-linear), which is the only
  thing the seam consumes. So the invariant is seqm-parity, not raw-message-parity.
- **Correctness of the R-rooted extraction:** for a tree edge {p (R-parent), c (R-child)}, the c-side
  message = down[c] (inside, incl. c's emission), the p-side = restAtP[c] ⊙ emission(p) (a node's
  emission is only ever in its inside CLV, so p's is folded back). In the BMTR contracted tree only
  LEAVES are observed and a leaf is always a child, so the emission(p) fold is a no-op in practice.
- **Wired** into the batched non-defer path (`usePeelBatch`, gated realign/undated/non-deferred and
  N≥kStar(b); memoized per base-history, reused across all N fwd candidates + the shared reverse (i,k)).
  Small trees (b≤4 ⇒ kStar=∞) and N<kStar ⇒ re-peel ⇒ BIT-IDENTICAL (reductions/goldens preserved).
- **MEASURED (globins b=17, L~159, protein/LG, N=8/16/32, idle box):**
  peel-OFF (re-peel) 1468 / 1894 / 1900 ms/move ; peel-ON 1275 / 1529 / 1547 ms/move ⇒
  **1.15× / 1.24× / 1.23×**. Modest, and HONEST about why: the seqm re-peel is only ~20% of a BMTR
  move — each candidate STILL runs its own pendant Forward (the irreducible per-candidate cost the peel
  does NOT touch). Batching those Forwards is the deferPendant + GPU path (separate). So the whole-tree
  peel removes ~all of the seqm cost (2N re-peels → 2 peels + 2N cheap applies) but that cost is a
  minority of the move. Gates: whole-tree parity (6e-15) + reductions + goldens + resume-invariance green.
