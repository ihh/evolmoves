> ⛔ **SUPERSEDED IN PART (2026-12-11) — see `baliphy-peel-isolation-2026-12-11.md`.**
> Every per-call figure taken from BAli-Phy's toggled profile in this file is **inflated 8.8x**:
> callgrind's `calls=` under `--toggle-collect` is not the entry count (their gemv claims
> 3,667,612 calls; its prologue executes 417,008 times).  The claim that **work volume is equal
> (2.41 vs 2.34 full peels/attempt) is RETRACTED** — corrected, they peel **13.3x less** tree per
> NNI attempt (1,539 vs 20,434 branch-columns), and their kernel costs **1,239 Ir per
> branch-column** against our 3,235 (**2.61x**, not the 1.59x stated here).  Totals per attempt,
> which need no per-call denominator, are unaffected.

# Per-move cycle parity vs BAli-Phy — SPR is AT PARITY; NNI is 9-12x off, and the cause is LOCALITY

**2026-12-11.**  Ian's bar: *"we must match (or beat) BaliPhy both at CPU cycles per move (when
hyperparams are exactly matched) for EVERY major move, and also in RFdist/sec"*, clarified as
*"compare directly equivalent moves where they exist, narrowed down to those moves.  Wherever it is
possible to compare apples to apples, our apples should be at least as fast as baliphy's exactly
equivalent apples."*

This is the first half: **per-move cycles, directly equivalent moves, both measured in callgrind
instructions.**

## 1. Method — how each side's per-move cost was isolated

- **Ours:** run a chain with ONLY that move at weight 1, difference `-n 12` against `-n 4` to subtract
  startup ⇒ Ir per attempt.
- **Theirs:** no move-weight controls exist, so **`--collect-atstart=no --toggle-collect=<move entry>`**
  — callgrind counts only instructions executed inside that move — divided by that move's own
  `$BALIPHY_MOVE_STATS` trial count.  ⚠ valgrind DEMANGLES by default, so the toggle pattern must be the
  demangled name (`'sample_SPR_all*'`); a mangled `_Z14sample_SPR_all…` silently collects NOTHING (a
  349-byte empty profile).
- ✔ **Denominators validated, and they are not naive:** `sample_SPR_all` is called **12x** but records
  **30 trials** (it loops branches internally); `three_way_topology_sample` is called **691x** for **271
  trials** because it returns immediately on a leaf branch — and 691 x (9 internal / 21 branches) ≈ 296,
  which is the check that the denominator means what it should.

## 2. THE TABLE

| move pair | | BAli-Phy | EvolMoves | ratio |
|---|---|---|---|---|
| **SPR** — all-candidate attachment scan + 1 realign | per attempt | 599.4M | 1,178.89M | 1.97x |
| (theirs `sample_SPR_all`; ours `reattachMtm K=1 --reattach-attach likelihood`) | **per realign** | 1,058M | 1,178.89M | **1.11x — PARITY** |
| **NNI** — local topology change + realign | per attempt | 23.2M | 210.91M | **9.1x** |
| (theirs `three_way_topology_sample`; ours `nniAlign`) | **per realign** | 17.6M | 210.91M | **12.0x** |

⚠ **Both normalisations are given because they disagree and the per-attempt one flatters nobody
consistently:** 43 % of their SPR trials SELF-REJECT before realigning (17 realigns / 30 trials), so
per-attempt understates their realign cost.  Per realign is the like-for-like unit.
⚠ **And their NNI does MORE work per attempt than ours:** `three_way_NNI_sample` builds THREE
`Parameters` (the current topology + both NNI alternatives) and calls `sample_A5_multi` once over all
three; our `nniAlign` evaluates ONE interchange.  So the 9-12x is measured against them doing 3x the
topology search.

## 3. ★★ THE CAUSE: we do not exploit LOCALITY

Their NNI costs **4 %** of their own SPR (23.2M vs 599.4M).  Ours costs **18 %** of ours (210.91M vs
1,178.89M).  An NNI is a LOCAL topology change; with cached CLVs their likelihood update is local too.
Ours is not.  Per attempt:

| | BAli-Phy NNI | EvolMoves nniAlign | ratio |
|---|---|---|---|
| realign DP | `DParrayConstrained::forward` + path_P/sample_path/Glue/GQ_exit = **12.2M** | `build_probspace_forward_matrix` 69.00M + `probspace_prep` 21.55M + `log_align_nodes_prob` 10.56M = **101.1M** | **8.3x** |
| substitution peel | Eigen matvec 2.57M + `calc_prob_at_root` 1.27M + `peel_branch_toward_root` 0.97M = **4.81M** | `prune_column_probspace_into` = **68.48M** | **14.2x** |

★ **Read the type name:** theirs is `DP*array*Constrained`, not `DPmatrix`.  For the local A5 (5-node)
realign they run a CONSTRAINED 1-D DP; we run the general 2-D O(L^2) pairwise forward.  That is an
ALGORITHMIC difference, not a tuning one.
★ And our full-tree peel (68.48M) is **3x their ENTIRE NNI move**, for a change that touches 5 nodes.

⇒ **SPR machinery is fine (1.11x).  What is broken is that a move touching 5 nodes costs us almost what
a whole-tree regraft costs.**  Two independent fixes, both NNI-shaped: a constrained/local realign DP,
and a local (cached) likelihood update.


## 3b. ★★ IS IT THE ENVELOPE?  NO — MEASURED.  (Ian: *"their NNI uses some kind of alignment envelope…
don't we have a setting for that too?"*)

**What theirs actually does** (`src/mcmc/sample-A5.cc:68,89-94`) is NOT a band:
```cpp
new DParrayConstrained(a1234.size(), m12345)   // positions = columns of the CURRENT alignment
for(int c2=0; c2<Matrices->size()-1; c2++)
    Matrices->states(c2+1) = allowed_states_for_mask[mask];   // mask = which outer seqs have a residue
```
⇒ the DP walks the EXISTING alignment column by column with the states restricted to that column's
residue-presence mask.  **The alignment of the four OUTER nodes is held FIXED; only the fifth node's
placement is resampled.**  That is O(L·S) in ONE dimension — a different MOVE (the Redelings-Suchard A5
formulation), not a truncated version of ours.  Our `nniAlign` does a free 2-D `SplitAndAlign`.

**We do have envelope settings, and they work — on the wrong term.**  ✔ MEASURED, `nniAlign` alone:

| | band ∞ | band 20 | band 5 |
|---|---|---|---|
| total Ir/attempt | 210.95M | 168.39M | **145.28M** |
| realign DP | 69.00M | — | **13.88M (−80 %)** |
| **full-tree peel** | **68.48M** | — | **68.48M (UNCHANGED)** |
| vs theirs (23.2M) | 9.1x | 7.3x | **6.3x** |

⇒ **Banding does exactly what it should and it is not enough.**  It cuts the DP by 80 %; the peel is not
a function of the envelope and does not move.  At band 5 the peel is **47 % of the move**, is **14.2x
their peel (4.81M)**, and **our peel ALONE is 2.95x their ENTIRE NNI move**.

⛔ **So banding is the WRONG LEVER here, and an expensive one:** F2.10 measured a restricted realign at
1.18x cheaper per move but **RFdist/sec 0.34x** — a 3x MIXING LOSS
([[minimal-envelope-topology-mixing-loss]]), which is why it is default-OFF.  We would be paying that to
fix 31 % of a problem whose other 47 % it cannot touch.

⇒ **The NNI fix is LOCALISING THE LIKELIHOOD UPDATE, not restricting the realign.**  An NNI perturbs 5
nodes; their peel costs 4.81M because cached CLVs make the update local, ours costs 68.48M because we
re-peel the whole tree regardless of how local the move is.

## 4. ⛔ Corrections to earlier claims of mine

- *"K = 4 is a bare default with no derivation anywhere in the repo"* (committed in `3c663835` and in
  agent memory) is **WRONG**.  `doc/archive/proposals/regraft-offset-resample.md` (task #103) measures
  the pendant resample as THE lever on real SPRA proposals: random split −21.7, offset-only −20.4
  (**+1.3**, "the offset is NOT the lever"), **+ pendant +11.0 (+31)**.  The strategy — pick one branch
  by carried likelihood, then sample split positions and pendant lengths — is documented and grounded.
  ⚠ What I did NOT find is a sweep fixing the VALUE 4; that is a much narrower claim.
- *"K=1/uniform is the matched config"* — **WRONG basis.**  I matched on realign count and ignored the
  attach policy, but `sample_SPR_all` scores EVERY attachment point, which is our `--reattach-attach
  likelihood`, not uniform.  The equivalent pair is K=1 + **likelihood** (1,178.89M), not K=1 + uniform
  (270.01M).  Using uniform made us look 2.2x FASTER than them on SPR; the matched config is 1.97x
  slower per attempt / 1.11x per realign.
- *"their 2-way NNI realigns via `sample_A5_multi`"* — true of a variant that barely runs.  ✔ MEASURED
  over 50 iterations: **NNI (3-way) 2800 trials** against 2-way smart 28 / stupid 21.  The dominant NNI
  is 3-way.

## 5. Not yet done

- The other move pairs (alignBranch/alignNode/alignSubtree/pruneGraftAlign/slideNodeAlign vs their
  `sample_tri_multi`-family moves).  Ours are measured — `nniAlign` 210.91M, `alignBranch` 264.42M,
  `slideNodeAlign` 269.71M, `reattachMtm` K=1/uni 270.01M, `alignNode` 438.20M, `alignSubtree` 508.52M,
  `pruneGraftAlign` 837.85M — theirs are not.
- **RFdist/sec**, the second half of the bar.  ⚠ The metric is FIXED but the A/B has not been re-run:
  lag-1 RF reads exactly 0.000 at ~1 % topology acceptance (Ian: *"obviously you need a lag if the
  acceptance rate is ~1%"*), so RF must be read at a MATCHED WALL-CLOCK separation in the
  pre-saturation regime (✔ measured: RF saturates by ~30 s on this fixture).
