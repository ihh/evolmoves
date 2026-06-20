# Proposal: unify the reattachment-move family into two general functions (PGAMTM + PGMTM)

**Status:** design + LaTeX-amendment PLAN, IH-directed 2026-06-19.  This document is the propose-first artifact
(CLAUDE.md: LaTeX is the spec; propose → approve → edit `doc/tex/` → then code).  **Nothing in `doc/tex/main.tex` is
edited until this architecture + the per-section new text are approved.**  Awaiting IH approval of (A) the architecture
below, then (B) the full LaTeX text written section-by-section.

## 0. The decisions this encodes (IH, 2026-06-19, in order)
1. The validated `w_z` weight (path-lifts in the augmented TARGET `π_aug=π·∏_b P(φ_b|a_b)`, pendant marginalised via
   the keystone, `P(φ_ln)` not re-added, forward proposal density `h_mid` in the weight) is **DB-exact** —
   `doc/proposals/prunegraftalign-mtm.md` §6, `ts/__tests__/_stat_db_pga_mtm_wz.test.ts` (maxDev 0.079 ≈ PGA control 0.089).
2. Rewrite **all** reattachment moves in terms of this construction, **Mode 1 and Mode 2 unified** in every case.
3. Scope = SPR/reattachment family **+ NNI/NNIA**.  Alignment-only moves (AlignSubtree, alignBranch, alignNode) and
   branch-length/time moves stay separate.
4. **No move scores more than one attachment branch.**  The multiple-try is over the **length tuple on a single chosen
   branch**, never over branches.  → remove `pgag`/gibbsSPR, both **sliced** SlideNode kernels, and reach-`d` gibbsSPR.
5. Two functions, not one: **PGMTM** (non-realigning, replaces PG, *does not* route through PGA) and **PGAMTM**
   (realigning).  **NNI → PGMTM; NNIA → PGAMTM** (the spec already says "NNI is just an SPR with `i=l`", 3495).
6. SlideNode keeps its reach-`d` locality only as the *single-draw* attachment policy — it does **not** score multiple
   branches.

## 1. The two general functions

A shared prune/graft scaffold, parameterised by four axes; `realign` selects which of the two entry points runs.

```
reattachMTM(j, x, H, params;  realign, attach, K, lengthPolicy, mode)  →  (H', logA)
```

| axis | values | meaning |
|---|---|---|
| `realign` | `false` → **PGMTM** / `true` → **PGAMTM** | carry the pendant alignment through (no Forward) vs resample it (`\splitandalign`) |
| `attach` | `uniform` / `reachD(d)` / `nn` (`i=l`) | the set the **single** target branch `(l,n)` is drawn from (uniformly) |
| `K` | `≥1` | number of length-tuple trials on that one branch (LLW MTM over lengths only) |
| `lengthPolicy` | `inherited` (`ℓ_mx=ℓ_jx`) / `resample(q)` | pendant length fixed vs drawn `∼ q` (+ Mode-2 `ℓ_mn` derived) |
| `mode` | `1` / `2` | Mode-1 uniform-offset attachment vs Mode-2 time-valid attachment (`\bvalid`, derived lengths) |

- **PGMTM** (`realign=false`): the alignment-free reattachment of `\prunegraft` (`\secref{prunegraft}`, 3414) —
  `a_mx = a_mj∘a_jx` carried deterministically with the size-equality guards, the pendant lift cancels, **no
  `\alignnodes`/Forward**.  Generalised to a `K`-trial length MTM on a single `attach`-drawn branch, Mode 1/2.
- **PGAMTM** (`realign=true`): `\splitandalign` realignment scored by the **`w_z`** weight
  `log w = log π_aug(H') − log T(H→H')`, pendant marginalised.  Generalised the same way.

Both omit any attachment-selection Hastings factor when `attach=uniform` (symmetric reduced-tree count cancels, as PGA);
`reachD`/`nn` restore the asymmetric attachment-proposal term (exactly as `\slidenode` restores it today, 3674).

### 1.1 Final naming (IH-approved 2026-06-19): `undated`/`dated` timing wrappers × two cores

The `mode` axis is a **named timing wrapper** (it supplies the branch-length sub-proposal + its Hastings/Jacobian
contribution), not a bare flag: `undated` = Mode-1 free lengths (offset `u`, `ℓ_ln` Jacobian, pendant `q`); `dated` =
Mode-2 time-valid lengths (`\bvalid` attachment, node age, clock rates, the `\eqnlabel{timevalidspracc}` factor block).
Four named moves; `attach ∈ {uniform, reachD(d), nn}`, `K`, and pendant-resample remain parameters.

|  | **undated** (Mode 1) | **dated** (Mode 2) |
|---|---|---|
| **PGMTM** (carry alignment, no Forward) | `undatedPGMTM` — PG, NNI, SlideNode | `datedPGMTM` — *new* (clock-native carry-through reattach) |
| **PGAMTM** (realign, `w_z`) | `undatedPGAMTM` — PGA, NNIA, SlideNodeAlign, spraPendantMTM | `datedPGAMTM` — timevalidspr, timevalidreattach |

LaTeX macros: `\undatedpgmtm`, `\datedpgmtm`, `\undatedpgamtm`, `\datedpgamtm`.  **Correction to the §3 reading:**
`timevalidspr` realigns (`\splitandalign`, 4610) so it is `datedPGAMTM`, *not* a PGMTM wrapper; `spraPendantMTM`
(`undatedPGAMTM`) and `timevalidspr` (`datedPGAMTM`) are the undated/dated wrappers around the **same** core PGAMTM.
The `datedPGMTM` cell is newly enabled (non-realigning Mode-2 reattachment with carried alignment).

## 2. Per-candidate weights (what the spec must state)

**PGAMTM** (realigning), single target branch, trial `k` with lengths `(ℓ_lm^k, ℓ_mx^k, [ℓ_mn^k])`:
```
log W_k = log π_aug(H'_k) − log T_k         (selection ∝ W_k; canonical LLW, λ=1/[T(x→y)T(y→x)])
log π_aug(H'_k) = π_marg(H'_k) + L_lm^k + L_mn^k + L_ik          (path-lifts in the target)
   π_marg = logTarget(H'_k) − logProbAlign(φ_mx^k)              (keystone; pendant marginalised)
log T_k = −log ℓ_ln + h_mid^k  [Mode 1]  OR  the \bvalid attachment density + h_mid^k  [Mode 2]
          (+ −log q(ℓ_mx^k) when lengthPolicy=resample)
```
Reverse: `K` trials on the `i–k` branch + the home stratum (present `H` at the selected move's reverse density),
accept `A = min(1, ΣW_k / ΣW̃_k)`.  `K=1, uniform, inherited, Mode 1` reduces to single-try PGAMTM (today's validated
move); `K>1, resample` = the `spraPendantMTM` shape; Mode 2 = the `\timevalidspr` attachment with the verbatim
path-lift block.

**PGMTM** (non-realigning): identical scaffold with **no pendant-marginal and no `\alignnodes`** — the carried `a_mx`
makes the pendant lift cancel, so `log W_k = log π_aug(H'_k) − log T_k` with `π_aug(H'_k) = logTarget(H'_k) + L_lm^k +
L_mn^k + L_ik` (plain target, no `π_marg`), `h_mid` from `\samplemidpoint` (not `\splitandalign`).  Guards reject when
the alignment is not carry-through-able (the `|a_jl|=|a_jx|`, `|a_mj|=|a_jx|` checks, 3443/3448).

## 3. Move → parameterization map (the whole family)

| existing move | LaTeX | → | function | `realign` | `attach` | `K` | length | mode |
|---|---|---|---|---|---|---|---|---|
| PG (`\prunegraft`) | 3391 | → | **PGMTM** | false | uniform | 1 | inherited | 1 |
| NNI | 3493 | → | **PGMTM** | false | nn (`i=l`) | 1 | inherited | 1 |
| SlideNode (single, fixed-MSA) | 3672 | → | **PGMTM** | false | reachD | 1 | inherited | 1 |
| PGA (`\prunegraftalign`) | 3296 | → | **PGAMTM** | true | uniform | 1 | inherited | 1 |
| NNIA | 3493 | → | **PGAMTM** | true | nn (`i=l`) | 1 | inherited | 1 |
| SlideNodeAlign (single, realign) | 3672 | → | **PGAMTM** | true | reachD | 1 | inherited | 1 |
| spraPendantMTM | 3877 | → | **PGAMTM** | true | uniform | K>1 | resample(q) | 1 |
| time-valid slide (`\timevalidspr`) | 4604 | → | **PGAMTM** | true | uniform\|reachD | 1 | derived | 2 |
| time-valid reattach (`\timevalidreattach`) | 4694 | → | **PGAMTM** | true | uniform\|reachD | K | resample | 2 |
| **REMOVE — multi-branch** | | | | | | | | |
| PGAG / gibbsSPR | `\secref{pgag}` 3498, `\alglabel{pgag}` 3523, `\alglabel{stayweight}` 3560 | ✗ | scores every `b∈B'` | | | | | |
| slicedSlideNode | 3672 (`\slicedslidenode`) | ✗ | slice over reach-`d` sheets | | | | | |
| slicedSlideNodeAlign | 3672 (`\slicedslidenodealign` = reach-`d` pgag) | ✗ | MTM over reach-`d` set | | | | | |

## 4. LaTeX amendment plan (propose-first; full new text in a follow-up pass once architecture is approved)

**Rewrite** (replace the section body with the generalised algorithm + DB derivation):
- `\secref{prunegraftalign}` (3296–3389) → **PGAMTM**: add the single-branch `K`-length MTM, the `w_z` augmented-target
  weight, the `attach` policy hook, and the Mode-2 branch.  PGA = the `K=1,uniform,Mode 1` reduction (kept as the worked
  base case + the involution derivation it already has, 3360–3389).
- `\secref{prunegraft}` (3391–3491) → **PGMTM**: same generalisation, alignment-carried, no `\alignnodes`.
- NNI/NNIA prose (3493–3496) → restate as `attach=nn` (`i=l`) of PGMTM/PGAMTM (one paragraph; the identity is already
  there).

**Fold** (delete the standalone section; its content becomes a labelled paragraph/case of PGAMTM):
- `\secref{spraPendantMTM}` (3877–3927) → PGAMTM `lengthPolicy=resample`, `K>1` (its `W_k`, home-stratum, and
  `1/q(ℓ_mx)` reversibility argument move verbatim into PGAMTM's DB derivation).
- `\secref{timevalidspr}` (4604–4691) → PGAMTM `mode=2` attachment (the `\eqnlabel{timevalidspracc}` factor block:
  valid-edge count ratio + height density + clock-prior-cancels + tree prior; rate-not-length carry).
- `\secref{timevalidreattach}` (4694…) → PGAMTM `mode=2, realign` (alignment-conditional reattachment).
- `\secref{slidenode}` (3672–3781): keep `\slidenode`/`\slidenodealign` as the `attach=reachD` single-draw policy of
  PGMTM/PGAMTM (the pluggable-`Q_d` factoring + the restored asymmetric attachment term, 3674); **delete** the four-kernel
  table's sliced row and the `\slicedslidenode`/`\slicedslidenodealign` algorithm lines.

**Remove entirely** (multi-branch, per decision 4):
- `\secref{pgag}` (3498–3576): the section, `\alglabel{pgag}` (3522), `\alglabel{stayweight}` (3559), and all
  `\pgag`/`\stayweight` cross-references (grep: `\pgag` is referenced from spraPendantMTM 3890/3903, slidenode 3678/3703,
  timevalidreattach 4696 — those references are rewritten to point at PGAMTM as the references are folded).
- `\newcommand\pgag` (232), `\newcommand\stayweight` (233), `\newcommand\slicedslidenode`, `\newcommand\slicedslidenodealign`
  macro defs (if unused after the rewrite).

**Cross-reference sweep:** the CLAUDE.md "LaTeX↔TS" table rows for PG/PGA/PGAG/SlideNode and the macro glossary get updated
in the same pass.

## 5. TS implementation plan (AFTER the LaTeX is approved + edited)
- New `reattachMTM` scaffold in `ts/mcmc.ts` (or a new `ts/moves/reattach.ts`) with the four axes; `pruneGraftAlignForward`
  becomes the `realign=true, K=1` core it calls.  PGMTM path reuses `\samplemidpoint` (no `\splitandalign`).
- Runner dispatch (`ts/mcmc-runner.ts`): replace the separate `PruneGraftAlign`, `PruneGraft`, `gibbsSPRMove`,
  `spraPendantMTMMove`, SlideNode family, NNI/NNIA, timeValid slides with parameterised `reattachMTM` calls; **delete**
  `gibbsSPRMove`/`gibbsCandidateWeight`/`gibbsHomeWeight`/`enumerateGibbsCandidates`, the sliced SlideNode kernels, and
  `slicedSlideNodeAlign`.  CLI flags collapse to `--weight-{pgmtm,pgamtm}` + policy options (`--reach`, `--mtm-k`,
  `--resample-pendant`); keep deprecated aliases mapping to the new params.
- Mode-2 corruption guard (memory [[mode2-mode1-topology-move-corruption]]): the unified Mode-2 path must re-key
  per-branch `clockRates` on every candidate — fold the existing time-valid rate handling in.

## 6. Correctness gates (each a DB test before the corresponding move is trusted)
1. **PGAMTM K=1, uniform, Mode 1** — DONE (`_stat_db_pga_mtm_wz.test.ts`, maxDev 0.079).
2. **PGAMTM K>1 length-MTM** (selection + reference set) — NEW; the k>1 closure flagged in §6 of the prior proposal.
3. **PGMTM** (non-realigning + length-MTM) — NEW; PG is DB-validated, the length-MTM resample on the carried-alignment
   move needs its own flux test.
4. **`attach=reachD` / `nn`** — the restored asymmetric attachment term must keep flux balance (SlideNode/NNI DB tests
   exist; re-run under the unified weight).
5. **Mode 2** — the `\timevalidspracc` factor block under the `w_z` weight (the existing Mode-2 DB tests used the `(★)`
   weight; re-validate under `w_z`).

## 7. Open question for IH before the LaTeX text pass
The existing `spraPendantMTM`/`timevalidspr` use the `(★)` weight (`π(H')/(p_2 h_1)`, paths-as-proposal); PGAMTM uses
the **`w_z`** weight (path-lifts-in-target).  Both are DB-exact but are *different kernels*.  Confirm PGAMTM standardises
on **`w_z`** (decision 1 implies yes); then gates 2/5 above re-validate the K>1 and Mode-2 cases under `w_z` (the prior
`(★)`-based validations don't transfer automatically).
