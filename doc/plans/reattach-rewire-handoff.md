# Handoff: reattachMTM rewire/trim + degree-2 suppression

**Status as of Stage 4b DATED-DB-validated (2026-06-20).** Fast suite green (910/910);
`npm run typecheck` clean. Stages 1-3 + 4a + 4a-ii DONE. **4b: spec fully amended
(`5a20169` scalar-`q` core, `8ea3006` dated scheme-iii); undated refactor DONE + DB-validated
(`9f47eda`, 4 gates maxDev identical to pre-refactor); `reattachWeight` Mode-2-ready (`6d07d0f`,
bit-identical).  The DATED path is now BUILT + DB-VALIDATED.** `reattachMTM` `opts.dated`
(scheme iii, single-target + reach-d) added in 4 increments (`724022b`, B1-B4) each keeping
undated BIT-IDENTICAL (typecheck + both goldens green every step).  DB gates (new, on the
Mode-2 coalescent×UCLN fixture, driving `reattachMTM` opts.dated): **K=1 maxDev=0.176** (120k
iter, full power, `1dd764d`) and **K=4 reach-d maxDev=0.336** (5k smoke, `db81c48`; 60k run
in flight) — both <0.5, so the flux-blind `|B_valid|` selection-count law is correct.
**REMAINING (B5):** route `timeValidSlide`(K=1)/`timeValidSlideMtm`(reach-d) through
`reattachMTM`-dated in the runner (source `ucln` from the uclnClock term's `clockHyper`, `reach`
from config); then delete `tryTimeValidSlide{Move,MTM}` + `timeValidCandidateWeight`/
`timeValidHomeWeight`.  Then Stage 5 (CLI flag collapse).  Pushed to `origin/main` through
`db81c48`.  This is the single source of truth — ignore any `~/.claude/plans/*` folded in by a compaction.

## DESIGN CORRECTION (2026-06-20, post-spec-review) — read before any 4b code

An earlier 4b plan in this doc framed the dated path as "weave Mode-2 into `reattachMTM`'s
body" / "extract a timing seam that bundles draw+Forward+weight."  That is WRONG and was
halted by IH.  The authoritative design is the LaTeX (now amended, `5a20169`):

- **`\reattachweight` (Alg 28, `\alglabel{reattachweight}`)** is the coordinate-BLIND core.
  It takes the length tuple `(ℓ_lm, ℓ_mx, ℓ_mn, ℓ_ik)` **and two scalar proposal densities**
  `q` (forward) / `q̃` (reverse-home), both supplied by the wrapper, both Jacobian-inclusive.
  `W = T_marg·e^L/(h_mid·q)`, home `W̃ = …/q̃`.  It never looks up `ℓ_ln`, never sees a Jacobian
  or an offset/age/rate; it uses the supplied `ℓ_ik` for the merged branch.
- **`\pgamtm/\pgmtm` driver (Alg 29, `\alglabel{prunegraftalign}`)** picks ONE target via
  `q_att`; for K trials the **timing wrapper** returns `(tuple, q, q̃)` → `ReattachWeight` →
  select ∝ W → reverse (home + K−1 on `(i,k)`) → accept `ΣW/ΣW̃ · q_att(rev)/q_att(fwd)`.
- **Two wrappers:** undated (offset `u`, pendant `q`; `q_k=q(ℓ_mx)/ℓ_ln`, `ℓ_ik=ℓ_ij+ℓ_jk`)
  and dated (node ages × clock rates → the four lengths; `q_k` from height-window/rate
  proposals).  Mode 2 also adds the clock/coalescent **target term** to `terms`.

**TS refactor to match (the real 4b):**
1. Factor `reattachWeight(rng, i,j,k,x,l,n, history, {l_lm,l_mx,l_mn,l_ik}, q, qTilde, …, realign)`
   out of `reattachMTM`'s inlined `wzFwd`+Forward.  It = `pruneGraftAlignForward` (already takes
   `l_ik` via its `mode2` arg) + W/W̃ assembly with the SCALAR `q`/`q̃` replacing
   `+log(lenLn)−logQ(ℓ_mx)` / `+log(lenIk)−logQ(ℓ_jx)`.
2. `undatedWrapper` produces `(tuple, q, q̃)` reproducing current behavior — `q=q(ℓ_mx)/ℓ_ln`
   makes `−log q ≡ log(lenLn)−logQ`, so **bit-identical** (goldens + 4 `_stat_db_reattach_mtm`
   gates are the regression).  Revert `4f8db04` (its `trial` closure bundled draw+Forward+weight,
   the wrong seam).
3. `reattachMTM` driver calls `q_att` + wrapper + `reattachWeight`.  Validate bit-identical.
4. THEN add `datedWrapper` + the Mode-2 target term.  **Rate scheme = (iii)** (IH, 2026-06-20):
   the FOUR created edges are `(ik, lm, mn, mx)`; the wrapper SAMPLES `ρ_mn, ρ_mx` and INHERITS
   `ρ_ik ← ρ_ij`, `ρ_lm ← ρ_ln`.  Lengths: `ℓ_ik=ρ_ij·(t_i−t_k)`, `ℓ_lm=ρ_ln·(t_l−t_m)`,
   `ℓ_mn=ρ_mn·(t_m−t_n)`, `ℓ_mx=ρ_mx·(t_m−t_x)`; `t_m∼U(window)`.  DB requires `ρ_ik` and `ρ_lm`
   PAIRED (both inherited here) — sampling one while inheriting the other leaves no reverse move
   that restores `ρ_ln`/`ρ_ij`.  Forward samples 2 (`ρ_mn,ρ_mx`) ↔ reverse samples 2 (`ρ_jk,ρ_jx`);
   the inherits are mutual-inverse identities (`ik↔ij`, `lm↔ln`); sampled-rate clock-prior cancels
   the Mode-2 target clock term.  (iii) samples the pendant rate (mixing) with only 2 draws
   (parsimony).  ⚠ the OLD edge-MTM code + the current `\secref{timingwrapper}` dated paragraph use
   scheme (ii) (sample `ik,lm,mn`, inherit `ρ_mx←ρ_jx`); that paragraph needs its own LaTeX
   amendment to (iii) before/with the dated wrapper.  `q_k` (the scalar) absorbs the age Jacobian
   + the two sampled-rate proposal densities — `ReattachWeight` stays rate-blind (amendment intact).
5. Reroute `timeValidSlide`/`timeValidSlideMtm`; delete `tryTimeValidSlide{Move,MTM}` + helpers.

### Dated driver — full design (worked out 2026-06-20; IMPLEMENT next)

Foundations DONE: scalar-`q` core + dated scheme-(iii) spec (`5a20169`/`8ea3006`); undated
`reattachWeight`/`undatedWrapper` (`9f47eda`, DB-validated); `reattachWeight` Mode-2-ready —
takes `priorOf(h,extra)` + `Candidate.extra` (`6d07d0f`, bit-identical).

**Restructure `reattachMTM`** (keep undated bit-identical): select `(i,j,x,k,l,n)` in an
`opts.dated ?` branch BEFORE the `forward`/`reattachWeight` closures (so they capture the
selected `j,x` for both modes), then branch the driver body.  `const l_ln =
history.branchLength.get(makeBranchKey(l,n))` ≡ the old `get(targetBranch)` (canonical key) →
bit-identical.  Add `opts.dated?: { ucln:{logMean,logSd}, reach:number }`.

**Dated selection:** read `nodeTimes/clockRates/root` from `currentExtra`; prune an internal
non-root degree-3 `j` (`i=Parent`, `x`=random kid, `k`=other) — exactly `tryTimeValidSlideMove`
:1305-1317; `T'=MergeBranches(i,j,k,DeleteBranch(j,x,H))`; `fwdSet=timeValidEdges(T',nodeTimes,
root,tX).filter(e!==ikKey)`; if empty reject; pick `eSel=fwdSet[⌊rng·|fwdSet|⌋]` (uniform,
single-target); `l=eSel.parent` (older), `n=eSel.child` (younger).

**`datedWrapper(base,ii,jj,kk,xx,ll,nn)`** (scheme iii — captures `nodeTimes/clockRates/M/S/
currentExtra`): age-order the target `[lo,hi]=sort(t_ll,t_nn)`; `window=hi−max(tX,lo)`;
`t_m=max(tX,lo)+rng·window`; sample `ρ_mn,ρ_mx=exp(M+S·stdNormal)`; inherit `ρ_ik=clockRates[(ii,jj)]`
(=ρ_ij), `ρ_lm=clockRates[(ll,nn)]` (=ρ_ln); derive `ℓ_lm=ρ_lm(t_hi−t_m)`, `ℓ_mn=ρ_mn(t_m−t_lo)`,
`ℓ_mx=ρ_mx(t_m−tX)`, `ℓ_ik=ρ_ik(t_ii−t_kk)`; `mode2={l_mn,l_ik}`; `logQ=ld(ρ_mn)+ld(ρ_mx)−log(window)`
(`ld`=lognormalLogDensity(·,M,S)); reverse-home `logQTilde=ld(clockRates[(jj,kk)])+ld(clockRates[(jj,xx)])
−log(t_ii−max(tX,t_kk))`; `extra`=copy currentExtra, set `tree.nodeTimes` (jj→t_m) + `tree.clockRates`
(delete (ii,jj),(jj,kk),(ll,nn); set (ii,kk)=ρ_ik,(ll,jj)=ρ_lm,(jj,nn)=ρ_mn,(jj,xx)=ρ_mx).
`datedPriorOf=(h,e)=>sumTermLogProbs(terms,{history:h,extra:e})`.  Guard `hasHook` (dated fires
no hook, like the existing dated moves).

**Forward loop:** K trials, `cand=datedWrapper(history,i,j,k,x,l,n)` (same eSel target, fresh
age+rates) → `reattachWeight(history,currentExtra,i,l,n,cand,datedPriorOf)`; store `cand.extra`
alongside (need the SELECTED candidate's extra for `proposedExtra`).  Select `star ∝ W`.

**Reverse (mirror `tryTimeValidSlideMove` :1376-1385, single-target):** `T''=MergeBranches(l,j,n,
DeleteBranch(j,x,hPrime))`; `revSet=timeValidEdges(T'',newTimes,root,tX).filter(e!==lnKey)`;
require `(i,k)∈revSet` + `revWidth=t_i−max(tX,tK)>0` else reject.  `logZR=logSumExp([star.logWHome,
…K−1 fresh])`; fresh = `datedWrapper(hPrime,ikRev.parent,j,ikRev.child→k?,x,ikRev.parent,ikRev.child)`
→ `reattachWeight(hPrime,currentExtra,…).logW` grafting onto `(i,k)` with `ikRev`'s age-orientation.
`logAttach=log|fwdSet|−log|revSet|` (exclude-self counts; IH-confirmed).  `logA=logZF−logZR+logAttach`
(no hook term).  Accept → `proposedExtra=star.extra`.

**Why the w_z form is OK for dated:** `reattachWeight` uses the w_z fields (`logProbAlignFwd/
destLiftSum/logProbMidFwd`); `pruneGraftAlignForward` populates them at the supplied (mode2)
lengths, and w_z≡path-lift (keystone).  `reattachWeight` is coordinate-blind (no explicit `ℓ_ln`),
so the dated `cand.logQ` (window-based) gives the correct dated factor.  ⚠ The `|B_valid|` count
is selection-weight → flux-DB-BLIND; the dated DB tests (`_stat_db_timevalid_slide{,_mtm}`, ~30min
each) + Mode-2 SBC are the real check; cross-checked here against the validated single-try.

**Route:** `timeValidSlide`→K=1 dated; `timeValidSlideMtm`→reach-d dated (filter `fwdSet`/`revSet`
to within-`reach` via `bfsNodeDepths`, like `tryTimeValidSlideMTM`).  Then delete `tryTimeValidSlide
{Move,MTM}` + `timeValidCandidateWeight`/`timeValidHomeWeight`.

## Decisions LOCKED this session (do NOT re-litigate post-compaction)

1. **No propose/score split of `reattachMTM`.**  Its purpose would have been to let plugins
   sample extra state on a move + contribute a Hastings factor — but that seam ALREADY
   exists: the F5.5 `onHistoryProposed` hook, wired into `reattachMTM` in Stage 2.  Signature
   `onHistoryProposed(oldState, proposedHistory, rng) → {extraPatch, logHR}`; it fires on the
   SELECTED candidate, folds `logHR` into the accept ratio, and applies `extraPatch` on accept
   (no-op / zero rng when no term defines it).  A TKF-DP-style plugin (re-sample covariation
   edges on a move) uses exactly this.  A simpler `(oldH, newH) → multiplier` is INSUFFICIENT
   (can't take `rng` to sample, can't return an `extraPatch` to persist).  The split had no
   forcing function → don't build it; don't add a second/weaker hook.
2. **Alignment-conditioned MTM moves are DELETED, never built.**  IH: "we tried them and they
   don't work" (don't mix).  `reattachMTM`'s `w_z` weight is the alignment-MARGINAL (it
   integrates the alignment out); a move that samples/fixes an alignment then MTMs is the
   antithesis.  Retired so far: `gibbsSPR`/`slicedSlideNode(Align)` (Stage 1a),
   `tryTimeValidSlideReattachMTM` + its peeled fixed-alignment scorers (Stage 4a).
3. **Dated (Mode-2) = `reattachMTM` with derived lengths, single target.**  Not a new kernel:
   per-try lengths = `ρ·Δ(node ages)`; coordinate density = height-window + rate-draw (cancels
   the clock prior) in place of the offset Jacobian + pendant proposal; target = `B_valid`;
   `priorLogProb` = Mode-2 prior; `proposedExtra` re-keys `nodeTimes`/`clockRates`.  Single
   target — the old multi-edge `slideMTM` is replaced by the single-target/reach-d form.
4. **NNI is ONE prune-graft** (`i=l` SPR onto a neighbour branch); the "aunt-swap" is the net
   repartition of the four subtrees around the edge, not two moves.  Symmetric by uniform
   selection over the `2(n−3)` interchanges (`nnAttachmentProposal`).
5. **Typecheck via `npm run typecheck`, never bare `tsc`** (memory `npm-run-typecheck`).

## The goal (Ian's directive)

Unify every reattachment move onto ONE engine, `reattachMTM`, and trim the redundant
movers. "Replace PG with a PGMTM move; NNI should go through PGMTM." No move scores more
than one attachment branch. Mode-2 folds in too. Alongside this: Mode-1 trees become
unrooted (degree-2 root suppressed) so NNI is a clean symmetric move.

## Architecture (already built, committed)

`reattachMTM(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, opts,
currentExtra?, terms?)` — `ts/mcmc-runner.ts`. `opts: ReattachOpts = { realign, K, pendant,
attach }`.  `currentExtra` is the base for the accepted `proposedExtra` (so F5.5 sampled-
param slots survive a topology accept); `terms` carries the F5.5 `onHistoryProposed` hook
(fired on the selected candidate, folded into the accept ratio — see Stage 2 below).  Both
default empty → bit-identical for the direct DB-test callers.
- `realign: true` ⇒ **PGAMTM** (realigning, `pruneGraftAlignForward`, the **w_z**
  augmented-target weight); `false` ⇒ **PGMTM** (non-realigning, `pruneGraftForward`).
- `K` — length-tuple tries on ONE target branch (Liu–Liang–Wong MTM).
- `pendant: 'inherited' | { rate }` — inherit ℓ_jx, or resample ℓ_mx ∼ Exp(rate).
- `attach: 'uniform' | 'nn' | DistanceWeightConfig` — uniform (ratio 1), `'nn'` (symmetric
  NNI: `nnAttachmentProposal`, uniform over the `2(n−3)` interchanges, ratio 1; Stage 3), or
  reach-d (`distanceWeightedAttachmentProposal`, exact `log Z_fwd − log Z_rev`).

The **w_z weight** is DB-exact (validated, `_stat_db_pga_mtm_wz`, flux maxDev 0.079; see
memory `prunegraftalign-mtm-wz-db-exact`): `log W = (logLH − logProbAlign) + prior +
liftSum + log ℓ − logProbMid − log q`. DB gates live in `_stat_db_reattach_mtm.test.ts`:
Gate 1 (K=1 inherited uniform ≡ PGA, 0.288), Gate 2 (K=4 resample Exp-prior, 0.405),
Gate 3 (PGMTM, 0.368), Gate 4 (reach-d, 0.267) — all re-confirmed green at Stage 2 (≡
pre-Stage-2: the hook/`currentExtra` additions are no-ops for these no-`terms` callers, and
0.288/0.405/0.267 match to the dot).  `_stat_db_slidenode` through `reattachMTM`:
SlideNode 0.299, SlideNodeAlign 0.430.  (An earlier handoff revision mis-recorded Gate 3 as
0.087.)

## Done this session

| commit | what |
|---|---|
| `db8943c` | reattachMTM core (PGAMTM + PGMTM), DB-validated |
| `e2cdd4f` | reach-d attach policy (Gate 4); dropped the node-first `nn` count-ratio (superseded by Stage 3) |
| `35eceb2` | AlignSubtree peripheral-root guard (degree-2 prep) |
| `77862be` | `suppressDegree2Nodes` primitive (`ts/history.ts`) + unit test |
| `d547e75` | CLI un-roots Mode-1 trees at parse (gated `!--time-tree`) |
| `d128e11` | **Stage 1a** — trim `gibbsSPR` + `slicedSlideNode(Align)` + all wiring/flags/tests |
| `6bec330` | **Stage 1b** — `spraPendantMtm` slot → `reattachMtm` dispatch via `reattachMTM`; deleted `spraPendantMTMMove`; new `reattachRealign` config |
| `ee06a33` | tooling — scoped `npm run typecheck` (`tsconfig.typecheck.json`, matches @swc runtime) + 4 latent import fixes |
| `fd37adb` | **Stage 2** — PG/PGA/slide → `reattachMTM`; delete `slideNodeMove`; `onHistoryProposed` kept via `reattachMTM`; `currentExtra` slot preservation; onProposal-logHR NaN false-alarm fix; goldens regenerated |
| `485d412` | **Stage 3** — `nni`/`nniAlign` → `reattachMTM` with the symmetric `nn` attach policy (`nnAttachmentProposal`, uniform over `2(n−3)` interchanges); delete `tryPruneGraftMove`; guard the old node-first `nniOnly`; LaTeX `\secref{attachpolicy}` amended; `_stat_db_nni` DB-validated; goldens regenerated |
| `da5a230` | **Stage 4a** — retire the alignment-conditioned `tryTimeValidSlideReattachMTM` (doesn't mix) + all plumbing/CLI/tests |
| `d841a82` | handoff — Stage 4 plan revised + decisions locked for post-compaction continuity |
| (this commit) | **Stage 4a-ii** — delete the orphaned peeled fixed-alignment scorers (`makePeeledLogSub`/`makePeeledLogIndel` + `makeTKFLogIndel` sibling) + `peeled-logsub-bit-identical` test + `bench-peeled-logsub`; drop dead `gapBlock*` import from mcmc.ts. **`gapBlockCounts`/`logGapBlocksProb`/`GapBlock` KEPT in hmm.ts** (general, correct primitives; likely reused by 4b's dated candidate re-scoring) |

**Degree-2 suppression is COMPLETE for production** (CLI un-roots Mode-1; Mode-2 keeps
its dated root). Key facts (memory `mode1-degree2-suppression`): suppression must be at
the CLI / where the history is FIRST created, NOT inside `runMCMC` (caller builds
terms/config against the original history → stale `R` refs → NaN). Existing
substmodels/priors tests keep their degree-2 fixtures (orthogonal to topology). TKF92
isn't Chapman-Kolmogorov so the tiny logL perturbation from merging two branches is the
already-accepted approximation, NOT a blocker (memory `tkf92-not-chapman-kolmogorov`).

## Remaining stages (exact)

### Stage 2 — reroute default-on PG/PGA/Slide through `reattachMTM` ✅ DONE (this commit)
`pruneGraft`/`pruneGraftAlign`/`slideNode`/`slideNodeAlign` now dispatch through
`reattachMTM` (K=1, inherited pendant; uniform attach for PG/PGA, reach-d `{reach,decay}`
for slide).  `slideNodeMove` deleted; `tryPruneGraftMove` kept for NNI/NNIAlign (→ Stage 3).
Validated: `_stat_db_reattach_mtm` (4 gates) + `_stat_db_slidenode` (rewritten onto
`reattachMTM`) + a `strictMoves` `runMCMC` smoke over all four arms.  Goldens
`branch-length-migration` + `attachment-proposal` regenerated for the new trajectory and
structurally checked (no NaN logHR; healthy accept mix).  `_rng_replay` /
`_alignnodes_context_replay` are AlignSubtree-only → unaffected.

- **`onHistoryProposed` IS supported** (the earlier "no terms-hook needed" plan was WRONG:
  test stubs drive it via PG, and it's a shipped F5.5 extension point).  `reattachMTM`
  fires the hook on the SELECTED candidate, folds `hook.logHR` into its accept ratio, and
  applies `hook.extra` on accept — exactly as `tryPruneGraftMove` did, so PG/PGA keep
  firing it.  No-op (zero rng) when no term defines it → goldens/DB bit-identical.  The
  unvalidated **K>1 + hook** combo throws (the reattachMtm move's K=`pendantTries`).
- **`currentExtra` base** added so F5.5 sampled-param slots (`indel.multiplier`/`gtr.*`/
  `rates.*`) survive a topology accept (the runner replaces `currentExtra` wholesale; an
  empty base silently wiped them).
- **NaN false-alarm fix:** the goldens used to print spurious NaN `logHR` because the test
  back-filled from the COMPACTED `result.logHRs` (pushed only when defined → misaligns by
  iteration).  Now `outcome.logHR` is threaded through the `onProposal` callback and the
  goldens capture it 1:1 (structural reject → −Inf, never NaN).

**Deferred to Stage 4 (Ian's call — wait for a forcing function):** split `reattachMTM`
into a pure `reattachPropose` (sample+select+score → `{hPrime, logHR, extra}`, no accept,
no hook) + a thin self-accept wrapper, so the Mode-2 *dated* composite path (Stage 4) can
combine its coalescent/clock factors with the score before its own accept coin.  The hook
is inert-when-unused, so composite callers pay nothing in the meantime.

### Stage 3 — NNI as symmetric move through `reattachMTM` ✅ DONE (this commit)
`nni`/`nniAlign` now dispatch through `reattachMTM` with the symmetric `nn` attach policy
(`nnAttachmentProposal`): the move is drawn uniformly over the `2(n−3)` nearest-neighbour
interchanges (`enumerateNNIMoves` — 2 per internal edge, each a SINGLE prune-graft onto a
neighbour branch = "SPR with i=l"; one subtree relocates, the apparent aunt-swap is the net
repartition).  Selection ratio is 1 by construction (interchange count invariant; the old
node-first `(d_i−1)+(d_k−1)` varied with neighbour degrees → asymmetric).  `tryPruneGraftMove`
DELETED; `enumerateAttachmentCandidates` throws if asked for the old node-first `nniOnly`
path.  LaTeX `\secref{attachpolicy}` amended (pick-uniform-root + aunt-swap, realised as the
single i=l P&G; ratio 1) — IH cleared the mention.  Validated: `_stat_db_nni` on a SUPPRESSED
6-leaf fixture (within-pair-identical leaves → posterior peaked on the 3 cherry-resolutions,
so the chain dwells on a handful of topologies with reliable cross-transitions; a flat
posterior spreads over all 105 unrooted 6-leaf trees → no reliable pairs) — NNI maxDev 0.254,
NNIA 0.182 at 8k iter (<0.5); test default 60k.  The flux test confirms REVERSIBILITY only;
the selection symmetry rests on the by-construction `2(n−3)` argument, with SBC-with-topology
(#75) as the definitive target check.  NB the goldens' rooted 4-leaf fixtures have a degree-2
root → 0 interchanges → nni/nniAlign correctly REJECT there (NNI needs the suppressed
topology; production Mode-1 un-roots at the CLI).

### Stage 4 — Mode-2 dated `reattachMTM` (IN PROGRESS)
Per IH (2026-06-20): the dated move is NOT a new kernel — `reattachMTM` ALREADY subsumes
it; the dated case just derives the per-try branch lengths from (node times × clock rates)
instead of (offset, pendant), with the matching coordinate density factors (height-window +
rate-draw cancellation in place of the offset Jacobian + pendant proposal) and the `B_valid`
time-valid target set.  `priorLogProb` = the Mode-2 prior (coalescent + clock terms) carries
the tree-prior ratio; `proposedExtra` re-keys `tree.nodeTimes`/`tree.clockRates`.  SINGLE
target (no multi-edge MTM — IH).  **No propose/score split** — the `onHistoryProposed` hook
(already in `reattachMTM` since Stage 2) is the plugin seam for auxiliary-state samplers
(e.g. TKF-DP covariation edges); the split had no other forcing function.

**Alignment-conditioned MTM moves are DELETED, not subsumed** — they don't mix (IH: "we
tried them and they don't work"), being the antithesis of `reattachMTM`'s alignment-marginal
w_z.  `tryTimeValidSlideReattachMTM` retired in **Stage 4a (commit `da5a230`)**.

Remaining:
- **4a-ii** ✅ DONE (this commit): deleted `makePeeledLogSub` (felsenstein.ts) +
  `makePeeledLogIndel` + its orphaned sibling `makeTKFLogIndel` (mcmc.ts) +
  `peeled-logsub-bit-identical` test + `bench-peeled-logsub`.  `gapBlockCounts` /
  `logGapBlocksProb` / `GapBlock` (hmm.ts) were KEPT — general, correct, no-current-caller
  primitives that 4b's dated candidate re-scoring (re-score a fixed alignment's indel term at
  varying lengths) is the natural next consumer of; their import was dropped from mcmc.ts.
- **4b**: add the dated coordinate proposal to `reattachMTM`; route `timeValidSlide` (K=1) +
  `timeValidSlideMtm` (single-target/reach-d) through it; delete `tryTimeValidSlideMove` +
  `tryTimeValidSlideMTM` + their helpers (`timeValidCandidateWeight`/`timeValidHomeWeight`).

  **SPEC IS ALREADY DECISION #3 — no LaTeX amendment (verified 2026-06-20).**
  `\secref{timingwrapper}` (main.tex 3447-3462) specifies `\datedpgamtm` as a *timing wrapper*
  on the SAME `reattachMTM` skeleton: "Two wrappers cover Mode-1 (free-length) and Mode-2
  (time-valid); each composes with \pgmtm/\pgamtm and any attachment policy."  The dated wrapper:
  target = `B_valid(H)` (`timeValidEdges`, edges with `t_l>max(t_x,t_n)`, minus the merged
  `(i,k)`); per try draw `t_m∼U(max(t_x,t_n),t_l)` + 3 created-edge rates ∼ clock prior, pendant
  carries its RATE `ρ_mx=ρ_jx` (not length); derive `ℓ_lm=ρ_lm(t_l−t_m)` etc.\ feeding
  `\splitandalign` identically; the `\eqnref{pgamtmweight}` factor `ℓ_ln/(h^mid·q)` → height
  density `[t_l−max(t_x,t_n)]/h^mid` (note `edge.width` IS `t_l−max(t_x,t_n)`); clock prior
  cancels (created-rate prior = proposal density; carried rate identical both sides); the
  non-cancelling `|B_valid(H)|/|B_valid(H')|` count ratio is the dated attachment-selection
  factor; unit-Jacobian coordinate permutation; re-key the `ρ` slot per candidate.  `K=1` =
  single-try slide; `K>1` resamples age conditional on realignment; reach-d = restrict `B_valid`
  to within-reach (`\secref{timevalidspr}` 4441).  The CURRENT edge-MTM (`tryTimeValidSlideMTM`,
  enumerate-all-valid-edges, select ∝ posterior W) PRE-DATES this unification and is what
  diverges; 4b makes the code match the spec.  ⚠ This trades posterior-weighted edge selection
  for reach-d distance-weighted selection (both spec-sanctioned) — the mixing equivalence is the
  empirical question for 4c/#112, NOT a blocker.

  **Implementation = ONE engine, swappable wrapper (do NOT fork a second MTM body):**
  - **4b-1** (bit-identical prep): extract `reattachMTM`'s per-candidate coordinate draw +
    W-rider into a `timing` seam; Mode-1 path stays bit-identical (re-confirm `_stat_db_reattach_mtm`
    4 gates + `branch-length-migration`/`attachment-proposal` goldens).  The dated prior is
    extra-aware via the `terms`/`sumTermLogProbs(terms,{history,extra})` path (already a param),
    NOT via the `priorLogProb:(h)=>Real` Mode-1 arg — so no Mode-1 signature change.
  - **4b-2** (dated wrapper): `opts.dated?:{ucln,reach}` reads `nodeTimes`/`clockRates`/`root`
    from `currentExtra`; B_valid attach (uniform, factor `log|B_valid(H)|−log|B_valid(H')|`);
    age+rates coordinate → 4 derived lengths via `pruneGraftAlignForward(...,{l_mn,l_ik})`;
    reverse home = present H with the destroyed-rate redraw (mirror `tryTimeValidSlideMTM`
    :1637-1642); `proposedExtra` re-keys `tree.nodeTimes`/`tree.clockRates`.  The
    `AttachmentProposal` interface is times-BLIND (`sample(rng,history,nniOnly)`), so the dated
    B_valid enumeration + count ratio live INLINE in the dated branch, not as a drop-in
    `AttachmentProposal` (its `logHRContribution` needs both fwd OLD-times and rev NEW-times).
  - **4b-3**: reroute the two CLI/runner slots; delete the two `tryTimeValidSlide*` fns +
    `timeValidCandidateWeight`/`timeValidHomeWeight` once subsumed.
- **4c**: re-validate `_stat_db_timevalid_slide` + `_stat_db_timevalid_slide_mtm` (pointed at
  dated `reattachMTM`) + the Mode-2 SBC.  NB the clockRates re-keying guard (memory
  `mode2-mode1-topology-move-corruption`).  Spec `\secref{timevalidspr}`/`\secref{timingwrapper}`
  already describe `\datedpgamtm` — likely NO LaTeX amendment (propose-first if so).

### Stage 5 — CLI flag collapse
`--weight-reattach-mtm` (+ deprecated alias `--weight-spra-pendant-mtm`, which currently
still maps to the `reattachMtm` key), `--reattach-realign`, `--reach`/`--mtm-k`/
`--resample-pendant`. Collapse the per-move flags now that they all route to one engine.

## Gotchas / process

- **DB tests are `_stat_` (excluded from `npm test`).** Suite-green is necessary but NOT
  sufficient for move-WIRING correctness — validate dispatch wiring with a `runMCMC`
  smoke under `strictMoves:true`, and lean on the `_stat_db_reattach_mtm` gates for the
  engine.
- **Do NOT use `isolation:'worktree'` subagents here** (memory
  `worktree-subagent-stale-base`): the worktree branched off a stale commit lacking
  `reattachMTM`, burned 272k tokens, unmergeable. Do DB-critical kernel edits in main.
- **Don't silently shrink scope** (memory `dont-silently-reduce-announced-scope`): name
  any deferral out loud. The one standing deferral is NNI→Stage 3 (needs the symmetric
  selection).
- `main.tex` is the spec — propose-first before editing (CLAUDE.md). The unified
  PGMTM/PGAMTM spec already landed (afef8c7); Stage 3's symmetric-NNI selection may want
  a small amendment to `\secref{attachpolicy}` (line ~3478 "ratio is 1" is for the clean
  framing; propose if you touch it).
- Remaining tracked experiment files referencing deleted moves were tidied; untracked
  `ts/experiments/{gibbsspr-probe,gibbsspr-variance-probe,bb12029-sliced-slidenode-test,
  diag-topo-loglik}.ts` are NOT mine — leave them.
