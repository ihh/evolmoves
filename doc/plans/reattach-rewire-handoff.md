# Handoff: reattachMTM rewire/trim + degree-2 suppression

**Status as of commit `6bec330` (2026-06-20).** Fast suite green (913/913) at every
commit below. This is the single source of truth for continuing the work — ignore any
`~/.claude/plans/*` file folded in by a compaction (those are stale).

## The goal (Ian's directive)

Unify every reattachment move onto ONE engine, `reattachMTM`, and trim the redundant
movers. "Replace PG with a PGMTM move; NNI should go through PGMTM." No move scores more
than one attachment branch. Mode-2 folds in too. Alongside this: Mode-1 trees become
unrooted (degree-2 root suppressed) so NNI is a clean symmetric move.

## Architecture (already built, committed)

`reattachMTM(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, opts)` —
`ts/mcmc-runner.ts`. `opts: ReattachOpts = { realign, K, pendant, attach }`:
- `realign: true` ⇒ **PGAMTM** (realigning, `pruneGraftAlignForward`, the **w_z**
  augmented-target weight); `false` ⇒ **PGMTM** (non-realigning, `pruneGraftForward`).
- `K` — length-tuple tries on ONE target branch (Liu–Liang–Wong MTM).
- `pendant: 'inherited' | { rate }` — inherit ℓ_jx, or resample ℓ_mx ∼ Exp(rate).
- `attach: 'uniform' | DistanceWeightConfig` — uniform (ratio 1) or reach-d
  (`distanceWeightedAttachmentProposal`, exact `log Z_fwd − log Z_rev`). **NNI (`'nn'`)
  is intentionally NOT here** — see Stage 3.

The **w_z weight** is DB-exact (validated, `_stat_db_pga_mtm_wz`, flux maxDev 0.079; see
memory `prunegraftalign-mtm-wz-db-exact`): `log W = (logLH − logProbAlign) + prior +
liftSum + log ℓ − logProbMid − log q`. DB gates live in `_stat_db_reattach_mtm.test.ts`:
Gate 1 (K=1 inherited uniform ≡ PGA, 0.288), Gate 2 (K=4 resample Exp-prior, 0.405),
Gate 3 (PGMTM, 0.087), Gate 4 (reach-d, 0.267).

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

**Degree-2 suppression is COMPLETE for production** (CLI un-roots Mode-1; Mode-2 keeps
its dated root). Key facts (memory `mode1-degree2-suppression`): suppression must be at
the CLI / where the history is FIRST created, NOT inside `runMCMC` (caller builds
terms/config against the original history → stale `R` refs → NaN). Existing
substmodels/priors tests keep their degree-2 fixtures (orthogonal to topology). TKF92
isn't Chapman-Kolmogorov so the tiny logL perturbation from merging two branches is the
already-accepted approximation, NOT a blocker (memory `tkf92-not-chapman-kolmogorov`).

## Remaining stages (exact)

### Stage 2 — reroute default-on PG/PGA/Slide through `reattachMTM` ⚠ HIGH-STAKES
Change these dispatch arms (`ts/mcmc-runner.ts`, the `else if (moveType === ...)` chain):
- `pruneGraft` → `reattachMTM(…, { realign:false, K:1, pendant:'inherited', attach:'uniform' })`
- `pruneGraftAlign` → `{ realign:true, K:1, pendant:'inherited', attach:'uniform' }`
- `slideNode` → `{ realign:false, K:1, pendant:'inherited', attach:{reach:slideReach, decay:slideDecay} }`
- `slideNodeAlign` → `{ realign:true, …, attach:{reach,decay} }`
- Delete `slideNodeMove`. **Keep `tryPruneGraftMove`** (NNI still uses it until Stage 3).
- **No terms-hook support needed** — verified: NO term defines `onHistoryProposed`, and
  Mode-2 disables PG/PGA. `priorLogProb` carries the prior. `reattachMTM` already returns
  `proposedExtra` via `withBranchLengthSlot`, and the w_z weight carries the
  `log ℓ_ln`/`log ℓ_ik` length correction that `tryPruneGraftMove` did explicitly.
- **DB-equivalence:** Gate 1 shows K=1-inherited-uniform ≡ PGA. But it is a DIFFERENT
  kernel (different RNG consumption), so the trajectory changes → **golden rebaseline**
  required: `branch-length-migration-bit-identical` (regen with
  `EVOLMOVES_WRITE_BL_GOLDEN=1`), and triage other replay/value tests
  (`_rng_replay`, `_alignnodes_context_replay`, `attachment-proposal-bit-identical`) that
  pin PG/PGA trajectories. **Confirm the new trajectory is structurally sound before
  enshrining a regenerated golden** (don't paper over a NaN).

### Stage 3 — NNI as symmetric move through `reattachMTM`
NNI's balance problem is the SELECTION SCHEME, not the degree-2 root (memory
`mode1-degree2-suppression`): the node-first count `(d_i−1)+(d_k−1)` is asymmetric on
leaf-vs-internal neighbours. Fix = **root-first / aunt-swap** (Ian's mental model: "pick
a random root for the move, swap a node with its aunt") or edge-first — symmetric by
construction (`2(n−3)` moves, ratio 1, NO count-ratio term). Implement as a new attach
policy or a small NNI selection; route `nni`/`nniAlign` through `reattachMTM`; delete
`tryPruneGraftMove`. DB-test on a SUPPRESSED ≥6-leaf fixture (the 4-leaf is degenerate —
all `nn` moves are root-slides; see memory `flux-db-blind-to-selection-potential`: the
flux test can't see a selection-weighting, so target validation = SBC-with-topology #75).

### Stage 4 — Mode-2 dated `reattachMTM`
Add a `dated` path subsuming `tryTimeValidSlideMTM` + `tryTimeValidSlideReattachMTM` +
`tryTimeValidSlideMove`: `\bvalid` time-valid attachment + the node-age/clock-rate
densities + the `timevalidspracc` factor under the w_z weight. Re-validate DB (flux gate)
+ the Mode-2 SBC. Then delete the three `timeValid*` functions. NB the clockRates
re-keying guard (memory `mode2-mode1-topology-move-corruption`).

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
