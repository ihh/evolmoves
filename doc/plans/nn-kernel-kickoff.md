# Neural-proposal kernel — clean-context kickoff handoff

**Purpose:** a start-here handoff for an agent picking up the **neural-guided MCMC proposal kernel**
(REINFORCE-trained regraft proposals) with a fresh context. The **0D groundwork is already SHIPPED**
(always-off, correctness-neutral); this doc says what's there, the non-negotiable correctness invariants,
and the phased build that remains. Prepared 2026-07-02.

---

## 0. What this is (one paragraph)

Treat MCMC as an MDP and tune a proposal net `π_θ` by **REINFORCE** on a **backward-windowed
mean-squared-displacement** reward (a truth-free proxy for trace-weighted mixing), with the **sibling
leave-one-out (RLOO)** baseline native to Multiple-Try Metropolis. The learned piece is a **per-candidate
additive residual `f_θ`** on the regraft target-edge selection score, consumed by the existing MTM
reattach kernel. It is DB-safe **by construction**: the residual enters the forward and reverse candidate
enumerations *identically*, so "arbitrary/learned weights affect mixing, not correctness" (the
Extension-I firewall lemma). `f_θ ≡ 0` ⇒ **bit-identical** to today.

## 1. Read these first (authoritative, in order)

1. `doc/proposals/nn-mcmc-proposal-plan.md` — the reconciliation + **phased build (§5)** + the
   **correctness plan (§6, non-negotiable)** + open decisions (§7). **The spine.**
2. `doc/proposals/nn-mcmc-proposal-design.md` — the underlying design (the MDP framing, the net).
3. `doc/plans/evolbrew-execution-plan.md` §0D — the groundwork scope + decisions (10)–(12).
4. `ts/priors.ts` lines ~485–582 — the `candidateScorer` seam doc-comment + `AttachScorerCtx` +
   **the CORRECTNESS OBLIGATION** (read this verbatim before touching the scorer).

## 2. What's already SHIPPED (0D groundwork — do NOT rebuild; all always-off, bit-identical when unused)

- **The seam.** `ts/priors.ts`: `attachmentPolicy.candidateScorer?: (ctx: AttachScorerCtx) => Real` — a
  per-candidate additive residual on the likelihood-weighted selection logit. `AttachScorerCtx` gives the
  contracted tree, root, `j`/`x`, the oriented candidate edge `{l,n}`, the β-less carried-homology
  `sSubst`, and the base `history`. `ts/mcmc-runner.ts`:
  `likelihoodWeightedAttachmentProposal(params, beta, candidateScorers = [])` folds the residual into
  BOTH `scoreAll` paths (forward `sample` + reverse `logHRContribution`); `scoreCarriedEdgeSub`,
  `bfsNodeDepths`, `MoveOutcome.reattachTrace?`, `MCMCConfig.logTrajectory?`, `ReattachTrace`/
  `AttachmentSelectionSink` are exported.
- **The featurizer.** `ts/nn-features.ts`: `extractCandidateFeatures(input): Float32Array`,
  **`FEATURE_SCHEMA_VERSION = 1`**, and the **FROZEN** `FEATURE_NAMES_V1` (6 scalars: `sSubst`,
  `candidateBranchLen`, `pendantBranchLen`, `mergedBranchLen`, `xSubtreeLeafCount`, `graphDistJToL`).
  Invariance-tested (`nn-features-invariance.test.ts`) — features identical under child-permutation +
  leaf-relabel. **Do not change the v1 schema without bumping the version** (logged trajectories must stay
  replayable).
- **The reward.** `ts/nn-reward.ts`: `computeWindowedMSD(...)` (backward-windowed, z-scored, weighted
  topology/branch/alignment displacement; window 8, equal weights = the v1 frozen choice). **Truth-free.**
- **The logger + replay.** `ts/nn-trajectory-logger.ts` (`makeTrajectoryLogger`, `TrajectoryRow`,
  reads the `onProposal` hook under `logTrajectory`; **relocated from `experiments/` to the production tier
  in P0** so the CLI can import it) + `ts/experiments/nn-replay.ts`
  (`readTrajectory`, `selectionLogQFromRow`, `verifyRoundTrip` — proves the logs reconstruct `∇log π_θ`).
- Tests: `candidate-scorer-bit-identical.test.ts`, `nn-features-invariance.test.ts`,
  `nn-trajectory-logger.test.ts`, `nn-reward.test.ts` (all green).

## 3. Correctness invariants — NON-NEGOTIABLE (from plan §6)

1. **`f_θ ≡ 0` ⇒ bit-identical.** Adding/enabling the residual path with a zero net must reproduce today's
   chain byte-for-byte. This is the primary regression gate (`candidate-scorer-bit-identical.test.ts`
   already pins the seam; extend it as the net wires in).
2. **The scorer MUST be a deterministic function of the CANONICAL history** — invariant under child-order
   permutation AND leaf relabelling — so the forward `q(c|H)` and reverse `q(c'|H')` featurise the
   corresponding candidate identically. **The featurizer-invariance test is the SOLE correctness gate for
   this** (flux DB is BLIND to selection-weight bugs — a non-canonical scorer silently breaks the MH ratio
   without failing a flux/DB check). Any new feature must pass the invariance test.
3. **The residual is added IDENTICALLY forward and reverse** (inside the single `scoreAll` enumeration).
   Do not add it on only one side, or condition it on move direction — that breaks the firewall.
4. **The reward NEVER enters acceptance.** Windowed-MSD trains θ *offline*; it is never in α. It is
   truth-free for v1; if truth ever enters the reward it must be quarantined to the offline gradient and
   NEVER touch the chain.

## 4. The phased build that remains (plan §5)

- **P0 — log trajectories. ✅ SHIPPED 2026-07-02.** The `--nn-log-trajectories <file.jsonl>` CLI flag is
  wired (`options-spec.ts` + `ts/cli/evolmoves.ts`): it sets `MCMCConfig.logTrajectory` + the logger's
  `onProposal` on the single-chain config and closes the stream at teardown; the `nn-trajectory-logger.ts`
  logger was relocated `experiments/` → production `ts/`. Records under `attach:'likelihood'` (the default),
  refused with `--replica`/`--families`/multi-chain-ASDSF. `cli-nn-log-trajectories.test.ts` is the
  end-to-end gate (flag → replayable JSONL).
- **P0.1 — SELF-SUFFICIENT training rows (row schema v2). ✅ 2026-07-02.** Each row now carries the
  per-candidate **feature matrix** (`features: K × FEATURE_DIM_V1`) computed by the SAME
  `nn-features.extractCandidateFeatures` a deployed `f_θ` would use, so the reward join needs only
  `(trajectory.jsonl, samples)` — never a history replay. The kernel's `AttachmentSelectionSink`/
  `ReattachTrace` now carry the oriented endpoints (`candL`/`candN`) + the β-less per-candidate `sSubst`
  (captured from the same `scoreAll` pass — bit-identical when logging off; `candidate-scorer-bit-identical`
  green). Pinned: `features[i][0] === fround(logWs[i])` at β=1 (feature-0 = sSubst ↔ logit). **Still to do
  (P2-side):** the reward join — map each logged move's iter → the backward-windowed MSD reward
  (`nn-reward.computeWindowedMSD` over the `--samples` sequence) + the per-sibling RLOO baseline; then
  REINFORCE (`nn-replay.verifyRoundTrip` already reconstructs `∇log π_θ` from the logged logits).
- **P1 — wire `f_θ` as the residual + the bit-identical gate. ✅ LIVE 2026-07-02 (`nn-train.makeLinearResidualScorer`
  + `MCMCConfig.attachmentResidual`).** The fitted linear residual is deployed as a `candidateScorer` reusing
  the SAME `extractCandidateFeatures` (train==deploy); `reattachMTM` adds it into `candidateScorers`
  ALONGSIDE any term scorer, injected identically on the Mode-1 `withResidual` AND Mode-2 `scoreDatedEdge`
  paths. Gates (`candidate-scorer-bit-identical.test.ts`): **deploy-at-w0 hex-f64 chain-identical**
  (regression), nonzero residual ACTIVE+valid (finite acceptance), scorer reads the ctx edge endpoints;
  DB-safety rests on the canonical featurizer (invariance test) + the firewall lemma (`\secref{nnresidual}`).
  **NOT wired to the CLI yet** (UI/CLI owned by the EvolBrew agent — coordinate before adding a flag). **Named
  backstop (deferred to `_stat_`):** a nonzero-residual SBC — refutes-only per [[reason-dont-experiment-for-db]];
  the proof (invariance + lemma) + the w0 gate are the operative correctness.
- **P2 — train offline** (REINFORCE + the sibling-LOO/RLOO baseline) on the logged trajectories. Offline,
  so the reward computation and net training never touch the sampler's hot loop or its correctness.
  - **P2 core landed (2026-07-02, `ts/nn-train.ts`, `nn-train.test.ts`):** the offline REINFORCE trainer for
    the LINEAR residual `f_θ = w·features`. `π_θ = softmax(baseLogits + f_θ)` (baseLogits = the logged
    `logWs`; `w=0` ⇒ base policy exactly). `policyGradient` = the exact softmax score-function
    `A·(features_chosen − E_π[features])` (finite-difference-gated to 1e-4), `standardizeAdvantages`
    (per-batch mean-0/var-1), `trainReinforce` (full-batch ascent + optional L2), + the reward join
    (`examplesFromRows`, `perMoveRewards` = move-iter → first sample-at-or-after's windowed-MSD reward).
    Gates: FD gradient, base-policy-at-w0, LEARNS a planted signal (predictive weight ↑, reward ↑), L2
    shrinkage.
  - **P2 loop-composes (2026-07-02):** `nn-train-integration.test.ts` runs a REAL logged chain → reward-join
    → train end-to-end (surrogate objective ascends; epochs=0 = base). The OFFLINE HARNESS
    `ts/experiments/nn-train-run.ts` (`trainFromFiles(traj.jsonl, samples.stk, alphabet, {thinning,burnIn})
    → weights.json`, `readHistoryTrace` multi-record Stockholm parse + `reconstructSampleIters`) makes it
    runnable from saved files; `nn-train-run.test.ts` gates the file round-trip. So: log via the CLI's
    `--nn-log-trajectories`+`--samples`, then `tsx nn-train-run.ts … → weights.json`, deploy via
    `makeLinearResidualScorer`.
  - **Still to do (named):** the sibling-LOO/RLOO baseline (decision (10) — needs per-candidate outcome eval,
    over the batch-mean floor); a nonzero-residual SBC backstop (`_stat_`); the MLP `f_θ` (drop-in, same
    score-function via backprop — pairs with the richer deferred features, not the 6 v1 scalars); discounted
    reward-to-go credit; P3 ESS/second + oracle measurement (the go/no-go).
- **P3 — deploy + MEASURE (the go/no-go).**
  - **Measurement harness landed (2026-07-03, `ts/experiments/nn-measure.ts`, `nn-measure.test.ts`):** the
    A/B experiment that answers "does the trained residual improve mixing?" — train → deploy
    (`attachmentResidual`) → run BASE vs TRAINED over paired-seed replicates → measure topology/logL ESS,
    **ESS/second**, windowed-MSD, and (oracle mode, simulated truth) the approach-to-truth RF curve; prints a
    table + a GO/NO-GO/INCONCLUSIVE verdict (topo-ESS/s, logL-ESS/s fallback when topology is frozen). An
    EXPERIMENT (always exit 0), not a hard-assert test. Self-contained/jest-safe (inlines the tree/params +
    displaces via runMCMC — does NOT import the ESM-only `benchmarks/recovery.ts`). Fair: same start, paired
    seeds, disjoint training seed, `gpuPolicy:'neither'`, JIT warm-up. Run:
    `EVOLMOVES_DISABLE_WGSL=1 npx tsx ts/experiments/nn-measure.ts --mode oracle --leaves 6 --reps 3`.
  - **Still to run:** the actual go/no-go measurement at meaningful scale (the harness is built; the *number*
    is TBD — H2 says small-scale is where the residual may NOT pay off).
  - **Still to do (named):** the Rust/WASM net forward-pass deploy (v1 is a TS linear residual); the MLP `f_θ`
    (pairs with the richer deferred features); the sibling-LOO/RLOO baseline; the nonzero-residual SBC backstop.

## 5. Open decisions (plan §7 + execution-plan 0D)

- **(10) RLOO baseline over the CANDIDATE set** (the MTM siblings), not the K length-retries — decided.
- **(11) The `candidateScorer` LaTeX amendment** to `\secref{pluggableattach}` (the residual generalises
  the filter's `{0,−∞}` mask to a real additive logit; DB by the same firewall lemma) — **propose-first**
  before landing the net (spec-first; a one-paragraph amendment). Named deferral from 0D.
- **(12) The v1 feature schema is FROZEN** (`FEATURE_SCHEMA_VERSION = 1`) — freeze before logging at scale;
  bump the version to add features (keeps old logs replayable).
- **v1 move scope = the regraft TARGET head only** (the residual on `scoreEdge`); move-type / source /
  continuous-length heads are later.
- Reward weighting across RF / branch-length / alignment — start equal z-scored weights (the shipped
  default); it's a cheap reward-design knob *outside* the gradient graph.

## 6. Tiers + logistics

- **TypeScript is the reference tier** (the seam, featurizer, reward, logger all live here). The net's
  training + deploy forward-pass target **Rust/WASM** (plan §4: same forward pass trains and deploys, no
  train/deploy drift). v1 can prototype the net in TS.
- **Work on a branch** (e.g. `nn-kernel`), not `main`; rebase periodically. The NN work is largely additive
  to `mcmc-runner.ts` / `priors.ts` (the seam) + new `ts/nn-*.ts` / `ts/experiments/nn-*.ts` files.
- **The seam is a stable contract** the kernel-side agent maintains: `candidateScorer` / `AttachScorerCtx`,
  the frozen featurizer, the windowed-MSD reward, the trajectory logger/replay. If you need a new feature
  or a seam change, that's a coordination point — flag it (and bump `FEATURE_SCHEMA_VERSION`).

## 7. First-tasks checklist

- [x] Branch `nn-kernel` off `main`. *(2026-07-02)*
- [x] Read plan §5–§7 + the `priors.ts` `candidateScorer` correctness obligation.
- [x] P0: wire `--nn-log-trajectories <file.jsonl>` (options-spec + cli, reusing `logTrajectory` +
      the logger); capture real chains under `attach:'likelihood'`. *(SHIPPED 2026-07-02 — the logger was
      relocated to the production tier `ts/nn-trajectory-logger.ts`; single-chain guard + teardown-close;
      `cli-nn-log-trajectories.test.ts` end-to-end gate.)*
- [x] Propose the `candidateScorer` LaTeX amendment to `\secref{pluggableattach}` (spec-first).
      *(PROPOSED — `doc/archive/proposals/nn-candidate-scorer-latex-amendment.md`, awaiting Ian's approval; main-body
      spec, NOT under the phylodynamics/substitution exemptions.)*
- [ ] P1: wire the net output as the `candidateScorer` residual; **extend the `f_θ ≡ 0` bit-identical
      gate** + keep the featurizer-invariance test green (the sole selection-correctness gate). *(Needs a
      trained net — sequence after P2.)*
- [ ] P2: offline REINFORCE + RLOO baseline on the logs; verify the replay round-trip reconstructs the
      gradient (`nn-replay.ts:verifyRoundTrip`). *(NEXT — the P0 logs now feed it.)*
- [ ] P3: Rust/WASM deploy; ESS/second + oracle check.

**The correctness one-liner to keep in view:** the net changes *which candidate is proposed*, never the
*acceptance ratio* — the residual rides symmetrically in the MTM Hastings normaliser, `f_θ≡0` is
bit-identical, and the featurizer-invariance test is the only thing standing between a mixing win and a
silent DB break. Never trade any of those for a mixing gain.
