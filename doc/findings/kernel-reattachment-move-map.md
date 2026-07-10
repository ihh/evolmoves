# Kernel reattachment-move map (prune / regraft / align) — Mode 1 & Mode 2

**Status:** reference map, 2026-07-07. Companion to `doc/archive/batched-multitry-reattachment.md`
(the proposed batched multi-try generalisation) and `doc/archive/reattach-rewire-handoff.md` (the
unification history). All references are `file:line` at the time of writing (line numbers drift; the
symbol names are the stable anchors).

**Headline fact:** there is no longer a standalone `PruneGraft`/`PruneGraftAlign`/`SlideNode`/`NNI`
move dispatch. Every Mode-1 reattachment move AND both Mode-2 time-tree slides route through **one
engine, `reattachMTM`** (`ts/mcmc-runner.ts:2169`). `PruneGraftAlign`/`PruneGraft` in `ts/mcmc.ts`
survive as thin wrappers over `pruneGraftAlignForward`/`pruneGraftForward`, which `reattachMTM` calls
per candidate.

---

## Part 1 — `ts/mcmc.ts` kernels (the pure per-candidate constructions)

### `SampleMidpoint` (:402) / `logSampledMidpointPathProb` (:514)
Inserts a midpoint node `m` on edge `(l,n)`; caller supplies `t_lm`, `t_mn` derived. **The Mode-1/2
seam lives here:** `const t_mn = t_mnOverride ?? (t_ln - t_lm)` (:420-421). Mode-1 default = constant-rate
split (`t_mn = t_ln − t_lm`); Mode-2 passes `t_mnOverride` (the two halves get independent clock rates).
Mechanism: builds a `TriadHMM(params, t_lm, t_mn)`, `TriadElim`, `TriadForwardMatrix`, tracebacks to
sample the joint `(l,m)+(m,n)` triad path, `SplitBranch`. Returns the `p_1·p_2` split density — **purely
the indel (TKF92 triad-HMM) factor**; no substitution factor in the midpoint step. `safeLogSub` guards
underflow → `−∞` → clean reject (never NaN).

### `AlignNodes` (:619) / `logAlignNodesProb` (:657)
Given detached subtrees rooted at `m` and `x` and pendant length `l_mx`, samples the pairwise alignment
`phi_mx` and glues `x` onto `m`. **Both substitution AND indel factors enter here.** Profiles are
Felsenstein root-conditional CLVs: `logHistoryRootPSWM(hm/hx, m/x, params.sub)` (:631-634); a
`TKF92JointPairHMM` + `makeSmideForwardAsync(...)` runs the enveloped Forward. Returns a 4-tuple whose
**4th value is the alignment-marginal** `forwardMatrix.getLogForward()` (:648) — the `T_marg` the w_z
weight needs. `logAlignNodesProb` has an **envelope-membership guard** (:683-693): a reverse path that
exits a confining envelope returns `−∞` (DB).

### `SplitAndAlign` (:1950) / `logSplitAndAlignProb{,Decomposed}` (:1980)
Composition: `SampleMidpoint` → `MakePairGuide` → `AlignNodes`. Threads out `logProbMid` (indel-only
midpoint) and `logProbAlign` (sub+indel pendant align) **separately** (:1969-1976) — exactly what the w_z
weight needs. `t_mnOverride` and `relayK` are the Mode-2 knobs. `logSplitAndAlignProbDecomposed` returns
`[total, mid, align]` for the reverse direction.

### `pruneGraftAlignForward` (:2422) — the workhorse `reattachMTM` calls per candidate
1. `SamplePaths` on `{(i,j),(j,k),(j,x),(l,n)}` → source lift density `logProbSampledPaths` (forward `p_2`).
2. `#76` over-length early reject.
3. `DeleteBranch(j,x)` + `MergeBranches(i,j,k)` → contracted tree; **Mode-2 override**
   `history_ik.branchLength.set((i,k), mode2.l_ik)` (:2473-2475).
4. `SplitAndAlign(...l_lm, l_mx,...mode2?.l_mn, relayFwd)` → `phi_*`, `h_prime`, decomposed
   `logProbSplit/logProbMidFwd/logProbAlignFwd`.
5. Reverse densities via `logSplitAndAlignProbDecomposed` on `phi_ik = phi_ij∘phi_jk`; reverse lift
   `logProbSampledPathsPrime`.
6. Two targets `logLHPrime = logTarget(h_prime)`, `logLHistory = logTarget(history)`.
Returns a **`PGAForwardBreakdown`** (interface :2391) carrying every factor decomposed, incl. the w_z
lift sums (:2524-2531): `destLiftSum = logProbSampledPathsPrime − L_mx` (= `L_lm+L_mn+L_ik`),
`srcLiftSum = logProbSampledPaths − L_jx`, `lenLn`, `lenIk = mode2 ? mode2.l_ik : bl(i,j)+bl(j,k)`.
`pruneGraftForward` (:2548, non-realign `\pgmtm`) is the same but carries the pendant alignment through
(two size-equality guards) and sets `logProbAlignFwd/Rev = 0`.

### `PruneGraftAlign` (:2703) / `PruneGraft` (:1798)
`PruneGraftAlign` = call `pruneGraftAlignForward`, assemble the classic (non-MTM) Hastings ratio
(:2727-2731): `(logProbSplitPrime − logProbSplit) + (pathPrime − path) + (logLHPrime − logLHistory)`.
`PruneGraft` = the alignment-free SPR (`SampleMidpoint` only; two preconditions gate the move).

### `AlignSubtree` (:2221) + `AlignSubtreeRewindSplits` (:2075)
Whole-subtree realign (SPR-with-realign of a sampled subtree). `SamplePaths` over the subtree →
`AlignSubtreeRecordSplits` peels split entries → `AlignSubtreeRewindSplits` replays in reverse
(`rewindIterStd`→`SplitAndAlign`, `rewindIterDeg`→`AlignNodes`), accumulating `logHR += log_h2 − log_h1`
per iteration (split into `_mid`/`_align` sub-sums). The returned HR is the **full M-H log-ratio**
including the target ratio (the runner must NOT add a target ratio on top, :2302-2311).

### Carried-homology surrogate (the proposal, no realign, no rng)
`buildCarriedHPrime` (:2652) — deterministic carried regraft: near endpoint via reachability, `m` at
geometric midpoint with an all-match stub, pendant `a_mx = a_xe` (transitive homology). `pruneGraftCarriedLogSub`
(:2688) = `makeTKFLogLikelihoodComponents(...).logSub` of that carried `h'` — **substitution-only**,
deterministic. Optimised batched form: `makeCarriedCLVScorer` (`ts/carried-clv.ts`), an up-down
(inside-outside) sweep giving directional CLVs `down`/`restAtP` cached by column content, combining at
`m` in `O(A²)`; parity-tested bit-for-bit vs the reference (`carried-clv-parity.test.ts`, ~1e-9).

---

## Part 2 — `ts/mcmc-runner.ts`: the multi-try engine + attachment policies

### Attachment enumeration & the four policies
`AttachmentPoint` (:91), `OrientedCandidate` (:105), `AttachmentProposal` interface (:239) with
`sample(...)` + `logHRContribution(history, h_prime, attachment, nniOnly)`.
`enumerateAttachmentCandidates(tree, j, x, neighbours, nniOnly)` (:173) — the shared candidate set (so
forward/reverse are consistent). Policies:
- `uniformAttachmentProposal` (:265) — ratio 0.
- `nnAttachmentProposal` (:318) — NNI/NNIA, uniform over `enumerateNNIMoves` (`2(n−3)` interchanges), ratio 0.
- `distanceWeightedAttachmentProposal(cfg)` (:409) — reach-`d` `∝ decay^(dist−1)`; HR = `log Z_fwd − log Z_rev`.
- **`likelihoodWeightedAttachmentProposal(params, beta, candidateScorers)`** (:569) — the bali-phy edge
  selection.

### The likelihood-weighted selection core (:527-668)
- `scoreCarriedEdgeSub` (:540) — **β-less** carried substitution score `s_sub`; `scoreCarriedEdge` (:527) ×β.
- `withResidual` (:592) — candidate logit `β·s + Σ f_θ(ctx)` (the external residuals; empty ⇒ bit-identical).
- `scoreAll` (:606) — the core loop: `makeCarriedCLVScorer` batch path with a per-edge
  `scoreCarriedEdgeSub` fallback; the residual is injected on **both** paths (fwd/rev symmetry).
- `sample` (:624) — pick `j,x`, enumerate, `scoreAll`, `pickProportionalLog` (one rng draw); fills the
  trajectory sink.
- `logHRContribution` (:646) — `scoreAll` twice (fwd around `(j,x)` in `history`, rev around `(m,x)` in
  `h_prime`); returns `selectionLogQ(rev) − selectionLogQ(fwd)`, `selectionLogQ(logW,idx)=logW[idx]−logSumExp(logW)`.

### `reattachMTM` (:2169) — the single-target Liu–Liang–Wong structure
Signature `(rng, history, params, bandWidth, priorLogProb, maxProposalSeqLen, opts, currentExtra, terms)`.
`ReattachOpts` (:2117): `realign` (PGA vs PG), `K` (length tries on ONE branch), `pendant`
(`'inherited'|{rate}`), `attach` (`'uniform'|'nn'|DistanceWeightConfig|LikelihoodWeightConfig`),
`dated?` (Mode-2), `logTrajectory?`. Flow:
1. Resolve policy; select `(i,j,x,k,l,n)` + forward target (Mode-1 `sample`; Mode-2 dated branch :2268).
2. Per-candidate forward = `pruneGraftAlignForward` (realign) or `pruneGraftForward`.
3. Timing wrapper → length tuple + scalar densities `logQ`/`logQTilde` (`undatedWrapper` :2366).
4. **`reattachWeight`** (:2384): `W = (logLHPrime − logProbAlignFwd) + priorOf(h_prime, extra) +
   destLiftSum − logProbMidFwd − logQ`; `wHome` the mirror. This is the **w_z augmented-target weight**.
5. Forward `K` trials → `logZF = logSumExp(logWs)`.
6. Select `k* ∝ W`.
7. Reverse reference set = `star.logWHome` (home stratum) + `K−1` fresh reverse trials on `(i,k)` →
   `logZR`.
8. Attachment Hastings `logAttach` (Mode-1 = `attachmentProposal.logHRContribution`; Mode-2 = count/lik ratio).
9. Accept: `logA = logZF − logZR + logAttach + hook.logHR`; `Util.log(rng()) < logA`.

Guards: `K>1`+hook throws; dated+hook throws; a `realignDecoupledFactors` term throws.

---

## Part 3 — Mode 1 vs Mode 2

**The mode is carried in `ChainState.extra`, not `History`.** `branchLengthsFromState` (`ts/tree-state.ts:83`)
is the switch: `nodeTimes`+`clockRates` present ⇒ Mode-2 (`deriveBranchLengths`); `tree.branchLengths`
slot ⇒ Mode-1; else base. `isTimeTreeMode` (:102), `nodeTimesFromState`/`clockRatesFromState`/
`rootFromState` (:108-133).

Inside `reattachMTM`, the Mode-2 branch (:2268) reads `nodeTimes/clockRates/root` from `currentExtra` and
differs from Mode-1 in three ways:
- **Time-valid candidate set:** `timeValidEdges(Tprime.tree, nodeTimes, root, tX)` (`ts/timetree/topology.ts:57`)
  — non-root edges with a non-empty insertion window — instead of `enumerateAttachmentCandidates`, minus
  the self edge and beyond `reach`.
- **Dated timing wrapper `makeDatedWrapper` (:2420):** draws a node age `t_m ~ U(window)` + created-edge
  rates `ρ_mn, ρ_mx ~ lognormal(M,σ)`, inherits `ρ_lm, ρ_ik`, derives the four lengths
  `l_lm=ρ_lm(t_top−t_m)` etc., returns `mode2:{l_mn, l_ik}` (the `t_mnOverride`/`l_ik` overrides) +
  clock-rate densities `logQ`/`logQTilde` over the age window, and re-keys `tree.nodeTimes`/`tree.clockRates`.
- **Prior + Hastings:** Mode-1 `undatedPriorOf(h)=priorLogProb(h)`; Mode-2 `datedPriorOf(h,extra)=
  sumTermLogProbs(terms,{history,extra})` (coalescent+clock). `logAttach` = `log|fwdSet| − log|revSet|`
  (uniform) or the `selectionLogQ` importance ratio; `proposedExtra` returns the winning candidate's
  re-keyed times/rates.

Dispatch (:3317): `pruneGraftAlign`/`pruneGraft`/`slideNode(Align)`/`nni(Align)`/`reattachMtm`/
`timeValidSlide{,Mtm}` are all `reattachMTM` calls differing only in `opts`.

---

## Part 4 — The externally-supplied proposal seam (attachment scorer/filter)

- `AttachScorerCtx` (`ts/priors.ts:508`): `{contracted, root, j, x, edge:{l,n}, sSubst (β-less), history}`.
  Read identically by forward and reverse `scoreAll` ⇒ any deterministic residual is DB-safe (the
  arbitrary-weights firewall). Correctness obligation: `candidateScorer` must be a deterministic function
  of the **canonical history** (child-order + leaf-relabelling invariant).
- `AttachFilterCtx` (:473) — feasibility predicate (the monophyly `candidateFilter` seam;
  support-restriction lemma).
- `LogTargetTerm.attachmentPolicy` (:563) `{ candidateFilter?, candidateScorer? }` — a term supplies these;
  the runner harvests them (`ts/mcmc-runner.ts:2218`). No production term defines one ⇒ all attachment
  moves are currently bit-identical to the pre-seam kernel.
- `LikelihoodFactorOverride` (:460) is a *separate* seam (replaces a likelihood factor, not the proposal).

NN groundwork (all always-off, bit-identical when unused): `ts/nn-features.ts` (FEATURE_SCHEMA_VERSION=1,
6 frozen order-free scalars), `ts/nn-reward.ts` (windowed-MSD), `ts/nn-trajectory-logger.ts`
(`--nn-log-trajectories`, a pure sink), `experiments/nn-replay.ts`. LaTeX: `doc/tex/nn-kernel.tex`
(`\eqnref{nnresidualweight}`), `\secref{pluggableattach}` (`main.tex:3599`, the arbitrary-weights +
support-restriction lemmas).

---

## Part 5 — Acceleration tiers a batched Forward move would use

- **WGSL/WebGPU:** `smide_forward_rowscan.wgsl` (5-state odds Forward, production), `felsenstein_upward.wgsl`
  + `felsenstein_root_pswm.wgsl`; host `ts/webgpu/host.ts` (`tryGetHost`, `storageBuffer`, `readBufferF32`,
  pipeline caches keyed by `(LX,LY)` override consts). **No multi-problem batched dispatch today** — it is
  the deferred "batch/vmap" item (`doc/plans/webgpu-port.md` §11); Felsenstein already batches columns but
  not trees. Only `maxStorageBufferBindingSize` is probed today (`profile-forward.ts:125`).
- **Rust+WASM (f64):** `ts/wasm/wasm-loader.ts` (`isBrowser`, `getWasmModuleSync`, `initBrowserWasm`);
  `makeSmideForward` (`ts/smide-wasm.ts`), `felsensteinMSALogLikelihood` (`ts/felsenstein-wasm.ts`, batches
  all columns in one call). `rust/pkg` is gitignored ⇒ absent on a fresh clone ⇒ TS fallback until
  `npm run build:wasm`.
- **Async shims (WGSL > WASM > TS):** `makeSmideForwardAsync` (GPU full-envelope only),
  `felsensteinMSALogLikelihoodAsync` (+ column dedup + cross-eval memo). GPU is f32 (`atol 1e-3` parity);
  WASM/TS f64 (`atol 1e-12`).
- **Ledger firewall:** `ts/ledger/exec-mode.ts` — `wasm-f64` = bit-exact/audit (`auditTierClaim` requires
  `TaggedRun<'wasm-f64'>`), `gpu-f32` = statistical. **M-H acceptance must stay f64**; GPU f32 feeds only
  proposal/target-density DP reads.
- **Precomputable across candidates:** the branch-length-keyed Felsenstein `BranchExpCache` in
  `precomputeFelsensteinParams`; `packHmmEmissions` (logTrans/block-packed logSub/logIns/logDel constant
  per model/branch); the `(LX,LY)`-binned pipeline caches; column dedup/memo.

---

## Design seam for the batched multi-try generalisation

Reuse `reattachMTM`'s `Candidate`/`wrapper`/`reattachWeight` triple (:2360-2405) + the `AttachmentProposal`
interface (:239) + `PGAForwardBreakdown` (`ts/mcmc.ts:2391`, exposes every sub/indel/lift/target factor
decomposed). The accept algebra `logZF − logZR + logAttach + hook.logHR` (:2575) and the forward/reverse-
symmetric `scoreAll` pattern (:606) are the DB invariants to preserve. See
`doc/archive/batched-multitry-reattachment.md`.
