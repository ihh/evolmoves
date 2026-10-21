# CO-3 (#138): engine summed-out-MSA target (`withAncestralSeqs` / `--summed-out-msa`)

Faithful-port closeout. TS `--summed-out-msa` installs `ts/ancestral-target.ts withAncestralSeqs`, a
both-factors-owning target that REPLACES base TKF92 with a summed-out sequence target `ℓ = log P_seq + log
P(align|seqs)`, co-sampling ancestral sequences via a reconcile hook (+ an MH `resampleAncestral`). This is
structurally the MixDom pattern (§A2 INC-2) — port on that scaffold, anc-reconcile in place of ψ-reconcile.

## TS shape (ts/ancestral-target.ts + ts/summed-out-examples.ts + ts/alignment-auxiliary.ts)
- `ℓ(H, anc) = opts.seqLogLik(full) + logServiceA(full, params, mode, cache)` where `full = H` with ancestral
  residue slots attached (`historyWithAncestralSeqs`).
- Owns BOTH factors: `likelihoodFactorOverrides = { 'substitution-felsenstein': seqOverride(→ℓ), 'indel-pairhmm': →0 }`;
  `realignDecoupledFactors = ['substitution-felsenstein','indel-pairhmm']` ⇒ realign scored at DECOUPLED base TKF92.
- `baseTKF92(H,p) = logIndel+logSub` of the owned factors — SUBTRACTED so ℓ REPLACES (not stacks on) the base
  (the MixDom `baseOwnedLL` telescope: `losNew/losOld = ℓ − baseTKF92`).
- `resampleAncestral` MH (independence sampler, kind:'mh'): `logQold = log π_Fels(anc|H)` (rng-free, FIRST),
  `anc' ~ π_Fels(·|H)` (`drawAncestralSeqs`), `logQnew = log π_Fels(anc'|H)`; `logHR = logQold − logQnew`;
  runner adds the ℓ ratio. (DISTINCT from the #104 standalone ancestral GIBBS op — this is MH.)
- `onHistoryProposed(oldState, proposedHistory, rng, _region, liveParams)`: `logQold`(rng-free, FIRST) −
  `logQnew`(draw anc' on proposedHistory) = `psiHR`; `losOld = ℓ(old,anc) − baseTKF92(old)`, `losNew =
  ℓ(proposed,anc') − baseTKF92(proposed)`; `logHR = psiHR + (losNew − losOld)`; `extraPatch = {anc: anc'}`.
- `sampleInitial`: `anc = drawAncestralSeqs(partial.history, params.sub, rng)` (consumes chain rng at init,
  like the MixDom ψ seed).

### logServiceA / alignment-auxiliary.ts (NEW machinery, 286 lines)
- `mode='tkf92'` (default; CLI `--summed-out-model tkf92-identity`): `tkf92AlignmentAuxTotal` = Σ per-branch
  `logPairAlignProb(a,x,y,t) − logForward(x,y,t)` (the normalized conditional q(a|x,y); O(L²) Forward denom,
  cached per (x_seq,y_seq,t)). Over EXPLICIT residue sequences via `deltaLogProfile`.
- `mode='uniform'` (Example A fixed-pairHMM): Σ per-branch `logUniformMatchesAuxForAlignment(a, Lx, Ly)` (a
  combinatorial `logBinom` count — alphabet-free, cheap).
- CANONICAL ascending-BranchKey iteration (ledger reproducibility — f64 sum order).

### The two P_seq models (seqLogLik)
- `fixedPairHMMSeqLogLik` (Example A, `--summed-out-model fixed-pairhmm`): a fixed time-INDEPENDENT pair HMM
  `makeFixedPairHMM(pi, {alpha,beta,lambda})`; per-branch `logPairHMM(x,y)` + `nodeMarginalCorrection` (Σ
  (deg−1)·logMarginal over internal nodes — the singleton de-over-count). mode='uniform'.
- `tkf92IdentitySeqLogLik` (Example B, `--summed-out-model tkf92-identity`): the TKF92 summed-out marginal
  (`tkf92SummedOutSeqLogL`); mode='tkf92'. At this model `ℓ` recovers base TKF92 ⇒ IDENTITY reduction
  (the make-or-break bit-check: a `--summed-out-msa --summed-out-model tkf92-identity` chain ≈ base TKF92).

## Engine already has (reuse)
- `sample_ancestral_sequences` (= drawAncestralSeqs; #104) + its density (check: `log_ancestral_sequences_prob`
  — if only the Gibbs path exists, port the free-residue-marginal density `logAncestralSequencesProb`).
- The §A2 both-factors reconcile scaffold (`mixdom_realign_fold` + the align-arm diversion `md_arm`), the
  `historyWithAncestralSeqs` analogue (attach residue slots), canonical-root/peel primitives.
- `deltaLogProfile`/`flatLogProfile` leaf encoding == the engine's existing leaf-broadcast profile build.

## Engine port plan (increments)
1. **P_seq + logServiceA value gate first** (like §A0-Inc3a): a wasm export `engine_summed_out_ell(history,
   model, params)` == TS `ell(full, params)` on evolved histories, BOTH models, 0.00e+0. Ports
   `alignment-auxiliary` (delta/flat profiles, per-branch Forward cache, tkf92/uniform aux) + the two
   seqLogLik + `nodeMarginalCorrection`. This de-risks the numeric core before the chain.
2. **resampleAncestral MH op + sampleInitial seed** (reuse #104 draw + density; MH logHR = logQold−logQnew).
3. **Both-factors target + reconcile hook** on alignBranch/alignNode/alignSubtree (adapt `mixdom_realign_fold`:
   anc-reconcile, ℓ in place of the ordered forward, decoupled-base telescope). treeScale/branchSlide score ℓ.
4. **CLI**: `--summed-out-msa` + `--summed-out-model {fixed-pairhmm,tkf92-identity}`; mutual-exclusion already
   in validateComposition (owns both factors). Topology OFF (v1, like MixDom) — the reconcile is align-only.

## Gates (engine-logsub-parity §CO3)
- Value: `engine_summed_out_ell` == TS `ell` (both models, DNA-4/protein-8 evolved) = 0.00e+0.
- Chain: treeScale+branchSlide+alignBranch+alignNode+alignSubtree+resampleAncestral vs runMCMC
  `withAncestralSeqs`, both models, 0 sel/acc mismatch, maxHRΔ=0.00e+0, final MSA+anc bit-identical.
- IDENTITY reduction: tkf92-identity model chain ≈ base TKF92 (the Example-B make-or-break; TS has it too).

## Deferred-by-name
- Topology co-sampling (v1 realigns only, MixDom-style); Mode-2; the neural-seq2seq P_seq (the seam is the
  `seqLogLik` function pointer — only the two example models are CLI-reachable).
