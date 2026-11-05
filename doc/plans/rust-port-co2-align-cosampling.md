# CO-2: engine align co-sampling for the three factor-override owners (RASER / branch-ω / MutSel)

**Status (2026-10-20):** scoped (workflow `wf_41de20ae-dfa`), not yet implemented. Part of the Full-Phase-1
closeout (task #137). The engine `EngineState::new` PANICS on align/topology weights for `--sample-raser`
(global-ν), `--branch-omega`, `--sample-mutsel`, but TS keeps those moves ON by default — a faithfulness gap
([[faithful-port-no-narrowed-scope]] "validate LIVE defaults"). Fix = reproduce TS's CURRENT behavior (NOT the
Phase-2 proposalSub unification #49 / [[align-proposal-base-vs-current-sub]]).

## TS behavior (verified in run-analysis.ts)
- `--branch-omega`: disables TOPOLOGY only (run-analysis.ts:408-421, "Alignment + branch-length moves stay");
  align ON, topology OFF.
- `--sample-raser` (global-ν): NO disable block (explicit contrast :370-371 "UNLIKE the global-ν v1"); align
  AND topology both ON.
- `--sample-mutsel`: NO disable block; the ":789 FIXED alignment" is only a `log()` string; align AND topology ON.

All three are `'substitution-felsenstein'` FACTOR-OVERRIDES: `tkf92ParamsFromState().sub` = the BASE generator
(the override does NOT fold into params.sub, UNLIKE GTR/+Γ). So in every realign/reattach move: PROPOSAL
emission + likelihood-attach SELECTION score at the BASE sub; TARGET (logLHPrime/new_ll) scores the CURRENT
override generator; `useFastLogSub` is OFF (factorOverrides.size>0 ⇒ exact full peel for the reattach weight);
the reattach weight PRIOR = full priorLogProb(H') incl. the owner's param prior.

## The GY94 reference template (already SHIPPED bit-identical, §18.1, commit 40963eb0)
Reusable machinery (engine.rs line refs as of HEAD c515e16c):
- `scorer_q`/`scorer_pi` resident = INPUT base params.sub (:20373-74; set :20943-48). `q`/`pi` resident =
  current override generator (rebuilt on an accepted param slide).
- THE PROP_Q SWITCH, :22324: `let (prop_q,prop_pi) = if gy94.is_some()||mutsel.is_some() {(scorer_q,scorer_pi)}
  else {(q,pi)};` — proposal/attach score the BASE. (MutSel already present; add raser/branch_omega.)
- WEIGHT FAST-PATH GATE, :18545 (reattach_mtm) + :18734 (batch_reattach): `use_fast_logsub = single_enough &&
  gy94.is_none() && indel_factor.is_rates() && trait_ref.is_none() && t_sub==1 && t_indel==1`. `gy94.is_none()`
  disables the carried-CLV weight shortcut ⇒ exact `log_sub_history_mix(q)` over CURRENT q. Decoupled from
  `use_edge_peel` (base gate `single_enough && !minimal_realign_envelope`, :18528-29).
- CLASS-E PRIOR: the owner's sub prior must enter the reattach K-trial `engine_prior(...)` (:18510 prior_hist,
  :18562 per-trial) so the K-trial logSumExp rounds identically to TS priorLogProb(H'). GY94 folds via its
  `gy94` Option arg. (Single/K=1 moves cancel the const exactly UNLESS --bl-prior-rate changes bl: then
  `(C+bl')-(C+bl) ≠ bl'-bl` in f64 — the R4/Class-E canary.)
- Gate: §18.1 GY94 fast-path (:7085) — moveWeights {treeScale, branchSlide, reattachMtm, alignBranch},
  priorTerms [gy94Term], reattachAttach 'likelihood' β, UNGAPPED codon fixtures (dodge the gapped-codon
  realign crash [[codon-alignment-rewind-bug]]). Asserts mt/acc mismatch 0, maxHR 0, pwMismatch 0 (final MSA).

## STATUS (2026-10-20)
- **(a) MutSel — SHIPPED** (commit 695d0edc). §A0-MutSel-c 3/3 = 0.00e+0 (reattach+alignBranch+fitnessSlide).
- **(b) branch-ω — SHIPPED** (commit 344cd767). §A0-BranchOmega-C 3/3 = 0.00e+0 (alignBranch+alignNode+
  alignSubtree ALL fire on ungapped codon + ω-slides; per-branch SubFactor::BranchOmega target). Byte-neutral
  (70 align gates stay 0.00e+0).
- **(c) RASER — SHIPPED** (commit 1766de64, align-only; topology deferred-by-name). §A0-RASER-C 4/4 =
  0.00e+0 (treeScale+branchSlide+alignBranch+alignNode+alignSubtree+nuSlide[+alphaSlide], sim DNA-4 /
  protein-8 × sampleAlpha∈{false,true}; non-vacuous: alignB 5-7 / alignN 5-8 / alignS 6-7 / nu 3-9,
  28-32 accepts, final MSA+ν(+α)+BL bit-identical). The dual-obs-table threading (scorer_table resident +
  prop_table through the 3 align fns) was correct; the ACTUAL bug was the one-line `prop_q` classification
  — RASER's resident `q` is the m·A COMPOUND (unlike GY94/MutSel), so the `else { (q,pi) }` branch peeled an
  m·A generator against the base-A `prop_table` ⇒ OOB/garbage proposal profile ⇒ multi-nat divergence; fix =
  `gy94||mutsel||raser` (RASER is a factor-override ⇒ base proposal). Gate-hole lesson: §A0-Inc3b
  (fixed-alignment) never exercises an align PROPOSAL, so scorer_q/prop_table were unvalidated there.
  **CO-2 is COMPLETE for all three owners.** Full engine-logsub-parity backstop running (batch confirm).
- DEFERRED-BY-NAME across all three: the opt-in non-MTM topology movers under --bl-prior-rate (the Class-E
  owner-const-before-bl #83 ordering — STILL OPEN; its sibling trait × bl-prior #101 was CLOSED 2026-11-01
  as T0.1 of `rust-port-ts-retirement.md`, which deliberately left this owner-vs-bl ordering alone and
  pinned the no-change with `--sample-raser/--sample-cat × --bl-prior-rate` CLI cells); Mode-2 dated-topology; RASER ×
  topology (the reattach/SPR/nni WEIGHT needs the same dual-table + use_fast_logsub/Class-E as scoped in §(c)).

## Per-owner implementation (do in this order — easiest first)

### (a) MutSel — DIRECT transfer (easiest; prop_q already done) — SHIPPED 695d0edc
Panic: :20759-20771. Already done: prop_q (:22324 has mutsel), scorer_q/pi (:20947-48), resident q_res =
`ms.build_q(fitness,kappa)` (:20886-87), rebuilt on fitnessSlide arm 63 / kappaSlide arm 64.
**Two gaps:** (1) use_fast_logsub (:18545 + :18734): add `&& mutsel.is_none()`. (2) Class-E: fold
`mutsel_scalar_prior(&ms.fitness,&ms.free_indices,ms.fitness_prior_sd,ms.kappa,ms.kappa_shape,ms.kappa_rate,
ms.sample_kappa)` (engine.rs:2015, history-independent) where `trait_prior_const` is folded (reattach
:18510/18562/18610, batch :18742/18776/18818) + realign_prior_delta (:12879-81). Under --bl-prior-rate fold
BEFORE the bl term via `full_prior_from_param(...)` (CLI order #83).
**Thread** `mutsel: Option<&MutSelModel>` into the fns that already take `trait_ref`: align_branch_move(:12884),
align_node_move(:13353), align_subtree_move(:13685), prune_graft_move(:18367), prune_graft_align_move(:19296),
nni_move_impl(:19207), slide_node_move(:19382), reattach_mtm_move(:18457), batch_reattach_move(:18670),
realign_prior_delta(:12874). step() dispatch passes `mutsel.as_ref()` at arms :22633/22656/22662/22670/22678/
22686/22693/22747/22753/22761/22771. Narrow panic to keep `!m2_dated_topo` + `sub.mix.is_trivial()` only.
No change: prop_q (done), D3 select scorer (single-class ⇒ Class-F fallback N/A).
**Gate** §A0-MutSel-c: clone §18.1 GY94 fast-path (:7085), §A0-MutSel-b wire JSON (:14723-28). base.sub =
`buildMutSelRateMatrix(Array(20).fill(0),2,φ,true)` (all-0 fitness ⇒ q≠scorer_q ⇒ base-q seam non-vacuous).
moveWeights {treeScale,branchSlide,reattachMtm,alignBranch(+alignNode+alignSubtree)}, reattachAttach
'likelihood' β=0.1, bandWidth:Infinity, subtreeExpansionProb:0.5, pendantSigma:1, maxInternalSeqLenRatio:2,
burnIn:0. PINS maxHR/maxBL/maxParam toBe(0), pwMismatch 0, non-vacuous (nReattach/nAlign>0, fitnessSlide fires).
UNGAPPED codon4/6/8. +bl-prior variant. Verify ungapped alignNode/alignSubtree don't trip the TS rewind crash
before relying on them; else alignBranch-only + defer the other two by name.

### (b) branch-ω — template + SubFactor-TARGET threading
Panic: :20716-20730 (keep ALL topology asserts OFF + sub.mix trivial; ALLOW w_align_*). TARGET gap: the align
arms hardcode `new_ll = engine_likelihood(&h', &SubFactor::Folded{q,pi,mix}, …)` (align_branch :12943,
align_node :13450, align_subtree :13771) — for branch-ω `q`=base ⇒ scores EVERY branch with the single base
generator (WRONG). `SubFactor::BranchOmega(rs)` EXISTS (:17033 → branch_omega_log_sub_h :14473), used for
cur_ll/treeScale/branchSlide. Fix: thread `branch_omega: Option<&BranchOmegaResident>` (immutable) into the 3
align arms; dispatch `new_ll = match branch_omega { Some(rs)=>engine_likelihood(&h',&SubFactor::BranchOmega(rs),
…), None=>…Folded… }`. NO born-column repair/reconcile (no per-column latent). PROPOSAL already correct
(q==scorer_q==base). Class-E owner prior `Σ_c logGamma(ω_c)` only matters under --bl-prior-rate. Topology
stays OFF (fg_set topology-keyed). Gate: ungapped codon, treeScale+branchSlide+alignBranch(+node/subtree)
+ω-class slides, N≥120 (ClassOmegaSlideOperator.adapt DOES fire, unlike GY94), branchOmegaPrior stem/clade.
Reductions: C=1 and degenerate ω_bg==ω_fg ⇒ collapses to plain-codon align chain.

### (c) RASER global-ν — template + DUAL obs-table (HARDEST) — NEXT (fully scoped 2026-10-20)

**scorer_table capture (exact):** in `EngineState::new`, the input `obs_table` param is the BASE-A table; it
is shadowed at engine.rs:20897 by the m·A CSR for raser/site_nu (`else { obs_table }` keeps base). Insert
`let scorer_table = obs_table.clone();` IMMEDIATELY BEFORE line 20897, store it as a resident field
`scorer_table: ObsTable` (struct ~20611 + the Self construction). For every non-raser owner scorer_table ==
obs_table ⇒ byte-neutral.

**prop_table routing (the crux):** add `prop_table: &ObsTable` to the move fns (align_branch/node/subtree,
reattach_mtm, prune_graft, nni_move_impl, batch_reattach, time_valid_slide, slide_node + prune_graft_align).
Inside each, route prop_table to the PROPOSAL/attach sub-calls ONLY, keep `table` for the TARGET peels:
- PROPOSAL → prop_table: split_and_align + log_split_and_align_prob; align_nodes + log_align_nodes_prob;
  align_subtree_rewind_splits; propose_attachment_point_likelihood; attach_log_hr_likelihood;
  candidate_logits_for_host; score_dated_edge_exact.
- TARGET → keep `table`: the `new_ll = engine_likelihood(..., table)` (the branch-ω match arm's Folded/BranchOmega),
  the weight `log_sub_history_mix(..., table)`, cur_ll recompute.
step() passes `scorer_table` as prop_table (= obs_table for non-raser ⇒ `&& true`/same-ptr byte-identical).
NOTE the MutSel+branch-ω edits shifted line numbers — re-grep the sub-call sites fresh.

**Remaining gaps (like MutSel):** panic narrow (allow align+topology, keep sub.mix trivial); prop_q (22324)
add `|| raser.is_some()`; use_fast_logsub (reattach 18545 + batch) add `&& raser.is_none()` (thread a raser
signal like mutsel); Class-E `raser_scalar_prior` const folded into the K-trial weight prior (mirror the
mutsel_prior_const fold — both owner consts now live in the reattach/batch prior defs).

**Gate §A0-RASER-align:** DNA(A=4)+protein(A=20) multi-residue 4/8-taxon (NOT codon), full move set
{treeScale,branchSlide,alignBranch,alignNode,alignSubtree,reattachMtm(likelihood β=0.1),nni,pruneGraft,nuSlide
(+alphaSlide)}, PINS bandWidth:Infinity/subtreeExpansionProb:0.5/pendantSigma:1/maxInternalSeqLenRatio:2, final
ν bit-identical + non-vacuous; reductions: empty raserJson ⇒ prop_table==obs_table ⇒ all existing gates
byte-identical. Risks: leaf-broadcast OOB if prop_table not routed; batch_reattach shares the seam (fix or guard).

#### (c-orig) original notes
Panic: :20745-20757. FIVE gaps: (1) panic. (2) DUAL-OBS-TABLE: TARGET peel needs the m·A compound CSR
(self.obs_table, built :20869-71) but PROPOSAL/attach need the base-A table — passing the m·A CSR to an
A-sized `light_up` (:754-767) writes OOB {k·A+x}. Add resident `scorer_table = obs_table.clone()` captured
BEFORE the :20869 m·A replacement; thread `prop_table:&ObsTable` into the proposal/attach consumers ONLY
(split_and_align + log_split_and_align_prob :11725/11743, align_nodes + log_align_nodes_prob :12934-42/13430-42,
align_subtree_rewind_splits :13766, propose_attachment_point_likelihood :18388/18496/18594, attach_log_hr
:18429/18594, candidate_logits_for_host :18714, score_dated_edge_exact :18944/19019); KEEP `table`(compound)
for the TARGET peels + weight. Non-RASER callers pass prop_table==table ⇒ byte-identical. (3) prop_q (:22324):
add `||raser.is_some()`. (4) use_fast_logsub (:18545): add `&& raser.is_none()`. (5) Class-E: thread
`raser_prior_const = raser_scalar_prior(ν,α,…)` (:1923) into each K-trial reattach weight (like trait_prior_const
:18509). batch_reattach_move (MT=116) shares the SAME seam — include it or guard w_batch_reattach==0.
Mode-2: time_valid_slide inherits prop_table; its dated weight already passes None scorer. Gate: DNA(A=4)+
protein(A=20) MULTI-RESIDUE 4/8-taxon (NOT codon), full move set {treeScale,branchSlide,alignBranch,alignNode,
alignSubtree,reattachMtm,nni,pruneGraft,nuSlide(+alphaSlide)}, reattachAttach 'likelihood' β=0.1, all PINS,
N matched to §A0-Inc3b (:5332, iter-99 nuSlide adapt), final ν bit-identical + non-vacuous. +Mode-2 dated case.

## Shared risks
codon-realign-crash ([[codon-alignment-rewind-bug]]) ⇒ MutSel/branch-ω gates MUST be ungapped codon, RASER
gate MUST be DNA/protein base not codon. Class-E ~1e-14 canary ⇒ chase to 0.00e+0, never a "floor"
([[machine-precision-residual-is-a-canary]]). Byte-neutrality: Option=None ⇒ `&& true`/`+0.0` IEEE no-ops
preserve all 185+ existing 0.00e+0 gates; run the full single-file backstop per batch, never concurrent with
jest ([[batch-engine-logsub-backstop]]). Keep `sub.mix.is_trivial()` (owner owns the factor; +Γ double-counts).
PIN bandWidth:Infinity + subtreeExpansionProb ([[engine-parity-required-config-fields]]).
