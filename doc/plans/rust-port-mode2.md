# Rust-port Mode-2 (dated time-tree) — dependency-ordered implementation plan

Comprehension-workflow output (2026-09-28), the roadmap for the remaining Mode-2 port after the
FOUNDATION (coalescent + strict clock + dated node-time moves) and UCLN shipped bit-identical.

**Shipped (do NOT re-open):** the foundation (`Mode2State`, `derive_branch_lengths`, constant-Ne
coalescent + `neGibbs`, strict clock, nodeHeightSlide/timesScaling/rootHeightSlide/upDown) + **Inc 1 UCLN**
(per-branch lognormal clock, clockRateSlide/Swap, upDown κ↓=nRates), all `maxHRΔ=0.00e+0` vs runMCMC on
4/6/8-taxon × DNA/protein. Commits 33feedcc / 02035287 / 0cb8c2f0.

**The crux:** `mode2_log_prior` + the term-op pool hardcode the coalescent. **Inc 2 is a pure-refactor
seam** (a `TreePriorWire` enum discriminant + dispatched `tree_prior_log_density` + generalized term-op
scheduling; default = Coalescent ⇒ existing wires byte-identical) that MUST land before any non-coalescent
prior. Every prior is an `ownsTreePrior` term plugging into (i) the `sumPrior` density node-time/dated-topology
moves query, and (ii) the leading term-op slots in selectMove order.

## Shared primitives (introduce once, reuse)
- Tree-prior discriminant + dispatch (Inc 2) → every prior.
- Generalized Erlang Gibbs `drawErlang(k,b)` (already have `neGibbs`): Yule shape N−1 no-reciprocal; growth-exp shape N with reciprocal.
- Adapting slide family (Box-Muller `standard_normal` + logSigma-additive adaptation, fires once at iter 99 even burnIn 0) → crBD/FBD/BDSKY/BDSIR/PhyDyn/EpiInf/BDMM.
- Full coalescent interval list `{k,a,b,w}` (extend `coalescent_intervals`) → growth, PhyDyn.
- RK4 + linear interp + `subStepsFor` integer-M canary (Inc 12) → PhyDyn/EpiInf/BDMM.
- Cubic Catmull-Rom interp + log-rescale + coupled-vector RHS (Inc 15).
- `PositiveVectorSlide` sigma-mult adaptation (Inc 15) → MASCO.
- Leaf-deme plumbing (Inc 15) → MASCO.
- candidateFilter (Extension-I) seam + `graftKeepsClades` (Inc 17).
- Non-reversible `expm`/`inv` (mathjs Padé + Gauss-Jordan verbatim, Inc 19) — the one bit-match/perf tension to surface.

## Increments (each a bit-identically-gateable commit; reduction anchors land before consumers)
1. **UCLN gate** — DONE (0cb8c2f0).
2. **Tree-prior seam** (CHEAP refactor, the crux) — `TreePriorWire` enum + `tree_prior_log_density` dispatch + generalized term-op scheduling. Gate: coalescent+strict / coalescent+UCLN byte-IDENTICAL after refactor.
3. **Yule** (CHEAP) — `(N−2)logλ − λ·treeLen` (ascending-BranchKey sum) + λ Erlang-Gibbs (shape N−1, no reciprocal).
4. **Growth-coalescent exp** (CHEAP, strongest anchor: g=0 ⇒ bit-identical to shipped coalescent) — `expGrowthB`, Ne0 Erlang-Gibbs (shape N, reciprocal), additive g-slide (adapts, N=120 gate).
5. **Growth-coalescent logistic** (CHEAP) — `expm1`-stable interval integral; N0/K mult slides + g additive.
6. **crBD** (CHEAP-MED, introduces mult+logit slides + adaptation) — reparam (d,ε), `bdP0/bdLogP1`; anchor μ=0,ρ=1,survival=false ⇒ origin-Yule.
7. **FBD removal r=1** (MED) — `fbdC1C2/E/logQ`; anchor ψ=0,ρ=1 ⇒ crBD; internals ascending-age, serial tips ascending-node-id.
8. **Tip-date term + slide** (CHEAP additive) — `leafAgeLogDensity`, bounded symmetric slide (tip<parent −∞ guard).
9. **Calibration naive** (CHEAP-MED additive, no move) — `calibrationLogDensity`, mrca/isMonophyulic, logGamma.
10. **Calibration Heled-Drummond** (MED, poly DP) — `coalescentRootAgeMarginalLogDensity` + monophyletic-clade marginal; naive-when-undefined anchor.
11. **BDSKY** (MED, closed-form E-recursion) — boundary-matched E + cumLogQ; anchor L=1 ⇒ FBD; ReSlide/deltaSlide/sSlide.
12. **BDSIR** (HEAVY, first ODE — RK4 infra) — `sirSusceptibleVector` RK4 young-edge collocation; reuses `bdskyLogDensity`; anchor I0=0 ⇒ constant skyline == FBD. **subStepsFor `ceil` canary.**
13. **PhyDyn** (HEAVY, SIR-coalescent RK4) — `sirTrajectory` + hazard accumulator A; anchor R0=1 ⇒ serial coalescent, N→∞ ⇒ growth-exp.
14. **EpiInf** (HEAVY, master-eq RK4) — `integrateEpiinfEQ`; anchor L=1,ρ=0⇒BDSKY, ρ=1⇒FBD. (Density-dependent SIS/SIR particle-filter DEFERRED.)
15. **BDMM** (HEAVY, coupled E+g RK4 — hardest ODE) — cubic interp, log-rescale, forward `+Σm_ij g_j`, `PositiveVectorSlide`, leaf-deme. Anchor L=1 ⇒ const-Re, K=1 ⇒ BDSKY. **Asymmetric migration in the gate.**
16. **Dated topology `timeValidSlide`/`-MTM`** (HEAVY, reuses align engine) — BUILTIN CoreMoves; requires UCLN (clockHyper); `timeValidEdges` ascending-BranchKey; dated fwd/rev blocks (5 draws/candidate), reverse-reachability guard; fast paths disabled. Anchor K=1 MTM ≡ slide.
17. **Constraint seam** (MED) — candidateFilter applied symmetrically fwd+rev (DB by support-restriction); monophyly + calibration filter.
18. **FBD sampled-ancestors RJ toggle** (HEAVY, opt-in) — `fbdLogDensitySA` + `SampledAncestorToggleOperator` (branch-dependent draw counts); anchor r=1 ⇒ byte-identical to Inc 7.
19. **MASCO structured coalescent** (HEAVIEST, riskiest, last) — `mascotLogDensity`, per-interval `expm(Gᵀ·dt)`. **⚠ Two make-or-break: (a) non-reversible expm — verbatim mathjs Padé port (native won't bit-match — surface the perf tension); (b) `extant` Set-insertion order (IndexSet not FxHashSet).** Anchor K=1 ⇒ serial coalescent; K=2 asymmetric + K≥3 gates.

## Standing risks
`subStepsFor`/M integer-`ceil` canary (every ODE); canonical/stable-order enumeration feeding rng/f64 sums;
MASCO non-reversible expm (bit-match/perf tension → alert Ian); branch-dependent draw counts (FBD-SA toggle,
dated-topology structural rejects). Every gate targets 0 selection/accept mismatches + bit-identical final
state, each reduction anchor before its consumer.
