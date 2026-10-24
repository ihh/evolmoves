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
- RK4 + young-edge two-product collocation + `M=max(200,subSteps??20L)` integer-M (NO `ceil`) (Inc 12 DONE) → PhyDyn/EpiInf/BDMM.
- Cubic Catmull-Rom interp + log-rescale + coupled-vector RHS (Inc 15).
- `PositiveVectorSlide` sigma-mult adaptation (Inc 15) → MASCO.
- Leaf-deme plumbing (Inc 15) → MASCO.
- candidateFilter (Extension-I) seam + `graftKeepsClades` (Inc 17).
- Non-reversible `expm`/`inv` (Inc 19) — RESOLVED via a SHARED scaling-&-squaring Padé-13 authored once and transcribed into both tiers (`ts/timetree/expm.ts` ⇄ `rust/src/numerics/matexp_pade.rs`), bit-identical by construction. Ian's decision: re-baseline TS off mathjs to the shared algorithm (TS-follows-Rust). No perf regression surfaced (the reference/test path only; production runs natively).

## Increments (each a bit-identically-gateable commit; reduction anchors land before consumers)
1. **UCLN gate** — DONE (0cb8c2f0).
2. **Tree-prior seam** (CHEAP refactor, the crux) — DONE (19cd792a). `TreePriorKind` discriminant + `tree_prior_log_density` / `tree_prior_op_weight` / `push_tree_prior_ops` dispatch (Coalescent arm = pre-seam body verbatim; `#[serde(default)]` ⇒ Coalescent). Full parity 212/212 byte-identical.
3. **Yule** (CHEAP) — DONE. `TreePriorKind::Yule` + flat `yule_*` wire/state; `yule_tree_stats` (ascending-BranchKey treeLen) / `yule_log_density` `(N−2)lnλ−λL` / `yule_lambda_log_prior` / `root_age_log_prior` (all `.dln()`); `tree_prior_log_density` branches sampled (density+λ-prior+rootAge-prior) vs fixed-λ (density+rootAge-prior, no λ-prior — mirrors `constantCoalescentTermFixedNe`); run_move arm 25 `yule.lambdaGibbs` (Erlang shape max(1,N−1), rate treeLen+λrate, NO reciprocal); `MoveChainOut.final_tree_prior_params` (Coalescent=[Ne], Yule=[λ]). Gate: dated Yule×strict over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, final λ bit-identical (code 25 fires 5–7×/chain).
4. **Growth-coalescent exp** — DONE. Extended `coalescent_intervals`→`coalescent_interval_list` (N, internal-ages-asc, `CoalIv{k,a,b,w}`; `coalescent_intervals` delegates + sums S bit-identically ⇒ coalescent gates unchanged). `exp_growth_b` (small-g→w, so B(0)=S over the SAME intervals ⇒ g→0 structurally bit-identical), `growth_coalescent_exp_log_density`, `growth_rate_log_prior`. `TreePriorKind::GrowthExp` + flat `growth_*` fields (growth_rate/sd/slide_sigma SHARED with logistic). Density branches sampled (density+neHyper+gPrior) vs fixed (density only). run_move arm 27 growth.Ne0Gibbs (Erlang shape N, WITH reciprocal, conditions on B(g)) + arm 28 growth.growthRateSlide (MH, ADDITIVE symmetric g'=g+exp(ln σ)·sample_normal; σ FIXED — the slide's adapt guards isBurnIn ⇒ never fires at burnIn=0, UNLIKE the indel slide). `final_tree_prior_params`=[Ne0,g]. **Gate at N=120 (crosses iter 99)**: dated growth-exp×strict over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, final Ne0/g bit-identical (g moved off 0 both signs; the N>99 crossing confirms NO spurious adaptation — timeTree moves are adapts:false, g-slide guard-returns). G0=0 start exercises the small-g B(0)=S branch.
5. **Growth-coalescent logistic** — DONE. `logistic_interval_integral` (expm1-stable, |g|<1e-8→(b−a)/N0; Util.expm1→det_exp_m1→libm::expm1 == engine dexp_m1 ⇒ bit-safe) + `growth_coalescent_logistic_log_density` (Ne(age)=K/(1+q·e^{−g·age}), q=(K−N0)/N0). `TreePriorKind::GrowthLogistic` + growth_n0/k fields (reuse growth_rate/sd/slide_sigma/w_growth_rate_slide). run_move arms 29 N0Slide + 30 KSlide (MULTIPLICATIVE, Jacobian op_log_hr=ln(x')−ln(x)) + reused g-slide arm 28. `final_tree_prior_params`=[N0,K,g]. Gate at N=120: dated growth-logistic×strict over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, final N0/K/g bit-identical (chain explored K<N0 ⇒ q<0 branch).
6. **crBD** — DONE. `bd_denominator/bd_p0/bd_log_p1/birth_death_log_density` (`\eqref{eq:bddensity}`) + `lambda_mu_from_diversification_turnover`. `TreePriorKind::BirthDeath` + bd_* fields (reparam d=λ−μ, ε=μ/λ; ρ, conditionOnSurvival, priors). Density branches sampled (guards d>0/0≤ε<1 −∞, then density + d~Exp + [ε~Uniform ⇒ +0 omitted] + rootAgePrior) vs fixed (density+rootAgePrior). run_move arm 31 bd.diversificationSlide (MULTIPLICATIVE, Jacobian) + arm 32 bd.turnoverSlide (LOGIT, ε∉(0,1) → logHR=−∞ WITHOUT a stdNormal draw ⇒ accept-draw rejects; σ FIXED both — adapt guards isBurnIn). Reuses coalescent_interval_list (N + internal-ages-asc + rootAge) + root_age_log_prior. `final_tree_prior_params`=[d,ε]. Gate at N=120: dated crBD×strict over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, final d/ε bit-identical (d-slide 17×, ε-slide 25×; d/ε explored off init). NOTE: no adaptation machinery needed — the crBD slides (like growth/Yule) guard isBurnIn ⇒ never adapt at burnIn=0.
7. **FBD removal r=1** — DONE. `fbd_c1_c2/fbd_e/fbd_log_q/fbd_log_density` (`\eqref{eq:fbddensity}`) + `fbd_tree_stats` (tips split extant≤tol / serial>tol). `TreePriorKind::Fbd` + fbd_serial_rate/sample_fbd/fbd_serial_rate_prior_rate/fbd_condition_on_sampling; REUSES bd_diversification/bd_turnover (d,ε) + bd_slide_sigma + bd_diversification_prior_rate (dRate) + bd_rho (ρ) + bd_root_age_prior_rate + the crBD d/ε slide arms 31/32. run_move arm 33 fbd.serialRateSlide (mult ψ). **CANARY-FIX: `fbd_tree_stats` iterates ASCENDING node-id** (get_tree_nodes = hash order; TS GetTreeNodes sorts) because serial_tip_ages is summed UNSORTED (node-id order) in fbd_log_density — a hash-order iteration would diverge the Σ log q(y) by f64 association. internals age-sorted (order-independent). Gate at N=120 with SERIAL tips (odd-idx leaves distinct ages<GAP, even extant): dated FBD×strict over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, final d/ε/ψ bit-identical (slides 13/14/16×; d/ε/ψ explored). Anchor ψ=0,ρ=1 ⇒ crBD (structural, shared reparam). SA (r<1) DEFERRED to Inc 18.
8. **Tip-date term + slide** — DONE. An ADDITIVE term composing with ANY tree prior (empty specs ⇒ inert, byte-identical). LeafAgeFamily (uniform/normal) + TipDateSpec (flat wire TipDateSpecWire); `leaf_age_log_density` (ln2π = (2π).dln() = libm::log, matches TS module const) + `leaf_age_family_scale`. mode2_log_prior += Σ leaf-age prior (spec order, −∞ on first out-of-support; empty ⇒ early return = old behavior). run_move arm 34 tipDateSlide (pick leaf 1 draw + t'=t+Uniform(−W,W) 1 draw, symmetric op_log_hr=0; tNew<tParent guard → self-reject WITHOUT state change but draws consumed; valid ⇒ re-derive BL + accept 0+(newLL−curLL)+(newPrior−curPrior) — the leaf move changes the pendant length ΔLL≠0 AND shifts the coalescent serial timeline + leaf-age prior). Op position: LAST in the Mode-2 pool (production run-analysis pushes tipDatePrior AFTER the moves terms). Gate: coalescent(sample_ne)×strict + tip-date on serial leaves (uniform priors) over 4/6/8×DNA/protein vs runMCMC N=120, maxHRΔ=0.00e+0, final node ages (incl. moved leaf ages) bit-identical, tipDateSlide fires 16-17× + leaf ages actually moved. Verified via final_node_times (already reports leaf ages).
9. **Calibration naive** — DONE. Scoring-only ADDITIVE term (NO move — node-height moves sample the MRCA age). CalibrationFamily (lognormal/exp/gamma/uniform/normal) + `calibration_log_density` (reuses `gamma::log_gamma`, bit-identical Lanczos; ln2π=(2π).dln()); `mrca_of` (climb via Directed.parent until subtree ⊇ taxa; start-independent) + `is_monophyletic_clade` (MRCA leaf-set == taxa) + subtree helpers. mode2_log_prior tail restructured to add BOTH additive terms (tipDate then calibration, run-analysis push order) — each empty ⇒ skipped ⇒ byte-identical; each calibration is a SEPARATE priorTerm addend (−∞ if non-monophyletic, else score t_MRCA under offset+family). directed_topology built once per call (only when calibrations present). Gate at N=120: coalescent(sample_ne)×strict + a GAMMA root calibration (all leaves ⇒ MRCA=root) over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, root age moved (calibration exercised via timesScaling/upDown/rootHeightSlide). Heled-Drummond correction (Inc 10).
10. **Calibration Heled-Drummond** — DONE. `coalescent_internal_age_marginal_log_density` (TMRCA hypoexponential, distinct-rate partial-fraction; root delegates to it) + `coalescent_monophyletic_clade_age_marginal_log_density` (the (a,b) DP, \eqref{eq:coalmonoclademarginal}). **★ CANARY: the DP coeffs alternate sign ⇒ the summation order is bit-identity-critical — use an insertion-ordered `Vec<(i64,f64)>` (`hd_coeff_add`) to replicate JS Map.set exactly, NOT HashMap/BTreeMap.** IN-IN phase before OUT-OUT; per-key += in encounter order; memo=FxHashMap keyed (a,b) (lookup only). CalibrationSpec gains hd_correction + **is_root (stored EXPLICITLY — root partial-fraction vs DP agree only to d=9, not bit-for-bit)**. mode2_log_prior calibration block: hd_correction && calLog finite ⇒ subtract the marginal (is_root ? root : clade DP), −∞ if marg non-finite; Ne = m2.ne (FIXED — HD only valid under constantCoalescentTermFixedNe, no neGibbs). det-math (.dln()/.dexp(), no expm1/pow). **Cargo pins** (analytic closed forms): root N=2/3/4, DP n=3/m=2⇒Exp(3/Ne), n=4/m=2, n=4/m=3, m=n⇒root(d=9), root≡internal at cladeSize=N. **Chain gate** at N=120: fixed-Ne coalescent×strict + a ROOT gamma calibration + a CHERRY-clade lognormal calibration (both HD-corrected, in ONE chain — exercises both marginals + the multi-term sum) over 4/6/8×DNA/protein vs runMCMC, maxHRΔ=0.00e+0, ages moved. Comprehension workflow wm9ukankc extracted the spec.
11. **BDSKY** — DONE. `build_bdsky_cache` (per-interval c1/c2 by CONTINUITY of E across boundaries — NOT the FBD closed form — + cumLogQ young→old; c1 = PLAIN sqrt) + `bdsky_e_from_cache`/`bdsky_log_q_from_cache` (NaN on D≤0 → density maps −∞) + `bdsky_interval_of` (low-closed, boundary→upper) + `equidistant_change_times` ((j·rootAge)/L) + `lambda_mu_psi_from_re_delta_s` + `bdsky_tree_stats` (ρ>0 extant guard, ascending-node-id) + `bdsky_log_normal_log_pdf` (R_e prior, DISTINCT association from clocks) + `bdsky_log_density` (VERBATIM interleaved [+lnλ then +logQ]/[+lnψ then −logQ], ρ≥0 DEFAULT 0 — a SEPARATE port from fbd_log_density). `TreePriorKind::Bdsky` + bdsky_re(len-L)/δ/s/ρ/changeTimes/priors/σ/weights. run_move arms 35 ReSlide (per-interval; **interval-pick draw FIRST then sample_normal** — rng order [pick,u1,u2,accept]) + 36 deltaSlide (mult) + 37 sSlide (logit, boundary self-reject). All σ FIXED (adapt guards isBurnIn). **Cargo pins**: L=1⇒FBD (10-dp, NOT bit — interleaved-vs-product association), interval_of low-closed, reparam round-trip, guards→−∞. **Chain gate** at N=120: dated BDSKY×strict, L=3, mixed serial+extant (ρ=0.5), equidistant change-times on the LIVE root age, over 4/6/8×DNA/protein vs runMCMC — maxHRΔ=0.00e+0, final Re[]/δ/s + ages/rates/branch-lengths bit-identical, R_e slide moved. Comprehension workflow w11v3g6ro.
12. **BDSIR** (HEAVY, first ODE — RK4 infra) — DONE. `sir_susceptible_vector` (RK4 forward from ORIGIN=root age, I0=1, `M=max(200,subSteps.unwrap_or(20·L))` — a PLAIN max, NO `Math.ceil`; young-edge TWO-PRODUCT interp `S_lo·(1−f)+S_hi·f`; `Si>1e-12·N` blowup floor → None → density −∞) + `bdsir_rates` (λ=β·S/N with β=R0·δ, μ=δ(1−s), ψ=s·δ — PER-INTERVAL from the young-edge S) + `bdsir_log_density` (reuses `bdsky_log_density` with the SIR-pinned per-interval rate vectors; N>#tips guard SAMPLED-only). `TreePriorKind::Bdsir` + bdsir_r0/δ/s/N/intervals/ρ/condition/substeps(i64,`#[serde(default=-1)]`)/priors/σ/weights + `sample_bdsir_n`. run_move arms 38 R0Slide (mult) + 39 deltaSlide (mult) + 40 sSlide (logit, boundary self-reject no `sample_normal`) + 41 NSlide (mult, sampled-N only). Origin = root age (NOT sampled — that's PhyDyn); all σ FIXED (adapt guards isBurnIn). **Cargo pins** (`bdsir_sir_rk4_reductions`): I0=0⇒const-S⇒λ≡β⇒==bdsky (5e-9, tolerance not bit — β·N/N round-trip); independent from-scratch 40000-step RK4 collocation vs `sir_susceptible_vector` per-interval <1e-5/N; RK4 self-convergence (1000 vs 4000 steps) <1e-6/N; λ-monotonicity (one-way S-depletion) + R_e≤R0 cap + λ_i/δ==R0·S_i/N. **Chain gate** at N=120: dated BDSIR×strict, L=5, mixed serial+extant (ρ=0.5), fixed-N=1000, over 4/6/8×DNA/protein vs runMCMC — maxHRΔ=0.00e+0, final R0/δ/s + ages/rates/branch-lengths bit-identical, R0 slide moved (arms 38/39/40 fired). Comprehension workflow w6djzi365.
    **Adversarial review (w7vmg4qjt) — 7 CONFIRMED test-gaps, 0 bit-divergences; resolved:** (1) tightened the
    chain assertion `maxHR toBeLessThan(1e-9)` → **`toBe(0)`** (the SIR path IS bit-identical ⇒ a future ~1e-14
    RK4/interp regression must now fail); (2-4,6) added a **sampled-N + subSteps=800** gate VARIANT (sampleN:true,
    w_bdsir_n_slide:1, a genuine non-200 M=800 RK4 grid, nPriorLogMean OMITTED ⇒ TS derives log(N)) — arm-41
    NSlide fires, the 4th sampled param (N) + N-density branch bit-identical (maxHRΔ=0.00e+0, code41 present, N
    moved 1000→880.77); (5) cargo C6 pin — a burnt-out SIR (R0=40) trips the readout floor → `sir_susceptible_vector`
    None → `bdsir_log_density` −∞. **The exact-0 tightening + the combined variant CAUGHT A REAL GATE BUG**: the
    wire passed `bdsir_substeps:800` but the TS `bdsirTerm` opts omitted `subSteps` ⇒ TS ran M=200 vs engine M=800
    (a ~1e-11 logHR divergence the old `<1e-9` threshold would have silently passed) — fixed by threading `subSteps`
    into the term opts. **DEFERRED-BY-NAME** (no active divergence, coverage holes only): finding 5 chain-parity WITH
    a −∞ reject mid-chain (delicate fixture); finding 7 the N>#tips guard firing (needs N driven near #tips, risks
    init −∞; the Rust n_tips derivation already matches TS bit-for-bit per the reviewer).
13. **PhyDyn** (HEAVY, SIR-coalescent RK4) — DONE. The Volz SIR COALESCENT: δ≡γ PURE RECOVERY (no ψ, no
    sampling s), origin a SAMPLED scalar strictly ABOVE the root, Ne(age)=N·I/(2β·S). `sir_phydyn_trajectory`
    (RK4 for S, I AND the route-A hazard accumulator A=∫2βS/(N·I) — the d_a stage-closure with the load-bearing
    NaN when I≤EPS·N; `M=max(2,floor(subSteps))`, DIFFERENT from BDSIR's max(200,·)) + `interp_grid` (shared
    two-product helper) + `phydyn_substeps_for` (`max(400,ceil(200·max(1,|g|·origin)))`, keyed on the trajectory
    not intervals; `-1` sentinel ⇒ auto) + `phydyn_log_density` (interval loop = route-A accumulator diffs FIRST,
    coalescence loop = −Σ ln Ne SECOND; ONLY transcendental = ln(Ne)). `TreePriorKind::Phydyn` + wire/state/parse
    (phydyn_r0/γ/origin/N/substeps/priors/σ/weights + sample_phydyn/_n; origin prior = Exp ON ORIGIN via
    `root_age_log_prior`; sum order density+R0+γ+origin+N). run_move arms 42 R0Slide / 43 gammaSlide /
    44 originSlide (the origin>rootAge constraint enters ONLY via new_prior=−∞) / 45 NSlide, all mult-log, σ FIXED.
    **Cargo pins** (`phydyn_sir_coalescent_reductions`): frozen-S analytic I(t)=I0·e^{gt} + A(t) (rel<1e-4); RK4
    self-convergence 2000-vs-8000 (<1e-6/N); R1 frozen-S(N→∞)⇒growth-exp coalescent, Ne0=I0·e^{g·origin}/(2β)
    computed at t_fwd=origin (anchoring landmine); R2 R0=1⇒const-Ne (g=0 growth); substeps_for floor/scale;
    burnout⇒None⇒−∞. **Chain gate** at N=120: dated PhyDyn×strict, contemporaneous coalescent, over 4/6/8×DNA/
    protein vs runMCMC in TWO variants — (a) fixed-N + AUTO substeps (the CLI default, M varies with origin as
    the origin slide moves it), (b) sampled-N + explicit subSteps=1500 — **maxHRΔ=0.00e+0 first run**, final
    R0/γ/origin(/N) + ages/rates/branch-lengths bit-identical, R0/origin slides moved (arms 42/44 + 45 fired).
    origin pre-seeded valid-by-construction (rootAge·1.5+2); subSteps threaded to BOTH wire+term (the BDSIR
    lesson). Comprehension workflow w7wvdhzx1.
    **Adversarial review (wuwr79ew9) — 1 CONFIRMED test-gap, 0 bit-divergences; resolved:** the
    `sample_phydyn=false` dispatch else-branch (the phydynTermFixed-equivalent: density + origin-Exp, no
    R0/γ/N priors) was never bit-checked vs TS — added a **fixed-term (unsampled)** gate variant
    (`phydynTermFixed`, node/clock moves only, no PhyDyn slides) that recomputes the fixed-branch density in
    every node/clock move's logHR: maxHRΔ=0.00e+0 across 4/6/8×DNA/protein. **Proactively closed the SYMMETRIC
    BDSIR hole** (the `sample_bdsir=false` bdsirTermFixed else-branch, unflagged but identical) with the same
    fixed-term variant (also 0.00e+0). Both are non-production branches (--phydyn/--bdsir always yield the
    sampled term) but real untested-vs-TS ported code under faithful-port.
14. **EpiInf** (HEAVY, master-eq RK4) — DONE. The exact stochastic-epidemic tree density (Vaughan et al. 2019);
    v1 = the analytically tractable LINEAR birth-death-sampling limit = the serially-sampled BD density, assembled
    from a NUMERICAL RK4 integration of the master-equation ODEs (E, logQ) instead of the FBD closed form.
    `integrate_epiinf_eq` (RK4 SEGMENT-BY-SEGMENT between the sorted required ages, `sub`=100 PER SEGMENT default;
    dE/dτ=μ−(λ+μ+ψ)E+λE², d(logQ)/dτ=2λE−(λ+μ+ψ); E(0)=1−ρ, logQ(0)=0; E∈[−ε,1+ε] + finiteness guards;
    pure f64, NO det-math) + `epiinf_log_density` (the AGE-0-serial-tip LANDMINE: only ages>0 enter the required set,
    rootAge always, logQ(0)=0 ⇒ age-0 serial tip contributes 0; assembly = grouped prefactors [n_extant·lnρ +
    (N−1)·lnλ + n_serial·lnψ] + Σ logQ(internal) + logQ(root) − Σ logQ(serial) + [conditionOnSampling: −ln(1−E(root))];
    4 .dln() sites; reuses `lambda_mu_psi_from_re_delta_s`/`bdsky_tree_stats`/`bdsky_log_normal_log_pdf`/`root_age_log_prior`).
    `TreePriorKind::Epiinf` + wire/state/parse (scalar epiinf_re/δ/s, ρ default 0, substeps −1⇒100). run_move arms
    46 ReSlide (mult) / 47 deltaSlide (mult) / 48 sSlide (logit, boundary self-reject, no sample_normal). σ FIXED.
    **Cargo pins** (`epiinf_master_eq_reductions`): R1 L=1,ρ=0⇒bdsky (1e-6); R2 ρ=1⇒fbd (1e-6); RK4 order-4
    convergence; the age-0-landmine (finite); non-ascending⇒None; out-of-support⇒−∞. **Chain gate** at N=120:
    dated EpiInf×strict, mixed serial tips ρ=0 (some at age 0 ⇒ landmine), over 4/6/8×DNA/protein vs runMCMC in
    TWO variants (sampled + fixed-term unsampled) — **maxHRΔ=0.00e+0 first run**, final R_e/δ/s + ages/rates/
    branch-lengths bit-identical, ReSlide moved (arm 46 fired). Comprehension workflow wajys6lwz. (Density-dependent
    SIS/SIR particle-filter DEFERRED — a pseudo-marginal construction, out of v1 scope, matching TS.)
    **Adversarial review (w8a022r7m) — 3 CONFIRMED test-gaps, 0 bit-divergences; resolved:** the ρ∈(0,1)
    extant-tip regime (the EpiInf-specific `n_extant·ln(ρ)` prefactor + E(0)=1−ρ trajectory + survival
    conditioning `1−E(root)`) AND a non-default subSteps were never bit-checked vs TS (the gate pinned ρ=0,
    subSteps=−1). Added a **ρ=0.4 extant + subSteps=50** gate variant (mixed extant [age 0] + serial tips ⇒
    n_extant>0) — maxHRΔ=0.00e+0 across 4/6/8×DNA/protein, δ moved. **DEFERRED-BY-NAME:** the sSlide
    boundary-reject branch (s∉(0,1) ⇒ −∞ consuming no sample_normal) — the reviewer confirmed it is provably
    never reached by the logit-slide dynamics (s stays ∈(0,1)) AND the rng streams cannot diverge in the
    symmetric code; a dedicated artificial-boundary-state test is low-value (the same pattern is untested in
    the BDSIR/BDSKY sSlide arms too).
15. **BDMM** (HEAVY, coupled E+g RK4 — the hardest ODE) — DONE. Multi-type / structured
    birth-death-migration: per-type R_e skyline + shared δ/s + FORWARD migration (+ optional sampled
    origin-freq π). `bdmm_migration_generator` (K×K forward G, row-major skip-diag) + `bdmm_esystem_skyline`
    (coupled K-vector E RK4, per-step interval at STEP-START, strict E∈[0,1] reject) + `bdmm_e_at`
    (Catmull-Rom cubic E-interp, `t*t`/`t*t*t` products) + `bdmm_g_rhs`/`bdmm_flow_branch`/`bdmm_flow_branch_sky`
    (per-lineage g-propagator RK4, k2/k3 read E at the midpoint, k4 at the end; the FORWARD g cross-term
    `+Σ_{j≠i} G[i][j]g_j`, NO transpose) + `bdmm_rescale` (per-flow/merge log-rescale, the one det-math in
    the flow) + `bdmm_log_density_skyline` (young→old event walk: leaf = one-hot ψ; coalescence = flow both
    children up + λ-merge, rescale each; root logSumExp_i(ln π_i + ln g_root,i) + logD; − survival
    conditioning). `TreePriorKind::Bdmm` + wire/state/parse (per-type Re L·K interval-major, shared/skyline
    δ/s/mig, origin-freq, + the NEW `bdmm_leaf_types: Vec<(Node,i64)>`→FxHashMap leaf-deme wire, resolved
    TS-side via `leafDemes`; K explicit). run_move arms 49 ReSlide (always-pick) / 50 deltaSlide / 51 sSlide
    (len==1?0:pick; logit) / 52 migSlide (PositiveVectorSlide, σ NOT log-round-tripped, **the ONLY adapting
    slide** — `bdmm_mig_win` accumulated in `step()`, σ adapted at iter 99 `clamp(σ·exp(rate−0.44),1e-3,10)`,
    max 10 not the indel's 5) / 53 originFreqSlide (Dirichlet-RW, reuses `block_gibbs::sample_dirichlet`).
    **Cargo pins** (`bdmm_multitype_reductions`): R1 K=1⇒bdsky (converges as M grows); R4 ASYMMETRIC-migration
    sensitivity (density(m01,m10)≠transpose ⇒ FORWARD/no-transpose, which K=1 is blind to); R3 skyline-mig =
    L copies of one G byte-identical to shared. **Chain gate** at N=120 (>99 ⇒ the mig-slide iter-99
    adaptation fires + is validated): dated BDMM×strict, K=2 ASYMMETRIC migration (m01=0.3≠m10=0.1), per-leaf
    demes split A/B (phylogeography.deme → leafDemes → bdmm_leaf_types), over 4/6/8×DNA/protein vs runMCMC in
    TWO variants (base shared-rates + skyline-mig+origin-freq L=2) — **maxHRΔ=0.00e+0 FIRST RUN**, final
    Re[]/δ/s/mig(/π) + ages/rates/branch-lengths BIT-IDENTICAL, ReSlide/migSlide (+originFreqSlide) moved.
    Comprehension workflow wjjx3voq7. (Prevalence-trajectory readout + clamp-type marginalisation are OFF the
    accept path — omitted, matching TS.)
    **Adversarial review (wdtw8qgyx) — 8 CONFIRMED test-gaps, 0 bit-divergences; resolved:** the gate
    generalised over K + skyline flags to close the coverage holes — a **skyline-all K=2 (L=2, α=2)** variant
    (δ/s length-L per-interval ⇒ exercises delta_of/s_of indexing + arms 50/51 else-pick; non-uniform
    origin-freq α=2 ⇒ the Dirichlet π-prior term is non-constant) + a **K=3 asymmetric-migration** variant
    (K(K−1)=6 row-major skip-diag packing + the multi-term Σ_{j≠i} migration accumulation, which K=2 can't
    probe) — all maxHRΔ=0.00e+0 across 4/6/8×DNA/protein. Plus a cargo `#[should_panic]` pin for the
    leaf-deme missing-type PANIC (matches the TS throw). **DEFERRED-BY-NAME:** the mig-slide σ-clamp bounds
    [1e-3,10] are never reached in the gate (would need a pathological accept rate) — but the adaptation
    FORMULA + iter-99 timing are validated bit-for-bit by the post-99 migSlide logHRs at N=120 (maxHRΔ=0.00e+0
    requires the adapted σ to match TS).
16. **Dated topology `timeValidSlide`/`-MTM`** (HEAVY, reuses align engine) — **DONE (d5579670, maxHRΔ=0.00e+0
    ×12 gates).** The DATED branch of `reattach_mtm_move`: timeValidSlide = `{realign,K:1,attach:'uniform',
    dated:{reach:∞}}`; timeValidSlideMtm = K=pendantTries, reach=slideReach. SHIPPED: `dated_wrapper` (5
    draws/trial: t_m + Box-Muller ρ_mn+ρ_mx, log_q/log_q_tilde windows), `score_dated_edge_exact`
    (β·scoreCarriedEdgeSub — the EXACT carried logSub, NOT the up-down peel reattach_mtm uses), the `mode2`
    param on the SHARED `split_and_align`/`prune_graft_align_forward` (None ⇒ Mode-1 byte-identical),
    `time_valid_slide_move` (fwd/rev time-valid sets + reverse-reachability guard [ik_key∈rev_set] + select-
    taken-even-at-K=1 + logAttach count-ratio-or-selection), two BUILTIN step arms (MT 54 mtm / 55 slide,
    selectMove order after reattachMtm), wire/state (w_time_valid_slide/_mtm, slide_reach, pendant_tries),
    guarded on `m2.ucln`. **★ TWO bit-critical bugs found + fixed** (both = the "protein-6 exact / DNA-4+
    protein-8 diverge" split): (1) **t_mn FP round-trip** — split_and_align did `t_ln=l_lm+l_mn` then
    `t_mn=t_ln−l_lm` ≠ l_mn (~1 ULP); TS SampleMidpoint uses the override DIRECTLY. A ULP in t_mn flips a
    triad-traceback → rng desync → nat divergence. FIX: `sample_midpoint_core(t_mn_override)`, pass l_mn direct.
    (2) **phi_ln orientation on an empty-ANCESTOR target edge** — `sample_paths` stores (l,n) anc→desc per the
    PRUNE root i, but `time_valid_edges` orients (l,n) per the DATED root; when they disagree (grafting onto a
    root-adjacent edge whose parent l is the empty degree-2 root, n=i), phi_ln is TRANSPOSED vs what
    split_and_align wants (l→n). TS `BranchPaths.get(l,n)` returns l→n regardless (stores canonical). Engine
    built 6 matches vs an empty node ⇒ logLHPrime=−3.89e9. FIX: reorient phi_ln to l→n (transpose iff
    `anc(l,n rooted at i)≠l`); NO-OP for reattach_mtm (l=anc always) ⇒ Mode-1 byte-identical. **Gate (§29
    timeValidSlide/-Mtm):** dated slide over the proven UCLN node-time/rate/Ne moves vs runMCMC — 4 variants
    (MTM K=2/3, single-try K=1, uniform + likelihood β=1, reach ∞/finite=2) × DNA-4(degree-2 empty-root)/
    protein-6/protein-8 = 12 tests, N=120, all 0.00e+0, non-vacuous (tvSel 21-24, tvAcc 4-13, topology accepted).
    **LESSON:** the dated move grafts onto edges (root-adjacent, empty-ancestor, n=i) reattach_mtm's gates never
    exercise → shared split_and_align latent bugs surface only here; validate the dated matrix.
17. **Constraint seam** (MED) — **DONE (79b4e3b8, maxHRΔ=0.00e+0 ×3 fixtures).** The pluggable
    attachment-candidate policy (Extension I) for the dated move: a monophyly constraint's candidateFilter
    (`graft_keeps_clades`, port of ts/timetree/monophyly.ts) applied SYMMETRICALLY to the fwd (tprime) AND
    rev (t_dprime) time-valid candidate sets — DB by support-restriction — + the term's logProb INDICATOR
    (−∞ if a clade non-monophyletic under the dated root) folded into `mode2_log_prior`.  Ported
    `pruned_leaf_set` + `graft_keeps_clades` (collapsed candidate tree: split (l,n) with a fresh super-node
    j=maxId+1, x a degree-1 super-leaf; per-clade collapse C's x_leaves-members to x; is_monophyletic_clade
    on the reconstituted clade).  x_leaves computed once + reused for the reverse set.  Wire/state
    `monophyly_clades: Vec<Vec<Node>>` (resolved leaf node-id sets), `#[serde(default)]` ⇒ empty inert ⇒
    byte-identical (existing dated gates 300/300 green).  Gate (§29 monophyly): dated timeValidSlideMtm K=2
    + a cherry constraint vs runMCMC over DNA-4/protein-6/8 — 0.00e+0, constraint HELD, NON-VACUOUS
    (constrained ≠ unconstrained; the UNCONSTRAINED chain BREAKS the cherry).  Calibration filter is the
    SAME seam (calibration binds monophyly) — covered by the monophyly candidateFilter.
18. **FBD sampled-ancestors RJ toggle** (HEAVY, opt-in) — **DONE (1b8976ad, maxHRΔ=0.00e+0).**
    Gavryushkina r<1: a serial sample is removed with prob r, else continues as a degree-2 sampled
    ancestor (observed-internal).  `fbd_log_density_sa` (serial-tip weight ψ(r+(1−r)E), SA weight ψ(1−r),
    NO n_serial·ln ψ prefactor, per-SA loop add) + `fbd_tree_stats_sa` (SA-membership-first, ascending
    node-id) + `fbd_sa_toggle_move` (MT=56 reversible-jump leaf↔SA: pick fossil → leaf→SA [delete parent p,
    0 further draws, op_log_hr=−ln(tg−tf)] / sa→leaf [reinsert p at t_p~U(tf,tg), op_log_hr=+ln(tg−tf)] +
    alignment surgery [compose-through-p / reinsert-p-as-copy] + clock@1.0 + re-derived BL + FULL-likelihood
    accept).  **DISPATCH: r≥1 routes through the Inc-7 fbd_log_density (byte-identical anchor — the SA form
    differs ~1e-14 by ψ association).**  Landmine #7 (degree-2 OBSERVED-INTERNAL likelihood) DE-RISKED:
    engine_log_sub == TS computeLogSub Δ=0.00e+0 (`_diag_fbd_sa_engine_peel`).  **TS-reference fix**: the
    SampledAncestorToggle declared `constraints.preserves: []` but re-derives BL ⇒ runMCMC's Mode-2
    validateTermOpModeCompatibility REJECTED it (only the DB harness had exercised it) — fixed to
    `['derivedBranchLengths']`.  Gate (§29 FBD-SA): matrix (4/6/8×DNA/protein, r=0.5, toggle PROPOSED 75×
    bit-identically; leaf→SA accept likelihood-blocked by arbitrary residues ⇒ saAcc=0 there) + an SA-SEEDED
    fixture (starts with an SA ⇒ sa→leaf accepts 20×, final SA-set bit-identical) — the accept +
    continue-from-SA + resident-SA density/likelihood path.  wire: fbd_removal_prob (serde default 1.0),
    w_fbd_sa_toggle, sampled_ancestors set; MoveChainOut.final_sampled_ancestors.  DEFERRED-BY-NAME: a
    self-contained RJ alignment integral for the toggle (multi-residue full DB); a generative SA SBC.
19. **MASCO structured coalescent** — DONE (2026-09-28). `masco_log_density` (port of `mascotLogDensity`): per-lineage deme-prob `p` propagated through `exp(Gᵀ·dt)`; ln(λ) at coalescence is the ONLY det-math transcendental (the expm interior is pure +,−,*,/). `TreePriorKind::Masco` + the four dispatch arms + run_move arms **57 (mascot.NeSlide) / 58 (mascot.migSlide)** (`PositiveVectorSlide`, σ DIRECT, BOTH adapt at iter 99 clamp[1e-3,**10**]) + wire/state `mascot_*` + from-wire leaf-deme i64→usize. **⚠ RESOLVED — the non-reversible-expm bit-match/perf tension: per Ian's decision "re-baseline TS to the analogous rust version of expm", authored ONE shared scaling-&-squaring Padé-13 (Higham 2005) — `ts/timetree/expm.ts` (expmPade13) ⇄ `rust/src/numerics/matexp_pade.rs` (expm_pade13), same f64 op order ⇒ bit-identical by construction (NO transcendental inside; hex-validated 0.00e+0 in `expm-pade-parity.test.ts`).** `ts/phylogeo/mascot.ts` re-baselined off mathjs `math.expm`/transpose/multiply → the shared array routines (Ian-approved TS-follows-Rust; 22 existing MASCO tolerance tests + typecheck green). **Landmines respected**: `extant` = order-preserving `Vec<Node>` (NOT FxHashSet — the #1 pairwise-penalty f64 canary); events built ASCENDING node-id then STABLE sort_by (age asc, sample-before-coalescence); LEFT-point interval Ne; LU first-max tie-break (strict >); scaling by doubling; Pstep once/interval. **Removed the `n==1` `Math.exp`/`f64::exp` fast path (a latent libm seam) — the general Padé handles 1×1 bit-identically and yields EXACTLY [[1.0]] for a=0 (K=1 anchor).** Gate §29 (Mode-2 × MASCO): K=1 (Kingman/serial anchor) / K=2 asymmetric-migration (transpose discriminator) / K=3 / skyline L=2 equidistant / skyline L=3 EXPLICIT non-equidistant CT × serial + contemporaneous × 4/6/8-taxon DNA/protein — **18 tests, maxHRΔ=0.00e+0, 0 selection/accept mismatch, final Ne/migration/ages/rates/branch-lengths bit-identical** (neWeight/migWeight adapt at N=120>99; non-default prior rates 1.3/0.8). Adversarial-review-gated (14 findings; 1 real fix = the n==1 seam; the rest test-completeness closed or deferred-by-name: TS construction-time config throws live in the term/engine trusts pre-validated wire like every sibling; MASCO×UCLN-topology composition = two independently-0.00e+0-validated halves × a stateless density). DEFERRED-BY-NAME: `seir-phydyn.ts` expm re-baseline (the other mathjs-expm site — unblocked by the shared Padé but out of Inc-19 scope).

## Standing risks
`subStepsFor`/M integer-`ceil` canary (every ODE); canonical/stable-order enumeration feeding rng/f64 sums;
MASCO non-reversible expm — RESOLVED (shared Padé-13, Inc 19); branch-dependent draw counts (FBD-SA toggle,
dated-topology structural rejects). Every gate targets 0 selection/accept mismatches + bit-identical final
state, each reduction anchor before its consumer.

## Status
**Inc 2–19 ALL SHIPPED, bit-identical 0.00e+0** (2026-09-28). The dated time-tree tree-prior + clock + dated-move
family is complete in the Rust engine.

**Mode-2 under `--replica` PARALLEL rung path — SHIPPED (task #69, 2026-09-29, 2 increments).** A TS
worker-pool follow-up (NOT a Rust-engine item): every Mode-2 tree prior now crosses the worker boundary via
(a) the `initialExtra` channel (tree.nodeTimes/clockRates/root seeded into each worker before block 0; rides
the swap relabel) + term-codec `buildSpec` per prior, and (b) the name-keyed `leafAnnotationsByName` channel
for the structured priors (BDMM/MASCO/SEIR-PhyDyn) + trait-CTMC (the cigar boundary drops annotations).
SERIAL == PARALLEL cold-chain BIT-FOR-BIT (maxΔlogL=maxΔlogPrior=0.00e+0) across 8 cases
(`ts/experiments/diag-mode2-parallel-equiv.ts`) + a build==buildTerm(buildSpec) drift guard
(`ts/__tests__/replica-mode2-parallel.test.ts`). Only `--calibrate-correction` (function-valued HD marginal)
stays serial. See CLAUDE.md §F3.6 + memory [[mode2-replica-parallel]]. The Mode-2 program is COMPLETE.
