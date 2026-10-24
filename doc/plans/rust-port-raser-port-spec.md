# §A0 Inc 3 — RASER-global-ν port spec (SubFactor::Override, first sub-override consumer)

From the `raser-inc3-comprehension` workflow (`wf_b2f364a1-c5a`, 2026-09-29): 3 readers (TS raser.ts /
engine sub-sites / augmented m·A ObsTable) + synthesis + adversarial critique. RASER-global-ν = the
covarion/SSRV substitution model (`--sample-raser`): a hidden rate class switches ALONG branches at rate ν,
tensored with the substitution CTMC ⇒ a DENSE compound (rate-class × residue) generator over m·A states.

## Architecture DECISION — `SubFactor::Override(&'a RaserModel)`, NOT resident-Folded (GTR/GY94 pattern)
GY94 folds into `q_res` because codons ARE the observed alphabet (no broadcast ⇒ one base obs_table serves
proposal + folded target). RASER cannot: its target needs a **leaf-broadcast m·A ObsTable** (residue x lights
`{k·A+x : k=0..m-1}`), but the single shared `EngineState.obs_table` must stay **base-A** for the
proposal/attach/scorer_q peel. So the compound lives in a resident `RaserModel`, reached via a new
`SubFactor::Override` arm; `q_res` / `scorer_q` / `EngineState.obs_table` STAY BASE A×A. RASER is a
factor-OVERRIDE (raser.ts `subOverride` never touches `params.sub`). Use a CONCRETE `Override(&'a RaserModel)`
for Inc 3 (one consumer); generalise to `&'a dyn SubOverride` at the 2nd sub-override (CAT/codon-site-ω) = A1.

`RaserModel { m, alpha, nu, compound_q: Vec<f64> (m·A²), compound_pi: Vec<f64> (m·A), obs_table_ma: ObsTable, base_q, base_pi }`.
`SubFactor::Override(&rm).log_sub(h, _table)` = `log_sub_history_mix(&rm.compound_q, &rm.compound_pi,
MixtureCfg::trivial(), &rm.obs_table_ma)` — single-class-over-mA (`is_trivial()` ⇒ `log_sub_history` ⇒
`build_felsenstein_params` a=m·A ⇒ block_size=m·A, n_blocks=1 ⇒ dense combine PRESERVING the ν cross-class
coupling). Engine field `raser: Option<RaserModel>` parallel to gtr/gy94/mixfrag; `None` ⇒ byte-identical.

## Compound-Q kernel — `build_raser_compound_q(base_q A², base_pi A, rates m, nu, switch_weights m) -> (mA², mA)`
Dense tensor `Q = Q_switch⊗I_A + I_m⊗diag(r_k·Q_base)`:
- within-class `(k·A+x)→(k·A+y)` = `r_k · base_q[x·A+y]` for x≠y, SKIP if rate==0 (matches TS `if(rate!==0)`);
- switch `(k·A+x)→(l·A+x)` = `nu·switch_weights[l]` for k≠l, all x (residue-preserving), SKIP if s==0;
- cross (k≠l, x≠y) = 0 (never written); diagonal via set_negative_diagonal (row sum 0);
- `compound_pi[k·A+x] = switch_weights[k]·base_pi[x]`; `switch_weights = vec![1.0/m; m]`.
Reversible w.r.t. compound_pi (DB to 1e-12 — ASSERT in the builder test; ReversibleExp force-symmetrises in
release, so a non-reversible compound is silently mis-scored). exp via the crate's reversible symmetric
eigendecomposition at dim m·A. **Rates: REUSE `rust/src/numerics/gamma.rs::yang_gamma_rates`** (already ported +
byte-identical via +Γ; do NOT re-port — critique low#1); K=1 ⇒ [1.0]; mean-1. Transcendentals via
`crate::detm` (libm) — native⇔wasm bit-identical.

## Augmented m·A ObsTable — NEW builder, owned by RaserModel (NOT the shared base obs_table, NOT the base-A iupac CSR)
For each observed base residue x∈0..A: CSR entry `{x, A+x, …, (m-1)A+x}` ASCENDING k = flatten of
`invertObservedSym(sym%A, m·A)`. == TS `obsExpansionTableCSR(compoundQ)`. Realisation **A (preferred)**: TS
emits `obsExpansionTableCSR(compoundQ)` + threads {offsets, flat} bytes verbatim (§27 single-source,
[[rust-port-iupac-obstable-csr]]); **B (fallback)**: a Rust `raser_obs_expansion_csr(m,A)` bit-validated vs A.
Reached ONLY by `Override::log_sub`. v1 IUPAC-degenerate limitation (a leaf residue index ≥A misses the CSR ⇒
column −∞) is REPRODUCED, not fixed.

## ν/α slides — TERM ops (GY94-ω/κ pattern), from raser.ts LogSlideOperator (L118-148) + stdNormal (L112-115)
Multiplicative log-space RW-MH, kind='mh', new engine arms ~11244/11282 (parallel to GY94 ω/κ). Slots
`raser.nu` (always) + `raser.gammaAlpha` (only if sampleAlpha). propose: `xNew = x·exp(exp(logSigma)·N01)`,
logHR = `ln(xNew)−ln(x)` (Q-ratio ONLY; runner adds newLL−curLL+newPrior−curPrior — do NOT double-add).
**Box-Muller `stdNormal` (rng-desync landmine): draw TWO rng IN ORDER — u1=max(rng(),1e-300) THEN u2=rng();
return sqrt(−2·ln(u1))·cos(2π·u2)** (cos NOT sin, the 1e-300 floor, detm ln/cos). Prior (L200-206):
`logGammaDensity(nu,{1,1}) + (sampleAlpha? logGammaDensity(alpha,{2,1}):0)`, −∞ if ν≤0 or α≤0; use the
goldman-yang Lanczos logGamma (bit-exact w/ the GY94 port); folds into engine_prior as its own delta.
**Adaptation DIFFERS from indel σ**: guarded `if !is_burn_in { return }` then Robbins-Monro
`logSigma += (1/sqrt(iter+1))·(accRate−0.44)`, NO clamp, NO `exp(accepted/proposed−0.44)`; logSigma init
ln(0.3). At burnIn=0 the guard suppresses adaptation ⇒ σ stays ln(0.3) FIXED (the iter-99 finalise is
indel-specific, [[rust-port-adaptation-fires-at-iter99]]); gate at N>99 to confirm.

## ★ Critique MUST-FIXES (verdict: architecture sound, these 5 fixed before/while implementing)
1. **Weight-site routing ≠ gate-off.** Gating `use_fast_logsub` off just switches to the exact-peel
   None-branch (7040/7043), which STILL scores `q_res` = BASE A×A for RASER ⇒ drops the compound (~nats).
   Same for the non-realign SPR/NNI weight 6842/6844 (no fast-path gate there). ACTUAL fix: ROUTE all 4
   weight peels to the Override compound score when RaserModel resident, IN ADDITION TO gating use_fast_logsub
   off (`&& raser.is_none()`). Two mandatory steps.
2. **Thread `Option<&RaserModel>` through every target-scoring move fn AND both weight fns** — the align/weight
   fns build SubFactor internally from `q/pi/mix` args, NO `state` (the "single target_sub helper" framing is
   wrong). Precedent: gy94_args is threaded into prune_graft_move. Inside align moves BOTH tables live: base
   EngineState.obs_table for the proposal/scorer_q peel, RaserModel.obs_table_ma for the target/weight override.
3. **Score new_ll at the PROPOSED ν/α BEFORE accept** — build compound(ν',α') into a temp, score via Override,
   HR, commit the temp into RaserModel ONLY on accept. "Rebuild on accept" alone ⇒ proposed ν never enters the
   likelihood ⇒ wrong HR.
4. **m=1 anchor must be BYTE-IDENTICAL 0.00e+0** — TS validates m=1 vs computeLogSub only to 9dp (fresh
   DenseRateMatrix). Verify `build_raser_compound_q(base,[1.0],*,[1.0])` reconstructs `q_res` byte-for-byte
   (same setNegativeDiagonal summation order, same eig matrix). If ~1e-13, it's a CANARY — unify the
   construction path, do NOT gate at machine precision.
5. **Mode-2 × RASER: gate it OR defer-by-name explicitly** — the plan wires dated target sites
   (10268/11586/12149); don't ship wired-but-untested. Inc 3 = Mode-1; add "RASER × Mode-2 (dated)" to
   deferred-by-name.

## Threading sites (base A×A resident; Override reaches target + weight)
- TARGET (construct Override when raser resident, else Folded): init cur_ll (~10665), align_branch (~8003),
  align_node (~8105), align_subtree (~8289), apply_score_accept (~9064 — branch matrices depend on compound),
  prune_graft accept (~9910), reattach_mtm accept (~10055), nni accept (~10473), indel-rate (~3264), param-move
  re-scores (~11143-11349 incl. the NEW ν/α arms + all arms when RASER resident).
- WEIGHT (route to Override compound score): 6842/6844 prune_graft_forward, 7040/7043 prune_graft_align_forward
  None-branch.
- prop_q (~10920): `gy94.is_some() || raser.is_some()` ⇒ base scorer_q (no-op for RASER since q_res==scorer_q,
  but explicit). use_edge_peel (~9958): KEEP ON (sub.mix trivial; edge peel over base scorer_q). use_fast_logsub
  (~9962): add `&& raser.is_none()`. Attach selection (6532/6577/9513/10285): LEAVE base scorer_q.

## Sub-increments (each gated 0.00e+0 where a bit-anchor exists)
- **3a — numeric-core value gate:** build_raser_compound_q + yang_gamma_rates(reuse) + raser_obs_expansion_csr
  + SubFactor::Override arm + Override::log_sub + a wasm `engine_raser_logsub` export. Gate: engine
  Override::log_sub == TS subOverride on 4/6/8 × DNA/protein, m=4, ν∈{0.5,1.5}, α∈{0.5,1.0} to ~1e-12; +
  reversibility 1e-12; + **m=1 reduction == base log_sub BYTE-IDENTICAL 0.00e+0** (must-fix #4); ν=0 == +Γ
  mixture ~1e-12 (backstop, NOT a 0.00e+0 gate). NO chain/slides/wiring.
- **3b — RASER chain gate:** RaserModel field + Override wired into ALL target + weight sites (thread
  Option<&RaserModel>) + prop_q/use_fast_logsub gates + ν/α LogSlide TERM ops (pre-accept scoring, Box-Muller,
  isBurnIn Robbins-Monro, prior). Gate §A0-Inc3: N≥120 chain (treeScale+branchSlide+alignBranch+reattachMtm-L
  +nuSlide[+alphaSlide]) vs runMCMC {sampleRaser, gammaK:4, sampleAlpha:t/f} on 4/6/8 × DNA/protein — 0 sel/acc
  mismatch, maxHRΔ EXACTLY 0.00e+0, final ν/α + BL + topology + MSA bit-identical, non-vacuous (ν moves,
  reattach accepts). w_raser=0 ⇒ byte-identical.

## Deferred-by-name
burnIn>0 multi-boundary Robbins-Monro; MixFrag×RASER composition; RASER × Mode-2 (dated); the `&dyn SubOverride`
trait generalisation (CAT/codon-site-ω/branch-ω/MutSel = A1); RASER per-site ν (a different plugin); IUPAC
degenerate-leaf into the compound CSR (v1 reproduces the TS −∞ limitation).

## STATUS — SHIPPED (2026-09-29)

**3a — numeric core: SHIPPED bit-identical (0.00e+0).**  Implemented as a `Folded{compound_q, compound_pi,
trivial}` peel (the compound is a bigger dense reversible matrix — no new `SubFactor::Override` arm needed)
+ the m·A leaf-broadcast CSR.  `rust/src/models/raser.rs` `build_raser_compound_q` + `raser_obs_expansion_csr` (cargo
tests: m=1 byte-reproduce, reversibility, CSR) + `engine::raser_logsub_from_data` + wasm `engine_raser_logsub`.
Gate `engine-logsub-parity §A0-Inc3a`: **12/12 = 0.00e+0** on SIMULATED multi-residue DNA-4/protein-6/8 ×
{m=1, m=4 ν∈{0.3,3,1.5} α∈{0.5,1}}, with a **ν-sensitivity assertion** (ν=0.3 vs ν=3 differ; m=4≠base) — the
gate is NON-VACUOUS.  Key finding: a `parseTreeAndMSA` fixture has EMPTY internal nodes ⇒ single-residue
columns ⇒ RASER/+Γ/base all collapse to `Σlogπ` (Q-independent); the gate MUST simulate a history.

**3b — ν/α sampling chain: SHIPPED bit-identical (0.00e+0), SCOPED to param + treeScale + branchSlide.**
`EngineState.raser: Option<RaserModel>` (resident, derives the compound `q` on ν/α slide accept; compound π is
ν/α-independent ⇒ reused) + `RaserModelWire`/`parse_raser_model_json` + `raser_scalar_prior` (ν/α Gamma) + the
nuSlide(59)/alphaSlide(60) TERM arms (mirror GY94 ω/κ: multiplicative log-slide, ln→exp σ round-trip, σ FIXED
at burnIn=0, local prior delta) + `final_raser` in MoveChainOut + a trailing `raser_json` wasm arg
(empty ⇒ byte-identical).  `use_fast_logsub` gains `&& raser.is_none()`.  Gate `§A0-Inc3b`: 6/6 (DNA-4/
protein-6/8 × {α fixed, α sampled}), N=120, **mtMismatch=0, accMismatch=0, maxHRΔ=maxParamΔ=maxBLΔ=0.00e+0**,
non-vacuous (33 nuSlides fired, ν 1.0→~1.6, α 0.5→~0.83).

**RASER × align/topology moves: DEFERRED-BY-NAME (loud engine guard).**  `EngineState::new` PANICS if any
align/topology weight is set with RASER active.  Reason: RASER is the FIRST factor-override that CHANGES the
alphabet (A → m·A).  The align/topology moves score their PROPOSAL emission at the A-alphabet base (a
factorOverride, [[align-proposal-base-vs-current-sub]]) while the TARGET peels the m·A compound — needing a
DUAL obs-table (base for the proposal peel + scorer, m·A for the target).  GY94's composition works only
because base and current share the 61-codon alphabet.  Threading the dual obs-table through every align/
topology move is a distinct increment (Inc 3c).
