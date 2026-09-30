# §A0 — generalized engine seams (design)

**Created 2026-09-29.** Implementation-ready design for the three `rust/src/engine.rs` seams that gate the
remaining Phase-1 plugin ports (doc/plans/rust-port-phase1-closeout.md §A0). Reconciled from the TS contracts
(`priors.ts`, `mcmc.ts`, `mcmc-runner.ts`) + the current engine seams (workflow `wf_0bdae7b1-2d7`, file:line
verified). Build order is dependency-forced: **Seam 1 (substitution/indel dispatch) → Seam 2 (PriorTerm/TermOp
registry + ExtraState) → Seam 3 (onHistoryProposed hook)**. Each seam lands bit-neutral (no-op/no-override path
byte-identical) with a fresh Rust==TS parity gate; the first-consumer + first-gate + the single riskiest
bit-identity concern are called out per seam. Seam 1 is a pure arg-shape refactor (no re-baseline); do it first
and re-establish the 0.00e+0 floor before the registry work.

---

Anchors confirmed faithful (engine.rs:8825-8829 `engine_likelihood`, :8842 `engine_prior`, :10529-10534 resident generator, buildAlignProposal `logAccept = logHR + priorDelta + hookLogHR`). Synthesizing.

---

# §A0 Implementation Plan — three generalized engine seams

**Goal.** Generalize the three seams in `rust/src/engine.rs` currently hardwired for GY94/GTR/Mode-2 so the ~13 substitution/indel/cluster plugins can be ported. Bar: byte-identical to `runMCMC` on the no-plugin path (engine-logsub-parity 0.00e+0, no re-baseline).

**Build order is forced by the dependency chain, not preference:**

```
Seam 1  SubstitutionFactor / IndelFactor  (self-contained arg-shape refactor)
   │  supplies resolve_params + a general engine_likelihood
   ▼
Seam 2  PriorTerm / TermOp registry + ExtraState container
   │  supplies the term Vec, the extra-slot map, sum_prior
   ▼
Seam 3  on_history_proposed hook + finish_align_move + decoupled scoring
        (needs the override machinery of Seam 1 AND the ExtraState of Seam 2)
```

Rationale from the reports: the termop lens states its trait is "only fully generic once the paired A0 SubstitutionFactor/indel seam supplies a `resolve_params(terms)`"; the onHistoryProposed lens states it "cannot be fired" without (a) the extra-slot container (Seam 2) and (b) the decoupled-base override machinery (Seam 1). Land Seam 1 first as a pure refactor that changes no bits, then Seam 2, then Seam 3. Do **not** claim any plugin ported when a seam merely compiles — the seams *admit* plugins; the plugins are §A1/§A3/§A5.

---

## Seam 1 — SubstitutionFactor / IndelFactor dispatch

### Rust type/trait shape

```rust
enum SubstitutionFactor {
    Folded { q: Vec<f64>, pi: Vec<f64>, mix: MixtureCfg, proposal: FoldedProposal },
    Override(Box<dyn SubOverride>),
}
enum FoldedProposal { Current, Base(Vec<f64>, Vec<f64>) }

struct IndelFactor { lambda: f64, mu: f64, r: f64, target_override: Option<Box<dyn IndelOverride>> }

trait SubOverride  { fn log_sub(&self, h: &History, table: &ObsTable) -> f64;
                     fn proposal_gen(&self) -> (&[f64], &[f64], MixtureCfg); }
trait IndelOverride { fn log_indel(&self, h: &History, lambda: f64, mu: f64, r: f64) -> f64; }
```

Methods (dispatch only, no numeric change):

```rust
impl SubstitutionFactor {
  fn log_sub(&self, h, table) -> f64 = match { Folded{q,pi,mix,..} => log_sub_history_mix(h,q,pi,*mix,table),
                                               Override(ov) => ov.log_sub(h,table) }
  fn proposal_gen(&self) -> (&[f64],&[f64],MixtureCfg) = match {
      Folded{q,pi,mix,proposal} => match proposal { Current => (q,pi,*mix),
                                                    Base(bq,bp) => (bq,bp,MixtureCfg::trivial()) },
      Override(ov) => ov.proposal_gen() }
}
impl IndelFactor {
  fn log_indel(&self,h) -> f64 = match &self.target_override { None => log_indel_history(h,λ,μ,r),
                                                              Some(ov) => ov.log_indel(h,λ,μ,r) }
  fn proposal(&self) -> (f64,f64,f64) = (self.lambda, self.mu, self.r)
}
```

The `IndelOverride::log_indel` takes `(λ,μ,r)` so MixFrag reads the chain's own rates (matching TS `mixfragIndelScore(history,params,mixture)`) and Electric Monk is a `ConstantZero` returning `0.0` (matching `electric-monk.ts`).

### engine.rs call-site changes

- **`engine_likelihood` (engine.rs:8825-8829)** → `fn engine_likelihood(h, sub: &SubstitutionFactor, indel: &IndelFactor, table) -> f64 { sub.log_sub(h,table) + indel.log_indel(h) }`. Same sub-first-then-indel 2-term association (the file comment at :8820-8824 pins this ordering as the bit-identity contract; preserve it).
- **Factor construction, once at top of `run_move` (engine.rs:10741)**, exactly where `q/pi/prop_q` are derived today (:10529-10534, :10788): no gtr/gy94 override ⇒
  `Folded{ q: q_res, pi: pi_res, mix: sub.mix, proposal: if gy94.is_some() { Base(scorer_q, scorer_pi) } else { Current } }` and `IndelFactor{ lambda, mu, r, target_override: None }`.
- **Thread `&SubstitutionFactor` / `&IndelFactor`** into every move + param arm listed at the report's call-site enumeration: align moves (3264, 8000, 8101, 8284), reattach/pruneGraft/nni/dated (9806, 9947, 10160, 10364), treeScale/branchSlide `apply_score_accept` (8961), initial `cur_ll` (10536), param arms (10998/11032/11059/11099/11137/11176/11204), Mode-2 arms (11441/12004). Each move keeps threading `(prop_q,prop_pi,prop_mix)=sub.proposal_gen()` and `(λ,μ,r)=indel.proposal()` for its proposal HMM / carried-CLV scorer, and swaps its internal `engine_likelihood(h', q, pi, …)` re-score for `engine_likelihood(h', sub, indel, table)`.
- **Param arms** that mutate the generator (pInv/alpha/GTR-exch/GTR-freq/GY94-ω/GY94-κ) build a *new* `SubstitutionFactor::Folded` with proposed q'/pi'/mix' (reusing `build_gtr_q`/`build_gy94_rate_matrix`/`MixtureCfg{..}`) and re-score through it — a mechanical arg-swap, no numeric change. The `swap-around-a-call` pattern at :11026-11045 (pInvSlide) is the template: the arm mutates, scores, reverts on reject.
- **Leave unchanged:** `engine_prior` (:8842) and `current_log_target` (:10585) — the likelihood/prior split is orthogonal to this seam. `engine_log_sub`/`engine_log_indel` WASM validation wrappers (:248, :8603) stay as the parity-gate entries.

### No-override bit-identity argument

With no plugin the factor is `Folded` holding the *same* resident `q_res/pi_res` Vecs (:10529-10534), the *same* `sub.mix`, and a `proposal` that reproduces the *same* `Base-iff-gy94-else-Current` logic as :10788. `log_sub` calls unmodified `log_sub_history_mix` with identical args; `IndelFactor{..,None}::log_indel` calls unmodified `log_indel_history`; `engine_likelihood` keeps `log_sub + log_indel` in the same association; `proposal_gen()` returns exactly today's `(prop_q,prop_pi,sub.mix)`. Every proposal draw, `new_ll`, and accept threshold is unchanged ⇒ `engine_move_chain` output byte-identical.

### First consumer / first gate

- **First consumer:** re-express the existing GY94 path as `Folded{q: derived_GY94_Q, pi, mix: trivial, proposal: Base}` (it already behaves this way — proves the enum reproduces it). Then port **Electric Monk** as `IndelFactor{ target_override: Some(Box::new(ConstantZero)) }` — the smallest genuine override, zero numeric surface.
- **First gate:** the existing `gy94-fastpath` chain (reattachMtm-L + alignBranch + ω) must stay **0.00e+0** after the refactor — it exercises the Base-proposal/derived-target split directly. Add an Electric-Monk `engine_log_indel == 0` unit gate.

### ⚠ Single riskiest bit-identity concern

**The Folded target-generator (`q`) vs proposal-generator (`Base`) split.** GY94's `Folded.q` is the derived GY94 Q (scores the target), while its proposal generator is Base (`scorer_q/scorer_pi`) — mixing them silently breaks the align-proposal emission ([[align-proposal-base-vs-current-sub]]). The `FoldedProposal` enum localizes the choice to the single factor-construction site; the `gy94-fastpath` gate is the tripwire.

---

## Seam 2 — PriorTerm / TermOp registry + ExtraState

### Rust type/trait shape

Split `EngineState` into a shared `EngineCore` + a registration-ordered `terms: Vec<Box<dyn PriorTerm>>` (keep as **separate fields** so the accept loop can split-borrow `&mut self.core` + `&mut self.terms[i]`).

```rust
struct EngineCore {
    history: History, rng: MersenneTwister, cur_ll: f64, caps: CapCfg,
    obs_table: ObsTable, log_scale_bound: f64,
    q: Vec<f64>, pi: Vec<f64>, scorer_q: Vec<f64>, scorer_pi: Vec<f64>,
    mix: MixtureCfg, lambda: f64, mu: f64, r: f64,          // resolved generator cache
    mode2: Option<Mode2State>,
    extra: ExtraState,                                       // NEW generic slot map
}
type ExtraState = FxHashMap<String, Slot>;
enum Slot { BranchPaths(FxHashMap<BranchKey, Vec<u8>>), /* + RealArray, StringMap, … as ported */ }

trait PriorTerm {
    fn name(&self) -> &str;
    fn log_prob(&self, core: &EngineCore) -> f64;                    // ← LogTargetTerm.logProb (priors.ts:569)
    fn n_ops(&self) -> usize;
    fn op_weight(&self, i: usize) -> f64;
    fn op_is_gibbs(&self, i: usize) -> bool;
    fn op_code(&self, i: usize) -> u8;                               // for trace/window keying
    fn op_declares_adapt(&self, i: usize) -> bool { false }
    fn run_op(&mut self, i: usize, core: &mut EngineCore,
              resolve: &dyn Fn(&EngineCore) -> ResolvedParams,
              rng: &mut MersenneTwister) -> (u8, f64, bool);         // (op_code, log_accept, accepted)
    fn adapt_op(&mut self, i: usize, acc_rate: f64, iter: usize, is_burn_in: bool) {}
    // optional hooks (default = no-op ⇒ bit-neutral):
    fn owns_tree_prior(&self) -> bool { false }
    fn contributes_generator(&self) -> Option<GeneratorContribution> { None }
    fn realign_decoupled_factors(&self) -> &[Factor] { &[] }         // Seam 3 uses this
    fn on_history_proposed(&self, …) -> HookResult { HookResult::empty() }  // Seam 3
    fn serialize_state(&self, i: usize) -> Option<Value> { None }
    fn restore_state(&mut self, i: usize, v: &Value) {}
}
```

Design decision (least-risk): the trait boundary is the **term**, the op index is **local**. Each op's numeric core stays inline in that term's `run_op(i, …)` `match i` — the existing `run_move` arms (engine.rs:10988+) *move verbatim* into the terms, preserving each arm's exact rng sub-order, ln→exp σ round-trips, Box-Muller draws, and accept/revert. This mirrors the TS `for op in t.operators` nesting, so registration+declaration order is structural, not a second flat list to keep in sync.

### engine.rs call-site changes

- **Pool build (replaces engine.rs:10910-10980):**
  `for (ti,term) in terms.enumerate() { for oi in 0..term.n_ops() { term_axes.push((ti, oi, term.op_weight(oi))) } }` — reproduces the TS `termOps` flatten (mcmc-runner.ts:4171-4178). **Push by PRESENCE (`n_ops`), never gated on `weight>0`** (TS loops every op, mcmc-runner.ts:4173) so the tail-fallback-to-last-op (mcmc-runner.ts:4349) picks the same op. The builtin cascade (engine.rs:10816-10905) stays a fixed hand-written *prefix* (builtins precede term-ops in selectMove); only the suffix generalizes.
- **`total` association:** accumulate builtins in the current order, then fold `term_axes` weights in **registration order into the same running sum** (byte-reproducing engine.rs:10814). Flag: TS groups as `builtins + reduce(termOps)` (mcmc-runner.ts:4205/4209) — if a ULP appears, regroup to a separate term-op reduce.
- **Central term-op accept (one method, port of mcmc-runner.ts:4460-4532):** split-borrow, call `terms[ti].run_op(oi, core, &resolve, rng)`. `run_op` computes `new_ll` via `engine_likelihood` on core-with-proposed-params (or `cur_ll` unchanged for a prior-only tree-prior param, ΔLL=0 exactly, engine.rs:11223), `new_prior`/`cur_prior` via the generic `sum_prior`, `log_accept = op_log_hr + (new_ll−cur_ll) + (new_prior−cur_prior)`, then Gibbs⇒deterministic-accept-no-draw / MH⇒`rng.random().dln()` draw (mcmc-runner.ts:4518-4521), commit (own state + `core.q`/`core.cur_ll`) or revert.
- **`sum_prior` (subsumes both `engine_prior`:8842 AND `mode2_log_prior`:5443):**
  `terms.iter().fold(0.0, |s,t| if s.is_finite() { s + t.log_prob(core) } else { s })` — a single registration-ordered left-fold, exactly `sumTermLogProbs` (priors.ts:852). `current_log_target` becomes `cur_ll + sum_prior()`.
- **`resolve_params(&EngineCore) -> ResolvedParams{q,pi,scorer_q,scorer_pi,mix,λ,μ,r}`** (the `tkf92ParamsFromState` analog, mcmc-runner.ts:4488): folds each generator-contributing term's `contributes_generator()`. **This is the join with Seam 1** — a term-op's `run_op` calls `resolve` after mutating its own state, and hands the result into a `SubstitutionFactor`/`IndelFactor` for the `new_ll` score. To avoid a borrow conflict (one term `&mut`, others read for resolve), design `resolve` to read **only `core`'s cached resident generator**, which the op updates itself — not to re-fold all terms mid-op.
- **`step` window/adapt (replaces engine.rs:10606-10734):** keep a per-`(ti,oi)` `adapt_window: Vec<(u32,u32)>` parallel to the flattened op list; bump iff `op_declares_adapt(oi)` (mcmc-runner.ts:4525-4529); at `(iter+1)%100==0` with the isBurnIn/isFirstPostBurnIn guard (mcmc-runner.ts:4789-4792, engine `BURN_IN=0`) call `adapt_op` and reset. Each family's clamp math (indel σ max 5, PositiveVectorSlide max 10, K/S hill-climb) moves into its own `adapt_op`.
- **Registration:** `EngineState::new` builds `terms` by pushing each active term in the fixed `run-analysis.ts` priorTerms order (Mode-2 tree-prior, clock, moves, tipDate, calibration; then Mode-1 sub/gtr/gy94/indel/bl). A new plugin = one `terms.push(Box::new(FooTerm::from_wire(json)))` + `impl PriorTerm` — no `run_move` arm, no EngineState field, no `push_tree_prior_ops` (:5221) edit, no `engine_prior` edit, no `step` window edit.
- **wasm boundary:** keep the stable 34-arg `engine_move_chain` (wasm_api.rs:1710-1798) meanwhile; plugins arrive as new JSON strings decoded into their `PriorTerm`. The native binary (I6) builds `terms` directly from Rust config.

### No-op bit-identity argument

With today's exact term set registered in the today's order: (1) the pool is the same flattened weight list; (2) the `total` fold reproduces engine.rs:10814; (3) `sum_prior` over the same terms in the same order equals `engine_prior`/`mode2_log_prior` *when only one universe is present* (every current single-mode chain); (4) each `run_op` is the verbatim old arm ⇒ identical rng sub-order and accept; (5) `adapt_op` is the verbatim old finalise. ⇒ byte-identical for every existing single-mode gate.

### First consumer / first gate

- **First consumer:** re-express `IndelTerm` (κ/rate/r arms 2/3/4) as a `PriorTerm` — it exercises adaptation (iter-99 σ) and the MH accept path with the smallest surface.
- **First gate:** the existing indel-sampling parity chain at **N=120** (>99 so adaptation fires, [[rust-port-adaptation-fires-at-iter99]]) must stay 0.00e+0 — final `[λ,μ,r]` + branch lengths bit-identical.

### ⚠ Single riskiest bit-identity concern

**Unifying `engine_prior` + `mode2_log_prior` into one registration-ordered `sum_prior`.** Today they are disjoint universes and every accept uses exactly one, relying on the unchanged universe cancelling. The unified fold is bit-identical *to TS* by construction (it *is* `sumTermLogProbs`), but produces a **different float association than the current two-function split when a Mode-2 chain co-samples substitution params** (both universes live). Re-run parity for any co-sampled Mode-2 + subst-param config; treat a residual as a canary ([[machine-precision-residual-is-a-canary]]), not float noise — the fix, if needed, is to make registration order exactly equal the TS `run-analysis.ts` push order.

---

## Seam 3 — on_history_proposed hook + finish_align_move + decoupled scoring

### Rust type/trait shape

Adds to the Seam-2 `PriorTerm` trait (default bodies ⇒ bit-neutral no-op, mirroring the optional TS fields):

```rust
struct HookResult { extra_patch: Vec<(String, Slot)>, log_hr: f64 }  // ::empty() = {vec![], 0.0}
struct HookParams { lambda: f64, mu: f64, r: f64, q: Vec<f64>, pi: Vec<f64>, mix: MixtureCfg }

fn on_history_proposed(&self, old_history: &History, old_extra: &ExtraState,
                       proposed: &History, rng: &mut dyn FnMut() -> f64,
                       region: Option<&FxHashSet<Node>>, params: &HookParams) -> HookResult
                       { HookResult::empty() }
fn realign_decoupled_factors(&self) -> &[Factor] { &[] }
```

Walker (free fn, port of `applyHistoryProposedHooks` priors.ts:1203-1225):

```rust
fn apply_history_proposed_hooks(terms, old_history, old_extra, proposed, rng, region, params)
   -> (ExtraState, f64)
   // iterate terms in REGISTRATION order; log_hr += dHR; copy-on-first-write the extra
   // (clone old_extra only when a patch is non-empty ⇒ bit-neutral, 0-alloc, no-op)
```

### engine.rs call-site changes

- **Shared `finish_align_move` (port of `buildAlignProposal`, mcmc-runner.ts:2115-2129), replacing the inlined accept tails of `align_branch_move` (engine.rs:8006-8018), `align_node_move` (:8102-8117), `align_subtree_move` (:8286-8296):**
  1. `let (patched, hook_log_hr) = apply_history_proposed_hooks(terms, history, extra, &h_prime, &mut ||child.random(), region, hook_params);`
  2. `let prior_delta = if hooks_present { sum_prior(&h_prime, &patched) - sum_prior(history, extra) } else { 0.0 };`
  3. `let log_accept = log_hr_dec + prior_delta + hook_log_hr;` — **exact TS grouping** (mcmc-runner.ts:2127, confirmed `logHR + priorDelta + hookLogHR`).
  4. `let accept_draw = child.random().dln();` — drawn **after** the hook (matching TS `acceptDraw: Util.log(rng())` at :2130).
  5. accept iff `accept_draw < log_accept && respects_length_cap(&h_prime, caps)`.
  6. on accept: `*history = h_prime; *extra = patched; core.cur_ll = full_ll(&*history)` — the **full with-override target refresh** (port of the runner's `currentLL = evalLL(current)`, mcmc-runner.ts:4663).
- **Decoupled scoring:** add `engine_likelihood_decoupled(h, sub, indel, table, strip: &[Factor])` = `engine_likelihood` with the stripped factors reverting to base (for indel-ordering, `strip={indel-pairhmm}` ⇒ `log_indel_history`, not the override). In each align move: score `new_ll_dec = engine_likelihood_decoupled(h_prime, …, strip)` and `cur_ll_dec = if strip.is_empty() { core.cur_ll } else { engine_likelihood_decoupled(history, …, strip) }` (reusing `cur_ll` when empty keeps the common path byte-identical, since `cur_ll == full == base` there). Keep the exact grouping `log_hr_dec = (log_h2−log_h1) + (((log_rev−log_fwd)+new_ll_dec) − cur_ll_dec)`. Pass `log_hr_dec` + a `full_ll` closure (with override) into `finish_align_move`.
- **ExtraState (Seam-2 slice):** the `'indel.ordering'` `Slot::BranchPaths` seeded at construction via `sample_paths` (already in crate, engine.rs:6188); serde port of indel-ordering.ts:51-67 for checkpoint parity.
- **Guards (port TS throws as `EngineState::new` asserts / `run_move` panics):** (a) any term with non-empty `realign_decoupled_factors()` AND `w_reattach_mtm > 0` ⇒ panic (mcmc-runner.ts:3591-3597); (b) hook present AND reattach K>1 ⇒ panic (:2810-2816); (c) hook present AND `mode2.is_some()` ⇒ panic (:2928). Wire (but leave un-exercised, no current consumer) the K=1 non-decoupled reattach hook path `logA += hook.log_hr` (:3598-3601) for a future relaxed-clock term.

### No-op bit-identity argument

No hooking term ⇒ walker returns `({}, 0.0)`, `prior_delta = 0`, `strip` empty ⇒ `full_ll == engine_likelihood` and `cur_ll_dec == core.cur_ll` ⇒ `finish_align_move` reduces to today's inlined accept tail (same `log_hr`, same `accept_draw` position, same cap check). Byte-identical for every non-repair chain.

### First consumer / first gate

- **First consumer:** **indel-ordering `reconcileOrdering`** (indel-ordering.ts:150-187) — its numeric core reuses `sample_paths`/`log_sampled_paths_prob`/`canonical_root` already in the crate; it consumes rng (exercises the fixed-order contract) and declares `realignDecoupledFactors` (exercises decoupled scoring); its telescoping accept `proposal + (logRev−logFwd) + psiHR + [fullTarget(H',ψ')−fullTarget(H,ψ)]` is provable (the `indel(H')`/`indel(H)` decoupled terms and the `−base_owned` excess cancel exactly). `logProb = 0` keeps `prior_delta` trivial for the first port.
- **First gate:** a chain with `withIndelOrdering(orderedLogLik)` + alignBranch/Node/Subtree vs `runMCMC` over 4/6/8-taxon × DNA/protein — 0 selection/accept mismatches, final MSA + `'indel.ordering'` slot bit-identical, maxHRΔ = 0.00e+0. **Then** validate `finish_align_move`'s `prior_delta` path with a CAT or branch-site port (real Ewens/multinomial prior_delta), because indel-ordering's `logProb=0` hides that path.

### ⚠ Single riskiest bit-identity concern

**A required TS pre-hardening blocks bit-identity:** `reconcileOrdering` runs its rng-consuming fresh-`SamplePaths` loop over `proposedHistory.tree` (and the reverse over `oldHistory.tree`) in **JS-Set insertion order** (indel-ordering.ts:170,175), which the engine's `Tree = FxHashSet` (tree.rs:12) cannot reproduce. The `resampleOrdering` operator (:218) already sorts for exactly this reason (2026-07-14 checkpoint-resume class) — a latent asymmetry. **Fix TS first:** canonicalize both loops to ascending `BranchKey` order, then the engine matches with a sorted iteration. Without this the *drawn* ordering (which feeds the next move) diverges even though the logHR sum is order-tolerant to ~1e-15. [[canonical-enumeration-ledger-reproducibility]].

---

## Cross-seam sequencing notes

- **Seam 1 lands with zero re-baseline** (pure refactor) — do it first and re-run the full parity suite to establish the clean 0.00e+0 floor before touching the registry.
- **Seam 2's `resolve_params` is the contract Seam 1 fulfills** — build the `run_op` loop against `resolve` in Seam 2, but the general `engine_likelihood`/`SubstitutionFactor` it calls must already exist (Seam 1). The two are designed together; Seam 2's `contributes_generator()` hook is where sub/gtr/gy94/indel terms feed `resolve`.
- **Seam 3 needs the minimal slice of both**: the ExtraState container + `BranchPaths` Slot codec (Seam 2) and `engine_likelihood_decoupled` + an `IndelOverride` (Seam 1). Do not stub the override — the telescoping cancellation that proves DB depends on the real `orderedLogLik − base_owned` excess.
- **Deferred-by-name (state explicitly, do not silently narrow):** the additive `trait-ctmc` factor and folded `coupling-excess` correction (both KNOWN_LIKELIHOOD_FACTORS, no engine consumer yet, §A1/§A5) — leave an empty `additive: Vec<Box<dyn AdditiveFactor>>` summed after sub+indel (empty ⇒ byte-identical); the result-level `1/T` multipliers (priors.ts:472-477) are unneeded at cold-rung T=1 and land with the runner/replica port (I1/I2), where the result-level-vs-per-transition indel tempering divergence (CLAUDE.md Conventions) is a hot-rung trap a cold gate cannot catch; topology-move firing of the hook (PGA/NNIA/tkfdpTopology) lands with A6 — the guards above keep reattach_mtm from mis-scoring a decoupled chain until then. Per-column/per-branch override assemblies (CAT, codon-site-ω, branch-ω) are *admitted* by Seam 1, not delivered — each needs its own `log_sub` matching TS column/branch order (§A1/§A3).
---

## Seam 1b — implementation plan (from the `seam1b-comprehension` workflow, 2026-09-29)

A 6-reader comprehension + synthesis + adversarial critique (`wf_03598ac9-9e1`) produced this staged plan.
**Critique verdict: the INDEL track (Inc 0/1/2) is complete and safe as-is — NO missed indel reachability
site; all must-fixes are confined to the SUB track (Inc 3).**

### Enum/trait shapes
- `enum IndelFactor<'a> { Rates{λ,μ,r}, ConstantZero, Override(&'a dyn IndelOverride) }`, `trait IndelOverride
  { fn log_indel(&self, h:&History)->f64 }`. `ConstantZero`=Electric Monk (a proper variant, zero resident
  state, no borrow); `Override`=MixFrag (per-branch pair-HMM, resident `MixFragIndel{exts,weights,λ,μ}`).
- `SubFactor::Override(&'a dyn SubOverride)`, `trait SubOverride { fn log_sub(&self,h,table)->f64 }` — a
  RESIDENT cached generator on EngineState (GTR/GY94 `q_res`-rebuilt-on-accept pattern), NOT a per-call closure.

### ALL indel-scoring sites an IndelFactor MUST reach (the reachability set)
- The ~19 `engine_likelihood` sites (already `IndelFactor::Rates` inline from Seam 1a) — pass the resident
  `&indel_factor` instead. **Param arms keep INLINE proposed-param factors.**
- **Weight bypass [ACTIVE under Electric Monk]:** `prune_graft_forward` 6841(logLHPrime)+6843(logLHistory) —
  replace direct `log_indel_history(...)` → `indel.log_indel(...)`. (pruneGraft MT8 + non-realign nni MT10.)
- **Weight bypass [dormant under EM, load-bearing under MixFrag]:** `prune_graft_align_forward`
  7037/7038/7041.
- `tkf92_root_length_log_prob` 8638 = FOLDED inside the factor (ConstantZero drops it), NOT a separate prior.
- `log_indel_rates_prior` 8901 = the RATE prior, stays +0 under any override (`--sample-indel` refused).
- **Proposal-vs-target split:** proposal densities (`sample_paths`/`sample_midpoint`/`split_and_align`/
  `log_sampled_paths_prob` 6836/…) STAY base TKF92 raw λ/μ/r. Do NOT conflate "indel off" with "no rates".

### Increment breakdown (each gated at maxHRΔ = EXACTLY 0.00e+0)
- **Inc 0 — pure bit-neutral indel-factor threading. ✓ SHIPPED (602a42cc, parity 323/323 @ 0.00e+0).**
  Threaded a resident `IndelFactor::Rates{λ,μ,r}` (built at `run_move` top) into the Electric-Monk move-path
  fns ONLY — prune_graft_move / nni_move_impl / apply_score_accept (target re-score) + the prune_graft_forward
  WEIGHT (6841/6843, the ACTIVE indel-off bypass). SCOPED to the EM path (lower-risk); the align / reattach_mtm
  / prune_graft_align_forward / fbd / time_valid fns stay inline `SubFactor::Folded`+`IndelFactor::Rates` — Inc 2
  threads them (MixFrag needs the realigning-move weights). Sub side untouched.
- **Inc 1 — `IndelFactor::ConstantZero` + Electric Monk (FIRST CONSUMER). ✓ SHIPPED (a7bcfd2f, maxHRΔ EXACTLY
  0.00e+0).** Added the arm + an `indel_off: bool` channel (EngineState field + `::new` param + trailing wasm
  arg on engine_move_chain/engine_handle_new). Gate `P2 §A0-Inc1`: EM chain (indel_off=true; kept moves
  pruneGraft/nni/treeScale/branchSlide, realigning weight-0 caller-side for rng lockstep) vs `runMCMC
  {priorTerms:[electricMonkIndelTarget()]}` on 4/6/8 × DNA/protein — 0 sel/acc mismatch, final BL+MSA
  bit-identical, non-vacuous (topo accepts 4/15/7). (The CLI guards — refuse `--sample-indel`, single indel
  owner, `disablesMoves` — live in run-analysis/CLI, ported with the CLI layer; the engine gate applies the
  move-disable as caller-side weight-0.) Full suite 326/326.
- **Inc 2 — `IndelOverride` trait + MixFrag.** Port the 3 kernels (canonical ascending-key/id sum, det-math
  libm, serde float_roundtrip); resident `MixFragIndel` + per-branch matrix cache; 2a fixed / 2b sampled
  (σ adapts at iter 99). Reaches `prune_graft_align_forward` weights (Inc-0-threaded).
- **Inc 2.5 — thread `&SubFactor` into `prune_graft_forward`/`prune_graft_align_forward`** (pure refactor,
  gated) — Inc 0 threaded only `&IndelFactor` into these helpers; the sub-weight needs `&SubFactor` too.
- **Inc 3 — `SubOverride` trait + Override arm + RASER-global-ν first** (single compound `q_res`, GTR
  pattern — NO per-column table, before CAT). **Critique MUST-FIXES:** (a) enumerate the SUB-weight sites
  6840 / 7036 / sub-half of 7038/7041 (RASER composes with topology ⇒ reaches them immediately); (b) specify
  the augmented ObsTable (m·A RASER / C·A CAT) the Override scores over, not the base table; (c) extend
  `prop_q` selection (`gy94.is_some() || sub_override.is_some()` ⇒ proposal on base scorer_q) + the
  `useFastLogSub` gate (9892: `&& sub_override.is_none()` ⇒ weight peels per-class, not single-class).

### Per-consumer landmines (from the critique)
- Electric Monk: route the 6841/6843 weight bypass to ConstantZero (else pruneGraft/nni weight carries a
  base-TKF92 indel the accept dropped); do NOT zero λ/μ/r globally (proposal densities need them); move-disable
  = caller-side weight-0, not an internal no-op (rng lockstep).
- MixFrag: canonical sum order + det-math libm + serde float_roundtrip (the ~1e-14 canary is a real bug).
- CAT (later): the lossless `columnCoordsKey` keys BOTH the class map and the persist/born diff; many
  rng-convention landmines (drawCategoricalLog vs drawByWeights, Neal Alg-8 singleton reuse, sampleDirichlet).

## STATUS — SHIPPED (2026-09-30)

INDEL track COMPLETE: **Electric Monk** (Inc 1, `IndelFactor::ConstantZero`) + **MixFrag** (Inc 2,
`IndelFactor::Override`) — both bit-identical (0.00e+0). The MixFrag reattach `use_fast_logsub` fast-path
was a real ~5.68e-14 canary → fixed by `&& indel_factor.is_rates()`.

SUBSTITUTION track — 2 of ~12 plugins done, both bit-identical (0.00e+0), each comprehension- +
adversarial-workflow-reviewed:
- **RASER-global-ν** (`--sample-raser`, covarion; commits cbe32096/640e4bc4). Implemented as
  `SubFactor::Folded{compound_q, compound_pi, trivial}` + the m·A leaf-broadcast CSR — NO new
  `SubFactor::Override` arm (the compound is just a bigger dense reversible matrix). FIRST alphabet-changing
  override (A→m·A) ⇒ RASER × align/topology DEFERRED-BY-NAME (dual obs-table). See rust-port-raser-port-spec.md.
- **MutSel** (`--sample-mutsel`, mutation-selection codon; commits f54bb11c/d7cad6ea). Same 61-codon
  alphabet as GY94. `MutSelModel` resident (fitnessSlide rebuilds BOTH q+π since π∝∏φ·e^F; κ-slide only q).
  MutSel × align/topology DEFERRED-BY-NAME (Inc-c: the factorOverride reattach/nni fast-path gate threaded
  into the move fns, like GY94's gy94 param). Gates cover aa+codon fitnessMode × uniform+non-uniform φ.

Both substitution guards (`EngineState::new`) reject the Mode-1 align/topology weights AND the Mode-2
dated-topology weights (timeValidSlide/-Mtm) when the sub-override is active.

- **codon-site-ω** (`--sample-site-omega`, FUBAR per-column ω-mixture; commits 78a0bb8d + b2390239, 2026-09-30).
  The FIRST per-COLUMN-latent override: `SubFactor::SiteOmega(&SiteOmegaResident)` (coord-key→cell z-map +
  weights) + reassignGibbs(65) + weightGibbs(66). A term-op gibbs reports `Δll+Δprior` (NOT logHR 0 — runner
  sets `p.logHR=logAccept`) ⇒ engine tracks the site-ω prior (Dirichlet + Σ n·ln w). FIXED-alignment ⇒
  × align/topology REFUSED (z is column-keyed). Gates §A0-CodonSiteω-A/A2/B/B-1b/C all 0.00e+0 on codon-4/6/8.
  See rust-port-codon-site-omega.md.

REMAINING substitution plugins (each owns 'substitution-felsenstein'): CAT (DP site-profile, per-column
latent — Neal Alg-8 reassign + profile slide + α slice; the coord-key/z-map pattern from codon-site-ω
transfers), C-mixture, TKF-DP, MixDom, branch-ω, branch-site-ω, MutSel-sites (--sample-mutsel-sites,
site-heterogeneous MutSel-CAT), partitions, Rate4Site (a pure readout — likely no engine move). Then Inc-c
(RASER/MutSel × align/topology). burnIn>0 σ-adaptation is a P2-wide deferral (all slides), not per-plugin.
