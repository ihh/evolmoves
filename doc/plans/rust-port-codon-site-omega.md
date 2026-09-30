# Rust-port §A0 — codon-site-ω (FUBAR) engine port plan

The FIRST per-COLUMN-latent substitution override in the engine (a coord-key→class map + per-column
reassignment Gibbs + conjugate Dirichlet weight Gibbs + a per-column mixture likelihood over a fixed
ω-grid). Architecturally new vs the resident-scalar RASER/MutSel/GY94 already shipped. TS source:
`ts/substmodels/codon-site-omega.ts`. Establishes the per-column-class pattern that CAT / branch-site-ω /
MutSel-sites will reuse. Comprehension + adversarial workflow: 2026-09-30.

## Four "firsts" (why this is a new subsystem, not a variant)
1. FIRST column-keyed resident latent (a coord-key→grid-index map + a length-G weight vector) — every
   prior owner was a fixed-size scalar/vector.
2. FIRST cur_ll logSub SOURCED FROM AN OVERRIDE SUM (`Σ_col table[col][z_col]`), not the resident q/pi
   peel ⇒ `engine_full_target`/cur_ll must branch on `site_omega.is_some()`.
3. FIRST port of the COORD-KEY subsystem (`columnCoordsKey` + `canonicalizeTree` with leaf-NAME-primary
   tiebreak) — does NOT exist in Rust AND requires threading leaf NAMES over the wire (currently
   OUTPUT-only, `wasm_api.rs:2566`; `HistoryData` has no names field). **The dominant risk.**
4. FIRST deterministic-Gibbs arm whose reported logHR INCLUDES ΔLL (neGibbs/lambdaGibbs are prior-only).

## 3-INCREMENT SPLIT (each adversarial-review-gated) — do NOT do as one increment
- **Inc A (score-only, NO rng, NO moves):** wire contract + `SiteOmegaModel` + GY94 grid + the coord-key
  subsystem (`canonicalize_tree` name-primary + `column_coords_key` + leaf-name wire) + `ColumnLLCache`
  (per-(column,cell) f_c(g), rebuild on branch-length-signature change) + override-sourced cur_ll (explicit-z
  sum). Tier-A value gate: (1) **M0 anchor** G=1 == single-Q GY94 codon Felsenstein == TS computeLogSub =
  0.00e+0; (2) mixture value G=4 with a hand-chosen z-map + weights == TS subOverride = 0.00e+0; (3)
  ColumnLLCache f_c(g) == TS table; (4) **coord-key byte-match** engine == TS `columnCoordsKey`; (5)
  **build_msa column-order pin** engine == TS BuildMSA order (load-bearing for B/C — tests whether the
  2026-09-25 child-order fix made the orders match, retiring the engine.rs:135 stale-order warning).
  *Inc A de-risks the biggest unknown (coord-key + build_msa order byte-match) BEFORE any rng.*
- **Inc B (the two Gibbs in isolation, rng-convention gate):** `reassignGibbs` (per-column, `draw_categorical_log`
  1 rng/col, subtract-from-u NON-STRICT `u<=0`, last-index fallback — DISTINCT from triad_traceback's
  strict-`<`) + `weightGibbs` (conjugate `Dir(δ+n)` via `sample_dirichlet`→`sample_gamma` per cell g=0..G-1
  INCLUDING zero cells) + resident state + prior + 2 engine arms (codes >64) + the reported-logHR grouping.
  Tier-B: drive each op alone vs a TS harness at the same MT seed/position — final z-map/weights bit-identical,
  rng call-count exact, logHR grouping (reassign = Δll+Δprior; weight = Δprior, Δll=0).
- **Inc C (full chain vs runMCMC):** treeScale+branchSlide+reassignGibbs+weightGibbs vs runMCMC
  {codonSiteOmegaPrior}, N≥120, burnIn:0. 0 sel/accept mismatches (gibbs always accept), maxHRΔ=0.00e+0,
  final z-map + weights + BL bit-identical. Non-vacuity: positive-selection fixture so the ω=2 cell gets
  occupancy; weights ≠ uniform; a subsample<1 fixture; treeScale fires (ColumnLLCache rebuild mid-chain).

## Implementation map (Inc A order)
1. Wire + `EngineState.site_omega: Option<SiteOmegaModel>` (mirror gy94/raser/mutsel threading) + a
   `site_omega_json` wasm arg + **a leaf-name / precomputed-canonical-id INPUT channel** (the infra add).
   Wire: omegaGrid|gridSize(4), kappa(2), codonFreqs(61; default uniform), normalize(true), dirichletConc
   δ(1), reassignWeight(1), weightUpdateWeight(1), reassignSubsample(1). Empty ⇒ None ⇒ byte-identical.
2. GY94 grid (static at ctor): `defaultOmegaGrid` VERBATIM — G≤1⇒[1.0]; else i∈0..G-2 push `0.1+0.9*i/(G-1)`
   (divisor G-1, never 1.0), then push 2.0. All cells share the SAME π (ω/κ don't change π). Reuse
   `build_gy94_rate_matrix` (§18.1-validated).
3. Coord-key subsystem: `canonicalize_tree` (undirected adjacency → degree-1 leaves sorted by NAME primary
   else node-id → ids 1..L → post-order internal) + `column_coords_key` (per (node,seqPos) map node→canonId,
   drop no-id nodes, sort ASCENDING by canonId, emit `'K'+count` then `,id.pos`). Injectivity assert.
4. `ColumnLLCache` keyed by `branch_length_signature` (branchLength entries sorted by node key ascending,
   `k:v` joined `,`). Rebuild: per grid Q `precompute_felsenstein_params`; per column `table[key]=grid.map(pf→column_log_prob)`.
5. cur_ll override routing: EXPLICIT-z (`Σ_col table[col][z]`, z default 0), NO logSumExp. Untempered.
6. Prior in engine_prior: `omega_block_sizes` FULL length-G incl. zeros; `Σ n_g·ln w_g` (skip n_g==0) +
   `log_dirichlet_density` (validated). Absent col ⇒ cell 0.
7. `draw_categorical_log`: Z=logSumExp(logW); u=rng(); for i {u-=exp(logW[i]-Z); if u<=0 return i}; return last.
8. reassign arm: logW[g]=ln(w_g)+f[g]; per swept col (build_msa order, subsample filter) set class = draw;
   deterministic accept; logHR=(Δll+Δprior); update cur_ll AND cur_prior.
9. weight arm: post[g]=δ+n_g (full-G); w=sample_dirichlet(post); deterministic accept; new_ll UNCHANGED;
   logHR=Δprior; update cur_prior only.
10. Selection-pool: term-op axis order == TS termOps declaration; pool by presence.
11. sampleInitial: EMPTY class map (all cell 0 via default) + EXACTLY-uniform weights 1/G; NO rng at init.

## Must-fix landmines (adversarial)
- **EXPLICIT-z, NOT marginalised** — cur_ll = `Σ_c f_c(z_c)`, never `Σ_g logSumExp(ln w_g + f_c(g))`. The
  logSumExp lives ONLY inside the reassign full-conditional. Marginalising z away breaks the conjugate
  weight Gibbs + changes the target. z is a first-class sampled slot.
- **reported-logHR grouping** — kind:'gibbs' records `opLogHR + (newLL−curLL) + (newPrior−curPrior)` yet
  accepts deterministically (no accept rng). reassign reports Δll+Δprior (Δll from the override sum, UNLIKE
  neGibbs); weight reports Δprior (Δll=0).
- **reassign rng** — EXACTLY 1 rng/swept-col via draw_categorical_log, even at G=1 (u=rng(); u-=1<0 ⇒ 0 but
  STILL consumed). NON-STRICT `u<=0`, last-index fallback. Distinct from triad_traceback strict-`<`.
- **subsample rng** — filter `subsample>=1 || rng()<subsample` SHORT-CIRCUITS at ≥1 (ZERO filter rng, the
  default). At <1: 1 rng/col over ALL columns (build_msa order) in a FIRST pass, THEN categorical draws for
  survivors — the two passes NOT interleaved. Strict `<`.
- **weightGibbs rng** — sample_dirichlet draws sample_gamma per cell g=0..G-1 ascending INCLUDING zero-count
  cells (do NOT skip empties). sample_gamma = Marsaglia-Tsang (gtr.ts:40-65): shape<1 draws boosting u FIRST
  (max(1e-300,rng())) then recurse shape+1; shape≥1 Box-Muller COS, u1 before u2, 3 rng/accepted iter, re-draw
  all on rejection.
- **build_msa column order == TS BuildMSA** (the reassign sweep is order-sensitive). Verify the 2026-09-25
  child-order fix made them match (Tier-A pin) — the engine.rs:135 comment still WARNS.
- **coord-key byte-identity + leaf names** — canonicalizeTree sorts leaves by NAME primary; names don't reach
  the engine today ⇒ thread leaf names (or a precomputed canonical-id map) or every column_coords_key diverges.
- **omegaBlockSizes FULL length-G incl. zeros** (NOT catBlockSizes occupied-only) — the Dir posterior needs
  δ+n over ALL G; absent col counts as cell 0.
- **cur_ll SOURCE** — site_omega Some ⇒ logSub from the override sum; treeScale/branchSlide rebuild the
  ColumnLLCache (branch_length_signature) before the next reassign.
- **op codes** ABOVE the current max (mutsel kappaSlide=64); init writes empty map + uniform weights, no rng.

## Coord-key architecture — RESOLVED (2026-09-30 investigation)

Empirical probe on codon4: `canonicalizeTree(tree, root, leafNames?)` sorts leaves by NAME when names are
present (`buildClusterContext` passes `history.nodeName?.nodeToName`), else by node-id. For the codon
fixtures the Newick leaf order == name-alphabetical (A=id0, B=1, C=3, D=5 ⇒ id-rank == name-rank), so
`canonicalizeTree` gives **byte-identical canonical ids WITH or WITHOUT names**, and `columnCoordsKey`
byte-matches both ways (verified: `K7,1.0,2.0,…` identical).

Implications for the port:
- **Do NOT add a names field to `HistoryData`** (it has many consumers). Thread leaf names as a SCOPED
  optional wasm arg (`leaf_names_json`, a `[[node_id, name]]` list or an ordered name list), consumed ONLY
  to build the site-omega canonicalization when `site_omega` is Some. Empty ⇒ id-based canonicalization ⇒
  byte-identical to the pre-site-omega engine for every other run.
- **Faithfulness**: a real MSA input whose file order ≠ name-alphabetical would make TS (name-order) and an
  id-based engine DIVERGE. So the port MUST pass the leaf names (name-order canonicalization) to be faithful
  for arbitrary input — the gate fixtures merely happen to coincide. Inc-A gate MUST include a fixture where
  Newick/id order ≠ name order (e.g. leaves named Z,A on `(Z,A)`) to prove the name-based path, NOT just the
  coinciding codon fixtures (else the gate is vacuous on the names channel — the same live-default lesson as
  MutSel's uniform-φ).
- Port `canonicalize_tree` (id-sort OR name-sort leaves → 1..L → post-order internal) + `column_coords_key`
  (per (node,seqPos): node→canonId, drop no-id, sort ASCENDING by canonId, emit `K<count>` then `,id.pos`).

## Inc-A: SHIPPED bit-identical (0.00e+0). Inc-B execution map (analyzed 2026-09-30)

Inc-A done: coord-key subsystem (c039990e) + ω-mixture value gate (ca015201) — `site_omega_logsub_from_data`
+ `engine_column_coords_keys`/`engine_site_omega_logsub` wasm exports.  `draw_categorical_log` helper landed
(reassign-Gibbs rng crux, cargo-tested).

Inc-B splits into **B/1 (resident + override cur_ll, no Gibbs)** then **B/2 (the two Gibbs arms)**:
- **B/1:** `SiteOmegaResident` (grid_omegas/kappa/codon_freqs/normalize fixed; `z_map: FxHashMap<String,usize>`
  coord-key→cell; `weights: Vec<f64>`; delta; leaf_names; w_reassign/w_weight/subsample) + a
  `SubFactor::SiteOmega(&SiteOmegaResident)` enum variant whose `engine_likelihood`/log_sub dispatch computes
  the per-column mixture reading the z-map (recompute grids + coord-keys per eval — the ColumnLLCache is
  Phase-2 perf, bit-identical either way).  Route the CORE-MOVE cur_ll sites (SubFactor::Folded at engine.rs
  ~10263/10408/10621/10826 — the treeScale/branchSlide/param `*cur_ll = engine_likelihood(...)` arms) through
  a `sub_factor_for(site_omega, q, pi, mix)` helper (SiteOmega when active, else Folded).  ::new cur_ll init +
  EngineState field + wire (`site_omega_json`) + parse + engine_move_chain param + wasm arg.  Gate: treeScale+
  branchSlide chain (empty z ⇒ single-Q GY94(grid[0])) vs runMCMC {codonSiteOmegaPrior} no-Gibbs — validates
  the override-sourced cur_ll + ColumnLLCache-rebuild-on-branchSlide plumbing.
- **B/2:** ⚠ **logHR SPEC (verified in mcmc-runner.ts:4503/4519-4520):** a term-operator gibbs does NOT
  report 0 — the runner sets `p.logHR = logAccept = opLogHR + (newLL−currentLL) + (newPrior−currentPrior)`
  (opLogHR=0), and `kernelAccept` returns `p.logHR ?? 0` = that logAccept, deterministic-accept. So BOTH
  gibbs arms report `Δll + Δprior` in the trace ⇒ the engine MUST track the site-ω prior term:
  `prior_site_omega = log_dirichlet_density(w; δ) + Σ_g n_g·ln w_g` (n=omega_block_sizes(z), full-G, skip
  n_g==0) — folded into `cur_prior` at `::new` AND `engine_prior`.
  - reassignGibbs arm (code >64): `logW0=weights.map(ln)`; sweep = ctx.msa filtered by subsample
    [subsample≥1 ⇒ NO filter rng; <1 ⇒ 1 rng/col over ALL columns in build_msa order, strict `<`]; per swept col
    `logW[g]=logW0[g]+f[g]`, `z_map[key]=draw_categorical_log(logW,rng)` [1 rng/col]; deterministic accept;
    `new_ll = override sub with new z` (indel unchanged), `new_prior = site-ω prior with new z`;
    report log_hr = (new_ll−cur_ll)+(new_prior−cur_prior); update cur_ll, cur_prior, z_map.
  - weightGibbs arm: n=omega_block_sizes full-G; post=δ+n; `weights=sample_dirichlet(post,rng)` [reuse
    block_gibbs::sample_dirichlet, GTR-validated]; det accept; `new_ll = cur_ll` (weights don't enter the
    sub override — Δll=0); `new_prior = site-ω prior with new w`; report log_hr = (new_prior−cur_prior);
    update cur_prior, weights.
  - + term_axes (codes, order reassign-then-weight) + `final_site_omega`.
  NB the reassign draw reads the CURRENT weights (logW0=ln w) ⇒ order-sensitive: the engine's resident
  weights (updated by weightGibbs) must be live when reassign fires.  Need a Rust `log_dirichlet_density`
  (check block_gibbs.rs / holmes_rubin.rs; else port `logDirichletDensity` from gtr.ts — lgamma-based).
  Gate §A0-CodonSiteω-C: treeScale+branchSlide+reassignGibbs+weightGibbs vs runMCMC {codonSiteOmegaPrior},
  0 sel/accept mismatch (gibbs always accept), maxHRΔ=0.00e+0, final z-map+weights+BL bit-identical,
  non-vacuity (ω=2 cell occupied, weights≠uniform).

## Status: COMPLETE — Inc-A + Inc-B/1b + Inc-B/2 + Inc-C SHIPPED, all 0.00e+0.
- **Inc-B/2 + Inc-C SHIPPED** (2026-09-30): both Gibbs arms (reassignGibbs code 65, weightGibbs code 66)
  + the site-ω prior tracking + helpers `omega_block_sizes` / `site_omega_log_prior` (Dirichlet(δ) +
  Σ n_g·ln w_g, `dln`) / `site_omega_reassign_sweep` (two-phase subsample-filter rng → per-column
  `draw_categorical_log` over `ln w_g + f_c(g)`). Both arms report `Δll+Δprior` (a term-op gibbs is NOT
  logHR-0 — the runner sets `p.logHR=logAccept`). weightGibbs reuses `block_gibbs::sample_dirichlet`
  (GTR-validated). Gate `§A0-CodonSiteω-C`: treeScale+branchSlide+reassignGibbs+weightGibbs vs runMCMC
  {codonSiteOmegaPrior} on codon-4/6/8 — **0 sel/accept mismatch, maxHRΔ=0, final z-map + weights +
  branch lengths bit-identical (zMismatch=0, maxWΔ=0, maxBLΔ=0)**; non-vacuous (reassign+weight fire, z
  populated, weights off uniform; codon-4/8 show 2-3 distinct grid cells). + a `reassignSubsample=0.5`
  variant (the two-phase filter rng path) bit-identical. Full engine-logsub-parity suite green (371/371);
  byte-neutral. **The codon-site-ω FUBAR mixture is COMPLETE in the engine.**
- **Adversarial review (fork, 2026-09-30): NO bit-breaking findings.** Three gaps; outcome:
  - **Finding 1 (obs-table) — RESOLVED.** `site_omega_log_sub_h` + `site_omega_reassign_sweep` hardcoded
    `ObsTable::default()` (a real inconsistency vs GY94/RASER/MutSel, which thread the resident obs-table).
    FIXED: both now take `obs_table: &ObsTable`, threaded from the `SubFactor::SiteOmega` arm (engine_likelihood's
    `table`) + the reassign arm (resident `obs_table`); value-gate entries pass `&ObsTable::default()`.
    Byte-neutral for plain 61-codon (default per-state broadcast), correct for codon IUPAC ambiguity (CSR).
  - **Finding 2 (co-occurrence not gated) — DEFERRED-BY-NAME.** `--sample-site-omega + --sample-indel`
    (indel ops selected before site-ω) and Mode-2 + site-ω are ungated — the SAME unverified-co-occurrence
    status as GY94/RASER/MutSel (a cross-cutting subst-owner test-completeness item, not codon-site-ω-specific).
  - **Finding 3 (grid G≠4 init) — DEFERRED-BY-NAME (low-risk).** The gate uses `defaultOmegaGrid(4)` (weights
    `1/4` exact). For G=3 the `1/G` init relies on serde float_roundtrip preserving TS's `1/3` bits (the weights
    are WIRE-passed, not engine-computed — the engine never recomputes `1/G`), already proven by
    [[serde-json-float-roundtrip]]; a G=3 value-gate variant is a future-CLI test-completeness add.
  - Perf note (not correctness): the reassign arm double-peels (sweep peels all G cells for `f_c(g)`, then
    `engine_likelihood` re-peels the assigned cells for `new_ll`) — bit-identical; a Phase-2 memo could return
    `new_ll` from the sweep.
- **Inc-B/1b SHIPPED** (2026-09-30): `SiteOmegaResident` + `SubFactor::SiteOmega(&SiteOmegaResident)` +
  `sub_factor_core(site_omega,q,pi,mix)` helper; `EngineState.site_omega` field + `::new` param (5-owner
  mutual-exclusion + fixed-alignment guard [blocks align/topology incl. Mode-2 dated-topo + sub.mix must be
  trivial] + cur_ll init branch); `apply_score_accept` routes new_ll through `sub_factor_core` (treeScale/
  branchSlide); `engine_move_chain`/`engine_handle_new` gained a trailing `site_omega_json` wasm arg (empty
  ⇒ None ⇒ Folded ⇒ byte-identical) + `parse_site_omega_json`; `final_site_omega` (sorted z-map + weights)
  on `MoveChainOut`. TS: threaded the trailing `''` through all 54 `engine_move_chain!` + 1 `engine_handle_new!`
  calls + 20 typed decls (+ the bench). Gate `§A0-CodonSiteω-B/1b`: treeScale+branchSlide chain (z frozen
  empty ⇒ single-Q GY94(grid[0])) vs runMCMC {codonSiteOmegaPrior, reassignWeight:0, weightUpdateWeight:0} —
  0 sel/accept mismatch, **maxHRΔ=maxBLΔ=0.00e+0** on codon-4/6/8. Byte-neutral (existing gates unchanged).
## (Original Inc-A plan below — superseded by the SHIPPED note above.)
the `canonicalize_tree` + `column_coords_key` Rust port + `leaf_names_json` scoped arg + an `engine_column_coords_keys`
wasm export + a byte-match value gate (incl. a name-order≠id-order fixture) + the build_msa-column-order pin.
