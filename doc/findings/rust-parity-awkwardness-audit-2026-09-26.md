# Rust-port TS-parity awkwardness audit (2026-09-26)

Consolidated review of where `rust/src/` is shaped by bit-for-bit TypeScript parity
rather than by natural-Rust performance, and what a native-Rust rebase (P3) would
recover. Scope: `engine.rs`, `tree.rs`, `rng.rs`, `gamma.rs`, `block_gibbs.rs`,
`math.rs`, `matexp.rs`, `holmes_rubin.rs`, `felsenstein.rs`, `felsenstein_probspace.rs`,
`smide*.rs`, `wasm_api.rs`, `Cargo.toml`.

Companion context: `doc/plans/rust-port.md` §5/§15, `doc/proposals/incremental-subst-clv.md`,
memories `[[probspace-dp-conversion]]`, `[[serde-json-float-roundtrip]]`,
`[[rust-port-child-order-byte-identity]]`, `[[alert-when-bit-match-forces-perf-regression]]`.

---

## 1. Executive summary

The Rust port is a **deliberate bit-for-bit shadow of the TypeScript spec**, not an
independent native engine. A large fraction of the crate's shape — summation order,
numeric-space choices, RNG, JSON marshalling, per-cell scratch allocation, traceback
build direction — exists *only* to reproduce TS's exact f64 bits so the
`engine-logsub-parity` / chain-parity / resume goldens hold at `0.00e+0` or ~`1e-13`.
This was the correct call for validating the port (TS is the definitive reference,
per CLAUDE.md), but it leaves measurable native performance on the table.

**Where parity most hurts native Rust performance (headline risks):**

1. **The carried-CLV attachment scorer (`score_edge`)** — the D3 likelihood-weighted
   attach policy, which is the **CLI/production default topology mover's per-candidate
   cost**. It rebuilds `h'` + re-peels + re-`build_msa` per candidate edge (no
   incremental CLV cache), and assembles the peel in a **mixed log/prob numeric space**
   with exp↔ln round-trips at every seam, purely to match which TS primitive produced
   each intermediate. This is the single largest un-taken perf lever on the default path.
2. **The align/realign SMIDE Forward runs in LOG space** (`SmideForwardMatrix::new_blocky`)
   with ~36 transcendentals per DP cell, even though **TS production already moved to the
   transcendental-free probspace kernel** — so this is a perf cost with *no* parity benefit
   (probspace would match TS *tighter* and run 1.9–8.8× faster).
3. **Felsenstein probspace CLV combine is a fixed-order scalar dot product** that forbids
   the column-batched gemm / SIMD reduction — and Felsenstein is ~64% of an SPR realign.
   Byte-identity (`0.00e+0`) is what blocks the reassociating matmul.
4. **Whole-History deep-clone per surgery op** (immutable-return contract) + **O(n²)
   traceback front-inserts** + **O(V²) `delete_branch` rescans** + **per-cell/per-node
   heap-Vec churn** throughout the move machinery.
5. **The det-math / MT19937 / JSON-boundary substrate** exists solely to drag JS onto one
   libm and one RNG byte-stream; a native CLI deletes all of it.

Two independent perf levers need **no TS change and no re-baseline** (pure alloc/loop
hygiene, bit-neutral): scratch pooling and push-then-reverse tracebacks. The
numeric-space / summation-order / RNG / matmul levers all require a coordinated
TS+Rust change and golden re-baseline, and several touch sampled state.

---

## 2. Ranked HIGH / MEDIUM findings

| Sev | File:line | Construct | Kind | Perf cost | Re-baseline to fix |
|---|---|---|---|---|---|
| **H** | engine.rs:4028/4114/4196 | `score_edge` carried-CLV scorer: mixed log/prob space, per-primitive space matching, exp↔ln at seams | both | log pull-ups = A²·exp+A·ln per col per candidate edge (vs one matvec); dead off-block `exp(−∞)` cells under +Γ (O(C²A²)) | Single-space (all-probspace) fused peel; re-baseline D3 `engine_carried_clv_score_edge` from 0.00e+0 → ~1e-12. **Touches sampled state** (attach selection). Med–high |
| **H** | engine.rs:4391 / tree.rs | `score_edge` per-candidate `build_carried_hprime` (clone-chain + O(V²) delete/merge) + `build_msa` + fresh scratch; no incremental CLV cache | perf | dominant per-move cost of the DEFAULT topology mover; full History clone-chain + BuildMSA + scratch per candidate edge | Keep contracted T′ up/down CLVs resident, combine incrementally per edge (deferred item in incremental-subst-clv.md). Re-validate every attach-selection + resume gate. High |
| **H** | engine.rs:1267 + smide.rs:152 | align/realign uses LOG-space `SmideForwardMatrix::new_blocky` while **TS production is probspace** | perf | ~36 transcendentals/DP cell over full Lx×Ly, rebuilt for reverse density; 1.9–8.8× slower than probspace; per align + realigning-topology move | Route align_nodes/log_align_nodes_prob through in-crate `build_probspace_forward_matrix` (add `get_log_f` reader). **No TS change** (TS already probspace). ~1e-13 shift; maybe ULP re-baseline of 2 logHR goldens. Med |
| **H** | felsenstein_probspace.rs:189/310/447 | CLV combine / pull-up / up-down as strict left-to-right scalar mul-add | both | forbids column-batched gemm / BLAS / SIMD; Felsenstein ≈64% of an SPR realign — largest blocked lever on the production likelihood | Column-batched gemm; relax `felsenstein-updown-rust-parity`/`reattach-wholetree-peel` from byte-eq to ~1e-12, accept Rust reduction order. **Weakens the exact audit chain** — deliberate call. Med–high |
| **H** | wasm_api.rs:69 | 22 `det_*` scalar-transcendental WASM exports (the "WASM-everywhere" determinism substrate; 806 TS call sites) | both | every chain transcendental on TS = a JS→WASM FFI scalar crossing; forbids Rust ports from using SIMD/sleef/approx | Native-Rust CLI deletes the whole shim (inline f64). Shim must stay while TS runs the chain. Low to delete on native path |
| **M** | engine.rs:5179 | per-move fresh 624-word MT19937 seeded from one parent draw (7 sites) | both | 624-iter seed loop + ~5 KB alloc per align/topology move, discarded | Thread one splittable/counter rng; drop per-move fork on BOTH sides. Reshapes every downstream draw ⇒ flag-day, invalidates all selection/accept/resume gates. **Touches sampled state.** High |
| **M** | engine.rs:552 | `log_sub_history_mix` recomputes `yang_gamma_rates` (Lanczos+NR) + fresh `Vec<MixtureBlock>` every eval | both | K-entry gamma solve + heap Vec per full-target eval under a mixture | Memoize blocks on (α,K,p_inv), invalidate on accepted slide. Bit-identical, no TS change. **Safe.** Low |
| **M** | engine.rs:4400 | `score_edge` per-edge fresh scratch (Felsenstein/up-down scratch, down/restatp, x, `res` map, `terms`) | perf | 4–6 fresh Vecs + per-column FxHashMap/Vec per candidate edge | Hoist reusable scratch into `CarriedClvScorer`, `.clear()` per edge. Bit-identical, no TS change. **Safe.** Low–med |
| **M** | holmes_rubin.rs:526 | `column_eig_contribs` materializes `Vec<BranchContrib>` (2× A-Vec each) + `order` Vec to match TS Map-insertion accumulation | both | struct + 2 A-Vecs + `order` Vec per branch per column per class in GTR E-step | Accumulate straight into reused per-class gtot buffer (single-class path already does). E-step is only round-off-equal anyway ⇒ order buys nothing. No TS change. **Safe** (round-off). Low |
| **M** | holmes_rubin.rs:193 | inside/outside allocate fresh A-Vecs + `.clone()` children per node visit | both | ~5 A-Vecs + 1–2 Vec clones per node per column per class in the heaviest move | Hoist row buffers + children list into reusable scratch, index children. No numeric effect, no TS change. **Safe.** Low–med |
| **M** | math.rs:27 | `log_sum_exp` two-pass max + strict left-to-right libm-exp fold; most-called helper | both | per-element libm exp + order lock blocks vectorized-exp + pairwise/SIMD reduce | Fuse vectorized-exp + pairwise reduce; swap TS detmath exp + reduce→pairwise, re-baseline every logHR/likelihood golden. High risk (every gate). Probspace already dodged the hottest paths. |
| **M** | math.rs:73 / engine.rs:3600 | `log_hypergeom_2f1` builds a `Vec` then `log_sum_exp`; per gap region | both | heap Vec (up to hundreds) alloc/free per gap region in realign scoring | Thread a reusable scratch `&mut Vec<f64>` — bit-identity preserved, **no golden re-baseline**. Avoid running-fold (that reorders). **Safe.** Low |
| **M** | block_gibbs.rs:21/53 | two near-identical Marsaglia-Tsang gamma samplers (clamped vs unclamped) + cos-only Box-Muller; distinct only by rng budget | non-idiomatic | code dup; per-normal libm cos + discarded sin companion; GTR-move-only (not hot) | Unify the TWO TS samplers (gtr.ts + block-gibbs.ts) to one convention first, re-baseline GTR/Dirichlet traces. **Touches sampled state** (rng stream). Med |
| **M** | rng.rs:80 | hand-ported MT19937, `random()` = 32-bit-resolution f64 (npm `mersennetwister` compat) | non-idiomatic | none (quality/idiom lock, not throughput) | Modern PRNG + 53-bit draws ⇒ re-baseline EVERY seeded trace/golden/SBC/DB + ledger bit-exact re-run contract. Very high. **Leave as-is.** |
| **M** | engine.rs:1239/1424/2653/2690 | O(n²) `Vec::insert(0,·)` traceback front-prepend (smide/gap/triad/restore) | both | O(L²) element shifts per traceback (hundreds of residues) per realign move | push + `reverse()` once. Bit-identical, no TS change (linear-space base already does this). **Safe.** Low |
| **M** | engine.rs:3402 | History deep-clone per surgery op (add/split/merge + reject-path clones) | both | clones 5 FxHashMaps incl. per-node seq + per-branch pairwise vecs; cascades per candidate | Mutate one owned History with undo log, or Rc/Cow-shared slots. No numeric parity change. Mechanical-but-broad; validate via resume-invariance + move-parity. Med–high |
| **M** | engine.rs:184 | `build_msa` per-column linear scan of `post` + FxHashMap cursors | both | O(N·L_msa) scan + hash lookup per cursor step; per logSub / PSWM / candidate | `Vec`-index by dense node id; track next-insertion node incrementally. Identical, no TS change. **Safe.** Low–med |
| **M** | engine.rs:3450 | `compose_pairwise` nested-loop join (O(\|a_lm\|·\|a_mn\|)) | perf | quadratic in alignment length; per merge/candidate | Build `FxHashMap<mPos→nPos>` once, single pass. Bit-neutral, no TS change. **Safe.** Low |
| **M** | engine.rs:2405 + tree.rs:28 | `delete_branch` BFS rescans entire `tree` set per node; `degree()` rescans all branches | perf | O(V·E)≈O(V²) per delete (and per degree); compounds in merge/build_carried_hprime | Build node→neighbours adjacency once (reuse Directed adjacency); traverse O(V+E). Identical, no TS change. **Safe.** Med |
| **M** | engine.rs:283/966 | directed_topology/postorder rebuilt ~4× per logSub (each sorts branches+adjacency) | both | O(E log E + Σ deg log deg) ×4 per logSub + fresh maps/vecs | Compute Directed+postorder ONCE per History root, thread into build_msa AND build_felsenstein_params. **The ascending sort itself is correctness-required — keep it.** Bit-neutral. **Safe.** Low |
| **M** | engine.rs:1412/2652 | gap/triad traceback `logt[..].exp().ln()` round-trip | both | 2 redundant transcendentals per gap-cell in a per-residue loop | Use `logt[..]` directly; **requires TS-side change** (drop exp round-trip in `initGapTracebackState`) to keep bits. ~1 ULP; re-run sample-path gates. Med, low reward |
| **M** | engine.rs:296/402 + felsenstein_probspace.rs:52 + matexp.rs:101 | exp→ln→exp round trip: `log_exp_at` = ln(max(exp(Qt),0)) stored as log, then re-exp'd for the probspace kernel | both | per branch per eval: 2·A² wasted transcendentals (800/branch at A=20) whose only effect is a ULP round trip; probspace is the sole consumer here | Give `ReversibleExp` a `prob_exp_at` returning `max(exp(Qt),0)` straight to the probspace kernel; TS drops the `.map(ln)`/`flatProbExp` round trip. Keep log-space `contentKeyedEdgePeel` reference bit-identical; re-baseline 2 logHR/logSub goldens at ULP. Med |
| **M** | felsenstein_probspace.rs:164 + felsenstein.rs:186 | membership test: probspace linear-scans `column_nodes` (O(N²) total); log-space allocs a per-column `HashSet` | perf | O(N²) int compares (probspace, production prune path) / HashSet alloc+inserts per column (log) | Reused `Vec<bool>`/bitset in scratch: O(1) test, alloc-free, unifies both files. Bit-neutral, no TS change. **Safe.** Low |
| **M** | matexp.rs:101 | `log_exp_at` "BIT-IDENTICAL" claim is **wasm-libm-specific** | non-idiomatic | none (perf win); latent parity assumption | On NATIVE target `f64::ln`/`.exp()` bind system libm ⇒ P0.3 bit-identity silently degrades to machine-precision, native goldens diverge from wasm/TS. Vendor the `libm` crate everywhere (wasm==native==one libm) OR fork native goldens. Med–high |

---

## 3. Re-baseline strategy (by theme)

### Theme A — Run the whole carried-CLV / align peel in ONE numeric space
**Findings:** engine.rs:4028/4114/4196 (score_edge mixed space), engine.rs:1267+smide.rs:152
(log-space align Forward), engine.rs:296/felsenstein_probspace.rs:52/matexp.rs:101
(exp→ln→exp branch-matrix round trip).

- **Rust:** peel/score entirely in rescaled probability space — pendant/half/x pull-ups
  become plain matmuls, root combine a dot product, zero per-cell logSumExp; feed the
  probspace kernel `max(exp(Qt),0)` directly (`prob_exp_at`), skipping the log detour;
  add a `get_log_f` reader to `ProbspaceForwardMatrix` and point the align tracebacks at it.
- **TS:** align path is **already probspace** (no change). For `score_edge`, re-express
  `makeCarriedCLVScorer.scoreEdge` and `carried-clv.ts pullUp`/combine in a single space;
  drop the `precomputeFelsensteinParams` probspace `.map(ln)`/`flatProbExp` round trip.
- **Parity revalidation:** re-baseline `engine_carried_clv_score_edge` from `0.00e+0` →
  ~1e-12 (the per-edge fallback already tolerates ~1e-9); the 2 logHR goldens
  (branch-length-migration / attachment-proposal) at ULP; keep the log-space
  `contentKeyedEdgePeel` reference byte-identical.
- **Upside:** large — kills ~36 transcendentals/cell on the align hot path (1.9–8.8×),
  removes per-column log↔prob crossings on the DEFAULT attach scorer, removes 2·A²
  wasted transcendentals/branch.
- **Safety:** **Touches sampled state** for score_edge (attach selection; measure-zero
  flip risk in `pickProportionalLog`) — adversarial-review-gated. The align-Forward
  switch is lower risk (TS already there). Gated per `[[alert-when-bit-match-forces-perf-regression]]`.

### Theme B — Incremental carried-CLV combine (kill the per-candidate rebuild)
**Findings:** engine.rs:4391 (per-edge build_carried_hprime + build_msa + re-peel),
engine.rs:3402 (History deep-clone per surgery), engine.rs:2405 (O(V²) delete_branch),
engine.rs:3450 (compose_pairwise), engine.rs:184 (build_msa scan).

- **Rust:** keep contracted T′ up/down CLVs resident (edge-independent) and combine
  incrementally per candidate edge instead of reconstructing `h'` + re-peeling; mutate one
  owned History with an undo log (or Rc/Cow slots); node→neighbours adjacency once; hash
  join for compose; dense-`Vec` cursors + incremental next-insertion in build_msa.
- **TS:** give TS the same incremental combine so the audit-parity gate still holds to ULP.
- **Parity revalidation:** every attach-selection parity gate + resume-safety goldens.
- **Upside:** removes the dominant per-move cost of the production topology mover.
- **Safety:** **DB-critical, touches sampled state** — this is the deferred
  incremental-subst-clv.md work; do it on both tiers together, adversarial-gated.

### Theme C — Let Felsenstein / linear-algebra reductions vectorize
**Findings:** felsenstein_probspace.rs:189 (CLV combine fixed order), holmes_rubin.rs:366
(O(A⁴) VGV quad-nest), math.rs:27 (log_sum_exp order), engine.rs:635 (equilibrium_rate order).

- **Rust:** column-batched gemm (nalgebra/BLAS) for the CLV combine; two gemms for
  VGV = U·G·Uᵀ (O(A³) not O(A⁴)); pairwise/SIMD reductions for the dot products.
- **TS:** match TS's reduction to whatever Rust chooses and re-baseline, OR accept Rust as
  the reference for that summation order.
- **Parity revalidation:** relax `felsenstein-updown-rust-parity` / `reattach-wholetree-peel`
  from byte-equality to ~1e-12; the HR E-step is *already* only round-off-equal (different
  eigensolver) so VGV/log_sum_exp reordering there costs nothing new.
- **Upside:** Felsenstein is ~64% of an SPR realign — the largest blocked lever; VGV matters
  for codon-GTR (A=61 ⇒ 1.4e7 → O(A³)).
- **Safety:** the HR-side reordering is **safe** (already round-off). The production
  Felsenstein combine **weakens the exact TS→Rust audit chain** — deliberate call, not silent.

### Theme D — Drop the MT19937 byte-compat RNG (once TS is the follower)
**Findings:** rng.rs:6/42/80, engine.rs:5179 (per-move fork), block_gibbs.rs:21/53 +
engine.rs:3874/3885 (twin Box-Muller normals).

- **Rust:** one modern PRNG (`rand`/SmallRng, 53-bit) + one Gaussian sampler + one chain
  stream (no per-move 624-word fork).
- **TS:** swap the RNG and unify `standardNormal`/`sampleNormal` + the two gamma samplers.
- **Parity revalidation:** re-baseline EVERY seeded trace/golden/SBC/DB fixture project-wide,
  plus the ledger's bit-exact re-run verification (MTState checkpoint is contractually tied
  to this generator).
- **Upside:** modest throughput (RNG is not hot; the per-move fork alloc is the only real cost).
- **Safety:** **Deep parity lock-in, touches all sampled state.** Only removable once the
  project accepts native-Rust as authoritative and abandons TS-trajectory bit-identity.
  **Do NOT change while TS is the spec** — this is the flag-day of last resort.

### Theme E — Replace the JSON boundary + det-math shim with a native engine
**Findings:** wasm_api.rs:69 (det_* exports), engine.rs:90 (History::from_data per-call
clone), Cargo.toml:30 (serde_json float_roundtrip), the per-kernel `*_json` entry points.

- **Rust:** hold History + params resident as native structs across the run (the
  `EngineHandle`/`engine_move_chain` design already approximates this); the per-kernel
  `*_json` functions are test-only scaffolding a native CLI drops; inline `f64` transcendentals.
- **TS:** none — the `*_json` gates can stay as the parity ABI; det-math stays as long as TS
  runs the chain (it genuinely needs cross-engine determinism).
- **Parity revalidation:** near-zero — no production code depends on the per-kernel JSON path.
- **Upside:** deletes JSON parse + FxHashMap rebuild + seq/pairwise clone per call; deletes
  806 JS→WASM scalar transcendental crossings; `float_roundtrip` becomes unneeded.
- **Safety:** **Safe / pure infra** for the native path. **Caveat (matexp.rs:101):** on a
  native build `f64::ln` binds *system* libm, so the P0.3 wasm bit-identity degrades to
  machine-precision — either vendor the `libm` crate everywhere (wasm==native==one libm) or
  maintain native-target goldens separately. This is the one real decision buried in "just
  delete the shim."

### Theme F — Pure alloc/loop hygiene (no TS change, no re-baseline) — DO THESE FIRST
**Findings:** engine.rs:1239/1424/2653/2690 & smide.rs:152 (traceback front-insert + per-cell
scratch), engine.rs:4400 (score_edge scratch pooling), engine.rs:552 (mixture-block memo),
math.rs:73 (2F1 scratch Vec), holmes_rubin.rs:193/526 (E-step scratch), felsenstein_probspace.rs:164
& felsenstein.rs:186 (membership bitset), engine.rs:283 (build Directed/postorder once),
engine.rs:1500 (paths keyed map), holmes_rubin.rs:781 (dedupe log_sum_exp), rng.rs:42
(collapse JS split-multiply — provably bit-identical).

- **Rust only.** Bit-neutral (same arithmetic, same order, same rng draws).
- **TS:** none. **Parity:** existing gates at existing tolerances.
- **Upside:** removes O(L²) traceback shifts, per-cell/per-node heap churn, O(V²) rescans
  turned O(V+E), quadratic joins, ~4× redundant topology rebuilds, per-eval gamma-rate solves.
- **Safety:** **fully safe — pure perf.** Highest value-to-risk ratio in the audit.

---

## 4. Keep as-is (not worth re-baselining)

- **Child-order ascending canonical sort** (tree.rs:76/84) — **correctness-required on
  both tiers** (the 2026-09-25 determinism fix; resume-safety). Only the *redundant
  rebuild* is a perf item (Theme F), never the sort itself.
- **MT19937 byte-compat RNG** (rng.rs) — load-bearing for the entire "bit-identical to
  runMCMC" thesis + the ledger re-run contract. Do not touch while TS is the spec.
- **Distinct traceback rng conventions** (subtract-from-r STRICT `<` vs forward-accumulate
  `r <= acc`; the unconditional gap-leg draw; the binary `rng()<pK0`) — genuine MT19937
  stream constraints; changing any desyncs vs TS. Keep unless the whole traceback family is
  rewritten together on both tiers.
- **serde_json `float_roundtrip`** (Cargo.toml) — harmless to keep; only signals the JSON
  boundary exists. Disappears naturally with a native engine.
- **Asymmetric √π floors** (holmes_rubin.rs:346) — code smell but harmless; matches TS's
  exact NaN-avoidance placement. Flag only.
- **GTR/Dirichlet/uniformization order pins** (block_gibbs.rs:179/257, engine.rs:635) —
  tiny vectors (A≤20), GTR-move-only, negligible. Fold into Theme C only if consolidating.
- **`inv_reg_lower_inc_gamma` bisection** (gamma.rs:100) & **Lanczos log_gamma** (gamma.rs:10)
  — rebuild-time (α change), not per-move; low payoff. Leave unless consolidating special
  functions project-wide.
- **rng.rs:42 JS split-multiply** — trivially collapsible and provably bit-identical, so
  technically Theme F, but harmless as documentation of JS provenance.

---

## 5. Recommended sequencing

1. **Theme F (pure hygiene) — now, no gate risk.** Scratch pooling, push-then-reverse
   tracebacks, membership bitset, build-topology-once, adjacency for delete_branch, hash-join
   compose, mixture-block memo, dense-Vec build_msa cursors, dedupe log_sum_exp. All
   bit-neutral, no re-baseline. Biggest safe win, especially the `score_edge` scratch pooling
   and traceback O(L²)→O(L).
2. **Theme A align-Forward → probspace — next.** TS is already probspace, so this is the
   rare case where matching TS *improves* both speed and parity tightness; only a possible
   ULP re-baseline of 2 logHR goldens. High payoff on the realign hot path.
3. **Theme A score_edge single-space + Theme C Felsenstein vectorize — coordinated,
   adversarial-gated.** These touch the production likelihood / default attach selection and
   weaken byte-equality to machine-precision; do them together with the D3 + peel gates
   re-baselined, surfacing the bit-match-vs-perf tradeoff explicitly.
4. **Theme B incremental carried-CLV combine — the big one, DB-critical.** The deferred
   incremental-subst-clv.md work; both tiers together, every attach + resume gate re-run.
5. **Theme E native engine (P3) — deletes the JSON + det-math substrate.** Decide the
   libm question (vendor `libm` crate everywhere vs per-target goldens) before, not after.
6. **Theme D RNG flag-day — last, and only if native-Rust becomes authoritative.** Abandons
   TS-trajectory bit-identity; do not attempt while TS is the definitive spec.

---

## 6. Phase-2 MANDATE: remove TS-parity-artifact round-trips + baked-in weirdnesses (Ian, 2026-09-28)

Explicit standing scope for Phase 2 (re-baseline; TS follows Rust): **remove the awkward
constructs we deliberately KEPT during Phase-1 solely to stay bit-identical to TS** — once Phase 2
re-baselines both tiers together, simplify them. These are numerically-equivalent detours that add
cost / obscure intent and only exist because Phase-1 forbade any discrepancy, however cosmetic.

Concrete instances noticed during the port (extend as more surface):
- **log→exp(→log) round-trips.** e.g. building a LOG transition matrix (`logExpMatrixBlocks` /
  `ln(max(exp,0))`) and then EXP-ing it straight back in a prob-space pullUp (`pullUpLogViaProb`),
  or any `Util.log` immediately consumed by an `exp`. Collapse to a single prob-space (or single
  log-space) pass — Theme A already covers the align-Forward log→probspace; this generalises it to
  every gratuitous log/prob ping-pong across the engine + TS.
- **The align-proposal base-vs-current `scorer_q` conditional** (`prop_q = gy94 ? scorer_q : q`,
  engine.rs) — a Phase-1 artifact matching TS's factor-override-leaves-`params.sub`-at-base quirk;
  Phase 2 unifies on sampled-params proposals (`override.proposalSub`) and the conditional disappears
  (task #49; `doc/findings/align-proposal-emission-matrix-override-vs-folded-2026-09-28.md`).
- **`max(v,0)` / clamp guards + scale-then-exp orderings + canonical-sorted summation** kept ONLY
  to reproduce a TS association/edge-case — re-evaluate each once bit-identity is no longer the bar
  (keep the ones that are genuine numerical safety, drop the ones that are pure TS-mimicry).
- **JS-provenance micro-detours** (rng.rs:42 split-multiply, `-(Σ)`≡`Σ(-)` diagonal orderings) —
  collapse where provably bit-neutral.

Rule for the pass: for each construct, ask "is this here for CORRECTNESS/NUMERICAL-SAFETY, or ONLY
to byte-match TS?" — keep the former, remove the latter (re-baselining goldens as needed, since Phase
2 makes Rust authoritative and TS follows).
