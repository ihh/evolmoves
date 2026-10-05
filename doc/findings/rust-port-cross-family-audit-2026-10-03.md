# Cross-family / Mode-2 bit-identity audit — 2026-10-03

A comprehensive adversarial audit of the Rust engine for remaining engine-vs-TS bit-identity divergences
in UNDER-GATED cross-family / Mode-2 combinations. Run as a 39-agent workflow (8 read-only slice analyzers
→ dedup → one adversarial skeptic per candidate): **31 raw candidates → 25 CONFIRMED / 6 refuted**. The
confirmed set clustered into **three root causes** — two of them systemic bugs affecting the commonest
empirical models, both invisible because the existing gates were written in *engine order*, not CLI-faithful
order (the same masking class as #83).

## Meta-lesson (the reason the audit paid off)

Every one of the three #83 bugs, the #84 stale-bl bug, and now these, shares a root: **a gate that orders
its `priorTerms` / move set to match how the engine happens to work, rather than how the real CLI
(`ts/run-analysis.ts`) registers things, validates engine-against-engine and masks any
divergence-from-production.** A parity gate is only meaningful if its `priorTerms` are in CLI REGISTRATION
order and it co-activates the families a real run would. The audit's finders were told exactly this and
hunted for combos no gate co-activates CLI-faithfully.

## Root cause 1 — WRONG-FACTOR likelihood recompute (#86, FIXED 0.00e+0)

15 of 25 confirmed candidates. The indel-slide arm (`run_move` codes 2/3/4) and the Mode-2 dated-state-move
arms (tipDateSlide 34, dated-core nodeHeight/timesScaling/upDown) recomputed `new_ll` with a **hardcoded
`SubFactor::Folded{base q}`**, silently dropping the active OVERRIDE owner's factor. Correct for
RESIDENT-generator owners (gtr/gy94/raser/mutsel — Q baked into the resident q/pi), WRONG for the 7 override
owners (cat/cmixture/mutsel_sites/site_omega/branch_omega/branch_site_omega/partition — factor in a
`SubFactor::` variant dispatched by `sub_factor_core`). `new_ll − cur_ll` carried a spurious
`(base_logSub − owner_logSub)` term (NATS) and, on accept, set `cur_ll:=new_ll` (corrupting the carried
likelihood). Reachable (`--sample-cat --sample-indel`, `--sample-cat --time-tree` — independent CLI ifs,
no mutual exclusion); ungated (the only owner×indel gate used RASER = resident, masking it; no owner×Mode-2
gate used an override owner). Confirmed: cat+indel 7.0/10.5/22.4 nats, 20-28 flipped accepts. **Fix:** the 3
shared Folded arms dispatch through the owner-agnostic `sub_factor_core` (resident ⇒ returns Folded ⇒
byte-identical; override ⇒ the correct variant on the current/new history). Owner-agnostic ⇒ covers all 7.
Gated: §A0 audit-fix CAT+indel (Mode-1) + CAT+Mode-2 (dated) × DNA-4/protein-6/8 → 0.00e+0. Commit 4386de40.

## Root cause 2 — selectMove pool order reversed vs CLI (#87, FIXED 0.00e+0)

9 of 25 (one root). The CLI registers term-op priorTerms gtr(589) → gamma/α(595) → invariable/p_inv(600)
→ indel(624) → owners(~720), but the engine's `term_axes` push order (`run_move` ~14861) was
indel(2,3,4) → pInv(12) → alpha(13) → gtr(14,15) → owners — **reversed** for the {gtr, gamma, invariable}
block vs indel. Any chain co-activating ≥2 of {gtr-freq, +Γ αSlide, +I pInvSlide, indel slides} selects a
DIFFERENT op than a real CLI run for the same RNG draw ⇒ selection desync ⇒ full divergence. Affects
GTR+indel, GTR+Γ, +I+Γ (`--gamma --invariable`), GTR+I+G — the commonest empirical models. The #83 fix
aligned the prior-SUM fold (`engine_prior` gtr+α+β+indel) to CLI order but left the SELECTION pool reversed
(the engine was internally inconsistent — the smoking gun). The +I/+Γ gates (§1b/2b line 681, sampled-+I+Γ
line 3633) masked it by ordering their priorTerms `[invariable, gamma]` = engine pool order (their comments
even read "term-op pool order = declaration order"). **Fix:** reorder the engine push to CLI order
(gtr→alpha→pInv→indel→owners); flip the two masking gates to CLI order `[gamma, invariable]`; add two NEW
CLI-faithful indel-boundary gates (GTR+indel, +I+Γ+indel) that the reorder makes pass and the old engine
failed. Confirmed non-vacuous: §1b/2b in CLI order on the old engine = 0.255 nats, final (p_inv,α) off by
0.955; post-reorder 0.00e+0.

## Root cause 3 — mixdom + bl-prior (prior-sum seed, ULP — #88, FIXED 0.00e+0, commit 21530fd2)

1 candidate, ULP severity. `--sample-mixdom --bl-prior-rate`: `apply_score_accept_mixdom` assembled the
treeScale/branchSlide prior via `engine_prior(…, bl_prior_rate, …)` OMITTING `mixdom_param_prior`, so the
bl delta was seeded 0 vs TS's paramPrior-seeded flat fold ⇒ ~1e-15. FIX: `engine_prior(bl=None) +
mixdom_param_prior(md) + log_bl_prior(h, bl_rate)` (CLI order, bl last). Plain `--mixdom` immune (ordered
target logProb=0); only `--sample-mixdom + --bl-prior-rate`.

## Refuted (6 — do not re-chase)

- `--sample-mixdom --time-tree` (Mode-2 dated moves) — mixdom's Mode-2 path handled correctly.
- partition owner + `--gamma`/`--invariable` — the mixture is silently discarded by partition's likelihood
  on BOTH tiers (TS + engine agree), so no divergence.
- fbd_sa toggle + bl-prior; tipDateSlide + bl-prior; UCLN dated moves (rootHeight/clockRate/clockSwap/upDown)
  + bl-prior — covered by the #84 stale-bl fresh-fold fix (the skeptic verified the fold reaches them).
- any CLI config with a non-unit class weight (default C_topology=3, `--class-weight-*`) composed with
  term-ops/topology — the engine applies class weights correctly (not a divergence).

## Second audit — the MOVE-SPACE sweep (2026-10-04): 9 confirmed, 4 root causes A/B/C/D — all 0.00e+0

A 25-agent adversarial follow-up, this time hunting the MOVE kernels (not just the prior fold): which move
arms recompute `new_ll` / fold the prior / select an op in a way that diverges from `runMCMC` under an
under-gated combination. 9 confirmed, clustering into four root causes, all fixed to 0.00e+0.

### A — dated/less-common movers used a hardcoded `Folded{base q}` + `Rates` instead of the active owner/factor (#89A, commit 88b9a91e)
The SAME wrong-factor class as #86, in the arms #86 did not touch: (A1) the Mode-2 dated-state `new_ll` arms
hardcoded `IndelFactor::Rates` instead of the active `indel_factor` (an `electric-monk`/mixfrag override's
indel was dropped on a dated move); (A2a) `time_valid_slide_move` scored its realign PROPOSAL emission at
the CURRENT generator rather than the BASE `scorer_q`/`scorer_pi` a factor-override uses ([[align-proposal-base-vs-current-sub]]
— GY94 ω not folded into the proposal); (A2b) the `fbd_sa_toggle_move` `new_ll` hardcoded `Folded{q} + Rates`,
dropping an override owner's factor + a non-base indel. FIX: all three dispatch through `sub_factor_core`
(resident ⇒ Folded, byte-identical; override ⇒ the correct variant) + the active `indel_factor`; the dated
mover threads `prop_q`/`prop_pi`. Gate: gy94 × timeValidSlideMtm + the §29 owner×Mode-2 chain = 0.00e+0.

### B — the reattach/pruneGraft/nni K-trial WEIGHT omitted the GTR exch/freq prior (#89B, commit 3e7e2d37)
The MTM weight `logLHPrime` folds a prior per trial; the reattach/pruneGraft/nni movers were passed
`gtr: None` so a GTR chain's exch/freq prior was dropped from the K-trial weight (the align movers already
routed it via `engine_full_target`, so only the topology movers diverged, like the #22 mixture bug). FIX:
thread the live `GtrPriorArgs` into `reattach_mtm_move`/`prune_graft_move`/`nni_move_impl`. Gate: GTR ×
{reattachMtm, pruneGraft, nni} on DNA-4/protein-6/8 = 0.00e+0 (12 gates).

### C — the selectMove `total` normalizer ≠ TS `totalWeight` under FRACTIONAL weights (#89C, commit e6943b9a)
TS: `totalWeight = <builtins fold> + wTermOps`, `wTermOps = termOps.reduce((s,{w}) => s+w, 0)` — a SEPARATE
flat fold from 0 (mcmc-runner.ts:4205/4209). The engine folded term-ops INLINE into the builtin fold (`((B +
t0) + t1)…` ≠ `B + (0 + t0 + t1…)`), plus a `w_bo * c_bo` branch-ω multiply where TS/the walk use repeated
adds, plus `(if cond {a+b})` sub-groups TS's flat reduce lacks. The mismatch is <1 ULP ⇒ a ~1e-16/draw
selection FLIP (matters for exact ledger reproducibility over long runs; invisible to every integer-weight
gate, which are grouping-invariant). FIX: build the pool `term_axes` BEFORE `total`, then `total =
<builtins> + term_axes.sum()` — structurally identical to TS, single-source with the walk. Gate (§89C): a
fractional-weight chain (treeScale/branchSlide + gtr exch/freq + indel κ/rate/r) = 0.00e+0 (STRUCTURAL
GUARD: correct-by-construction; a 120-draw chain cannot empirically trigger the ULP flip).

### D — a 2-taxon bare-edge branchSlide silently rejected where TS throws (#89D, commit e6943b9a)
A 2-taxon Mode-1 bare edge (both nodes degree-1, no internal node) makes `branch_slide` return None; TS's
coreMove THROWS ("BranchSliding returned null (kernel/state invariant violation)") and the runner re-throws,
aborting runMCMC. The engine silently reject-and-continued. Faithful-port FIX: panic at the identical point.
Empirical gate deferred-NAMED: the bare-edge input is unreachable via parseTreeAndMSA / the always-rooted CLI
warm-start (≥2 leaves ⇒ a rooted tree with a degree-≥2 node), so a gate would need a hand-forged serialized
History; the fix is correct-by-construction (panic ⟺ TS throw) and ≥3-taxon configs never hit the None path
(full regression bit-neutral). The only remaining `branch_slide`-None reachability is this pathological input.

Validation (all four): full engine-logsub-parity **510/510, 0 non-zero deltas** after each commit — the C
`term_axes` block MOVE was transcribed correctly (any wrong op-code/weight fails a gate) and C+D are
bit-neutral for every existing integer-weight gate.

### Meta (second audit)
Same masking class as the first: every one was under-gated because the existing gates co-activated one family
at a time (owner×indel with a RESIDENT owner masked A; GTR-only or indel-only gates never co-activated GTR
with the topology WEIGHT for B; integer-only weights masked C). The move-space sweep deliberately co-activated
≥2 families across the MOVE arms (not just the prior fold) and ran the LIVE CLI defaults.

## Third audit — the DENSITY/ADAPT/FIREWALL/NUMERICAL sweep (2026-10-04): 4 confirmed (8 dimensions)

A 13-agent adversarial workflow over the dimensions the first two audits did NOT sweep (proposal forward/
reverse DENSITY, adaptation at the iter-99 boundary, Gibbs/block-Gibbs + reverse-E-step accept, numerical-
space/libm seams, Mode-2 beyond #84, length-cap/throw-vs-reject, selectMove completeness). 5 raw → 4 confirmed
(1 refuted — a cmixture×Mode-2 guard was already release-active). Three fixed, one partial + a decision.

### #90C — Mode-2 timesScaling/upDown out-of-support: NaN vs −∞ (FIXED 0.00e+0, commit 503bddaf)
When `time_order_valid` fails (an internal scaled below a fixed dated tip), the engine set `op_log_hr=−∞`
but left `is_noop=false`, so the shared else-branch derived branch lengths from the out-of-order ages (a
NEGATIVE pendant) and scored `engine_likelihood` ⇒ recorded logHR = NaN, where TS short-circuits
(ts/timetree/moves.ts) returning the UNCHANGED state with logHR = −∞. FIX: an out-of-support branch that
records −∞ and rejects WITHOUT deriving/scoring (rng-neutral — same accept draw). §29 regression bit-identical.

### #90D — MixFrag × --sample-indel (FIXED 0.00e+0, two parts, commit 503bddaf)
Part 1 (moveWeightOverrides unported): MixFrag sets `{indelRSlide:0}` (base `r` inert under the fragment
mixture); the engine kept the raw w_r ⇒ it fired an r-slide TS never selects + carried an extra w_r in
`total` ⇒ selection desync from iter 0 (pre-fix rSlide=15, mtMismatch=52, maxHRΔ up to 35.8 nats). FIX:
zero w_r when mixfrag owns the indel factor. Part 2 (the #86 wrong-factor class, for the INDEL factor):
the κ/rate indel-slide `new_ll` hardcoded `IndelFactor::Rates{nlam,nmu,nr}`, scoring the BASE TKF92 indel
where a mixfrag chain must re-score the OVERRIDE with (nlam,nmu). FIX: rebuild the active indel factor with
the proposed rates. Gate §90D (DNA-4/protein-6/8) = 0.00e+0.

### #90A — nni_move_impl realign proposal over base prop_q (PARTIAL, residual → task #91, commit 503bddaf)
NNIA was the ONE realign mover #89A left un-threaded: it took only `q,pi` and passed `q,pi,q,pi` into
`prune_graft_align_forward` ⇒ scorer_q = resident q (the drifted GY94 ω), where TS scores the realign
PROPOSAL over params.sub (base). FIX: thread prop_q/prop_pi. This REDUCED the GY94×nniAlign divergence
(codon-6 maxHRΔ 8.36e-1 → 3.31e-1) but a residual remains (all nniAlign moves, ~8% of |logHR|, GY94-specific,
present from iter 2). `reattach_weight` matches TS's formula EXACTLY and reattachMtm-L (same machinery) PASSES
for GY94, so the residual is a q-vs-scorer_q leak localised to the NN (adjacent-edge) attachment that
formula-reading can't find — it needs engine-component instrumentation (task #91). The §90A gate is
`test.failing`; the prop_q fix is retained (correct, a real improvement). nniAlign is opt-in (default weight 0).

**RESOLVED to EXACTLY 0.00e+0 (task #91 DONE, 2026-10-04, commit 739d8fb8) — the residual was a
TEST-CONFIG OMISSION, NOT an engine bug (the retracted-divergence class, cf. §90A sibling
`rust-port-realign-loghr-inf-divergence-2026-09-25.md`).** The predicted "q-vs-scorer_q leak" above was
WRONG. Engine-component instrumentation (AlignNodes forward-INPUT bit-checksums both tiers — ckF64 = the
rotate-left-XOR of the f64 bits, identical in Rust + TS — since reverted) proved EVERY input to
`build_probspace_forward_matrix` bit-identical: `seqm`, `seqx`, `log_trans`, the `log_sub` M-emission,
`log_ins`, `log_del`, AND `ell` — yet `logProb`/`logFwd` diverged 3.37e-3. Printing
`forwardMatrix.constructor.name` + `JSON.stringify(envcoords)` on the TS side revealed the cause:
`ProbspaceBackedForward` over `{"kind":"minimal-pins","pins":[[0,0]..[4,4]]}` (all columns pinned to the
diagonal) — i.e. TS confined the realign forward to an F2.10 minimal-realign envelope while the engine ran
the FULL forward. Root cause: the nniAlign move dispatch (`ts/moves/core-moves.ts`) reads
`config.minimalRealignEnvelope ?? true`, so a `runMCMC` config that OMITS the field defaults it TRUE and
pins; a real CLI run coerces the opt-in to FALSE (`run-analysis.ts`), and the engine deferred the F2.10
minimal-env port (CLAUDE.md "Remaining P2"). FIX: the §90A gate pins `minimalRealignEnvelope: false` (the
CLI default) ⇒ TS runs the full WASM forward (`envcoords=null`, `WasmBackedForward`) ⇒ bit-identical. The
`test.failing` is now `test`; codon-4/6/8 all maxHRΔ=maxωΔ=maxBLΔ=0.00e+0, pwMismatch=0, non-vacuous. The
#90A prop_q fix is correct and still exercised (base≠current ω; `realignOnlyWhenNecessary:false` forces the
realign). LESSON (same as §A0 #23): a parity gate MUST pin every MCMCConfig field whose default the move
dispatch resolves via `?? true/false`, else TS takes a non-CLI-default path the engine never implements.

### #90B — override substitution owner × +Γ/+I rate mixture (RESOLVED: REFUSE, Ian's decision, commit c2bb730f)
Ian chose option (a) — refuse the combination (minimal, reversible). Added
`conflictsWith:['gamma-rate-mixture','invariable-sites']` to the 10 override owners lacking it
(c-mixture already had it) + the gy94 `is_trivial` backstop guard ⇒ both tiers error at composition
time ⇒ bit-identical. GTR (resident, folds +Γ correctly) keeps composing. Gate: manifest-builder
validateComposition (all 11 owners × {+Γ,+I} refused; GTR legal). Proper override+Γ (CAT+Γ etc.) is a
named future enhancement. Deferred-NAMED: verify tkfdp/dynfield/raser-persite (TS-only / own-rate
override owners) for the same pattern. Original analysis below.


Only `c-mixture` declares `conflictsWith:['gamma-rate-mixture','invariable-sites']`; every other override
owner (gy94, cat, raser, mutsel, partition, …) does NOT, so `--sample-X --gamma` is a VALID config TS runs.
TS's subOverride IGNORES params.sub ⇒ single-classes (bypasses +Γ, α inert). The engine has an
`assert!(sub.mix.is_trivial())` guard for 10 override owners (⇒ PANIC on non-trivial mix) but NOT gy94 (⇒
nats-diverges, applying the +Γ block-diagonal peel to the gy94 Q). So engine-vs-TS diverges for ALL 11 owners
× mixture: gy94 nats (run vs run), the other 10 crash-vs-run. This is NOT a one-line wiring fix — it spans
model semantics + the faithful-port boundary + the spec. Three resolutions: (a) REFUSE (add conflictsWith to
all override owners + the gy94 guard — both tiers error; consistent with c-mixture, but removes CAT+Γ etc.);
(b) SINGLE-CLASS (engine bypasses the mixture to match TS's current behaviour — reproduces a TS bug); (c)
COMPUTE THE MIXTURE (fix TS subOverrides to respect params.sub + implement the +Γ mixture for the 10 panicking
owners — the "engine correct, fix TS" stance, but a large implementation). Ian's call.
