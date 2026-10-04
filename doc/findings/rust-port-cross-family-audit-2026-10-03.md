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
