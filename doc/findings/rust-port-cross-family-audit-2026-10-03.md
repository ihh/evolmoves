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

## Root cause 3 — mixdom + bl-prior (prior-sum, ULP) — PENDING

1 candidate, ULP severity. `--sample-mixdom --bl-prior-rate`: a treeScale/branchSlide accept's prior
assembly for the mixdom owner may not fold bl in CLI order — the same prior-sum class as #83/#84. To be
confirmed with a probe + fixed (or refuted) next.

## Refuted (6 — do not re-chase)

- `--sample-mixdom --time-tree` (Mode-2 dated moves) — mixdom's Mode-2 path handled correctly.
- partition owner + `--gamma`/`--invariable` — the mixture is silently discarded by partition's likelihood
  on BOTH tiers (TS + engine agree), so no divergence.
- fbd_sa toggle + bl-prior; tipDateSlide + bl-prior; UCLN dated moves (rootHeight/clockRate/clockSwap/upDown)
  + bl-prior — covered by the #84 stale-bl fresh-fold fix (the skeptic verified the fold reaches them).
- any CLI config with a non-unit class weight (default C_topology=3, `--class-weight-*`) composed with
  term-ops/topology — the engine applies class weights correctly (not a divergence).
