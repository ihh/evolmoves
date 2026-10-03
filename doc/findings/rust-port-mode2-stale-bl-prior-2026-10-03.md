# Mode-2 dated moves used a STALE branch-length prior (`--time-tree --bl-prior-rate`) — 2026-10-03

**Status:** FIXED, bit-identical (0.00e+0). Rust-port §P3 / task #84. Distinct from the cross-family
prior-sum-ORDER class (#83, `rust-port-cross-family-prior-sum-order-2026-10-02.md`): that was a
summation-ORDER issue; this is a stale-STATE issue — the dated moves evaluated the branch-length prior
on the WRONG (pre-move) history.

## Symptom

A `--time-tree --bl-prior-rate` chain (Mode-2 dated coalescent×strict-clock + an iid-Exp per-branch
branch-length prior) run through `engine_move_chain` vs `runMCMC` diverged HARD on the dated moves:
**maxHRΔ = 1.77e+1 (17.7 NATS), 5 of 60 accepts flipped, final node ages + branch lengths diverged.**
Not a ~1e-15 edge — a multi-nat accept error that changes the trajectory.

(An adversarial review had flagged this combo as a *possible* ~1e-15 residual it believed was
"fix-neutral" because the stale bl-prior is "a constant offset that cancels in the delta." That
reasoning was wrong: in Mode-2 the dated move CHANGES the derived branch lengths, so the bl-prior is
NOT constant across the move — the engine's delta was missing the entire bl-prior change.)

## Root cause

In Mode-2, branch lengths are DERIVED (`B_n = ρ_n·(t_p − t_n)`), re-derived by `derive_branch_lengths_into`
whenever a dated move changes node ages or clock rates. The engine computed `param_prior_resident`
(= `engine_prior(bl=None) + owner + mixdom + log_bl_prior(history, rate)`) ONCE at the top of `run_move`,
baking `log_bl_prior` on the PRE-move history, and reused it for BOTH `cur_prior` and `new_prior`:

```rust
let cur_prior = mode2_log_prior_onto(param_prior_resident, &m2,     &history.tree); // pre-move bl — OK
derive_branch_lengths_into(&m2_new.node_times, &m2_new.clock_rates, …);             // history.bl ← NEW
let new_prior = mode2_log_prior_onto(param_prior_resident, &m2_new, &history.tree); // STILL pre-move bl!
```

So the bl-prior term was identical (pre-move) in both, and the dated move's bl-prior delta was 0 —
where TS's flat `sumPrior` reads `exponentialBranchLengthPrior` on the proposed state's NEW derived
lengths. Affected: every dated move that changes derived lengths — `nodeHeightSlide` / `timesScaling` /
`rootHeightSlide` / `upDown` / clock-rate moves, and the MTM helpers `time_valid_slide_move` (dated
topology) + `fbd_sa_toggle_move` (FBD sampled-ancestor toggle). NOT `neGibbs` / tree-prior-parameter
moves / MASCO Ne-mig slides (they change tree-prior params, not node times/rates ⇒ derived bl unchanged
⇒ the baked pre-move bl-prior is correct there, cancels).

## Fix

`rust/src/engine.rs`:

- Split `param_prior_resident` → a bl-FREE `param_prior_const = engine_prior(bl=None) + owner + mixdom`.
- Every dated accept-arm fold now appends the bl-prior FRESH on the CURRENT history:
  `mode2_log_prior_onto(param_prior_const + log_bl_prior(history, *bl_prior_rate), …)` — reading the OLD
  derived lengths for `cur` (before `derive_branch_lengths_into`) and the NEW ones for `new` (after). 62
  direct dated-arm sites, one uniform replace. Bit-identical to the old baked form for Mode-1 (inert) and
  for every non-bl-changing dated move (history unchanged ⇒ fresh == baked ⇒ cancels); fixes the
  bl-changing moves.
- The MTM helpers `time_valid_slide_move` / `fbd_sa_toggle_move` take `param_prior_const` + `bl_rate`
  (instead of the baked `param_prior`) and fold `log_bl_prior` fresh on each candidate's OWN history
  (home = `history`; each fwd/reverse MTM candidate = its `bd.h_prime`; the toggle's proposed = `hp`).
  The candidate histories already carry correct derived lengths (the Inc-16 dated-topology gate passes
  without bl-prior), so each candidate's bl-prior reads its actual derived bl — matching TS's
  per-candidate sumPrior.

## Gate

`engine-logsub-parity.test.ts`:

- **§29 (Mode-2 × bl-prior)** — dated coalescent×strict-clock + `exponentialBranchLengthPrior`, the
  common dated slides (nodeHeight/timesScaling/upDown/neGibbs). Before: maxHRΔ 17.7 nats, 5 flipped
  accepts. After: **maxHRΔ = 0.00e+0**, node-ages + derived branch lengths bit-identical.
- **§29 (Mode-2 × timeValidSlide/-Mtm) — 2 new bl-prior VARIANTS** × {DNA-4, protein-6, protein-8}:
  dated-topology MTM slide + bl-prior, K=2 uniform + K=3 likelihood-attach. **maxHRΔ = 0.00e+0**,
  final ages/rates/Ne/branch-lengths/topology bit-identical, non-vacuous (timeValidSlide fired ~20–24×
  per run, accepted 4–11×, with bl active) — this exercises the per-candidate helper fold.

Full engine-logsub-parity suite 474/474, 129 cargo tests green (the helper-signature change + the
~30-site refactor is bit-neutral everywhere).

## Not separately gated (covered by the same fix, named)

`fbd_sa_toggle_move` (the FBD r<1 sampled-ancestor RJ toggle) got the identical per-candidate fresh-bl
treatment (cargo-checked; `cur` = `history`, `new` = the proposed `hp`, both with their own derived bl)
but no dedicated fbd-SA × bl-prior chain gate yet — it is a simpler (non-MTM) instance of the same
helper mechanism the timeValidSlide variants gate. A dedicated fbd-SA + bl-prior gate (needs an FBD r<1
fixture) is a small follow-up.
