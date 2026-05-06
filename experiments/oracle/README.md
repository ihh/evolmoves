# Machine Boss oracle harness

Cross-checks evolmoves' TKF92 implementations against
[Machine Boss](https://machineboss.org), used as an external oracle for
exact transducer composition, null-state elimination, and Forward
likelihood.

## Design: bake once, run anywhere

Machine Boss is a **build-time dependency only**. The flow is:

1. A developer with `boss` installed runs `regenerate.sh` to produce
   committed JSON fixtures under `fixtures/{raw,cases}/`.
2. CI and ordinary `npm test` runs read those fixtures directly via
   `ts/__tests__/oracle.test.ts`. No `boss` invocation, no subprocess,
   no network.

Regenerate is rare (when the oracle's parameter space expands or boss
itself is upgraded); reading is every test run. This keeps tests fast,
deterministic, and free of an exotic system-binary dependency.

## Layout

```
experiments/oracle/
  regenerate.sh                # developer-only: rebuild fixtures via boss
  _emit_marginal_2leaf.py      # alignment enumerator + boss driver
  boss-eval.ts                 # JSON-DSL evaluator for boss weight expressions
  fixtures/
    raw/                       # symbolic state machines from boss
      root_unary_id.json       # boss --tkf92-root-unary-id
      branch_unary_id.json     # boss --tkf92-branch-unary-id
      tree_AB_unary_id.json    # composed (A,B) phylo-machine
    cases/                     # numerical marginal-likelihood cases
      marginal_*.json          # tree, params, leaf lengths, log_z, per-
                               #   alignment log-probs (from boss)
  README.md                    # this file
```

## Regenerating fixtures

You need a working Machine Boss build. Either put `boss` on `PATH`, or
pass it explicitly:

```bash
BOSS=/path/to/boss ./experiments/oracle/regenerate.sh
```

The script writes deterministic JSON; commit the resulting changes.

To add a new case, append a call to `emit_marginal` (or its successor)
inside `regenerate.sh`. Each case is one self-contained JSON file
recording inputs, outputs, the boss command line, and the boss
revision used.

## What the tests check

`ts/__tests__/oracle.test.ts` covers three flavours of fixture:

- **Structural (raw machines):** asserts that boss's TKF92 branch
  transducer has the canonical 5-state begin/match/insert/delete/end
  shape, matching the 5×5 transition structure of evolmoves'
  `TKF92CondPairHMM`. Sanity-checks the root machine and verifies
  that the composed `(A,B)` phylo-machine carries per-branch
  parameters for both leaves.
- **Numerical structural (boss vs evolmoves transition matrices):**
  binds concrete `(λ, μ, r, t)` to boss's symbolic branch-transducer
  weight expressions, evaluates them via `boss-eval.ts`, and asserts
  every transition matches evolmoves' `TKF92CondPairHMM` to 1e-12.
  Tested across four parameter regimes (TKF92, TKF91, long fragments,
  long branches).
- **Numerical marginal log Z (Felsenstein-over-alignments):** for
  each `marginal_*.json` case, runs `unaryMarginal2LeafLogZ`
  (`ts/marginal.ts`) — explicit sum over root length k of
  `P_root(k) * F_A(k, |seq_A|; t_A) * F_B(k, |seq_B|; t_B)`,
  with `F_X` the conditional pair HMM Forward likelihood — and
  asserts agreement with boss's marginal-over-alignments log Z to
  4 decimals.

### Boss precision

Stock upstream boss prints `--loglike` output with 6 significant
digits (`-8.04069`-style), capping the oracle's tightness at ~5e-5.
A small one-line patch to `src/jsonio.h` adding `setprecision(17)`
in `toInfinitySafeString` lets boss emit full IEEE-754 round-trip
precision; that patch lives in the local machine-boss checkout and
its commit message documents the rationale.  With the patched boss
the residual gap between boss's marginal log Z and evolmoves' phylo
Forward DP is ~1e-5, set by order-of-summation differences in the
two stacks (canonical-form orientation differs — see "open issue"
note in `doc/plans/experimental-plan.md` §0).  The oracle test
pins agreement to 4 decimals (1e-4), comfortable cover above this
~1e-5 floor.

### Root-distribution caveat

Boss's `--tkf92-root-unary-id` machine uses a TKF91-style geometric
root length distribution P(L=k) = κ^k(1-κ), not the LaTeX-spec TKF92
ν-modified geometric (`\rootlengthprob`, see
`doc/tex/main.tex:1488`). `ts/marginal.ts` exports both
`tkf91RootLengthDist` and `tkf92RootLengthDist`; the oracle test
uses the TKF91 form to match boss. The TKF92 form is exercised by
the simulator (`ts/simulator.ts:SampleRootLength`) and any future
prior-predictive check.

See `doc/plans/experimental-plan.md §2.2` for the broader plan: pair
this oracle with leaf-leaf alignment posterior comparisons (Tier 1.3)
and the multi-leaf generalisation of Felsenstein-over-alignments.
