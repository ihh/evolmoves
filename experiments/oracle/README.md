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
  fixtures/
    raw/                       # symbolic state machines from boss
      root_unary_id.json       # boss --tkf92-root-unary-id
      branch_unary_id.json     # boss --tkf92-branch-unary-id
      tree_AB_unary_id.json    # composed (A,B) phylo-machine
    cases/                     # numerical marginal-likelihood cases
      marginal_*.json          # tree, params, leaves, log_z (from boss)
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

`ts/__tests__/oracle.test.ts` covers two flavours of fixture:

- **Structural (raw machines):** asserts that boss's TKF92 branch
  transducer has the canonical 5-state begin/match/insert/delete/end
  shape, matching the 5×5 transition structure of evolmoves'
  `TKF92CondPairHMM`. Sanity-checks the root machine and verifies
  that the composed `(A,B)` phylo-machine carries per-branch
  parameters for both leaves.
- **Numerical (cases):** for each baked
  `marginal_*.json`, parses the file and asserts well-formedness
  (finite `log_z`, valid Newick, positive params). The corresponding
  `evolmoves marginal log Z agrees with boss` test is a placeholder
  (`test.todo`) until the marginal-over-histories likelihood routine
  lands in evolmoves.

See `doc/plans/experimental-plan.md §2.2` for the broader plan: pair
this oracle with stepping-stone / thermodynamic-integration estimates
of `Z` from the evolmoves MCMC, and with leaf-leaf alignment posterior
comparisons.
