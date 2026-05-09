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
  _emit_marginal_3leaf.py      # 3-leaf alignment enumerator
  _emit_log_z_exact.py         # adds log_z_exact via the rust-oracle binaries
  boss-eval.ts                 # JSON-DSL evaluator for boss weight expressions
  boss-dp.ts                   # constrained Forward DP on boss-emitted phylo HMM
  rust-oracle/
    regenerate-rust-oracle.sh  # codegen+build all per-topology Rust crates
    forward_template.rs        # generic stdin/stdout forward CLI
    tree_AB_unary_id/          # codegen output (gitignored: target/, Cargo.lock)
    tree_AB_binary_jc/         # ditto
    tree_AB_dna_jc/            # ditto
    tree_ABC_binary_jc/        # ditto
  fixtures/
    raw/                       # symbolic state machines from boss
      root_unary_id.json       # boss --tkf92-root-unary-id
      branch_unary_id.json     # boss --tkf92-branch-unary-id
      tree_AB_unary_id.json    # composed (A,B) phylo-machine
    cases/                     # numerical marginal-likelihood cases
      marginal_*.json          # tree, params, leaf lengths, log_z, log_z_exact,
                               #   per-alignment log-probs (boss --loglike +
                               #   exact-LSE codegen)
  README.md                    # this file
```

## Regenerating fixtures

You need a working Machine Boss build, plus a Rust toolchain
(`cargo`).  The flow is two steps:

```bash
# 1. Build the per-topology Rust Forward DP binaries (one-time, ~5 sec).
BOSS=/path/to/boss ./experiments/oracle/rust-oracle/regenerate-rust-oracle.sh

# 2. Bake fixtures (boss --loglike per-alignment + codegen log_z_exact).
BOSS=/path/to/boss ./experiments/oracle/regenerate.sh
```

The Rust step writes per-topology crates under `rust-oracle/<topology>/`
and `cargo build --release`s a `forward` CLI.  These crates and their
build artifacts are gitignored; only the `regenerate-rust-oracle.sh`
script and the `forward_template.rs` wrapper are checked in.

`regenerate.sh` writes deterministic JSON to `fixtures/cases/`;
commit the resulting changes.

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

### Two oracle precision tiers

Each `marginal_*.json` fixture carries two marginal log-likelihood
values:

- **`log_z`**: from `boss --loglike` per-alignment Forward (boss's
  default Forward uses a lookup-table log-sum-exp,
  `LOG_SUM_EXP_LOOKUP_MAX = 10`, which silently zeros out
  contributions whose log-prob gap exceeds ~10 nats).  Per-alignment
  values are then logSumExp'd across.  Noise floor: ~1e-5.
- **`log_z_exact`**: from `boss --codegen --rust` Forward, which uses
  exact `(lo - hi).exp().ln_1p()` log-sum-exp.  Per
  `~/machineboss/docs/rust-codegen.md` the codegen output verifies
  to ~1e-15 against an independent exact-LSE Python reference.
  Noise floor when compared to evolmoves' TS Forward: ~1e-9 (set
  by summation-order rounding between two correct stacks).

Tests prefer `log_z_exact` where available; pin agreement to
7 decimals (1e-8 cutoff) on the marginal log Z and 7 decimals on the
constrained-DP-summed-over-partial-orders sanity check.  Per-
partial-order bucket comparisons remain pinned to 4 decimals because
they consume `per_alignment[*].log_p` directly from the lookup-table
boss output.

The upstream boss `setprecision(17)` patch
(`evoldoers/machineboss@3943b25`) gives `boss --loglike` full
IEEE-754 round-trip precision in its STDOUT serialization, which is
necessary but not sufficient — the underlying lookup-table LSE noise
remains.  The codegen path bypasses both the precision serialization
and the lookup-table approximation.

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
