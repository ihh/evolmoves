# The realign move family cannot change internal sequence length — and that is ~19% of the posterior

**2026-12-10.**  Found while porting `_ultrastat_db_3leaf_Kinf` (W5-56), a suite that asserts nothing.

## The short version

On the committed 3-leaf `01v10v1` oracle fixture, an alignment-realigning chain is

1. **scoring the right target** — the engine's own per-cell marginal matches Machine Boss to
   `|ln(engine/oracle)| = 2.3e-4`;
2. **detailed-balanced** — accepted flux is symmetric and `|ln(n_ij/n_ji)|` CONVERGES to 0 with chain
   length (A↔D: 0.1395 → 0.0533 → **0.0022** at 200 k → 1 M → 4 M iterations);
3. **sampling the conditional of the region it occupies EXACTLY** — TV against that region's law is
   **0.0010**;

and nevertheless **8× wrong on four of the eight top cells**, because

4. it **never leaves that region**, and the region carries only **0.8081** of the posterior.

⇒ the **TV ≈ 0.053** that `W5-53` / `W5-54` / `W5-55` absorb as a noise floor is the **0.19 of
posterior mass outside the reachable set**.  It is not Monte-Carlo error, it is not an ESS floor, and
no amount of running longer touches it.

## The region

The chain's internal node lengths.  Starting from the fixture's history (`|P| = |R| = 2`), over
19 000 thinned samples:

```
  |P|=2 |R|=2 : 18997
  |P|=3 |R|=2 :     3
  distinct (|P|,|R|) pairs : 2
```

✔ **Not specific to `alignSubtree`.**  Every realign move mix measures the same (400 k iterations,
long-internal share and the top-8 cell ratios against the oracle):

```
  subtree only        0.0000%   [1.06 1.06 0.94 0.10 0.10 0.26 0.22 0.97]
  subtree+branch      0.0105%   [1.06 1.06 0.90 0.12 0.12 0.23 0.23 0.91]
  subtree+br+node     0.0105%   [1.06 1.07 0.93 0.13 0.10 0.17 0.20 0.74]
  branch+node only    0.0105%   [1.06 1.06 0.97 0.13 0.11 0.15 0.14 0.91]
```

## The decomposition, measured

Enumerating every history within a 6-column budget (445 916 of them) under the engine's OWN
`engine_log_indel + engine_log_sub`, bucketed by the leaf-level partial-order key the chain is
lumped by, and split by whether the history lies in the `(|P|,|R|) = (2,2)` slice:

| cell | oracle | (2,2)-slice law | chain |
|---|---|---|---|
| `0@0,1@0\|0@1,1@1,2@0` | 0.51596 | 0.54671 | 0.5478 |
| `0@0,1@0,2@0\|0@1,1@1` | 0.38443 | 0.40734 | 0.4071 |
| `0@0,1@0\|0@1,1@1`     | 0.02956 | 0.02816 | 0.0276 |
| `0@1,1@0,2@0`          | 0.02731 | **0.00336** | **0.0033** |
| `0@0,1@1,2@0`          | 0.01248 | **0.00154** | **0.0015** |
| `0@1,1@1,2@0`          | 0.00935 | 0.00158 | 0.0021 |
| `0@0,1@0,2@0`          | 0.00696 | 0.00118 | 0.0015 |
| `0@0,1@1\|0@1,2@0`     | 0.00305 | 0.00265 | 0.0027 |

`TV(chain, oracle) = 0.0530` · `TV(chain, slice) = 0.0010` — a **54× ratio**.

## A hypothesis that was REFUTED, and why it is worth recording

The obvious reading is "the under-visited cells need long internal sequences".  ✔ **False, and the
measurement is what caught it**: splitting each cell's mass by `max(|P|,|R|) > 2` shows cells
`0@1,1@0,2@0` and `0@0,1@1,2@0` draw only **0.4%** of their mass from long-internal histories.  The
chain can reach essentially all of their mass without ever leaving `|P|,|R| ≤ 2`.

The confinement is to `(|P|,|R|) = (2,2)` **exactly** — not to "short internals".  Those cells'
mass sits at `|P|` or `|R|` ≠ 2, which is one indel away and still never visited.

## What this is NOT

⛔ **Not a correctness defect.**  Claims 1-3 say the sampler is right about everything it can reach:
the target is the oracle's, detailed balance holds, and the conditional on the reachable set is
exact to 0.001 TV.  This is a MIXING defect — a near-reducible coordinate — and it is recorded as
debt, not fixed here.

⛔ **Not a reason to tighten the TV bounds in `W5-53` / `W5-54` / `W5-55`.**  Those bounds sit above
a STRUCTURAL bias.  Tightening them would make three cells flaky without detecting anything.

## What it corrects

- The reference suite `_stat_alignsubtree_mh_vs_exact` records that its per-cell floor *"does NOT
  shrink with iterations (100 k → 0.0303 ; 300 k → 0.0300), 3x iters, no improvement = ESS-, not n-,
  limited"*.  ✔ The observation is right and the attribution is wrong: it is this, not ESS.
- `CLAUDE.md`'s W5-53 landmark repeats that attribution, and W5-54/W5-55 describe TV as "blind".  TV
  is blind to a TEMPERING, which is what those increments measured — but its ~0.053 floor has a
  cause, and it is this.

## The remaining item

A move that changes an internal sequence length often enough to matter.  The realign family does it
~0.01% of the time on this fixture.  ⚠ Whether that generalises beyond a 3-leaf fixture with
2-residue internals is NOT measured here; `W5-33`'s occupancy cell passes on a sibling fixture, so
the practical impact at larger scale is open.

Gated by `rust/src/engine/indel.rs::the_chain_is_db_correct_and_samples_the_reachable_slice_exactly`,
which pins all four claims and FAILS LOUDLY if the mode is ever unstuck.
