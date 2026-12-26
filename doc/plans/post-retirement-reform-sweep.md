# The post-retirement REFORM SWEEP — deliberately-matched reference warts

★ **Owner directive (Ian, 2026-12-22):** *"This sort of thing (matching incorrect or suboptimal
behavior for faithfulness) is ok as long as we queue an audit and reform sweep for immediately after
TS is retired."*

⛔ **THIS IS NOT A REFUSAL LIST AND NOT A DEFERRAL LIST.** Those have their own registers:
`rust/src/bin/evolmoves/refusals.rs` tracks capabilities the native NARROWS, and
`rust/src/engine/deferral_census.rs` tracks work NOT YET DONE. This file tracks the third thing —
**code that is shipped, working, gated, and deliberately WORSE than it could be, because the
reference is worse and byte-identity to the reference is the port's correctness instrument.**

## Why it needs its own register

While TypeScript is the executable spec, reproducing a reference wart is *correct*: a divergence
would be a native bug by definition. But the moment the reference is attic'd that argument expires,
and the byte gates that certified the port become the thing PROTECTING the wart — they will go red
on the fix. So an untracked faithful-wart silently becomes permanent, defended by a passing test.

⚠ Most of these are **DB-correct either way** (a proposal choice, a float association, a readout
order). That is precisely why only a byte comparison ever caught them, and precisely why no
statistical gate will find them later. The register IS the instrument.

## The marker idiom

Tag the site in the source with the exact string **`FAITHFUL-NOT-OPTIMAL`**, followed by: what the
reference does, what the better behaviour would be, and what re-baselines if it changes.

```rust
// FAITHFUL-NOT-OPTIMAL: <what the reference does> — <why it is worse> — <what changes if we fix it>
```

✅ **TASK R-0 — DONE 2026-12-22**, `rust/src/engine/reform_census.rs` (4 tests, test-only).  It
counts marker COMMENT BLOCKS over the production-truncated crate, compares a hand-written
`STATED_PER_ROW` as SETS, requires every marker to NAME a row id, and declares R-3…R-6 in
`SEEDED_UNTAGGED` — each failing the day it acquires a marker, so that list empties itself.
⛔⛔ **AND IT FOUND A BLIND SPOT IN THE SHARED SOURCE WALK ON ITS FIRST RUN, far bigger than its own
subject.**  `production_src` truncated each file at the first `#[cfg(test)]` ANYWHERE IN THE TEXT —
including one quoted inside a DOC COMMENT.  ✔ MEASURED: that cut `engine/run.rs` at line **641 of
2327** (a `/// … outside \`#[cfg(test)]\`` sentence) and, from my own F-7 probe, `families.rs` at
**1072 of 2368**; across the crate it hid **230 268 characters in 22 files**.  Fixed by cutting only
at a COLUMN-0 `#[cfg(test)]`; the deferral census immediately reported `engine/run.rs` 1 → **4**, i.e.
three real engine deferrals nothing had been counting.  ⚠ The new rule is safe by CONVENTION, so the
convention is now ASSERTED (`no_test_module_is_declared_indented`): an indented `#[cfg(test)] mod X {}`
would be read as PRODUCTION, and this tree has zero.

The original task statement, for the record:

⬜ a checked census over that marker, modelled on
`rust/src/engine/deferral_census.rs` (per-file counts + a hand-written `STATED_PER_FILE` the test
re-derives exactly). Until it exists this file is hand-maintained and a row is *true when written* —
the staleness mode `doc/findings/port-debt-register.md` warns about and row D-9 exists to fix.
⚠ Count COMMENT BLOCKS, not line matches, and truncate each file at its first `#[cfg(test)]` — both
lessons already paid for by the deferral census.

## The queue

| id | site | what we match | what the better behaviour is | what re-baselines |
|---|---|---|---|---|
| R-1 | `bin/evolmoves/families.rs`, the four data-informed MixDom seams | the coupled sweep proposes from `{history: families[0].history, extra: currentGlobal}` (`ts/multifamily-mcmc.ts:451`), and `currentGlobal` carries no ψ — so the E-step reads no ordering and takes `makeTrainEStepCache`'s `BuildMSA(h)` branch while the TARGET scores the ψ-ordered columns | segment the SAME column order the target scores (pass each family's ψ). A proposal informed by a different arrangement than the target is strictly worse-matched ⇒ lower acceptance | every coupled `--sample-mixdom` chain; the F-7 `native-cli-families` byte cells |
| R-2 | `bin/evolmoves/families.rs`, same seams | the reference registers SIX single-`ChainState` operators and NO collection operator, so its MixDom proposals read **family 0 ALONE** rather than the pooled corpus | pool the E-step across families — ✔ MEASURED to over-accept systematically (41/48 vs 40/48, 41 vs 37, 42 vs 39), i.e. a better-informed proposal | as R-1 |
| R-3 | `analysis/state_lumping.rs` | branches sorted **LEXICOGRAPHICALLY on the decimal `BranchKey`**, because the reference's is `[...h.tree].sort()` with no comparator | a numeric sort | ✔ MEASURED inert for the shipped cells (every key string changes, not one reported number does) — but it is a landmine a tidy would trip |
| R-4 | `models/mixdom_d3f1.rs` | a PER-PATH `exch` encoding, because the reference has TWO producers for one fixed model that differ by 1 ULP | one encoding | every `--mixdom` or `--sample-mixdom` chain (up to 16 ULP of trace logL) |
| R-5 | the ~30 `{:.4}`-style render sites | Rust `{:.N}` rounds half-to-EVEN, JS `toFixed` half-AWAY — the native matches its own convention and the two disagree on an exact tie | one documented convention | any cell that freezes a rendered table |
| R-6 | `engine/mixdom.rs` `mixdom_column_order` | a branch missing from ψ yields an EMPTY path; the reference THROWS by name | throw — a silently wrong column order is the worse failure | nothing today (unreachable once ψ is seeded for every branch) |

⚠ **The table is SEEDED, not complete — and seeding it already produced one stale row.**  R-3…R-6 are
drawn from existing CLAUDE.md landmarks and have NOT been re-measured here; R-1/R-2 were measured
2026-12-22.  ⛔ An R-7 (*the reattach-family weight prior's fold grouping*) was written and then
DELETED on checking: **I8b closed it on 2026-12-18** by moving all fifteen sites onto
`full_prior_from_param`.  That is this register's own failure mode arriving on day one, and it is
the argument for R-0 being its first task.  Re-measure every row before acting on it.

## Sequencing

⛔ Nothing here is actionable while TypeScript is the executable spec — fixing R-1 today would make
the native diverge and the F-7 gate would correctly go red. The sweep runs **immediately after**
W10-8 (`git rm` of the attic), and its first act is R-0 so the population is known rather than
remembered.

**R-8 · `--diagnostics-json` is SUPPRESSED BY `-q`** — tagged in
`bin/evolmoves/commands/mcmc.rs` (the `write_diagnostics_json` call site).  ✔ MEASURED: the
reference's write sits INSIDE its `if (!quiet)` acceptance-report block
(`ts/cli/evolmoves.ts:1936,2030`), so `--diagnostics-json out.json -q` writes NO FILE AT ALL.

⛔ **Why it is matched rather than fixed now:** a user who passed `--diagnostics-json` asked for a
file, and `-q` is about STDERR noise — silently writing nothing is the issue-#159 silent-drop class
pointed the other way, and it is plainly the worse behaviour.  But diverging would make a `-q` run
differ from the reference in a USER-VISIBLE FILE, which is exactly what the port is not allowed to
do while TypeScript is the executable spec.

★ **What the reform sweep should do:** write the file whenever the flag is given, independent of
`-q`.  ⚠ No statistical gate will ever find this one — the chain is identical either way; only a
cell that runs with `-q` and asserts the file EXISTS can see it, which is why the row exists.

