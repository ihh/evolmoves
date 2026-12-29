# Port velocity — why the last mile stalled, and the five things that fix it

**Status: ACTIVE.** Opened 2026-12-28 after the owner's question — *"after a promising start, the last
mile seems to have ground almost to a halt"* — and the measurements taken to answer it.

⛔ **This is not a motivational document.** Every claim below was measured before it was acted on, and
the two items already landed carry their numbers. The point of writing it down is that the remaining
three are the ones that stop the *pattern*, not just the instance.

---

## The diagnosis, in one line each

| # | cause | evidence |
|---|---|---|
| 1 | **The iteration loop cost 520× what it tested** | a one-line edit to a register `why` string: **161.70 s** of release rebuild to run 50 tests that execute in **0.31 s** |
| 2 | **The heaviest CI gate could never finish** | `native-cli` ran 240 min serially against `cancel-in-progress: true`; observed cancelled at ~2 h with it still `in_progress` |
| 3 | **The port is GATE-bound, not implementation-bound** | `--shared-topology-beta` was blocked since 2026-12-20 on a fixture that took **ten minutes** to build once someone looked |
| 4 | **Re-measuring a blocker is step one of every increment** | 3 register claims measurably stale on 2026-12-28; one had been corrected in the *sibling* register 13 days earlier |
| 5 | **Instrumentation was treated as free** | two censuses + four classes of stale docs fixed in one day, every one DISCOVERED mid-increment, so the cost landed on the critical path |

★ The through-line: **the remaining work is consistently SMALLER than the registers say, and the thing
actually in the way is an instrument** — a build lane, a fixture, an oracle, a stale sentence.

---

## 1. ✅ DONE — the iteration loop (197×)

`refusals.rs` had **zero `crate::` references**: 4 900 lines of source-scraping compiled into the
`[[bin]]` target, so every edit relinked the whole binary. Moved to `rust/tests/refusal_register.rs`.

```text
before   161.70 s build -> 0.31 s of tests
debug     68.83 s build -> 0.31 s of tests     (--release was 93 s of pure waste)
after      0.82 s build -> 0.14 s of tests     ==> 197x
```

⛔ Proven live, not merely fast: perturbing `STATED_ROWS` turns it red in **1.01 s** naming the
assertion. ⚠ Its self-scrape guard was **re-pointed, not deleted** — relocation can make an assertion
vacuous without making it fail.

## 2. ✅ DONE — a CI tier that can finish

`native-cli` sharded 5 ways; partition **verified** (25 × 5 = 125 = the unsharded `--listTests` total,
`uniq -d` empty). Sharding across separate runners **preserves `--runInBand`**, which is load-bearing
(these suites spawn the native binary; `native-cli-tkfdp` passes in band and times out under
parallelism). `fail-fast: false` so one red shard does not cancel the other four.

⚠ **The honest cost, not glossed:** each shard pays the cargo + wasm build independently, so the BUILD
work is done **five times**. In parallel, so wall clock wins — but billed minutes rise roughly 5×. That
is free on a public repo with GitHub-hosted runners, and it is **NOT free if `vars.HEAVY_RUNNER` is ever
pointed at a self-hosted box**, where one machine would run the five shards serially AND rebuild five
times, i.e. strictly worse than before. ⇒ if HEAVY_RUNNER is ever set, re-check the shard count.

## 3. 🟨 IN PROGRESS — the fixture corpus (member 1 of ~5 landed)

**The highest-leverage item left**, because cause 3 is the one that stops increments dead. Today's
`--shared-topology-beta` measurement is the proof: every Rust primitive existed, the β = 0 corner was
already byte-identical cross-tier, and the only missing piece was *a fixture on which two β values
separate*. Built in ten minutes (8 taxa, 3.8 s per reference run, every adjacent β pair separating).

⇒ **Enumerate what the ~10 remaining capability rows need, build them in ONE pass, content-address them
into `rust/tests/golden/inputs/`.** Known members already: a multi-family ≥8-taxon DNA fixture (done,
needs committing), a fixture on which TS `--resume --trace` completes (port-debt I-25), an IUPAC
fixture for any row whose mechanism only differs on augmented alphabets, a many-candidate-edge fixture
for selection-ratio rows. ⚠ A fixture that cannot express the mechanism certifies nothing about it,
however many cuts it runs — so each one is accepted only with a measurement showing it SEPARATES.

### ✅ Member 1 — the multi-family 8-taxon DNA fixture

`scripts/fixtures/gen-multifamily.mjs` → `rust/tests/golden/inputs/41a98b3cead052b5/mf8-fam0.sto` +
`…/8d66b909f34fc3b2/mf8-fam1.sto` (content-addressed; the dir is the sha256's first 16 hex chars).

★ **A GENERATOR, not just files.** `port-debt-register.md` already records the cost of a frozen fixture
whose generator is unrecoverable — *"after retirement the fixture set can be neither regenerated nor
EXTENDED"*. The script imports NOTHING from `ts/`, so it survives the retirement, and it uses an explicit
32-bit LCG rather than a library PRNG so it is reproducible against the FILE rather than against a
library version. ✔ Verified: regenerating twice gives byte-identical output.

✔ **ACCEPTED ON A SEPARATION MEASUREMENT**, which is the criterion: against the reference at
`--shared-topology-moves 3 --iterations 30 --seed 42`, **every adjacent β pair separates on the family
outputs** (0 vs 0.1, 0.1 vs 0.2, 0.2 vs 0.3 all DIFFER) at ~4 s per run. ⛔ The 4-taxon fixtures do NOT:
there β = 0.2 and 0.3 are BYTE-IDENTICAL, so a constant-factor β error would pass.

⚠ **Its acceptance RATES are non-monotonic (75.0 / 47.5 / 47.5 / 50.0) and that is not the criterion** —
a rate is a coarse scalar over 40 proposals, and the gate compares bytes. ⛔ An earlier draft of the
generator's own doc quoted monotonic rates measured on a DIFFERENT fixture (a scratch generator with a
different PRNG), carried over when the script was written; corrected by re-running. *A measurement
inherited across a change of generator is not a measurement.*

## 4. ✅ DONE WHERE IT APPLIES — and MEASURED not-applicable for the Rust register

Cause 4, fixed mechanically. `cited-absences.ts` (2026-12-28) proved the shape for one claim type:
re-run the row's own stated grep and fail when the symbol it calls absent is present. Extend it so each
`C::Port` row declares a **machine-checkable predicate** — a symbol that must still be absent, or a
cross-tier probe that must still diverge. ⇒ the census tells you when a row became portable, instead of
you finding out by re-measuring 15 rows by hand.

⚠ Scope honestly: the cited-absence census **moved no burn-down figure** when it shipped. Its value is
that the next stale claim cannot survive thirteen days, not that it unblocks rows today.

### ✔ AND THE EXTENSION TO `refusals.rs` WAS MEASURED AND DECLINED — it has no target

The obvious next step was to apply the same idea to the Rust refusal register's `C::Port` blockers.
✔ MEASURED over all 11 rows, classifying what KIND of claim each blocker makes:

```text
  4 rows   an absence-of-a-SYMBOL phrase        <- the only candidate class
  2 rows   an upstream GitHub issue (#73, #76)  <- checkable, but needs the network
  4 rows   NO machine-checkable claim at all
```

⛔ **And the four "absence" phrases are NOT symbol claims** — read in full they are prose about design
state, not greppable citations:
```text
  --shared-topology-beta   "the port owes a FIXTURE ... that does not exist yet"   (a fixture, not a symbol)
  --replica                "MixDom has no ARM for it to read"                      (about a census's reach)
  calibrate-weights        "calibrate-weights has no --sample-* FLAG"              (a CLI surface fact)
```
⇒ the Rust register makes **no claim of the form the TS census checks**, which confirms the clean
negative recorded earlier the same day rather than contradicting it. Building the sibling census would
produce a guard with nothing to assert — the vacuity failure this estate catalogues at length.

★ **What already covers the checkable part:** the row-key census compares rows to the binary's actual
`die()` sites as SETS IN BOTH DIRECTIONS, so a refusal that is REMOVED or REWORDED turns it red. That is
the self-invalidation available here. What it cannot catch is a refusal still emitted whose stated REASON
has gone stale — and reasons are prose, so **no census can**. The instrument for that is the one the
2026-12-26 sweep and the 2026-12-28 shard run both used: **run the tier**. Which is item 2.

## 5. ✅ DONE — the terminal rows are out of `C::Port`, under an owner exception

✔ **MEASURED, AND THE FIGURE THIS PROJECT CARRIED WAS WRONG IN BOTH DIRECTIONS.** CLAUDE.md said *"5 are
[S] and must NOT be lifted"*. Reading each row's own evidence says **FOUR**: `--families --gtr ×` a
mixture is explicitly *"A CAPABILITY THE REFERENCE HAS, so it is a Port row under D-C"*, blocked on
upstream **#73** — not a defect we must never match. ⚠ "≈5 terminal ⇒ ≈10 genuine" was repeated several
times before anyone read the rows; measured, it is **4 terminal ⇒ 11 genuine**.

★ **`C::Port` 15 → 11, `C::ReferenceDefect` 4.** The four: `--beta-power × --summed-out-msa` (the
reference reports `log q = +60.22`, a log-conditional above zero — #76), `--final-target ×
--weight-slice-branch` (a wrong stationary law — #77), `marginal-likelihood --bmtr-defer-pendant` (the
reference declares the flag and silently drops it: −72.92 with AND without), and `--rate4site ×` three
per-column owners (both tiers report **exactly 1.000000 at every site** — the prior, byte for byte).

⛔⛔ **A GUARD BLOCKED THIS AND MADE IT BETTER.** Adding the class tripped
`the_class_set_is_exactly_the_nine_and_none_is_a_permanent_narrowing`, whose own message reads *"a
permanent-narrowing class has appeared; that needs an owner exception, not a code change"*. ⇒ reverted
and asked. The exception granted is for a **CONDITIONAL** class, so it ships with
`every_reference_defect_row_names_what_would_lift_it`: each member must cite an issue or state what the
reference must do differently. **Without that assertion the class would become the permanent narrowing
D-C bars, one undocumented row at a time.**

★ Three things that guard caught, two of them self-inflicted: `--rate4site` genuinely named no exit (it
now names two, on different events — and one of them, `--sample-tkfdp`, turns out to be a FIXTURE item,
not a reference defect); the row-key census stopped an edit that appended prose to `message`, which is
the real `die()` format string and half the row key; and the new predicate was brittle twice (reading
`why` alone, then matching case-sensitive literals), either of which would have failed a correct row.

## 6. ✅ DECIDED — the remaining scrapers DO NOT MOVE; use the debug lane

✔ MEASURED, which is what settled it:

```text
  lib census lane, one-line touch, RELEASE   175.75 s build -> 0.06 s of tests   (2929:1)
  lib census lane, one-line touch, DEBUG      27.70 s build -> 0.30 s of tests   ==> 6.3x, one flag
```

⇒ **`cargo test --features cli --manifest-path rust/Cargo.toml --lib <census_name>`** — no `--release`.
That captures most of the practical win at **zero risk**, and the move is NOT worth its cost here:

`engine/source_census.rs`, `engine/reform_census.rs`, `engine/deferral_census.rs` (19 tests, zero
`crate::` coupling to the rest of the crate) looked like item 1 again. ⛔ But they are **coupled to each other**
— two import `source_census::census::crate_sources` — and **integration tests cannot see `#[cfg(test)]`
lib items**, so they must move as ONE unit. Worse, `source_census.rs:358` **uses itself as a witness**
that its test-only derivation works, so moving it reduces that guard to a single witness — the same
vacuous-by-relocation hazard caught on the refusal register's self-scrape guard, which was re-pointed
rather than deleted.

★ **The move would reach ~1 s; the flag reaches 27.70 s. The difference is not worth restructuring three
coupled files and weakening a self-witness.** *The cheapest fix is the one that moves nothing* — and
knowing that required measuring both, not reasoning about either.

⇒ Revisit ONLY if these censuses start being edited as often as the refusal register was (it was the
file behind the 161.70 s measurement precisely because every row re-class touches it).

---

## The remaining `C::Port` queue is ~3 pieces of work, not 12 items (2026-12-28)

⚠ **READ THE TWO HALVES SEPARATELY: one clustering is MEASURED, the other is a READING off the rows' own
stated reasons — and this estate has had a stated reason refuted four times in one day.**

### ✔ MEASURED (port-debt I-31)

**The TKF-DP repair cluster — 3 rows are ONE FUNCTION WITH TWO BRANCHES.**
`repairBookkeeping`'s own doc says its relabel branch is *"the path the S-1 pinned realign and reattachMTM
use"* (`--tkfdp-realign`) while its born-only branch is what `--weight-tkfdp-topology` needs, and
`--tkfdp-anneal-rungs` IS the annealed variant's `nRungs`.  One dispatch site,
`ts/cluster/column-crp.ts:312-313`.
⛔ Sized **L**, not the M the register claimed: ~606 lines of DB-critical cluster code of which the port has
about 20.  `--s-coup` / `--ladder-coup` sit adjacent — they need a resident TKF-DP coupling term, which
arrives with the same work.
★ Recommended entry point: the **relabel** branch, which unblocks `--tkfdp-realign` alone and needs none of
the β-ladder machinery.

### ⚠ A READING, NOT A MEASUREMENT

**A per-class `(Q_c, π_c)` seam appears in the stated reasons of about five rows** — the two C-mixture
model rows (re-classed Port 2026-12-28, I-34), `--summed-out-msa × --gamma/--invariable/--sample-cmixture`,
`posterior-predictive` mixture traces, and `--families --gtr ×` a mixture.  Each says, in its own words,
that some machinery takes a single `(q, pi)` where a mixture needs per-class generators, and that assembling
the blocky matrix densely is barred by [[blocky-matrix-stay-sparse]].
✔ **ONE OF THE FIVE IS NOW MEASURED (2026-12-28), and it HOLDS.**  The re-classed `-m <mixture>.json` row —
the cheapest probe, named below — was run with its guard lifted: the native RUNS at exit 0 and diverges at
**trace row 1, the initial state, by 39.07 nat** (native `-209.76954030980625` against the reference's
`-170.70011779664418`) with the **alignment length identical**.  That is the carried-likelihood signature
at the initial state — the tiers disagree about the TARGET before any move — which is what a single folded
generator standing in for per-class `(Q_c, π_c)` looks like.
★★★ **AND A SECOND PROBE RE-SIZED IT DOWNWARD THE SAME DAY (I-35).**  Running the nearest SUPPORTED sibling
— `-m lg-c10.json --sample-cmixture` — it is **byte-identical cross-tier**, and its trace row 1
(`-170.70011779664418`) is **exactly** the reference's no-owner value.  ⇒ the native already scores a profile
mixture per-class, byte-correctly; the no-owner path just does not reach it, and the stated blocker names the
wrong carrier (`MixtureCfg` vs the `CMixtureResident` the owner path actually uses).  **Re-sized M →
plausibly S-to-M: wiring, not machinery.**
★ That makes **three** "the machinery exists, the wiring doesn't" findings in one day.  ⇒ the question worth
asking first is *"does another code path already do this correctly?"*, and the cheapest way to ask is to run
the nearest supported sibling and compare its numbers against the reference's unsupported-path numbers.

✔✔ **AND IT SHIPPED THE NEXT DAY (2026-12-29), CONFIRMING THE RE-SIZE: wiring, ~45 lines, 17 of 17 cross-tier
cuts byte-identical on the TRACE and `-o`.**  The fix is to install the SAME `CMixtureResident` the owner path
installs, with every mixture move weight ZEROED.  ★ The sibling probe predicted the size and the shape, which
is the strongest result this section has produced — **run the nearest supported sibling first** is now a
measured method rather than a suggestion.
⛔⛔ **BUT READ THE LEDGER HONESTLY: the lift took `C::Port` 12 → 13.**  The blanket refusal had made every
no-owner `-m <mixture>` run unreachable, so SIX compositions with a second substitution owner were unreachable
too; lifting it made all six reachable and ✔ all six PANICKED (exit 101) against a reference that exits 0.
⇒ **"the remaining work is consistently SMALLER than the registers say" is NOT what this one measured.**  The
*sizing* was smaller, the *queue* got longer, and both are true at once because a blanket refusal hides its own
compositions.  ★ THE TRANSFERABLE FORM: before predicting that lifting a row shrinks the queue, ask **what
else that refusal was making unreachable** — and for a guard keyed on a MODEL rather than a flag, the answer is
every flag that model could be combined with.  ⚠ The new row is also the FIRST in a while that is not an
assembly: an override law needs pieces the port does not have (no `BlockyRateMatrix`, and the rule keeps one
SPARSE).  Port-debt I-37.

⚠ It CORROBORATES the cluster without establishing it: I-23's `--summed-out-msa × --sample-cmixture` gap is
**85.10 nat** on a different call path, and neither has been traced to a common site.  One row measured, four
still read off their own prose.

⛔ **DO NOT PLAN FROM THIS PARAGRAPH.**  It is assembled from what the rows SAY, and on 2026-12-28 alone four
stated reasons were refuted by measurement: the β blocker (overstated), the MTM blocker (overstated), the
codon blocker (the guard stood in front of working code), and the `calibrate-weights` blocker (refuted for
the second time).  ⇒ before treating these five as one lever, measure one of them — the cheapest is the
re-classed `-m <mixture>.json` row, whose reference leg is already known to run at exit 0.

### The remainder

| row | state |
|---|---|
| `--replica × --summed-out-msa` | blocked on GitHub **#76** (= **#78**, one line — see I-32) |
| `--rung-concurrency` | parallelism only; a serial run samples the same chains |
| `calibrate-weights` on a codon model | I-33 — mechanism unknown, reference leg suspect, next step is a ≥ 6-taxon fixture |

### Why this framing rather than a row count

A row count answers *"how many refusals are there"*; it does not answer *"how many distinct pieces of work"*.
✔ Measured today: three rows that share one function, two rows that were not in the funded queue at all, and
two rows whose shared upstream cause is a single line of reference code.  ⇒ **the row count has been both
over- and under-stating the work, in different places, at the same time** — which is why each cluster claim
above carries its own evidence marker.
