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

## 4. ⬜ NEXT — self-invalidating blockers

Cause 4, fixed mechanically. `cited-absences.ts` (2026-12-28) proved the shape for one claim type:
re-run the row's own stated grep and fail when the symbol it calls absent is present. Extend it so each
`C::Port` row declares a **machine-checkable predicate** — a symbol that must still be absent, or a
cross-tier probe that must still diverge. ⇒ the census tells you when a row became portable, instead of
you finding out by re-measuring 15 rows by hand.

⚠ Scope honestly: the cited-absence census **moved no burn-down figure** when it shipped. Its value is
that the next stale claim cannot survive thirteen days, not that it unblocks rows today.

## 5. ⬜ NEXT — re-class the terminal rows out of `C::Port`

5 of the 15 are reference-defect refusals that **must never be lifted** (lifting one means reproducing
a quantity the reference computes wrongly). They sit in the Port denominator making the queue read 15
when the genuine remainder is ~10, and they get re-examined because they look like work. Give them a
terminal class, the way `--auto`/`--chains`/`--asdsf` became `DroppedBecause` by owner exception.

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
