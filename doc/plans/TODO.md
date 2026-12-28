# TODO — the ONE consolidated index

**Status: the single entry point for "what is outstanding".** Written 2026-12-18 because the answer
had fragmented across a roadmap, forty plan files, twenty-two proposals, six GitHub issues, a
forty-row debt register and a retired internal task numbering — and nobody could say what was live
without reading all of them.

⛔ **This file does not REPLACE those sources; it INDEXES them.** Each row says where the real
detail lives. A source that is finished is marked so here, which is the cheap half of the archiving
the directory policy asks for; actually `git mv`-ing the finished plans into `doc/archive/` is
named at the bottom as its own task, because it touches in-repo path references.

⚠ **Read the nesting before the lists.** We are inside a detour within a detour:

```
roadmap (the product)
└── the RUST PORT        — was on the roadmap, bumped up; `doc/plans/rust-endgame.md`
    └── the ENDGAME      — retire the TypeScript; W-tracks, two burn-downs
        └── ABSTRACTION PARITY  — restore the abstractions the port flattened  ← WE ARE HERE
```
Each level's acceptance condition is the level below it being finished, so "what is next" is
always read innermost-first.

---

## 0. ★ PORT VELOCITY — `doc/plans/port-velocity.md` (ACTIVE, opened 2026-12-28)

Why the last mile stalled and the five things that fix it, each MEASURED before being acted on.
**Two are done**: the iteration loop (a register edit went **161.70 s → 0.82 s**, 197×, by moving
`refusals.rs` out of the `[[bin]]` target) and the `native-cli` CI tier (sharded 5 ways; it had
**never completed on main**, 240 min serial against `cancel-in-progress`). **Three remain**, and they
are the ones that stop the PATTERN rather than the instance: a batch-built **fixture corpus** (the port
is measurably GATE-bound — `--shared-topology-beta` was blocked for eight days on a fixture that took
ten minutes to build), **self-invalidating blockers**, and re-classing the 5 terminal
reference-defect rows out of `C::Port`.

⇒ Read it before planning a capability increment: it is the file that says what will slow the
increment down before you start it.

---

## 1. Where we are right now — abstraction parity (`doc/plans/rust-abstraction-parity.md`)

| phase | item | state |
|---|---|---|
| 1 | spec rows · Newick-safe taxon names · NaN accept guard · `manifestRole` as a type | ✅ done |
| 2 | I5 slot-name vocabulary | ✅ done |
| 3 | **declaration layer** — what state each resident holds, and its inverse | ✅ done (17 residents, 5 censuses) |
| 3 | **the channel** — `SLOT_CODECS`, `serialize_extra`, the `Snapshot`/`NativeRunConfig`/`run.rs` flip | ✅ done (I6/I6b/I6c: format 2, 8 bespoke fields retired, the `site-nu` resume refusal LIFTED). ⚠ The **adaptation** half is still owed — it needs the operator-name vocabulary noted below |
| 4a | I8a/I8b — the PRIOR half: one `PriorTerms` registry, one fold | ✅ done (owner chose option (a); 8 spellings of which 5 disagreed) |
| 4b | I8c — the MOVE half: `run_move`'s arms | 🟡 partial — 26 of 76 arms onto five Mode-2 slide drivers (3339 → 2994 lines); 50 still spelled out, and the residue is not another family |
| 5 | ~~I9 guards derive from the tree~~ **✅ SHIPPED 2026-12-19** (one shared `engine/source_census.rs` walk; the three censuses go from 7/6/4 files to 44, closing a measured hole in the factor-source guard; port-debt I-5 closed for the engine) · ~~I10 refusal taxonomy gets a Rust home~~ **✅ SHIPPED 2026-12-19** (`rust/src/bin/evolmoves/refusals.rs`, 343 sites / 301 rows over TWO idioms; the TS trio deleted; W10-5b closed, and it found TWO measured capability gaps the `die()`-only population hid) · ~~I11 three tier downgrades~~ **✅ SHIPPED 2026-12-19** (`rust/src/global_state.rs`: 16 module-level mutable globals declared + censused, not the row's 10, and only 2 are caches; ONE of the 16 had the RAII guard the cross-test race bought, so two more were added — one of them a LIVE default-build leak whose test also had no non-vacuity check; the `BranchKey` brand and the `ExecMode` witness MEASURED to protect against nothing reachable and reported rather than built) | ✅ complete |
| 6 | I12 cap guard ✅ · I13 n-ary seating · I14 `clusterFactorDecomposition` | ⬜ mostly open |

⚠ **Two sizing facts the channel must respect**, both measured and easy to under-scope:
- **12 of 16 checkpoint residents carry an `adapt` group the slot channel does not reach.** ✔ And
  the reference has **THREE** channels, not two: `extra` (slot-keyed), `moveState` (per-operator
  `serializeState()` blobs) and `adaptWindow` (per-operator accept counters) — the latter two keyed
  on `${termName}.${op.name}`, **an operator-name vocabulary the port does not have** (Rust
  identifies operators by a `u8` move code). ⇒ the SLOT half can land now; the ADAPTATION half needs
  that vocabulary first and belongs with phase 4, which wants the same enumeration.
- **14 reference slots remain genuinely unowned** (not 31): 11 of the 31 are the `dynfield.*` family
  omitted by standing owner directive and 6 are the reference's own test fixtures. The 14 are
  `indel.rates`, `indel.multiplier`, `rates.gammaAlpha`, `rates.gammaK`, `rates.invariantFraction`,
  `mixfrag.mixture`, `nt.kappa`, `tree.branchLengths`, `time.gridMode`, `time.gridPoints`,
  `gtr.exch`, `gtr.freq`, `column.siteClass`, `cluster.toReassign` — and most are state the port
  keeps on `EngineState`/`sub.mix`/the config rather than on a resident, so they need a holder
  before they can have a declaration.

## 2. The layer above — the Rust endgame (`doc/plans/rust-endgame.md`)

| track | state |
|---|---|
| Phase A (15 increments) | ✅ complete |
| **W5** statistical-suite burn-down | 75 of 114 · 7 permanent drops · **2 portable today** |
| **W12** unit-suite burn-down | 139 of 220 · **0 portable today** (21 of 49 owed rows cite W6.B) |
| **W2** wasm-tier oracle | ✅ shipped (`test:wasm-tier`) |
| **W9** repoint the web layer onto Rust/wasm | ⬜ DEFERRED by owner directive until the burn-downs land |
| **W10** attic the TypeScript (`git rm` is its own last step) | ⬜ gated on W5 + W12 |
| **W6.B** capability ports | the blocker behind 21 of W12's owed rows |

⛔ Its §8 owner-decision register is EMPTY — all fifteen rows decided. Nothing there waits on you.

## 3. GitHub issues — 6 open, all cross-tier defects

| # | what | tier |
|---|---|---|
| 71 | `mcmc` crashes on a TWO-SEQUENCE alignment: *"BranchSliding returned null"* | **both** |
| 70 | `-m lg-c10.json --gtr` dies with a raw wasm `RuntimeError: unreachable` instead of refusing | TS |
| 69 | `--summed-out-msa --checkpoint` writes an UNRESUMABLE checkpoint | TS |
| 68 | `--sample-gy-omega`/`--sample-site-omega` + `--resume` decodes codons against the nucleotide alphabet | TS |
| 67 | a duplicate internal-node name silently MERGES two clades | **both** |
| 65 | Felsenstein bits depend on `history.tree` Set insertion order | TS (fixed on the port branch by task #12) |

⚠ Four of the six are pinned by a gate so they cannot REGRESS; a pin is not a fix, which is why
they are issues. #65 is believed closed on this branch and wants verifying before it is closed.

## 4. The port-debt register (`doc/findings/port-debt-register.md`) — 40 rows

Everything MEASURED and deliberately NOT fixed: duplicated derivations, float-order items left to
avoid a re-baseline, guards narrower than their subject, instrument gaps, capability divergences.
⛔ It schedules nothing — it is what you read when the port is done and the question is *"what did
we decide not to do, and why?"* ⚠ HAND-MAINTAINED, so a row is true when written; re-measure before
acting. Making it a CHECKED census is row **D-9**.

## 4b. The POST-RETIREMENT REFORM SWEEP (`doc/plans/post-retirement-reform-sweep.md`) — 6 seeded rows

★ **Owner directive (Ian, 2026-12-22):** matching reference behaviour we have MEASURED to be wrong
or suboptimal is ALLOWED, *"as long as we queue an audit and reform sweep for immediately after TS is
retired"*.  Every instance is TAGGED in the source with the greppable marker **`FAITHFUL-NOT-OPTIMAL`**.

⛔ A THIRD register, distinct from the two that exist: `refusals.rs` tracks what the native NARROWS,
`deferral_census.rs` tracks what is NOT YET DONE — this tracks **shipped, working, gated code that is
deliberately WORSE because the reference is**.  ⚠ Most members are DB-correct either way, so no
statistical gate will find them; and the byte gates that certify the port are what PROTECT each wart
once TS is gone — they go red on the fix.  ★ First task **R-0**: a checked census over the marker, so
the population is derived rather than remembered.

⛔ **Nothing here is actionable while TypeScript is the executable spec.**  It runs after W10-8.

---

## 5. The roadmap (`doc/plans/roadmap.md`) — 19 features still `✗` or `~`

The product-level feature matrix. Unchanged by the port; it is what the port is clearing the way
for. ⚠ Its §2 matrix is the thing to flip (with evidence) when a feature ships.

## 6. ⛔ DO NOT TAKE WORK FROM THE INTERNAL TASK NUMBERING (#100–#198)

It predates the endgame and points the wrong way (`#169` still reads *"execute feature-parity
tranches T1–T4 then retire TS"*). Every row is re-pointed in `rust-endgame.md` §7.4. ⚠ And it is a
SEPARATE namespace from GitHub issues (#1–#71) — a bare `#NNN` under 71 is probably GitHub, over
100 is probably a task.

---

## 7. Mixing levers that exist but have NO evidence

⬜ Shipped, opt-in, and **unmeasured** — each is a lever, not a recommendation, and each is waiting
on the same kind of number:

| lever | measurement owed |
|---|---|
| `--realign-branch-pick survival\|opportunity` (2026-12-18) | RFdist/sec and alignment-ESS/sec vs `uniform`, CPU-isolated |
| `--minimal-realign-envelope` | measured a **3× RFdist/sec LOSS** on reattachMtm; the *discriminating-pin* variant that might recover it is unbuilt |
| `--reattach-attach nn` + the learned `candidateScorer` | the NN-kernel thread; seam wired, training not done |

⛔ The rule they share: **a move-proposal change is judged on ESS/sec or RFdist/sec, never
moves/sec** ([[minimal-envelope-topology-mixing-loss]]). F2.10 looked like a 1.14× win on ms/iter
and was a 3× mixing loss, which is why none of these is a default.

## 8. Open proposals — 22 in `doc/proposals/`

Design documents awaiting approval or application; `doc/proposals/README.md` is the policy. ⚠ An
APPLIED proposal moves to `doc/archive/proposals/`, so a long list here means some have been applied
without being moved — also worth a sweep, and also not done here.

## Plan files: which are finished

✅ **Finished — work fully shipped, archive candidates:** `nn-kernel-kickoff` · `rust-port-branch-omega` ·
`rust-port-co3-summed-out-msa` · `rust-port-co4-burnin-adaptation` · `rust-port-co5-native-cli-flags` ·
`rust-port-codon-site-omega` · `rust-port-mode2` · `rust-port-onhistoryproposed` ·
`rust-port-onhistoryproposed-consumers` · `rust-port-tkfdp-cap2` · `rust-port-runner-i1` ·
`rust-port-a0-engine-seams` · `rust-port-bmtr-port-spec` · `rust-port-mixfrag-port-spec` ·
`rust-port-raser-port-spec` · `spec-vs-rust-audit`.

⛔ **SUPERSEDED, do not follow:** `rust-port-ts-retirement` (carries its own banner).

🟡 **Live:** `rust-abstraction-parity` · `rust-endgame` · `roadmap` · `rust-port` ·
`rust-port-optimization-phase` · `rust-port-phase1-closeout` · `rust-port-phase2-cleanup-debt` ·
`rust-port-cli-flag-subset` · `rust-port-co2-align-cosampling` · `rust-port-gpu-resident-inc-o6` ·
`decoding-warm-start-and-consensus` · `parametric-models-alphabets-proposal-init` ·
`plugin-registry` · `wasm-everywhere` · `compatibility-by-default` · `experimental-plan` ·
`desktop-native-engine-requirements` · `dp6b-annealed-repair` · `replica-ladder-and-kernel-mix-survey` ·
`aws-execution` · `jax-port` · `webgpu-port`.

⬜ **NAMED, NOT DONE: actually `git mv` the sixteen finished plans into `doc/archive/`** and fix
their in-repo path references. Not done here because it is a bulk edit across `CLAUDE.md`,
`README.md` and code comments, and a half-finished move is worse than none.

