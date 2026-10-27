# Gate-blindness audit — which gates are blind BY CONSTRUCTION? (Batch G, 2026-10-27)

Three consecutive batches (B2, B3, Cluster H) found real, shipped defects that **every existing gate was
structurally incapable of seeing**. This is a reusable map of what each gate actually compares, so the
uncovered cells can be enumerated instead of rediscovered one defect at a time.

**The one-line thesis.** A gate is only as strong as the *pair of tiers* it compares. The port has three
tiers — **TS** (`npx tsx ts/cli/evolmoves.ts`, the reference), **native** (`rust/target/release/evolmoves`),
**wasm** (`engine_run_mcmc_native` and friends, in-process) — and a gate that does not put TS on one side of
the comparison cannot see a port divergence, however many assertions it makes.

---

## 1. Headline counts

| | |
|---|---|
| `native-cli-*.test.ts` suites | **66** |
| …that compare native against **TS** | **44** (and ~25% of the tests *inside* them are native-only assertions riding along) |
| …that are **two-hop** (native vs wasm — both sides the same Rust fn) | **3 files / 81 tests**, incl. `native-cli-parity.test.ts` at **71 tests**, the largest native gate |
| …that are **zero-hop** (native only: self-consistency / hardcoded strings) | **16 files** |
| …that never spawn the binary at all (in-process wasm-vs-TS, despite the `native-cli-` prefix) | 2 (`loadmodel`, `ordered-edges`) |
| `engine-logsub-parity.test.ts` | 212 describes / ~1012 tests, all **wasm-vs-TS** |
| cargo tests | **179**, of which **ZERO** compare a likelihood, a move or a trajectory against TS |

**Owners with no native-vs-TS gate at all: 0 after this batch** (3 were added below). **Tree priors with no
native-vs-TS gate before this batch: 12 of 14.**

---

## 2. The four blindness mechanisms

1. **TWO-HOP.** The gate compares the native binary to a wasm/Rust-lib call. Both sides are the *same Rust
   code*, so it validates CLI→config wiring and says nothing about TS. `native-cli-parity.test.ts` (71
   tests) is the big one — and it was the **only** coverage of the 14 Mode-2 tree priors.
2. **ZERO-HOP.** The gate runs only the native binary and asserts self-consistency (straight-run ==
   resume-run) or a hardcoded stderr string. A systematic native-vs-TS divergence is reproduced identically
   on *both sides* of a same-tier comparison and passes. **The entire resume family — 10 files, 33 tests —
   is this.**
3. **NON-DEFAULT WEIGHTS.** A gate that passes `--weight-X 0` is blind to a narrowed move surface. Also
   `--class-weight-topology 1`, which *neutralises* the CLI default of 3.
4. **INTERACTION-ZEROING.** A defect needing two move classes live *together* is invisible to a gate that
   runs them separately. In `engine-logsub-parity`: **73 describes run `treeScale + branchSlide` only**, 38
   zero every Mode-1 builtin, 50 run no chain at all, and exactly **one** describe runs ≥9 builtins together.
   That is how the live plain-`--time-tree` branch-length bug shipped.

---

## 3. Inventory — `native-cli-*.test.ts` by comparison class

`native-vs-TS` = the only class that validates the port. Weight column: **DEFAULT** = no `--weight-*` flags.

### 3a. Two-hop and zero-hop (cannot see a TS divergence)

| file | class | tests | what it actually proves |
|---|---|---|---|
| `native-cli-parity` | native-vs-wasm | **71** | CLI flag→`NativeRunConfig` wiring reproduces the wasm pipeline. Every owner describe zeroes `branch/node/align/spr/spra-pendant-mtm`; **all 28 Mode-2 tests zero all seven Mode-1 movers**. Chain is Rust-vs-Rust on both sides. |
| `native-cli-trajectory-hash` | native-vs-wasm | 7 | per-move digest native == wasm; proves the rayon/SIMD bit-neutrality, not TS equivalence. |
| `native-cli-move-weights` | native-vs-wasm | 3 | newly-wired mover flags reach the config; `pruneGraft` + `reattachMtm` zeroed in every case. |
| `native-cli-resume{,-cat,-gtr,-gy94,-indel,-mixdom,-mixture,-mode2,-percolumn,-scalar}` | **zero-hop ×10** | **33** | native-straight == native-resume. 4 of them additionally zero every align and topology move (`NOREALIGN`). |
| `native-cli-latent-state-refusals` | zero-hop | 19 | exit codes + stderr needles. |
| `native-cli-flag-surface` | zero-hop | 11 | refusal-message pins. |
| `native-cli-faithfulness-nits` | zero-hop | 6 | exit codes + stderr fragments. |
| `native-cli-profile-mixture-siblings` | zero-hop | 7 | **premised on unverified TS behaviour** — its header asserts "the TS CLI SUCCEEDS on all five", checked by hand, never by the gate. |
| `native-cli-branch-site-moving` | zero-hop | 2 | TS side deliberately omitted (TS hits the gapped-codon realign crash). |
| `native-cli-launch` | zero-hop | 3 | native-launch == native-mcmc; its header states native-vs-TS launch is *not* asserted. |

### 3b. Partial blindness *inside* the `native-vs-TS` class

- `native-cli-final-target`: only **2 of 8** tests compare TS.
- `native-cli-auto-imply`: **4 of 9** are native-vs-native.
- `native-cli-mutsel-topology`: isolates one mover per test and **zeroes reattachMtm everywhere**, so MutSel
  at its documented default invocation is covered by this file not at all.
- `native-cli-consensus-{tree,alignment}`, `native-cli-build-manifest`: genuine cross-tier gates with **no
  native chain run** (hardcoded trace / TS-generated trace / static manifest).
- Owner-construction blindness: `cat-profile-informed`, `electric-monk-mixture` and 8 of the 12 owners in
  `default-weights-parity` have their move surface switched off by the owner itself.

### 3c. `engine-logsub-parity` (wasm-vs-TS, 212 describes)

| shape | describes |
|---|---|
| value-only, no chain | 50 |
| all Mode-1 builtins explicitly zeroed (the Mode-2 family + ancestral) | 38 |
| `treeScale + branchSlide` only (every align + topology move omitted ⇒ 0) | **73** |
| one align or one topology move + treeScale/branchSlide | 36 |
| ≥4 builtins simultaneously | ~12 |

All 38 Mode-2 describes pass the same literal 12-key zero map, so **the dated time-tree is never gated
against TS with an alignment move live**.

### 3d. cargo (179 tests)

24 are TS-derived but all at **data/spec level** (fixture JSON, registry dumps, an npm RNG golden); 150 are
Rust-internal; 2 are wasm-derived cross-build goldens; 3 are migration pins transcribed from pre-refactor
Rust. **No cargo test compares a likelihood, a move or a trajectory against TS.**

---

## 4. Probe results — what was still blind, by MEASUREMENT

Every cell below was run as native `--reproducible mcmc` vs `npx tsx ts/cli/evolmoves.ts mcmc` with
**identical flags and no `--weight-*` overrides** unless stated, comparing the output Stockholm byte-for-byte.

### 4a. Clean — byte-identical native == TS (previously ungated)

| cell | result |
|---|---|
| `--mixdom`, `--branch-site-omega`, `--branch-site-omega-moving` @ default weights (the 3 owners absent from the 12-owner sweep) | **byte-identical**, non-vacuous |
| the **14 Mode-2 tree priors** @ default weights with realign live — yule, birth-death, growth-exp, growth-logistic, fbd, bdsky, bdsir, phydyn, epiinf, masco, bdmm, seir-phydyn (+ 4 × `--strict-clock`) | **all byte-identical**, realign moves firing |
| `--trait-ctmc --trait-bssvs` @ default weights | byte-identical |
| **gy94 × dated topology × realign** (`TopoSet::ALL` permits it; gated by nothing) | byte-identical; dated MTM 11/25 accepted, 8 topo-Δ, all 3 realign moves live |
| gy94 × BMTR(w6), mutsel × BMTR(w6) | byte-identical, 7/15 and 5/15 accepted with topo-Δ |
| `--sample-cat --time-tree`, `--mixfrag`, `--sample-mixfrag`, `--partition-model unlinked-gtr`, sliceBranch(w1) no owner | byte-identical |
| **cross-tier resume** for base TKF92, `--sample-indel`, `--gtr`, `--gamma 4`, `--sample-cat`, `--mixdom`, `--sample-raser` | all four legs byte-identical, **incl. native-resume == TS-resume** |

### 4b. Defects found — fixed in this batch

| cell | before | after |
|---|---|---|
| `--summed-out-msa --gtr` | **both exit 0, outputs DIFFER (byte 31)** — a silent wrong answer | refused by name |
| `--summed-out-msa --invariable` | **both exit 0, outputs DIFFER (byte 31)** | refused by name |
| `--summed-out-msa --gamma 4` | native **PANIC 101**, TS exit 0 | refused by name |
| `--summed-out-msa --sample-indel` | native **PANIC 101**, TS exit 0 | refused by name |
| `--summed-out-msa --sample-cat` | native **exit 0 RUNS**, TS exit 1 refuses — native emitted a trajectory the reference rejects | refused by name |
| `--summed-out-msa --sample-raser` | native **PANIC 101**, TS exit 1 | refused by name |
| `--sample-cat --weight-slice-branch 1` | native **PANIC 101**, TS exit 0 (zeroes the move) | **byte-identical** (native mirrors the zeroing) |
| `--sample-raser --weight-slice-branch 1` | native **PANIC 101**, TS exit 0 | **byte-identical** |
| `--mixdom --weight-slice-branch 1` | native **PANIC 101**, TS exit 0 | **byte-identical** |
| `--summed-out-msa --weight-slice-branch 1` | native refused (exit 1), TS exit 0 | **byte-identical** |

### 4c. Defects found — TS-side, reported and pinned, not fixed

| cell | behaviour |
|---|---|
| `--sample-gy-omega` / `--sample-site-omega` + `--resume` | TS writes a checkpoint (exit 0) then **dies on resume**: `Error: Symbol 'T' not in alphabet` — the snapshot stores codon sequences and the resume decodes them against the nucleotide alphabet. The native resumes correctly. |
| `--summed-out-msa --checkpoint` | TS writes a checkpoint (exit 0) then dies with `Error: unknown StateSlot kind: 'AncestralSeqs'` — an unregistered slot codec, i.e. TS silently writes an unresumable checkpoint. The native refuses the write upfront. |
| `-m lg-c10.json --gtr` (GTR × a blocky profile-mixture model) | TS dies with a raw wasm `RuntimeError: unreachable` + Node stack trace deep inside `felsenstein_batch_columns_log_prob`, instead of refusing at config time. The native refuses cleanly by name. Neither tier produces a wrong answer. |

---

## 5. Plan corrections

1. **Part-3 item (b) does not reproduce.** `--sample-cmixture --gamma 4` was recorded as "panics natively
   while TS exits 0". Both tiers now refuse cleanly with the *identical* message — Cluster H's
   `factorComposition: 'folded-exclusive'` → `conflictsWith` derivation closed it. Stale.
2. **Part-3 item (c) does not reproduce.** "`-m lg.json` crashes TS under a cmixture path" — measured, both
   tiers give clean named refusals; and the variant the code comment actually asserted (`-m lg.json
   --summed-out-msa` "CRASHES the TS tier outright") is **byte-identical native == TS**. Both retracted.
3. **The `summed-out` `ownsSubstitution` question is settled — the opposite way from the brief's framing.**
   It was recorded as drift that Cluster H's derivation "does not reach". Flipping it is *wrong*:
   `checkFactorExclusivity` groups on that boolean, so `ownsSubstitution: true` would newly refuse
   `--summed-out-msa --gtr`, and `ancestral-target.ts`'s `seqOverride` **reads `p.sub`** (`ell` →
   `logServiceA(full, p, …)`; `drawAncestralSeqs(…, p.sub, …)`), so a *folded* generator composes by
   construction. TS's own override-collision check (`validateLikelihoodOverrideOwnership`) operates on the
   override **maps**, not the registry boolean. So the declaration is correct as-is and the missing guard
   was on the native side.
4. **B2-e's premise went stale and the record was wrong.** It installed a `die()` on
   `--summed-out-msa --weight-slice-branch` because "TS deliberately KEEPS sliceBranch live here". Cluster H
   then gave every `override-single-class` owner a derived `disablesMoves: ['sliceBranch']` *and* a generic
   applicator to act on it. Measured: TS prints `DISABLED move(s) [sliceBranch]` and its output is
   byte-identical to the no-flag run. The refusal was the native refusing what the reference runs — and the
   hole was far wider than summed-out (three owners were *panicking*).
5. **The claim that "every `native-cli-*` owner gate is two-hop" is too strong.** 44 of 66 do put TS on one
   side. The accurate statement is narrower and worse: the *largest* gate is two-hop, the *entire resume
   family* is zero-hop, and only ~8 tests anywhere compare the two tiers at genuinely default move weights.

---

## 6. The new gates

- **`ts/__tests__/native-cli-combination-matrix.test.ts`** (backlog #174) — a data-driven sweep over
  (owner × move-class × mode) emitting native-vs-TS byte-identity per cell at DEFAULT weights, with
  non-vacuity read off the TS acceptance report and a `SKIPPED` list that declares every uncovered cell
  **with a reason** (asserted non-empty by a test, so it cannot rot into a comment).
- **`ts/__tests__/native-cli-resume-cross-tier.test.ts`** — the fix for the resume family's zero-hop
  blindness. **It needs no checkpoint interop**: each tier resumes its *own* checkpoint, and all four legs
  are asserted separately so a failure names which one broke:
  `native-straight == TS-straight`, `native-straight == native-resume`, `TS-straight == TS-resume`, and
  **`native-resume == TS-resume`** — the leg nothing gated before.
- **`owner_caps_slice_branch_matches_registry`** (cargo, `engine/move_classes.rs`) — the first cross-check of
  an `OWNER_CAPS` *move* flag against the TS registry, enabled by deserializing `disablesMoves` /
  `factorComposition`. One-directional by design: TS disables ⇒ the engine must refuse (the other way is a
  silent mis-score); engine stricter than TS is allowed but must be **named** in `ENGINE_STRICTER` with a
  reason. It caught the stale `summed-out` entry on its first run.

---

## 7. The `TERM_OPS` descriptor table — MEASURED, and declined with reasons

The batch brief proposed collapsing "~43 of ~89 `run_move` arms" — the near-identical term-op slides — into
PURE DATA plus a registry of pure functions keyed by tag. `rust/src/engine/state.rs`'s `run_move` has **81
numbered arms, 63 of which draw `sample_normal`**, so the premise looks right from the outside. It is not
right at the level byte-identity depends on. Three nominally-similar scalar slides:

| | arm 106 `trait.rateSlide` | arm 18 `coalescent.NeGibbs` | arm 114 `mixfragExtSlide` |
|---|---|---|---|
| rng draws | `sample_normal` (2) + accept (1) | **N propose draws + retry loop, NO accept draw** (`kind:'gibbs'`) | `rng.random()` (index) + `sample_normal` (2) + accept (1) |
| mutation target | `trait_model` **in place**, restored on reject | `mode2.ne` | a **cloned** `mixfrag`, installed on accept |
| likelihood | recomputed, threading `Some(tm)` | **not recomputed** — Ne is prior-only, so `cur_ll` is untouched and ΔLL ≡ 0 | recomputed with a rebuilt `IndelFactor::Override` |
| prior fold | `full_prior_from_param(e_prior + trait_prior(tm), …)` | `mode2_log_prior_onto(param_prior_const + log_bl_prior(…), …)` | `full_prior_from_param(engine_prior + owner_prior − mixfrag_prior_cur + mixfrag_prior_new, …)` — **telescoped** |

The *structure* (draw → mutate → score → accept) is shared and could be tabulated. The four things that
differ are exactly the four that byte-identity rests on: the **rng draw count and order**, the
**mutate/restore target**, **whether the likelihood is recomputed at all**, and — the binding constraint —
the **float association of the prior fold**. Those three arms use three different associations, and the arms
collectively call ~14 distinct `*_log_prior` helpers in both telescoped and non-telescoped shapes.

A table that parameterised the fold would need either a per-op fold *expression* — a stored closure, which
the repo hard rule forbids precisely because it buries the parameters — or a tagged enum with one variant per
distinct association, which here approaches one variant per arm: no deduplication, and a large byte-risk
surface for no structural gain. **Declined as measured: the dedup is not available without changing bytes.**
The genuine wins in the same direction were taken instead — `MoveCtx` (INC-O1 item 6) already collapsed the
~16 run-constant parameters these arms thread, and this batch's `owner_flags` table collapsed the owner
enumeration the CLI had been spelling out per site.

---

**Still not cross-checkable, deferred by name:** the align/topology capability flags. `electric-monk` is the
only TS plugin that declares those in `disablesMoves`, and it is not an `OWNER_CAPS` row; the seven owners
that restrict align/topology hand-roll their disables imperatively in `ts/run-analysis.ts` as
`FIXED_ALIGNMENT_DISABLED_MOVES` / `FIXED_TOPOLOGY_DISABLED_MOVES`, so there is no registry field to compare
against. Closing it needs those `disablesMoves` declarations added TS-side first.
