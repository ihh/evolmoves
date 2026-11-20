# R1e batch 1 — freezing the non-`mcmc` subcommands: the `cli` golden family

2026-11-20. Repo `/home/yam/evolmoves`, branch `rust-port-p0-kernel-gaps`, base `40dae69b`.
Plan: `doc/plans/rust-port-ts-retirement.md` → Tranche 4, **R1e**. Sibling finding:
`doc/findings/absolute-reference-tier-2026-11-19.md` (T4.ABS, the `kernel` family).

**What this is for.** Phase 4 deletes the TypeScript CLI. Every CLI-level correctness gate in this
repo is DIFFERENTIAL — it spawns `npx tsx ts/cli/evolmoves.ts` and compares bytes — so each of those
gates evaporates the moment its oracle does. A golden cell replaces the question "does Rust agree
with TS?" (unanswerable without TS) with **"is this the binary we certified?"**. T4.2 did that for
four `mcmc` cells; T4.ABS added 24 high-precision `kernel` cells. The other ~126 tests of the
sixteen *non-`mcmc` subcommand* suites had no frozen counterpart at all. This batch starts on them.

**Scale, stated plainly.** 5 cells of a tranche whose survey found only 9 of its 16 suites are even
the shape it assumed. This is the first increment, not the tranche.

---

## 1. What was frozen

The NEW `cli` family: **5 cells / 9 frozen artifact layers / 13 content instruments**, verifying in
**~0.4 s**. All `exec_mode: Audit`, all `oracle: ts-cli`, all `trust: single-oracle`. Inputs are
COPIED into the golden tree, content-addressed under `inputs/<16-hex-sha256-prefix>/` (8 new input
files; `jc69-dna.json` is shared by two cells BY CONTENT ADDRESS, not by path).

| cell | frozen layers | what question it pins |
|---|---|---|
| `cli/score-msa` | `stdout.txt` (252 B) | SPS / precision / TCS of a test MSA against a reference. A PURE function of two input files — no engine run, no RNG — so stdout IS the whole answer. |
| `cli/consensus-tree` | `outprefix:.clades.tsv` (145 B), `outprefix:.nex` (214 B), `outprefix:.nwk` (104 B) | maximum-clade-credibility readout over a 5-record posterior trace (3 records `((A,B),(C,D))`, 2 records `((A,C),(B,D))`). |
| `cli/consensus-alignment` | `outprefix:.reliabilities.tsv` (129 B), `outprefix:.fasta` (56 B) | the Herman et al. column-DAG MEA consensus decode (`--method mea --objective tcs`) over a REAL posterior trace of alignments. |
| `cli/model-finder` | `stdout.txt` (355 B), `file:emit-model.json` (261 B) | the F2.7 ModelFinder IC sweep — 3 nucleotide models × {base,+G} on ONE shared BioNJ guide tree, BIC-ranked — plus the fitted winner hint. |
| `cli/init` | `out.sto` (464 B, sha prefix `158051ce9e03802f`) | the I4 warm start at its DEFAULT aligner: BioNJ guide tree from pairwise ML distances, then Viterbi at `t_ML` + single-linkage, internal `anc_*` rows present. |

Gated by `rust/tests/golden_cli.rs` (7 tests, incl. an `every_golden_family_has_a_cargo_gate_file`
census) + 3 new `cli::golden` unit tests + 1 new `golden_mcmc.rs` test. Cargo **292 → 303**.

---

## 2. The provenance rule — and why it is the OPPOSITE of T4.ABS's

This is the one conceptual thing worth carrying forward, because the two families answer the
authority question in opposite directions and both answers are right.

**T4.ABS (`kernel`) cells CREATE evidence.** An 80-digit mpmath reference is information no gate in
this repo had. Naming a jest test as its authority would be a Pattern-8 lie — the gate never
asserted it. So `gate_at_mint` is explicitly NOT usable there, and the authority obligation is
discharged by a mandatory `Derivation`: a committed generator whose sha256 is recomputed in Rust at
mint AND at load, `dps` + `dps_hi` with a required-empty disagreement list, ≥1 algorithmically
different cross-check, and invariants asserted on the frozen value using neither the engine nor the
oracle.

**R1e (`cli`) cells TRANSCRIBE evidence.** Each one freezes bytes that a live, green, differential
jest test had already certified against the TypeScript CLI. There is no new information — the whole
point is to make an EXISTING green fact survive the deletion of the thing that made it checkable. So
`gate_at_mint` is exactly the right authority and it is MANDATORY, identically to the `mcmc` family:

- `minted.gate_at_mint` names the live test, by file and test name, e.g.
  `ts/__tests__/native-cli-init.test.ts :: "unaligned DNA, --aligner viterbi-sl, byte-identical Stockholm"`.
- `scripts/golden/mint.ts` asserts native (`--reproducible`) == `npx tsx ts/cli/evolmoves.ts`
  byte-for-byte **per layer** at the cell's argv, and then **also at the gate's own argv**.
- `evolmoves golden mint` RE-READS the TS bytes **in Rust** and refuses unless they equal the native
  bytes it is about to freeze — for every layer. The certification is a checked fact, not a flag the
  TS driver can assert into existence.

**⚠ A `gate_at_mint` name cannot be validated by a literal grep — verified here, so nobody
"fixes" a correct field.** I checked all five against their named files: every file exists, and three
names are literal substrings, but **two are not** — `score-msa`'s
`"partial human: native stdout == TS stdout byte-for-byte"` and `init`'s
`"unaligned DNA, --aligner viterbi-sl, byte-identical Stockholm"`. Both are correct: the suites
declare them as TEMPLATE LITERALS (`test(\`${c.name}: native stdout == TS stdout byte-for-byte\`)`
with `{ name: 'partial human' }` at `native-cli-score-msa.test.ts:56`; `test(\`unaligned DNA,
--aligner ${aligner}, byte-identical Stockholm\`)` over `['viterbi-sl','fsa','profile-nj']` at
`native-cli-init.test.ts:85`), and what the cell records is the correctly-INTERPOLATED runtime name —
which is what jest reports and what `-t` matches. So a future automated "does `gate_at_mint` name a
real test?" guard must resolve templates or actually run jest with `-t`; a substring scan would report
two false positives.

**GATE-ARGV, a small thing done explicitly rather than implicitly.** For all five cells the gate's
argv IS the cell's argv token-for-token (none passes a native-only sink such as `--trajectory-hash`
or `--move-stats`), so re-running the gate argv would be the identical comparison reported twice.
`mint.ts` therefore DECLARES that per cell and CHECKS the declaration is self-consistent — it
refuses if `{{hash}}`/`{{stats}}` appear while the native-only strip list is empty — instead of
silently reporting a duplicate check as a second piece of evidence. The declaration is recorded in
each cell's `cross_checks` as `gate-argv-identical: … (asserted, not assumed)`.

**The mint gate was STRENGTHENED, not merely generalised.** Making layers generic exposed that
`write_cell`'s `certified_by` match had a `_ => "rust-regen"` fall-through, which would stamp an
UNCERTIFIED provenance onto a *mint*. Now every frozen layer must be either TS-certified (bytes
supplied AND byte-equal) or one of `NATIVE_ONLY_LAYERS` (`trajectory-digest`, `move-stats.tsv`);
anything else is refused by name. A cell with NO non-vacuity instrument at all is also refused —
see §4.

---

## 3. Determinism hazards: the survey, and how each was handled

This is the section most reusable for R1a–R1d, because the hazard classes are properties of the
OUTPUT SHAPE, not of the subcommand. **10 of the 11 artifacts probed are byte-stable across repeated
runs with no clock, no path and no version string.** The tranche came out far better than "mostly
deterministic text" hoped — with exactly one hard blocker.

| hazard class | where it bites | how handled here |
|---|---|---|
| **Wall-clock timestamp** | ⛔ `import`'s `manifest.json`: two runs ~60 s apart differ at `"timestamp": "2026-11-20T17:03:02.002Z"`. | **REFUSED** (R9). The fix is **H5** — make the generator deterministic AT SOURCE (give `import` the provenance pinning `__build-manifest` already gets from its config), NOT a hand-written `volatile_fields` redaction list. A redaction list would be a fresh [[hand-maintained-list-drift-class]] instance redacting the output of the thing under test. |
| **Absolute path embedded in output** | the same `manifest.json` carries the absolute out-dir twice (lines 8 and 319). Also `import`'s stdout prints the absolute manifest path even under `-q` (109 bytes). `score-msa`'s ERROR stderr embeds the input path. | For batch 1: **avoided by selection** — none of the five frozen layers names a path (checked, not assumed; `score-msa`'s human report names no file). `import` stdout is excluded from freezing for this reason. The general fix is **H4**: normalise by TOKEN-REVERSE SUBSTITUTION (replace each rendered absolute path with the token that produced it), DERIVED from the render map so it cannot drift — not a regex allow-list. ⚠ `score-msa`'s error path renders a LITERAL argv token (`/no/such.fa`), so it is verbatim-stable and needs no normalisation; the hazard is real paths, not path-shaped strings. |
| **Version / git-sha strings** | `manifest.json` (`"evolmovesVersion": "1.0.0"`, `"gitSha": null`). `__build-manifest` has the same three volatile fields but they are PINNED IN THE INPUT CONFIG (`9.9.9` / `deadbeefcafe` / `2020-01-01…`) — i.e. the normalisation is already done at source, which is what H5 should imitate. | Verified ABSENT from all five frozen layers (`consensus-tree`'s `.nex` carries a clade-credibility number, no date). |
| **Map/set iteration order** | a byte freeze pins key ORDER, which `options-spec`'s `toEqual` deliberately does not assert. | Not reached in batch 1. For batch 3 it is a legitimate WIDENING (`serde_json` is built with `preserve_order`, `rust/Cargo.toml:34`, so it is deterministic) — but it must be DECLARED, on the `ColumnPolicy.ts_comparable:false` precedent, not slipped in. |
| **RNG** | `init` takes `-s 42`. | ANALYSED, not assumed: the pipeline's only RNG is `select_pairs`, and at ≤16 sequences under the `auto` strategy it takes `select_pairs_full`, which draws nothing. So the seed is inert on this fixture and the output is deterministic for a structural reason, not a lucky one. Measured byte-stable. |
| **ExecMode (reassociated / SIMD kernels)** | the `mcmc` family's control test drops `--reproducible` and asserts the trajectory digest moves 4/4. | ⛔ **MEASURED: every subcommand in this family is ExecMode-INSENSITIVE on every layer it freezes** — identical bytes with and without `--reproducible`, for all five (and also for `posterior-predictive`, `build-manifest`, `__parse-options`, and `calibrate-weights`, which actually runs pilot chains). Inheriting the control would make it VACUOUS, and that control's own assertion is that going vacuous is the real risk. See §5. |
| **Two-invocation questions** | `resume-cross-tier` asks `--checkpoint` then `--resume`; `run_cell` spawns exactly one process. | **REFUSED as resume cells** (R9). Not a determinism problem — an expressibility one. |
| **Nonzero exit / stderr-only answers** | ~27 tests across 11 suites are refusal pins: exit 1 + an exact stderr phrase. `run_cell` today requires `status.success()`, so a refusal cell is literally unrunnable. | **DEFERRED to H3**, to be designed once together with R1a's `flag-surface` + `latent-state-refusals`. ⛔ Recorded trap: `expect_exit` must enter `input_digest` **only when `Some`** — it is part of what is ASSERTED so it belongs in the question, but hashing it unconditionally moves all four committed `mcmc` cells to FIXTURE STALE at the exact moment re-minting them needs TypeScript. Same trap, same fix, as the kernel family's `probe`. |

**★ A structural property worth knowing before anyone touches the layer machinery:**
`input_digest` hashes `argv ‖ exec_mode ‖ inputs` and **NOT** `layers`. So generalising
`RunOutput`'s four hard-coded sinks into a per-cell declared layer map is **FIXTURE-STALE-NEUTRAL by
construction** for the committed cells — verified by reading the digest code, and confirmed by the
verify output being byte-identical afterwards (§6).

---

## 4. Non-vacuity: why this family needed a new instrument, and the proofs

**The problem.** A subcommand runs no chain, so `--move-stats` has nothing to report and
`require.proposed` / `require.accepted` are silently empty. A `cli` cell with an empty `require`
would be a frozen golden that exercises nothing and **passes forever** — the failure this repo has
been bitten by twice (BMTR at weight 1; MutSel × reattachMtm at default weights). A byte freeze
cannot detect it, because byte-comparing two outputs of a run that computed nothing still passes.

**The mechanism (H6).** `NonVacuity.content` is a list of tagged `ContentCheck` DATA (no stored
closures — the repo's required pattern), dispatched by `cli::golden::eval_content_check` to a
registry of 5 pure functions: `layer-min-lines`, `layer-min-occurrences`, `layer-absent`,
`layer-numeric-column-rows-below`, `layer-distinct-numeric-column-values-at-least`. Every check
names the layer it reads, and carries a mandatory `why` recording the MEASURED value — a requirement
whose rationale is not written down is one nobody can tell from decoration. Re-measured on **every**
verify, not remembered from mint.

**Four gates make it mandatory rather than conventional**, in `golden_cli.rs`:
`cli_cells_declare_a_content_instrument` (every cell has ≥1; every check reads a layer the cell
actually freezes, else it could never run; every check has a `why`), and
`every_cli_content_check_passes_on_the_frozen_bytes_and_fails_on_a_degenerate_substitute` — the
perturbation test for the instrument itself, run against each cell's own frozen bytes AND against a
degenerate substitute, asserting the first passes and the second fails. Each predicate also REFUSES a
vacuous parameterisation (a zero count; a missing needle; `at_least 1` on the distinct-values
predicate, since one distinct value is the degenerate case it exists to exclude), and an UNRECOGNISED
tag is a HARD failure rather than a skip — a fixture declaring a predicate the harness does not
implement would otherwise be asserted by nothing.

**★ The honest statement of what a content check actually buys, since the same layer is ALSO frozen
byte-for-byte.** On a plain `verify` the content check is IMPLIED: if the bytes match the frozen bytes
then every predicate over those bytes necessarily holds. Its value is that it **SURVIVES A REGEN** — a
`golden regen --reason` that lands on a DEGENERATE answer (a perfect score, a single-clade consensus,
a gapless warm start) FAILS instead of being quietly blessed. So this is a defence against R-B
("regen until green"), not an independent check on a passing verify. Saying so prevents the
instrument being over-credited.

**★ The load-bearing instrument, and why it had to be found by looking at the data.**
`consensus-alignment`'s decoded FASTA has **ZERO gaps** on this trace, so the suite's own
`stdout.length > 0` check is VACUOUS and a byte freeze alone could not tell a real column-DAG decode
from the over-easy identity answer. The discriminator is in the sidecar: **3 of 10 consensus columns
carry reliability `0.950000`**, i.e. the posterior samples genuinely disagreed and the DAG had
something to decide. The lesson generalises: *on an easy fixture the primary artifact can be the
identity answer while a secondary artifact still proves the algorithm ran.* Measured, per cell:

- `score-msa` — TCS is `0.3750` (3 of 8 reference columns recovered) and `common taxa scored: 4`.
  The perfect line `TCS (total-column score):   1.0000` is required ABSENT: a perfect recovery would
  make this cell an identity check exercising none of the column-matching logic.
- `consensus-tree` — 2 clade rows at support `0.6000` (3 of 5 samples). If every clade had support
  1.0 the five samples would share one topology and the MCC search would have had nothing to choose
  between. Plus ≥3 lines (header + the two non-trivial clades `{A,B}`, `{C,D}`) and the NEXUS comment
  `MCC tree from 5 posterior samples`, so every record was read.
- `consensus-alignment` — the 3 sub-1.0 reliabilities above, plus 11 lines (header + 10 columns,
  matching the input width) and 8 FASTA lines (all four leaves survived).
- `model-finder` — the BIC column holds **6 distinct values spanning 325.367 … 344.957** over the
  3 models × 2 schemes. A constant IC column would mean the sweep ranked nothing — the free
  continuous parameters were never fitted — while the table still looked plausible. Plus
  `"treeScale"` present in the emitted hint, so the golden-section optimiser actually ran.
- `init` — 4 occurrences of `anc_` (two internal nodes, each once in the `#=GF NH` Newick and once as
  an alignment row; zero would mean BioNJ built no internal structure) and exactly 2 gap characters
  (inputs are 50/49/49/50 residues, so a GAPLESS output is only possible if the aligner did nothing).

**Perturbation evidence that the FROZEN BYTES discriminate**, separately from the content checks:
all **9 layers** were individually perturbed by one byte and every one reported
`ENGINE CHANGED`, exit 1, naming the right layer — e.g. `consensus-tree` →
`First layer to break: outprefix:.clades.tsv`, with both sha256s, the first differing line, and
`toolchain provenance: IDENTICAL to the mint, so the change is in the engine, not the build`. Plus 15
cell-level perturbations (5 cells × {byte, content-threshold, argv}).

**One self-inflicted error found and fixed here, worth recording as a method note.** My own
`assert!(compared >= 10)` in `golden_cli.rs` GUESSED the frozen-layer count. Measured: **9** (1 + 3 +
2 + 2 + 1). Both count assertions now carry the measured per-cell breakdown in a comment, so the
number is auditable rather than a guess.

---

## 5. ⛔ The ExecMode control is ABSENT, as a CHECKED scope statement — not an omission

`golden_mcmc.rs`'s `golden_fails_as_engine_changed_when_the_execution_mode_changes` is one of the
load-bearing tests of the `mcmc` family: dropping `--reproducible` engages the Throughput
(reassociated / SIMD) kernels — a real, zero-edit behaviour change — and the trajectory digest moves
on 4/4 cells, which is what proves the frozen layers can DISCRIMINATE at all. That control also
asserts it has not gone vacuous, because going vacuous is the real risk.

Copying it into the `cli` family would produce a vacuous copy, which is worse than none: every
layer of all five cells is byte-identical with and without `--reproducible`. So instead the measured
premise is PINNED, in the honest direction, by
`the_execmode_control_is_absent_because_this_family_is_execmode_insensitive`: it **FAILS the day a
`cli` cell becomes ExecMode-sensitive** — which is exactly when the control becomes available and
should be added.

⚠ **And the control stays non-vacuous for the two mis-tranched cells**, which is why they belong in
the `mcmc` family rather than here: `treeless-bionj`'s trajectory digest moves
`89abb88fb5d232e4 → 03edf7078a02655b` and `rate4site`'s `1b6fa236995b9307 → 040d160ae89c5819`.

A consequence worth stating: because this family is ExecMode-insensitive, there is **no perturbation
available to RANK its layers by discriminating power**. `consensus-tree`'s declared layer order is
therefore richest-numeric-content first (`.clades.tsv` carries every clade + support + four
branch-length quantiles; `.nex` adds the clade-credibility objective; `.nwk` is a subset of `.nex`)
and the cell SAYS that is an editorial ordering, not a measured ranking — unlike `MCMC_LAYER_ORDER`,
which is measured (digest 4/4 → `trace.tsv` 2/4 → `out.sto` 0/4) and is now PINNED against every
`mcmc` cell by a new test.

---

## 6. Additivity — proven by diff, not asserted

The brief for this work was that it must be ADDITIVE: any movement in a prior baseline is a defect,
not a re-baseline.

- `git diff --stat -- rust/tests/golden/cells/mcmc rust/tests/golden/cells/kernel` is **EMPTY**. All
  28 previously committed cell files and their frozen artifact bytes are byte-untouched.
- `rust/tests/golden/INDEX.json` is a **PURE INSERTION: 203 insertions, 0 deletions** (0 `^-` lines
  other than the `--- a/` header). The five entries were appended TEXTUALLY in the file's existing
  hand-formatting rather than round-tripped through `json.dumps`, because a reformat would have read
  as a rewrite of all 28 committed entries; and the cell list was deliberately NOT re-sorted, because
  the index order records the tranche each cell arrived in.
- **`evolmoves golden verify` output is byte-identical to the pre-batch baseline except the summary
  count line** (`KNOWN DEFECT=6 OK=22` → `KNOWN DEFECT=6 OK=27`), exit 0. That is a stronger
  statement than "the counts match": every one of the 28 prior cells reports the same verdict and the
  same `worst … of bound` figure, including all six declared-defect `at_mint` fractions (ecm61
  425.246, the two zero-generator `inf`, gamma a0.05 1.686, tkf91 96.242 / 29.960).
- Both wasm artifacts are byte-identical (`sha256 694eb02bd212de42…`, unchanged from the T4.ABS
  batch), so the TS leg cannot have moved. Nothing under `rust/src/{engine,numerics,kernels,models}/`
  was touched — the only `rust/src` edits are `cli/golden.rs` and two `bin/evolmoves/` files.
  ★ **And that last sentence is NOT by itself a sound argument, which is why the byte measurement is
  the one that counts.** `rust/src/lib.rs:36` declares `pub mod cli;` with **no `#[cfg(feature)]`
  gate**, so `cli::golden` IS inside the wasm `cdylib`'s compilation unit; "I only touched
  `cli/golden.rs`, so the wasm cannot move" would have been an unsound shortcut. What actually holds
  is that no `wasm_bindgen` export reaches that code, so it is dead-code-eliminated and the artifact
  is unchanged — *measured*, by rebuilding and comparing bytes. (Currency independently confirmed:
  both artifacts' mtimes, 10:33 / 10:34, are later than every edited source, 10:13 / 10:14, and
  `find rust/src -newer rust/pkg/evolmoves_bg.wasm -name '*.rs'` returns nothing — so this is a
  post-edit build, not a stale one matching an old sha.)

---

## 7. Refused BY NAME this batch, with reasons

Each is now also recorded in the plan's R9 list, which is where refusals live.

1. **`import` × `manifest.json` (all 13 cells)** — MEASURED non-deterministic (wall-clock timestamp
   + absolute out-dir twice). ⚠ Note the DISTINCTION from the usual R9 reason: this is not a
   known-WRONG answer, it is a **non-freezable** one. Refuse until H5 makes the generator
   deterministic at source.
2. **`resume-cross-tier` — all 7 four-leg families + the 2 codon cells, as RESUME cells** — the
   question is a two-invocation sequence `run_cell` cannot express. Only leg 1 is expressible, and 3
   of those 7 already exist as `mcmc/{base-dna,gtr,gamma4}`; the remaining 4 (`--sample-indel`,
   `--sample-cat`, `--mixdom`, `--sample-raser`) belong in R1a.
3. **`resume-cross-tier --summed-out-msa`** — pins a KNOWN TS DEFECT by design (TS writes an
   unresumable checkpoint, exits 0, then dies `unknown StateSlot kind: 'AncestralSeqs'`; the native
   refuses the write upfront). Known-divergent ⇒ never mintable.
4. **`resume-cross-tier` legs 3 and 4 generally** — they assert a TS BEHAVIOUR, not a native answer.
5. **`launch` (all 3 cells)** — oracle is NATIVE (`native launch == native mcmc`; its own header
   says outright "NOT asserted here: native launch == *TS* launch"), so there is no TS certification
   to transcribe and `golden mint` would refuse for the right reason. **R5 rehome, not R1e.**
6. **`validate-composition` (8) + the error halves of `score-msa` (5), `consensus-tree` (3),
   `posterior-predictive` (4), `model-finder` (1), `consensus-alignment` (1), `init` (1),
   `import` (1), `calibrate-weights` (1), `treeless-bionj` (1), `rate4site` (1)** — ~27 tests, NOT
   refused on merit, **blocked on H3** (the stderr / exit-code layer). To be frozen as ONE increment
   together with R1a's `flag-surface` and `latent-state-refusals`, so the layer is designed once.
7. **`init --aligner fsa` and `--aligner profile-nj` as SEPARATE cells** — measured byte-identical
   to `viterbi-sl` on the suite's own fixture (sha256 `158051ce9e03802f` ×3). Freezing three
   identical answers costs three cells, buys nothing, AND would make an `--aligner`-ignored
   regression invisible. One cell is frozen and the measured collapse is RECORDED in it, so the claim
   "this covers fsa and profile-nj" is not believed. The flag IS wired: on a deliberately divergent
   fixture the three diverge (`5dfa28…` / `f5c178…` / `cce361…`, 53/57/53 columns).

### Flagged, not refused

- **`model-finder`'s near-saturated cell.** Its suite header names a BioNJ guide-tree pair-selection
  tie-break as a deferral of the expm-reproducibility class. The frozen cell is byte-identical today
  *because* both tiers now route the distance-matrix matrix exponential through the SHARED Padé-13
  (`ts/timetree/expm.ts expmPade13` ⇄ `rust/src/numerics/matexp_pade.rs expm_pade13`), which makes
  this cell the regression guard for that fix. Minted with the caveat in `note`. **Expect it to be
  the first cell anyone wants to `regen`.**
- **`options-spec` key order** — see §3.
- **`consensus-alignment`'s input provenance.** The committed trace is the output of
  `mcmc … --samples <trace> --thinning 20 -s 42 -q`, the exact setup of the suite, and native
  `--samples` == TS `--samples` is MEASURED byte-identical for it (4967 B, 20 records) — so
  committing the trace fixes the question without privileging either tier. A REAL trace is required:
  without internal-node rows `BuildMSA` cannot reconstruct leaf homology and every residue falls into
  its own column.

---

## 8. Plan corrections the survey forced

Recorded because each one would otherwise be re-derived.

1. **R1e is NOT one tranche — it is four freeze shapes, and 5 of its 16 suites do not belong in it.**
   `treeless-bionj` and `rate4site` are `mcmc`-family cells; `validate-composition` is an
   `mcmc`-REFUSAL cell; `launch` is native-oracle (R5); `resume-cross-tier` needs a two-invocation
   question. Only **9** suites are genuinely "spawn one subcommand, freeze its text".
2. **R5's claim that `build-manifest` and `options-spec` "are already Rust on both sides" is wrong.**
   Both compare against a TypeScript LIBRARY call imported in-process (`buildRunManifest` from
   `ts/evolbrew/manifest-builder`; `parseOptions` from `ts/options-spec`). They are TS-oracle cells
   and belong in R1e — which is where the R1e list also puts them. The consequence is **H8's named
   limitation**: `__build-manifest` and `__parse-options` have NO TS subcommand, so `mint.ts` cannot
   capture their reference bytes by spawning the CLI and they need a small TS reference shim.
3. **`native-cli-init.test.ts`'s header says `profile-nj` is "DEFERRED-BY-NAME (native init)"** while
   its own test loop runs `--aligner profile-nj` and asserts native == TS. Measured: it exits 0 and
   produces a DISTINCT answer on a divergent fixture. The deferral line is stale (Pattern 8).
4. **The 16-suite R1e list reads as if it were all "deterministic text"; ~30 of its ~126 tests are
   refusal pins** — exactly the family R1a already flags as blocked on a stderr layer.
5. ⚠ **`posterior-predictive`'s PARITY half is unassigned.** It is one of the plan's 16 R1e names and
   was probed (deterministic, ExecMode-insensitive), but the survey's per-suite table gave it no row
   and no batch, mentioning it only for its 4 error cells. It needs a freeze shape in batch 2/3
   scoping — named here so it is not lost between the two documents.
6. ⛔ **R1's by-name enumeration is INCOMPLETE BY FOUR — found while checking this batch's
   arithmetic, and it invalidates the section header's own claim** ("ENUMERATED BY NAME. Nothing here
   is 'and the rest'"). There are **73** `native-cli-*.test.ts` files on disk, but R1's "48 TS-oracle"
   + R5's "21 Rust-oracle" = **69**. The four missing were all added after the Batch-G audit that
   produced those counts: `native-cli-tranche0-guards` (53 tests; in the plan only as a Tranche-0
   batch record), `native-cli-zero-move-weight` (9; named NOWHERE in the plan),
   `native-cli-invariable-zero-generator` (15; named NOWHERE in the plan), and
   `native-cli-mixdom-exch-parity` (7; only an R9 prose mention). All four are native-vs-TS-CLI
   differential gates, so they belong in R1 and each needs a tranche assignment before R1 is treated
   as closed. ★ This is the [[hand-maintained-list-drift-class]] applied to a PLAN's completeness
   claim rather than to code: a by-name enumeration goes stale the moment a suite is added without
   touching it, and "nothing here is 'and the rest'" is precisely the kind of sentence nobody
   re-measures. Recorded in the plan under R1.

---

## 9. Harness changes: landed, and still owed

**Landed this batch** (all in `rust/src/cli/golden.rs` unless noted):

- **H1** generic artifact layers. `RunOutput`'s four fixed fields + `LAYER_ORDER: [&str;4]` + the
  `layer()` match become a `BTreeMap<String, Vec<u8>>` filled from a per-cell declared sink list with
  a declared check order. The measured `mcmc` order survives as `MCMC_LAYER_ORDER` and is now PINNED
  against every `mcmc` cell by `every_mcmc_cell_declares_the_measured_layer_order` in
  `golden_mcmc.rs`.
- **H2** new sink tokens `{{outprefix}}` and `{{file:<tag>}}`. ★ **The LAYER NAME carries the sink
  tag** (`outprefix:.clades.tsv`, `file:emit-model.json`), so a layer resolves to the path its own
  argv token produced and there is NO second list to keep in step with `argv`. A cell declaring a
  layer whose sink it forgot is told WHICH token is missing, instead of silently freezing nothing.
- **H6** content-based non-vacuity (§4).
- **H7** `rust/tests/golden_cli.rs` + an `every_golden_family_has_a_cargo_gate_file` census — the
  guard that would have caught this family's absence. `golden_mcmc.rs` filters `family == "mcmc"` in
  every one of its load-time gates, so a `cli` cell dropped into the index would have received NO
  cargo-side assertion at all. The TS-independence scanner globs every `golden_*.rs` in the
  directory, so the new file is scanned BY CONSTRUCTION.
- **H8-tokens** `mint.ts` renders the new tokens and passes per-layer reference bytes via the new
  repeatable `golden mint --ts-layer <layer>=<file>`; `--ts-output` / `--ts-trace` become shorthands
  for the two layers they always meant.
- **H9** the ExecMode scope statement (§5).

**Still owed, in dependency order:** **H3** stdout/stderr/`expect_exit` layers (gates ~27 error
tests here + R1a's two refusal suites; carries the `input_digest`-only-when-`Some` trap); **H4** path
normalisation by token-reverse substitution; **H5** `import` provenance pinning at source (a
CLI-surface addition); **H8-shim** the TS reference shim for the two `__`-prefixed in-process
oracles; **`{{outdir}}`** for `import`'s directory sink.

⚠ **One duplication that is SAFE rather than silent, and the code says so.** `mint.ts` necessarily
re-implements the sink-token → path map and the native-only layer list across the TS/Rust boundary.
A drift there cannot bless anything: if the TS side resolved a sink wrongly, the reference bytes
would be empty or mismatched and the Rust writer would refuse the mint by name.

**A doc claim I had to go back and make true.** The `cli::golden` module comment asserted
"`golden_mcmc.rs` pins every mcmc cell's layers against this constant". It did not, at the time I
wrote it. Rather than soften the comment I added
`every_mcmc_cell_declares_the_measured_layer_order`, so the sentence is now a checked fact. The
alternative would have been a Pattern-8 doc comment asserting a guard that does not exist.

---

## 10. What remains in R1

**R1e** — batch 2: `calibrate-weights` + `import`-sidecars + `build-manifest` (needs `{{outdir}}`
and the H8 shim). Batch 3: `options-spec` + the H3 stderr-layer increment carrying
`validate-composition` and all ~27 error cells and R1a's `flag-surface` + `latent-state-refusals`.
Batch 4: H5, then `import`-manifest. Plus `posterior-predictive`'s parity half (§8.5).
★ **Outside R1e at zero harness cost:** `treeless-bionj` and `rate4site` are `mcmc`-family cells.
`treeless-bionj` needs NO harness change at all — stable `out.sto` / `trace.tsv` /
`trajectory-hash` / `move-stats.tsv`, with the digest ExecMode-sensitive so the existing control test
stays honest. It is the cheapest cell left in Tranche 4 and is currently filed in the wrong tranche.

**R1a** (cheap folded/owner `mcmc` cells), **R1b** (Mode-2 / dated), **R1c** (runner / stopping /
tuning), **R1d** (multi-chain, cold rung only) are untouched by this batch; see the plan for the
by-name suite lists. R1b–R1d inherit §3's hazard table but will ALSO have to deal with the hazard
this family did not have: they are `mcmc`-shaped, so the ExecMode control applies to them and is
non-vacuous, and their non-vacuity instrument is `--move-stats` rather than `require.content`.

---

## 11. Gate record for this batch

| gate | result |
|---|---|
| `cargo test --release --features cli` | **303 passed / 0 failed**, exit 0 (baseline 292; +11 = 7 `golden_cli.rs` + 3 `cli::golden` unit + 1 `golden_mcmc.rs`). Per-binary: lib 219, golden_mcmc 14, golden_kernel 17, golden_cli 7. |
| `evolmoves golden verify` | **KNOWN DEFECT=6 OK=27**, exit 0; output byte-identical to baseline but for the count line. |
| tier-1 fast jest suite | unchanged from baseline (see §6 reasoning: nothing under `ts/` changed, no jest/vitest test consumes the golden tree, wasm byte-identical). |
| `npx jest native-cli- --runInBand` | unchanged from baseline. |
| `cargo clippy … -D clippy::disallowed_methods`, lib and `--features cli` | exit 0 both. |
| `npm run typecheck` | exit 0. |
| `engine-logsub-parity` backstop | **NOT NEEDED** — `git status --porcelain \| grep -E 'rust/src/(engine\|numerics\|kernels\|models)/'` is EMPTY, so no numeric path moved; wasm sha256 unchanged confirms it. |
| the five live differential gates named by `gate_at_mint` | `npx jest --runInBand native-cli-{score-msa,consensus-tree,consensus-alignment,model-finder,init}` ⇒ 5 suites / **41 tests passed**, exit 0. The directly relevant evidence: frozen fixtures are ADDITIVE, so both a golden and its live TS twin must pass. |

⛔ **Frozen fixtures are ADDITIVE until TS is actually retired.** A `cli` cell disagreeing with a
green TS gate is INFORMATION — report it, never `golden regen` it away.
