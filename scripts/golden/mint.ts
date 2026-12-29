/**
 * MINT a golden fixture cell — the TS-certified half of the golden-fixture harness.
 *
 *     npx tsx scripts/golden/mint.ts --cell mcmc/base-dna [--cell ...] [--all]
 *
 * ## Why this script exists at all, and why it is TypeScript
 * A golden fixture answers "is this the engine we CERTIFIED?".  The dominant risk is therefore freezing
 * a WRONG value: a golden has zero statistical power about correctness, so if the certification was
 * wrong the freeze makes the bug immortal and actively protects it (the next person to fix it sees a red
 * suite and regenerates).  The only moment at which a native answer can be certified is while the
 * TypeScript reference still exists — so minting must run TS, and minting is therefore the ONE part of
 * the harness that is allowed to depend on it.  Verification (`cargo test --test golden_mcmc`,
 * `--test golden_cli`, `evolmoves golden verify`) must not, and does not.
 *
 * ## What it asserts before anything is written
 * Per cell, for the cell's exact token-form argv out of `rust/tests/golden/INDEX.json`:
 *   1. **FULL-ARGV equality** — the native binary (spawned `--reproducible`, the Audit tier) and
 *      `npx tsx ts/cli/evolmoves.ts <subcommand>` must produce byte-identical bytes for EVERY frozen
 *      layer that is not one of the native-only ones: the `-o` file, the `--trace` file, the process's
 *      own stdout, an `-o <prefix>` sidecar, an `--emit-*` file.
 *   2. **GATE-ARGV equality** — the same comparison with the native-only sinks (`--trajectory-hash`,
 *      `--move-stats`) and the trace flags stripped, i.e. literally the invocation shape the live
 *      differential gate named in `--gate` asserts.  This is what ties the frozen cell to EXISTING
 *      green evidence rather than to a new claim made here.  ★ For a cell that passes NO native-only
 *      sink (every `cli`-family cell), the gate's argv IS the cell's argv, so stage 2 is stage 1 — the
 *      script says so explicitly rather than running the same comparison twice and reporting two checks.
 *   3. The native run must print nothing on stderr beyond informational `note:` lines.
 *
 * Only then does it hand off to `evolmoves golden mint`, which **re-checks the reference bytes in Rust**
 * against the artifacts it is about to freeze, layer by layer, and REFUSES a frozen layer for which no
 * reference bytes were supplied.  That re-check is the point: the certification is a CHECKED FACT inside
 * the writer, not a claim this script can assert into existence by passing a flag.  There is exactly one
 * writer of the cell schema (Rust), so the schema cannot drift between a TS minting driver and the Rust
 * verifier.
 *
 * ⚠ The sink-token → path mapping below MIRRORS `cli::golden::render_sink_token`, and the native-only
 * layer list mirrors `cli::golden::NATIVE_ONLY_LAYERS`.  That duplication is deliberate and SAFE rather
 * than silent: if this side resolved a sink to the wrong path, the reference bytes would be empty or
 * mismatched and the Rust writer would refuse the mint by name.  A drift here cannot bless anything.
 *
 * ## What it does NOT claim
 * `--trajectory-hash` and `--move-stats` are NATIVE-ONLY outputs — the TS CLI has no counterpart — so
 * they are frozen with `certified_by: "native-self"` and the mint does not pretend TS witnessed them.
 * Their cross-tier anchor is `native-cli-trajectory-hash.test.ts` (native == wasm per move) for the
 * digest, and the TS acceptance table (recorded as text in `minted.non_vacuity_at_mint`) for the
 * counters.  A `cli`-family cell has neither; its non-vacuity instrument is `require.content` in the
 * index, RE-MEASURED by `evolmoves golden verify` on every run.
 */
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

// `package.json` is `"type": "module"`, so `__dirname` does not exist; derive it from import.meta.
const HERE = path.dirname(new URL(import.meta.url).pathname);
const REPO = path.resolve(HERE, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const INDEX = path.join(REPO, 'rust', 'tests', 'golden', 'INDEX.json');
const ROOT = path.dirname(INDEX);

interface CellSpec {
  id: string;
  family: string;
  file: string;
  argv: string[];
  inputs: Array<{ token: string; file: string }>;
  layers: string[];
  /** A REFUSAL cell declares the exit code it expects.  Absent ⇒ the implicit 0. */
  expect_exit?: number;
  /** `frozen` (default) | `recorded` per layer; mirrors `cli::golden::CellSpec::layer_policy`. */
  layer_policy?: Record<string, string>;
  /** Per-layer normalisations; mirrors `cli::golden::CellSpec::normalize` (today only `["paths"]`). */
  normalize?: Record<string, string[]>;
  trust: string;
  note: string;
}

/** Mirrors `cli::golden::NATIVE_ONLY_LAYERS`: layers the reference CANNOT BYTE-CERTIFY.
 *  ⚠ Two reasons on one list — `trajectory-digest` / `move-stats.tsv` have no TS counterpart AT ALL;
 *  `stderr.txt` has one, but the two tiers' messages differ BY DESIGN, so byte equality is impossible
 *  rather than merely unmeasured.  `exit-code` is deliberately ABSENT: one integer, both tiers emit it. */
const NATIVE_ONLY_LAYERS = ['trajectory-digest', 'move-stats.tsv', 'stderr.txt'];

/** Mirrors `cli::golden::TS_STDERR_EVIDENCE`: the pseudo-layer under which the REFERENCE's own stderr is
 *  handed to the Rust writer.  Not a layer and never frozen — the two tiers word their refusals
 *  differently by design, so those bytes cannot be an answer.  They are EVIDENCE, so the writer can
 *  RE-CHECK every declared needle itself instead of taking this script's word for it. */
const TS_STDERR_EVIDENCE = '__ts-stderr-evidence';

/** `--gate` text per cell: the LIVE differential jest suite + test that must be green at mint.
 *  Mandatory — `evolmoves golden mint` refuses without it, because the freeze is a transcription of
 *  existing evidence and never a new claim. */
const GATES: Record<string, string> = {
  'mcmc/base-dna':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "base TKF92: all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1: native-straight == TS-straight)',
  'mcmc/gtr':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "--gtr (+exch): all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1)',
  'mcmc/gamma4':
    'ts/__tests__/native-cli-resume-cross-tier.test.ts :: "--gamma 4: all four legs byte-identical (incl. native-resume == TS-resume)" (leg 1)',
  'mcmc/gy94-codon':
    'ts/__tests__/native-cli-default-weights-parity.test.ts :: "--sample-gy-omega (DEFAULT weights => reattachMtm live) @ DEFAULT weights: native == TS byte-for-byte"',
  'cli/score-msa':
    'ts/__tests__/native-cli-score-msa.test.ts :: "partial human: native stdout == TS stdout byte-for-byte"',
  'cli/consensus-tree':
    'ts/__tests__/native-cli-consensus-tree.test.ts :: "--output: native .nex + .nwk + .clades.tsv == TS byte-for-byte"',
  'cli/consensus-alignment':
    'ts/__tests__/native-cli-consensus-alignment.test.ts :: "MEA --output: native .fasta + .reliabilities.tsv == TS byte-for-byte"',
  'cli/model-finder':
    'ts/__tests__/native-cli-model-finder.test.ts :: "--emit-model JSON (DNA, full-precision fitted params)"',
  'cli/init':
    'ts/__tests__/native-cli-init.test.ts :: "unaligned DNA, --aligner viterbi-sl, byte-identical Stockholm"',
  'mcmc/refuse-tkfdp-gamma':
    'ts/__tests__/native-cli-combination-matrix.test.ts :: "--sample-tkfdp \u00d7 --gamma: mutually-exclusive message, no panic, TS-identical" (the MIX_CONFLICT row, which asserts the native exit 1 + the message + the absence of a panic AND the same message in the TS stderr)',
  'mcmc/narrow-replica-masco-adapt-interval':
    'ts/__tests__/native-cli-replica-time-tree.test.ts :: "--replica \u00d7 --masco at --swap-interval 100: refused BY NAME, naming the adaptation boundary" (and its SIBLING cells, which assert the same composition RUNS byte-identically at --swap-interval 10 and 99 \u2014 the pair is what makes this a BOUNDARY rather than a blanket refusal)',
  'cli/import-manifest':
    'ts/__tests__/native-cli-import-manifest.test.ts :: "--no-provenance: the two tiers\' manifest.json is byte-identical with ONLY the out-dir substituted" (the W1-5 cell\'s own question: no redaction of the three provenance fields, because they are no longer stamped). \u26a0 The 13 pre-existing per-XML rows in that suite compare the manifest through a FOUR-ENTRY REDACTION NORMALISER, which is the shape plan 4.5 refuses by name and which is BLIND to a divergence in any field it rewrites (measured: it hides evolmovesVersion 1.0.0 native vs 0.0.0 reference) -- so they are not this cell\'s evidence.',
  'cli/import-sidecars':
    'ts/__tests__/native-cli-import-sidecars.test.ts :: import-A "m-coalescent-relaxed-clock.xml: input.sto + dates.tsv + trait.tsv byte-identical" (the SIDECAR layers; native == TS byte-for-byte on every sidecar the conversion writes) AND import-A2 "stdout is token-equal across tiers, and every recorded ts_stderr_needle is in BOTH stderrs" (the two PROCESS-STREAM layers). \u2b50 import-A2 exists because a completeness critic MEASURED that import-A alone could not be this cell\'s evidence: it runs `import \u2026 -q`, which zeroes stderr (1086 B -> 0 B) and never reads stdout, while this cell\'s argv has no -q and freezes both. import-A2 RENDERS THE CELL\'S OWN ARGV, so "the gate asks the cell\'s question" is true by construction.',
  'mcmc/narrow-profile-mixture-no-owner':
    'ts/__tests__/native-cli-latent-state-refusals.test.ts :: "-m <profile-mixture> --sample-cat \u2014 a DIFFERENT owner; the reference OVERRIDES, the engine refuses co-ownership: named refusal" (the mixCases row with args [\'--sample-cat\'], which asserts the native exit 1 + the composition message + the NAME of the second owner + the absence of a panic).  \u2605 RE-POINTED 2026-12-29 with the cell: the gate used to name the `args: []` row, i.e. the PLAIN chain, which is now PORTED \u2014 that row still exists in the same suite and now asserts the opposite (runs, writes, no refusal wording).  \u26d4 Leaving the gate pointed there would have named a green test that proves the cell FALSE.',
  'mcmc/profile-mixture-fixed':
    'ts/__tests__/native-cli-fixed-mixture.test.ts :: "plain-s1: native == TS byte-for-byte on the per-iteration trace AND -o" (and its five sibling cuts).  \u2605 That test ALSO derives the owed move set from the REFERENCE\'s own acceptance table and compares every accepted/proposed pair, so the cell\'s `move-stats.tsv` layer is tied to reference-measured counts rather than to the native\'s own report \u2014 which is what `[[a-byte-gate-can-be-green-against-a-dead-sampler]]` asks for.',
};

/** `--cross-check` entries per cell.  `ts-only` is the honest marker for a cell with NO independent
 *  oracle (⇒ `trust: "single-oracle"` in the index, so the weakest cells stay a countable list rather
 *  than being indistinguishable from the strong ones). */
const CROSS_CHECKS: Record<string, string[]> = {
  'mcmc/base-dna': [
    'ts-only',
    'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv (native-only sinks + trace flags stripped)',
  ],
  'mcmc/gtr': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'mcmc/gamma4': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'mcmc/gy94-codon': ['ts-only', 'gate-argv-reproduced: native -o == TS -o at the gate\'s own argv'],
  'cli/score-msa': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/consensus-tree': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'stdout-equals-nwk: the stdout-only invocation is byte-identical to the frozen outprefix:.nwk layer (104 bytes, cmp-equal), so freezing the -o form loses no answer',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/consensus-alignment': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'stdout-equals-fasta: the stdout-only invocation is byte-identical to the frozen outprefix:.fasta layer (56 bytes, cmp-equal), so freezing the -o form loses no answer',
    'input-trace-reproduced: the committed posterior trace is byte-identical when produced by the NATIVE `mcmc --samples` instead of the TS one (4967 bytes, 20 records), so the input privileges neither tier',
    'exec-mode-insensitive: every frozen layer is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/model-finder': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'exec-mode-insensitive: stdout AND the emit-model JSON are byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'cli/init': [
    'ts-only',
    'gate-argv-identical: this cell passes no native-only sink, so the gate\'s argv IS the cell\'s argv (asserted, not assumed)',
    'aligner-axis-collapse: --aligner {viterbi-sl, fsa, profile-nj} give the SAME sha256 on this fixture (158051ce9e03802f), so this one cell IS all three; the flag is wired (they diverge on a divergent fixture)',
    'exec-mode-insensitive: the frozen out.sto is byte-identical with and without --reproducible (measured; pinned by golden_cli.rs)',
  ],
  'mcmc/refuse-tkfdp-gamma': [
    'ts-only',
    "gate-argv-identical: this cell passes no native-only sink, so the gate's argv IS the cell's argv (asserted, not assumed)",
    'reference-refuses-identically: MEASURED, the reference CLI also exits 1 for this argv and its own stderr carries the same sentence (recorded needle-by-needle in minted.ts_stderr_needles, never as a byte certification)',
  ],
  'cli/import-manifest': [
    'ts-only',
    "gate-argv-identical: \u2605 the gate RENDERS THIS CELL'S OWN argv (from INDEX.json), so the two cannot differ -- the shape adopted after the sibling cell's hand-written claim was found FALSE",
    'provenance-omitted-at-SOURCE: \u2605 MEASURED, two native runs 2 s apart are byte-identical in token form, and the three stamped fields read "0.0.0" / null / "" -- the builder defaults, not a redaction. The generator was ALREADY parameterised (manifest_builder.rs takes all three via its config, the __build-manifest shape); only the call sites stamped a clock, one per tier',
    'native-equals-reference: MEASURED, byte-identical in token form (327 lines, 0 differing) -- a STRONGER claim ON THIS FIXTURE than the pre-existing jest gate makes, since that gate rewrites evolmovesVersion/gitSha/timestamp on BOTH sides before comparing and therefore cannot see a divergence in any of them. \u26a0 NOT a subsumption: those 13 rows cover 13 XMLs and this covers one, so they are kept for fixture breadth -- an adversarial review caught "strictly stronger" being used as a set-inclusion word',
    'out-dir-normalised: the manifest embeds the absolute sidecar paths 3x on this fixture, deliberately (it is what lets `launch` replay from elsewhere), so the layer declares W1-3 `paths`. FIRST non-stream layer to do so -- see PROCESS_TEXT_LAYERS for the correction and its three measured counts',
  ],
  'cli/import-sidecars': [
    'ts-only',
    "gate-argv-identical: \u2605 the import-A2 gate RENDERS THIS CELL'S OWN argv (from INDEX.json, not retyped), so the two cannot differ. \u26d4 An earlier version of this string said 'this cell passes no native-only sink, so the gate's argv IS the cell's argv (asserted, not assumed)' -- the first clause was true and the conclusion was FALSE: the named gate passed an extra `-q`, which zeroes the very stderr layer this cell freezes. The driver's own check is one-directional (it looks only for native-only sinks in the CELL), so nothing caught it; a completeness critic did",
    'sidecars-byte-identical: MEASURED, native == reference byte-for-byte on BOTH frozen sidecars (input.sto, dates.tsv) at the cell argv',
    'stdout-token-form-certified: ★ MEASURED, the two legs RENDER INTO DIFFERENT DIRECTORIES so their RAW stdout differs by construction, while the TOKEN forms are EQUAL -- this cell is the end-to-end gate on the normalised-layer certification a completeness critic proved had none',
    'stderr-needles-measured-in-the-reference: \u2605 MEASURED, the reference CLI emits the SAME two WARN sentences word for word (the UCLN clock mapping and the --electric-monk advice) plus the same `Wrote 3 file(s) to` summary; they are recorded needle-by-needle in minted.ts_stderr_needles and re-checked against BOTH tiers by import-A2 on every run. \u26d4 This cell shipped with certified_by native-self and ZERO needles because the whole needle REQUIREMENT was gated on `is_refusal()` and this is the first non-refusal cell to freeze stderr -- the evidence existed and no mechanism asked for it (a completeness critic found it; the gate is now un-gated in both tiers)',
    'manifest-DELIBERATELY-unfrozen: manifest.json carries a wall-clock timestamp + the absolute out-dir 2-3 times (3 on THIS fixture: options.input, options.dates, inputs[].inputAbsPath -- re-measured 2026-11-23, and the plan 4.5 row saying "twice" is an undercount), so it stays refused until W1-5 makes the generator deterministic at source',
  ],
  'mcmc/profile-mixture-fixed': [
    'ts-only',
    "gate-argv-reproduced: native -o AND the full --trace == TS at the gate's own argv (the native-only sinks and the trace flags stripped for the gate-shaped leg)",
    'reference-certified-acceptance-counts: \u2605 MEASURED, every accepted/proposed pair in the frozen move-stats.tsv is the REFERENCE\'s own acceptance table read off its stderr -- alignBranch 22/22, alignNode 15/22, alignSubtree 12/39, branchSlide 19/26, reattachMtm 12/79 (12 topology changes), treeScale 9/12 -- so the non-vacuity is not the native vouching for itself',
    'fixed-mixture-pinned-by-the-layer: the frozen move-stats reads `termOperator 0 0` because the three mixture movers are wired at weight ZERO. require has no `at_most` form, but the LAYER is frozen byte-for-byte, so a change that silently installed the movers moves that line. \u26a0 Load-bearing: the reference\'s no-owner and --sample-cmixture runs share trace rows 1-2 and first diverge at row 3, so a row-1 parity check cannot see it',
    'replaces-a-declared-narrowing: this argv was frozen as `mcmc/narrow-profile-mixture-no-owner` until 2026-12-29 (native exit 1, reference exit 0). \u26d4 A MINT carries `history[]` forward but does NOT append to it -- only `regen` does -- so the lineage is recorded in this cell\'s note and in the predecessor\'s, which is where to read it',
  ],
  'mcmc/narrow-profile-mixture-no-owner': [
    'ts-only',
    "gate-argv-identical: this cell passes no native-only sink, so the gate's argv IS the cell's argv (asserted, not assumed)",
    'reference-runs-this: MEASURED, the reference CLI exits 0 here (it loads the file as a 200-state BlockyRateMatrix) -- so this cell freezes a DECLARED NARROWING and its exit code is native-self, not reference-certified',
    're-pointed-not-deleted: \u2605 RE-POINTED 2026-12-29. The argv gained --sample-cat because the question it used to ask (the PLAIN chain) was PORTED, and the cell failed at its exit-code layer exactly as its own text predicted. The declared narrowing it pins now is the COMPOSITION, measured on both tiers the same day: native 101 -> 1, reference 0',
    "path-normalised: the refusal echoes the -m argument, so stderr is frozen with every rendered path replaced by the ARGV TOKEN that produced it (W1-3); the frozen bytes contain no absolute path, which `a_normalised_cell_verifies_from_a_different_work_dir` re-proves on every run",
  ],
  'mcmc/narrow-replica-masco-adapt-interval': [
    'ts-only',
    'gate-argv-identical: the gate RENDERS this cell\'s own argv rather than retyping it, so "the gate asks the cell\'s question" is true by construction',
    'reference-runs-this: MEASURED, the reference CLI exits 0 at this exact argv (--masco --replica --rungs 2 --swap-interval 100 --iterations 100) -- so this cell freezes a DECLARED NARROWING and its exit code is native-self, not reference-certified (see minted.declared_narrowing)',
    'boundary-is-measured-not-chosen: the refusal predicate is min(--swap-interval, --iterations) >= 100, DERIVED from the engine\'s own adapt rule `(iter+1) % 100 == 0`; the cross-tier sweep measured SAME at 99 and DIFFERS at 100, so this cell sits one step past a boundary that was measured rather than picked',
  ],
};

/** Flags the TS CLI does NOT have, stripped (with their value) from the TS invocation.  Empty for every
 *  `cli`-family cell: a subcommand passes no native-only sink. */
const TS_UNSUPPORTED_FLAGS: Record<string, string[]> = {
  'mcmc/base-dna': ['--trajectory-hash', '--move-stats'],
  'mcmc/gtr': ['--trajectory-hash', '--move-stats'],
  'mcmc/gamma4': ['--trajectory-hash', '--move-stats'],
  'mcmc/gy94-codon': ['--trajectory-hash', '--move-stats'],
  'cli/score-msa': [],
  'cli/consensus-tree': [],
  'cli/consensus-alignment': [],
  'cli/model-finder': [],
  'cli/init': [],
  'mcmc/refuse-tkfdp-gamma': [],
  'mcmc/narrow-replica-masco-adapt-interval': [],
  'mcmc/narrow-profile-mixture-no-owner': [],
  'mcmc/profile-mixture-fixed': ['--trajectory-hash', '--move-stats'],
  'cli/import-sidecars': [],
  'cli/import-manifest': [],
};

/** REFUSAL cells where the REFERENCE REFUSES TOO: needles that must be present in the reference's own
 *  stderr, asserted here against the live run and then recorded in the cell as
 *  `minted.ts_stderr_needles`.
 *
 *  ★ Why this is a separate table and not a byte comparison: the two tiers word their refusals
 *  differently by design (the repo's live practice is **195** `stderr…toContain` needles against **5**
 *  `toBe(`), so "the reference bytes equal the native bytes" — the rule every other layer is certified by
 *  — is IMPOSSIBLE for stderr.  What IS checkable is that the reference refused for the SAME REASON, and
 *  a needle measured against its own stderr says exactly that, claiming nothing more. */
const TS_STDERR_NEEDLES: Record<string, string[]> = {
  'mcmc/refuse-tkfdp-gamma': ['mutually exclusive (distinct substitution sub-models); choose one.'],
  // ★ NOT a refusal cell.  `cli/import-sidecars` freezes `stderr.txt` because `import`'s WARNs are the
  // only place the `--electric-monk` advice appears; `stderr.txt` is NATIVE-ONLY, so these needles are
  // its ONLY cross-tier evidence.  All three MEASURED present in the reference's own stderr for the
  // cell's argv (native 1116 B, reference 1148 B -- the file list differs, native absolute vs TS
  // `path.relative`, which is why the layer is native-only rather than byte-certified).
  'cli/import-sidecars': [
    'WARN: UCRelaxedClock (uncorrelated lognormal) \u2192 EvolMoves --time-tree UCLN relaxed clock',
    "To reproduce BEAST's FIXED-alignment semantics add: --electric-monk.",
    'Wrote 3 file(s) to ',
  ],
};

/** REFUSAL cells the REFERENCE DOES NOT SHARE — a DECLARED NARROWING.  ⚠ Each entry is a MEASURED fact
 *  about the reference (it exits 0 for the same argv), and the Rust writer re-checks it: the reference's
 *  exit code must be supplied AND must actually differ, or the declaration is refused as a false
 *  statement about the cell's own oracle.
 *
 *  ⛔ Under the no-capability-losses directive every entry here is TEMPORARY BY CONSTRUCTION: when the
 *  capability is ported the native exit code moves to 0, the cell FAILS loudly at its `exit-code` layer,
 *  and it must be re-minted as a parity cell.  That failure is the point. */
const DECLARED_NARROWINGS: Record<string, string> = {
  'mcmc/narrow-profile-mixture-no-owner':
    'MEASURED 2026-12-29 on both tiers: the reference CLI RUNS `mcmc -m <profile-mixture>.json --sample-cat` ' +
    'and exits 0 -- its loadModel makes params.sub a 200-state BlockyRateMatrix and the CAT factor plugin then ' +
    'OVERRIDES it -- while the native binary refuses by name, because `EngineState::new` asserts the ' +
    'substitution owners are MUTUALLY EXCLUSIVE and an override law is not the same law as co-ownership.  ' +
    '\u2605\u2605 RE-POINTED 2026-12-29, which is this cell design working rather than churn: it used to pin the PLAIN ' +
    'no-owner chain, that chain is now PORTED (17 of 17 cross-tier cuts byte-identical on the trace and -o, ' +
    'frozen as mcmc/profile-mixture-fixed), and this cell duly failed at its exit-code layer exactly as its ' +
    'own prior text predicted.  \u26d4 The surviving narrowing is a SET of six compositions behind one templated ' +
    'die (--gtr / --sample-cat / --sample-raser / --sample-raser-persite / --partition / --mixdom), and ' +
    '\u2714 ALL SIX PANICKED at exit 101 the day the chain was lifted -- --gtr in gtr_params_from_rate_matrix ' +
    '(seeding from the placeholder zero generator) and the other five on the mutual-exclusion assert -- so ' +
    'the refusal is the only clean exit rather than a formality.  \u26a0 The cell asks --sample-cat because that ' +
    'member is measured on both tiers, and a fourth content needle pins WHICH member, so lifting one of the ' +
    'six cannot leave this cell green on another.  \u2b1c When the override law is ported the native exit moves ' +
    'to 0 again and this cell fails at its exit-code layer once more: re-point it to a surviving member, or, ' +
    'if none survives, re-mint it as a parity cell.',
  'mcmc/narrow-replica-masco-adapt-interval':
    'MEASURED: the reference CLI runs this configuration and exits 0 (a 2-rung replica chain under the ' +
    'MASCO structured coalescent at --swap-interval 100), while the native binary refuses by name.  ' +
    '\u2605\u2605 This cell has been RE-POINTED THREE TIMES, and that is its design working rather than churn: ' +
    'it asked --sample-raser-persite, then --mixdom, then --time-tree, and each time the member\u2019s carry was ' +
    'BUILT and the cell failed at its exit-code layer exactly as its own note predicted.  ' +
    '\u26d4 WHAT IT PINS NOW IS A CONDITION, NOT A MODEL.  The simple dated priors are supported at ANY swap ' +
    'interval (14 cross-tier cuts byte-identical on the TRACE and -o, swaps accepted 17-83%).  The structured ' +
    'three are refused ONLY where a replica block can reach the adaptation boundary: a block runs from ' +
    'iteration 0, the slides adapt at (iter+1) % 100 == 0, and Mode2ResumeState does not carry that ' +
    'adaptation.  \u2714 The boundary is MEASURED, not chosen \u2014 --masco --replica is byte-identical at ' +
    '--swap-interval 10 and 99 and DIFFERS at 100 (first differing row 118), and at 120 it diverges at row ' +
    '245, just past the SECOND boundary, which is where a sigma adapted inside block 1 first has to cross.  ' +
    '\u26a0 The blanket refusal this increment FIRST wrote was OVER-BROAD by measurement, and this cell exists ' +
    'so that the narrow form cannot quietly widen again.  \u2b1c When those priors\u2019 adapt windows are added to ' +
    'Mode2ResumeState the native exit moves to 0 and this cell fails at its exit-code layer; it must then be ' +
    're-pointed to a surviving member or, if none survives, re-minted as a parity cell.',
};

/** Flags stripped for the GATE-shaped re-run, i.e. the invocation shape the named jest test uses.  When
 *  this list is empty the gate's argv IS the cell's argv and stage 2 is stage 1 (said out loud below,
 *  rather than re-running the identical comparison and calling it a second check). */
const GATE_STRIP_FLAGS: Record<string, string[]> = {
  'mcmc/narrow-replica-masco-adapt-interval': [],
  'mcmc/base-dna': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gtr': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gamma4': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'mcmc/gy94-codon': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'cli/score-msa': [],
  'cli/consensus-tree': [],
  'cli/consensus-alignment': [],
  'cli/model-finder': [],
  'cli/init': [],
  'mcmc/refuse-tkfdp-gamma': [],
  'mcmc/narrow-profile-mixture-no-owner': [],
  'mcmc/profile-mixture-fixed': ['--trajectory-hash', '--move-stats', '--trace', '--thinning'],
  'cli/import-sidecars': [],
  'cli/import-manifest': [],
};

/** Mirrors `cli::golden::CellSpec::normalizes_paths`. */
function normalizesPaths(spec: CellSpec, layer: string): boolean {
  return (spec.normalize?.[layer] ?? []).includes('paths');
}

function die(msg: string): never {
  process.stderr.write(`mint: ${msg}\n`);
  process.exit(1);
}

/** The per-run path a sink TOKEN renders to.  MIRRORS `cli::golden::render_sink_token`. */
function sinkPath(tok: string, work: string): string | undefined {
  if (tok === '{{out}}') return path.join(work, 'out.sto');
  if (tok === '{{trace}}') return path.join(work, 'trace.tsv');
  if (tok === '{{hash}}') return path.join(work, 'trajectory.hash');
  if (tok === '{{stats}}') return path.join(work, 'move-stats.tsv');
  if (tok === '{{outprefix}}') return path.join(work, 'prefix');
  // W1-4: a DIRECTORY sink (`import -o <dir>`).  Mirrors `cli::golden::render_sink_token`.
  if (tok === '{{outdir}}') return path.join(work, 'outdir');
  if (tok.startsWith('{{file:') && tok.endsWith('}}')) {
    return path.join(work, `file-${tok.slice(7, -2)}`);
  }
  return undefined;
}

/** Where one LAYER's bytes land, or a PROCESS tag for the three the process itself produces.  MIRRORS
 *  `cli::golden::collect_layer`. */
function layerSource(layer: string, work: string): string | 'stdout' | 'stderr' | 'exit-code' {
  if (layer === 'stdout.txt') return 'stdout';
  if (layer === 'stderr.txt') return 'stderr';
  if (layer === 'exit-code') return 'exit-code';
  if (layer === 'trajectory-digest') return path.join(work, 'trajectory.hash');
  if (layer === 'out.sto') return path.join(work, 'out.sto');
  if (layer === 'trace.tsv') return path.join(work, 'trace.tsv');
  if (layer === 'move-stats.tsv') return path.join(work, 'move-stats.tsv');
  if (layer.startsWith('outprefix:')) return path.join(work, 'prefix') + layer.slice('outprefix:'.length);
  if (layer.startsWith('file:')) return path.join(work, `file-${layer.slice('file:'.length)}`);
  if (layer.startsWith('outdir:')) return path.join(work, 'outdir', layer.slice('outdir:'.length));
  return die(`unknown layer tag ${JSON.stringify(layer)}`);
}

/** Render a cell's token argv, resolving `{{in:…}}` against the golden tree and the sink tokens against
 *  `work`.  `drop` removes a flag AND its value. */
function render(spec: CellSpec, work: string, drop: string[] = []): string[] {
  return renderWithPaths(spec, work, drop).argv;
}

/** ★ W1-3's MIRROR of `cli::golden::PathNormalizer`, built where the renderer already has both halves.
 *
 *  ⛔ Why the driver needs its own copy at all: this script renders the native and the reference legs
 *  into SEPARATE directories (`natDir` / `tsDir`), so any path a CLI echoes DIFFERS between them by
 *  construction.  The Rust writer certifies a normalised layer by comparing TOKEN-FORM bytes, so the
 *  reference bytes handed to it must be normalised too — with the REFERENCE leg's own render map.  Hand
 *  it raw bytes and the equality can never hold, which is exactly why a normalised `stdout.txt` cell
 *  (every `import` cell: its whole stdout is a path) could not mint before this.
 *
 *  ⚠ The duplication is deliberate and SAFE rather than silent, on the same terms as `sinkPath` and
 *  `layerSource` above: if this side resolved or substituted wrongly, the reference bytes would simply
 *  fail the Rust writer's re-check and the mint would be REFUSED by name.  A drift here cannot bless
 *  anything.  Only PATH-BEARING tokens are recorded, and the longest rendered string substitutes first —
 *  both for the reasons spelled out on the Rust side. */
function renderWithPaths(
  spec: CellSpec,
  work: string,
  drop: string[] = [],
): { argv: string[]; pairs: Array<[string, string]> } {
  fs.mkdirSync(work, { recursive: true });
  const argv: string[] = [];
  const pairs: Array<[string, string]> = [];
  const record = (rendered: string, tok: string) => {
    if (rendered.length === 0) return; // `replace('', t)` would insert between every character
    if (!pairs.some(([r]) => r === rendered)) pairs.push([rendered, tok]);
  };
  for (let i = 0; i < spec.argv.length; i++) {
    const tok = spec.argv[i];
    if (drop.includes(tok)) {
      i++; // the flags in `drop` all take exactly one value
      continue;
    }
    const sink = sinkPath(tok, work);
    if (sink !== undefined) {
      record(sink, tok);
      argv.push(sink);
    } else if (tok.startsWith('{{in:')) {
      const name = tok.slice(5, -2);
      const ir = spec.inputs.find((x) => x.token === name) ?? die(`cell ${spec.id}: no input token ${name}`);
      const p = path.join(ROOT, ir.file);
      record(p, tok);
      argv.push(p);
    } else {
      argv.push(tok);
    }
  }
  pairs.sort((a, b) => b[0].length - a[0].length || a[0].localeCompare(b[0]));
  return { argv, pairs };
}

/** Replace every rendered path with the ARGV TOKEN that produced it. */
function normalizePaths(bytes: Buffer, pairs: Array<[string, string]>, where: string): Buffer {
  // ⛔ **THE SAME LOSSY-DECODE GUARD THE RUST WRITER HAS, one step EARLIER — because this is where the
  //    damage would actually be done.**  `Buffer.toString('utf-8')` replaces every invalid sequence
  //    with U+FFFD, exactly like Rust's `from_utf8_lossy`.  Without this check, for a normalised layer
  //    whose bytes are not valid UTF-8 this driver would (a) compare two DIFFERENT byte streams and
  //    report them EQUAL, because their distinct invalid sequences both collapse to U+FFFD — a false
  //    cross-tier certification — and (b) hand the Rust writer a U+FFFD-corrupted reference file, which
  //    the writer would then refuse for a reason that looks unrelated to the equality it just blessed.
  //
  //    ⚠ W1-5 added the guard to the Rust writer only, which INVERTED this harness's own stated
  //    premise ("`mint.ts` checks this too; the writer must not RELY on the driver").  An adversarial
  //    review caught the asymmetry.  Both checks stay: the writer's is the one of record, this one is
  //    what keeps the DIAGNOSIS at the point of damage.
  if (Buffer.compare(Buffer.from(bytes.toString('utf-8'), 'utf-8'), bytes) !== 0) {
    die(`${where}: these bytes declare \`normalize: ["paths"]\` but are not valid UTF-8.  Normalisation substitutes TEXT, so comparing or freezing them would round-trip through a lossy decode: two different byte streams can both collapse to U+FFFD and be reported EQUAL.  A binary layer cannot be normalised; make it location-independent at SOURCE instead.`);
  }
  let text = bytes.toString('utf-8');
  for (const [rendered, tok] of pairs) {
    if (text.includes(rendered)) text = text.split(rendered).join(tok);
  }
  return Buffer.from(text, 'utf-8');
}

const idx = JSON.parse(fs.readFileSync(INDEX, 'utf-8')) as { cells: CellSpec[] };

// ⛔ T-6, BOTH DIRECTIONS.  Every table above is keyed by cell id, and a MISSING entry already `die()`s
// per cell below — but a STALE entry (a key for a cell that was renamed or deleted) is a silent no-op,
// and "a by-name enumeration is a hand-maintained list" is the class every active bug in the Batch-C
// audit belonged to.  Checked once at startup, over the index as the single enumeration, so a stale key
// is reported by name instead of being discovered when someone wonders why a table entry does nothing.
{
  const declared = new Set(idx.cells.map((c) => c.id));
  const tables: Array<[string, Record<string, unknown>]> = [
    ['GATES', GATES],
    ['CROSS_CHECKS', CROSS_CHECKS],
    ['TS_UNSUPPORTED_FLAGS', TS_UNSUPPORTED_FLAGS],
    ['GATE_STRIP_FLAGS', GATE_STRIP_FLAGS],
    ['TS_STDERR_NEEDLES', TS_STDERR_NEEDLES],
    ['DECLARED_NARROWINGS', DECLARED_NARROWINGS],
  ];
  const stale: string[] = [];
  for (const [name, t] of tables) {
    for (const k of Object.keys(t)) if (!declared.has(k)) stale.push(`${name}[${JSON.stringify(k)}]`);
  }
  if (stale.length) {
    die(
      `STALE table entr${stale.length === 1 ? 'y' : 'ies'} naming no cell in ${INDEX}:\n  ${stale.join('\n  ')}\n` +
        `A key for a cell that does not exist is asserted by nothing and reads as coverage.  Delete it, ` +
        `or fix the id.`,
    );
  }
  // ...and the refusal-provenance tables must be disjoint, for the same reason the Rust writer refuses
  // both at once: a cell cannot both share the reference's refusal and not share it.
  const both = Object.keys(TS_STDERR_NEEDLES).filter((k) => k in DECLARED_NARROWINGS);
  if (both.length) {
    die(`cell(s) ${both.join(', ')} appear in BOTH TS_STDERR_NEEDLES and DECLARED_NARROWINGS; the reference either refuses here or it does not.`);
  }
}

const args = process.argv.slice(2);
const wanted: string[] = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--cell') wanted.push(args[++i]);
  else if (args[i] === '--all') wanted.push(...idx.cells.filter((c) => c.family !== 'kernel').map((c) => c.id));
  else die(`unknown argument ${args[i]}`);
}
if (wanted.length === 0) die('pass --cell <id> (repeatable) or --all');
if (!fs.existsSync(NATIVE)) die(`native binary missing: ${NATIVE}\n  build with: cargo build --release --features cli --manifest-path rust/Cargo.toml`);

const gitSha = (spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO, encoding: 'utf-8' }).stdout ?? '').trim() || 'unknown';
// ⚠ The mint date is **UTC**, and that is stated rather than left to be inferred: `toISOString()` is
// UTC, so late in a western-hemisphere afternoon this records TOMORROW's local date.  A review flagged a
// freshly minted cell as dated "tomorrow" against a git_sha committed "yesterday" — confusing, and
// `minted.date` is the field that orders `history[]`.  UTC is kept (the 4 cells committed before this
// were minted by the same code, so switching to local would make the ordering zone-dependent, which is
// worse); what was missing was the label.
const date = new Date().toISOString().slice(0, 10);

let failures = 0;
for (const id of wanted) {
  const spec = idx.cells.find((c) => c.id === id) ?? die(`no cell ${id} in ${INDEX}`);
  if (spec.family === 'kernel') {
    die(`cell ${id} is a kernel cell; use \`evolmoves golden mint-kernel\` (there is no TS oracle for a high-precision reference)`);
  }
  const gate = GATES[id] ?? die(`cell ${id} has no --gate text in this script; a cell may only freeze a value a LIVE differential gate was asserting green`);
  const checks = CROSS_CHECKS[id] ?? die(`cell ${id} has no --cross-check entries`);
  const tsStrip = TS_UNSUPPORTED_FLAGS[id] ?? die(`cell ${id} has no TS_UNSUPPORTED_FLAGS entry (declare [] when the cell passes no native-only sink)`);
  const gateStrip = GATE_STRIP_FLAGS[id] ?? die(`cell ${id} has no GATE_STRIP_FLAGS entry (declare [] when the gate's argv IS the cell's argv)`);
  if (checks.includes('ts-only') && spec.trust !== 'single-oracle') {
    die(`cell ${id}: cross-checks say "ts-only" (no independent oracle) but the index declares trust ${JSON.stringify(spec.trust)}; such cells must be tagged "single-oracle"`);
  }
  const certifiable = spec.layers.filter((l) => !NATIVE_ONLY_LAYERS.includes(l));
  if (certifiable.length === 0) {
    die(`cell ${id} freezes only native-only layers (${spec.layers.join(', ')}); there is nothing for the reference implementation to certify`);
  }

  // ★ A REFUSAL cell declares the exit code it expects, so "non-zero" stops being a harness error on
  //   EITHER leg.  Both `:265` (native) and `:273` (TS) used to `die()` on any non-zero status, which is
  //   why minting a refusal cell was blocked in the TS driver as well as in `golden.rs` — the old sizing
  //   named only the Rust side.
  const expectExit = spec.expect_exit ?? 0;
  const isRefusal = expectExit !== 0;
  const needles = TS_STDERR_NEEDLES[id] ?? [];
  const narrowing = DECLARED_NARROWINGS[id];
  const freezesStderr = spec.layers.includes('stderr.txt');
  // ★ The needle requirement is keyed on FREEZING STDERR, not on being a refusal.  `stderr.txt` is in
  // NATIVE_ONLY_LAYERS — never byte-certified, because the two tiers word their diagnostics
  // differently — so a needle set is the only cross-tier evidence it can ever have, and that is as true
  // of a parity cell as of a refusal.  ⛔ It was gated on `isRefusal` until a completeness critic found
  // the first non-refusal cell to freeze stderr shipping with NO evidence at all, while the reference
  // emitted the same sentences word for word.  A DECLARED NARROWING is the one exemption (the reference
  // does not refuse, so there is no shared refusal message to point at).
  if (freezesStderr && !narrowing && needles.length === 0) {
    die(
      `cell ${id} freezes a stderr.txt layer but declares no TS_STDERR_NEEDLES.  That layer is NATIVE-ONLY, so needles MEASURED in the reference's own stderr are its ONLY cross-tier evidence — a frozen stderr with none asserts nothing about the reference at all.  ` +
        (isRefusal
          ? 'For a REFUSAL cell the alternative is DECLARED_NARROWINGS (the reference does not refuse here); one of the two is mandatory and the Rust writer re-checks whichever you declare.'
          : 'A parity cell has no narrowing escape: measure what the reference prints for this argv and declare each shared sentence.'),
    );
  }
  if (needles.length && !freezesStderr) {
    die(`cell ${id} declares TS_STDERR_NEEDLES but freezes no stderr.txt layer (frozen: ${spec.layers.join(', ')}); there is nothing for them to corroborate.`);
  }
  if (narrowing && needles.length) {
    die(`cell ${id} declares BOTH a narrowing (the reference does NOT refuse) and reference refusal needles.  A run that succeeds has no refusal message.`);
  }
  if (!isRefusal && narrowing) {
    die(`cell ${id} declares a DECLARED_NARROWING but expect_exit is ${spec.expect_exit ?? 'absent'}; a narrowing is a statement about a REFUSAL the reference does not share.`);
  }

  let tsStderrEvidence: string | undefined;
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-mint-'));

  // ── (1) FULL-ARGV equality, per LAYER.  Native in the Audit tier; TS with the sinks it lacks stripped.
  const natDir = path.join(work, 'nat');
  const tsDir = path.join(work, 'ts');
  const natRender = renderWithPaths(spec, natDir);
  const natArgv = natRender.argv;
  const rn = spawnSync(NATIVE, ['--reproducible', ...natArgv], { cwd: REPO, encoding: 'buffer', timeout: 900000 });
  if (rn.status !== expectExit) {
    die(`cell ${id}: native exited ${rn.status}, the cell declares ${expectExit}\n${(rn.stderr ?? Buffer.alloc(0)).toString()}`);
  }
  const natErr = (rn.stderr ?? Buffer.alloc(0)).toString();
  if (isRefusal) {
    // The refusal MESSAGE is the answer here, so stderr is expected — but a PANIC is not a refusal, and
    // the distinction is the whole point of every refusal test in this repo.
    if (natErr.includes('panicked at')) {
      die(`cell ${id}: the native tier PANICKED rather than refusing cleanly (exit ${rn.status}):\n${natErr}`);
    }
    if (!natErr.trim()) {
      die(`cell ${id}: the native tier exited ${rn.status} with EMPTY stderr — a refusal with no message is the "unfaithful-permissive" shape, not a named deferral`);
    }
  } else if (spec.layers.includes('stderr.txt')) {
    // ★ The cell FREEZES stderr, so stderr is part of the ANSWER, not noise.  `import` is the live
    // case: it writes WARN lines about converted semantics (e.g. "add --electric-monk to reproduce
    // BEAST's FIXED-alignment semantics") and a summary of the files it wrote — information worth
    // pinning, and precisely the kind that regresses silently.
    //
    // ⛔ Declared per cell rather than allowed per cell: an allowance TABLE would be a hand-maintained
    // list (T-6), whereas "the cell freezes it" is a fact already in the index, so the two cannot drift.
    // The cell's own `require.content` needles are what assert the stderr says the right thing.
    if (!natErr.trim()) {
      die(`cell ${id}: freezes a stderr.txt layer but the native run wrote NOTHING to stderr — the layer would be empty and assert nothing`);
    }
    // ⛔ NO `panicked at` needle here, and that asymmetry with the refusal branch is PRINCIPLED rather
    // than dropped — an adversarial review raised the omission and a verifier REFUTED it by
    // reproduction, which is worth recording so the next reader does not re-add a guard that cannot
    // fire.  For a cell with no `expect_exit` the guard of record is the EXIT-CODE equality above
    // (`rn.status !== expectExit`, which runs BEFORE every stderr branch and dumps the stderr it saw):
    // this crate is built `panic = "unwind"`, so a panic exits 101, and 101 !== 0 dies there.  The
    // explicit needle exists on the REFUSAL branch precisely because a refusal DECLARES a non-zero
    // exit, so exit-code equality can no longer separate a declared exit 1 from a crash at 101.
  } else {
    const noise = natErr.split('\n').filter((l) => l.trim() && !l.startsWith('note: '));
    if (noise.length) {
      die(
        `cell ${id}: native wrote unexpected stderr:\n  ${noise.join('\n  ')}\n` +
          `  ⇒ If that output is part of this subcommand's ANSWER (import's conversion WARNs are), add ` +
          `"stderr.txt" to the cell's layers — then it is frozen and asserted rather than ignored.`,
      );
    }
  }

  const tsRender = renderWithPaths(spec, tsDir, tsStrip);
  const tsArgv = tsRender.argv;
  const rt = spawnSync('npx', ['tsx', CLI, ...tsArgv], { cwd: REPO, encoding: 'buffer', timeout: 900000, maxBuffer: 1 << 26 });
  const tsErrText = (rt.stderr ?? Buffer.alloc(0)).toString();
  if (!isRefusal && rt.status !== 0) {
    die(`cell ${id}: TS CLI exited ${rt.status}\n${tsErrText}`);
  }
  if (isRefusal) {
    // ★ MEASURED, not assumed: whether the reference refuses too is the fact that decides this cell's
    //   provenance, so it is read off the live run and cross-checked against the declaration.
    const refRefuses = rt.status !== 0;
    if (narrowing && refRefuses) {
      die(`cell ${id}: DECLARED_NARROWINGS says the reference RUNS this configuration, but it exited ${rt.status}.  Re-measure: if the reference now refuses too, drop the narrowing and declare TS_STDERR_NEEDLES instead.`);
    }
    if (!narrowing && !refRefuses) {
      die(`cell ${id}: TS_STDERR_NEEDLES implies the reference refuses, but it exited 0.  This is a DECLARED NARROWING — record it in DECLARED_NARROWINGS with what the reference does and what the difference costs.`);
    }
    process.stdout.write(
      `  reference: exit ${rt.status}; ${narrowing ? 'DOES NOT REFUSE ⇒ DECLARED NARROWING' : `${needles.length} needle(s) to check in its own stderr (recorded, NOT byte-certified)`}\n`,
    );
  }
  // ★ OUTSIDE the refusal block, deliberately: a PARITY cell freezing stderr needs exactly the same
  // evidence, and keeping this inside `if (isRefusal)` is what let one ship with none.
  if (needles.length) {
    for (const n of needles) {
      if (!tsErrText.includes(n)) {
        die(`cell ${id}: the reference's stderr does NOT contain the declared needle ${JSON.stringify(n)} — so there is no evidence the two tiers said the same thing.\nreference stderr:\n${tsErrText}`);
      }
    }
    // ★ Hand the reference's OWN stderr to the Rust writer so it can re-check every needle itself.
    // This script already asserted them above; that is not enough — "the certification is a CHECKED
    // FACT inside the writer, not a claim this script can assert into existence by passing a flag" is
    // the harness's stated premise, and `ts_stderr_needles` was the one statement that had no re-check.
    const ev = path.join(work, 'ts-stderr-evidence');
    fs.writeFileSync(ev, rt.stderr ?? Buffer.alloc(0));
    tsStderrEvidence = ev;
  }

  const readLayer = (layer: string, dir: string, stdout: Buffer, stderr: Buffer, status: number | null): Buffer => {
    const src = layerSource(layer, dir);
    if (src === 'stdout') return stdout;
    if (src === 'stderr') return stderr;
    if (src === 'exit-code') return Buffer.from(status === null ? 'signal' : String(status));
    return fs.existsSync(src) ? fs.readFileSync(src) : Buffer.alloc(0);
  };
  const tsLayerFiles: Array<[string, string]> = [];
  let mismatch = false;
  for (const layer of certifiable) {
    const nb = readLayer(layer, natDir, rn.stdout ?? Buffer.alloc(0), rn.stderr ?? Buffer.alloc(0), rn.status);
    const tb = readLayer(layer, tsDir, rt.stdout ?? Buffer.alloc(0), rt.stderr ?? Buffer.alloc(0), rt.status);
    if (nb.length === 0) {
      die(`cell ${id}: the NATIVE run produced no bytes for layer ${layer} — the argv is probably missing its sink token`);
    }
    // ★ `exit-code` under a DECLARED NARROWING is the ONE layer whose reference bytes may legitimately
    //   differ.  It is still MATERIALISED and handed to the Rust writer, which requires the difference
    //   to be real before it will record the narrowing — so the escape is a checked fact here too,
    //   never a comparison this driver skipped.
    // Compared in the SAME form the writer certifies: TOKEN form for a normalised layer, raw otherwise.
    // ⚠ Without this the two legs' different render dirs make a path-bearing layer unequal BY
    // CONSTRUCTION, and the script would report a native-vs-reference mismatch that is really a
    // difference of directory — a false accusation against the engine.
    const nbc = normalizesPaths(spec, layer) ? normalizePaths(nb, natRender.pairs, `cell ${id} layer ${layer} (native leg)`) : nb;
    const tbc = normalizesPaths(spec, layer) ? normalizePaths(tb, tsRender.pairs, `cell ${id} layer ${layer} (reference leg)`) : tb;
    if (!nbc.equals(tbc) && !(layer === 'exit-code' && narrowing)) {
      process.stderr.write(`FAIL ${id}: native ${layer} != TS ${layer} at the full argv (native ${nb.length} B, TS ${tb.length} B) — NOT MINTED.\n`);
      mismatch = true;
      break;
    }
    // Materialise the reference bytes so the Rust writer can RE-READ and re-check them itself —
    // NORMALISED with the REFERENCE leg's own render map when the cell declares it, because that is the
    // form the writer compares (it freezes the normalised native text).
    const p = path.join(work, `ts-layer-${layer.replace(/[^A-Za-z0-9.]/g, '_')}`);
    fs.writeFileSync(p, normalizesPaths(spec, layer) ? normalizePaths(tb, tsRender.pairs, `cell ${id} layer ${layer} (reference leg, handed to the writer)`) : tb);
    tsLayerFiles.push([layer, p]);
  }
  if (mismatch) {
    failures++;
    continue;
  }

  // ── (2) GATE-ARGV equality: the live gate's own invocation shape, so the frozen cell is tied to the
  //        EXISTING green evidence and not only to the argv invented here.
  if (gateStrip.length === 0) {
    // ★ Said out loud rather than re-run: with nothing to strip, the gate's argv is the cell's argv
    //   TOKEN FOR TOKEN, so a second comparison would be the first one repeated and reporting it as a
    //   second check would be a lie.  What IS checkable — and is checked — is that the empty strip list
    //   is CONSISTENT with the argv: a cell declaring `[]` while passing a native-only sink would make
    //   the "gate argv == cell argv" claim false, because the gate cannot pass a flag the TS CLI lacks.
    const leaked = spec.argv.filter((t) => t === '{{hash}}' || t === '{{stats}}');
    if (leaked.length) {
      die(`cell ${id}: GATE_STRIP_FLAGS is [] (claiming the gate's argv IS the cell's argv) but the argv passes the native-only sink(s) ${leaked.join(', ')}, which no TS-differential gate can pass`);
    }
    process.stdout.write('  gate argv: IDENTICAL to the cell argv token-for-token (no native-only sink to strip) — stage 2 IS stage 1, not a second check.\n');
  } else {
    const gnDir = path.join(work, 'gate-nat');
    const gtDir = path.join(work, 'gate-ts');
    const gn = render(spec, gnDir, gateStrip);
    const gt = render(spec, gtDir, gateStrip);
    const gnr = spawnSync(NATIVE, ['--reproducible', ...gn], { cwd: REPO, encoding: 'buffer', timeout: 900000 });
    const gtr = spawnSync('npx', ['tsx', CLI, ...gt], { cwd: REPO, encoding: 'buffer', timeout: 900000, maxBuffer: 1 << 26 });
    // A refusal cell's gate-shaped run refuses too; only an UNEXPECTED status is a harness failure.
    const gateTsOk = isRefusal ? (narrowing ? gtr.status === 0 : gtr.status !== 0) : gtr.status === 0;
    if (gnr.status !== expectExit || !gateTsOk) {
      die(`cell ${id}: gate-shaped argv failed (native ${gnr.status}, expected ${expectExit}; TS ${gtr.status})\n${(gnr.stderr ?? Buffer.alloc(0)).toString()}\n${(gtr.stderr ?? Buffer.alloc(0)).toString()}`);
    }
    // Compare every layer that survives the strip (for the mcmc family that is `out.sto`).
    for (const layer of certifiable) {
      const src = layerSource(layer, gnDir);
      if (src !== 'stdout' && src !== 'stderr' && src !== 'exit-code' && !fs.existsSync(src)) continue; // the strip removed this layer's sink
      const nb = readLayer(layer, gnDir, gnr.stdout ?? Buffer.alloc(0), gnr.stderr ?? Buffer.alloc(0), gnr.status);
      const tb = readLayer(layer, gtDir, gtr.stdout ?? Buffer.alloc(0), gtr.stderr ?? Buffer.alloc(0), gtr.status);
      if (!nb.equals(tb) && !(layer === 'exit-code' && narrowing)) {
        process.stderr.write(`FAIL ${id}: native ${layer} != TS ${layer} at the GATE's argv — the gate named in --gate cannot be green. NOT MINTED.\n`);
        mismatch = true;
        break;
      }
    }
    if (mismatch) {
      failures++;
      continue;
    }
  }

  // The TS acceptance table, as the human-readable non-vacuity witness for an `mcmc` cell (the native
  // prints nothing on success; `--move-stats` is the machine-readable twin, asserted on every verify).
  // A `cli` cell has no acceptance table: its instrument is `require.content`, re-measured by
  // `evolmoves golden verify`.
  const accept = tsErrText.split('\n').filter((l) => /\d+\s*\/\s*\d+/.test(l)).map((l) => l.trim());
  process.stdout.write(
    `\n=== ${id}\n` +
      (accept.length
        ? `  TS acceptance table at mint:\n${accept.map((l) => `    ${l}`).join('\n')}\n`
        : `  no acceptance table (not a chain) — non-vacuity is require.content, re-measured by \`evolmoves golden verify\`\n`),
  );

  // ── (3) hand off to the ONE writer, which re-checks the reference bytes itself, per layer.
  const mintArgs = [
    'golden', 'mint',
    '--index', INDEX,
    '--cell', id,
    ...tsLayerFiles.flatMap(([layer, p]) => ['--ts-layer', `${layer}=${p}`]),
    ...(tsStderrEvidence ? ['--ts-layer', `${TS_STDERR_EVIDENCE}=${tsStderrEvidence}`] : []),
    '--gate', gate,
    ...checks.flatMap((c) => ['--cross-check', c]),
    ...needles.flatMap((n) => ['--ts-stderr-needle', n]),
    ...(narrowing ? ['--declared-narrowing', narrowing] : []),
    '--git-sha', gitSha,
    '--date', date,
  ];
  const rm = spawnSync(NATIVE, mintArgs, { cwd: REPO, encoding: 'utf-8', timeout: 900000 });
  process.stdout.write(rm.stdout ?? '');
  process.stderr.write(rm.stderr ?? '');
  if (rm.status !== 0) {
    process.stderr.write(`FAIL ${id}: \`evolmoves golden mint\` exited ${rm.status}\n`);
    failures++;
  }
}

if (failures) die(`${failures} cell(s) NOT minted`);
process.stdout.write('\nmint: all requested cells minted and reference-certified.\n');
