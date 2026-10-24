# CO-5 (#140): native-CLI single-chain flag wiring — remaining slices S33/S37–S41

> **PROGRESS (2026-10-21).** Per-flag engine-readiness verified by a 9-agent read-only workflow
> (corrected the optimistic "engine ✓" map — e.g. CatWire has no topology/profile-informed field).
> SHIPPED this session (each native-vs-TS gated + committed):
> - **S38 `--branch-site-omega-moving`** — `native-cli-branch-site-moving.test.ts` (native self-run; TS
>   byte gate blocked by the codon-realign crash, engine runs it clean).
> - **S41 front-door `--beast-mode` / `--indel-model` / `--verbose`** — `native-cli-model-frontdoor.test.ts`
>   9/9 native==TS byte-for-byte.
> - **S40 `--weights`** — `native-cli-weights-file.test.ts` 4/4 (the 4 `--class-weight-*` flags became
>   `Option<f64>` so explicit beats file beats default, matching TS `opts[flag]===undefined`; byte-neutral
>   when neither passed — 84/84 native-cli regression green).
>
> **SHIPPED this session (continued): S40 `--summed-out-msa` / `--summed-out-model`** —
> `native-cli-summed-out.test.ts` 5/5 native==TS byte-for-byte (both P_seq models), non-vacuous, the 5
> indel-owner exclusivities + align-aux-uniform + bad-model refused.  NativeRunConfig `{summed_out_model,
> w_resample_ancestral}` folded into run_mcmc_native's x5_json; `fixed_topology += summed_out_msa` (topology
> off, align stays on).
>
> **SHIPPED this session (continued): S39 `--rate4site` / `--rate4site-classes` / `--rate4site-alpha`
> (CO-5c / #147)** — `native-cli-rate4site.test.ts` 4/4: the 3 per-site `site-quantity` TSVs
> (`<out>.rate4site{,-lo,-hi}.tsv`) native==TS byte-for-byte UNDER ALIGNMENT CO-SAMPLING (so the coord-key
> port is genuinely exercised), grid (K,α) honored, absent-flag writes nothing (byte-neutral), mixture
> refused.  New engine `engine_rate4site_report` (the report-rendering layer): trace-averages `engine_rate4site`
> (#103) over `out.sampled_histories` (§I1 R3) keyed by `column_coords_keys_from_data` (== TS colHash) in
> FIRST-SEEN order (TS `siteQuantityRenderer`; `{:.6}`==`.toFixed(6)`).  `record_trace` forced on when
> rate4site (DB-neutral readout).  Native scope = a PLAIN single-class dense Q (base / --gtr /
> --sample-gy-omega / --sample-mutsel — TS rate4site uses the INITIAL base Q + its own fixed (K,α), NOT the
> per-sample sampled Q); a rate MIXTURE (+Γ/+I) or per-column/compound/domain mixture owner is REFUSED
> (deferred-by-name: blocky-representative-Q + per-sample-α need the sampled extra, which the native trace
> doesn't carry).  abCut=0 (auto-burn-in is off by default) ⇒ all thinned samples; `--auto-burn-in`+reports
> would need the Geweke `autoBurnIn` port — deferred-by-name.
>
> **SHIPPED this session (continued): S37 `--adapt-weights` / `--adapt-objective` / `--adapt-weights-interval`
> / `--adapt-weights-gain`** — `native-cli-adapt-weights.test.ts` 5/5 native==TS byte-for-byte at the DEFAULT
> `class_weight_topology=3` (so it exercises the §X4c RAW-m_i/C-class split, not just §X4a), BOTH objectives
> (esjd + mixed), non-vacuous (the adapt run diverges from the non-adapt run after the first interval), gain
> bites, bad-objective refused (exit 1), and absent-`--adapt-weights` byte-identical (empty adapt_json).
> `NativeRunConfig.adapt_json: String` (serde default "") → threaded into `EngineState::new` (was `""`);
> main.rs builds the AdaptCfg JSON emitting `raw_weights`/`class_weights` for the 9 adapt-tracked builtins
> (adapt_move_class {0,1,5,6,7,8,9,10,11}) ONLY where the EFFECTIVE weight >0 (so parse_adapt's `raw_m>0`
> filter matches the TS mwInitial set); code→(raw,C) read directly off the eff_* assembly (treeScale/branchSlide
> →c_bl, align*→c_align, topology→c_topo).  ★ Build note: the native binary needs `cargo build --release
> --features cli` ([[native-binary-build-features-cli]]) — plain `cargo build --release` is lib-only and leaves
> the binary stale/absent.  **So ALL FIVE ready-wire CO-5 flags are now shipped + gated + committed.**
>
> **(DONE) S37 `--adapt-weights` (the one intricate flag, the §X4c path):**
> Engine adaptMoveWeights (§X4a/b/c, incl. 'mixed') is shipped + gated; `parse_adapt(adapt_json, weights)`
> (engine.rs:20507) builds the AdaptState from `AdaptCfg = {objective, interval, gain0, count0, raw_weights:
> [(code,m_i)], class_weights:[(code,C)]}`.  ★ The §X4a ENGINE gate used classWeights=1 (empty raw/class maps
> ⇒ the simple effective-fallback), but the native CLI DEFAULT is `class_weight_topology=3` ⇒ native
> --adapt-weights is the §X4c path and MUST emit the raw-m_i/class-weight decomposition (the L6
> non-associativity landmine — passing effective weights + reweighting them ULP-desyncs selection).  Needs:
> (1) NativeRunConfig `adapt_json: String` (serde default "") → run_mcmc_native passes cfg.adapt_json (instead
> of "") to EngineState::new; (2) main.rs builds the full adapt_json when --adapt-weights, emitting
> `raw_weights`=[(code, raw weight_Y)] + `class_weights`=[(code, c_X)] for every adapt-tracked BUILTIN code
> (treeScale 0→weight_scale·c_blen; branchSlide 1→weight_slide·c_blen; alignBranch 5→weight_branch·c_align;
> alignNode 6→weight_node·c_align; alignSubtree 7→weight_align·c_align; pruneGraft 8→weight_spr·c_topo;
> reattachMtm 9→weight_spra_pendant_mtm·c_topo; nni 10→weight_nni·c_topo; nniAlign 11→weight_nnia·c_topo;
> + the §X5 slide/slice/SPRA codes 95-98) — derive the exact code→(raw,C) from the main.rs eff_* assembly
> (verify c_blen exists for treeScale/branchSlide; cross-check adapt_move_class(code) for the class);
> (3) clap `--adapt-weights`/`--adapt-objective {esjd,mixed}`/`--adapt-weights-interval`/`--adapt-weights-gain`.
> Gate: native==TS byte at N>interval WITH the default class_weight_topology=3 (exercises §X4c, not just §X4a).


> Scope map from a read-only comprehension agent (2026-10-21, 31 tool-uses). **Premise correction:** the gap
> is NOT `die()`-rejected "ported-but-unwired models" — EVERY `NativeRunConfig` model field (gtr/gy94/raser/
> mutsel/site_omega/mutsel_sites/branch_omega/branch_site_omega/partition/cat/cmixture/indel_off/mixfrag/
> mixdom/site_nu/tkfdp/trait/mode2) is ALREADY wired clap→wire→cfg in `rust/src/bin/evolmoves/main.rs` (`cfg =
> NativeRunConfig { … }` at main.rs:3355-3424). The die()s are genuine deferrals/validations (keep them).
> The real remainder = **clap-NOT-DEFINED** flags (~113 TS `mcmc` flags still "unexpected argument" to native
> `mcmc`), grouped by `doc/plans/rust-port-phase1-closeout.md:857-911` into slices S33/S37/S38/S39/S40/S41.

## The wiring template (every pure-wiring slice replicates `--gtr`)
1. clap arg: `rust/src/bin/evolmoves/main.rs:355-368` (`--gtr` + companions `--weight-gtr-exch/-freq`, `--gtr-block-size`, `--no-gtr-normalize`).
2. read flag → build the `*Wire` (seed from the model Q, NO rng draw; hardcode the TS-default clamps not on the CLI — e.g. GTR `freq_k:4, freq_s:80, a_pi/a_rho/b_rho:1`): main.rs:2345-2354.
3. populate the `NativeRunConfig` field: main.rs:3378 (`gtr: gtr_wire`); consumed `engine.rs:26368`.
Per-family authoritative map: `doc/findings/rust-port-native-cli-config-assembly-map-2026-10-15.md` (GTR template §75-91 — dated, but the flag→wire→init→exclusivity→gate maps are current).

## The gating template (per-flag, spawn-both byte-identity)
`ts/__tests__/native-cli-tuning-flags.test.ts` (S30/S31/S35, 14/14): `runNative` spawns `rust/target/release/evolmoves mcmc …`; `runTS` spawns `npx tsx ts/cli/evolmoves.ts mcmc …`; same fixture + `--seed 42 --iterations 60 -o <out>.sto`; assert `nativeBytes === tsBytes` (byte-for-byte final Stockholm) + non-vacuity `nativeBytes !== defaultBytes` + refusal gates `status===1` & stderr contains the flag. Plus the engine-bit-identity capstone `native-cli-parity.test.ts`. Siblings: native-cli-{raser-persite,constraint,tkfdp,move-weights,resume-*}.test.ts (37 `native-cli-*` tests total).

## Remaining slices (do in this order — pure-wiring first, engine-work-first last)

### Pure CLI-wiring (engine ✓ — just add clap flag + wire + cfg + gate)
- **S38** (3 flags): `--weight-cat-topology`, `--weight-cat-profile-informed`, `--branch-site-omega-moving`. Engine ✓ (#108/#109). Thread into the existing cat/branch-site wires.
- **S39** (3 flags): `--rate4site`, `--rate4site-alpha`, `--rate4site-classes`. Engine ✓ (#103) — a REPORT path (trace readout), not a sampler. Check how the engine surfaces the rate4site readout through engine_run_mcmc_native.
- **S40 part**: `--summed-out-msa`, `--summed-out-model {fixed-pairhmm,tkf92-identity}`. Engine port = CO-3 (largely done) but rides the **X5 cfg channel** `summed_out_model: Option<u8>` (`engine.rs:20631`→`SummedOutResident` 21207), NOT a NativeRunConfig field — so the native path must build the x5 JSON (or add an NRC field). `--summed-out-*` have ZERO occurrences in main.rs today. Options-spec: ts/options-spec.ts:90-92.
- **S40 part**: `--weights <file>` (load calibrated class-weights JSON), `--final-target` — CLI-wiring (the engine's classWeights/finalTarget seams exist).
- **S41** (output/diagnostics, mostly accept-as-inert): `--quiet`/`--verbose`/`--diagnostics-json`/`--trace-dashboard`/`--manifest`/`--align-aux`/`--beast-mode`(alias→electric-monk)/`--indel-model`/… — accept + no-op or alias, + refusal/parity. (The one S41 piece already SHIPPED: the `--weight-pinv`→`--weight-invariable-pinv` rename, main.rs:348-351.)

### OMITTED FROM THE PORT (Ian, repeated) — do NOT port or wire
- **S33 dynfield** (~26 flags): the cap>2 dynamic-latent-field column clustering (`--sample-dynfield`,
  LF-*, `rust/src/models/dynfield.rs`) is **DROPPED from the port entirely** — not a gap, not deferred, not
  engine-work-first. `rust/src/models/dynfield.rs`'s non-integration into engine.rs is INTENDED. [[port-omits-dynfield]].
  (The cap-2 `--sample-tkfdp` Potts clustering IS ported — that is a different family.)

### Engine-work-FIRST (NOT pure wiring — flag the engine gap)
- **S37 adapt-weights** (4 flags): `--adapt-weights`, `--adapt-weights-gain`, `--adapt-weights-interval`, `--adapt-objective`. Engine §X4a ✓ but X4b/c status PARTIAL per closeout — VERIFY against the engine (the `AdaptState` + mixed/RF² reweight is in engine.rs 20369+; X4b/c may already be shipped per CLAUDE.md — reconcile before deciding). serde-default helpers pre-staged `engine.rs:26054-26056` but no NRC field consumes them + no flag.

### Ingest-path (adjacent, deferred-by-name today)
- FASTA → `mcmc` front door: native `mcmc` reads **Stockholm only** (`parse_stockholm_min_opt` main.rs:2274). FASTA ingest + `is_aligned` auto-detect lives in `init`/`align` (main.rs:4152-4264). Wiring FASTA into `mcmc` = a tree-less/ingest item (cf. the tree-less die()s at main.rs:2306/2309).

## Permanently deferred (keep rejected)
`--reattach-attach nn`, standalone fixed-codon-Q `-m` (no owner), `--tkfdp-realign`/`--weight-tkfdp-topology`/`--tkfdp-anneal-rungs`, `--calibrate-correction` (function-valued HD marginal), `--forward-memory-budget <finite>` (linear-strip RNG not reproduced).

## Key file:line index
- native mcmc handler + cfg assembly: main.rs:2250-3550 (`NativeRunConfig { … }` literal 3355-3424).
- NativeRunConfig struct: engine.rs:26058-26341; consumed `run_mcmc_native` 26355+; wasm entry `wasm_api.rs:1716`.
- die() helper: main.rs:1878.
- slice inventory: `doc/plans/rust-port-phase1-closeout.md:857-911`.
- per-family wiring map: `doc/findings/rust-port-native-cli-config-assembly-map-2026-10-15.md`.
