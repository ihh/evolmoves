# Rust-port Phase-1 closeout checklist

> ⇒ **Sequencing is now governed by `doc/plans/rust-endgame.md` §6.** That plan is the active
> programme (Rust-native for everything below the web layer, no capability losses); read an item
> here only through its §7 mapping table, and take the next increment from §6.

## ★ SESSION 2026-10-18 — item-2 betaPower cluster COMPLETE + loadModel; remaining surface is LARGE (re-survey needed)

Landed (all gated bit-identical / byte-for-byte + pushed to `rust-port-p0-kernel-gaps`): **2a** betaPower
engine knob (`c84e14cd`, full engine-logsub-parity backstop 926/926, zero non-0 maxHRΔ), **2b-i**
stepping-stone estimator (`e4f699c7`, vs TS runSteppingStone 0.00e+0), **2b-ii** native
`marginal-likelihood` subcommand (`88f7b738`), **2b-iii** native `--beta-power` flag (`6e2d30e9`),
**loadModel** native `-m <dense.json>` rates + #163-rescaled Q (`b5960c4a`), **fix** calibrate-weights
`..Default::default()` → β=0.0 footgun (`e40a4f79`, caught by the FULL fast-suite integrity run — the
targeted gates missed it; **lesson: a new serde-default struct field's derive-Default ≠ its serde default
⇒ run the full suite after any shared-struct field add**).  Full fast suite verified green (364 PASS + the
now-fixed calibrate-weights; dynamodb-store hang expected).  [[rust-port-betapower]].

**⚠ AUTHORITATIVE RE-SURVEY (2026-10-18, workflow `wf_7d4b415d-efb`) — the §C/§E inventory below is
SUBSTANTIALLY STALE.** Verified against source, these are all ACTUALLY DONE + native-gated (NOT "0%/undone"
as §C/§E claim): **init** warm-start (FSA/viterbi-sl→BioNJ→Fitch, `native-cli-init.test.ts` byte-identical),
**model-finder**, **MEA consensus-alignment** (`native-cli-consensus-alignment.test.ts`), **consensus-tree/MCC**,
**score-msa**, **posterior-predictive**, **calibrate-weights**, **marginal-likelihood** — so the whole
MSA-benchmark toolchain (init→mcmc→consensus-alignment→score-msa) EXISTS; **§I5 I/O** (parse_tree_and_msa /
history_to_stockholm / FASTA / Newick r+w / decimal-year / Stockholm-annotations — N1/N2/N8 gated), **§I6
native binary** (main.rs ~3371 lines, 11 clap subcommands), **§I7 analytics**, **MT-state hex codec +
base-TKF92 --checkpoint/--resume** (`native-cli-resume.test.ts`), **--trace TSV**, **#48 logGapProb** (byte-
identical to origin/main + ported bit-identical `5a6bf059`).

**★ A1 — the I4 capstone = native `mcmc` == TS `mcmc` — SHIPPED byte-identical (2026-10-18).** Gate
`native-cli-suppress-degree2.test.ts` (native binary vs `tsx ts/cli/evolmoves.ts mcmc`, `-m <dense.json>`).
THREE divergences fixed: (1) `suppressDegree2Nodes` ported + wired into the native mcmc handler (`if !time_tree`,
before the B6 reject) + mirrored into every Mode-1 parity reference via the NEW `engine_suppress_degree2_nodes`
wasm export; (2) **the move-SELECTION divergence was `classWeights {topology:3}`** — TS CLI applies
`DEFAULT_CLASS_WEIGHT_TOPOLOGY=3` (effective weight `w_i=C_class·m_i` ⇒ reattachMtm 4→12), so added
`--class-weight-{alignment,topology,branch-length,param}` flags (topology default 3) folded into every `eff_*`
weight by move class; (3) reattachMtm attach default — `--reattach-attach likelihood|uniform`+`--reattach-attach-beta`
(native default likelihood 0.1 set EXPLICITLY; the engine serde/derive default is 0.0=uniform, preserving the
engine-logsub `reattachAttach:'uniform'` cfgs) + `-n` default 100→1000.  Gates: suppress 3/3 (incl. a no-`-n`
default-iterations guard), native-cli-parity 67/67, §N7 142/0, betaPower/stepping-stone 15/15.  See
[[rust-port-native-cli-faithfulness]].  **DEFERRED-BY-NAME:** electric-monk gaps-as-missing OUTPUT renders the
leaf wildcard as `*` vs TS CLI's `N`/`X` (`history_to_stockholm` passes base alphabet + `'*'`, not the extended
alphabet) — pre-existing, electric-monk-only, no effect on the default MSA workflow. `--snapshot-interval`
default stays 0 (checkpoint unported in the native ⇒ the flag is a no-op; cosmetic).

**★ A3 — native `mcmc --alphabet` MODELLESS path — SHIPPED byte-identical (2026-10-18).** Port of TS
`buildModellessParams`: `--alphabet <dna|rna|protein|custom>` (no `-m` file) → `resolve_alphabet` (presets +
`parse_alphabet` custom comma/char + prefix-code) → `alphabet_kind` → auto-pick (dna/rna → HKY85(κ=2, uniform
π) via the ported `build_nucleotide_q`; protein → LG08) + UNIFORM π + modelless indel {0.01,0.011,0.5}.
Precedence: a `-m` FILE wins; else `--alphabet` wins over a `-m` built-in NAME.  Folded into the resume
fingerprint.  Gate `native-cli-modelless-alphabet` (native `--alphabet X` == TS CLI byte-for-byte: dna / custom
ACGT→dna / protein; + codon cleanly deferred exit-1).  DEFERRED-BY-NAME: `codon` (width-3 parse + GY94),
custom non-standard ('other') + custom non-PAML 20-char protein, `--subst-model` (fixed-matrix selectors +
the sampled-family front-door aliasing the existing `--gtr`/`--sample-cat`).

**★ A2 — native `mcmc --target-ess` hands-free single-chain ESS auto-stop — SHIPPED byte-identical
(2026-10-18).** Thin CLI wiring over the already-gated §I1 R5a-2/R5b engine stop (`trace_stop_ess`): added
`--target-ess N` / `--ess-metric <alignment|topology|mixed|logL>` / `--diagnostic-interval <n>`, threaded into
`NativeRunConfig.{target_ess,ess_metric,ess_check_interval,ess_min_samples}` → the x5 JSON `engine_move_chain_inner`
reads (for a non-logL metric the stop needs the sampled-history sigs ⇒ `record_sampled`+`ess_also_compute_alignment`
folded in + the `s.record_sampled` override widened).  Defaults match TS (`essCheckIntervalSamples = max(8,
diagnosticInterval||50)`, `essMinSamples ?? 50`); folded into the resume fingerprint.  Gate
`native-cli-target-ess`: native `--target-ess 4 --ess-metric {logL,alignment}` == TS CLI byte-for-byte,
NON-VACUOUS (stop fires at sample 60 with `--thinning 1`; the early-stop output differs from a full-`n` run) +
`--ess-metric` bogus clean exit-1.  (The multi-chain ASDSF `--auto` default stop stays DEFERRED-BY-NAME —
native is single-chain.)

**★ B1 — native `mcmc` TREE-LESS input → BioNJ warm-start — SHIPPED byte-identical (2026-10-18).** Port of TS
`historyFromTreelessInput` → `bionjHistoryFromAlignedMSA` (build-run.ts:439 `stockholmHasTree` false branch): a
Stockholm with NO `#=GF NH` tree line + ALIGNED rows (rectangular) BioNJ-warm-starts a starting tree from the
alignment-implied distances, seeded with THIS run's model (`q`/`π`/`λ`/`μ`/`r` = TS `warmModel` =
`params.sub.getRepresentativeDense()` Qsub/π + `params.indel`).  `io::parse_stockholm_min_opt` (tree-TOLERANT:
returns `Option<newick>` + rows; `parse_stockholm_min` now delegates) + a `None`-tree arm in the mcmc handler →
`build_treeless_bionj_parsed`, which encodes the aligned rows (`encode_with_gaps`) + reuses
`initial_alignment_pipeline` with `presup_msa=Some` / `presup_tree=None` / `tau_init=1.0` / `n_newton_iters=5`
(the `mf_build_guide`/`calib_bionj_history_data` defaults — its aligned branch is exactly TS
`bionjHistoryFromAlignedMSA` PLUS the BioNJ node_names `calib_bionj` drops).  UNALIGNED rows ⇒ clean exit-1 (TS
`{needs:'tree'}` — "run `init` first").  Gate `native-cli-treeless-bionj` (3/3): tree-less native `-m <dense.json>`
AND modelless `--alphabet dna` == TS CLI byte-for-byte, NON-VACUOUS (BioNJ tree ≠ a hand-given tree), + unaligned
clean error.  No regression (native-cli-{parity 67/67, suppress-degree2, modelless-alphabet, target-ess} green).
DEFERRED-BY-NAME: tree-less `--electric-monk` (fixed-alignment, needs a given tree) + tree-less `--time-tree`
(dated — needs a tree); aligned-FASTA-in-mcmc (TS also accepts it — the native mcmc `--input` is Stockholm; a
format-sniff is a small follow-up).

**★ C1 (I3b slice) — native `mcmc --sample-indel --checkpoint/--resume` — SHIPPED byte-identical (2026-10-18).**
The FIRST sampled-param resume (extends the base-TKF92 I3a `Snapshot`).  All the mutable run-state the chain's
future depends on is already in `EngineState` (`lambda`/`mu`/`r`, `indel_sigma[3]`, `indel_window[(proposed,
accepted);3]`) — not transient — so the slice is "serialize that subset + restore it": `MoveChainOut` gains
`final_indel_sigma`/`final_indel_window`; `Snapshot.indel: Option<IndelSnapshot>{rates,sigma,window}` (serde
`#[serde(default)]` ⇒ base snapshots back-compatible); `NativeRunConfig.resume_indel_{sigma,window}`; the
`is_base` resume guard → `is_resumable` admitting `indel_prior_h>0` (ONLY `--sample-indel` — every other
family stays I3b-deferred).  ★ The restore passes the drifted λ/μ/r via `cfg.lambda`/`mu`/`r` so
`EngineState::new` rebuilds `cur_ll` correctly, then overrides `indel_sigma`/`indel_window` AFTER construction
(they don't touch `cur_ll`).  ★ WHY byte-identical across the iter-99 σ-adapt: `--sample-indel` draws NO
`sampleInitial` rng (rates seed from the model; slides run in the move loop), so the base-resume "sampleInitial
is a no-op" assumption holds; and restoring the full `(proposed,accepted)` window means the once-only iter-99
adapt sees the complete 0..iter counts (a naive restart would reset them → divergent σ).  Fingerprint extended
with the 3 indel weights + prior h.  Gate `native-cli-resume-indel` (3/3): straight-200 == 50+resume-150 (split
BEFORE iter 99 — the window-carry test) == 150+resume-50 (post-adapt), byte-for-byte + non-vacuous + a
changed-indel-weight resume refused on fingerprint mismatch.  No regression: native-cli-{parity 67/67,
suppress-degree2 [base resume intact], treeless, modelless, target-ess} + engine-logsub §I1-runner 35/35 all
green with the rebuilt wasm.

**★ C1 cont. — `--gamma`/`--invariable` (folded rate mixture) resume — SHIPPED byte-identical (2026-10-18).**
The second I3b family.  The +Γ α-slide / +I p_inv-slide are NON-adapting (fixed σ ⇒ NO window/σ to carry), so
the only drifted state is `[p_inv, gamma_alpha]`: `Snapshot.sub_mix: Option<[f64;2]>` + `NativeRunConfig.
resume_sub_mix`; the `is_resumable` guard drops `!has_gamma && !has_invariable`.  ★ Unlike indel, +Γ/+I DRAW
a `sampleInitial` α/p_inv (rng) at iter 0 — the resume lets it run (harmless: the rng is overwritten by the
snapshot state), then OVERRIDES α/p_inv from the snapshot + calls `recompute_cur_ll_folded()` (the same rescore
`sample_initial_gamma_alpha` uses).  Composes with `--sample-indel` (both snapshot fields set; the override
order — indel first, then sub_mix + the folded rescore reading the already-restored drifted λ/μ/r — is correct).
Fingerprint += gamma-K / invariable / their slide weights.  Gate `native-cli-resume-mixture` (4/4): +Γ, +I, +I+Γ
straight-100 == 40+resume-60 byte-for-byte + non-vacuous + a changed-K resume refused on fingerprint mismatch.
No regression (resume-indel + suppress-degree2 base resume green).

**★ C1 cont. — `--gtr` (GTR substitution, freq/exch block-Gibbs) resume — SHIPPED byte-identical (2026-10-18).**
The third I3b family + the first with a DERIVED generator.  GTR owns the generator (resident `q`/`pi` derived
from exch/freq, rebuilt on accept) and its block-Gibbs has K/S ADAPTATION firing once at iter 99 (like indel).
A shared `engine::GtrResumeState` {exch, freq, + the full K/S adaptation: `freq_k/freq_s/freq_n_adapt/
freq_last_tput/freq_k_dir/freq_win`, `exch_k/exch_win`} is carried in `MoveChainOut.final_gtr_resume` +
`Snapshot.gtr` + `NativeRunConfig.resume_gtr`; the `is_resumable` guard drops `cfg.gtr.is_none()`.  ★ The
resume restores the drifted state into the resident `GtrModel` (`apply_to`, leaving the fixed config
`normalize`/`a_pi`/`a_rho`/`b_rho`/weights intact), REBUILDS `q=build_gtr_q(exch,freq)`/`pi=freq` (what an
accepted freq/exch move does), then `recompute_cur_ll_folded()` (single-class GTR ⇒ trivial mix ⇒ the exact
single-class rescore).  Fingerprint += gtr / weight-gtr-exch / weight-gtr-freq / gtr-block-size / normalize.
Gate `native-cli-resume-gtr` (3/3): freq-only (default) AND freq+exch (`--weight-gtr-exch 1`) straight-200 ==
50+resume-150 (split BEFORE iter 99 — the K/S window-carry test) byte-for-byte + non-vacuous + a changed-
block-size resume refused on fingerprint mismatch.  No regression (resume-indel/mixture + suppress-degree2
base resume green).

**★ C1 cont. — `--sample-gy-omega` (GY94 codon ω/κ) resume — SHIPPED byte-identical (2026-10-18).** The fourth
I3b family — the derived-generator pattern of GTR with the non-adapting simplicity of +Γ/+I.  GY94 owns the
generator (resident `q` derived from ω/κ via `build_gy94_rate_matrix`, rebuilt on accept; `pi` = normalized
codon_freqs, FIXED) and its ω/κ ScalarLogSlides are NON-adapting (fixed σ, burn-in-only adapt never fires at
burnIn=0), so the ONLY drifted state is the two scalars `(ω, κ)` — carried via `Snapshot.gy94: Option<(f64,f64)>`
+ `NativeRunConfig.resume_gy94` + the EXISTING `MoveChainOut.final_gy94` (no new MoveChainOut field needed, mirroring
how `final_sub_mix` serves +Γ/+I).  No sampleInitial rng draw (ω/κ start fixed at 0.4/2.0).  Resume: set ω/κ on
the resident `Gy94Model`, rebuild `q=build_gy94_rate_matrix(…)`/`pi`, `recompute_cur_ll_folded()`.  Fingerprint
+= sample-gy-omega / sample-gy-kappa / weight-gy-omega / weight-gy-kappa.  Gate `native-cli-resume-gy94` (3/3,
KGH07 ecm-rest.json, treeScale+branchSlide+ωSlide no-realign weight set): ω-only AND ω+κ straight-100 ==
40+resume-60 byte-for-byte + non-vacuous (ω drifts 0.4→0.28, κ 2.0→0.86) + a changed-weight resume refused on
fingerprint mismatch.  No regression (resume-{indel,mixture,gtr} + base green).

**★ C1 cont. — `--sample-cat` (PhyloBayes CAT DP site-profile mixture) resume — SHIPPED byte-identical
(2026-10-18).** The fifth I3b family + the first GROWABLE resident state.  A new shared `engine::CatResumeState`
{`z_map: Vec<(String,usize)>` [sorted — the `FxHashMap` order is non-deterministic], `profiles: Vec<Vec<f64>>`
[NESTED — carries the DP-growable K and A exactly, unlike the lossy flattened `MoveChainOut.final_cat`],
`alpha_z`, `rho: Option<Vec<f64>>` [None = CAT-Poisson]} is carried in a NEW `MoveChainOut.final_cat_resume` +
`Snapshot.cat` + `NativeRunConfig.resume_cat`; `is_resumable` drops `cfg.cat.is_none()`.  ★ No derived q/pi (the
profiles ARE the generator, rebuilt per-eval in the CAT peel) + no sampleInitial rng; the resume `apply_to`s the
resident `CatResident` then RE-SCORES `cur_ll` through the CAT OWNER factor `SubFactor::Cat` — NOT
`recompute_cur_ll_folded` (which scores the base folded path + would silently corrupt `cur_ll`).  Non-adapting.
Fingerprint += the 8 CAT flags.  Gate `native-cli-resume-cat` (3/3): CAT-Poisson AND CAT-GTR straight-200 ==
80+resume-120 byte-for-byte + a structural non-vacuity assert (snapshot shows K>1 / z_map populated — the DP
actually births classes) + a changed-α resume refused on fingerprint mismatch.  No regression (full resume set
16/16).  DEFERRED-BY-NAME (remaining I3b): MixDom (ψ auxiliary) + RASER/MutSel + the per-column mixtures
(StringMap class + Dirichlet weights), Mode-2 tree-state; the periodic `--snapshot-interval` mid-run write
(still end-only); and the TS-exact `manifestDigest` sha256 fingerprint.

**★ C1 cont. — `--sample-raser` (covarion ν/α) + `--sample-mutsel` (mutation-selection fitness/κ) resume —
SHIPPED byte-identical (2026-10-18).** The sixth + seventh I3b families, both FOLDED derived-generator owners
(non-adapting, like GTR/GY94 — reuse `recompute_cur_ll_folded`, and the EXISTING `MoveChainOut.final_raser:
(ν,α)` / `final_mutsel:(fitness,κ)`, so NO new MoveChainOut field — bare-tuple `Snapshot.raser`/`Snapshot.mutsel`
+ `NativeRunConfig.resume_raser`/`resume_mutsel`).  ★ RASER rebuilds the m·A COMPOUND `q` only (`rs.compound().0`;
`pi` is ν/α-independent); MutSel rebuilds BOTH `q` and `pi` (`ms.build_q` — `pi ∝ π^mut·e^F` depends on fitness).
`is_resumable` drops `cfg.raser.is_none()` + `cfg.mutsel.is_none()`; fingerprint += the RASER + MutSel flags.
Gate `native-cli-resume-scalar` (3/3): RASER ν+α (DNA) AND MutSel fitness+κ (KGH07 codon, no-realign weight set)
straight-120 == 50+resume-70 byte-for-byte + non-vacuous (RASER ν→1.83/α→0.89; MutSel fitness+κ off init) + a
changed-`--raser-classes` resume refused on fingerprint mismatch.  Full resume set 19/19.

**★ C1 cont. — the per-column mixture OWNERS (site-ω FUBAR / branch-ω two-ratio / branch-site-ω Yang-Nielsen
model A / mutsel-sites) resume — SHIPPED byte-identical (2026-10-18).** The eighth–eleventh I3b families, all
NON-folded per-column owners sharing one new `EngineState::recompute_cur_ll_owner` helper (re-scores via
`sub_factor_core` — the EXACT `EngineState::new` initial-compute expression — NOT the base folded path, which
would score the resident base `q` + silently corrupt `cur_ll`).  No derived q/pi (each owner recomputes its
per-column/per-class generator inside its own peel).  Bare-tuple `Snapshot.{site_omega,branch_omega,
branch_site_omega,mutsel_sites}` + `NativeRunConfig.resume_*`, each mirroring the EXISTING `final_*` read-out
(no new MoveChainOut field): site-ω `(z_map,weights)`; branch-ω `grid_omegas`; branch-site-ω
`(z_map,weights,[ω0,ω2])`; mutsel-sites `(z_map,weights,FLATTENED K×A profiles)` re-chunked by A (= the resident
profile length) on restore.  `is_resumable` drops the four terms; fingerprint += the per-column flags.  Gate
`native-cli-resume-percolumn` (5/5, KGH07 codon, treeScale+branchSlide no-realign weight set): site-ω,
mutsel-sites, branch-ω, branch-site-ω each straight-120 == 50+resume-70 byte-for-byte + non-vacuous + a
changed-`--sample-mutsel-sites` resume refused on fingerprint mismatch.  Full resume set 24/24.

**★ C1 cont. — `--mixdom`/`--sample-mixdom` (contiguous-domain Phylo-HMM mixture) resume — SHIPPED byte-identical
(2026-10-18).** The twelfth I3b family + the HARDEST: MixDom OWNS BOTH factors, its drifted state is the ψ
indel-ordering auxiliary (variable-size `FxHashMap<BranchKey,Vec<u8>>`) + per-domain params (freq/exch/ins/del)
+ dom_dist + kappa_main + the block-Gibbs K/S adaptation.  New shared `engine::MixDomResumeState` {per-domain
`(freq,exch,ins_rate,del_rate)`, dom_dist, kappa_main, ψ rows (canonical lo→hi), freq_k/s/nadapt/last_tput/kdir
+ exch_k + kappa_sigma + rate_sigma + train_window[4]} in a NEW `MoveChainOut.final_mixdom_resume` +
`Snapshot.mixdom` + `NativeRunConfig.resume_mixdom` (the lossy flat `final_mixdom` + parity-only `final_psi`
can't drive it).  ★ q/pi are the FIXED decoupled base (NEVER rebuilt — only a GTR/GY94-style template derives
them); the resume `apply_to`s the resident (OVERWRITING the rng-seeded ψ — those sampleInitial draws are
discarded by the snapshot rng overwrite) then RE-SCORES via the ORDERED forward `mixdom_forward_logz_ordered`
(NOT `recompute_cur_ll_folded`, which would score base-TKF92 on the decoupled q/pi).  `is_resumable` drops
`cfg.mixdom_term.is_none()`; fingerprint += `md`/`smd` (the only two MixDom knobs — the d3f1 wire is otherwise
self-contained).  Gate `native-cli-resume-mixdom` (3/3, `-m lg` protein, fixed-topology + align kept): the
ordered-forward (`--mixdom`, ψ drifts via resampleOrdering+alignBranch) AND the param-training (`--sample-mixdom`)
chains straight-120 == 50+resume-70 byte-for-byte + a structural ψ-populated non-vacuity assert + a
`--mixdom`→`--sample-mixdom` fingerprint-mismatch refusal.  Full resume set 27/27.  **I3b now covers 12
sampled-param families.**  DEFERRED-BY-NAME (remaining I3b): Mode-2 tree-state (L) + `--partition`/C-mixture;
`--sample-raser-persite`/site_nu has no native CLI flag (wasm-only); the periodic `--snapshot-interval` mid-run
write (still end-only); and the TS-exact `manifestDigest` sha256.
(the native `-m jc69/lg` built-in NAMES are a native-only convenience — TS `-m` is a FILE; modelless indel
0.01/0.011/0.5 vs native 0.05/0.06/0.4). Then: **A2** `--target-ess` native wiring (small); **B1** tree-less
BioNJ/FASTA in mcmc; **B2** periodic `--snapshot-interval`; **B4** trace-dashboard/plugin-report TSV; **C1**
I3b resume (sampled-param/Mode-2/plugin + finalMoveState); **C2** I2 replica MC³ (temperatureSub/Indel —
UNPORTED, large, distinct from betaPower; NOTE the scope question: user's "item-2 = betaPower + replica" vs
the standing deferral). **Merge §(E):** 27 behind / 385 ahead; the 27 touch ZERO `rust/`; only #43
branch-site-cache needs a re-run vs post-fix TS (likely no-op — Rust recomputes); #64 (engine/GPU, Ian-gated)
is the one future merge that reopens engine parity. Full detail in `wf_7d4b415d-efb` survey output.

## ★ REMAINING-SURFACE AUDIT REFRESH (2026-10-17, audit `wf_196936c4-6bd`)

The full Mode-2 tree-prior SELECTOR family is now COMPLETE for the native CLI (all 13 priors:
coalescent/yule/crBD/growth-exp/growth-logistic/FBD/BDSKY/BDSIR/PhyDyn/EpiInf + BDMM/MASCO/SEIR),
each §N7 engine-gate + N9 binary-gate at 0.00e+0 / byte-for-byte.  An 11-way comprehension sweep
re-mapped what remains for Phase-1 "port complete, ready for perf".  Headline findings:

- **B5 was a FALSE alarm** — retired (see §B corners below). No non-reversible-Q gap exists.
- **The under-weighted critical item is I1-WIRE:** the single-chain runner's recording layer
  (`runner.rs`/`trace_diag.rs`: thinning, burn-in, ESS/R-hat, `--target-ess` stop, adaptive weights,
  **trace-TSV / diagnostics emission**) is validated in the parity harness but NOT wired into the
  native binary — `main.rs` extracts only `final_history`.  The native CLI today emits only the final
  Stockholm; it cannot emit a trace or honor `--target-ess`.
- **The DEFINING exit gate does not yet exist as a test:** a direct native-vs-TS-**CLI** full-output
  byte-for-byte diff (final Stockholm + trace + diagnostics) across the full matrix.  Today's parity is
  a two-hop proxy (engine-vs-wasm + native-vs-wasm); it structurally cannot catch trace/diagnostics/
  orchestration drift, and the honest gate needs the native input pipeline + flag-semantics to match
  the TS CLI (`--subst-model`/`--alphabet` vs native `-m`; TS warm-start/reroot preprocessing = I4).

**Minimal critical path ("core single-chain native CLI byte-for-byte", the defensible exit):**
(1) ✅ B5 doc retire + ✅ `strip_newick_metadata` bracket fix (2026-10-17, `55f17261`); (2) N5+N7 the
remaining single-chain flag buckets (excl. the DROPPED dynfield family) **[L]**; (3) ✅ io gaps-as-missing
IUPAC decoder + electric-monk ingest (2026-10-17, `87496357`) — the N6 exclusivity SUBSET is already
faithfully ad-hoc-guarded natively (die+exit-1, no panic); `--indel-kappa-max`/`--indel-rate-prior-mean`
are non-default-only guards, deferred-by-name; (4) FASTA read + generic leaf-annotations **[L]**;
(5) ✅ **I1-WIRE** runner→binary trace emission (`--trace/--thinning/--burn-in`, 2026-10-17, `fe3af861`);
(6) B1 burnIn>0 adaptation (rides I1-WIRE) **[M, REAL, deferred-by-name]**; (7) the honest native-vs-TS-CLI
e2e parity suite **[M, the gate — needs default-alignment + I4 input-pipeline match]**.
**★ LANDED SINCE THE AUDIT (2026-10-17):** B5-retire + stripNewickMetadata (`55f17261`), I1-WIRE (`fe3af861`),
electric-monk gaps-as-missing (`87496357`), **I3 resume base-TKF92 skeleton** (`--checkpoint/--resume/--snapshot-interval`,
`bf207ad3`; I3b deferred), **I7 score-msa** subcommand (`14af88cf`, 15/15 byte-for-byte vs the real TS CLI),
**SimulateHistory** forward TKF92 simulator (`0ca86d4d`, `engine_simulate_history`, 6/6 byte-for-byte; single-class,
mixture + maxSeqLength-arm deferred), **loadModel** dense-model-JSON loader (`c4bb652f`, `engine_load_model_dense`,
4/4 toBe-exact) + **ordered_edges** (`e698f620`, `parse_newick().ordered_edges` == TS tree-Set order, 4/4),
**I7 posterior-predictive** subcommand (`053f42c6`, 9/9 native==TS byte-for-byte incl. `-o` .tsv+.html + the
missing-file/empty-trace error contract; `simulate_history_capped` ports the maxSeqLength arm), and
**I7 consensus-tree / MCC** subcommand (`f844b9b1`, `rust/src/analysis/consensus.rs`, 5/5 native==TS byte-for-byte incl.
`-o` .nex/.nwk/.clades.tsv + error contract; annotated-Newick floats via `js_number_to_string(round-to-N)`).
Both reachable single-chain silent-wrong-answers CLOSED; 3 standalone trace-analytics now native
(score-msa + posterior-predictive + consensus-tree).
**★ LANDED 2026-10-17 (session 2):** **I7 model-finder** (`72dd842e`, `rust/src/analysis/model_finder.rs`,
native==TS CLI byte-for-byte 8/8 — DNA/protein tables × AIC/AICc/BIC + --tsv + --emit-model +
--partition; the subs-only Newton distance path `use_indels` + sparse-overlap fallback ported);
**FSA distance expm → shared Padé** (`91000d2e`, Ian-directed — `ts/fsa/{derivatives,pair_fb}.ts`
mathjs `math.expm` + Rust `expm_q_tau` nalgebra `.exp()` → the shared `expmPade13`⇄`expm_pade13` +
a matched i-k-j emission matmul; Padé P bit-identical 0/16, model-finder near-saturated table
byte-identical, full fast suite 352/0 byte-neutral; named follow-up = a pre-existing ≤1-ULP in the
JOINT warm-start distance, downstream of the now-bit-identical expm, always `<1e-12`-gated —
[[fsa-distance-expm-shared-pade]]); **I7 consensus-alignment / MEA** (`c468fd27`,
`rust/src/analysis/consensus_alignment.rs`, 6/6 byte-for-byte — tcs/sps/fsa column-DAG decode; #12 node-set +
frontier-bucket insertion order via parallel-Vec); **I7 init warm-start** (`835dee84`,
`rust/src/fsa/pipeline.rs`, 5/5 byte-for-byte — viterbi-sl [default] + fsa aligners, pre-aligned +
--newick + error contract; det-math `null_ll` + viterbi double-reversal bugs chased to byte-identity;
profile-nj aligner + codon/IUPAC init + mixture-representative deferred-by-name, all clean-error).
Config-independent leaf subcommands are now DONE. **★ runner move-weight wiring** (`610f23fb`,
NativeRunConfig +7 fields: w_nni/w_nni_align/subtree_expansion_prob/w_prune_graft_align/w_slice_branch/
w_slide_node/w_slide_node_align + 7 clap flags; native `mcmc` can now run nni/nniAlign/SPRA/slice/slide +
`--expansion-prob` — a core-faithfulness gap closed; gate native-cli-move-weights 3/3, parity byte-neutral).
**★ calibrate-weights** (`6d452694`, `rust/src/analysis/calibrate_weights.rs`, native==TS CLI 4/4 — reference +
`--simulate` [RNG-order] ranked table + `--emit-weights` JSON; classWeights `w_i=m_i·C_class`; seed-paired
grid; modelless `--alphabet` default deferred-by-name).
**★ THE IMPORT/MANIFEST SUBSYSTEM IS COMPLETE (2026-10-17 session 3):** **N5 options-spec** (`81333cba`,
parse_options == TS parseOptions, the config-assembly foundation), **launch** manifest-replay subcommand
(`799bfc94`, native launch == native mcmc byte-for-byte), **import-A** BEAST parser + sidecars (`db6808ef`,
input.sto/dates.tsv/trait.tsv byte-for-byte), **import-B1** the full 42-plugin descriptor registry (`8fecac35`,
the N4 table), **import-B2** the manifest SERIALIZATION layer (`eda85861`, `rust/src/cli/manifest_builder.rs` =
validateComposition/buildManifestOptions/buildRunManifest; native `__build-manifest` == TS buildRunManifest
byte-for-byte 6/6, with 3 byte-traps fixed: serde `number` integer-valued → integer Number [JS drops the
`.0`], `preserve_order` Map::remove → shift_remove [order], leafAnnotations array-not-joined-string; +
serde_json `preserve_order` crate-wide, verified output-neutral: 148 cargo + native-cli-parity 63/63), and
**import-B3** the beastToEvolMoves/beastToBuilderConfig projection + wired `import` to write manifest.json
(`rust/src/cli/beast_import.rs` map_tree_prior/map_substitution_model/map_clock_model/map_calibrations + the
flag→plugin|option projection + validate → repoint sidecars → stamp version/gitSha/timestamp →
build_run_manifest; gate native-cli-import-manifest == TS CLI across all 13 `doc/examples/beast/*.xml`,
normalized byte-for-byte + the sidecar gate still 14/14). **Item 1 (config-assembly → launch → import) DONE.**
The remaining tail: the betaPower cluster (**KNOB 2a SHIPPED bit-identical 2026-10-18** — `temper(β,·)` at the
42 term-op `(new_ll-*cur_ll)` deltas + fbd_sa + apply_score_accept×2 + ESJD×2 + the logL trace, β=1 no-op;
gate `engine-logsub-parity` "P2 F4.4" β∈{0.3,0.7,0}×DNA-4/protein-6/-8 = mtMismatch=0/accMismatch=0/maxHRΔ=0/
final[λ,μ,r] bit-identical; β=1 full backstop 926/926 0.00e+0. **★ 2b SHIPPED** (`e4f699c7`+`88f7b738`): the
stepping-stone ESTIMATOR (`rust/src/analysis/stepping_stone.rs` betaLadder/estimator/bootstrap + engine
`log_likelihood_untempered_thinned`, gate "P2 F4.4 2b" vs TS runSteppingStone dML/dInc/dSE=0.00e+0) + the
native `marginal-likelihood` SUBCOMMAND (gate "N-marginal-likelihood" native-vs-wasm byte-identical).
[[rust-port-betapower]]. **2b REMAINING:** native `--beta-power` mcmc flag + `β≠1×temperature` reject (small);
then I2 replica MC³ [separate mechanism]) +
I4 input pipeline (Mode-1 degree-2 suppression + reroot + warm-start + scalar-default reconciliation) + the
capstone native-vs-TS-CLI e2e gate + small completeness (profile-nj, codon-init, B6 multifurcation reject).

**★ THE ANALYTICS/REPLICA TAIL IS AN INTERDEPENDENT WEB — the next-unlock dependency graph (2026-10-17):**
Two forks (I2 replica, posterior-predictive) correctly DECLINED one-shot ports and mapped prerequisites —
normal for a deep dependency tree.  The SHARED-INFRA unlocks + what they gate:
- **`loadModel`** (ts/evolbrew/build-run.ts:140 — Dense/Blocky Q + π + λ/μ/r from a `-m <file.json>` + the #163
  unit-rate rescale) **← THE NEXT PIECE**.  Unblocks posterior-predictive + model-finder AND closes a latent
  core-mcmc faithfulness gap: native `-m <file.json>` currently uses HARDCODED λ=0.05/μ=0.06/r=0.4, not the
  file's rates (invisible to the native-vs-wasm two-hop; the built-in `-m jc69`/`lg` selectors are unaffected).
  Gate: native loadModel == TS loadModel (Q/π/λ/μ/r) on a model JSON + the default-fallback cases + the λ<μ adjust.
- **SimulateHistory** ✅ → posterior-predictive + calibrate-weights.  **betaPower tempering knob** (the invasive
  dual-use `engine_likelihood` change, I2's checkpoint-1, needs a full ~65-min β=1 backstop) → replica MC³ +
  marginal-likelihood/stepping-stone.  **bionjHistoryFromAlignedMSA driver** (NJ core ported) → model-finder +
  I4 warm-start/treeless input.
- Then the leaf subcommands: posterior-predictive ✅ (`053f42c6`), MCC consensus-tree ✅ (`f844b9b1`).  REMAINING
  leaf subcommands, each its own focused gated increment (all byte-matchable, none a rhythm-sized quick win):
  **model-finder** (loadModel ✅ + **BioNJ** [`bionjHistoryFromAlignedMSA`, UNPORTED — shared with init/I4] + the
  coordinate-golden ML fitter + IC menu; pure f64, byte-hazard = the golden-section/logSumExp op order);
  **MEA consensus-alignment** (HARD — `buildColumnDAG`+`decodeConsensus` frontier-lattice beam DP + `decodeMEA`
  escalation + `backboneConsensus`/`representativeSampleKeys` + the `--method fsa` `fsaConsensusFromTrace` +
  `renderBaliPhyMAP`; byte-hazard = many Map-iteration/beam-tie-break #12 surfaces feeding the path pick);
  **init** (full warm-start pipeline: BioNJ + Viterbi/AMAP sequence-annealing + NR distance fit — heaviest);
  NEXUS/BEAST **import** (XML parse + builder-config); FASTA read; B6 multifurcation reject.  **calibrate-weights**
  (SimulateHistory ✅ + trace-ESS + a grid search that RUNS chains → needs the N7 config bulk) and **I2 replica +
  I3b + marginal-likelihood** are the betaPower-gated / chain-running cluster (do last).  Recommended next:
  BioNJ → model-finder (shared unlock, fewest #12 hazards), then MEA consensus-alignment.
- **Fork reliability degrades after ~8 delegations in a session** (a no-op mis-fire + a "fork-delegation limit"
  signal) — continuation should port `loadModel` inline or in a fresh session, then the leaf subcommands on top.
**Maximal scope (literal "all of TS ported"):** + I4 warm-start **[L]** + I3 resume **[L]** + I2 replica/
multi-family **[XL]** + I7 analytics (7 subcommands) **[XL]** + NEXUS/BEAST import **[M]** + B6 multifurcation
reject **[S]**.  Honest sizing: the minimal path is a multi-piece program (each L/M lands as its own
gated+committed increment, never half-wired); the maximal tail is several more largely-independent
subsystems.  Full synthesis: workflow `wf_196936c4-6bd` output (persisted in the session transcript dir).

## ★ CURRENT STATE + EXECUTION ORDER (2026-10-15, audit `wf_9ab3e40c-c2f`)

The entire **§A plugin/move/model/prior surface is COMPLETE and bit-identical** (all align/topology moves incl.
BMTR, every substitution model, all 13 Mode-2 tree priors + clocks + calibration + dated moves, phylogeography,
onHistoryProposed hooks, ancestral, Rate4Site). **§A is NOT owed.** The genuine remaining Phase-1 work is the
**§C INFRA** that turns the parity-validated engine into a standalone native `evolmoves` binary whose output is
**byte-for-byte identical to the TS CLI**. It is marshalling / I/O / orchestration / resume — NOT new engine
numerics (one exception: I2 needs a tempering knob). **★ B5 "non-reversible Q correctness gap" was a FALSE
ALARM (retired 2026-10-17, audit `wf_196936c4-6bd`):** CAT-GTR / C-mixture are SHIPPED with per-class
REVERSIBLE generators (`build_gtr_q(ρ, π_c)`, detailed-balance ~1e-14) ⇒ the `ReversibleExp` reversibility
assert is an inert CORRECT backstop that never fires on any reachable model; nothing to port.

**Status (2026-10-15):**
- **I1 single-chain runner loop — SHIPPED** (the loop + R1–R8 recording + ESS/target-ESS stop + move-weight
  adaptation are in `engine_move_chain`+`trace_diag.rs`+`runner.rs`, 0.00e+0). Owed only as *reachability*
  (config entry → I6, resume payload → I3, burnIn>0 gate → B1). **Do NOT re-implement.**
- **I5 I/O — PARTIAL.** Done: Newick r/w, decimal-year, Stockholm-annotation read, residue/alphabet/IUPAC.
  Owed (critical): `parseTreeAndMSA` (aligned-body → `HistoryData`), `historyToStockholm` writer; (protein) PAML
  parse + LG/WAG/JTT/Dayhoff; (misc) file-resolver, newick-meta `[&kind=…]`. Deferrable interop: NEXUS, BEAST.
- **I6 native binary + CLI — 0%** (lib-only crate, no `main.rs`/`[[bin]]`/clap). clap over options-spec (375 mcmc
  specs + coercion/negation-booleans/parseOptions); `validateComposition`; registry descriptor tables;
  `manifestDigest`; opts→engine-config assembly (`buildAnalysisConfig` ~1520 L — the real bulk); config-struct
  `engine_run_mcmc` façade (optional — can call the 60-arg `engine_move_chain` directly).
- **I3 checkpoint/resume — PARTIAL** (TS shipped; Rust read-only). Owed: MT-state hex codec + `from_state`;
  resume inputs; `HistoryData` Serialize as node-PAIRS canonical-sorted (NEVER the u64 packed key) + round-trip
  parity; extra-slot codec; per-op finalMoveState; `manifestHash` (sha256); `MCMCSnapshot` + writer + fs/store.
- **I2 replica MC³ + multi-family — 0%.** Needs a tempering knob (engine is cold-rung only); then swap loop,
  per-rung config, adaptive ladder, cold-rung ESS-stop; multi-family linkage/coupled-Metropolis/shared-tree/pooled-GTR.
- **I4 warm-start — PARTIAL** (FSA DP kernels shipped). Orchestration 0%: viterbi-sl (default aligner), profile-NJ,
  bionj-history (treeless), input wiring (build-run, warm-init format/alphabet detect).
- **I7 analytics — 0%.** 7 subcommands (consensus-alignment/MEA, consensus-tree/MCC, score-msa, model-finder,
  posterior-predictive, marginal-likelihood/stepping-stone, calibrate-weights) + trace-report writers; shared dep
  forward `SimulateHistory`.
- **§A2 Electric Monk — engine SHIPPED**; 3 CLI-layer pieces re-wire in the native CLI (gaps-as-missing ingest,
  `ELECTRIC_MONK_DISABLED_MOVES`, rectangular precondition).
- **§B corners:** OPEN — **B5 RETIRED (FALSE alarm, 2026-10-17): CAT-GTR / C-mixture use per-class REVERSIBLE
  generators ⇒ the reversibility assert never fires on a reachable model; nothing to port**; B1 burnIn>0
  adaptation + non-default kappa-range (lognormal α-prior is NOT CLI-reachable ⇒ deferred-by-name, no gap);
  B3 candidateScorer (no consumer; Mode-2 candidateFilter already ported via Inc 17); B6 throw-vs-reject tail
  (#28, unreachable on valid input); B7 Mode-2 test holes; B4 degree-2 peel repair (perf). B2 band-width SHIPPED.

**Execution order (dependency-first; each gate = native-CLI invocation output == TS-CLI output byte-for-byte):**
- **Phase 0 — minimal reachable binary — ✅ SHIPPED (2026-10-15, M0 reached).** N1 `parse_tree_and_msa`
  (`rust/src/io/mod.rs`, Stockholm+tree → `HistoryData`; content-identical to TS, `engine-io-parity` N1 3/3,
  commit `03b07663`) → N2 `history_to_stockholm` (`rust/src/engine.rs`; byte-identical to TS, N2 3/3,
  `360b9fa7`) → N3 the native binary (`rust/src/bin/evolmoves/main.rs` + `[[bin]] evolmoves` behind the `cli` feature +
  clap; `parse_stockholm_min` reader + `run_mcmc_minimal` [base-TKF92/Mode-1/JC69-DNA, the full base move
  set] + `final_history`/`to_history_data` extraction). **`evolmoves mcmc --input x.sto --iterations N
  --seed S -o out.sto` runs a real chain natively** and its output is byte-for-byte identical to the same
  `run_mcmc_minimal` pipeline via wasm (gate `native-cli-parity` 3/3: DNA-4 n=30/75, DNA-6 n=50). ★ Because
  the native binary and the wasm reference are DIFFERENT build targets, this is also the first
  **native-vs-wasm engine bit-identity** check — it confirms the `detm`/libm seam end-to-end. **← M0
  milestone: a native binary runs a bit-identical chain.**
- **Phase 1 — full-flag CLI parity:** N4 registries (**M**) → N5 clap full options-spec+coercion (**L**) → N6
  validateComposition (**M**; folds Electric-Monk precondition + kappa-range/α-prior guards) → N7 opts→engine-config
  assembly `buildAnalysisConfig` (**XL — the bulk**; gate: full-flag native mcmc == TS across 4/6/8×DNA/protein +
  plugins/priors/Mode-2) ∥ N8 PAML+LG/WAG/JTT/Dayhoff (**M**, parallel) ∥ N9 config-struct façade (**M**, optional).
  - **✅ SHIPPED so far (2026-10-15):** N8 (all 4 protein matrices byte-identical, `066cc900`/`5bc11545`); and the
    **native-CLI SCALAR-config slice** — `evolmoves mcmc` now takes `-m` model selection (JC69 DNA + LG/WAG/JTT/Dayhoff
    protein, `83bd0615`), the 7 move-weight flags (TS names + defaults, `921b8a64`), `--sample-indel` (`04e6c808`),
    and `--bl-prior-rate` (`abfb73e5`), each byte-for-byte vs the via-wasm pipeline + native-vs-wasm bit-identical.
    `run_mcmc_minimal` carries these as scalars.  **★ N7 FIRST SLICE — the `sampleInitial` rng-draw phase + `--gamma`
    SHIPPED (2026-10-15):** the keystone the scalar-config features sidestepped — a REAL `runMCMC` draws the initial
    SAMPLED state (per-term `sampleInitial` on the SAME chain rng, registration order) BEFORE the move loop, whereas
    the engine-parity gates pin it via `resumeExtra` (TS skips `sampleInitial` ⇒ 0 rng).  A native CLI (no resumeExtra)
    must reproduce each draw.  Done for +Γ: `EngineState::sample_initial_gamma_alpha` draws `α=−ln(max(1e-300,rng()))/rate`
    (TS `sampleAlpha` exp branch) between `new` and the loop (via a bit-neutral split: `engine_move_chain` now =
    `new` + `engine_move_chain_inner(s,n)`, so the native path can insert the draw; all 185 gates unchanged).
    `run_mcmc_minimal_gamma` + `engine_run_mcmc_minimal_gamma` wasm + `main.rs --gamma K`/`--weight-gamma-alpha`.
    **Double-gated:** (1) `engine-logsub-parity` §N7 — `engine_run_mcmc_minimal_gamma` (α DRAWN) == REAL `runMCMC
    {gammaIidRateMixture({K})}` with NO resumeExtra, **maxHRΔ/maxMixΔ/maxBLΔ=0.00e+0** on DNA-4/protein-6/-8 (drawn
    α=0.600974, non-vacuous); (2) `native-cli-parity` — native binary `--gamma 4` == via-wasm, byte-for-byte on
    DNA-4+protein-4.  Investigation confirmed `--gamma` registers `gammaIidRateMixture` as the SOLE prior term ⇒ its
    α is the only sampleInitial draw (position 0), nothing draws before it, move loop continues same-rng at position 1.
    **★ N7 SECOND SLICE — +I (`--invariable`) + generalized folded-mixture sampleInitial SHIPPED (2026-10-15,
    `b346b90c`):** `EngineState::sample_initial_pinv` draws `p_inv = sampleBeta(a,b) = X/(X+Y)`, `X,Y ~
    sampleGammaShape1` — `block_gibbs::sample_gamma_dirichlet` (the CLAMPED Box-Muller, scale 1) is bit-identical
    to `invariable.ts`'s `sampleGammaShape1`, so the X-then-Y draw order + rng stream match TS.  `run_mcmc_minimal_mix`
    generalizes the entry (draws α and/or p_inv in CLI registration order gamma(595)→invariable(600); +Γ-only
    `run_mcmc_minimal_gamma` is now a thin shim over it, so the committed +Γ gate stays bit-identical); `main.rs
    --invariable`/`--weight-pinv`.  Gated §N7 (mix): +I-only + +Γ+I == real runMCMC (NO resumeExtra) =
    **maxHRΔ/maxMixΔ/maxBLΔ=0.00e+0** on 4/6/8-taxon × DNA/protein (p_inv drawn 0.033691/0.023149, non-vacuous) +
    native-cli-parity 11/11.
    **★ The sampleInitial rng-draw PHASE is now COMPLETE for the folded-mixture family** — +Γ, +I, +Γ+I are the
    ONLY CLI-triggered prior-draw-from-no-fixed-init terms.  The OTHER model families do NOT need a sampleInitial
    slice: `--sample-indel` starts from the model's FIXED λ/μ/r (no draw — already gated), GTR starts from a FIXED
    `init` (exch/freq, derived from the model — no draw), and Mode-2 tree state is WARM-START-derived (the
    resumeExtra-style node-ages/rates channel, not a prior draw).  So the keystone the scalar-config slice
    sidestepped is DONE.
    **★ N7 THIRD SLICE — GTR (`--gtr`) + the config-STRUCT consolidation SHIPPED (2026-10-15):** a parallel
    comprehension workflow mapped every family's flag→wire→init→exclusivity→gate; GTR is the first clean
    fixed-init substitution OWNER (engine side fully shipped #21).  `block_gibbs::gtr_params_from_rate_matrix`
    (the fixed-init seed `exch=0.5·(Q_ij/π_j+Q_ji/π_i)` Σ-normalised, `freq=π`; pure f64 ⇒ IEEE-identical to TS
    `gtrParamsFromRateMatrix`).  **The `NativeRunConfig` struct + `run_mcmc_native(cfg)` entry** now subsume the
    `run_mcmc_minimal*` scaffold (cleanup #11 RESOLVED — they're thin shims over it, bit-identical BY
    CONSTRUCTION: base→`SubModel::none()`, mixture→the wire, `gtr:None`); `engine_run_mcmc_native(history, q, pi,
    config_json)` wasm; `main.rs --gtr`/`--weight-gtr-exch`/`--weight-gtr-freq`/`--gtr-block-size`/`--no-gtr-normalize`.
    Gated: engine-logsub §N7 (config-struct) GTR freq + freq/exch == runMCMC {gtrBlockGibbs} **0.00e+0** on
    4/6/8-taxon × DNA/protein (non-vacuous) + native-cli-parity 2 `--gtr` cases byte-for-byte (the binary's
    Rust seed == TS `gtrParamsFromRateMatrix` byte-for-byte).  Existing §N7 +Γ/+I (9/9) + native-cli-parity
    (now 13/13) stay 0.00e+0 through the reroute.
    **★ N7 FOURTH SLICE — GY94 codon (`-m <codon.json> --sample-gy-omega`) SHIPPED (2026-10-15, GY94-a `1d188d72`
    engine config-struct + GY94-b `93083cb8` native codon path):** the second substitution OWNER on the
    config-struct (`NativeRunConfig.gy94`), and the first CODON family — so it brought the shared codon infra:
    io.rs `parse_tree_and_msa` generalized to a FIXED-WIDTH tokenizer (`tokenize_fixed_width`, single-char
    reduces exactly), a `-m <codon.json>` model-JSON loader (`load_codon_model_file`: 61 codon freqs +
    STANDARD_CODON_ORDER assert), the `--sample-gy-omega`/`--sample-gy-kappa` flags, and the codon/factor-required
    refusal.  **Two REAL codon-only bugs fixed** (uncaught by the single-char N1/N2 gates): (1) `is_gap_token` — a
    full-gap codon `---` is NOT a gap but present-undecodable (TS `isGap(c)=c===gapChar`, single char), like `*`;
    (2) `history_to_stockholm` must WIDTH-MATCH gap/wild columns (`---`/`***`) to the token width.  Gated:
    engine-logsub §N7-GY94 (config-struct ω/κ chain == runMCMC {goldmanYangKaKs} 0.00e+0 on codon-4/6/8) +
    engine-io-parity N1-codon/N2-codon (tokenizer + writer == TS, incl `---`/`***`) + native-cli-parity N9-codon
    (binary byte-for-byte).  **★ The codon tokenizer + model-JSON loader now UNBLOCK every codon-based plugin**
    (MutSel, codon-site-ω, branch-ω, branch-site-ω, MutSel-sites — all `-m <codon.json>` + a `NativeRunConfig`
    field).
    **★ N7 FIFTH SLICE — RASER (`--sample-raser`) + MutSel (`-m <codon.json> --sample-mutsel`) SHIPPED
    (2026-10-15):** two more substitution OWNERS on the config-struct (`NativeRunConfig.raser` / `.mutsel`),
    each the GTR/GY94 pattern — a wire struct (`RaserModelWire` / `MutSelModelWire`, serde Deserialize) +
    `run_mcmc_native` maps it to the engine model + `main.rs` flags + the single-class owner-exclusivity /
    +Γ/+I mixture-conflict / codon-factor-required guards (all now count RASER + MutSel).  RASER is the
    covarion/SSRV owner (ν/α fixed-init, log-RW slides, any alphabet).  MutSel is the second CODON owner
    (per-AA or per-codon fitness fixed-init all-0, HKY κ; `nuc_freqs` from `--mutsel-nuc-freqs` else the ported
    `nuc_freqs_from_codon_eqm` default — byte-identical to TS `nucFreqsFromCodonEqm`, STANDARD_CODON_ORDER).
    Gated: engine-logsub §N7-RASER (ν[+α] config-struct chain == runMCMC {raserPrior} 0.00e+0, sampleAlpha on/off
    × CASES) + §N7-MutSel (fitness[+κ] config-struct chain == runMCMC {mutSelPrior} 0.00e+0 on aa/unif + aa/NONunif
    + codon/NONunif × codon-4/6/8, 9/9) + native-cli-parity (`--sample-raser[-alpha]` ×2, `--sample-mutsel`
    binary byte-for-byte).  The full engine-logsub-parity backstop stays green (the config-struct reroute +
    additive `raser`/`mutsel` fields are bit-neutral: `#[serde(default)]` ⇒ `None` when absent ⇒ the shims +
    every engine_move_chain gate unchanged).
    **★ N7 SIXTH SLICE — codon-site-ω / FUBAR (`-m <codon.json> --sample-site-omega`) SHIPPED (2026-10-15):**
    the FIRST per-column-MIXTURE owner on the config-struct (`NativeRunConfig.site_omega`) — the §A3 FUBAR
    template the other per-column families (branch-site-ω / MutSel-sites / CAT / cmixture / partition) follow.
    A per-column ω-class over a FIXED GY94 ω-grid + conjugate Dirichlet weights + per-column z-map (empty init,
    NO rng draw) + the two Gibbs ops (reassign + weight).  `main.rs` ports `default_omega_grid` (byte-identical
    to TS `defaultOmegaGrid`) + `--site-omega-classes`/`--site-omega-grid`/`--site-omega-conc`/weights; κ fixed
    at 2 (the `codonSiteOmegaPrior` default, not a CLI flag).  **New wrinkle vs the scalar owners: the coord-key
    name-primary canonicalization** — the SiteOmegaWire carries `leaf_names` (node→name), built in the binary
    from `parsed.node_names`, so the z-map keys match TS `buildClusterContext` on the same history.  Gated:
    engine-logsub §N7-SiteOmega (z-map + weights + BL config-struct chain == runMCMC {codonSiteOmegaPrior}
    **0.00e+0** on codon-4/6/8, reassign + weight fire, z populated, weights off uniform) + native-cli-parity
    N9-codon-site-omega (binary `--sample-site-omega` byte-for-byte).
    **★ N7 SEVENTH SLICE — MutSel-sites / MutSel-CAT (`-m <codon.json> --sample-mutsel-sites K`) SHIPPED
    (2026-10-16):** the second per-column-MIXTURE owner (`NativeRunConfig.mutsel_sites`) — a per-column class
    over K SAMPLED 20-aa fitness profiles + conjugate Dirichlet weights + per-column z-map (empty init, NO rng
    draw) + THREE ops (reassign + weight + per-class fitness slide).  Combines the site-ω template (z-map +
    weights + `leaf_names` coord-key) with the MutSel machinery (`nuc_freqs_from_codon_eqm` default, per-free-aa
    fitness fixed-init all-0, free_indices 1..19 ref-'A'-pinned).  `main.rs` adds `--sample-mutsel-sites K`
    (0 = off) + `--mutsel-sites-kappa`/`-fitness-sd`/`-conc`/`-nuc-freqs`/weights.  Gated: engine-logsub
    §N7-MutSelSites (z-map + weights + profiles + BL config-struct chain == runMCMC {mutSelSitesPrior}
    **0.00e+0** on codon-4/6/8, reassign + weight + fitness fire) + native-cli-parity N9-codon-mutsel-sites
    (binary `--sample-mutsel-sites 2` byte-for-byte, 19/19 suite).
    **★ N7 EIGHTH SLICE — branch-ω / PAML two-ratio branch model (`-m <codon.json> --branch-omega "A,B"`)
    SHIPPED (2026-10-16):** the first per-BRANCH-dispatch owner (`NativeRunConfig.branch_omega`) and the first
    with a **topology-keyed foreground clade** — so it brought the NEW native sub-port
    `engine::branch_omega_foreground_set` (the TS `foregroundBranchSet` port: taxa→leaf node ids→`mrca` [climb
    until Descendants⊇leafset]→stem edge [or clade subtree], resolved against `canonical_root`=max-id via
    `directed_topology`; stem-mode whole-tree ⇒ Err).  Comprehension-workflow-mapped first (5 parallel readers →
    the exact resolver semantics + root convention, gate recipe, CLI/wire defaults, main.rs integration), the
    root/mrca matching being the one real divergence risk.  `main.rs` adds `--branch-omega`/`-mode`/`-kappa`/
    `--weight-branch-omega`, inverts `parsed.node_names` for name→id, and — being FIXED-TOPOLOGY — FORCES the
    topology movers off (`eff_reattach_mtm`/`eff_prune_graft`=0 when branch-ω on, mirroring the TS plugin's
    disablesMoves; warns if the user passed them).  C=2 ω's [0.4,1.0] (TS hardcodes), per-class log-RW σ=0.3,
    ω~Gamma(1,1).  Gated: engine-logsub §N7-BranchOmega (ω-vector + BL config-struct chain == runMCMC
    {branchOmegaPrior} **0.00e+0** on codon-4/6/8, ω-slides fire, fgEdges=1 ⇒ the native resolver matches TS — a
    wrong fg_set would diverge maxHR) + native-cli-parity N9-codon-branch-omega (binary `--branch-omega A,B`
    byte-for-byte, 20/20 suite).  branch-ω unblocks branch-site-ω (reuses the foreground resolver).
    **★ N7 NINTH SLICE — branch-site-ω / Yang-Nielsen model A (`-m <codon.json> --branch-site-omega "A,B"`)
    SHIPPED (2026-10-16):** the first TWO-plugin composition owner (`NativeRunConfig.branch_site_omega`) — a
    per-COLUMN 4-class mixture (z-map + Dir weights, the site-ω template) × a per-BRANCH foreground dispatch
    (REUSES `branch_omega_foreground_set` verbatim).  No new sub-port — it composes the two patterns branch-ω +
    site-ω established.  `main.rs` adds `--branch-site-omega`/`-mode`/`-kappa`/`--weight-branch-site-omega`;
    [ω0,ω2]=[0.4,2.0] (TS hardcodes), per-class σ=0.3, ω0/ω2~Gamma(1,1), Dir(δ=1) weights.  FIXED-ALIGNMENT
    (moving deferred-by-name) AND FIXED-TOPOLOGY ⇒ the forcing generalized: `fixed_topology` (branch-ω ∪
    branch-site-ω) zeros reattach/pg; `bso_on` ALSO zeros alignBranch/alignNode/alignSubtree (branch-ω keeps
    alignment) — mirroring the TS plugins' disablesMoves, stderr-noted.  Gated: engine-logsub §N7-BranchSiteOmega
    (z-map + weights + [ω0,ω2] + BL config-struct chain == runMCMC {branchSiteOmegaPrior} **0.00e+0** on
    codon-4/6/8, all 4 moves [reassign/weight/ω0/ω2] fire) + native-cli-parity N9-codon-branch-site-omega
    (binary `--branch-site-omega A,B` byte-for-byte, 21/21 suite; fixed-topology+alignment forcing confirmed).
    This COMPLETES the codon dN/dS owner family (GY94, codon-site-ω, branch-ω, branch-site-ω) + MutSel/MutSel-sites.
    DEFERRED-BY-NAME: `--branch-site-omega-moving` (the onHistoryProposed born-column repair — a §A2 consumer,
    separate from the config-struct owner wiring).
    **★ N7 TENTH SLICE — partition / partitioned relative-rate (`--partition codon|ranges`, `--partition-model
    linked-rate|unlinked-gtr`) SHIPPED (2026-10-16):** the first GIVEN-label per-column owner
    (`NativeRunConfig.partition`) and the first ANY-alphabet one (not codon-only) — so it brought the NEW native
    sub-port `engine::partition_labels` (ports TS `parsePartition` [codon mod-3 / 1-based ranges / 'rest'] +
    `contiguify`, over the BUILT-MSA column count in the SAME `build_msa` column order the peel uses
    [`canonical_root`+`directed_topology`+`postorder`+`build_msa`]) — a **column-order matching risk** the gate
    validates.  `main.rs` adds `--partition`/`-model`/`-conc`/`-freq-conc`/`-exch-conc`/`--weight-partition-{rate,
    freq,exch}`; p_k = col-proportion, q init = p (rate 1), κ's rate 500 / freq 300 / exch 300 (partitionRatePrior
    defaults), unlinked seeds per-category freq/exch from the -m Q via `gtr_params_from_rate_matrix`.  FIXED-
    ALIGNMENT + FIXED-TOPOLOGY (reuses the generalized forcing).  Gated: engine-logsub §N7-Partition (linked-rate
    rateSlide + unlinked-GTR rate/freq/exch config-struct chains == runMCMC {partitionRatePrior} **0.00e+0**,
    final q + π_k + ρ_k + BL bit-identical, slides fire + q moves) + native-cli-parity N9-partition (binary
    `-m jc69 --partition codon` byte-for-byte, 22/22 suite).
    **★ N7 ELEVENTH SLICE — CAT / PhyloBayes DP site-profile mixture (`--sample-cat` [`--cat-gtr`]) SHIPPED
    (2026-10-16):** the first GROWABLE-K owner (`NativeRunConfig.cat`) — the engine DP sampler was already
    shipped (#77), so this is the config-struct wiring: a per-column latent class over a growable set of
    F81/Poisson (CAT-Poisson) or shared-exchangeability (CAT-GTR) profiles, Neal Alg-8 reassign + α slice +
    profile/ρ Dirichlet-RW.  No new sub-port (reuses the `leaf_names` coord-key).  Starts from ONE seeded class
    (profiles=[model eqm], z-map empty ⇒ NO rng draw).  `main.rs` adds `--sample-cat`/`--cat-alpha`/
    `--cat-aux-classes`/`--cat-gtr`/`--weight-cat-{reassign,profile,alpha,rho}`; any alphabet; topology-off
    forcing (CAT's topology co-sampling is opt-in; it KEEPS alignment — the moving-align repair is the §A2 path
    the move loop drives, inherited bit-neutrally through the config-struct reroute).  Gated: engine-logsub
    §N7-CAT (CAT-Poisson FULL DP [reassign+α+profile] on 3 fixtures — the DP opens classes, K→5, z-map +
    profiles + α + BL **0.00e+0** — AND CAT-GTR [profile+ρ] 0.00e+0) + native-cli-parity N9-cat (binary
    `-m lg --sample-cat` byte-for-byte, 23/23 suite).  Only **cmixture** remains of the §A substitution owners.
    **★ N7 TWELFTH SLICE — C-mixture / LG+C profile mixture (`-m lg-cN.json --sample-cmixture`) SHIPPED
    (2026-10-16) — the §A substitution-owner family is now COMPLETE on the config-struct:** the IMMUTABLE
    site-class profile mixture (`NativeRunConfig.cmixture`) — weights + per-class π^(c) + shared ρ, resampled by
    the Holmes-Rubin block-Gibbs (weightGibbs(85)+profileGibbs(86)+exchGibbs(87)).  Brought the NEW native
    MODEL-I/O sub-port `load_cmixture_model_file` (the `mixtureParamsFromRateMatrix` port: parses the
    `{alphabet, mixture:[{weight,rootprob,subrate}]}` C-mixture JSON → per-class frequency = `rootprob`, shared
    ρ = class-0's `gtr_params_from_rate_matrix` extraction; `model_spec` dispatches a `.json` file with a
    `mixture` field here vs the codon loader) — the first BlockyRateMatrix model-file loader, reusable by the
    deferred tkfdp/dynfield.  `main.rs` adds `--sample-cmixture`/`--weight-cmixture-{weights,profiles,exch}`/
    `--no-cmixture-normalize`; FIXED-alignment + topology (reuses the generalized forcing).  Gated: engine-logsub
    §N7-CMixture (the 3 block-Gibbs moves, synthetic-profile wire == runMCMC {cMixtureBlockGibbsPrior} **0.00e+0**
    on 3 fixtures, final w/π^c/ρ + BL) + native-cli-parity N9-cmixture (binary `-m lg-c10.json --sample-cmixture`
    byte-for-byte via the native loader == TS mixtureParamsFromRateMatrix, 24/24 suite).  **All 10 §A
    substitution owners (GTR, GY94, RASER, MutSel, codon-site-ω, MutSel-sites, branch-ω, branch-site-ω,
    partition, CAT, cmixture) are config-struct + native-binary bit-identical.**
    **★ N7 THIRTEENTH SLICE — Electric Monk / fixed-alignment indel-off profile (`--electric-monk`) SHIPPED
    (2026-10-16) — the FIRST INDEL owner:** the indel factor is forced to a CONSTANT `logIndel=0`
    (`IndelFactor::ConstantZero`, mirroring the TS `electricMonkIndelTarget()` `'indel-pairhmm'` override) via a
    new `#[serde(default)] NativeRunConfig.indel_off: bool` threaded into `run_mcmc_native`'s `EngineState::new`
    (replacing the hardcoded `false`; the `run_mcmc_minimal{,_mix,_gamma}` shims pass `false` ⇒ bit-neutral).
    `main.rs` adds `--electric-monk`: it REFUSES `--sample-indel` (no indel model to sample ⇒ die + exit-1), and
    FORCES the realigning moves off (`eff_align_* = 0` AND `eff_reattach_mtm = 0` — the realigning topology mover
    — while KEEPING pruneGraft/NNI, exactly the TS `ELECTRIC_MONK_DISABLED_MOVES` set: a BEAST-style run still
    searches topology non-realigningly).  Gated: engine-logsub §N7-ElectricMonk (treeScale+branchSlide+pruneGraft,
    `indel_off:true` + `bl_prior_rate:10` == runMCMC `{electricMonkIndelTarget(), exponentialBranchLengthPrior(10)}`
    **0.00e+0** on gapped DNA-4 / protein-6/8, topology+BL+pairwise MSA bit-identical) + native-cli-parity
    N9-electric-monk (binary `-m lg --electric-monk --weight-spr 1` byte-for-byte on an UNGAPPED protein-4, 25/25
    suite).  **DEFERRED-BY-NAME:** the gaps-as-missing INGEST (Electric-Monk's rectangular-history + gap-wildcard
    alphabet) is a parse-LAYER concern — the native `parse_tree_and_msa` treats gaps as absent, so a GAPPED
    `--electric-monk` input is not yet faithful; the gate uses an ungapped alignment to sidestep it (the indel-off
    + move-forcing wiring is complete and validated; the ingest is a separate N7/N1 follow-up).
    **★ N7 FOURTEENTH SLICE — MixFrag fragment-mixture indel owner (`--mixfrag` fixed / `--sample-mixfrag`
    resampled) SHIPPED (2026-10-16) — the SECOND indel owner, closing the indel-owner family:** the indel TARGET
    factor becomes `IndelFactor::Override` (per-fragment geometric `r_f` + weight `w_f` mixture; the TKF92 λ/μ are
    the per-fragment birth/death rates), driven by a new `NativeRunConfig.mixfrag: Option<MixFragWire>`
    (`{exts, weights, sample?}` — `sample` present ⇒ the two MH logit-slides mixfragExtSlide(114)/
    mixfragWeightSlide(115) over the now-MUTABLE mixture; absent ⇒ FIXED).  `MixFragWire` made `pub`; `run_mcmc_native`
    splits it into the resident `MixFragMixture` + `Option<MixFragSampleCfg>` (== `parse_mixfrag_json`) and passes
    them in the first two "plugin None" slots; mixfrag Some takes priority over `indel_off` (Override > ConstantZero
    > Rates).  `main.rs` adds `--mixfrag [file]` / `--sample-mixfrag [file]` (no value ⇒ the bundled F=2 Pfam default
    `{exts:[0.4139631,0.8603085], weights:[0.7008607,0.2991393]}`; a JSON file `{"exts","weights"}` ⇒ that mixture),
    refuses `--mixfrag` + `--sample-mixfrag` together AND mixfrag + `--electric-monk` (both own indel); KEEPS the
    realigning moves (unlike Electric Monk); composes with `--sample-indel` (λ/μ sampled → fed to the Override, the
    r-slide auto-zeroed by #90D).  Gaps score as indels ⇒ the native gaps-as-absent parse is the correct MixFrag
    ingest (no gaps-as-missing concern).  Gates: engine-logsub §N7-MixFrag — FIXED realign chain
    (treeScale+branchSlide+alignBranch+Node+Subtree+reattachMtm) == runMCMC {mixfragIndelTarget} on DNA-4/protein-6/8
    + SAMPLING (the two slides, N=120, ±`--sample-indel`) == runMCMC {mixfragSamplingTarget} on DNA-4/protein-8 —
    all **0.00e+0** (topology+BL+MSA / final mixture bit-identical) + native-cli-parity N9-mixfrag (binary
    `-m lg --mixfrag` realign chain byte-for-byte, GAPPED protein-4, 26/26 suite).  **Both INDEL owners (Electric
    Monk, MixFrag) are now config-struct + native-binary bit-identical.**
    **★ N7 FIFTEENTH SLICE — MixDom generalised Phylo-HMM (`--mixdom` ordered / `--sample-mixdom` train) SHIPPED
    (2026-10-16, TWO sub-increments) — the LAST owner, and the ONLY one that owns BOTH the substitution AND indel
    factors.**  Sub-inc 1 (config-struct, `d63008dc`): extracted the inline wire→resident conversion into
    `MixDomTermWire::to_resident(self) -> Option<MixDomResident>` (MixDom alone had it baked inside
    `parse_mixdom_resident_json`; now matches the sibling `XWire::to_resident` pattern — behaviour-preserving,
    full backstop 842/842) + `NativeRunConfig.mixdom_term: Option<MixDomTermWire>` mapped via `.and_then(to_resident)`
    (ψ seeded by a sampleInitial whole-tree SamplePaths INSIDE EngineState::new ⇒ the native path just passes Some).
    Gated engine-logsub §N7-MixDom ORDERED (treeScale+branchSlide+alignBranch+resampleOrdering == runMCMC
    {mixdomOrderedTarget}) + TRAIN (N=120, the 6 data-informed param moves == runMCMC {mixdomTrainTarget}, final
    MSA+ψ+BL + the 5 final_mixdom.* slots) — all **0.00e+0** on DNA-4/protein-6/8.  Sub-inc 2 (native binary): the
    bundled d3f1 model embedded as `rust/src/models/mixdom_d3f1.rs` (GENERATED from ts/io/mixdom-d3f1.data.ts — no
    hand-copy; `num.toString()` round-trips to the identical f64) + `mixdom_d3f1_term_wire(leaf_names, train)`
    (per-domain `exch` = the extractExchFlat round-trip `(sExch·pi)/pi` upper-tri — reproducing the TS CLI's
    Q-then-extract so the native wire is byte-for-byte with `--mixdom`), `main.rs --mixdom`/`--sample-mixdom`
    (owns both factors ⇒ counted in `n_sub_owners` + refused vs electric-monk/mixfrag + the two mutually exclusive;
    requires the 20-aa PAML residue order; FIXED-topology via `fixed_topology` ⇒ reattach+pruneGraft off, align
    KEPT).  Gated native-cli-parity N9-mixdom (binary `-m lg --mixdom` ordered + `--sample-mixdom` train
    byte-for-byte via the authoritative `loadMixDomD3f1`→extractExchFlat reference wire, 28/28 suite).  **The
    ENTIRE substitution + indel owner family (11 sub, 2 indel, MixDom-both) is now config-struct + native-binary
    bit-identical.**
    **★ N7 SIXTEENTH SLICE — trait-CTMC (Lemey discrete-trait phylogeography) (`--trait-ctmc <states> --trait-data
    <tsv>`) SHIPPED (2026-10-16) — the FIRST ADDITIVE likelihood FACTOR (not an owner):** the trait DATA likelihood
    is a THIRD additive term (`engine_likelihood = logSub + logIndel + traitLogLikelihood`), so it COMPOSES with any
    substitution/indel model + MASCO — NOT in `n_sub_owners`, NO move-forcing; it only ADDS the 4 term-ops
    (exch 104 / freq 105 / rate 106 / indicatorFlip 107).  Carried via a new `#[serde(default)] NativeRunConfig.trait_json:
    String` (Approach X — the engine's existing `trait_json: &str` seam; `run_mcmc_native` threads `&cfg.trait_json`,
    `""` ⇒ None ⇒ byte-identical; shims pass `String::new()`).  `main.rs` adds `--trait-ctmc`/`--trait-data`/
    `--trait-bssvs`/`--weight-trait-{exch,freq,rate,bssvs}`: parses the comma-state list (position = state index),
    ingests the `name<TAB>state` TSV (name→node via `parsed.node_names`, label→index via the state position; absent
    leaves ⇒ wildcard), and builds the `TraitCfg`-shaped JSON via `serde_json::json!` (FLAT default init — exch/freq/
    rate/κ/σ OMITTED ⇒ `parse_trait` defaults, matching the TS flat-init CLI; `indicators` all-on iff `--trait-bssvs`;
    `poisson_mean=D-1`).  trait's `sampleInitial(_rng)` draws no rng ⇒ no init-draw to reproduce.  Gated: engine-logsub
    §N7-Trait (base: treeScale+branchSlide+4 trait moves, N=120 κ/σ-adapt; reattach: +reattachMtm uniform) ==
    runMCMC {traitCTMCTerm} **0.00e+0** on DNA-4/protein-6/8 (final exch/freq/rate/indicators + BL + MSA + per-move
    logHR bit-identical, non-vacuous: all 4 ops fire + params moved ~2 nats, reattach accepts) + native-cli-parity
    N9-trait (binary `-m lg --trait-ctmc us,uk,china --trait-data <tsv> --trait-bssvs` byte-for-byte via the
    `leaf_trait = (node,state-index)` reference wire, 29/29 suite).  DEFERRED-BY-NAME: `--trait-kind` (MASCO
    annotation-kind collision — MASCO isn't native yet); trait × a 2nd sampled prior family / `--bl-prior-rate` /
    Mode-2 (the #101 `trait_prior`-into-`engine_prior` fold — the §A5 header's standing deferral).
    **★ N7 SEVENTEENTH SLICE — Mode-2 (dated time-tree) config-struct (sub-inc 1 of 2) SHIPPED (2026-10-17):** the
    engine-side native config-struct for the dated time-tree (node ages + per-edge clock rates + explicit root;
    branch lengths DERIVED B_n=ρ_n·(t_p−t_n)).  `NativeRunConfig` gains `#[serde(default)] mode2_json: String`
    (Approach X — the engine's existing `parse_mode2_json(&str) -> Option<Mode2State>` seam; the big flat Mode2Wire
    carries the TreePriorKind + per-prior params + clock config + ALL dated-move weights; `""` ⇒ None ⇒ Mode-1
    byte-identical).  `run_mcmc_native` parses it into the `mode2` arg of `EngineState::new` (replacing the hardcoded
    `None`); the two shims + the main.rs literal pass `String::new()`.  NO Mode-2 sampleInitial draw (the state is
    warm-start-derived / passed-in; `EngineState::new`'s `derive_branch_lengths_into` re-derives lengths deterministically,
    no rng).  Gated: engine-logsub §N7-Mode2 (the §29-foundation config — dated coalescent × strict clock,
    nodeHeightSlide+timesScaling+upDown+neGibbs, state SEEDED both sides) == runMCMC **0.00e+0** (final node ages +
    clock rates + Ne + derived BL + per-move logHR bit-identical).
    **★ Sub-inc 2 (native binary) SHIPPED (2026-10-17) — the warm-start DERIVATION is bit-identical.** Ported
    steps A–G (`engine::derive_mode2_wire` + `derive_mode2_wire_from_data(&HistoryData)`): root = lowest-id degree-2
    node else lowest-id degree≥3 → tip ages from dates (dateOrigin=max, age=origin−date, 0 contemporaneous) →
    postorder node ages t_n=max_c(t_c+B(n,c)) via canonical Children → per-branch ρ=B/dur (floor 1e-6), **`logr`
    accumulated in ASCENDING-BranchKey order** → M=mean(logr) / σ=max(0.25,√popVar) (or --clock-mean/--clock-sd) →
    strict ⇒ all rates=exp(M) → Ne=max(1e-3,S/max(1,N-1)) via `coalescent_intervals` (or --coalescent-ne); emits
    the Coalescent-kind Mode2Wire with the CLI-DEFAULT weights (constantCoalescentFixedNe ⇒ sample_ne=false
    w_ne_gibbs=0; timeTreeMoves ⇒ w_node_height=w_times_scaling=w_root_height=1; timeTreeRateMoves ⇒ w_up_down=1,
    UCLN ⇒ w_clock_rate_slide/swap=1; scale_bound=--scale-bound dflt 0.1 → time_log_scale_bound AND
    ud_log_scale_bound).  Uses `.dln()`/`.dexp()` (= TS `Util.log`/`Util.exp`).  main.rs `--time-tree`/`--strict-clock`/
    `--coalescent-ne`/`--clock-mean`/`--clock-sd` + Mode-1-move forcing (`eff_tree_scale`=`eff_branch_slide`=
    `eff_prune_graft`=`eff_reattach_mtm`=0 under time_tree; align STAYS) + `--strict-clock` requires `--time-tree`.
    wasm `engine_derive_mode2_wire(history,dates,strict,cm,cs,ne,sb)` (NaN⇒None, dates=`[[node,date]]` or "")
    shares the one derivation.  ★ The `logr`-sum ledger-reproducibility fix landed in TS too: canonicalized
    run-analysis's root pick (`nodes.filter(deg2).sort[0]`) + the `logr` loop (`for(bk of [...tree].sort())`) to
    ascending BranchKey (the #12/#109 class — Set-insertion order is build-history-dependent + a native-divergence
    point); BYTE-NEUTRAL (fast suite green, no golden re-baseline).  Double-gate: engine-logsub **§N7-Mode2-derive**
    (engine_derive_mode2_wire == the TS derivation — root/node-ages/clock-rates/Ne/M/σ all **0.00e+0**, strict+UCLN) +
    native-cli-parity **N9-mode2** (binary `--time-tree [--strict-clock]` byte-for-byte vs via-wasm, strict+UCLN).
    --dates tip-dating INGEST (decimal-year) is deferred-by-name (parse-layer; the derivation already accepts
    `leaf_dates`, just unwired in the binary).  **NEXT:** the 11 Mode-2 tree-prior increments (Yule → … → the
    structured BDMM/MASCO/SEIR), then N4/N5/N6.
    **★ N7 EIGHTEENTH SLICE — Yule tree prior (`--yule`), the FIRST tree-prior SELECTOR + the Mode-2 tree-prior
    sampleInitial-DRAW pattern SHIPPED (2026-10-17).** `--yule` (implies `--time-tree`) switches the derived
    Mode2Wire's `tree_prior_kind` to Yule via `engine::tree_prior_overlay("yule", λ_prior, root_prior, weight)`
    (ONE helper merged over the common wire by `derive_mode2_wire`; the wasm `engine_derive_mode2_wire` gained
    the `tree_prior`+params args so the N9 reference wire is byte-identical).  Unlike the fixed-Ne coalescent
    DEFAULT (no sampleInitial draw), the Yule λ is DRAWN (`λ ~ Exp(λ_prior)`, `yuleTerm.sampleInitial`) at run
    start — run-analysis seeds only the tree.* warm-start slots, not `yule.lambda` — so this slice establishes
    the Mode-2 tree-prior DRAW: `EngineState::sample_initial_yule_lambda` (the `yule.ts:178-182` while-u<=0 ·
    `-ln(u)/rate` form, `.dln()`), fired in `run_mcmc_native` AFTER `sample_initial_gamma_alpha`/`sample_initial_pinv`
    (CLI registration gamma(595)/invariable(600) BEFORE the tree prior(1334)).  It's a PRIOR-only param
    (`tree_prior_log_density`'s Yule arm, recomputed fresh each step by `mode2_log_prior_onto`) ⇒ NO cur_ll
    recompute (unlike the +Γ/+I folded draws).  main.rs `--yule`/`--yule-lambda-prior`/`--yule-root-prior`/
    `--weight-yule-lambda` (all defaults 1) + the Mode-1-move forcing (via the rebound `time_tree`).  Double-gate:
    engine-logsub **§N7-Mode2-Yule** (engine_run_mcmc_native with λ DRAWN both sides == runMCMC {yuleTerm}, 4/6/8
    × DNA/protein, strict clock — **maxHRΔ=0.00e+0**, final ages/rates/**λ**/BL bit-identical, λ genuinely drawn
    ≠ the placeholder) + native-cli-parity **N9-yule** (binary `--yule [--strict-clock]` byte-for-byte vs
    via-wasm, UCLN + strict).  The tree_prior_overlay + the sampleInitial-draw phase are the REUSABLE template
    for the remaining 10 tree priors (each adds its overlay arm + — if its term draws — a `sample_initial_*`).
    **★ N7 NINETEENTH SLICE — crBD constant-rate birth-death (`--birth-death`) SHIPPED (2026-10-17); + the
    overlay-param REFACTOR.** The second tree-prior selector + the first TWO-draw tree prior.  Refactored
    `tree_prior_overlay(kind, &TreePriorCliParams)` (a flat all-`#[serde(default)]` params struct) + the wasm
    `engine_derive_mode2_wire(…, tree_prior, tree_prior_params_json)` — a FIXED wasm signature as the family grows
    (vs the growing per-prior scalar args the Yule slice used).  crBD overlay: tree_prior_kind="birth_death" +
    sample_bd + d/ε placeholders + bd_diversification_prior_rate/bd_rho/bd_condition_on_survival/bd_root_age_prior_
    rate/bd_slide_sigma/weights (conditionOnSurvival=true / σ=0.3 / initial d=1 / ε=0.5 are the birthDeathTerm
    DEFAULTS, matching the registry build which passes only priors+weights).  `sample_initial_bd` reproduces
    birthDeathTerm.sampleInitial's TWO draws in order — d FIRST (`-ln(u)/dRate` ~ Exp(dRate)) then ε (`Uniform(0,1)`
    open-interval reject) — fired after gamma/invariable in run_mcmc_native (the tree-prior slot); both PRIOR-only
    ⇒ no cur_ll recompute.  main.rs `--birth-death`/`--bd-diversification-prior`/`--bd-sampling-fraction`/
    `--bd-root-prior`/`--weight-bd-diversification`/`--weight-bd-turnover`.  Double-gate: engine-logsub
    **§N7-Mode2-crBD** (engine_run_mcmc_native d/ε DRAWN == runMCMC {birthDeathTerm}, N=120 so the slide σ adapts
    at iter 99, 4/6/8 × DNA/protein strict — **maxHRΔ=0.00e+0**, final ages/rates/**d/ε**/BL bit-identical,
    99-101/120 accepts) + native-cli-parity **N9-crbd** (binary `--birth-death [--strict-clock]` byte-for-byte,
    UCLN + strict).  The refactor re-verified: §N7-Mode2-derive + N9-mode2 + N9-yule all still 0.00e+0 /
    byte-for-byte under the new `(tree_prior, params_json)` signature.
    **★ N7 TWENTIETH SLICE — exponential-growth coalescent (`--growth-coalescent-exp`) SHIPPED (2026-10-17); the
    first Box-Muller-draw tree prior.** Third selector.  Overlay arm "growth_exp" (sample_growth + Ne0/g
    placeholders + growth_ne_hyper_rate/growth_rate_sd/growth_slide_sigma/weights).  `sample_initial_growth_exp`
    reproduces growthCoalescentExpTerm.sampleInitial's TWO draws: Ne0 FIRST (`1/(-ln(u)/neHyperRate)` with the
    while-u<=0 reject ⇒ 1/Ne0 ~ Exp) THEN g (`σ_g·stdNormal`).  ★ KEY: TS `stdNormal` CLAMPS u1 to 1e-300 (NOT a
    while-loop) ⇒ it is byte-identical to the engine's `sample_normal` (the indel/clamp Box-Muller), NOT
    `standard_normal` (the reattach-pendant while-loop version) — the g-draw uses `sample_normal`, the Ne0-draw
    uses the while-reject, exactly as TS.  Both PRIOR-only ⇒ no cur_ll recompute.  main.rs `--growth-coalescent-exp`/
    `--growth-exp-ne-prior`/`--growth-exp-rate-sd`/`--weight-growth-exp-ne`/`--weight-growth-exp-rate` (initial Ne0=1/
    g=0/σ=0.3 are the term DEFAULTS, matching the registry build).  Double-gate: engine-logsub
    **§N7-Mode2-growth-exp** (Ne0/g DRAWN == runMCMC {growthCoalescentExpTerm}, N=120, 4/6/8 × DNA/protein strict —
    **maxHRΔ=0.00e+0**, final ages/rates/**Ne0/g**/BL bit-identical, 82-95/120 accepts, g drawn incl. negatives) +
    native-cli-parity **N9-growth-exp** (binary `--growth-coalescent-exp [--strict-clock]` byte-for-byte, UCLN + strict).
    **★ N7 TWENTY-FIRST SLICE — logistic-growth coalescent (`--growth-coalescent-logistic`) SHIPPED (2026-10-17).**
    Fourth selector; the growth-exp sibling (shares the growth_* wire + the shared signed-g slide; adds N0, K).
    Overlay arm "growth_logistic".  `sample_initial_growth_logistic` draws THREE in order: N0 (`1/(-ln(u)/n0HyperRate)`,
    while-reject) → K (`1/(-ln(v)/kHyperRate)`, while-reject) → g (`σ_g·sample_normal`).  ★ `run_mcmc_native`'s
    `draw_growth` guard now DISPATCHES on `tree_prior_kind` (GrowthExp → Ne0,g / GrowthLogistic → N0,K,g — both set
    sample_growth but draw different param sets).  main.rs `--growth-coalescent-logistic`/`--growth-logistic-{n0,k}-prior`/
    `--growth-logistic-rate-sd`/`--weight-growth-logistic-{n0,k,rate}` (initial N0=1/K=2/g=0/σ=0.3 term defaults;
    growth_rate_sd/weight are SHARED by the two growth arms — set from the active one's flags).  Double-gate:
    engine-logsub **§N7-Mode2-growth-logistic** (N0/K/g DRAWN == runMCMC {growthCoalescentLogisticTerm}, N=120,
    4/6/8 × DNA/protein strict — **maxHRΔ=0.00e+0**, final ages/rates/**N0/K/g**/BL bit-identical, 84-90/120 accepts) +
    native-cli-parity **N9-growth-logistic** (byte-for-byte, UCLN + strict).  growth-exp re-verified green under the
    new dispatch.  [batched full engine-logsub backstop covers growth-exp + growth-logistic together.]
    **★ N7 TWENTY-SECOND SLICE — `--dates` tip-date ingest SHIPPED (2026-10-17); engine-neutral, unblocks the
    serial priors.** The native binary now reads a `--dates <tsv>` per-leaf sampling-date map → the serial/
    heterochronous coalescent (+ the FBD / BDSKY / BDSIR / EpiInf serial priors next).  PURE main.rs wiring (the
    `decimal_year` Rust module + `derive_mode2_wire`'s `leaf_dates` step B were already shipped): parse the TSV
    like TS `loadLeafAnnotationsTSV` (skip empty/`#`-comment lines, strip `\r`, exactly 2 tab-cols, name→node via
    `parsed.node_names`) + the SAME decimal-year coercion `decimal_year::parse_sampling_date` (bare decimal OR
    `YYYY[-MM[-DD]]` calendar, dateOrigin=max → age=origin−date).  NO engine.rs change ⇒ no full backstop needed.
    Gate: native-cli-parity **N9-dates** (binary `--dates` [mixed decimal + calendar forms] byte-for-byte vs
    via-wasm `engine_derive_mode2_wire(dates_json)` where the reference parses the SAME strings via TS
    `parseSamplingDate` → proving the Rust `decimal_year` port == TS + the node map is faithful; UCLN + strict).
    **★ N7 TWENTY-THIRD SLICE — FBD fossilised birth-death (`--fbd`, serial, r=1) SHIPPED (2026-10-17); first
    serial-sampling prior.** Fifth tree-prior selector + the first to use `--dates` serial tips.  Overlay arm
    "fbd": REUSES the crBD d/ε wire slots (`sample_bd:false` ⇒ the crBD TERM is off, but its d/ε SLIDES move
    bd_diversification/bd_turnover under the FBD density) + the fbd fields (ψ = fbd_serial_rate, sample_fbd,
    fbd_serial_rate_prior_rate, fbd_condition_on_sampling=true, w_fbd_serial_rate_slide, fbd_removal_prob=1 default,
    w_fbd_sa_toggle=0).  `sample_initial_fbd` draws THREE in order: d (Exp, while-reject) → ε (Uniform(0,1) open) →
    ψ (Exp, while-reject); gated on `sample_fbd` (NOT sample_bd).  main.rs `--fbd` + `--fbd-diversification-prior`/
    `--fbd-serial-rate-prior`/`--fbd-sampling-fraction`/`--fbd-root-prior`/`--fbd-removal-prob`/`--weight-fbd-{diversification,
    turnover,serial-rate,sa}` (initial d=1/ε=0.5/ψ=0.5/σ=0.3/conditionOnSampling=true are fbdTerm defaults).  Double-gate:
    engine-logsub **§N7-Mode2-FBD** (d/ε/ψ DRAWN == runMCMC {fbdTerm}, N=120, SERIAL tips, 4/6/8 × DNA/protein strict
    — **maxHRΔ=0.00e+0**, final ages/rates/**d/ε/ψ**/BL bit-identical, 86-91/120 accepts) + native-cli-parity
    **N9-fbd** (binary `--fbd --dates <tsv>` [real serial tips] byte-for-byte, UCLN + strict).  DEFERRED-BY-NAME:
    the r<1 sampled-ancestor RJ-toggle native gate (`--fbd-removal-prob <1` + `--weight-fbd-sa`; the engine has
    Inc-18, the SA-node-set warm-start + toggle binary gate is a distinct follow-up).
    **★ N7 TWENTY-FOURTH SLICE — BDSKY birth-death skyline (`--bdsky`) SHIPPED (2026-10-17); first VECTOR-param +
    first R_e(t) estimator.** Sixth tree-prior selector.  Overlay arm "bdsky": L = #intervals (explicit
    change-times ⇒ len+1; else `--bdsky-intervals`); `bdsky_re` carries L placeholders so the engine reads
    L=bdsky_re.len().  `sample_initial_bdsky` reproduces bdskyTerm.sampleInitial: per-interval R_e FIRST (L LogNormal
    via `sample_normal`) → δ (Exp, while-reject) → s (Uniform(0,1) open).  All PRIOR-only.  main.rs `--bdsky`/
    `--bdsky-intervals`/`--bdsky-change-times`(comma-list→Vec<f64>)/`--bdsky-rho`(0 serial default)/`--bdsky-re-sd`/
    `--bdsky-delta-prior`/`--bdsky-root-prior`/`--weight-bdsky-{re,delta,sampling-proportion}` (re_log_mean=0 /
    initial Re=1/δ=1/s=0.5/σ=0.3/conditionOnSampling=true are bdskyTerm defaults).  Double-gate: engine-logsub
    **§N7-Mode2-BDSKY** (R_e[]/δ/s DRAWN == runMCMC {bdskyTerm}, L=3, ρ=0.5 serial+extant, N=120, 4/6/8 × DNA/protein
    strict — **maxHRΔ=0.00e+0**, final ages/rates/**Re[0..L]/δ/s**/BL bit-identical, R_e moved off the placeholder
    ⇒ non-vacuous) + native-cli-parity **N9-bdsky** (binary `--bdsky --bdsky-intervals 3 --bdsky-rho 0.5 --dates`
    byte-for-byte, UCLN + strict).  `final_tree_prior_params`[Bdsky]=[Re[0..L],δ,s].
    **★ N7 TWENTY-FIFTH SLICE — BDSIR birth-death SIR (`--bdsir`) SHIPPED (2026-10-17); first RK4-ODE tree prior.**
    Seventh tree-prior selector.  R_e(t) is PINNED by a deterministic SIR RK4 solve (the solve is already in the
    engine) ⇒ the free scalars are R_0, δ, s (N fixed by default).  Overlay arm "bdsir" (scalar R_0/δ/s/N +
    bdsir_substeps=−1 ⇒ None ⇒ 20·L + SIR-prior params).  `sample_initial_bdsir` draws R_0 (LogNormal via
    `sample_normal`) → δ (Exp, while-reject) → s (Uniform(0,1) open) → [N (LogNormal) only if sample_bdsir_n].
    main.rs `--bdsir`/`--bdsir-intervals`/`--bdsir-population`/`--bdsir-sample-n`/`--bdsir-r0-{mean,sd}`/
    `--bdsir-delta-prior`/`--bdsir-rho`/`--bdsir-root-prior`/`--weight-bdsir-{r0,delta,sampling-proportion,n}`
    (nLogMean=ln(N) via DetMath = TS Util.log; initial R_0=2/δ=1/s=0.5/σ=0.3/conditionOnSampling=true are bdsirTerm
    defaults).  Double-gate: engine-logsub **§N7-Mode2-BDSIR** (R_0/δ/s DRAWN == runMCMC {bdsirTerm}, L=5, ρ=0.5,
    N=120, serial tips, 4/6/8 × DNA/protein strict — **maxHRΔ=0.00e+0**, final ages/rates/**R_0/δ/s**/BL
    bit-identical) + native-cli-parity **N9-bdsir** (binary `--bdsir --bdsir-intervals 5 --bdsir-rho 0.5 --dates`
    byte-for-byte, UCLN + strict).  DEFERRED-BY-NAME: the `--bdsir-sample-n` native gate (the sampleN N-draw path;
    the shipped+gated config is the default sampleN=false).
    **★ N7 TWENTY-SIXTH SLICE — PhyDyn SIR-coalescent (`--phydyn`) SHIPPED (2026-10-17); the session's most
    intricate sampleInitial.** Eighth tree-prior selector.  Ne(t) PINNED by the SIR RK4 (Volz); free scalars R_0,
    γ (pure recovery), origin (SAMPLED, above the root) [, N].  Overlay arm "phydyn".  `sample_initial_phydyn` is
    the hard one: R_0 = max(1.5, LogNormal via `sample_normal`) → γ (Exp, while-reject) → v (origin jitter,
    while-reject) → [N0 if sample_phydyn_n], THEN the origin = valid-BY-CONSTRUCTION from the tree — a rootAge /
    frozen-S growth-floor + the Exp(originRate) `v`-jitter, then a DETERMINISTIC geometric bump (no rng, ≤60 tries)
    calling `phydyn_log_density` (via the engine's `coalescent_interval_list` + `phydyn_substeps_for`) until finite
    — a faithful port of the TS seed-validity landmine construction.  main.rs `--phydyn`/`--phydyn-population`/
    `--phydyn-sample-n`/`--phydyn-r0-{mean,sd}`/`--phydyn-gamma-prior`/`--phydyn-origin-prior`/`--phydyn-substeps`(Option,
    −1⇒adaptive)/`--weight-phydyn-{r0,gamma,origin,n}` (nLogMean=ln(N) via DetMath; nLogSd=1).  Double-gate:
    engine-logsub **§N7-Mode2-PhyDyn** (R_0/γ/origin DRAWN == runMCMC {phydynTerm}, N=120, serial tips, 4/6/8 ×
    DNA/protein strict — **maxHRΔ=0.00e+0 first-try, incl. the valid-origin bump**, final ages/rates/**R_0/γ/origin**/BL
    bit-identical, 60-69/120 accepts) + native-cli-parity **N9-phydyn** (binary `--phydyn --dates` byte-for-byte,
    UCLN + strict).
    **★ N7 TWENTY-SEVENTH SLICE — EpiInf exact stochastic-epidemic density (`--epiinf`) SHIPPED (2026-10-17); the
    LAST RK4 tree prior + the tenth tree-prior selector, completing the Mode-2 tree-prior-SELECTOR family.** The
    exact sampled-tree density under a stochastic epidemic (Vaughan et al. 2019), v1 = the analytically-tractable
    linear birth-death-sampling limit (= the serially-sampled BD density, via RK4 integration of the master-eq
    carriers E(τ)/logQ(τ) rather than the FBD closed form).  Scalar R_e/δ/s (reparam R_e=λ/δ, δ=μ+ψ, s=ψ/δ); ρ
    default 0 (ongoing serial epidemic — most-recent tip is a ψ-sample); origin = root age (NOT sampled, so the
    SIMPLEST sampleInitial of the RK4 priors — no origin construction, unlike PhyDyn).  Overlay arm "epiinf"
    (tree_prior_kind="epiinf", R_e/δ/s placeholders, ρ, conditionOnSampling=true, substeps, R_e LogNormal
    hyper-mean/sd, δ Exp rate, root-age Exp rate, slide σ, 3 slide weights).  `sample_initial_epiinf`: R_e
    (`exp(reLogMean + reLogSd·sample_normal)` LogNormal) → δ (`-ln(u)/deltaRate` Exp, while-reject) → s
    (`Uniform(0,1)` open, while-reject) — all PRIOR-only ⇒ NO cur_ll recompute; gated on sample_epiinf; draw-guard
    `draw_epiinf` after `draw_phydyn`.  main.rs `--epiinf`/`--epiinf-rho`/`--epiinf-substeps`(i64, default 100)/
    `--epiinf-re-{mean,sd}`/`--epiinf-delta-prior`/`--epiinf-root-prior`/`--weight-epiinf-{re,delta,sampling-proportion}`
    (slide σ=0.3 hardcoded, term default).  Double-gate: engine-logsub **§N7-Mode2-EpiInf** (R_e/δ/s DRAWN by
    sampleInitial == runMCMC {epiinfTerm}, N=120, serial ρ=0, 4/6/8 × DNA/protein strict — **maxHRΔ=0.00e+0
    first-try**, final ages/rates/**R_e/δ/s**/BL bit-identical, 87-93/120 accepts) + native-cli-parity **N9-epiinf**
    (binary `--epiinf --epiinf-rho 0.5 --dates` byte-for-byte, extant+serial, UCLN + strict).  **The Mode-2
    tree-prior SELECTOR family is now COMPLETE for the native CLI** (all 10 non-structured priors: coalescent
    [default] / yule / crBD / growth-exp / growth-logistic / FBD / BDSKY / BDSIR / PhyDyn / EpiInf).  Still owed:
    the 3 STRUCTURED priors (BDMM / MASCO / SEIR-PhyDyn — need per-leaf deme-TSV ingest + `insertBinaryRoot`),
    then the sampleN variants (BDSIR/PhyDyn --…-sample-n) + the FBD r<1 sampled-ancestor toggle (deferred-by-name).
    **★ N7 TWENTY-EIGHTH SLICE — BDMM + MASCO, the first TWO STRUCTURED tree priors (`--bdmm` / `--masco`)
    SHIPPED (2026-10-17).** Structured priors need a PER-LEAF deme/type vector — a new wrinkle vs. the scalar
    priors.  The channel: the per-leaf `Vec<(Node,i64)>` rides INSIDE the `tree_prior_overlay` (new fields on
    `TreePriorCliParams`), and `derive_mode2_wire`'s field-by-field overlay-merge delivers it to the wire's
    existing `bdmm_leaf_types` / `mascot_leaf_demes` field — so NO new wasm arg was needed (A1, not the
    trait-CTMC's separate-arg seam).  main.rs clones the `--trait-data` loader for `--bdmm-deme-data` /
    `--masco-deme-data` (skip empty/`#`, 2 tab-cols, name→node via `parsed.node_names`, label→index via the
    type/deme ORDERING = explicit `--bdmm-types`/`--masco-demes` else sorted-unique observed — lexicographic,
    matching JS `.sort()` for ASCII).  **BDMM** (multi-type birth-death-migration): `sample_initial_bdmm` DRAWS
    Re (L·K LogNormal) → δ (Exp) → s (Uniform open) → migration (Exp) → origin-freq (Dirichlet via
    `block_gibbs::sample_dirichlet` == `gtr.ts sampleDirichlet`, opt-in); the full `--bdmm-*` flag family
    (intervals/change-times/rho/re-sd/delta-prior/mig-prior/root-prior/skyline-{delta,s,mig}/origin-freq[-alpha]
    + 5 weights).  **MASCO** (structured coalescent): sampleInitial is DETERMINISTIC (ne0/mig0, NO rng) so there
    is NO `sample_initial_masco` — main.rs computes ne0 (L·K, TILED from `--masco-ne` or all 1) + mig0 (nOff,
    `--masco-migration` or all 0.1) and the overlay forwards them pre-tiled; the chain moves via the
    NeSlide/migSlide.  Double-gate: engine-logsub **§N7-Mode2-BDMM** (9 tests — base K=2 / skyline-all+origin-freq
    L=2 α=2 [the Dirichlet + per-interval lengths] / K=3 asymmetric × 4/6/8-taxon × DNA/protein — **maxHRΔ=0.00e+0
    first-try**, 81-99/120 accepts) + **§N7-Mode2-MASCO** (12 tests — K=1 serial / K=2 asym serial / K=2
    contemporaneous / K=2 skyline-L2 — **0.00e+0**) + native-cli-parity **N9-bdmm** / **N9-masco** (binary
    `--bdmm`/`--masco --...-deme-data --dates` byte-for-byte, UCLN + strict; protein-6 K=2 x/y demes).  The
    protein-6/4-taxon fixtures are all BINARY-ROOTED (root has 2 children) so the structured density's degree-2
    root guard passes WITHOUT `insertBinaryRoot` — porting that reroot (for arbitrary non-binary input, which
    `run-analysis.ts:1240` always applies) is a NAMED N5/N6 follow-up; both gates compare no-reroot paths on
    binary input.  Still owed: the 3rd structured prior **SEIR-PhyDyn** (`--seir-phydyn` — its sampleInitial
    has PhyDyn's valid-origin construction, a separate cycle), then the sampleN variants + FBD r<1 toggle.
    **★ N7 TWENTY-NINTH SLICE — SEIR-PhyDyn (`--seir-phydyn`), the THIRD and LAST structured prior — the Mode-2
    tree-prior SELECTOR family is now COMPLETE for the native CLI (all 13 priors) SHIPPED (2026-10-17).** The
    structured-SIR coalescent (per-deme SIR-pinned Ne + backward migration).  `sample_initial_seir` is the hardest
    structured draw — PhyDyn's valid-origin landmine, per-deme: R0 (K LogNormal floored 1.5) → γ (Exp) → N0 (K;
    fixed population unless sampleN) → migration (nOff Exp floored 0.05, drawn BEFORE + USED IN the origin check)
    → v → origin valid-BY-CONSTRUCTION from the tree (γ CAPPED to the tree timescale `min(γ,3/max(rootAge,0.1))`
    — MUTATES the stored γ — + growth-floor + Exp(v) jitter + ≤60-try geometric bump via `seir_phydyn_log_density`
    until finite; reads tree + node_times + seir_leaf_demes at draw time like `sample_initial_phydyn`).  draw_seir
    guard; "seir" overlay arm (seir_n_log_mean=[] ⇒ parse fills per-deme ln(N_i), the #99 fix); the full
    `--seir-phydyn-*` flag family (deme-data/demes/population/sample-n/r0-{mean,sd}/gamma-prior/origin-prior/
    mig-prior/substeps + 5 weights); main.rs resolves the deme vector + per-deme population (exactly K values or
    1000 each).  Double-gate: engine-logsub **§N7-Mode2-SEIR** (12 tests — K=1 / K=2 serial / K=2 contemporaneous
    / K=3 asymmetric, NON-sampleN × 4/6/8-taxon × DNA/protein — **maxHRΔ=0.00e+0 first-try incl. the valid-origin
    construction + γ-clamp**, 50-73/120 accepts, engOrigin finite per fixture) + native-cli-parity **N9-seir**
    (binary `--seir-phydyn --seir-phydyn-deme-data --dates` byte-for-byte, UCLN + strict).  The sampleN variant
    (`--seir-phydyn-sample-n`) is deferred-by-name (like BDSIR/PhyDyn --…-sample-n; §29 engine-validates it).
    **★ THE MODE-2 TREE-PRIOR SELECTOR FAMILY IS NOW COMPLETE for the native CLI** — all 13: coalescent[default]/
    yule/crBD/growth-exp/growth-logistic/FBD/BDSKY/BDSIR/PhyDyn/EpiInf (10 non-structured) + BDMM/MASCO/SEIR (3
    structured).  Next N7: the sampleN variants + FBD r<1 toggle (deferred-by-name), the §A plugin families' WIRE
    config-assembly, then insertBinaryRoot (N5/N6) + N4/N5/N6.
    **★ Remaining N7 = the rest of the opts→WIRE CONFIG-ASSEMBLY (each a `NativeRunConfig` field + main.rs flags +
    a gate, the GTR/GY94 pattern):** the §A substitution-axis plugins (codon-ω / MutSel / RASER / partition / CAT /
    cmixture — codon infra now in place), Mode-2 tree-priors + clocks + dated moves (state transport), the
    MixDom/trait families — then N4 (registries) + N5 (clap over the full options-spec:
    `coerceOption`/negation-booleans/`parseOptions`) + N6 (`validateComposition` + Electric-Monk precondition +
    kappa-range/α-prior guards; the gate that selects/orders terms + emits the exact refusal stderr/exit-1).  The
    config-assembly family maps (flag→wire→init→exclusivity→gate for EVERY family) are in
    `doc/findings/rust-port-native-cli-config-assembly-map-2026-10-15.md` — the authoritative per-increment
    reference.  A §B6/N6 robustness item remains (native binary PANICS on a
    multifurcating input tree — must reject cleanly; needs a TS-behaviour check first [reject vs binarize]; task #28).  (`run_mcmc_minimal*` are the temporary native-CLI
    scaffold — N7's full `buildAnalysisConfig` folds them into one config-struct entry; tracked in the Phase-2 cleanup ledger.)

    **★ SHIPPED 2026-10-19 — 7 slices/families bit-identical native==TS (all committed + pushed, engine 961/961):**
    S30 (envelopes) + S31 (move-tuning) + S35 (BMTR) [20 flags, gate `native-cli-tuning-flags` 14/14] + S41
    (`--weight-pinv`→`--weight-invariable-pinv`) + **S34** (RASER-per-site `--sample-raser-persite`, gate
    `native-cli-raser-persite` 6/6) + **S36 COMPLETE** (Mode-2 `--constraint` + `--calibrate` [5 families] +
    `--date-uncertainty` [uniform/normal], gate `native-cli-constraint` 14/14 — main.rs post-derive serde_json
    merge into the Mode2Wire; `--calibrate` also adds the clade to `monophyly_clades` since the dated candidate
    filter reads only that).  Plus the C2b REGRESSION FIX (`final_log_sub_untempered` panicked on compound owners)
    and the `..Default` FOOTGUN pattern (a new NRC field whose serde default ≠ its type default MUST be set
    explicitly at all 4 `..Default` sites — calibrate_weights.rs, the 2 `run_mcmc_minimal` shims, the
    marginal-likelihood stepping-stone — else derive-Default gives 0/false ⇒ NaN band / dead treeScale; a manual
    serde-delegating `Default` INFINITE-RECURSES via the container `#[serde(default)]`).  **Remaining: S32 (TKF-DP),
    S37 (adapt-weights), S39 (rate4site readout) [CLI-wiring] + S33 (dynfield), S38 (cat-extras),
    S40 (final-target/summed-out) [engine-work] + `--calibrate-correction` (deferred, function-valued HD marginal).**
    **★ N7 REMAINING-SLICE INVENTORY (authoritative as of 2026-10-18; supersedes the stale "Remaining N7" note
    above, which predates slices 4–29).** A flag-diff of `native mcmc --help` (262 long flags) vs the TS
    options-spec `mcmc` command (375) shows **113 TS flags still clap-rejected by native `mcmc`** (probe-confirmed:
    `--band-width`/`--sample-tkfdp`/`--summed-out-msa`/… all "unexpected argument"). After 29 slices the MODEL /
    tree-prior front-door is COMPLETE; the remainder is config knobs + a few engine-unported corners, grouped into
    ~10 more slices (each the established GTR/GY94 pattern: clap flags + a `NativeRunConfig` field + the
    `buildAnalysisConfig` threading + a native-vs-TS byte-identity gate). Recommended order (engine-readiness noted
    — most are CLI-WIRING-ONLY since the engine is already bit-identical-gated):
    - **S30 envelopes + forward-memory** (engine §X1–X3 ✓, #92–94): `--band-width`, `--local-envelope`,
      `--minimal-realign-envelope`, `--no-realign-only-when-necessary`, `--forward-memory-budget`.
    - **S31 move-tuning scalars** (engine ✓, defaults exist): `--max-branch-length`, `--max-internal-seq-len-ratio`,
      `--max-seq-length`, `--scale-bound`, `--pendant-sigma`, `--pendant-tries`, `--slice-steps`, `--slice-width`,
      `--slide-decay`, `--slide-reach`.
    - **S32 TKF-DP cap-2** (engine ✓, #105): `--sample-tkfdp` + `--tkfdp-*` + `--sample-tkfdp-alphaz` +
      `--weight-tkfdp-{potts,reassign,topology,alphaz}`.
    - **S33 dynfield** (engine ✓, `dynfield.rs`): `--sample-dynfield` + the 14 `--dynfield-*` + the 9
      `--weight-dynfield-*` (the biggest single family, 26 flags).
    - **S34 RASER-per-site** (engine ✓, #110): `--sample-raser-persite` + `--raser-persite-{conc,grid,nu-grid}` +
      `--weight-raser-persite-{reassign,weights}`.
    - **S35 BMTR** (engine ✓, #113, MT 116): `--weight-batch-reattach` + `--bmtr-{candidates,external,reach,no-realign,defer-pendant}`.
    - **S36 Mode-2 calibration / constraint / tip-date-uncertainty** (engine ✓, #57–59/#66/#100): `--calibrate`,
      `--calibrate-correction`, `--constraint`, `--date-uncertainty`, `--tip-date-window`, `--weight-tip-date`,
      `--weight-timevalid-slide`, `--weight-timevalid-slide-mtm`, `--leaf-annotations`, `--trait-kind`.
    - **S37 adapt-weights** (engine §X4a ✓; §X4b/c PARTIAL — ENGINE WORK first): `--adapt-weights`,
      `--adapt-weights-gain`, `--adapt-weights-interval`, `--adapt-objective`.
    - **S38 CAT extras + branch-site-ω moving** (engine ✓, #108/#109): `--weight-cat-topology`,
      `--weight-cat-profile-informed`, `--branch-site-omega-moving`.
    - **S39 rate4site readout** (engine ✓, #103; a report path, DB-neutral): `--rate4site`, `--rate4site-alpha`,
      `--rate4site-classes`.
    - **S40 targets + summed-out** (`--weights`, `--final-target` = CLI wiring; **`--summed-out-msa` /
      `--summed-out-model` NEED an ENGINE port** — `withAncestralSeqs`/`ancestral_target`, `grep files=0`).
    - **S41 flag-name parity + output/diagnostics** (cheap): rename native `--weight-pinv` → the TS
      `--weight-invariable-pinv`; accept (as output-only, no chain effect) `--quiet`/`--verbose`/
      `--diagnostics-json`/`--trace-dashboard`/`--manifest`/`--tabulate-time-grid`/`--auto-burn-in`/`--max-seconds`/
      `--strict-input`/`--align-aux`/`--beast-mode`(electric-monk alias)/`--indel-model`/`--indel-kappa-max`.
    - **DEFERRED-BY-NAME (multi-chain / parallel / tiers — not single-chain Phase-1 bit-identity):** `--families`,
      `--family-workers`, `--chains`, `--samples`, `--rung-concurrency` (C2 worker-pool), `--adapt-ladder`,
      `--ladder-coup`, `--s-coup`, `--asdsf`, `--shared-topology-*`, `--shared-tree`, `--gpu`,
      `--nn-log-trajectories`, `--ledger-tier`, `--allow-ts-fallback`.
    Of the ~89 in-scope flags, **only S37 (adapt-weights X4b/c) and S40 (summed-out-msa) need engine work**; the
    rest is CLI wiring against an already-bit-identical engine. This is the true magnitude of #122 N7's tail —
    larger than a quick sweep, same KIND of per-family increment as slices 1–29.
- **Phase 2 — treeless input + resume:** N10 warm-start orchestration (**L**) → I3 checkpoint/resume → I2 replica
  → I7 analytics (model-finder early; MEA/MCC/simulator later) → §B corners (incl. the B5 non-reversible-Q fix).
  **★ B1 (tree-less BioNJ) + I3a base-TKF92 resume + I3b sampled-param resume = SHIPPED byte-identical
  (2026-10-18).** The native `mcmc --checkpoint/--resume` round-trip is byte-for-byte for base TKF92 (I3a) and
  13 sampled-param families (I3b): indel, +Γ/+I, GTR, GY94, CAT, RASER, MutSel, site-ω, branch-ω, branch-site-ω,
  mutsel-sites, MixDom, Mode-2 (`--time-tree`, SIMPLE tree priors). Pattern: the mutable + adaptation run-state is
  resident in `EngineState`; each family serializes its drifted subset into the `Snapshot` + restores it + rescores
  (folded owners → `recompute_cur_ll_folded`; per-column/CAT owners → `recompute_cur_ll_owner`/`SubFactor::Cat`;
  MixDom → `mixdom_forward_logz_ordered`; Mode-2 → a BESPOKE `Mode2ResumeState` of the finite DRIFTED state —
  ages/rates/root/SA-set/simple-prior-params — because `Mode2State`'s Inf-default config fields can't serde_json
  round-trip). Gates `native-cli-resume-{indel,mixture,gtr,gy94,cat,scalar,percolumn,mixdom,mode2}` (33 tests) +
  the I3a base `native-cli-resume` + native-cli-parity 67/67 + engine-logsub-parity 929/929. **REMAINING RESUME:**
  structured Mode-2 (--bdmm/--masco/--seir-phydyn, refused in v1) + --partition/C-mixture; site_nu/raser-persite not
  native-reachable; periodic --snapshot-interval (still end-only); TS-exact manifestDigest sha256.
  **★ C2 replica exchange (MC³) SHIPPED byte-identical (2026-10-18).** C2a = the engine two-axis tempering
  (T_sub result-level + T_indel per-transition; carriers MixtureCfg/IndelFactor::Rates + the pure-indel
  primitives; TS temper ops asymmetric — emission/root DIVIDE, joint/logSub MULT-by-recip; the reattach WEIGHT
  logLHPrime + useFastLogSub gate needed it; score_edge stays untempered) — gate engine-logsub-parity C2a
  (8 align+topology moves at T≠1 vs runMCMC{temperatures}) **0.00e+0**, backstop 961/961. C2b = the native
  `mcmc --replica` serial MC³ swap loop (`run_replica_native`: K rungs on the geometric ladder, per-block fresh
  `run_mcmc_native` with the positional seed + the rung temps, swap via MT(seed+0x99999) on the two-axis
  untempered criterion, cold rung = output) — gate native-cli-replica **5/5** cold-rung byte-identical to the TS
  CLI (`--rung-concurrency 1` serial path). Base-TKF92 v1. **NEXT: the origin/main merge (§E, #64, Ian-gated);
  deferred C2 extensions (adaptive ladder / worker-pool / targetESS / coupling / Mode-2 / sampled-param rungs).**

---

**Created 2026-09-29.** The concrete inventory of what remains to satisfy the Phase-1 **exit criterion**
(`rust-port.md` §"Governing phase plan", lines 28–35): *every existing TypeScript test passes in Rust,
bit-identical* — the WHOLE TS surface, not just the core kernel.

**★ Governing rule (Ian, 2026-09-29):** *finish porting ALL of TypeScript to Rust — INCLUDING the native
binary — before ANY performance optimization.* The phase LABEL is immaterial; the ORDER is firm: complete
port first, optimize second. So everything below — the plugin surface, the full runner CONTROL logic
(not just per-move parity), replica/multi-family, checkpoint/resume, warm-start, I/O, the CLI, and a
working native `evolmoves` binary — is in scope BEFORE the Phase-2 perf/native-style re-baseline. This
resolves the runner-phase ambiguity in §D toward **Reading B (full control-logic port)** and pulls the
native binary out of "P3, don't start" into the pre-perf port. Each new port carries a fresh **Rust==TS
parity gate** (the
existing `_stat_db_*` are TS-*correctness* gates, not Rust-*parity* gates) and is adversarial-review-gated
over 4/6/8-taxon × DNA/protein. Reconciled from `rust-port.md` §5/§15, `rust-port-mode2.md`, and a
`rust/src` audit (workflow `wf_107df702-27d`).

## What the engine covers TODAY (done — do not re-list as owed)

`rust/src/engine.rs` reproduces bit-identically (0.00e+0):
- Core kernel + **all Mode-1 align/topology moves** (alignBranch/Node/Subtree, pruneGraft/SPR, reattachMtm,
  nni/nniAlign) + length-cap + likelihood-attach (D3).
- **Substitution PARAMS:** indel λ/μ/r, GTR freq+exch block-Gibbs (incl. GTR×+I/+Γ pooled Holmes-Rubin
  E-step), +I/+Γ rate mixtures, GY94-M0 codon ω/κ; IUPAC/gaps-as-missing leaf observations (CSR ObsTable).
- **The ENTIRE Mode-2 dated time-tree program** (Inc 2–19): 12 of 13 tree priors (all except SEIR-PhyDyn) +
  strict/UCLN clocks + calibration/Heled-Drummond + tip-dating + dated topology moves (MT 54/55/56) +
  FBD-SA + MASCO. Mode-2 `--replica` (serial task #37 + parallel task #69) — a TS worker-pool follow-up
  driven by the per-move engine, NOT engine-internal runner logic.

Engine SubModel seam today = `{mix, moves}` + `GtrModel` + `Gy94Model` only. `grep run_move` confirms **zero**
cat/raser/mutsel/cmixture/mixfrag/mixdom/dynfield/partition/branch-ω dispatch. NB `rust/src/models/mixdom.rs` +
`dynfield.rs` exist but are **pre-P2 standalone WASM perf-kernels** (driven from TS), NOT engine term-ops.

---

## (A) UN-PORTED SURFACE — the bulk (~25 KLOC of run-path numerics + runner + I/O + CLI)

### A0. Engine architectural seams — ENABLERS, build FIRST (every A1–A7 port is cheaper after)
Design: `doc/plans/rust-port-a0-engine-seams.md`.
- **General `SubstitutionFactor` / `indel-factor` dispatch** (M). **Seam 1a SHIPPED (2026-09-29, commit
  `88816a74`, bit-neutral, parity 323/323 @ 0.00e+0):** `engine_likelihood(h, &SubFactor, &IndelFactor, table)`
  dispatches through `SubFactor::Folded{q,pi,mix}` + `IndelFactor::Rates{λ,μ,r}` (the exact pre-seam
  computation, inline-constructed at all 19 call sites). **Remaining (Seam 1b):** the OVERRIDE arms
  (`SubFactor::Override` for CAT/RASER/codon-site-ω/branch-ω/MutSel; `IndelFactor::ConstantZero` for Electric
  Monk, per-branch pair-HMM for MixFrag) + their in-move REACHABILITY — thread `&SubFactor/&IndelFactor` into
  the ~9 move fns (align/pruneGraft/nni/apply_score_accept) constructed once at `run_move` top, so a move's
  TARGET re-score consults the override while its raw q/π keeps driving the proposal
  ([[align-proposal-base-vs-current-sub]]). Land with the first consumer (Electric Monk indel-off, smallest
  numeric surface).
- **`TermOp` trait + registration-ordered `PriorTerm` Vec** (M). Each param term is a bespoke `run_move` arm +
  `EngineState` field today; the selectMove-order + prior-sum float-association invariants are manual.
  **★ Dependency refinement (2026-09-29):** this registry is an INTERNAL architecture, not observable API
  behaviour — a plugin's ops can be ported bit-identically as hardcoded `run_move` arms (the existing
  indel/GTR/GY94 pattern), so the registry refactor is a candidate to DEFER to Phase-2 native-style cleanup
  rather than a hard Phase-1 plugin blocker. The genuine Phase-1 plugin critical path is Seam 1b's override
  arms + the `onHistoryProposed` hook. (Confirm per-plugin as ports proceed; recorded, not silently decided.)
- **`onHistoryProposed` hook** (M, ~5 consumers). Folds a logHR + patches `extra` on accept + `realign
  DecoupledFactors` reconcile density into a move's H-R. Gates CAT-repair, branch-site repair,
  ancestral-target, indel-ordering (designated first consumer), summed-out.

### A1. Cluster / DP-mixture families (heaviest)
- **CAT / PhyloBayes DP site-profile mixture** (+ CAT-GTR, moving-align repair, data-informed profile) — **XL**
  (`ts/cluster/cat*.ts`). CRP/Ewens + Neal-Alg-8 growable-class reassign + profile slide + α slice + born-only
  re-seat (needs `onHistoryProposed`).
- **C-mixture / LG+C / CAT-GTR empirical profile mixture** — **L** (`ts/substmodels/cmixture.ts`). C different
  per-class generators/π — the explicitly-REJECTED "step 10" (see B5).
- **TKF-DP cap>2 dynamic latent field (archetype-DP)** — ❌ **DROPPED FROM THE PORT (Ian, 2026-10-11).** No
  dynfield. (`ts/cluster/column-dynfield.ts` + the ~12 `dynfield-*.ts` + `rust/src/models/dynfield.rs` stay TS/
  standalone-kernel-only; not an engine term-op, not ported.)
- **TKF-DP cap-2 Potts column-clustering** (`--sample-tkfdp`) — ✅ **SHIPPED bit-identical (2026-10-11, #105,
  Inc 1-5 + #106).** `pair_column_log_prob_partial` (union-set partial-presence pair kernel) + `tkfdp_ppmarg`
  (C² pPmarg) + `SubFactor::TkfDp`/`TkfDpResident` + the 3 term-ops (reassign-Gibbs code 109 `draw_categorical_log`
  / pottsSlide 110 σ-adapt / alphaZSlice 111 slice) — all EXACTLY 0.00e+0 vs runMCMC. Gate `engine-logsub-parity`
  §A1-TkfDp-a..e: DNA-4/-6 + a gapped CROSS-presence DNA-4 + a **protein-6 k=20 (400-STATE pair CTMC) C=2
  mixture** (Ian: "cap-2 ... 400x400 ... or mixtures over those" — the real use case), reduction anchors
  (all-singleton ⇒ plain ColumnLogProb; H≡0 ⇒ fCoupExcess=0). ★ #106 was an f64 ASSOCIATION bug in the owner
  prior (`crp+(potts+az)` vs `(crp+potts)+az`) exposed by the alphaZSlice logHR — FIXED to 0.00e+0 (no floor).
  DEFERRED-BY-NAME: `T_coup` replica tempering, `tkfdpTopology`, born-repair/moving-align, the WASM
  same-presence-prune sweep path, SBC/flux-DB. **REFERENCE for an "if and when" productionization (Ian):
  `~/tkf-dp` + the MBE paper 2 — the real substitution model is a MIXTURE OF METROPOLIS (mutation-selection)
  models over the 400×400 pair CTMC; the shipped kernel is substitution-model-agnostic (per-class Q1/Q2), so a
  Metropolis-model mixture is the same kernel fed MutSel-derived generators — no kernel change.**

### A2. Indel-factor + owned-both-factor plugins (blocked on the A0 indel seam)
- **MixFrag fragment-mixture indel** (`--mixfrag`) — **XL** (`ts/substmodels/mixfrag.ts`). 3F+2 phase-type
  pair-HMM `indel-pairhmm` override + per-gap 2D-forward gap prob (mixture breaks the 2F1).
- **MixDom mixture-of-domains** (`--sample-mixdom`) — **L**, `partial` (kernel-only, `ts/substmodels/mixdom.ts`).
  Owns BOTH factors; per-domain TKF92+sub assembly + ~29 training ops + colorder un-ported.
- **Electric Monk fixed-alignment profile** (`--electric-monk`) — **S** (`ts/substmodels/electric-monk.ts`).
  Constant-0 indel override + gaps-as-missing + move-disable (substitution half already done).

### A3. Codon / selection / heterotachy (reuse `codon.rs` GY94 builder)
- **Codon site-ω FUBAR** (`--sample-site-omega`) — **M**. **Port FIRST in A3** — it is the reusable
  "mixture-over-grid template" (per-column latent Vec over BuildMSA cols, per-(col,cell) LL cache, finite-mixture
  Gibbs) that RASER-per-site / MutSel-sites / branch-site-ω reuse.
- **RASER covarion/SSRV global-ν + per-site ν** — **M** (`ts/substmodels/raser*.ts`).
- **Branch-ω two-ratio** (`--branch-omega`) — **M**; **branch-SITE ω model A + moving repair** — **L**.
- **MutSel** (`--sample-mutsel`) — **L**; **MutSel-CAT sites** — **L**.

### A4. Partitions + readouts
- **Within-locus partitions** (linked-rate + unlinked-GTR, `--partition`) — ✅ **SHIPPED** (task #78).
- **Rate4Site** (`--rate4site`) — ✅ **SHIPPED bit-identical (2026-10-11, task #103).** `engine_rate4site`
  (per-category BRANCH-LENGTH-scaled single-class Felsenstein → per-site posterior-mean relative rate +
  central-95% band; branch-scaled NOT generator-scaled, matching TS `precomputeFelsensteinParams(baseQ,
  scaleBranchLengths(bl,r_k))` bit-for-bit) + wasm `engine_rate4site` value export. Gate `engine-logsub-parity`
  §A4: CASES 4/6/8×DNA/protein parity (K=1 anchor + K=4 α=1.0/0.5, all 0.00e+0) + an ALIGNED informative
  fixture (3 conserved + 3 variable cols, JC69) proving the MULTI-RESIDUE peel bit-identical (0.00e+0) AND
  recovery (conserved r̄=0.519<1<1.642=variable, α-sensitive). DEFERRED-BY-NAME: IUPAC-wildcard leaves
  (the §27 CSR path is wired through the export but ungated here — canonical fixed-alignment is the TS use)
  + the sampled-α-per-trace-sample integration (same `engine_rate4site` with the sampled α — an I7/trace-
  averaging concern).
- **tabulated-likelihood + geometric-gap (GGI) target** — **S/M**.

### A5. Phylogeography / the last Mode-2 prior
- **Lemey discrete-trait CTMC + BSSVS** — ✅ **SHIPPED bit-identical (2026-10-11, task #100).** CORRECTION: the
  trait CTMC is REVERSIBLE (Λ=δ·S·π, unit-rate-normalised) ⇒ `ReversibleExp`/the probspace peel apply (no Padé
  needed; the "non-reversible" note here was WRONG). Shipped as a THIRD additive likelihood factor
  (`trait_json` wasm arg → `TraitModel`; `engine_likelihood = sub+indel+trait`) + 4 term-ops (exch/freq
  Dirichlet κ-adapt 104/105, rate log-slide σ-adapt 106, BSSVS flip 107). Gates `engine-logsub-parity`
  §A5 (treeScale+branchSlide+4 moves = exactly 0.00e+0) + §A5b (+reattachMtm: topology/MSA/BL/params exactly 0,
  logHR <1e-9 reattach-chain floor). ★ The reattach/SPR/nni WEIGHT `log_lh_prime` needed the trait factor
  added (3–18 nat divergence, review M3 — the #86 wrong-factor class for an ADDITIVE factor). DEFERRED-BY-NAME
  (tasks #101/#102): `engine_prior` trait-fold (trait × bl-prior/Mode-2/2nd-family); engine-wide Dirichlet
  +∞ op_hr boundary semantics. (Parity-covered on the parallel replica path via the name-keyed annotation
  channel, task #69.) [[rust-port-trait-ctmc]]
- **SEIR-PhyDyn structured-SIR coalescent** — ✅ **SHIPPED bit-identical (2026-09-29, task #98; per-deme
  N-prior fix 2026-10-11, task #99).** `TreePriorKind::Seir` + the structured-SIR coalescent density +
  5 PositiveVectorSlide term-ops (R0/γ/origin/mig/N, codes 99–103). ★ #99: the N~LogNormal prior log-mean
  is PER-DEME (`Vec<f64>`, default `ln(fixedN[i])` — the empty-wire default), not a single scalar (would
  diverge under `sampleN` + non-uniform `populationSize`). Gate §29 (Mode-2 × SEIR) over 4/6/8-taxon ×
  DNA/protein, K=1/2/3 + the K=2 sampleN non-uniform-N variant (pop [800,5000], NSlide active, N=120>99 ⇒
  σ adapts): maxHRΔ=0.00e+0, final R0/γ/origin/mig/N + ages/rates/branch-lengths bit-identical. So ALL 13
  Mode-2 tree priors are now in the engine. Its expm is on the shared Padé (task #69).

### A6. Remaining Mode-1 moves — **L** (`ts/moves/core-moves.ts`, `slice.ts`, `reattach-marginal.ts`)
SPRA/`pruneGraftAlign` (NNIA's `realignOnlyWhenNecessary` unblocks it), sliceBranch, slideNode/Align, BMTR/
batchReattach (N=1 → reattachMtm; + deferred-pendant), tkfdpTopology (tied to A1 cap-2).

### A7. Ancestral sampling + owned-auxiliary targets — the STANDALONE Gibbs term SHIPPED (2026-10-11, #104)
- **Ancestral column sampling (`ancestralSequencesTerm`) — ✅ SHIPPED bit-identical (2026-10-11, task #104).**
  `engine.rs sample_ancestral_sequences` (the Nielsen-2002 draw: LOG-space per-node inside CLV via
  `felsenstein.rs column_log_profile_into` == TS `computeFelsensteinMatrix` bit-for-bit, then the downward
  stochastic traceback — subtree-root ∝ π·inside, pre-order children ∝ branch·inside within the block) +
  a dedicated `draw_cat_log_ancestral` (ancestral.ts's `drawCatLog` convention: raw-max subtract, `u=rng()·Z`,
  subtract `exp(w−mx)` — DISTINCT from `draw_categorical_log` / CAT's normalised `drawCategoricalLog`, a
  boundary pick would diverge) + the `resampleAncestral` Gibbs arm (code 108, always-accept logHR=0 — the
  residues are a by-product, not in the target) + the `ancestral.sequences` resident + `final_ancestral`
  read-out. Config folded into `x5_json` (`w_resample_ancestral`, 0 ⇒ byte-identical). Gate
  `engine-logsub-parity` §A7: an ISOLATED resampleAncestral chain (aligned DNA-4 + protein-6 fixtures with
  internal `'******'` placeholder rows) vs runMCMC `{ancestralSequencesTerm}` — final `ancestral.sequences`
  slot + trajectory maxHRΔ=0.00e+0, all gibbs-accepted, non-vacuous (residues re-sampled off the seed). The
  slot is pre-seeded via resumeExtra (TS skips its rng-drawing `sampleInitial` ⇒ RNG lockstep from iter 0).
- **DEFERRED-BY-NAME:** the `onHistoryProposed` full-redraw for MIXED chains (align/topology/branch-length
  moves that change the history — the engine arm + the RNG-interleave at proposal time); mixture/+Γ/CAT
  ancestral (the augmented (class,residue) draw — the block-index b>0 path, untested at single-class);
  `logAncestralSequencesProb` + the `withAncestralSeqs` summed-out / indel-ordering / substitution-swap aux
  targets (`ts/ancestral-target.ts`; also gates the Phase-4 LiveSnapshot boil); Mode-2 dated ancestral.

---

## (B) CORNER-DEFERRALS within already-ported paths (the §15 ledger)
Deferred-by-name corners inside otherwise-bit-identical paths — mostly non-default-flag or measure-zero.
- **B1 adaptation/config:** `burnIn>0` multi-boundary σ/K/S adaptation (engine hardcodes `BURN_IN=0`); non-default
  `--kappa-range`; lognormal α-prior; hardcoded term-op pool order (a P3 runner concern); Extension-G
  `checkAllTermsValidHistory`.
- **B2 envelope/banding** (off Ian's default — never band a divergent alignment): finite `--band-width`,
  `logAlignNodesProb` K≠∞ membership guard, `proposeEnvCoords`/local-envelope — Rust hardcodes FullEnvelope.
- **B3 move-options:** `candidateScorer`/`terms`/Extension-I `candidateFilter` seam (no production consumer for
  the ported moves); non-default reattachMtm `minimalRealignEnvelope`+flank-erosion (DEFAULT-OFF), `deferPendant`
  (fold into the SPRA port, A6).
- **B4 carried-CLV:** degree-2 invariant-block peel ROOT-CAUSE repair (a PERF item — the engine is already
  correct via TS's exact per-edge fallback; overlaps §18 asymptotics + task #14/#41).
- **B5 substitution-scope explicit REJECTS:** C-different-generator BlockyRateMatrix (CAT-GTR/C-mixture — the
  future "step 10", overlaps A1); non-reversible Q (`ReversibleExp` panics; mascot/trait-CTMC route to TS
  fallback). Reachable via `--sample-cmixture`/CAT-GTR/non-reversible.
- **B6 robustness (task #28):** the throw/panic-vs-silent-reject tail + the `errorCounts`/`strictMoves` error
  channel — named gaps where TS aborts loudly but Rust rejects/panics on malformed/measure-zero input
  (align_subtree bail-vs-throw, post-accept isValidHistory, NaN-logHR throw, traceback errors, NNI count-mismatch).
  All unreachable on valid binary-tree input.
  - **★ Multifurcation RESOLVED — both tiers reject cleanly, byte-matching (verified 2026-10-18; the earlier
    "native PANICS / TS exit-0-mangles" note below is STALE).** On the exact tree from the old note
    (`((A,B,C,D)X,E,F)R;`, a degree-5 internal node X), BOTH the native binary AND the TS CLI now exit 1 with the
    IDENTICAL message `input tree is not binary: node 'X' has degree 5 > 3 (multifurcations are not supported)`
    (native prefixes `evolmoves:`, TS prefixes `Error:` — otherwise byte-equal). The N5/N6 ingest +
    `validateComposition` reject multifurcation AT PARSE TIME on both tiers, so the old native reattachMtm
    `Option::unwrap()` panic is unreachable (never enters a move) and the old TS exit-0 leaf-drop no longer
    happens (TS now rejects at ingest too). No DECISION POINT remains — the faithful target is "both reject
    cleanly," which is already the live behavior. **Locked by `native-cli-multifurcation.test.ts`** (B6,
    2026-10-17 — the fix + gate landed the SAME day this "DECISION POINT" note was first written, so the note
    was stale from the start): native rejects (exit 1, "not binary"/"multifurcation", NO Rust panic), TS rejects
    (exit 1, clean `Error:` line, no Node stack trace), and a valid binary tree still runs on both (no
    regression). Re-verified 2026-10-18 on the exact note tree: both exit 1 with the identical degree-5 message.
    #28 degree>3-input DONE.
    *(Historical, STALE — kept for the audit trail only):* the 2026-10-17 note claimed the native binary PANICS
    (`Option::unwrap()` at `engine.rs:18114`, the reattachMtm K-trial `make_branch_key` lookup) while the TS CLI
    "succeeds" (exit 0) mangling the tree to `(B,(A,F)X,E)R;` (dropping C and D). Neither reproduces now.
  - **★ The "degenerate 5-leaf STAR divergence" is ALSO stale (re-probed 2026-10-18).** The old note said "TS
    rejects it under some seeds; native runs it." Re-probed across seeds {1,42,99}: a PURE 5-star `(A,B,C,D,E);`
    is a degree-5 ROOT ⇒ BOTH tiers reject at parse (B6); every BINARY 5-leaf shape (caterpillar, zero-internal
    near-star) RUNS on both and is **byte-identical** native==TS at n=30. No divergence remains on any 5-leaf
    input. (A star is inherently multifurcating, so there is no "binary star" that could pass the parse check
    and then diverge — the old note predated B6.)
  - **The ONLY #28 remainder — DEFERRED-BY-NAME (measure-zero, unreachable on valid binary-tree input):** the
    `errorCounts`/`strictMoves` internal error-reporting channel (align_subtree bail-vs-throw, post-accept
    isValidHistory, NaN-logHR throw, traceback errors, NNI count-mismatch). These fire only on corrupted/
    measure-zero internal state that a valid binary-tree run never reaches, so they do NOT affect the
    bit-identity of any real run; reproducing TS's per-move-type error tally + `strictMoves` re-throw in the
    native runner is a robustness nicety deferred past Phase-1 bit-identity.
- **B7 Mode-2 test-coverage holes** (no active divergence): BDSIR mid-chain −∞ reject; EpiInf sSlide boundary;
  BDMM mig-slide σ-clamp edges; FBD-SA multi-residue RJ alignment integral + a generative SA SBC.

**Also bit-neutral Phase-1 (fix FIRST — §18 asymptotic regressions):** `felsenstein_probspace` column-membership
linear scan; the CarriedClvScorer lost cross-candidate amortization (= B4); `delete_branch` O(N²); `compose_pairwise`
O(L²); `log_sampled_paths_prob` linear find. Perf-correctness, not new coverage.

---

## (C) INFRA — runner + I/O + CLI (0% Rust unless noted)
⚠️ The Rust engine is parity-validated **in a harness** — `engine_move_chain`/`EngineHandle` are called only from
`engine-logsub-parity.test.ts` + `engine-vs-ts-bench.ts`. Production `runMCMC` never touches an `engine_*` entry.
- **I1 — The RUNNER** (`ts/mcmc-runner.ts`, 5030 lines) — **XL, 0%.** burn-in/thinning/recording, ESS/R-hat +
  `--target-ess`/`--auto` stop, adaptive move-WEIGHT + classWeights, onSample/epoch hooks, thinned-history
  accumulator (feeds consensus/classEss), per-move timing. Cannot run bit-identically until §A lands.
- **I2 — Replica MC³ + multichain + multi-family** (`ts/replica-mcmc.ts`, `multifamily-mcmc.ts`) — **L, 0%** runner logic.
- **I3 — Checkpoint/resume** — **M/L.** §16 request 5: serialize node PAIRS not the Rust BranchKey packing
  (`u64 (min<<32)|max` ≠ TS `min·2²⁶+max`), with a round-trip parity test.
- **I4 — Warm-start** — **partial.** FSA DP kernels ARE ported + wasm-wired (`rust/src/fsa/`, parity
  `fsa_parity.rs`); the orchestration + default `viterbi-sl` assembly + profile-NJ + BioNJ-history + input wiring un-ported.
- **I5 — I/O** (`ts/io/`, ~3663 lines) — **L, 0%.** Newick/FASTA/Stockholm/NEXUS r/w, decimal-year, matrix loaders,
  BEAST log/TreeAnnotator writers, BEAST2 XML importer. **Port EARLY — nothing runs without read/write.**
- **I6 — CLI + native Rust binary** — **XL, 0%. IN the pre-perf port scope** (Ian, 2026-09-29). No `main.rs`
  exists (`Cargo.toml` = cdylib + `gpu_probe`). Add a native binary + clap parser reproducing options-spec
  coercion/defaults/negation-booleans + `validateComposition` + the factor/plugin/tree-prior registries +
  `manifestDigest` (canonical-JSON hash, byte-reproduced for resume-refusal parity). The native path calls
  the engine directly with a Rust config struct (no wasm 34-positional-arg boundary), so §16's
  engine_move_chain→serde-config shape is subsumed here — but touching the WASM boundary's arg-encoding is a
  boundary-reshape (not a port) and can trail the native binary; keep the wasm signature stable meanwhile.
- **I7 — Standalone-analytics subcommands** (11) — **XL, 0%.** MEA consensus + per-column reliabilities (HARD),
  MCC tree, posterior-predictive (needs the forward TKF92 simulator), stepping-stone marginal likelihood,
  model-finder (no runner dep — port early), calibrate-weights, score-msa (trivial), trace-report renderers.
- **I8 — Streaming public API + 3 derived payloads (Phase-4)** — **L, 0%.** `sampler-protocol.ts` as the engine's
  public streaming API: ts-rs codegen (`bindings` feature); new per-sample field emission; the 3 derived payloads
  (ResultsMsg consensus, LiveSnapshot boil, classEss).

---

## (D) How big is Phase 1 REALLY? + the runner-phase ambiguity
The **"nearly closed" framing was wrong.** Bit-identical today is the engine's *numeric spine* (core moves +
subst/indel params + the whole Mode-2 program) — a large, hard body, but a **minority of the exit-criterion
surface by KLOC and feature count.** Remaining: ~13 plugin families (§A1–A5; ~25 KLOC), 3 gating engine seams
(§A0), 5 Mode-1 moves + ancestral/aux targets (§A6–A7), 8 INFRA items headlined by the 5030-line RUNNER + all
I/O + a native binary that does not exist, and 9 corner-deferral classes (§B). Closer to *"the load-bearing core
is proven and the long tail is ahead"* than to *"nearly done."*

### Runner-phase ambiguity — RESOLVED (Ian, 2026-09-29): **Reading B (full control-logic port)**
The question was whether "runners ported" means (A) the Rust ENGINE reproduces a replica/multifamily/
checkpointed chain's per-move trajectory via the stepper + a thin parity harness, runner control-logic
staying TS; or (B) the runner loop/scheduling/swap/ESS-stop/epoch/checkpoint is itself rewritten in Rust.
**Ian: finish porting ALL of TS to Rust — incl. the native binary — before any perf optimization ⇒ Reading
B.** The runner CONTROL logic (I1), replica/multifamily scheduling (I2), checkpoint format (I3), warm-start
orchestration (I4), I/O (I5), the CLI + native binary (I6), and the analytics subcommands (I7) are ALL
in-scope ports before the perf re-baseline. The phase label is immaterial; the order is: **complete port,
then optimize.** (I8 streaming-API is the evolbrew/public-protocol layer — port it with the rest unless we
separately decide the web app trails.)

---

## (E) FINAL GATE — merge `origin/main` before Phase 2 (Ian, 2026-09-29)
Before starting the Phase-2 perf re-baseline (which mutates the ported files and would make a later merge a
much bigger conflict), bring the port branch current with upstream. **This pulls forward what `rust-port.md`
currently files as Phase 3 ("catch up to `main`") — do it at the Phase-1→Phase-2 boundary instead.**
- **State (2026-09-29; re-checked 2026-10-17):** branch `rust-port-p0-kernel-gaps` is **27 commits behind /
  365 ahead** of `origin/main` (merge-base 2026-09-26; the upstream delta is UNCHANGED — origin/main has not
  advanced since 2026-09-29, only the port branch grew 155→365). Upstream: distributed-MC³ design proposals
  (docs), CI timeout bump, the #38–#54 issue sweep + fixes (#39 resume, #40 Electric-Monk rows, #44 WASM-build
  docs, #45 path-collision), PR #61/#62 merges.
- **★ The reconcile is RE-PORT + RE-BASELINE, not a text merge — and several upstream fixes OVERLAP paths
  already ported (2026-10-17):** the 27 commits are a TS CORRECTNESS/hardening sweep. Because the port's
  contract is bit-identical-to-the-TS-reference, every upstream fix that changes a TS code path I have ALREADY
  ported means my Rust currently reproduces the PRE-FIX (buggy) TS — so at the gate each such fix must be
  carried INTO the Rust engine + its parity gates re-baselined (a git merge only resolves the TS files). Known
  overlaps with session-2 ports: **#46** posterior-predictive "simulate from each draw's SAMPLED params" (my pp
  port simulates from the draw's history as serialized — verify it already matches #46's intent or re-align);
  **#48** logGapProb underflow → NaN SPR/SPRA Hastings (a KERNEL fix — shifts goldens + the move-weight chains I
  just wired); **#43** branch-site-ω column-cache crash after a column-changing realign; **#38** `init --newick`
  map input seqs to tree leaves BY NAME; **#41** init preserve ambiguity codes (my init deferred IUPAC — this is
  the TS side of that); **#42** BEAST calendar tip dates + **#52/#54** import refusals (feed the not-yet-ported
  `import`); **#47** score-msa residue-identity check; **#50** IUPAC-ambiguous DNA auto-detect; **#39** resume
  trace continuation (my I3 resume is a base-TKF92 skeleton). Triage each at the gate: re-port into Rust +
  re-baseline, OR confirm the port already reproduces the fixed behavior.
- **Open PRs:** **#64** "Separate engine, GPU and statistical validation fixes from #58" (`fix/issue-54-engine`)
  — the split-out ENGINE half of #58; per the plan this needs closer review + **check with Ian before merging**.
  **#58** "Repair CLI/browser inputs and run lifecycle" (`fix/issue-54-interface-sweep`) — CLI/interface, not the
  move kernel. Assess whether #58 is now the CLI-only remainder after the #64 split.
- **Do:** merge `origin/main` into the port branch (expect doc conflicts in `CLAUDE.md`/`roadmap.md`/`README.md` +
  possibly the Phase-1 TS canonicalizations in `tree.ts`/`mcmc.ts`/`priors.ts` — resolvable as text); then
  triage #64/#58 against the port surface (they touch ingest/CLI/interface + engine-validation, largely not the
  move kernel the port mirrors). Re-run the full parity suite (`engine-logsub-parity`) + the fast suite after.

---

## Suggested closeout order (dependency-first; everything below ships before the perf re-baseline)
1. **§A0 engine seams** (SubstitutionFactor/indel dispatch, TermOp trait, onHistoryProposed) — unlocks everything.
2. **§B robustness tail (#28)** + the bit-neutral **§18 asymptotic-regression fixes** — cheap, on the exit hook.
3. **I5 I/O** (port early — nothing runs without it) + **I4 warm-start orchestration**.
4. **§A3 codon site-ω template** → RASER/branch-site/MutSel; **§A1 CAT** then the DP families; **§A2** indel plugins.
5. **§A6 remaining moves** + **§A7 ancestral/aux** (after onHistoryProposed).
6. **I1/I2 runner + replica control-logic in Rust** (full port — burn-in/thinning/ESS-stop/adaptive-weights/
   swap-scheduling/epoch), **I3 checkpoint/resume**, then **I6 the native `evolmoves` binary** (clap + registries +
   manifestDigest) — the port is not "done" until a native binary runs a chain bit-identically to the TS CLI.
7. **I7 analytics** (model-finder early; MEA/MCC/simulator later) + **A5 trait-CTMC/SEIR** + **B corners** + **I8 streaming API**.
8. **(E) merge `origin/main` + triage PRs #64/#58** — the final gate; only AFTER the full port is Phase-2 perf opened.
