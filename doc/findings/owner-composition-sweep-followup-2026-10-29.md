# Owner-composition sweep — the FOLLOW-UP pass (2026-10-29)

**Sibling of `owner-composition-sweep-2026-10-28.md`, not a replacement.** That document is the record of
the 650-cell sweep and its ten class patterns; this one records what RE-MEASURING its own cells against the
shipped fix turned up, plus the declarations it was missing. Where the two disagree, this one is the
measurement and says so by name.

Every number below was measured on this HEAD with the native binary spawned as
`rust/target/release/evolmoves --reproducible mcmc …` against `npx tsx ts/cli/evolmoves.ts mcmc …`, at
**DEFAULT move weights**, comparing **`--trace` at `--thinning 1` as well as `-o`**, with non-vacuity read
off the TS acceptance report (the native prints nothing on a successful run).

---

## 1. The three defect shapes this pass found

### A. A RESTATED CONSTANT where a sibling DERIVED it (owner-independent, flagship flag)

`commands/mcmc.rs` computed the `--sample-indel` λ-prior rate as
`indel_h = 1.0 / indel_rate_prior_mean.unwrap_or(LAMBDA)` with the **modelless** `LAMBDA = 0.05`, while TS
`run-analysis.ts:665` defaults the prior mean to `params.indel.lambda` — the **model's** λ. With
`-m lg.json` (insrate 0.01, so the resolved μ is 0.011 and κ ≈ 0.909) that is `h = 20` native vs `h = 100`
TS. `h` enters the indel-rates prior as `ln(h) − h·λ`: `ln(h)` cancels in the accept delta, `−h·Δλ` does
not, so the **rateScale axis** (the only axis that scales λ) got its prior delta ~0.24 nat wrong at σ = 0.3
and occasionally flipped an accept.

Three sites needed "the model's (λ, μ, r) else the modelless defaults"; **two derived it from `model_indel`
and the third restated the constant.** They are now one `(init_lambda, init_mu, init_r)` producer.

| measurement | result |
|---|---|
| rateScale axis isolated, seeds 1 / 2 / 3 / 7 / 11 | first divergence at trace line 13 / 14 / 17 / 12 / 9 |
| seed 11, 60 iterations | 53 of 61 trace rows differ |
| the same run with `--indel-rate-prior-mean 0.01` passed to **both** tiers | `-o` SAME, trace SAME 61/61 |
| after the fix, DEFAULT weights, 200 iters, seeds 42 and 11 | `-o` SAME, trace SAME 201/201 |
| after the fix, `--mixfrag --sample-indel` | `-o` SAME, trace SAME (the "mixfrag" finding was this) |
| modelless path (`--alphabet protein`, no `-m`) | byte-UNCHANGED (`model_indel` is None ⇒ λ still 0.05) |

`-o` alone was SAME on several of these runs.

### B. ENGINE ASSERTS WITH NO GRACEFUL CLI MIRROR (Pattern 6, three more instances)

`EngineState::new` asserts one capability bit per line from `OWNER_CAPS`; the CLI mirror
(`owner_caps_refusal`) covered only `check_owner_caps`. The fix is not "mirror one more bit" but **mirror
the whole row**, with a source-text guard (`the_cli_mirror_covers_every_capability_assert`) that scans the
engine's assert loop for every `caps.<bit>` and requires each to be declared in `CAPABILITY_MIRRORS` AND
actually read by the `pub fn` named there.

| composition | was | TS | now |
|---|---|---|---|
| `--mixdom --sample-indel` / `--sample-mixdom --sample-indel` | exit **101** | exit 0, non-vacuous | exit 1, the row's own message |
| IUPAC input (`N`/`R`) × `--sample-raser` / `--sample-raser-persite` | exit **101** | exit 1 | exit 1, named |
| `--sample-cat --local-envelope` | exit **101** | exit 0 | exit 1, named (declared narrowing) |

Two became declarative capability bits: `composes_with_extended_leaf_obs` and `allows_local_envelope`
(+ `local_env_msg`).

### C. A TERM-OP **ORDER** divergence (the highest-severity item, and one cause for two cells)

`EngineState::new` pushed the TKF-DP ops (109 / 110 / 111) into `term_axes` **after** the Mode-2 dated ops
(19-24, 34), the trait ops (104-107) and ancestral (108). TS registers `columnCRPCap2` **20th** — before
`traitCTMC` (25th) and before the Mode-2 terms (26th-29th). The pool order **is** the `selectMove` order,
so with tkfdp co-active with any of those the two tiers drew a different op and diverged immediately.

It had never bitten because almost every pair of substitution owners is **mutually exclusive**, so the
engine's intra-owner push order is normally unobservable.

| measurement | before | after |
|---|---|---|
| `--sample-tkfdp` alone | `-o` SAME, trace SAME 41/41 | unchanged |
| `--sample-tkfdp --time-tree --yule`, both tkfdp ops ZEROED | `-o` SAME, trace SAME | unchanged |
| `--sample-tkfdp --time-tree --yule` | `-o` DIFF byte 33, **39 of 41** trace rows, `tree_height` differs at it=2 | `-o` SAME, trace SAME 41/41 |
| `--sample-tkfdp --trait-ctmc x,y` | `-o` DIFF byte 32 | `-o` SAME, trace SAME 41/41 |

Both tiers exit 0 throughout: these were **silent wrong answers**. Non-vacuous after the fix —
reassignColumns 6/6, pottsSlide 1/2, clockRateSlide 11/13, timesScaling 5/5, nodeHeightSlide 2/3,
clockRateSwap 4/4, yule.lambdaGibbs 5/5; and for the trait cell reassignColumns 4/4, pottsSlide 6/6, trait
freqMove 4/4, rateSlide 4/4, exchMove 3/3.

**The diagnostic that pointed at SELECTION rather than at an accept fold** was that the `tree_height`
column already differed at iteration 2 — a wrong accept fold moves the likelihood, not the structural
columns, and not before the first accept.

---

## 2. Two hand-maintained lists that had drifted BOTH ways

### The owner-forcing predicates never reached the Mode-2 dated movers

`fixed_topology` / `fixed_alignment` were bound ~1300 lines **below** the point where `mode2_json`'s
`w_time_valid_slide{,_mtm}` are written. TS unions `MODE2_NATIVE_TOPOLOGY_MOVES` into **both**
`FIXED_ALIGNMENT_DISABLED_MOVES` and `FIXED_TOPOLOGY_DISABLED_MOVES` (`mcmc-runner.ts:1793/1801`) — it
**zeroes** timeValidSlide/-Mtm for these owners and runs. The native refused the whole run.

Measured at `--time-tree --yule --weight-timevalid-slide 1`, 30 iters: before, `--sample-raser-persite` /
`--branch-omega A,B` / `--partition codon` / `--sample-site-omega` / `--branch-site-omega A,B` all exit 1
while TS exits 0 printing `DISABLED alignment/topology move(s) [… reattachMtm, timeValidSlide]`. After: all
five plus `--sample-cat` are native == TS byte-identical on `-o` AND `--trace`. The **no-owner control** is
parity AND non-vacuous (TS: Time-valid subtree-slide 1/4 accepted, 1 topology change), so the fix did not
simply zero the mover everywhere.

★ **Severity correction:** both `--weight-timevalid-slide` and `-mtm` default to **0**, so this was
unreachable at DEFAULT move weights — always a narrowing, never a wrong answer.

### The 13-term electric-monk owner OR-list

It **omitted** `--sample-raser-persite` (⇒ exit 101 where all twelve siblings exited 1) and **refused**
`--sample-cat` and `--partition`, both of which measure byte-identical. Replaced by
`OwnerCaps::composes_with_gaps_as_missing` + the derived `gaps_as_missing_uncomposed_owner`.

The sweep that decided each row (20 iters, DEFAULT weights, `-o` AND `--trace`):

| owner | gapped | gapless | row |
|---|---|---|---|
| cat | SAME | SAME | `true` |
| partition (both models) | SAME | SAME | `true` |
| raser, raser-persite | PANIC | SAME | `false` — over-broad, declared below |
| cmixture | PANIC | PANIC | `false` (profile-mixture seam) |
| mixdom / mixdom-sampled | both tiers exit 1 | — | indel-owner exclusivity, N/A |
| the codon owners | a SEPARATE `io/mod.rs` guard | — | the multi-char narrowing, N/A |

---

## 3. PLAN CORRECTIONS (things the handover asserted that measurement contradicts)

1. **The `--sample-indel` divergence is NOT "a ULP-level seam in the base indelRateScale accept assembly
   (state.rs ~2788)", and NOT the σ adaptation firing at iteration 99.** It is not in the engine at all —
   the engine's own `--sample-indel` parity gate passes because it builds its own config — and isolating
   the axis puts the first divergence at trace line **9-17**, long before any adaptation. It is CLI config
   construction. It is also owner-**independent**: the reported "mixfrag" and "tkfdp" axis-5 findings were
   both this one defect.

2. **The two tkfdp divergences do NOT have two different root causes.** The handover attributed the Mode-2
   one to the TkfDp arms' accept assembly ("must fold the FULL flat prior in CLI order") and the trait one
   to "the TRAIT `term_axes` push is placed LAST". Both are wrong about the location: the accept folds were
   already correct (both arms already call
   `full_prior_from_param(e_prior + rs.owner_log_prior(h), bl_prior_rate, h, mode2.as_ref())`), and it is
   **tkfdp's** push that sat last, not trait's. One fix.

3. **Item 4's premise is stale.** `MoveCtx` **already** carried `indel_factor`, `trait_ref` and
   `sub_owner`; bdbcea10 already threaded `trait_ref` into both realign folds. The structural gap was
   narrower — those were four separate locals at each call site.

4. **"Make every `engine_likelihood` site read `sub_owner` from the ctx" is not achievable and would be
   wrong.** Unlike the indel and trait arguments (one correct value per move, the resident one), the
   SUBSTITUTION argument has a legitimate per-site variation: a term-op arm scores the **proposed**
   parameter. Of 32 sites, 28 deliberately are not the resident factor — 10 `SubFactor::Folded` literals in
   `state.rs` name a proposed value (`new_sub.mix`, `q_prime`, `pi_new`, `pi_prime`), and 18
   owner-specific literals sit in that owner's own arm scoring the patched owner state. The invariant that
   is both true and load-bearing is the narrower one now pinned: the **resident** spelling must not be
   hand-written (the #86 class).

5. **The `--summed-out-msa --invariable` refusal's stated reason was stale.** It cited a pre-Pattern-5
   mechanism ("the trivial-mixture guard does not fire at construction and p_inv then slides off zero ⇒ a
   silent divergence"). Re-measured with the refusal temporarily lifted and the binary rebuilt, it is
   **PANIC 101 at state.rs:613**, exactly like its `--gamma` sibling, because `mix_structurally_present`
   now keys off the STRUCTURE flags. Same decision, accurate reason.

6. **The `--summed-out-msa --sample-indel` refusal asserted a FALSE fact about the model** — that
   summed-out "overrides [the indel factor] to a constant 0, so there are no base TKF92 indel rates to
   sample". `summed_out_ell` is `seq_ll + summed_out_aux_total(full, q, pi, lambda, mu, r)`: the
   `P(align|seqs)` half IS the TKF92 pair HMM, so λ/μ/r are **live** parameters of the summed-out target and
   TS samples them meaningfully. The real blocker is the #86/#90D wrong-factor class — the engine's
   indel-slide arm scores `new_ll` via `engine_likelihood`, whose value is not `summed_out_ell`.

7. **The `--final-target` refusal's "TS validateLikelihoodOverrideOwnership throws" is false for exactly
   one owner.** Measured per owner: TRUE for `--sample-cat` / `--mixdom` / `--sample-raser`, FALSE for
   `--sample-cmixture`, which folds into a blocky `params.sub` like GTR. The refusal itself is still right
   (lifted and rebuilt, cmixture × `--final-target` exits 0 on both tiers and DIVERGES on `-o` AND
   `--trace`) — only the claim about TS changed.

8. **The `--samples` refusal's premise was met by `--mixdom`.** It says "v1 supports FIXED-parameter Mode-1
   runs" while refusing the fixed-parameter variant. Lifted and measured, `--mixdom --samples` matches TS on
   `-o` and on every samples byte except `#=GF logL`, which carries a **CONSTANT
   1.7053025658242404e-13** offset, identical on all three records — see §5.

9. **IUPAC ingest was NOT fixed "for every owner"** (the 10-28 record's §2 row #4). It was fixed for
   no-owner / `--gamma 4` / `--invariable` / `--sample-cat` / `--partition`; the m·A compound owners
   (`--sample-raser`, `--sample-raser-persite`) still PANICKED.

10. **A correction to this pass's own first attempt, caught by `native-cli-tkfdp`.** I merged "the
    gaps-as-missing wildcard" and "an extended leaf index" into ONE bit on the grounds that both install the
    same `ObsTable::iupac`. Broadening the **predicate** while keeping the row values **narrowed a passing
    config**: `native-cli-tkfdp`'s fixture uses `*` internal-node placeholder rows, which set
    `uses_extended`, and `--sample-tkfdp` works there while being correctly refused under
    `--electric-monk`. One bit cannot say both. Split into two bits, each set from measurement, with every
    unmeasured owner keeping `true` on the new bit — i.e. exactly its pre-guard reachability.
    **The lesson: broadening a guard's predicate is a behaviour change for every row, and must be
    re-measured row by row, not inherited.**

---

## 4. An Audit-tier fragility worth knowing about

> ⛔ **RETRACTED 2026-10-30 — the claim in this section is FALSE; it does not reproduce.** A 23-config Audit
> sweep (`-o` + `--trace --thinning 1`) finds **0 of 23 differing** between `#[inline(always)]` and
> `#[inline]`, at HEAD *and* at `6d773ad8` where this was first recorded. The sweep demonstrably had the power
> to see a change: the attribute really does alter codegen (distinct, reproducible binary sha) and the blamed
> call frame really is emitted under the hint (`nm` finds 0 `target_likelihood` symbols with
> `#[inline(always)]`, exactly 1 with the hint). **Decisively, `#[inline]` and `#[inline(never)]` compile to
> the BYTE-IDENTICAL binary** — so the "forced frame" discriminator carries no information and the bisection
> below cannot have measured what it claims. Likely origin of the "2 of 23": `--sample-cmixture` carries a real
> native-vs-TS residual of **−1.42e-14 at iteration 12, present regardless of the attribute**, so a sweep run
> under only one of the two builds reports it as differing for an unrelated reason; the `--branch-omega` 2-nat
> figure reproduces in no pairing. The pinning test `target_likelihood_is_always_inlined` has been DELETED
> (it enforced a falsehood); `#[inline(always)]` is retained purely on perf grounds.
>
> **Reusable tell:** a ~2-nat gap by iteration 3 is *not* a float-reassociation or vector-libm signature —
> reassociation opens a ULP-scale residual that may *later* amplify into an accept flip. A divergence that
> large that early means a different QUANTITY was being scored. Apply magnitude-plus-timing as a plausibility
> filter before believing any claimed bit-identity hazard.

The original (false) claim is preserved below for the record:

`MoveCtx::target_likelihood` bundles all four `engine_likelihood` factor arguments. With a plain
`#[inline]` **hint** it is **not byte-neutral**: over 23 native configs × 40 iterations under
`--reproducible`, 21 were byte-identical but `--sample-cmixture` and `--branch-omega` differed —
`--branch-omega`'s trace logL by **~2 nats from iteration 3** (real accept flips).

Bisected: writing the **same expression inline** at the three call sites reproduces the pre-change bytes
EXACTLY, and `#[inline(always)]` reproduces them too. So the trigger is the **call frame**, not the
arguments. Each tier is deterministic within itself (rep1 == rep2). The two affected owners are exactly the
two whose `ctx.sub_owner` is non-default while the realign moves run.

**So the Audit tier's bit-identity is sensitive to an LLVM inlining decision under `engine_likelihood`** —
a refactor can shift Audit bytes without touching a formula. The lossless-bit-keyed `reversible_exp_cached`
memo was checked and **excluded** (a hit and a miss both yield the same decomposition for bit-identical
keys). Finding the specific non-reassociation-safe operation (a candidate: an autovectorised reduction or a
vector-libm substitution in the peel, which LLVM applies only at certain inlining sizes) is a **named
follow-up**; `target_likelihood_is_always_inlined` keeps the attribute from being weakened meanwhile.
*(End of the retracted claim. There is no such follow-up: the premise was refuted — see the retraction box
above — and `target_likelihood_is_always_inlined` has been DELETED.)*

---

## 5. Deferred BY NAME — the declarations the 10-28 record was missing

Each is a composition where the native refuses (or differs) while TS runs. None is silent now.

1. **`--summed-out-msa --gamma` / `--invariable`** — TS is the SUPERSET. Its per-branch pairwise
   factorisation under a mixture is a documented APPROXIMATION (exact only for single-class reversible
   TKF92; CLAUDE.md F2.9), and the engine has **no mixture ancestral density at all** — re-measured with the
   refusal lifted, both PANIC at `state.rs:613` (`needs_trivial_mix`). A real port gap.
2. **`--summed-out-msa --sample-indel`** — TS is the SUPERSET and meaningful (λ/μ/r are live in
   `summed_out_ell`). Needs an `apply_score_accept_summed_out`-shaped indel-slide arm. (`--gtr` was already
   declared; these three were not.)
3. **The electric-monk gaps-as-missing guard is deliberately OVER-BROAD for `raser` / `raser-persite`.**
   Both are byte-identical native == TS on GAPLESS input and fail only when a gap is actually present. The
   honest predicate is `(a gap was decoded) && !composes_with_gaps_as_missing`, which needs the
   gaps-as-missing parse to report whether it emitted a wildcard (`io/mod.rs:279` hardcodes
   `uses_extended: true`); flipping that also re-selects `ObsTable::iupac` vs `legacy()` and would risk the
   bytes of the passing Electric-Monk gates.
4. **`--electric-monk` × `--sample-cmixture`** (measured: panics even on gapless input — the
   profile-mixture seam, not a gap question) and **× the CODON alphabet** (a separate `io/mod.rs:191`
   narrowing — "multi-char (codon) fixed alignments are a later increment" — which fires with NO second
   owner too, so it is one alphabet narrowing, not one per codon owner).
5. **`--electric-monk` tree-less ingest** — the native lacks the tree-less BioNJ warm-start for the
   gaps-as-missing path; TS has it. Also a sweep-hygiene constraint: every electric-monk cell must use a
   tree-bearing fixture or it measures this refusal instead of the cell.
6. **`--sample-cat --local-envelope`** — isolated to CAT by measurement (every other owner is
   byte-identical under `--local-envelope`); TS exits 0.
7. **`--rate4site` × the 12 per-column / compound / domain-mixture owners** — the readout is chain-inert
   on both tiers, so the native already reproduces the trajectory bit-for-bit and only the three TSVs are
   missing; refusing the whole run is strictly stronger than necessary. Secondary: the refusal message omits
   `--sample-mutsel-sites` although `mss_on` is in the predicate that fires.
8. **`--samples`'s refusal list is owner-INDEPENDENT and over-broad** — it fires for `--gamma` and
   `--invariable`, neither of which samples a parameter. The 10-28 record's item 8 says it is "triggered
   precisely BY the owner"; measured, `--samples --gamma 4` with no owner is refused too. One pre-existing
   v1 scope limit, not N owner findings. Its own comment concedes "Conservative over-refuse … is safe".
9. **`--mixdom --samples`** — blocked by the constant 1.7053025658242404e-13 `#=GF logL` offset in §3.8, not
   by the parameters. A **readout** assembly-order difference in the MixDom ordered forward: the chain is
   byte-identical (`-o` SAME, every other samples byte SAME), the offset is identical on every record, and
   it reproduces under BOTH `--mixdom` and `--sample-mixdom`. Per the project's canary rule this deserves
   its own investigation; it is now pinned to an exact constant and a specific readout, which the handover's
   "~1.28e-13 per-row trace canary" was not.
10. **`--replica` × {raser-persite, site-omega, mutsel-sites}** and **`--checkpoint` × raser-persite** —
    genuine capability gaps, honestly named by `replica_uncarried_owner` / `resume_uncarried_owner`, not
    closable by a guard. `raser` / `mutsel` / `gy94` ARE carried and are byte-identical.
11. **`--sample-cmixture` × `--final-target`** and **× dated topology** — the profile-mixture proposal seam
    (`MixtureCfg` is rate-only: one shared π, so the align/topology proposal cannot express per-class
    `(Q_c, π_c)`). Both measured divergent with the guard lifted.
12. **`--partition-model unlinked-gtr` on a SPARSE base Q** — now refused by name (it was a silent no-op,
    see §6); lifting it needs a non-boundary ρ_k seed for a sparse Q.

## 6. Other fixes in this pass

* **`--samples` silently dropped the `#=GF param.unsimulable` marker.** `grep -rc unsimulable rust/src/`
  returned ZERO. Not cosmetic: TS `posterior-predictive` REFUSES a trace carrying it. Measured with
  `--summed-out-msa --samples`: both tiers exit 0, `-o` byte-SAME, and the samples files differed by exactly
  the added TS marker lines — a case `-o` can never see. Now DERIVED from the embedded
  `plugin_descriptors.json` (the factor plugins are exactly the descriptors declaring `factorComposition` —
  20 of 42 — and the dump preserves registry order, so the payload's set AND order follow TS).
* **`--partition-model unlinked-gtr` on a sparse base Q was a silent no-op.** Native exit 0, a plausible
  448-byte Stockholm, and ONE distinct `(logL, tree_height, total_tree_length)` triple across 20 iterations
  — the chain sampled nothing. TS dies loudly. Two controls prove the premise is SPARSITY (a dense Q under
  the same flags is byte-identical with 13 distinct triples; `linked-rate` on the same sparse Q is
  byte-identical), and both are gated.

* **The exclusivity message named its operands in the wrong order for one owner.**
  `commands/mcmc.rs` pushed `--sample-tkfdp` **3rd** into the substitution-owner census while
  `factorPluginRegistry` (and `SUBSTITUTION_OWNERS`, itself drift-guarded against the embedded registry)
  has it **11th**.  The pairwise message names its operands in census order, so the native printed
  `--sample-tkfdp / --sample-raser each own …` where TS prints `--sample-raser / --sample-tkfdp each own
  …`.  Decision-identical, but it is exactly the text a message-pinning gate exists to hold, and the
  pre-existing `--gtr × --sample-cat` cell could not see it because `--gtr` precedes tkfdp on BOTH tiers.
  Every other census entry was already in registry order.  Now measured character-identical for all three
  of raser / raser-persite / mutsel-sites × tkfdp, with a source-text guard
  (`the_mcmc_census_pushes_substitution_owners_in_registry_order`) closing the chain
  registry → `SUBSTITUTION_OWNERS` → census at BOTH links.

## 7. TS-side defects (recorded; the native side is handled)

* **`ts/cigartree.ts` assumed one character == one base-alphabet symbol — FIXED in this pass.** Its reader
  (`for (const ch of n.sequence)`, ~line 211) threw on a multi-character codon token, so TS `--resume`
  failed on a codon fixture with `Symbol 'T' not in alphabet` — **owner-independently** (it reproduced with
  no owner flag at all), while the native resumed fine, i.e. the native was the SUPERSET. Task #36's "one
  generic fixed-width tokenizer" migration missed this file. Now routed through the shared
  `alphabetTokenWidth` + `tokenizeFixedWidth`, which are BYTE-NEUTRAL for a single-char alphabet (width 1 ⇒
  one token per character, exactly the old loop). ★ PLAN CORRECTION: the handover said those helpers were
  "already imported in that file" — they were not; `ts/cigartree.ts` imported neither.
  MEASURED after the fix (4-taxon codon fixture, `-m ecm-rest.json --sample-gy-omega`): TS `--checkpoint`
  then `--resume` exits 0 (was exit 1) AND straight-20 == 10 + resume-10 is **BYTE-IDENTICAL** — the
  project's own resume-continuity contract, which could not even be evaluated before. Gated in
  `cli-checkpoint-resume.test.ts`. ⚠ The failing letter was fixture-dependent (the first nucleotide of the
  first codon), so the gate pins the SHAPE — resume succeeds and the continuation is bit-identical, plus an
  explicit `not.toMatch(/not in alphabet/)` — never the string `'T'`.
  ★ **And the signal fired in the gate that was DESIGNED to fire.**
  `native-cli-resume-cross-tier.test.ts` carried two cells asserting `tRes.status).not.toBe(0)` plus
  `stderr` containing "not in alphabet" — pinning this defect so the gate would FAIL when TS was fixed.
  It did. Both cells are now UPGRADED from "TS fails" to the strictly stronger FOUR-LEG assertion the
  file's `FAMILIES` block uses: native-straight == TS-straight, native-resume == native-straight,
  TS-resume == TS-straight, and native-resume == TS-resume — for `--sample-gy-omega` and
  `--sample-site-omega` on a codon alphabet. That is a gate doing exactly what it was built for.
* **TS `--electric-monk` `--resume` always fails the CIGAR length check** — and ★ the gap-count mechanism
  the handover called "PROVEN" is REFUTED: on a GAPLESS 4-taxon protein fixture TS `--resume` fails the same
  way (`child length 11 from CIGAR ≠ stored 10`). It is an off-by-one, not an off-by-gap-count. The native
  refuses checkpoint/resume for this owner by name, so the cross-tier risk is nil, but any resolution that
  rests on the gap-count mechanism must be re-derived first.

## 8. The gates added

**`ts/__tests__/native-cli-combination-matrix.test.ts`** — 16 new `SWEEP_CELLS` (all comparing `--trace` at
`--thinning 1` as well as `-o`, at DEFAULT weights) plus three new describes:

* `--sample-indel × a MODEL FILE` at **200 iterations** × seeds 42 and 11, plus `× --mixfrag`. The iteration
  count is deliberate: the first divergence was at trace line 9-17 isolated and iteration 134 at default
  weights, and `-o` was SAME on several runs, so a short `-o`-only cell would have passed.
* `IUPAC N/R × {cat, partition, +Γ}` — the pre-existing IUPAC cell carries NO owner flags.
* `--local-envelope × {mixdom, summed-out, raser}`.
* a nonzero dated-topology weight × {no owner, raser-persite, branch-omega, cat, site-omega, partition},
  with the **no-owner cell as the non-vacuity control**.
* `unlinked-gtr × a SPARSE base Q` refusal + its two controls.
* `2026-10-29: the engine asserts that had no graceful CLI mirror` (5) — each pinned on the MESSAGE and
  separately asserting the stderr contains no `panicked at`.
* `2026-10-29: --samples carries the #=GF param.unsimulable marker` (4) — with non-vacuity assertions on
  the marker's presence/absence, since a byte-comparison of two files that both lack it passes meaninglessly.

**`ts/__tests__/native-cli-electric-monk-mixture.test.ts`** — the "`--sample-cat` is still refused" test
asserted `status === 1` and so **pinned a narrowing as correct behaviour**. Replaced by byte-identity cells
for cat + partition (comparing `-o` AND `--trace`, non-vacuity off TS: cat.reassignGibbs 7/7, alphaZSlice
11/11, profileSlide 10/12) and message-pinned refusals for raser + raser-persite.

**Four cells that the 2026-10-28 pass FIXED and left UNGATED** — a fixed cell with no gate can regress
silently, which is this file's whole thesis.  All four were re-measured on this HEAD first:

* `electric-monk × --final-target` (plain target) — `-o` SAME + trace SAME at 150 iterations.
  `grep -rn final-target ts/__tests__/native-cli-*` found NO cell combining `--final-target` with an indel
  owner, which is the only configuration where the `recompute_cur_ll` / `IndelFactor::Rates` defect could
  appear.
* `branch-site-omega-moving × trait-ctmc` — bdbcea10 fixed TWO trait sites (the cat fold AND the
  branch-site fold); the shipped gate exercised the cat one and the branch-omega op-code arm, never the
  branch-SITE fold.  Highly non-vacuous: TS reports Branch realignment 4/4 and Node realignment 6/7, so
  accepted realigns really do run through it.
* `--sample-raser-persite × +I+Γ` — the MIX_CONFLICT table pinned `× --invariable` and `× --gamma` but not
  the PAIR, so the +I+Γ corner of the Pattern-5 fix had no pin of its own.
* `--final-target <the SAME model>` is an exact NO-OP **under every indel-factor resident** — a new
  describe in `native-cli-final-target`.  The existing identity-swap no-op test covers only the plain
  no-owner case, i.e. the ONE configuration where the defect could not appear.  NATIVE-ONLY, so it cannot
  be satisfied vacuously by two tiers agreeing on the wrong thing; measured byte-identical on `-o` AND
  trace for plain / `--mixfrag` / `--sample-mixfrag` / `--electric-monk` / `--sample-indel`.

★ A SELF-CORRECTION the gate itself caught: the first `branch-site-omega-moving × trait-ctmc` cell
pre-escaped the trait mover label's brackets, but `moverStats` escapes `(){}[]` itself, so the label
double-escaped and matched nothing — the byte-comparison passed and only the non-vacuity assertion failed.
That is the non-vacuity check doing exactly its job.

**Cargo guards:**

* `engine/state.rs mod factor_source_guards` now scans **both** `engine_likelihood` producers (it scanned
  `state.rs` only, while the same class had bitten `align/moves.rs`), tags each call with its enclosing
  function, and allow-lists the deliberate sites BY FUNCTION NAME with their reasons
  (`TRAIT_NONE_ALLOWED_FNS`, `RESIDENT_FOLDED_ALLOWED_FNS`). New: the sub-factor guard. Non-vacuity was
  PROVEN for each by reintroducing the exact bug. *(`target_likelihood_is_always_inlined` was also added here
  but has since been DELETED — it pinned a claim that was refuted; see the retraction box above. Its
  non-vacuity proof showed only that the guard fired on an attribute change, never that the attribute
  affected any output.)*
* `engine/move_classes.rs the_cli_mirror_covers_every_capability_assert` — scans the engine's assert loop
  for every `caps.<bit>` and requires each to be declared in `CAPABILITY_MIRRORS` and read by the `pub fn`
  named there. Non-vacuity proven by deleting the `owns_indel` arm.
* `cli/plugin_descriptors.rs` — the 20-factor-plugin count and the simulable-set membership.
* `cli/validate_composition.rs the_mcmc_census_pushes_substitution_owners_in_registry_order` — a
  source-text test (the census lives in the `[[bin]]` crate and cannot be imported into the lib).

---

## 9. Verification

| tier | result |
|---|---|
| `engine-logsub-parity` backstop | **all 212 describes, 0 failures, every reported `maxHRΔ = 0.00e+0`** — run in four `-t` chunks (320 + 236 + 477 + 44 tests) because the full ~93-min run exceeds the harness's background-job window; the four filters were verified to cover all 212 describes with nothing uncovered |
| native-cli tier | 68 suites / **646** tests |
| fast suite (tier 1) | 363 suites, 3191 passed / 7 skipped (the 2 skipped suites are the pre-existing SELF-gated `ledger-dynamodb-store` + `_diag_reattach_forward_breakdown`) |
| cargo | **187** lib tests / 221 summed over all test binaries (`--features cli`) |

★ **Gate-phase correction to this table (2026-10-30).** The lib figure was first recorded as **188**. It was
inflated by one: the new `the_mcmc_census_pushes_substitution_owners_in_registry_order` was committed with a
**duplicated `#[test]` attribute** (a stray `#[test]` landed between the preceding test's doc comment and its
own attribute, which also orphaned that doc comment onto the new test). rustc warned
`duplicated attribute … #[warn(duplicate_macro_attributes)]` — the one NEW compiler warning in the batch —
and the harness REGISTERED THE TEST TWICE. Measured both ways: HEAD listed 188 tests with the census name
appearing **2×**; with the stray attribute removed it lists 187 with the name appearing **1×**. So no test was
lost — the phantom duplicate is gone, the orphaned doc comment is reattached to its own test, and the
lib-test warning count returns to its pre-batch 28 (the non-test lib stays 26).
| det-math clippy gate | clean (`-D clippy::disallowed_methods`, lib + cli) |
| byte-neutrality | a 23-config sweep (`-o` AND `--trace`, 40 iters, `--reproducible`) is **0/23 changed** for every restructuring: base, +Γ, +I, +I+Γ, GTR, GTR+Γ, `--sample-indel`, mixfrag, cat, cmixture, mixdom, summed-out, partition, electric-monk, raser, raser-persite, gy94, mutsel, branch-omega, dated+yule, BMTR, sliceBranch, trait-ctmc |
| typecheck | clean |
