# Decoding: the warm start and the consensus finish (ProbCons/MUSCLE techniques)

**Status: ACTIVE PLAN, nothing implemented.** Written 2026-11-09 from a read-only mapping pass
(workflow `wf_baf0a736-ea8`, four probes). Every file:line below was read, not inferred, unless
marked INFERENCE.

## 0. The framing: one decoding problem, two call sites

Ian's framing (2026-11-09), and it is the organising idea of this plan: **the warm start and the
consensus finish are the same problem** — given pairwise residue-alignment posteriors (or column
posteriors), emit a single best MSA. They should be *broadly consistent, ideally identical on
"easy" examples*, and therefore should be **documented together**, in the decoding section.

Today they are solved by unrelated machinery pointing in opposite directions:

| | input | decoder | where |
|---|---|---|---|
| warm start | per-pair FB match posteriors | sequence annealing (AMAP) / Viterbi+single-linkage / profile-NJ | `ts/fsa/pipeline.ts` |
| consensus finish | MCMC-sampled MSAs | column-DAG longest-weighted-path beam search | `ts/consensus.ts decodeMEA` |
| …and already inverted | MCMC trace → pairwise marginals | **the warm-start annealer, used as consensus** | `ts/fsa-consensus.ts fsaConsensusFromTrace` |

So the repo already contains *annealer-as-consensus* but not *posteriors-as-progressive-MEA*. The
work here is the symmetric completion: build one progressive-MEA decoder and make it available to
both call sites.

Ian's open question on the consensus side, recorded here because it is the reason the two belong in
one document: is it better to stitch together only the columns the MCMC actually visited (the
current beam search through the DP matrix), or to **summarise the trace back down to pairwise
residue posteriors** and run the same progressive MEA + refinement? That is a genuine design
question, not a port, and this plan does not settle it — but building the decoder makes the
experiment cheap, because both paths would then share one implementation.

Target quality bars: warm-start MSA **as close to MUSCLE as possible while staying model-based**;
warm-start tree eventually **close to RAxML** (a separate, later phase — §6).

## 1. Ground truth as of 2026-11-09

### 1.1 ★ The warm-start aligner is UNREACHABLE from `mcmc`

This is the single most important architectural fact and it reshapes the whole plan.

- `--aligner` is declared `command: 'init'` **only** (`ts/options-spec.ts:471`). `mcmc` carries no
  aligner / tauInit / gapFactor / pairStrategy / newick option at all.
- `mcmc`'s only sequence input is `-i, --input <file>` — "Input Stockholm alignment file (with
  `#=GF NH` tree)" (`ts/options-spec.ts:76`).
- `mcmc` on **unaligned** input is **REFUSED, not aligned**: `ts/evolbrew/build-run.ts:563-571`
  errors with "the input sequences are not aligned (unequal lengths) … run `evolmoves init` … then
  run `mcmc` on its output". De-novo alignment is a deliberate **two-command** pipeline.
- `mcmc` on **aligned** input with no tree runs steps B/C/D only (distances → BioNJ → Fitch) via
  `ts/io/warm-init-input.ts:264` → `ts/fsa/bionj-history.ts:117 bionjHistoryFromAlignedMSA`. The
  user's alignment is taken as given; **no aligner runs**.

⇒ An improved step A improves `evolmoves init`. Making it affect an `mcmc` run is **extra wiring,
not an algorithm swap**.

★ **DECIDED (Ian, 2026-11-09): `mcmc` SHOULD warm-start.** "Anything available to [`init`] should
also be in [`mcmc`]. `init` just means *don't do MCMC*, but `mcmc` if fed unaligned sequences still
needs an init, so it should do a warm start." So the current refusal is a **gap, not a design
choice**, and closing it is independently valuable — see **W6a**, which needs no new algorithm at
all. This reverses the open question that stood here in the first draft of this plan.

**What that does to the gate calculus** (and it is favourable): converting an **error** into a
success **cannot re-baseline a byte-identity claim**, because today there are no output bytes to
preserve — `mcmc` on unaligned input exits non-zero. What does change is three *pinned refusals*,
which become success cells deliberately:
`ts/__tests__/native-cli-treeless-bionj.test.ts:34` (the `UNALIGNED` cell pinning the
`{needs:'tree'}` contract), `web/src/__tests__/data-input.test.ts:237` ('UNALIGNED FASTA → needs
"tree"'), and the error string at `ts/evolbrew/build-run.ts:563-571`. Also, scoping `--aligner` to
`mcmc` **does** bring `native-cli-flag-surface.test.ts`'s COMPLETE-SURFACE gate into play (its
extractor is `command: 'mcmc'`-only), so the native clap must define every option we add there —
that is ordinary work, now expected rather than a surprise.
⚠ And the **browser path mirrors the refusal** (`web/src/data-input.ts:587`), so EvolBrew gains the
same capability — which means the decoder needs **WASM coverage** for the browser to use it, not
just native+TS. `pairPosteriors` and `sequenceAnnealing` already have WASM wrappers
(`ts/wasm/fsa-wasm.ts:780-781`), so the seam exists; the new decoder must join it.

### 1.2 The three existing aligners, and the default

`viterbi-sl` is the **default**, confirmed at three independent definition sites that agree:
`ts/options-spec.ts:471` (`default: "viterbi-sl"`), `ts/fsa/pipeline.ts:287`
(`input.aligner ?? 'viterbi-sl'`), `rust/src/bin/evolmoves/args.rs:1618` (clap `default_value`).
It is also the *measured* winner: `doc/findings/warmstart-alternatives.md` records viterbi-sl
beating FSA on initial TKF92 logL on PFam 10/10 (mean +32.7 nats) and BAliBASE 8/10 (mean +99.0
nats) **while being fastest**, with the decision recorded explicitly.

- `viterbi-sl` — per-pair Viterbi (max-probability path, *not* posterior) at the pair's ML
  divergence time, MSA grown by single-linkage (Prim's MST on alignment log-odds). A guide
  *order*, not a guide tree. Inner pairwise Viterbi is WASM-accelerated.
- `fsa` — AMAP consistency annealing (`ts/fsa/amap.ts:92 sequenceAnnealing`). **The only aligner
  that computes posteriors.** Fullest WASM coverage.
- `profile-nj` — online NJ + profile Viterbi, cleanest MSA, ~2.5-3× slowest; ★ its online NJ guide
  tree is *discarded* (`ts/fsa/profile_nj.ts:9`) because steps B/C rebuild with BioNJ. No WASM hook
  (`pairViterbiFn` is threaded to it but read only by `viterbi_sl.ts:96`, so it silently runs pure
  TS).

### 1.3 ★ Pairwise posteriors ALREADY EXIST — Ian's recollection is correct

Full Forward-**Backward**, not Forward-only, in **both tiers**:

- TS: `ts/fsa/pair_fb.ts:117 forwardBackward` (dense) and `:737 forwardBackwardLinearSpace`
  (Hirschberg D&C), returning expected transition counts `N[5×5]`, expected match-emission counts
  `W[A×A]`, and sparse `matchPost`. Wrapper `ts/fsa/pair_posteriors.ts pairPosteriors` returns
  `{matchPost: Map<"i,j", Real>, tauStar, logZ, logZInit}`.
- **Protocol** (`ts/fsa/pair_posteriors.ts:1-12`, with an explicit "Don't add a third verification
  pass"): FB pass 1 at τ=1.0 → expected counts; 5 Newton-Raphson steps on log τ via analytic
  derivatives (`ts/fsa/newton.ts`, `ts/fsa/derivatives.ts`) → τ*; FB pass 2 at τ* → posteriors.
- **Sparsified**: threshold default `1e-2`, cited to the FSA paper and to ProbCons's own
  `MinPostProb` (`ts/fsa/pair_fb.ts:106-110`); or adaptive top-K keeping `ceil(k·L·ln L)` per pair.
- Rust mirror: `rust/src/fsa/pair_fb.rs`, `rust/src/fsa/pair_posteriors.rs`, bit-equivalent via the
  `FSAPipelineBackend` seam.
- Model: **TKF92 joint pair HMM only** — `FSAModelParams = {lambda, mu, r, Qsub, pi}`, one
  (λ,μ,r) and one Q/π (`ts/fsa/pipeline.ts:46-52`).

So **posterior decoding is not a new component.** What is missing is everything downstream:
no consistency transform, no progressive MEA, no iterative refinement, no dedup. A grep for
`consistency|probcons|relax|transitiv` over `ts/fsa/`, `rust/src/fsa/`, `ts/wasm/fsa-wasm.ts`
finds only *prose labels* calling AMAP "the consistency aligner" — the ProbCons relaxation itself
is absent.

### 1.4 ★ The warm start is ALREADY SPECCED IN main.tex

`doc/tex/main.tex:5179` — `\section{Initial alignment and tree from unaligned sequences (FSA
warm-start)}` = `\secref{warmstart}`, with `\secref{warmstart-fb}` (sparse posterior decoding),
`\sequenceannealing` at :5559-5632, and `\secref{warmstart-meyer-miklos}` (linear-space FB).
**This is the main body, not a quarantined appendix.** See §5.

## 2. The decision Ian delegated: before or after TS retirement?

**Recommendation: build it now, as a non-default `init` aligner. Defer the default flip.**

The duplication worry does not bite, because **this is greenfield, not a port** — progressive MEA,
the consistency transform and bipartition refinement have no TS counterpart in EvolMoves, so the
"TS is the spec, Rust matches bit-for-bit" discipline has nothing to match against. The thing that
*would* duplicate is writing a TS implementation purely to serve as a reference for a Rust port;
this plan does not do that.

And the gate exposure is measured, not assumed:

| question | answer |
|---|---|
| new **non-default** `init` aligner breaks any gate? | **NO** — one mechanical sync only (below) |
| flipping the **default** re-baselines how many suites? | **0 byte re-baselines**; 4 structural assertions exercise the default |
| golden fixtures affected? | **No.** All 4 cells supply `#=GF NH`; `grep -c newick` over their argv = 0 |
| native-cli byte-identity wall (72 suites) | 63 carry a tree; of the 9 that don't, **none** invokes `mcmc` on treeless input |

⚠ **UPDATED 2026-11-29 — the option spec's AUTHORSHIP REVERSED, so this paragraph's instruction is
obsolete.** It used to say that a new option must be regenerated into `rust/src/cli/options_spec_data.json`
via `npx tsx ts/experiments/rust-port/dump-options-spec.ts`; both that JSON and that script are DELETED,
and running the command would simply fail. **A new option is now ADDED to the authored Rust table**
`rust/src/cli/options_spec_table.rs`, then `npm run gen:options-spec` regenerates
`ts/options-spec.generated.ts`, and BOTH are committed together. The gate that fails otherwise is
**`ts/__tests__/native-cli-options-spec-generated.test.ts`**. That is still a **sync, not a
re-baseline**. ⚠ It lives in the `native-cli` tier (it needs the built binary), so a per-increment `-t`
run will not execute it — the same standing warning, pointed at the new gate.

Two gates that *look* like they would catch it and do not, worth knowing so we don't mis-scope:
`native-cli-flag-surface.test.ts:93-103`'s COMPLETE-SURFACE extractor is `command: 'mcmc'`-only, so
an `init` flag is invisible to it (**but it WOULD fire if we scoped the option to `mcmc` instead**);
and `native-cli-options-spec.test.ts` hardwires `command='mcmc'` on both tiers.

**Why defer the default flip** rather than do it at the same time: it is the one step that changes
what users get by default, and it needs the new aligner to exist in **both** tiers bit-identically
(the `native-cli-init` contract is native == TS byte-for-byte), plus the three-place default hazard
in §4.6. None of that is hard; it is just a separate, well-defined increment that does not need to
block the algorithm work. It can happen before TS retirement if the Rust port lands.

## 2a. Implementation tier: Rust → WASM, and what that does to validation

★ **DECIDED (Ian, 2026-11-09): the decoder is Rust, exposed to the browser via WASM.** No
TypeScript implementation. That settles the duplication question outright — one implementation,
and it is on the side that survives TS retirement. The browser reaches it through the existing
pluggable `FSAPipelineBackend` seam (`ts/fsa/pipeline.ts:56-70`), whose WASM arm already carries
`pairPosteriors` and `sequenceAnnealing` (`ts/wasm/fsa-wasm.ts:780-781`).

⛔ **Consequence that must be stated, because it inverts this project's normal gating.** Every
existing `native-cli-*` correctness gate is DIFFERENTIAL: it spawns the TS CLI and compares bytes.
A Rust-only aligner **cannot be covered that way** — TS will never be able to run it, so there is no
second tier to diff against. The usual audit chain (TS reference → Rust → WGSL) does not apply here;
the chain is instead **external Python reference → Rust**, with these consequences:

1. **Intrinsic gates carry the correctness load**, and they are strong here precisely because the
   objective is explicit (§4.1 and \S4 of this plan): consistency at zero rounds is the identity;
   `n_iters` rounds are deterministic and reproducible; progressive MEA must not score below the
   best pairwise MEA; refinement must not decrease \eqref-style expected accuracy (asserted, per
   §4.1); dedup + restore must be an exact taxon-set round-trip. None of these needs a second
   implementation.
2. **Cross-check against the tkf-mixdom Python reference** on shared inputs for the pieces that have
   one (consistency, the MEA DP, the profile score, UPGMA order). ⛔ But NOT against that repo's
   consistency *test*, which is a stale oracle (§4.8) — against the live code.
3. **native == wasm** remains checkable and should be gated, since both are the same Rust compiled
   twice; that is the `native-cli-trajectory-hash` pattern, not a TS diff.
4. **The benchmark (W7) is the end-to-end evidence**, and it compares against MUSCLE/ProbCons rather
   than against ourselves — which is the actual goal anyway.

This is also why W6b's `init` cell cannot simply join
`native-cli-init.test.ts`'s existing aligner loop: that suite's contract is native == TS
byte-for-byte, and for this aligner one side does not exist.

## 2b. ⛔ DO NOT REINVENT — what already exists, and what W3 actually is

Added 2026-11-09 after Ian asked why the spec said UPGMA when the codebase has neighbour-joining.
It was a fair hit: the first draft transcribed the Python reference's `_upgma_order` without
checking what EvolMoves already has, and it under-stated how close one existing aligner already is
to the thing being specified. Both are corrected in `\secref{decoding-progressive}`. The reuse
targets, all read:

| what | where | status |
|---|---|---|
| BioNJ on a bare square symmetric distance matrix | `ts/fsa/bionj.ts:40` `bionj({distances, taxonNames})` | **exactly the guide-step interface**; also ported, `rust/src/fsa/bionj.rs` |
| pairwise ML divergence distances | `ts/fsa/distance.ts`, + per-pair `tauStar` from `pairPosteriors` | additive, so NJ-admissible |
| **progressive alignment over an NJ guide, with profile-profile merges** | `ts/fsa/profile_nj.ts` | ★ **this is W3's architecture already** |

★ **The sharpest point: `profile-nj` already is a progressive aligner with an NJ guide.** Its header:
"online NJ over the t_ML distance matrix: each round picks the min-Q-criterion pair (i,j) … aligns
the two by profile Viterbi, Felsenstein-peels their column CLVs to w's PSWM, merges their sub-MSAs,
and re-estimates … the distance from w's PSWM to every remaining item." So **W3 is not a new
aligner — it is `profile-nj` with the merge operator swapped**, profile MEA
(\eqnref-style `decodingmeadp`) in place of profile Viterbi. Scope W3 that way: share the guide,
the distance machinery and the merge loop; replace one operator. (`profile-nj`'s online
re-estimation of distances to the merged profile is an extra it does that the reference does not —
whether to keep that is a design choice, not something to drop silently.)

**On UPGMA vs NJ, the part that is not just carelessness.** The reference's guide distance is
`1 − EA/min(L)` — a bounded similarity on [0,1], *not* an additive evolutionary distance — and the
NJ criterion derives its optimality from additivity. NJ on *that* distance is misapplied. So the
real question is **which distance drives the guide**, and once put that way the EvolMoves-native
answer is available: NJ (via the existing `bionj()`) on τ\* or on the step-B distances, which are
additive, exactly as `profile-nj` already does with t_ML. The spec now presents **both** guides as
admissible, with the additivity reasoning, and requires an implementation to make the choice
explicit and record which guide produced a reported alignment — because the two give different
merge orders and therefore different alignments from identical posteriors. The guide tree is
discarded either way, so this is a mixing/quality knob, not a correctness one.

★ **A PRE-EXISTING SPEC GAP found while checking this, and it is not mine to fix.** Neither
`viterbi-sl` nor `profile-nj` is specced in `main.tex` **at all** — a grep for them over the whole
document returns nothing, and the only warm-start MSA method with a section is annealing
(`\secref{warmstart-amap}`). But `viterbi-sl` is the **shipped default** and beat FSA on the
committed benchmark. So the spec currently documents a non-default method and omits the default and
one further option. By the project's own rule — if code and LaTeX disagree, the LaTeX is right —
that is a live discrepancy. It sits in the main body, so it needs a proposal.
★ **SCHEDULED (Ian, 2026-11-09): "we should briefly mention Viterbi warm-start in the
documentation. Schedule this for reconciliation."** Folded into **W8** with explicit scope — see
that entry for what the sections should say, and for the note that items 1-3 are worth proposing
early if the default flip slips, since the discrepancy is about what the code does *today*.

⚠ **A STANDING EXEMPTION now covers HALF of this plan's spec cost — and only half, so read which half.**
Owner decision **D-F** (2026-11-22, recorded in `doc/plans/rust-endgame.md` §8 T-20 #8 and in CLAUDE.md's
governance section): **`doc/tex/decoding.tex` has a standing exemption** like `phylodynamics.tex` and
`substitution.tex` — no per-change proposal, provided the text stays in that quarantined file and the main
body is NEVER touched. ⛔ **The sentence above stays TRUE as written**: the `viterbi-sl` / `profile-nj`
warm-start gap sits in the MAIN BODY (`\secref{warmstart-amap}`'s neighbourhood), which the exemption does
not cover, so W8's main-body proposal is still required. What D-F makes free is everything this plan wants
to add to `decoding.tex` itself (the MEA / consensus / column-DAG material). ⚠ This plan also inherits
**S-S3 / W6.A-16**'s requirement for a **>16-sequence** fixture — the FSA pair-subsampling axis does not
engage below that, so a 4-taxon fixture cannot exercise it (`rust-endgame.md` §4.4).

## 3. Increments

**W1 — `consistency_transform`.** Port the ProbCons relaxation. Reference:
`tkf-mixdom python/tkfmixdom/jax/tree/fsa_anneal.py:1568`. Exact formula (read from code):

```
P'^{xy} = ( 2·P^{xy}  +  Σ_{z ≠ x,y} P^{xz} · P^{zy} ) / |S|
```

`fsa_anneal.py:1646` is literally `acc = 2.0 * P_xy  # direct term, twice (z == x and z == y)`;
`:1657` `P_new = acc * inv_n`. No renormalisation — the result stays sub-stochastic, and that is
correct: ProbCons sums over **all** z with `P(x_i ~ x_k | x) := I`, so z==x gives `I @ P = P` and
z==y gives `P @ I = P`, making the accumulator exactly `2 + (N-2) = N` terms, which is *why* the
1/N divisor is a proper average. Gate: `n_iters = 0` must be the identity; symmetry
`P'^{yx} = (P'^{xy})ᵀ` is exact by construction (both orientations are stored, `:1658-1659`).

**W2 — the MEA DP + profile-profile score.** `_mea_dp` (`:2661`):
`M[i,j] = max(M[i-1,j-1] + S[i-1,j-1], M[i-1,j], M[i,j-1])`, **gaps free — no gap penalty, no
affine term** (MUSCLE 5's PPP-pa objective); traceback priority **diag > up > left** on ties.
`_profile_score_matrix` (`:2715`): `S[a,b] = Σ_{x∈A} Σ_{y∈B} P^{xy}[res(x,a), res(y,b)]` — a
**sum-of-pairs**, not an average; within-group pairs are never scored; missing pairs contribute
nothing. Merged column order (`:2736-2745`): A's unmatched columns first, then B's, then the shared
one — affects the gap pattern only, not the score or the width.

**W3 — progressive MEA.** `progressive_mea_align` (`:2773`). Steps: optional consistency → guide
distances `d[x,y] = 1 − sc/max(1, min(L_x,L_y))` where `sc = _mea_dp(P_xy)` on the **raw pairwise**
matrix (so the distance is a normalised MEA score, *not* a substitution distance; `dist` is
initialised to all-ones so a missing pair is maximal distance) → UPGMA with size-weighted average
linkage (`:2767`) → progressive merge, never breaking within-group columns. Returns
`(col_assignments, n_cols)`, **the same form the annealer returns**, which is what makes it a
drop-in.

**W4 — bipartition refinement.** ★ **See §4.1 — the brief is wrong about the acceptance test, and
the correction is load-bearing for us specifically.**

**W5 — dedup / restore.** ★ **No reference implementation exists** — `grep -rniE
'dedup|duplicate|uniq'` over `tkf-mixdom/python/` returns only unrelated hits (lineage ids, grammar
nonterminals, result files). This must be designed from scratch. Two facts constrain it favourably
(INFERENCE from the reference's structure): collapsing *before* posterior computation is a clean
O(k²)→O(m²) saving needing **no decoder change**, because the decoders are indexed by integer
position and tolerate missing pairs; and restoring afterwards is trivial in the `col_assignments`
representation — an identical sequence copies its representative's column array verbatim, no DP, no
re-scoring. See §4.2-4.4 for the three constraints that make this the subtlest increment.

**W6a — make `mcmc` warm-start on unaligned input. ★ DEFERRED UNTIL AFTER TS RETIREMENT (Ian,
2026-11-09).** The capability is agreed (§1.1); only its timing is deferred, and the reason is the
sequencing note that follows — W6a is precisely the step that drags the warm start into the `mcmc`
byte-identity surface, which is the coupling worth avoiding while TS is still the reference. After
retirement it is a single-tier change. Scope when it lands: replace the
`ts/evolbrew/build-run.ts:563-571` refusal with a call into step A, give `mcmc` the option surface
it needs, mirror it in the native clap, and convert the three pinned refusals of §1.1 to success
cells.
★ **`mcmc --newick` is APPROVED (Ian, 2026-11-09)** — the second instance of the same capability
gap. Note it is **separable** from the warm-start deferral: supplying a tree needs no aligner and no
posteriors, it is purely additive (no existing run changes behaviour), and it does not put the warm
start into the byte-identity surface. So it can land independently and earlier; the only cost is
that it is `mcmc`-scoped and therefore does activate `native-cli-flag-surface`'s COMPLETE-SURFACE
gate. **Recorded as my reading of a decision stated alongside the deferral, not as something Ian
sequenced explicitly** — worth one line of confirmation before it is actioned.

**W6b — add the new decoder as an aligner choice**, on **both** commands, both tiers, + the
dump-parity regeneration. Name TBD (`progressive-mea`? `probcons`?). Must widen **two hand-rolled
validation lists**: `ts/cli/evolmoves.ts:2589` (`['fsa','viterbi-sl','profile-nj'].includes`) and
`rust/src/bin/evolmoves/commands/init.rs:56-61` (a `match`) — neither has a test pinning its error
message, so widening is byte-neutral, but this is the [[hand-maintained-list-drift-class]] and the
two lists should be derived from one source if that is cheap. Also note
`native-cli-init.test.ts:85` iterates a **hardcoded 3-element** aligner list, so a 4th is *not*
auto-covered — the cell must be added by hand.

**W7 — benchmark vs MUSCLE/ProbCons.** Mirror the reference harness's apples-to-apples trick:
disable MUSCLE's own steps with `MUSCLE_EXTRA_ARGS="-consiters 0 -refineiters 0"` so the comparison
isolates *decoding* from MUSCLE's refinement. The reference's decoding grid is exactly
`[(progressive,0,0,'P'), (progressive,0,100,'P+R'), (progressive,2,0,'C+P'),
(progressive,2,100,'C+P+R'), (anneal,0,0,'A'), (anneal,2,0,'C+A')]`
(`figs/paper_tables.py:199-200`) — reproduce those six cells plus our `viterbi-sl` and `profile-nj`
as extra baselines, scored with the existing `score-msa` on BAliBASE.

**W8 — the default flip + the main-body spec reconciliation** (deferred; needs W6 in both tiers +
§4.6). ★ **SCHEDULED HERE (Ian, 2026-11-09): the main-body warm-start reconciliation is part of W8,
and its scope now includes documenting the Viterbi warm start.** Because every item below is a
`main.tex` edit, W8 opens with a **written amendment proposal** covering all of them at once — one
proposal, not four — and nothing in it is applied before approval. Scope:

1. **Add a brief section for `viterbi-sl`**, per Ian: "we should briefly mention Viterbi
   warm-start in the documentation." This is the item with the strongest claim on the proposal,
   because `viterbi-sl` is the **shipped default** (`ts/options-spec.ts:471`,
   `ts/fsa/pipeline.ts:287`, `rust/src/bin/evolmoves/args.rs:1618`) and the *measured* winner
   (`doc/findings/warmstart-alternatives.md`: beats FSA on initial TKF92 logL, PFam 10/10 and
   BAliBASE 8/10, while fastest) — yet `main.tex` does not mention it. What to say: per-pair
   Viterbi (the max-probability path, **not** a posterior decode) at the pair's ML divergence time,
   with the MSA grown by single-linkage over the alignment log-odds — i.e. a guide **order**, not a
   guide tree, which is what distinguishes it from both `profile-nj` and
   \algoref{progressivemea}. Keep it brief, as Ian asked.
2. **Add `profile-nj`** alongside it — progressive alignment over an online NJ guide on t_ML
   distances with profile-Viterbi merges, its guide tree discarded. One paragraph; it is also the
   natural place to note that \algoref{progressivemea} differs from it only in the merge operator
   (§2b), which makes the appendix's claim checkable from the main body.
3. **Reconcile `\secref{warmstart}`'s framing** so the pipeline's stage (A) is presented as a
   *choice* of decoder with the then-current default named, rather than as annealing alone.
4. **Re-baseline the `taus` assertion** (`ts/__tests__/fsa-pipeline.test.ts:120`) — a code change
   that belongs with the flip, not with the spec, but lands in the same increment (§7 item 3).

⚠ Ordering constraint: items 1-3 are worth proposing **even if the default flip is postponed
again** — they describe what the code does *today*, and the discrepancy exists now. If W8 slips,
split the proposal and send items 1-3 early rather than letting the spec stay wrong about the
default.

## 4. Landmines and invariants

### 4.1 ★ There is NO acceptance test in the reference refinement — and we will probably need one

The brief says refinement keeps the result "if the expected-accuracy score does not fall."
**Measured: the loop installs the realigned profiles UNCONDITIONALLY** (`:2815-2822`) — no score is
computed, nothing is reverted. Non-decrease is a **structural invariant**, asserted in the docstring
(`:2786-2787`): the old alignment is a *feasible monotone path* for the DP (both compactions are
order-preserving, so the existing cross-group pairing is strictly increasing in both coordinates),
so the DP optimum cannot be lower than the current cross-group score, and the within-group part is
untouched. It is **tested as a property, not enforced**: `python/tests/test_progressive_mea.py:34-36`
asserts `s1 >= s0 - 1e-9` after 30 rounds.

⛔ **Why this matters more for EvolMoves than for the reference.** The invariant is fragile: it dies
silently if we add a gap penalty, **band the DP**, restrict to a window, let within-group columns
split, or score with a different objective than we build with. EvolMoves has both the machinery
(`ts/envelope.ts`, linear-space FB) and the *motive* (cost, §4.5) to band — which is exactly the
deviation that breaks it. **Decision for this plan: add the explicit non-decrease assertion
regardless.** It is cheap (the scorer already exists) and it converts a fragile invariant into a
checked one.

⚠ Do not conflate with the annealer's refinement, which *does* have an explicit guard —
`if new_score > best_score + 1e-10` (`fsa_anneal.py:1794`), strict improvement with an early break.
**The strict/non-strict distinction is inverted between the two decoders**, and
`_refine_one_sequence` is the annealer's leave-one-out polish, a different thing again.

### 4.2 Restored duplicates need a branch-length FLOOR (Ian, confirmed)

Identical sequences get ~zero-length branches, and a zero-length branch has bitten this repo before
— `doc/findings/warmstart-alternatives.md` records a "BioNJ zero-branch −∞ floor fix". Restoring
duplicates at *exactly* zero would reproduce it. Use the existing floor; `ts/__tests__/fsa-pipeline.test.ts:119`
already asserts every branch length `> 0`, so the floor is also pinned by a live gate.

### 4.3 Dedup must be invisible to the sampler — stated as an assertion, not an intention

Ian's reason: identical duplicates are **informative** for coalescent inference (multiplicity bears
on N_e and the coalescent timescale; the tree prior's density depends on the tip count). So the
safety property is: **the history handed to the sampler must have exactly the input taxon set.**
Assert set equality, don't assume it — an off-by-one here silently biases N_e, and this is precisely
the [[hand-maintained-list-drift-class]] shape.

Second-order question the reference flags (INFERENCE): with duplicates collapsed, the
sum-of-pairs objective is **not** multiplied by multiplicity, so the decoder's weighting changes
unless multiplicities are carried as weights. For a *warm start* that is probably acceptable (it is
an initialisation, not the sampled law) — but it should be a recorded choice, not an accident.

### 4.4 Identical-sequence dedup must not collide with the existing duplicate-NAME refusal

`ts/__tests__/cli-init.test.ts:75-85` pins "Duplicate sequence name(s) in input: a" as an **error**.
Dedup collapses identical *sequences*, which is orthogonal to duplicate *names* — the refusal must
survive unchanged.

### 4.5 The sparse-witness divisor bug is LATENT upstream but may be LIVE for us

In the reference, a missing witness is silently skipped while the divisor stays `|S|`
(`:1652-1655`), so the transform **shrinks posteriors toward zero** in proportion to the missing
witness count. Upstream this is latent because the BAliBASE harness uses `select_pairs_full`.
**EvolMoves has `ts/fsa/pair_selection.ts`** — if we feed the transform a subset of pairs, the bug
is live. Either use the full pair set for the transform, or make the divisor the *actual* witness
count. Decide explicitly.

Related representation mismatch: our posteriors are **sparse** (`Map<"i,j", Real>`, threshold 1e-2)
while the reference's consistency is **dense matmuls** and the MEA DP wants a dense `(L_i,L_j)`
matrix. Densifying is O(n²L²) memory. ProbCons itself sparsifies, so this is tractable, but the
composition order (sparsify before or after consistency) is a real design choice.

### 4.6 The three-place default hazard, and a gate-blindness hole to close with the flip

A default flip must move `ts/options-spec.ts:471`, `ts/fsa/pipeline.ts:287` and
`rust/src/bin/evolmoves/args.rs:1618` **together** (Rust's `pipeline.rs:74 pub aligner: Aligner` is
non-`Option`, so the Rust default lives only in clap). If TS flips and clap does not, any native-vs-TS
`init` case omitting `--aligner` diverges — and **the only such case today
(`native-cli-init.test.ts:104`) SKIPS the aligner**, so the inconsistency would land silently. That
is the two-tier-divergence-with-no-witness shape already catalogued in
`doc/findings/gate-blindness-audit-2026-10-27.md`; close it with the flip.

### 4.7 The one genuinely aligner-coupled assertion

`ts/__tests__/fsa-pipeline.test.ts:120` — `expect(result.taus).toBeUndefined()` with the comment
"viterbi-sl does not report FSA per-pair taus." A new default in the FSA/consistency family that
**populates `taus` fails here**. A decoder that leaves `taus` unset passes. This is a design choice
we must make deliberately (the reference computes a per-pair ML τ by Newton-Raphson, so we *will*
have taus available). Also at the same site: `:125` a column-count lower bound, and `:1241` in
`cli.test.ts` pins that codon **tokens** survive (`toMatch(/ATG/)`), so a new aligner must stay
fixed-width-token-aware via `tokenizeFixedWidth`.

### 4.8 ⛔ The reference's own consistency test is a STALE ORACLE — do not port against it

The direct-term-twice change is **recent** (`905e521ae`, "consistency_transform: count the direct
term twice, as ProbCons does", 2026-11-07), and its docstring records that "until 2026-11-07 this
function counted it once… no published number used the transform."
`python/tests/level3_thorough/test_fsa_consistency.py` was last touched by `b140dd291`, which
**pre-dates** that commit: its `_reference_consistency` still does the direct term **once** and
`TestHandComputed3Seq` asserts `(P01 + P02 @ P12ᵀ)/3`. By inspection those assertions contradict
the shipped formula. **The live code is the authority.** (Not verified by running pytest — CPU was
reserved for another agent.)

### 4.9 `bionjHistoryFromAlignedMSA` is a near-verbatim DUPLICATE of the pipeline's no-tree branch

Its own docstring (`ts/fsa/bionj-history.ts:107`) says "mirroring initialAlignmentPipeline, no-tree
branch" (`ts/fsa/pipeline.ts:346-432`). Two copies of steps B/C/D are kept in sync by hand, and it
is the chokepoint for **four** entry points (`mcmc` treeless, `--newick`, `model-finder`,
`calibrate-weights`). Any tree-side warm-start change (§6) must touch **both** — or, better,
de-duplicate them first. This is the same class that produced seven active bugs in one audit.

### 4.10 Three different "default" round counts for consistency — don't conflate

Python signature `n_iters=1`; **both** harness CLIs default to **0 (off)**; the documented,
MUSCLE-matched recommendation is **2**. Use 2 as our default *if* we enable it by default at all,
and record that it is a matched-to-MUSCLE choice rather than a code default.

## 5. Spec / LaTeX

Per Ian (2026-11-09): **document the warm start alongside the consensus finish, in the decoding
section** — the rationale being that they are the same decoding problem and should agree on easy
inputs.

★ **APPROVED (Ian, 2026-11-09): a new quarantined `doc/tex/decoding.tex` under an
[[amendment-waiver]].** So spec sections may be added there without per-change proposals
(approval-as-read), on the waiver's standing conditions: the content lives in that file, `main.tex`
gets only the `\input` line plus minimal forward-reference glue, and **the main body is never
edited**. Precedent to follow exactly: `doc/tex/nn-kernel.tex`, which *references*
`\secref{pluggableattach}` without touching it, and `doc/tex/batch-reattach.tex`.

★ **DRAFTED 2026-11-09: `doc/tex/decoding.tex` exists**, `\input` from `main.tex` after
`\input{batch-reattach}`, with four new `refs.bib` entries (`DoEtAl2005`, `Edgar2004`, `Edgar2022`,
`SokalMichener1958`). **Build verified**: `make` exits 0, the final pdfLaTeX pass reports **0
undefined references and 0 errors**, citations render (`ProbCons [6] and MUSCLE [11, 12]`), and the
section appears in the ToC as appendix O. Two house-style constraints found the hard way and worth
knowing for the next appendix: there is **no `amsthm`**, so a proposition is written as
`\emph{Proposition (...).}` in the style of `main.tex:7454`, not a theorem environment; and local
macros are declared at the top of the appendix file (the `phylodynamics.tex` precedent) so that
`main.tex` needs no edit beyond the `\input`.

Contents authored: (a) the shared objective — expected accuracy, i.e. the summed posterior over
aligned residue pairs — stated **once**, for both call sites; (b) the consistency transform, the
MEA DP, the progressive merge and bipartition refinement, with the monotonicity argument of §4.1
given explicitly **together with the conditions under which it fails** (that is the part a reader
needs and the reference leaves in a docstring); (c) `\sequenceannealing` re-framed as the
alternative decoder — **by reference, since it lives in the main body**; (d) the
warm-start/consensus agreement property stated as a *claim to be tested* (identical on easy
inputs), not an assertion.

⚠ **One deferred reconciliation, recorded so it cannot be forgotten.** The warm start is already
specced in the **main body** — `\secref{warmstart}` (`main.tex:5179`), `\secref{warmstart-fb}`,
`\sequenceannealing` (:5559-5632), `\secref{warmstart-meyer-miklos}` — and that text presents
annealing as *the* warm-start method. While the new decoder is **non-default**, the appendix and the
main body do not conflict: the main body still describes what a default run does. **The conflict
appears at the default flip (W8)**, after which `main.tex` would assert something the code no longer
does — and this project's rule is that when code and LaTeX disagree, *the LaTeX is right*. So the
main-body reconciliation of `\secref{warmstart}` must be **bundled into W8** as an ordinary
proposal-and-approval step, not left to the end-of-programme appendix review. Until then, the
appendix should say plainly which decoder is the default.

## 6. The tree side (RAxML-closeness) — separate phase, named not planned

Distinct from the MSA work and deliberately not interleaved: today the warm-start tree is BioNJ on
TKF92-joint ML pairwise distances, with `profile-nj`'s online NJ tree *discarded*. Getting close to
RAxML means ML branch-length optimisation plus NNI/SPR hill-climbing on the warm-start MSA, scored
by the substitution likelihood. Its metric is RF distance to RAxML on a benchmark, not SP/TC.
⚠ It re-baselines `ts/__tests__/fsa-distance.test.ts`, which carries 9-dp numeric goldens
(`:205`, `:223`) — the one suite that moves if the distance computation changes.

## 7. Open questions for Ian

1. ~~LaTeX route~~ — **ANSWERED 2026-11-09: quarantined `doc/tex/decoding.tex` under an Amendment
   Waiver, approved.** See §5, including the W8-bundled main-body reconciliation.
2. ~~Should an improved aligner be reachable from `mcmc`?~~ — **ANSWERED 2026-11-09: yes, `mcmc`
   should warm-start; the present refusal is a gap.** See §1.1 and W6a.
3. ~~`taus`~~ — **ANSWERED 2026-11-09: expose them; postpone trying to consume them.** So the
   decoder populates `result.taus` with the per-pair τ\* the posterior protocol already computes,
   and **nothing downstream reads them yet** — in particular step B keeps estimating pairwise
   distances from the MSA, and the question of whether it should instead take the
   alignment-marginalised τ\* is explicitly left for later. Two consequences to carry:
   `ts/__tests__/fsa-pipeline.test.ts:120`'s `expect(result.taus).toBeUndefined()` will need
   re-baselining **at the default flip (W8)**, not before, since it asserts about the *default*
   aligner; and τ\* must be exposed in a form a future step-B consumer can use without a rework
   (a full pairwise matrix, not just the pairs the decoder happened to need).
4. ~~Dedup multiplicity weighting~~ — **ANSWERED 2026-11-09: weighted.** ★ **This is now spec, and
   making it mandatory exposed a second site that the question did not mention.** Weighting only
   the profile-profile score is *not enough*: the UPGMA cluster weights must use summed
   multiplicity too, or the collapsed run gets a different guide tree from the uncollapsed one and
   hence a different answer — defeating the point of the weights. Both are now required by
   `\secref{decoding-progressive}` (\eqnref-style: the weighted `decodingprofilescore` and the new
   `decodingupgma`), with the $m_p = 1$ reduction stated explicitly. The appendix also proves what
   the weights buy: the collapse is **argmax-preserving**, because the within-duplicate-group
   contribution is an additive constant under the restoration rule (identical sequences always land
   in the same columns). ⚠ Note the consequence: collapsed and uncollapsed *scores* differ by that
   constant even though their maximisers agree, so any reported expected-accuracy number must say
   which objective it refers to.
5. ~~Consensus-side experiment~~ — **ANSWERED 2026-11-09: low priority, roadmap.** Recorded under
   `doc/plans/roadmap.md` §3.8 as a blocked-on-the-decoder item, with the three-way trade it has to
   measure (objective value vs conservatism vs the joint-structure information lost by summarising
   to pairwise marginals) and an explicit note that the deciding measurement is not yet specified.
6. **Does W6a also imply `mcmc --newick`?** `mcmc` has no `--newick` flag either (only `#=GF NH` or
   BioNJ), which looks like a second instance of the same `init`-vs-`mcmc` capability gap Ian
   identified. Worth confirming it is in scope for the same principle.

## 8. The d3f1 → d2f1 switch (NEW, Ian 2026-11-09)

Separate work item, recorded here because it is what the warm-start posteriors would eventually be
computed under. **d2f1 does not exist in EvolMoves** (confirmed by Ian and by grep — only d3f1
assets: `rust/src/models/mixdom_d3f1.rs`, `ts/io/mixdom-d3f1.ts`). Ian: **retire d3f1 and switch to
d2f1 as the bundled MixDom model**, since d2f1 is emerging as the best MixDom for MSAs.

This is a model-asset swap with real blast radius and deserves its own plan entry rather than being
folded into the decoding work. In particular it will move the `--mixdom` / `--sample-mixdom`
numbers, and the d3f1 wire has a **per-path exch encoding** that exists precisely because TS has two
producers for the same fixed model differing by 1 ULP (see CLAUDE.md's plain-`--mixdom` landmark) —
any d2f1 asset must not reintroduce that. A MixDom pair-HMM posterior producer **does** exist
upstream (`fsa_anneal.py:1143 pairwise_posteriors_mixdom`, same two-pass + Newton structure we
already have), so posteriors-under-MixDom is a port of existing work rather than new science.

## 9. Unresolved from the mapping pass (would need CPU)

- `native-cli-init.test.ts` header says "DEFERRED-BY-NAME (native init): `profile-nj`" yet its loop
  at `:85` includes `profile-nj` and asserts byte-identity. Stale header, or skipped case? It
  determines whether the native tier already covers all three aligners.
  **Answer with:** `npx jest native-cli-init -t 'profile-nj'`.
- Whether `model-finder`'s BioNJ guide tree uses a different distance mode from the warm start (its
  header says "substitution-only ML pairwise distances"), which decides its sensitivity to §6.
  **Answer with:** read `ts/model-finder.ts:200-230` + the distance-mode parameter of
  `bionjHistoryFromAlignedMSA`.
- Per-test-case proof that all 63 tree-bearing native-cli suites pass a tree-bearing `--input` in
  *every* case (the systematic grep found only `native-cli-treeless-bionj`, which is strong but not
  exhaustive evidence).
