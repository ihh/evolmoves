# Parametric substitution models, user alphabets, and a proposal-init layer

**Status:** active (design agreed 2026-07-03). Companion to the EvolBrew reframe
(`doc/archive/evolbrew-execution-plan.md`) — this is the model/alphabet half of "the user shouldn't
have to hand-write a model JSON."

## Motivation

Today `-m <file>` is **mandatory** and the model JSON carries three things at once — the alphabet, the
substitution rate matrix, and the TKF92 indel rates (λ/μ/r). That forces a protein-shaped,
empirical-matrix, upload-a-file workflow that is *wrong* for DNA (nobody uploads an empirical 4×4 —
they use K80 with a ti/tv ratio, or HKY85 with estimated frequencies) and clunky for everyone (indel
rates and κ/π should be settable in the UI, not buried in a file).

The organizing insight: **alphabet is the top-level axis**, and it determines *how* a substitution
model is specified — parametric for DNA/RNA/codon, empirical (bundled) for protein.

## Two cases (this is the crux — don't over-engineer)

The machinery to build a Q from parameters **already exists** (the factor-override substitution
plugins: `goldman-yang` builds a codon Q from ω/κ; `gtr` from exchangeabilities/freqs; `cat` from
profiles), and `tkf92ParamsFromState` already keeps proposal and target **in sync**.

- **Case A — parametric model as BOTH proposal and target (the common case).** HKY85 / K80 / JC69 /
  GTR-DNA are just **new substitution plugins on the `goldman-yang` pattern**: build a Q from (κ, π),
  own the `'substitution-felsenstein'` factor, params fix-or-sample via the machinery already wired
  into the Parameters panel. No file needed — the plugin *constructs* the Q. Architecturally nothing
  new. And they are **thin**: `gtr.ts:buildGtrRateMatrix(exchangeabilities, freqs)` is
  alphabet-agnostic, and `goldman-yang.ts` already has the ti/tv machinery (the `κ` param, the
  multiplicative `codon.kappaSlide`, and the purine/pyrimidine transition classifier). HKY85 =
  GTR with exchangeabilities set to the κ-pattern + freqs; K80 = uniform freqs; JC69 = no free params.

- **Case B — parametric model as PROPOSAL only, target scores differently (CAT, a mixture…).** This
  is the genuinely new piece. The proposal's params are MH-invariant → **not sampled, not "model
  params"** → set once, before the chain, by a **proposal-init layer**:
  - stationary π: empirical residue frequencies from the alignment when the model exposes settable π;
    else uniform; else a prebaked default (LG08);
  - rate knobs (ti/tv): a sensible default, overridable;
  - → baked into a **constant proposal Q**.

## Proposal-ready contract (declared on the descriptor)

A substitution plugin can serve as a **proposal** iff it can produce a fixed Q from
`{uniform | data-fittable | prebaked}` stationary + defaulted/overridable rate params. Not all can
(CAT-as-target is not proposal-ready — its DP profiles are not a fixed Q). So:

- Add to the substitution-plugin descriptor: `proposalReady?: boolean` + `buildProposalQ(ctx)` where
  `ctx = { alphabet, alignment (for the π heuristic), overrides (ti/tv…) }`.
- Mark proposal-ready: the nucleotide models, **ECM / KGH07** (bundled empirical codon — fixed Q, no
  fitting), LG08 (prebaked protein default).
- **Auto-pick per alphabet** (override-able): DNA/RNA → HKY-with-data-freqs; protein → LG08; codon →
  ECM (KGH07). When the target is proposal-ready, proposal = target (in sync, Case A). When it is
  not, the auto-picked stand-in is used and configured in the Sampler section.

## The alignment-based init pass (the seam)

The default warm-start is a **separate `init` pipeline** — `--aligner viterbi-sl` (default): Viterbi +
single-linkage → implied MSA → distances + BioNJ tree → Fitch parsimony for ancestral presence/absence
→ a complete `History`. Whether the alignment came from `init` or the user, by the time the `mcmc`
setup reaches `initialHistory` (`cli/evolmoves.ts:1051`) the alignment is in hand.

**That `initialHistory` point — post-alignment, pre-chain — is the seam.** There is no existing
param-init pass, so build it as an **extensible alignment-based init pass**, not a one-off:
- first initializer: **proposal-Q** (sets `config.params.sub` to the baked proposal Q);
- room for the ones Ian named: **estimate ti/tv from the alignment**, **fit a gamma α over site
  rates**, **per-site rate categories** — each an initializer that reads the loaded alignment and
  seeds either a proposal-fixed param or a *sampled* param's starting value.
- Shared "heuristic-init facility": π-from-frequencies etc. is used both by proposal-init and by
  warm-starting sampled target params.

Once this exists, `-m` becomes **optional** (alphabet + proposal Q + indel come from the UX/presets).

## Alphabet system

- **`parseAlphabet(input): Alphabet`** — new, in `ts/sequence.ts` (browser-safe, **shared by CLI and
  UI**). Rule: an **unescaped comma** ⇒ a comma-separated **token** list (`\,` escapes a literal
  comma inside a token, e.g. prefix-code / codon alphabets); otherwise **one character per token**.
  Then `validatePrefixCode`.
- **Presets** DNA (`ACGT`), RNA (`ACGU`), protein (20 aa), codons (61/64 tokens) are just canned
  inputs through the same parser.
- **Nucleotide models have DNA and RNA variants** — same math, the alphabet carries T-vs-U.
- UI: a selector for the presets **plus a textbox** for a custom alphabet (which uses `parseAlphabet`).

## UI mapping (onto the Model-vs-Sampler reframe)

- **Model / target section:** alphabet selector → per-alphabet substitution-model menu; the chosen
  model's params (κ, π, ω) are **fix/sample** (they move the posterior). λ/μ/r fields here too.
- **Sampler / proposal section:** the proposal-init. Target proposal-ready → "proposal = target"
  (tied). Not proposal-ready → pick/confirm the auto-picked stand-in and set its **MH-invariant** knob
  (ti/tv), stationary auto-fit from data — never sampled.
- `-m <file>` demoted to an "advanced: custom matrix" path.

## Phasing

1. **Foundation:** `parseAlphabet` + escaping + presets, with tests; wire into the CLI's alphabet
   handling (shared).
2. **Nucleotide plugin:** thin, over GTR + goldman-yang's κ machinery; DNA/RNA. Fix/sample κ, π.
3. **Proposal-ready contract:** descriptor fields + `buildProposalQ`; mark ECM/LG08/nucleotide; the
   per-alphabet auto-pick.
4. **Alignment-based init pass** at the `initialHistory` seam: proposal-Q first, extensible; make
   `-m` optional.
5. **UI:** alphabet selector (presets + custom textbox), per-alphabet model menu, Model-section
   κ/π/ω fix-sample, Sampler-section proposal stand-in + ti/tv, λ/μ/r fields.

Build **DNA-first** as the first vertical slice (the most-broken case today).

## Current status / handoff (2026-07-03)

**Branch `evolbrew-param-sampling`, PR #21** (open) holds the EvolBrew web-UI reframe + logo + **Phases
1–5 of this feature**. `-m` is now OPTIONAL; the full fast suite is green (1928 tests, no regression).

- ✅ **Phase 1** — `parseAlphabet` + `ALPHABET_PRESETS` in `ts/sequence.ts` (protein = PAML order). `sequence.test.ts`.
- ✅ **Phase 2** — `ts/substmodels/nucleotide.ts` (JC69/K80/HKY85, DNA/RNA), goldman-yang pattern. `nucleotide.test.ts`.
- ✅ **Phase 3** — `ts/proposal-models.ts`: `alphabetKind`, proposal-ready contract, `proposalModelRegistry`
  (HKY85/GY94/WAG auto-picks), `autoPickProposalModel`. `proposal-models.test.ts`.
- ✅ **Phase 4a** — `ts/warm-init.ts`: `observedResidueFrequencies` + `resolveProposalQ` (9 tests). Built by
  an isolated agent, integrated.
- ✅ **Phase 4b** — `-m` is OPTIONAL: `--alphabet <preset|custom>` + `--subst-model <name>` (`options-spec.ts`);
  `buildModellessParams`/`resolveAlphabet` in `cli/evolmoves.ts` build the alphabet + a constant proposal Q
  (auto-picked built-in, uniform π for now) + default indel rates. Manifest `modelAbsPath` now nullable.
  Verified end-to-end (protein/WAG, DNA/HKY, custom, forced/invalid `--subst-model`); fast suite green.
- ✅ **Phase 5** — EvolBrew Alphabet picker (`web/src/App.tsx` Files panel, shown when Model JSON is blank):
  preset/custom alphabet + substitution-model dropdown → the manifest emits `--alphabet`/`--subst-model`
  (`ts/evolbrew/manifest-builder.ts`, `modelPath` optional). Verified UI-manifest → `evolmoves launch` runs.

**Deferred increments (named, not dropped):** (1) data-fit equilibrium — call `warm-init.resolveProposalQ`
in the CLI init pass (after `initialHistory`) so the proposal π comes from the alignment, not uniform; the
reorder is the only reason it's not in 4b v1. (2) Model-section κ/π/ω fix-sample + λ/μ/r fields in the UI
(the "parameters — what to sample" side of the reframe, over the actual sampled coordinates). (3) ECM/LG
bundled matrices as extra `--subst-model` options.

**NN-kernel safety (checked):** Phase 4 sets the proposal SUBSTITUTION Q at setup via the existing
single-`config.params` sync (`tkf92ParamsFromState`) — it does **not** edit `mcmc-runner.ts` / `priors.ts`
/ `nn-*.ts`. Only incidental, different-region touches in `cli/evolmoves.ts` (model-loading ~87/961/1051
vs NN's nn-log logger ~667–715/1966) and `options-spec.ts` (model flag L62 vs `--nn-log-trajectories`
L77). Mechanically mergeable; no coordination needed. (Distinct from the dropped proposal-PARAM fork,
which *would* have edited the mcmc-runner proposal path.)

**Also open / deferred, unrelated:** the CLI reframe (help-group reorg + additive `--subst-model`/
`--indel-model` selectors) on branch `evolbrew-cli-reframe` (empty, just created). Dev server runs on
`:5173` (`npm run dev --host`, no-cache) for mobile testing; the logo diagnostic was removed.

## Non-goals / deferred

- Re-deriving κ under moving alignments for the estimate-from-alignment init (v1 estimators may use
  the warm-start MSA as-is).
- The general warm-init family beyond proposal-Q (ti/tv estimate, gamma fit, site-rate categories) is
  *accommodated by the seam* but implemented incrementally.
