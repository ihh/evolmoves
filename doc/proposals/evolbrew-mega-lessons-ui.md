# EvolBrew UI — lessons from MEGA

**Status: OPEN design proposal.** Nothing here is implemented. Written 2026-09-20 in response to
"consider the interface to MEGA; how could we make the EvolBrew.org UI more user friendly".

MEGA (Molecular Evolutionary Genetics Analysis; Kumar/Stecher/Tamura) is the most-used phylogenetics
GUI in biology — tens of thousands of citations, largely from people who are **not** phylogeneticists.
That is the population EvolBrew is trying to reach, so MEGA is the right comparator. BEAUti (which
EvolBrew was explicitly modelled on — see `web/src/App.tsx:2`) is the right comparator for *expressive
power*; MEGA is the right comparator for *approachability*. The two goals are not in conflict, but we
have so far optimised the first.

---

## 1. What MEGA actually does well

Stripped of its Windows-era chrome, MEGA makes eight design moves:

1. **The menu is a list of QUESTIONS, not a list of models.** The toolbar reads ALIGN · MODELS ·
   PHYLOGENY · SELECTION · RATES · CLOCKS · TIMETREE, and the items under them read
   "Construct/Test Maximum Likelihood Tree", "Estimate Selection for each Codon", "Compute Timetree".
   The user's intent is the entry point; the model configuration is downstream of it.
2. **Data first, and the app knows what you loaded.** Nothing is enabled until a data file is active.
   Once it is, the title bar and Data Explorer permanently show *what* it is — taxa, sites, alphabet,
   translated view — and analysis menus grey out where the data can't support them.
3. **"Find Best DNA/Protein Model" is a first-class menu item whose ANSWER FEEDS THE NEXT ANALYSIS.**
   You run it, you read the ranked AIC/BIC table, you pick the winner, you proceed. Model selection is
   a *workflow step*, not a separate program.
4. **Analysis Preferences: one two-column table, per-row help, per-row default, irrelevant rows hidden.**
   The help is visible, not hover-only. Rows appear/disappear by dependency (no "Gamma parameter" row
   unless the rate model is Gamma). One green Compute button at the bottom.
5. **The `.mao` analysis-options file + MEGA-CC.** Settings are a saveable, loadable, re-runnable
   artifact, and the headless CLI consumes exactly that file. Round-trip, both directions.
6. **The Caption Expert.** MEGA writes the publication-ready methods paragraph for you —
   *"The evolutionary history was inferred using the Maximum Likelihood method and the Tamura-Nei
   model [1]. A discrete Gamma distribution was used to model rate differences (5 categories)…
   Evolutionary analyses were conducted in MEGA11 [2]."* — plus the numbered reference list. For a
   working biologist this is arguably MEGA's single most-loved feature.
7. **Explorers, not dumps.** Tree Explorer (re-root, flip, collapse, ladderize, circular/radial, toggle
   branch lengths + support, export image) and Alignment Explorer (coloured residues, translated view,
   variable-site highlighting, site ruler). The output is something you *manipulate*, not a file you
   download and open elsewhere.
8. **Progress you can watch and stop**, with the analysis parameters restated while it runs.

---

## 2. Where EvolBrew stands today

Grounded in the current code, not impressions:

| MEGA move | EvolBrew today | Gap |
|---|---|---|
| 1. Questions, not models | `App.tsx` build view = Inputs · Substitution · Indel · Trees · Compositional · Sampler · MCMC · manifest. This is the **model factorisation ontology** — correct, expressive, and exactly the mental model a newcomer lacks. | **Large.** No task-level entry point. (The goal/intent idea already exists one level down, in `MovesSection.tsx`'s sampler presets — the pattern is proven, just not applied at analysis level.) |
| 2. Data first | `InputsPanel` is the first panel and worked examples load in one click (`examples.ts` — primate mtDNA, globins). But a manifest builds fine with a placeholder `INPUT.stk`, and there is no persistent "what is loaded" strip. | Medium |
| 3. Find best model | `ts/model-finder.ts` **exists, is pure and browser-safe** (imports checked: no node builtins) and does exactly ModelFinder/jModelTest: JC/K80/HKY/GTR + LG/WAG/JTT/Dayhoff × {base,+G,+I,+I+G}, ranked by AIC/AICc/BIC on a shared BioNJ tree. It is **CLI-only** — not exported from `ts/browser.ts`, not reachable from the web app. | **Large, and cheapest to close.** |
| 4. Visible per-option help | `OptionField.tsx` + `ui.tsx` put `spec.help` and `descriptor.description` in `title=` attributes only. Hover-only: invisible on touch, unsearchable, can't carry a link. | Medium |
| 5. Settings round-trip | `ManifestPanel.tsx` is **download-only**. `evolmoves launch manifest.json` closes the loop for the CLI, but a manifest cannot be loaded *back into the UI*. | Medium |
| 6. Methods paragraph | Nothing. But the raw material is all present: `PluginDescriptor.doc` already carries a Markdown blurb with a hyperlinked DOI citation (`ts/plugin-registry.ts:156`), plus `displayName`, `parameters`, and the run summary. | **Large value, small cost.** |
| 7. Explorers | `ConsensusTreeView` (static SVG) and `ConfidenceMsa` (static, support-coloured). A genuinely good **interactive** MSA viewer — react-msaview, hover-linked to NGL 3-D — already ships, but only *inside* the opt-in structure panel (`structure/LinkedMsaStructureView.tsx`). | Medium |
| 8. Progress | Good. Run/Stop/"Run N more"/Reset, live dashboard, per-class ESS guidance (`panels/ess-guidance.ts`). | Small |

EvolBrew is also **better** than MEGA in ways worth leaning on, not hiding: a byte-exact reproducible
manifest, bit-exact checkpoint/resume, joint alignment+tree uncertainty (MEGA fixes the alignment), and
the ledger's verifiable provenance. MEGA has nothing comparable. The UI should sell this.

---

## 3. Recommendations, in priority order

Priority = (value to a non-specialist) ÷ (implementation cost). Each names its files and its gate,
following the repo's usual discipline: a declarative data table + one generic consumer + a test that
pins the invariant.

### M1 — "Find the best model for my data", in the browser · **S** · highest ratio
The MEGA workflow users already know, using code we already have and have already validated.

- Export `modelFinder` / `renderModelFinder` from `ts/browser.ts` (import closure is already pure).
- Run it in the existing sampler Worker (new message kind in `sampler-protocol.ts` /
  `sampler.worker.ts`) so the UI doesn't block on the coordinate-golden sweep.
- New control at the top of `SubstitutionPanel.tsx`: **"Find the best model for my data"**, enabled
  once an alignment is parsed. Shows the ranked table (model · scheme · lnL · k · AIC/BIC · ΔIC) and an
  **Apply winner** button that sets the alphabet, the substitution model, and the +Γ/+I compositional
  toggles — i.e. it *drives the panels*, like MEGA hands its winner to the next analysis.
- `--partition` already supports per-partition selection; surface it later, not in v1.
- **Gate:** a web unit test that applying a known winner hint produces the expected
  `activePlugins`/`optValues`, and that the resulting manifest still validates.

### M2 — The Caption Expert: an auto-written methods paragraph + reference list · **S/M** · highest delight
The feature biologists thank MEGA for, and we have the metadata.

- New **pure, browser-safe** `ts/evolbrew/methods-caption.ts`: `(activeDescriptors, optionValues,
  runSummary) → { prose, references }`. Prose assembled from a small declarative sentence table keyed
  by `PluginCategory` (tree prior → "A {displayName} tree prior was used"; substitution factor; clock;
  indel model; then chain length, burn-in, achieved ESS, EvolMoves version + git SHA).
- Citations: `PluginDescriptor.doc` already carries hyperlinked DOIs. Add an optional structured
  `citation?: { bibKey, text, doi }` (back-compatible) populated from `doc/tex/refs.bib`, so the same
  function can emit a **BibTeX block** alongside the prose.
- Rendered in `ResultsView.tsx` as a "Methods" panel with **Copy** and **Download .bib**; emitted by
  the CLI too as `<output>.methods.txt` (same pure function — one source of truth).
- Because it reports what *actually ran*, it doubles as a plain-language audit of the manifest.
- **Gate:** snapshot tests over a few canonical configs; an assertion that every active descriptor
  contributes at least one sentence (so a new plugin can't silently vanish from the methods).

### M3 — Goal-first entry: "What do you want to find out?" · **M** · largest comprehension win
MEGA's move 1, applied over — not instead of — the expert panels.

- New declarative `web/src/goals.ts`: a table of 6–8 goals, each = `{ id, question, blurb,
  activePlugins[], optionValues{}, requiresAlphabet? }`. Candidates, all already shipped in the kernel:
  *Align sequences and build a tree with uncertainty* (default) · *Measure per-site conservation*
  (Rate4Site) · *Find sites under positive selection* (codon site-ω) · *Find lineages under selection*
  (branch-site ω) · *Date a tree with a molecular clock* (time-tree + coalescent + clock) · *Estimate
  R_e(t) from dated genomes* (BDSKY) · *Reconstruct ancestral sequences* · *Estimate where a lineage
  travelled* (MASCO/Lemey).
- Rendered as a card strip above the config columns in `App.tsx`. Picking one sets the selection and
  **scrolls to the panels with those choices already made**, with a one-line "you chose X; change
  anything below". The expert grid is never hidden — this is a preset layer, not a wizard cage.
- **Gate (load-bearing):** a test that every goal's plugin set passes `validateComposition` and builds
  a manifest — so a goal card can never offer a combination the kernel refuses. Same discipline as the
  sampler-preset pin in `web/src/__tests__/config-flags.test.ts`.

### M4 — Data first, and say what's loaded · **S**
- A persistent **dataset strip** under the header once an alignment parses: name · *n* sequences ·
  *n* columns · detected alphabet · gap fraction · flagged problems (duplicate names, non-alphabet
  characters with taxon+site named, rows of unequal length, a single sequence). `useInputSources`
  already holds the parse result; this is presentation over existing data.
- Until data is present, dim the model panels with one line — *"Load or paste an alignment to
  configure an analysis"* — and keep the manifest download disabled (it already is).
- MEGA-style domain-language errors: *"Sequence `HBB_HUMAN` has character `X` at site 412, which is not
  in the protein alphabet"*, not a builder throw. Extends the existing `humanizeManifestError` pass in
  `ManifestPanel.tsx` — which is already the right mechanism, just applied to one error class.

### M5 — Settings round-trip (our `.mao`) · **S/M**
- Inverse of `buildRunManifest`: `manifestToBuilderConfig(manifest) → BuilderConfig` in
  `ts/evolbrew/manifest-builder.ts`; **Load settings** control in `ManifestPanel.tsx` (paste or upload)
  that rehydrates every panel.
- Then, nearly free: a **shareable config URL** (compressed config in the location hash) — "here's the
  exact analysis I ran" as a link, which is how a lab actually transfers a method between people.
- **Gate:** round-trip property test — `build → parse → build` is byte-identical for every worked
  example and every goal preset. Cheap, and it pins the two directions together forever.

### M6 — Help that is visible, not hover-only · **S**
- Replace `title=` with a persistent **"?" disclosure** per option and per plugin, rendering
  `spec.help` / `descriptor.doc` (already Markdown-with-links via `ui.tsx:Markdown`), the default, and
  the valid range. MEGA's per-row help, minus the modal.
- Add a small **glossary** for the words a newcomer stumbles on (posterior, ESS, burn-in, clade support,
  thinning, indel model), linked from the terms themselves.
- Note this *raises the stakes* on the existing CLAUDE.md rule that `options-spec.ts` `help:` strings
  stay user-facing (no `F2.x`, no `\secref`, no file paths) — the web UI would now display them
  prominently rather than on hover. Worth a lint test asserting no `help:` string matches
  `/F\d\.\d|\\secref|\.ts\b/`.

### M7 — Explorers: promote what we already built · **S/M**
- Make the linked **react-msaview** viewer the default consensus-alignment view in `ResultsView`, not
  something reachable only via the structure panel. It is already lazy-chunked and verified absent from
  the entry bundle, so the cost is wiring, not weight. The structure panel stays the optional extra.
- Give `ConsensusTreeView` MEGA's Tree Explorer verbs: re-root, ladderize, collapse clades below a
  support threshold, toggle branch lengths / support labels, and **export SVG + PNG**.
- Add image export to the MSA and trace plots too. Users need figures; every export they can't do in
  the app is a reason to leave it.
- Frame support values in familiar terms: *"posterior clade support — like a bootstrap value, but a
  genuine probability"*. A copy change with an outsized comprehension payoff.

### M8 — Effort in plain language, not iterations · **S/M**
- `MCMCPanel` currently asks for "Chain length (iterations)" and advises 10⁶+. That is a number a
  newcomer cannot choose. Offer three named modes — **Quick look** · **Standard** · **Publication** —
  mapped to iterations or to the kernel's existing `--target-ess`, with the raw fields still available
  under "Advanced" (the BEAUti user loses nothing).
- Show a live **ETA** from measured ms/iter, and let the existing per-class ESS guidance
  (`ess-guidance.ts`) answer "is it done yet?" in words: *"topology is still mixing — run more"*.
- This is the analogue of MEGA's "500 bootstrap replicates": a defensible default the user can name.

### M9 — Lead with what MEGA can't do · **S**
A "Reproducibility receipt" card in Results: the manifest hash, EvolMoves version + git SHA, seed,
backend (CPU/WASM vs GPU), and the one-line CLI that reproduces the run byte-for-byte — plus the ledger
block if the run was contributed. MEGA users have no equivalent; this is the reason to switch, and it
currently isn't stated anywhere in the UI.

---

## 4. What NOT to copy from MEGA

- **Modal, blocking preference dialogs.** EvolBrew's live-updating panels + live manifest preview are
  better; keep them.
- **A separate bespoke explorer window per output type.** Our registry-driven `OutputType` → renderer
  plumbing (`ts/output-renderers.ts`) is the better generalisation — one renderer per output *kind*,
  not per plugin.
- **Fixed-alignment thinking.** MEGA's ALIGN-then-PHYLOGENY split hard-codes the assumption that the
  alignment is known. EvolBrew's whole point is that it isn't. The goal cards must not re-impose that
  split — "align, then tree" should read as *one* analysis with joint uncertainty. (`--electric-monk`
  is the deliberate exception, for users who want BEAST-like fixed-alignment behaviour.)
- **Hiding the expert surface.** Every recommendation above is additive. BEAUti-parity is a feature.

---

## 5. Suggested sequencing

1. **M1** (find best model) — biggest ratio, code already exists and is validated.
2. **M2** (methods caption) — biggest delight per line of code.
3. **M4** (data-first strip + domain errors) — makes the first 60 seconds work.
4. **M3** (goal cards) — the structural change; do it after M1/M2/M4 so the cards can point at a UI
   that already rewards arriving.
5. **M6**, **M5**, **M7**, **M8**, **M9** as capacity allows.

M1, M2, M4 and M6 are each a few hundred lines and independently shippable. M3 is the one that changes
the app's shape, and it is worth doing only with the `validateComposition` gate that keeps its presets
honest.
