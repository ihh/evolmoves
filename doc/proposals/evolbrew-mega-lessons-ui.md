# The EvolMoves analysis ladder, and EvolBrew UI lessons from MEGA

**Status: OPEN design proposal.** Nothing here is implemented.
Written 2026-09-20; **substantially revised 2026-09-26** after Ian's correction (below).

---

## 0. The organizing idea (Ian, 2026-09-26)

The first draft of this proposal argued that MEGA's ALIGN → PHYLOGENY split should not be copied,
because it hard-codes the assumption that the alignment is known — the assumption EvolMoves exists to
drop. **That was wrong, and the corrected framing is stronger:**

> There is a role for limited Maximum Likelihood functionality in EvolMoves, for warm starts and quick
> answers. MCMC should also expose a substitution-only mode (like BEAST/MrBayes) for speed. We should
> not be forcing the user into the slow MCMC pathway for purist reasons. Rather, the EvolMoves selling
> point should be that it provides **a continuum of approaches from quick to rigorous, that use the same
> common modeling framework, so quick answers can be compared systematically to rigorous ones.**

This reframes everything below. The product is not "the rigorous tool that also has a friendly UI"; it
is **a ladder of methods sharing one model definition, one likelihood, and one manifest** — so that the
question *"was the quick answer good enough for my data?"* becomes something the tool answers
empirically, on the user's own dataset, instead of something the user has to take on faith.

Nobody else can offer that. MEGA/IQ-TREE/RAxML give you the fast rungs and stop. BEAST/MrBayes give you
the rigorous rungs and have no fast mode under the same model. Cross-tool comparison is confounded
because the model definitions genuinely differ. Within EvolMoves the model definitions are *identical
objects* — the same `PluginDescriptor`s, the same `computeLogSub`, the same `History`.

---

## 1. The ladder — what is already shipped

Most of it. Auditing the repo, only one rung is actually missing:

| Rung | What it does | Cost | Status |
|---|---|---|---|
| **L0 · Align** | Sequence annealing → MSA, then BioNJ tree, then Fitch ancestral presence. `ts/fsa/pipeline.ts` (+ `bionj.ts`, `profile_nj.ts`, `amap.ts`, `fitch.ts`). | ms–s | **SHIPPED** — but only as an *internal warm-start step* for unaligned input. Not offered as a product. |
| **L1 · Choose a model** | ML model selection: JC/K80/HKY/GTR + LG/WAG/JTT/Dayhoff × {base,+G,+I,+I+G}, ranked by AIC/AICc/BIC. Continuous params (κ, 5 GTR exchangeabilities, Γ α, p_inv, a global tree-length scale) maximised by coordinate-wise golden-section on one shared BioNJ tree. `ts/model-finder.ts`. | s | **SHIPPED** — pure/browser-safe, but **CLI-only** (not exported from `ts/browser.ts`). |
| **L2 · ML point estimate** | Per-branch ML branch lengths + NNI hill-climbing on a fixed MSA. The RAxML/IQ-TREE rung — and, in the variant that matters most here, **scored under TKF92 rather than Felsenstein alone**. | s–min | **THE ONE REAL GAP.** Already anticipated on the roadmap (the Dollo entry's closing line). See §2. |
| **L3 · Substitution-only MCMC** | Fixed alignment, gaps as missing data, indel likelihood off ⇒ pure Felsenstein; tree topology, branch lengths and substitution parameters still sampled. The BEAST/MrBayes rung. `--electric-monk` (`ts/substmodels/electric-monk.ts`). | min | **SHIPPED.** Measured **≈3.2× faster per iteration** at L=159 (102 vs 327 ms/iter), and it is a **complexity-class** win — O(L) column-wise Felsenstein per iteration vs the joint sampler's O(L²) pairwise Forward DP — so the ratio grows ~O(L) with sequence length. |
| **L4 · Joint MCMC** | Alignment and tree co-sampled; indel model on. The default, and the thing only EvolMoves does. | min–hr | **SHIPPED.** |

Two further assets that make the ladder cheap to build:

- **ML optimisation machinery already exists** — `ts/fsa/newton.ts` + `derivatives.ts` do Newton-Raphson
  in log-space with *closed-form analytic derivatives*, verified to ~1e-10 against JAX autodiff and
  better-behaved than autodiff at λ=μ. That is for the FSA τ-objective, not the Felsenstein tree
  likelihood, but the numerics pattern and its validation discipline transfer directly.
- **Warm-start chaining is the natural composition.** L0 → L1 → L2 → L3 → L4, each rung seeding the
  next, is already how `calibrate-weights` and `warm-init-input` build their fixtures. The manifest's
  run-identity fingerprint (F4.6) gives each rung a provenance record for free.

**So the corrected picture is not "add an ALIGN→PHYLOGENY path". It is: we already built four of the
five rungs and then hid three of them.** L0 is buried as an implementation detail, L1 is CLI-only, and
L3 is filed in the UI under Indel models as *"Fixed alignment"* — a correct label, but one that reads as
a modelling choice, so no user encounters it as *"the fast mode"*.

---

## 2. The one missing rung: L2, an ML point estimate · **M**

Scope it tightly. This is not a competitor to RAxML; it is the warm-start-and-quick-answer rung.

**Two variants, and the second is the one that matters for the ladder.**

- **L2a · Felsenstein-scored.** Fixed alignment, gaps as missing data, maximise lnL over per-branch
  lengths (coordinate ascent) and topology (NNI hill-climbing until no NNI improves lnL). This is the
  classic RAxML/IQ-TREE rung, and it is the exact point estimate corresponding to **L3** — same
  likelihood, same treatment of gaps, so L2a → L3 is a clean "point estimate vs posterior" pair.
- **L2b · TKF92-scored.** The same search, but each candidate tree scored under the **full TKF92
  target** — the indel likelihood on, the MSA held fixed. *(Ian already anticipated this: the Dollo
  roadmap entry, `doc/plans/roadmap.md`, closes with "also relevant to a fixed-MSA, TKF92-scored
  RAxML-style tree search, where the presence reconstruction defines the objective.")*

**L2b is what makes the ladder's central comparison exact rather than approximate.** L2a and L4
maximise/sample *different* objectives, so "where does the ML tree sit in the posterior?" is a
cross-model statement needing care. L2b and L4 share **one objective** — the same
`makeTKFLogLikelihoodComponents`, the same `History` — so the ML point estimate and the posterior mode
are estimates of the same thing, and the comparison in §3 becomes a statement about *Monte-Carlo and
search error*, not about model mismatch. That is precisely the "same common modeling framework" claim,
made cashable. It is also, as far as I can tell, a method no other tool implements.

**The Dollo dependency is load-bearing for L2b, not incidental.** With the MSA fixed, TKF92 scores a
*history*, which requires internal-node residue presence per column. The warm start currently imputes
that with Fitch (`ts/fsa/fitch.ts:fitchPresence`), and Fitch permits regain — so a column with residues
in two distant leaves can come back as two independent insertions, making the objective disagree with
the input MSA's own homology statement. **For L2b the presence rule *is* part of the objective**, so
the Dollo work is a prerequisite, not a nicety: the tree search would otherwise be optimising a
quantity that silently re-interprets the user's alignment. Sequencing follows: Dollo first, then L2b.

**What L2 reuses:** `precomputeFelsensteinParams` / `ColumnLogProb` (L2a) and
`makeTKFLogLikelihoodComponents` (L2b) — the same likelihoods L3/L4 score; the `goldenMin` 1-D
optimiser already in `model-finder.ts` (currently private — export it); and the canonical-order
`enumerateNNIMoves`.

**One real constraint, worth naming now:** `enumerateNNIMoves` lives in `ts/mcmc-runner.ts`, which is
**not** browser-safe (explicitly excluded from the `ts/browser.ts` import closure). For L2 to run in
EvolBrew, factor the pure enumeration into a browser-safe module and have `mcmc-runner` re-export it.
The canonical sorted order must be preserved exactly — it is load-bearing for checkpoint/resume
bit-identicality ([[checkpoint-resume-safety-class]]) — so the gate is the existing trajectory goldens
(`attachment-proposal-bit-identical`) staying byte-identical across the move.

**Gates:** (i) on simulated data with a known tree, the ML topology recovers truth; (ii) hill-climbing
is monotone — the objective never decreases across an accepted NNI (cheap, strong); (iii) the ML score,
computed through the *same* likelihood function the MCMC uses, is ≥ that of the BioNJ starting tree;
(iv) for L2b specifically, the score of a given (tree, fixed MSA, presence) triple is **bit-identical**
to what L4 reports for that same history — the pin that keeps "one objective" true rather than
aspirational; (v) goldens pinning the optimiser's output on a fixed fixture.

**Deferred, named:** SPR-level search; ML optimisation of the indel parameters themselves (λ, μ, r)
alongside the tree; bootstrap support; ML-optimised base frequencies.

## 3. The payoff: the ladder report

This is the piece that turns a menu of speed tiers into a scientific claim, and it is what I would build
first after L2 exists.

Because every rung scores through the same likelihood and carries the same `History`, EvolMoves can run
two or more rungs on **one manifest** and report what changed:

- **Topology.** RF / quartet distance between the L2 ML tree and the L4 MCC tree. Per-clade: does the ML
  tree contain this clade, and what posterior support did it get?
- **Where the point estimate sits.** Score the L2 ML tree *under the L4 target density* and report its
  position in the posterior — is it inside the 95% credible set, and with what posterior probability?
  This is the direct, quantitative answer to *"was the quick answer good enough?"*, on this dataset.
  With **L2b** (§2) this is exact: the ML search and the MCMC optimise and sample the *same* objective,
  so the gap between them is search-and-Monte-Carlo error, not model mismatch. With L2a it is still
  informative but must be read as a cross-model comparison.
- **How much the alignment mattered.** Fraction of the fixed input alignment's columns recovered in the
  L4 MEA consensus, and the per-column support of those that were not. This measures EvolMoves' central
  scientific claim on the user's own data rather than asserting it.
- **L3 vs L4 as a controlled experiment.** Same data, same substitution model, same tree moves — the
  *only* difference is whether the alignment is held fixed and the indel likelihood switched off. That
  isolates the contribution of alignment uncertainty exactly. No other tool can run both arms.

**State the comparison honestly, in the report itself.** L2 maximises a likelihood; L3 and L4 sample
posteriors — and L3's posterior is **not** a marginal of L4's. `--electric-monk` *ignores* indel
information (gaps → missing data, `logIndel ≡ 0`) rather than marginalising it, so L3 and L4 are
different models, not two approximations of one. That is a feature for the comparison — the gap between
them is a *model* difference you can point at and interpret — but the report must say so, or it invites
exactly the misreading the repo's rigor exists to prevent. Same for L2: fixed-alignment ML inherits the
alignment's errors and reports no uncertainty. The ladder's value is that it lets you *measure* that
instead of arguing about it.

---

## 4. Desktop: EvolBrew offline, on the native engine

**Ian, 2026-09-26:** *"EvolBrew should be runnable offline with Electron. We are currently porting all
the TypeScript to Rust; it would be great if the desktop version could run the Rust natively rather
than via WASM, for performance, though I do not know if that is possible."*

**Yes, it is possible, and the cleanest route needs no new engine work** — only a packaging step on
top of a rung the Rust port is already committed to delivering.

> **Scope note.** This section deliberately adds nothing to `doc/plans/rust-port.md`, which is being
> executed on another branch. It states what the desktop build would *consume* from that plan, and
> nothing about how the plan should be carried out. Where it names a constraint the engine would have
> to satisfy, that is a request to be negotiated with that work, not a decision taken here.

### 4.1 Don't use an in-process native addon

`rust-port.md` §4.1 already considered a **napi-rs Node addon** (its option B) and rejected it: the
per-call FFI cost is about the same as WASM, so the kernel-boundary costs remain, and the browser gains
nothing. That reasoning holds for Electron too, and the objection is decisive at the *per-kernel-call*
granularity the addon implies.

### 4.2 Use the native binary as a sidecar process

The objection above dissolves if the boundary is crossed **once per run** instead of once per kernel
call. Electron spawns the P3 native binary as a child process, and:

- **Both halves of the protocol already exist.** The *run* contract is
  *"emit `manifest.json`, run `evolmoves launch manifest.json`"* — the reproducibility unit, already
  the CLI's input. The *runtime* contract is `web/src/sampler-protocol.ts`, the typed
  `ToWorker`/`FromWorker` message union the UI has always used to talk to its Web Worker. The UI has
  never called the kernel directly, so web and desktop differ only in what sits behind that boundary:
  a Worker running WASM, or IPC to the native sidecar. Every panel above `useSampler` is untouched.
  **Under the all-Rust engine (Ian, 2026-09-26 — all MCMC orchestration in Rust, only the web UI stays
  TypeScript) that protocol becomes the engine's public API**, which is why
  `doc/plans/desktop-native-engine-requirements.md` asks for it to be generated from the Rust types
  rather than hand-maintained on both sides.
- **Nothing couples to Electron's ABI.** No rebuild per Electron upgrade, no V8/Node version matrix —
  a plain executable.
- **Crash and memory isolation.** A long run that panics or exhausts memory does not take the window
  with it. For overnight L4 runs this is not a nicety.
- **Threads and native GPU come for free**, since the sidecar is an ordinary native process and is not
  confined by the renderer's sandbox — so `rust-port.md` §7.3's native-only GPU capabilities (larger
  buffers, push constants, f64 on Vulkan/DX12, timestamp queries, subgroups) are reachable on the
  desktop while the renderer's own WebGPU is left to do visualisation only.
- **It is not new work.** The binary is already P3's deliverable; the desktop app is its first GUI
  consumer.

The **bundled WASM engine stays shipped as the fallback**, selected per run: `rust-port.md` §4.3's
`nativeSupported` plugin flag gives the clean refusal, which the desktop can turn into a graceful
degrade — *"this model isn't in the native engine yet; running on the portable engine (slower)"*. The
answer does not change, only the speed, because the two builds are held bit-identical.

### 4.3 What "native" is actually worth here

`rust-port.md` §3 estimates **1.2–2×** for native over WASM (AVX2/NEON versus `simd128`, no WASM bounds
checks, native threads), *on top of* the larger win from moving the move loop out of TypeScript. Both
multiply against the ladder: the rung a user can afford shifts down, so L4 on a real dataset becomes an
overnight desktop job rather than something they never attempt.

### 4.4 Offline is nearly free today — the audit

Every runtime asset is already local: `registry.json` and the PhyloPic assets load from `BASE_URL`, the
worked examples are embedded verbatim in `examples.ts`, and the WASM is bundled. The only network
dependencies are **already opt-in**:

| Dependency | Used by | Offline behaviour needed |
|---|---|---|
| `alphafold.ebi.ac.uk`, `files.rcsb.org`, `rest.uniprot.org`, `www.ebi.ac.uk` | Structure panel (opt-in) | Already fails gracefully; the panel should say "offline" rather than "not found" |
| `api.evolbrew.org` | Ledger contribution (opt-in) | Disable the contribute toggle with a reason; queue-and-post-later is a possible later nicety |
| `api.anthropic.com` | Assistant panel (bring-your-own-key, opt-in) | Hide or disable with a reason |
| `en.wikipedia.org`, `raw.githubusercontent.com` | Hyperlinks in hint text and example provenance | Inert — dead links, not failed loads |

So "offline" is a packaging task plus four graceful-degrade messages, not an architectural change.

**One concrete gotcha:** the WASM loader uses `instantiateStreaming`, which fails over `file://` on MIME
grounds. Serve the renderer from a registered custom protocol (or a loopback server) inside the app
rather than `file://`, and the existing loader works unchanged.

### 4.5 The ledger needs an explicit audit/throughput switch on the desktop

A desktop user wants throughput: threads, reordered reductions. The ledger's audit tier forbids exactly
that. The web app already has the shape of the answer — `contributeBackendOk(gpuPolicy)` disables the
contribute toggle on the non-reproducible backend — and the desktop needs the same gate against
whichever execution mode the run used. The one thing that makes it enforceable is that **the run's
output must say which mode produced it**, so the check does not live only in UI code. Flagged in §4.7
as a request to the Rust work, since it touches output/checkpoint contents rather than the GUI.

### 4.6 Electron vs Tauri — a genuine trade-off, not a foregone conclusion

**Tauri** is the option that makes "run the Rust natively" trivially true: its host process *is* Rust,
so it could link the crate directly as an `rlib` — no FFI, no sidecar, no second process. The crate
already builds `rlib` alongside `cdylib`, so nothing would need restructuring.

The cost is the webview. Tauri uses the **system** webview — WKWebView on macOS, WebView2 on Windows,
WebKitGTK on Linux — so rendering and, critically, **WebGPU support vary per platform**. EvolBrew ships
a WebGPU dispatcher with a user-facing GPU/CPU A/B toggle, plus NGL/three.js in the structure panel.
**Electron bundles Chromium**, giving one engine and one WebGPU implementation everywhere, at the cost
of bundle size.

Given how much of this app's value is in the GPU and 3-D surfaces, Electron's consistency is probably
worth the megabytes — but the decision should be made deliberately, and Tauri's zero-FFI story is real
enough that it deserves a spike before Electron is locked in. Note the sidecar design of §4.2 works
under *either* shell, so this choice can be deferred without blocking anything.

**Does the ambition for better native GPU move this decision? Essentially no — and that is the useful
part of the answer.** The two GPU paths are in different processes:

| Path | Where it runs | Constrained by the shell? |
|---|---|---|
| **Heavy compute** — large buffers, push constants, f64 on Vulkan/DX12, timestamp queries, subgroups (`rust-port.md` §7.3) | The **sidecar**, an ordinary native process using wgpu against Vulkan / Metal / DX12 | **No.** Identical under Electron and Tauri. |
| **Renderer-side WebGPU** — visualisation, plus the browser's own compute dispatcher | The webview | **Yes.** Electron ships one Chromium everywhere; Tauri inherits WKWebView / WebView2 / WebKitGTK, whose WebGPU support is uneven (WebKitGTK weakest). |

So the sidecar is what buys the native GPU, and it buys the same thing either way. WebGPU being a
lowest-common-denominator is precisely a constraint *of the JS engine*, and moving the heavy compute out
of the renderer is what escapes it — which the sidecar already does for reasons that had nothing to do
with graphics.

If anything this **mildly favours Electron**: once the heavy compute has left the renderer, the
webview's remaining job is visualisation (NGL/three.js, the trace canvases, any residual WebGPU
rendering), and that is exactly where a single consistent engine pays. The one argument that could have
favoured Tauri on GPU grounds — a same-process design enabling *zero-copy* sharing between compute
buffers and the viewer — does not cash out: cross-API GPU resource sharing into a webview's WebGPU
context is not a supported path in either shell, so the theoretical advantage is not reachable today.

**Recommendation:** decide the shell on webview consistency and packaging, not on GPU. The GPU ambition
argues for the sidecar, and the sidecar is already the plan.

### 4.7 What this asks of the Rust work (to be negotiated, not assumed)

Four items — a capabilities query, a streaming per-sample progress sink, execution mode recorded in the
output and checkpoint, and an engine-agnostic `MCMCSnapshot` — each cheap if considered while P3 is
being built and awkward to retrofit afterwards.

**They live in `doc/plans/desktop-native-engine-requirements.md`, which owns them**, so the Rust work
can be handed one short path instead of this proposal, and so there is a single source of truth to keep
in sync. That file states, as this one does, that it amends nothing in `doc/plans/rust-port.md`: each
item is for that plan to accept, defer or reject.

## 5. Why MEGA is still the right UX comparator

MEGA makes eight design moves; stripped of Windows-era chrome:

1. **The menu is a list of QUESTIONS, not models.** ALIGN · MODELS · PHYLOGENY · SELECTION · CLOCKS ·
   TIMETREE; items read "Construct/Test Maximum Likelihood Tree", "Estimate Selection for each Codon".
2. **Data first, and the app always says what you loaded** — taxa, sites, alphabet; analyses grey out
   where the data can't support them.
3. **"Find Best DNA/Protein Model" is a first-class item whose ANSWER FEEDS THE NEXT ANALYSIS.** (Our L1,
   exactly — and MEGA's version is a *workflow step*, not a separate program.)
4. **Analysis Preferences: one two-column table, per-row help, per-row default, dependency-hidden rows.**
   Help is visible, not hover-only.
5. **The `.mao` settings file + MEGA-CC** — settings are saveable, loadable, re-runnable; the headless
   CLI eats exactly that file. Round-trip, both directions.
6. **The Caption Expert** — writes the publication-ready methods paragraph and reference list. Arguably
   MEGA's single most-loved feature among working biologists.
7. **Explorers, not dumps** — Tree Explorer (re-root, collapse, ladderize, export image), Alignment
   Explorer (coloured residues, translated view, variable-site highlighting).
8. **Progress you can watch and stop**, with the analysis parameters restated while it runs.

Note that MEGA's move 1 and the ladder are the *same shape*: the user names an intent and a rigor level,
and the tool configures itself. MEGA just never offers the rigorous rungs.

---

## 6. Where EvolBrew stands today

| MEGA move | EvolBrew today | Gap |
|---|---|---|
| 1. Questions, not models | `App.tsx` build view = Inputs · Substitution · Indel · Trees · Compositional · Sampler · MCMC · manifest — the **model factorisation ontology**. Correct and expressive; exactly the mental model a newcomer lacks. The intent-preset pattern is already proven one level down in `MovesSection.tsx`. | **Large** |
| 2. Data first | `InputsPanel` leads and worked examples load in one click (`examples.ts`). But a manifest builds fine against a placeholder `INPUT.stk`, and nothing persistently states what is loaded. | Medium |
| 3. Find best model | L1 exists and is browser-safe but is **CLI-only**. | **Large, cheapest to close** |
| 4. Visible help | `OptionField.tsx` / `ui.tsx` put `spec.help` and `descriptor.description` in `title=` only — hover-only: invisible on touch, unsearchable, can't carry a link. | Medium |
| 5. Settings round-trip | `ManifestPanel.tsx` is **download-only**; a manifest cannot be loaded back into the UI. | Medium |
| 6. Methods paragraph | Nothing — but `PluginDescriptor.doc` already carries Markdown blurbs with hyperlinked DOIs (`ts/plugin-registry.ts:156`). | **Large value, small cost** |
| 7. Explorers | `ConsensusTreeView` and `ConfidenceMsa` are static SVG. A good *interactive* viewer (react-msaview hover-linked to NGL) already ships, but only inside the opt-in structure panel. | Medium |
| 8. Progress | Good — Run / Stop / "Run N more" / Reset, live dashboard, per-class ESS guidance. | Small |
| **— The ladder —** | **L0, L1, L3 shipped but unsurfaced; L2 missing; no cross-tier comparison.** | **The main one** |

---

## 7. Recommendations, in priority order

### M0 — Surface the ladder: a rigor selector · **S/M** · now the top item
A **"How thorough?"** control beside the data panel, orthogonal to the model panels:
**Draft (L0/L1)** · **Quick (L2 ML)** · **Standard (L3, fixed alignment)** · **Full (L4, joint)** —
each showing its estimated cost and, in one line, *what it assumes and what it cannot tell you*
("Standard holds your alignment fixed and reports no alignment uncertainty").

Mechanically this is mostly re-presentation of things that exist: L3 is the `electric-monk` descriptor
(keep its accurate `displayName: 'Fixed alignment'` in the Indel panel — this control *selects* it, it
does not replace it), L1 is a `model-finder` call, L4 is the default. Only L2 is new code.

Note the CLAUDE.md house rule against internal jargon in user-facing copy applies here: the tiers get
plain names, and "Electric Monk" stays a code-comment joke, not UI copy.

**Gate:** each tier's resolved configuration passes `validateComposition` and builds a manifest — so a
tier can never offer a combination the kernel refuses.

### M1 — "Find the best model for my data" (L1) in the browser · **S** · highest ratio
Export `modelFinder`/`renderModelFinder` from `ts/browser.ts` (import closure verified pure); run it in
the existing sampler Worker (new message kind in `sampler-protocol.ts` / `sampler.worker.ts`); add a
control at the top of `SubstitutionPanel.tsx` that shows the ranked table (model · scheme · lnL · k ·
AIC/BIC · ΔIC) with an **Apply winner** button that *drives the panel controls* — alphabet, substitution
model, +Γ/+I toggles. The MEGA workflow, with code we already have and have already validated.

### M2 — L2, the ML point estimate · **M**
See §2. The one genuinely missing rung, and the best warm start for L3/L4. Ship **L2a**
(Felsenstein-scored) first — it is the point estimate matching L3 and needs no new machinery — then
**L2b** (TKF92-scored) once the Dollo presence mode lands, since L2b is what makes the §3 comparison
exact. Prerequisite: the Dollo warm-start entry in `doc/plans/roadmap.md`.

### M3 — The ladder report · **M** · the actual selling point
See §3. Needs L2 to be interesting, but the L3-vs-L4 arm works today and could ship first as a
standalone `evolmoves compare <manifestA> <manifestB>` plus a Results panel.

### M4 — The Caption Expert · **S/M** · highest delight per line
Pure, browser-safe `ts/evolbrew/methods-caption.ts`: `(activeDescriptors, optionValues, runSummary) →
{ prose, references }`, from a small declarative sentence table keyed by `PluginCategory`. Add an
optional structured `citation?: { bibKey, text, doi }` to `PluginDescriptor`, populated from
`doc/tex/refs.bib`, so it can also emit BibTeX. Rendered in `ResultsView` with Copy + Download .bib;
emitted by the CLI as `<output>.methods.txt` from the same function.
**It must name the rung** — "a maximum-likelihood point estimate" vs "the posterior was sampled by
MCMC" — so the methods text is honest about which tier produced the number.
**Gate:** every active descriptor contributes at least one sentence, so a new plugin cannot silently
vanish from the methods.

### M5 — Data first, and say what's loaded · **S**
A persistent dataset strip (name · *n* seqs · *n* columns · alphabet · gap fraction · flagged problems:
duplicate names, non-alphabet characters *named by taxon and site*, ragged rows). Dim the model panels
until data exists. Extend the existing `humanizeManifestError` pass to data-level errors — it is already
the right mechanism, just applied to one error class.

### M6 — Goal × tier entry · **M**
Declarative `web/src/goals.ts`: `{ id, question, blurb, activePlugins[], optionValues{} }` for 6–8 goals
already supported by the kernel (per-site conservation · sites under positive selection · lineages under
selection · date a tree · R_e(t) from dated genomes · ancestral sequences · phylogeography). A goal card
sets the selection and scrolls into the panels **with the rigor selector still in play** — the two axes
are independent, which is precisely what the ladder buys. Same `validateComposition` gate as M0.

### M7 — Visible help, not hover-only · **S**
Per-option and per-plugin **"?" disclosure** rendering `spec.help` / `descriptor.doc` (already
Markdown-with-links via `ui.tsx:Markdown`), plus default and valid range; a small glossary for
posterior / ESS / burn-in / clade support / thinning. This raises the stakes on the existing CLAUDE.md
rule that `options-spec.ts` `help:` strings stay user-facing — worth a lint test asserting no `help:`
string matches `/F\d\.\d|\\secref|\.ts\b/`.

### M8 — Settings round-trip (our `.mao`) · **S/M**
`manifestToBuilderConfig(manifest) → BuilderConfig` + a **Load settings** control in `ManifestPanel.tsx`;
then a shareable config URL is nearly free. **Gate:** round-trip property test — `build → parse → build`
is byte-identical for every worked example, goal preset and rigor tier.

### M9 — Explorers: promote what we already built · **S/M**
Make the linked react-msaview viewer the default consensus-alignment view (already lazy-chunked and
verified absent from the entry bundle, so the cost is wiring, not weight). Give `ConsensusTreeView`
re-root / ladderize / collapse-below-support / toggle labels / **export SVG + PNG**; add image export to
the MSA and trace plots. Frame support as *"posterior clade support — like a bootstrap value, but a
genuine probability"*.

### M10 — Effort in plain language · **S/M**
Within a tier, replace raw "Chain length (iterations)" with named modes mapped to iterations or the
kernel's existing `--target-ess`, with the raw fields under "Advanced". Show a live ETA from measured
ms/iter and let `ess-guidance.ts` answer "is it done?" in words.

### M12 — Desktop build: offline EvolBrew on the native engine · **M**
See §4. Electron (or Tauri — §4.6) packaging the existing renderer, spawning the Rust port's P3 native
binary as a sidecar, with the bundled WASM engine as the per-run fallback. Offline is four
graceful-degrade messages plus packaging (§4.4). Blocked on P3, and on the four requests in §4.7 being
agreed with the Rust work — but the **offline Electron build over the existing WASM engine is not
blocked on anything** and could ship first, with the native sidecar dropped in later as a speed upgrade.

### M11 — Lead with the reproducibility story · **S**
A receipt card in Results: manifest hash, EvolMoves version + git SHA, seed, backend, the one-line CLI
that reproduces the run byte-for-byte, and the ledger block if contributed. No other tool in this space
has an equivalent, and the UI currently never says so.

---

## 8. What NOT to copy from MEGA

- **Modal, blocking preference dialogs.** EvolBrew's live panels + live manifest preview are better.
- **A bespoke explorer window per output type.** The registry-driven `OutputType` → renderer plumbing
  (`ts/output-renderers.ts`) is the better generalisation — one renderer per output *kind*.
- **Hiding the expert surface.** Everything above is additive; BEAUti-parity is a feature.
- **MEGA's *silence* about the assumptions of a fast method** — not the fast method itself. A
  fixed-alignment ML tree with bootstrap values, presented with no way to ask what the alignment
  uncertainty did to it, is the actual problem. The ladder is the fix, and it requires *keeping* the
  fast rungs, clearly labelled, alongside a way to check them.

*(The first draft listed "fixed-alignment thinking" here. That was wrong — corrected in §0.)*

---

## 9. Suggested sequencing

1. **M1** (L1 in the browser) — biggest ratio; the code exists and is validated.
2. **M0** (rigor selector) — makes the ladder visible using rungs that already ship.
3. **M4** (Caption Expert) and **M5** (data-first) — make the first five minutes work.
4. **M2** (L2 ML) — the one missing rung; unblocks the full ladder and the best warm start. L2a first;
   L2b after the Dollo presence mode, which is its prerequisite.
5. **M3** (ladder report) — the differentiator. The L3-vs-L4 arm can ship before L2 exists.
6. **M6**–**M11** as capacity allows.
7. **M12** (desktop) is on its own track: the offline Electron build over the bundled WASM engine can
   start now and is independent of everything above; the native sidecar lands when P3 does. An offline
   desktop build is also the thing that unblocks users who will not paste unpublished or sensitive data
   into a website — a real adoption ceiling on the web-only version, and not one the UI work can lift.

M1, M4, M5 and M7 are each a few hundred lines and independently shippable. M2 is the only item needing
a kernel-adjacent refactor (the browser-safe NNI enumeration), and it carries a bit-identicality gate.
M2 and M3 together are plausibly their own plan under `doc/plans/` once someone picks them up.
