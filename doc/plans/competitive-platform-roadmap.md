# Competitive-platform roadmap: from research kernel to production sampler

Status: draft, 2026-06-03.

Companion documents (read first):
- `doc/plans/experimental-plan.md` — Tier 1–3 correctness/effectiveness
  outline (oracle harness, SBC, synthetic recovery, BAliBASE).
- `doc/plans/jax-port.md` — strongly typed JAX/GPU port of the DP kernels.
- `doc/plans/rust-port.md` — Rust crate workspace for CPU/WASM.
- `doc/plans/replica-ladder-and-kernel-mix-survey.md` — current
  tempering + kernel-mix survey across DNA/protein fixtures.
- `doc/tex/main.tex` — algorithmic specification (do not edit without
  explicit prior approval; see `CLAUDE.md`).

This plan complements those documents. It does NOT restate per-kernel
verification, port-level vectorisation, or the tempering survey; it
asks the orthogonal question, *what does EvolMoves need to be a tool
phylogeneticists choose over BEAST / BAli-Phy / RevBayes / MrBayes /
PhyloBayes*, and lays out a multi-year delivery in phases.

The user is a one-person team (with periodic help from this agent and
sporadic contributors). Effort tiers below are accordingly honest:
S ≈ 0.5–1 PM, M ≈ 1–3 PM, L ≈ 3–6 PM, XL ≈ 6–12+ PM. The plan is
written assuming sub-50% sustained engineering allocation; on those
terms it is a 3–5 year roadmap.

---

## 0. Where we start

What EvolMoves already does well (per `CLAUDE.md` "Implementation
Status"):
- Joint sampling of tree topology, branch lengths, ancestral
  sequences, and MSA under TKF92, with the proposal kernels
  verified against Machine Boss to ≥ 7 decimals on small fixtures.
- A LaTeX-first specification (`doc/tex/main.tex`) line-for-line
  cross-referenced to the TS code.
- Replica-exchange + separable-tempering (`ts/replica-mcmc.ts`)
  with hard length-cap.
- Diagnostics: ESS, R̂, ASDSF, RNG-replay.
- Forward simulator (`ts/simulator.ts`) and recovery-experiment
  harness (`ts/experiments/benchmarks/recovery.ts`).

What EvolMoves does NOT do, broadly:
- Mostly one substitution model (LG/JTT/user-supplied). No GTR
  for DNA, no codon model, no +Γ / +I, no site-heterogeneous
  mixtures, no partitions.
- No coalescent / birth-death tree priors; no relaxed clock;
  no calibration / tip-dating.
- No marginal-likelihood estimation; no MCC tree, no consensus
  alignment with per-column reliability, no HPD export.
- No plugin API; no NEXUS input; no BEAST XML import; no
  BEAST/BAli-Phy/MrBayes-compatible traces.
- TypeScript only (JAX and Rust ports planned per their plans).
- No GUI.

The road to "drop-in alternative" is long; the plan makes that
explicit.

---

## 0bis. Progress as of 2026-06-30

The §0 "Where we start" snapshot above is dated; the table below is the
audited current state per a code+memory pass on 2026-06-23, refreshed
2026-06-30 (refreshed from the 2026-06-11 audit).  Status codes: ✓ done, ~ partial, ✗ not started.

**Headline shipments in the 2026-06-30 program (this run):**
- **F2.8 multi-family / hierarchical fitting — engine + both linkage modes shipped.**
  `\secref{linkage}` LaTeX landed; `CollectionState` + linkage spec; mode-(a) shared
  params / independent trees (pooled GTR-freq collection operator, DB-validated) and
  mode-(b) shared tree / per-locus rates (`--shared-tree`, shared-topology NNI/SPR with
  Σ_f accept, DB-validated `_stat_db_sharedtree_topology`); `--families` CLI; N=1
  bit-identical.  (Inc 0–6 done; cross-family override-sharing for the factor plugins is
  the remaining increment.)
- **Dynfield (cap>2 latent-field coevolution) — the exact likelihood + field moves built.**
  LF-0 LaTeX (`\secref{tkfdp-dynfield}`), LF-1/2 (Ewens density + n-ary blockId), LF-3
  cherry+tree augmented-(θ,r) pruning (`dynfield-emission.ts`, Python-pinned parity),
  LF-3 BlockScorer wiring (`makeLatentFieldModel`), the moment-matching ELBO direction
  (Ian, exact at depth-1), site-class Gibbs + field-parameter moves (`dynfield-field-moves.ts`,
  analytic-target DB), column-changing repair (`dynfield-repair.ts`, DB gate
  `_stat_db_dynfield_column_changing`).  LF-5 (n-ary reseat), LF-6 (perf port —
  Rust/WASM/WGSL), and LF-7 (`--sample-dynfield` CLI + calibrated SBC) all LANDED —
  cap>2 dynfield is COMPLETE.
- **F3.6(a) Lemey discrete-trait phylogeography — shipped, tempered.** `traitCTMCTerm`
  (`ts/phylogeo/trait-ctmc.ts`) as a tempered `'trait-ctmc'` likelihood-factor override
  (reversible unit-rate Λ=S·φ + trait clock, Felsenstein over a one-column trait
  alignment), Dir/Gamma param moves, BSSVS (binary indicators + truncated-Poisson /
  connectivity prior + bit-flip MH); full CLI (`--trait-ctmc/--trait-data/--trait-kind/
  --trait-bssvs`).  LaTeX `\secref{trait-ctmc}`.
- **F3.6(b) MASCO structured coalescent — term shipped (LaTeX proposal pending).**
  `mascotTerm` (`ts/phylogeo/mascot.ts`): per-lineage deme-probability backward ODE,
  per-deme Ne + migration matrix, `ownsTreePrior` single-genealogy-prior ownership
  (`validateTreePriorOwnership` — the correct seam, NOT the factor registry), K=1 →
  Kingman collapse.  LaTeX section awaiting approval (`doc/archive/proposals/masco-latex-section.md`).
- **F1.6 leafAnnotations now survive History ops** (the prerequisite for any mid-chain
  consumer): `filterLeafAnnotations`/`unionLeafAnnotations` through `MakeSubtree`/`AddBranch`
  ⇒ every topology/alignment move preserves per-leaf data (gated by `leaf-annotations-persistence.test.ts`).
  First consumer (Lemey) shipped ⇒ F1.6 promoted from foundation-only.
- **Per-move finite-K detailed-balance gates** (`_stat_db_finiteK_permove`): alignBranch /
  alignNode / pruneGraftAlign / nniAlign all DB-clean at binding band widths K=2,4
  (max|log flux-ratio| ≤ 0.18) — closed the finite-K isolation coverage gap.
- **F2.10 minimal realign envelope — MECHANISM shipped, wiring Ian-gated.** LaTeX
  `\secref{minimalrealignenvelope}` + the `(start,end,reach)` `CoordEnvelope` generalisation
  (`reach` bounds the trailing-D staircase; default Lx+1 = today, byte-identical);
  `minimalRealignBand` + pins gate.  Live SPRA/NNIA wiring deferred — inherits the open
  `local-envelope-alignsubtree-db-broken` frame-mismatch root cause; needs a frame-invariant
  pin derivation (spec-level, Ian-gated) + the `_stat_db_minimal_envelope` flux gate.

**Headline shipments since the 2026-06-11 audit:**
- **F3 time-trees + relaxed clock — the whole core landed.** Mode-2 time-tree
  representation (node times, clock rates, derived branch lengths
  `B_n = rate·duration`), coalescent tree prior, strict + UCLN relaxed clocks,
  the rate–time calibration mandate, and DB-validated time-valid subtree-slide
  moves (single + MTM).  F3 increments 1–6.  The blanket "F3 ✗" below is updated.
- **F2.1 GTR (DNA + protein).** Exchangeability + frequency sampling, SEEDED from
  the model's reversible Q (`gtrParamsFromRateMatrix`), via single-component
  log-Gaussian simplex moves (DB-validated; replaced an en-masse Dirichlet RW that
  was boundary-unstable on LG).  **Unit-expected-rate normalization is now the
  DEFAULT (#163):** the exchangeability simplex otherwise pins Q to rate ≈0.005, so
  the LG seed ran 194× too slow (−1488 nats) and the chain sagged — normalizing
  makes the seed reproduce LG bit-faithfully (Δ logL=0) and is DB-neutral.  Escape
  hatch `--no-gtr-normalize`.  LaTeX `\secref{paramprior},\secref{subparam}`.
- **F2.4 +Γ / +I.** Discretized-Γ rate mixture (`--gamma K`, Yang 1994) +
  invariable-sites (`--invariable`) as `BlockyRateMatrix` mixtures; α / p_inv sampled.
  +I uses the **MrBayes convention** (variable classes rescaled by `1/(1−p_inv)`,
  overall mean rate 1 for all p_inv; #163).
- **Indel-parameter sampling (λ, μ, r).** Three Metropolis moves, SBC-validated
  (`\secref{indelparam}`; `ts/substmodels/indel-rates.ts`).
- **Pluggable final-target, generalised (#157).** Independent substitution/indel
  override + target-owned state/operators + live `extra` threading; works
  single-chain AND on the replica swap criterion (per-rung extra, #160).  Reference
  plugin `ts/geometric-gap-target.ts` (mixture-of-geometrics gap model).
- **F5.10 caches (core) shipped.** Content-addressable column-result cache +
  two-level `paramsHash`→length branch-exponential cache (relabel-invariant) +
  `TabulatedRateMatrix` time-grid tabulator — make per-rate / per-class +Γ/+I column
  lookups cheap.  (Full cross-history tree-hash layer still to come.)
- **CLI ↔ manifest drift guard** + read-validation (#159): every flag round-trips
  faithfully through one shared `executeMcmcRun` handler.

Test count: now 1481 fast tests (181 suites green).

**Status key:** ✓ shipped · ~ partial (the remaining piece is named in the cell) · ✗ planned, not started · ⊘ **wontfix / out-of-scope** (intentionally not planned as upcoming work).

| Phase | Sub-item | Status | Evidence |
|---|---|---|---|
| F1.1 | NEXUS reader | ✓ | `ts/io/nexus.ts` (TAXA, DATA/CHARACTERS, TREES+TRANSLATE+metadata, CHARSET); `io-nexus.test.ts`. |
| F1.1 | BEAST XML import (partial) | ✓ | `ts/io/beast-xml.ts` covers the BEAST-tutorial taxa/alignment/subst/site/clock shape; `io-beast-xml.test.ts`. |
| F1.1 | Newick + BEAST `[&…]` metadata | ✓ | `ts/io/newick-meta.ts`; `io-newick-meta.test.ts`. |
| F1.1 | FASTA | ✓ | CLI `parseFasta` in `ts/cli/evolmoves.ts`. |
| F1.2 | Tracer `.log` writer | ✓ | `renderBeastLog` in `ts/io/writers.ts`. |
| F1.2 | TreeAnnotator `.trees` | ✓ | `renderTreeAnnotatorNexus`. |
| F1.2 | BAli-Phy MAP alignment + reliability side-car | ✓ | `renderBaliPhyMAP`. |
| F1.2 | MrBayes `.t` / `.p` | ✓ | `renderMrBayesT`, `renderMrBayesP`. |
| F1.3 | Silent-failure elimination | ✓ | Forward-density underflow guard (`4ed688f`); `displaceHistory` async no-op fix (`38b9259`); recovery + SBC stale-key fixes (`afcdc26`, `20c79ef`, `db3de6d`); strict-moves + `errorCounts`. |
| F1.3 | `manifest.json` writer + `evolmoves launch <manifest>` | ✓ | `ts/cli/evolmoves.ts` — `--manifest <file>` option on `mcmc` writes a `RunManifest` (manifestVersion, evolmovesVersion, gitSha, timestamp, options, resolved input/output absolute paths); new `launch` subcommand dispatches verbatim and produces bit-identical Stockholm + trace TSV.  5 new fast tests under `cli.test.ts`. |
| F1.3 | Seed-swept replicates as first-class CLI mode | ~ | **PARTIAL: multi-seed `--chains` shipped** (K independent-seed chains via `ts/multichain-mcmc.ts`), but only for the hands-free ASDSF convergence stop (chains pooled, one primary result) — no per-seed replicate-OUTPUT/collection mode yet. Full seed-sweep still lives in the experiment harnesses. |
| F1.4 | ESS, R̂, autocorrelation, ASDSF, alignment-trace ESS | ✓ | `diagnostics.ts` (`effectiveSampleSize`, `rHat`, `autocorrelation`, `averageStdDevSplitFrequencies`, `alignmentTraceESS`). |
| F1.4 | Multivariate R̂ (Vats-Knudson 2021) | ✓ | `vatsKnudsonRHat`, `lugsailBatchMeansVariance`, `lugsailESS` in `diagnostics.ts`. |
| F1.4 | Auto burn-in (Geweke) | ✓ | `geweke`, `autoBurnIn`, `convergenceReport` in `diagnostics.ts`. |
| F1.4 | Topology-trace ESS | ✓ | `topologyTraceESS`, `distanceTraceESS`. |
| F1.4 | Hands-free ("autopilot") mode: ESS-target auto-stop + live diagnostics + recommended thinning | ✓ | `mcmc --auto` / `--target-ess`: runner `targetESS`/`essCheckIntervalSamples`/`onDiagnostic`/`stoppedReason` (`mcmc-runner.ts`); CLI streams live `[autopilot]` ESS/R̂ reports and prints a final mixing report (Geyer+lugsail ESS, alignment/topology-trace ESS, slowest per-param ESS, per-move acceptance, empirical decorrelation factor = recommended thinning). See `doc/archive/hands-free-and-tolerant-input.md`. |
| F1.5 | TKF92 oracle harness + 4-leaf SBC | ✓ | bl-saturation closure 2026-06-04; mixing resolved — alignment via the odds-emission fix (`findings/alignment-mixing-conclusion.md`), topology via NNI (`findings/m3-topology-mixing.md`). |
| F1.5 | GTR oracle case | ~ | F2.1 GTR term now exists + is DB-validated (move) and round-trip-exact (seed); a dedicated `*gtr*` oracle fixture + SBC over (ρ, π) is still TODO (low power on protein — 190 exch weakly identified per family; natural on DNA's 6 exch). |
| F2.1 | GTR for DNA + protein (exch/freq sampling) | ✓ | `ts/substmodels/gtr.ts`: `gtrSubstitutionPrior` — single-component log-Gaussian moves on the exchangeability + frequency simplices (`\secref{subparam}`, DB-validated against a skewed Dirichlet), SEEDED from the model's reversible Q via `gtrParamsFromRateMatrix`. **Unit-expected-rate normalization is now the DEFAULT (#163, was opt-in #158): the exchangeability simplex pins the assembled Q=ρ·π to rate ≈1/binom(\|A\|,2)≈0.005, so without normalization the LG seed ran 194× too slow (−1488 nats) and the chain drifted downhill (the "sagging-likelihood" bug). Normalizing to unit rate makes the seed reproduce LG bit-faithfully (Δ logL=0.0000) and carries scale in branch lengths (MrBayes/BEAST convention); DB-neutral (deterministic map inside the target, no Jacobian).** CLI `--gtr` (+ `--no-gtr-normalize` escape hatch); `loadModel` rescales a non-unit-rate single-matrix input. `substmodels-gtr.test.ts` (round-trips a unit-rate seed exactly). |
| F2.2 | Protein matrices (LG, JTT, WAG, Dayhoff, mtREV24, HIVb, HIVw) | ✓ | `ts/io/protein-matrices.ts` + `applyEmpiricalFrequencies` for `+F` variants. |
| F2.3 | Codon models (empirical ECM + parametric ω) | ✓ | **SHIPPED (empirical KGH07 ECM + codon machinery + runnable codon MCMC; f0a4246):** multi-char prefix-code alphabet (`validatePrefixCode`/`tokenizePrefixCode`, array-alphabet model JSON), 61 sense codons + standard genetic code (`ts/substmodels/codon.ts`), the KGH07 ECM converted from Historian's `ECMrest.json` (byte-exact, reversibility 1.7e-18, unit-rate; Historian likelihood cross-check agrees 0.042 nats), 61-state Felsenstein, DNA→codon tokenizer; `-m ecm-rest.json` runs end-to-end (aligned + unaligned, 4-taxon verified; single-char models bit-identical). Parametric ω models (M0/M1a/M2a Goldman-Yang, branch-site) → tasks #22 (F5.5) / F2.12. (A pre-existing 3-taxon-star `alignNode` bug — not codon-specific — is tracked separately.) — Original design: **Design (Ian, 2026-06-23): tokenize, don't parse ORFs.** Treat a codon sequence as an ordinary sequence of tokens where ONE alphabet token spans >1 character (e.g. `AUG`→one token) — NOT by finding reading frames in the algorithm, nor by making TKF92 emit triplet fragments. The kernel stays sequence-of-tokens; only the **alphabet machinery** is upgraded so a token maps to a multi-character string. **Requirement: an alphabet must form a prefix code** (no token is a prefix of another) so the character→token parse is unique — validate on construction and **throw** if violated (fixed-length codon alphabets satisfy this trivially; the check guards variable-length / mixed custom alphabets). The codon rate matrix (61×61 sense codons, ω=dN/dS) then drops into the existing GTR/+Γ/+I + Felsenstein machinery; ω is a parametric substitution param sampled like the others (normalize to unit rate per #163). Frame-preserving indels are out of scope: indels are atomic over tokens by default; codon-boundary-respecting indels, if ever needed, belong inside a phylo-HMM that enforces them, not on this roadmap. |
| F2.4 | +Γ rate categories, +I | ✓ | `ts/substmodels/gamma.ts` (`gammaIidRateMixture`, `--gamma K`, Yang 1994 median-discretised Γ) + `ts/substmodels/invariable.ts` (`invariableSitesPrior`, `--invariable`), both as `BlockyRateMatrix` mixtures (per-block `O(C·A²)`); α / p_inv sampled (log-RW / logit-RW). Per-rate-category column scoring uses F5.10's column cache. `substmodels-{gamma,invariable}.test.ts`. |
| F2.5 | CAT (PhyloBayes-style) | ~ | **CAT-Poisson SHIPPED + DB-validated (2026-07-01, spec-first).** LaTeX `\secref{cat}` (the Dirichlet-process site-profile mixture that `\secref{tkfdp}` truncates; CRP/Ewens prior, per-class F81/Poisson equilibria, Neal Alg-8 reassignment, profile resample, α slice; `\cite{Neal2000,LartillotPhilippe2004}`). Plugin `ts/cluster/cat.ts` (`catPoissonPrior`) + `cat-moves.ts`: owns `column.catClass`/`cat.profiles`/`cat.alphaZ`, overrides `substitution-felsenstein` (per-column F81 mixture, one prefels per occupied class), operators = per-column Neal-Alg-8 reassignment Gibbs + per-class Dirichlet-RW profile MH + α slice. CLI `--sample-cat` (owns the substitution factor ⇒ mutually exclusive with the other substitution samplers; FIXED-ALIGNMENT v1, like TKF-DP/dynfield); term-codec round-trip. **DB gate** `_stat_cat_db.test.ts`: the reassign+profile sampler reproduces the EXACT DP-mixture partition posterior on a 2-column fixture (MC-integrated G_0 marginals × the 1:α CRP ratio). No-op reduction (1 class = base F81). **REMAINING (deferred, `\secref{cat-scope}`):** the moving-alignment column-changing repair (born-only CRP re-seat, the `\secref{tkfdp}` scaffolding); CAT-GTR (shared sampled exchangeabilities over the DP classes); the data-informed uniformization-Dirichlet profile move (needs a column-restricted Holmes-Rubin E-step); the cross-eval per-(column,class) likelihood cache (F5.10) for O(1) reassignment. |
| F2.5b | Dirichlet-process column clustering (incl. coevolution) | ✓ | **COMPLETE — cap-2 Potts (`--sample-tkfdp`) + cap>2 dynfield (`--sample-dynfield`) both shipped, CLI-wired, DB+SBC-validated; cross-family pooled-H tracked under F2.8.** LaTeX spec LANDED (`\secref{tkfdp}` Appendix B = definitive cap-2 TKF-DP spec, marginalised over per-column class assignments). **CAP-2 IMPLEMENTATION SHIPPED (DP-0…DP-5, 2026-06-25):** the `columnCRPCap2Prior` `LogTargetTerm` (`ts/cluster/column-crp.ts`) owns the column partition + shared Potts coupling H + CRP concentration α_z, and installs the `'substitution-felsenstein'` factor override. DP-0 paired Felsenstein (`felsenstein-paired.ts`, factorable-null gate); DP-1 class-marginal `p_smarg`/`p_pmarg`; DP-2 CRP-cap2 prior + term; DP-3 `reassignColumns` Gibbs sweep (validated vs the exact enumerated cap-2 posterior); DP-4 Potts entry-slide + α_z slice + generative SBC; DP-5 `--sample-tkfdp` CLI (fixed-alignment) + Rust/WASM pair-CTMC kernel (reversible eigendecomp + memo; TS↔WASM parity ~1e-9; cold reassign sweep 340s→27s at protein-C10); **DP-7 `T_coup` coupling-temperature replica-tempering axis SHIPPED (`\secref{tkfdp-tempering}`; three-axis swap, decomposed f_sub/f_coup, `--s-coup`/`--ladder-coup`, cold-chain bit-identical).** **Note: the likelihood is the FULL phylogenetic (Felsenstein) likelihood — each coevolving group is a ≤2-site block scored exactly by joint pruning over the k²-state pair CTMC; capping groups at 2 is precisely what avoids the intractable multi-site Potts partition function, so EvolMoves uses NO composite/pseudo-likelihood (unlike DCA-style Potts fits).** **DP-6 column-CHANGING + topology co-sampling SHIPPED (2026-06-27):** born-only column-changing repair (`\secref{tkfdp-column-changing}`, LaTeX amendment landed; re-draw only CREATED columns, persisting keys kept, collision-safe diff over `columnCoordsKey`) — exact-oracle DB-validated (n=0 TV 0.011, n=1 DP-6b annealed TV 0.011) + topology co-sampling `tkfdpTopology` (NNI + decoupled realign, flux-DB-validated, `--weight-tkfdp-topology`) ⇒ the full **alignment + partition + tree** joint is DB-validated. **B-LAYER EXTRACTION SHIPPED (#232, 2026-06-28):** the column-covariation LIKELIHOOD is now an abstracted `CovariationModel`/`BlockScorer` (`ts/cluster/covariation-model.ts`) separated from the partition SAMPLER (`reassign.ts`) and the CRP PRIOR (`cap2-crp.ts`); cap-2 Potts is `makePottsCap2Model` (bit-identical refactor, sampler trajectory byte-identical). This hosts a SECOND variant: the **cap>2 latent dynamic field** — a categorical-mediator field that is **exact and Felsenstein-computable at ANY cluster size, polynomial (linear in cluster size, no `k^m`, no variational/composite approximation)** via the Hierarchical-Felsenstein recursion (`~/tkf-dp` supplement §"Dynamic latent-field variant"). Full build plan: `doc/archive/proposals/latent-dynamic-field-cap-gt-2.md`. **Dynamic latent-field variant: APPROVED full-scope (Ian, 2026-06-29) — bring up to par with cap-2 Potts; priority right after F2.8.** Plan reconciled 2026-06-29 to the `~/tkf-dp` dynfield implementation (landed 2026-06-28): the model is **Interp-2 (no-self-jump CTMC) + a 4-case (jump/no-jump) cherry decomposition** + a learned global scalar `ρ_chain` (F81-on-DP), EXACT (not variational), one global field DP — the plan's earlier "instant re-equilibration / leaf-at-stationary" emission was STALE and is corrected in the plan's Reconciliation Update. **LF-0 LaTeX drafted** (`doc/archive/proposals/dynfield-lf0-latex-amendment.md`, propose-only, awaiting approval). Multi-FAMILY shared-H fitting (the `~/tkf-dp` native pooled-corpus mode) → **F2.8**, which Potts AND dynfield both reap. |
| F2.6 | Partitioned models | ~ | **MOSTLY SHIPPED via F2.8.** Locus partitions (separate alignments sharing one tree — the IQ-TREE `-p` setup) = `--shared-tree` (`ts/multifamily-sharedtree.ts`: shared branch lengths + per-locus rate multipliers + shared-topology moves; DB-validated `_stat_db_sharedtree_topology.test.ts` + `multifamily-sharedtree.test.ts` + `cli-families.test.ts`). Remaining: given-label within-locus category partitions. **Design locked (Ian, 2026-06-29): F2.6 is a thin user-facing interface that DISPATCHES to existing mechanisms — NOT a new partition primitive.** Rationale: a column-index partition presupposes a *fixed* alignment, which is ill-defined once the sampler creates/destroys/merges columns (classical partitioning is an artefact of substitution-only tools). Two partition *kinds* map to two existing mechanisms: **(i) locus partitions** (genes / separate data blocks — the dominant case) → implemented via **F2.8** as separate alignments sharing one tree. Faithful, because indels never cross a locus boundary; partitions the WHOLE model (substitution + indel + per-locus branch-length scaling, via the linkage spec's linked/unlinked split). **(ii) within-locus category partitions** (structural/annotation classes inside one alignment) → a **reference/leaf-anchored per-column substitution-model selector = the F2.5b `'substitution-felsenstein'` override path with GIVEN (not latent) labels**, anchored to a reference sequence so they stay stable under realignment. Partitions SUBSTITUTION only (TKF92's indel likelihood is per-branch over the whole alignment — no per-column notion — so the indel process stays shared; this is standard). Notes: codon-position partitions are MOOT (F2.3 makes a codon one atomic token, so positions aren't separable); "disable alignment-sampling for F2.6" is just the degenerate fixed-alignment fallback (classical column-index partitions then work trivially), not a built mode; the *latent-contiguous* cousin is MixDom, the *latent per-column class* cousin is F2.5b/CAT. Pairs with **F2.7** (ModelFinder = search the partition scheme + per-partition model; F2.6 = run a given scheme). Design home: `doc/archive/proposals/linkage-multifamily-latex-amendment.md` §6. |
| F2.7 | ModelFinder-style model-selection sweep | ✗ | **Low-priority future (keep — Ian, 2026-06-30).** Model selection à la IQ-TREE ModelFinder: search the per-partition substitution model (+ partition scheme) by information criterion. Pairs with F2.6 (F2.6 RUNS a given scheme; F2.7 SEARCHES for one). Deprioritized — EvolMoves co-samples the alignment, so a fixed per-partition model matters less, and users can run ModelFinder upstream; not in the near-term program. |
| F2.8 | Multi-family / hierarchical fitting (shared parameters; shared trees) | ~ | **ENGINE + BOTH LINKAGE MODES SHIPPED 2026-06-30 (Inc 0–6):** `CollectionState` + linkage spec; mode-(a) shared params / independent trees (pooled GTR-freq collection operator, DB-validated) and mode-(b) shared tree / per-locus rates (`--shared-tree`, shared-topology NNI/SPR Σ_f accept, DB-validated `_stat_db_sharedtree_topology`); `--families` CLI; N=1 bit-identical; **Seam-1 cross-family override-sharing SHIPPED** (MixFrag/MixDom/TKF-DP, commits 7328218/1a89004/36c0982, 16 tests green).  **REMAINING: Inc-4 parallel `FamilyWorkerPool` (families run serial today) + Inc-5 hierarchical/global-parameter SBC; mode-b `--shared-tree` does not yet compose with the override plugins.**  **New item — added 2026-06-25.** Motivated by (i) cross-validation against `~/tkf-dp`, which fits its coevolution Potts H *jointly across many Pfam families*, and (ii) multi-gene phylogenomics. EvolMoves operates on a SINGLE `History` (one tree + one MSA); there is no mechanism to fit a model to a COLLECTION of families. Two linkage modes, both with a real use case: **(a) shared parameters, independent trees** — one substitution / indel / Potts-H parameter set estimated across N families each with its own tree+alignment (a coevolution coupling has far more signal pooled across families than from one; this is exactly the `~/tkf-dp` regime, and the reason a single-family chain-level cross-check against it is ill-posed); **(b) shared tree, per-locus params** — multi-gene phylogenomics / \*BEAST-style: one species tree, many gene alignments, per-locus rate multipliers / clocks. **Mechanism:** a `Histories[]` collection + a *linkage spec* declaring which `LogTargetTerm` slots are global vs per-family; the total log-target sums the per-family FULL phylogenetic likelihoods (NOT a composite likelihood — independence across families is a genuine modelling assumption, exact under it) plus the shared-parameter priors counted once. Fits the F5.5 plugin framework cleanly: a global term's slots live in a shared `ChainState.extra`, per-family terms in per-family extras; the runner gains an outer loop over families for the data-likelihood factor (the per-family Felsenstein/indel evals are embarrassingly parallel — natural fit for the existing worker pool). Unblocks: the `~/tkf-dp` coevolution use-case at native scale; phylogenomic species-tree estimation; borrowing strength for weakly-identified params (protein GTR exch, indel rates); cross-family marginal-likelihood model comparison. **LaTeX LANDED 2026-06-29** (`\secref{linkage}`, additive appendix generalising `\secref{likelihood}` to a collection `{H^(f)}` with a global/local linkage spec, global priors counted once, explicitly NOT a composite likelihood, reduces to the single-history target at N=1; proposal `doc/archive/proposals/linkage-multifamily-latex-amendment.md`, approved + applied + builds). **Scope (Ian, 2026-06-29): the collection/linkage machinery is MODEL-AGNOSTIC — ALL models reap F2.8 full-corpus training (the `~/tkf-dp` pooled coordinate-ascent regime), incl. cap-2 Potts AND the cap>2 dynfield covariation, GTR exch/freq, indel rates, MixDom.** Also the implementation vehicle for **F2.6** (locus partitions). Implementation increments (`doc/archive/proposals/linkage-multifamily-latex-amendment.md` §4): Inc 0–2 (`scope` tag, `CollectionState`, N=1 bit-identical) are no-op at N=1 and unblocked; Inc 3–5 (cross-family accept, `FamilyWorkerPool`, SBC) are now unblocked by the approved LaTeX. |
| F2.9 | Ancestral sequence sampling (enabling plugin) | ✓ | **SHIPPED 2026-06-30.** The `'ancestral.sequences'` slot + exact Felsenstein draw (`ancestral.ts:sampleAncestralSequences`) + its residue-marginal DENSITY companion (`ancestral.ts:logAncestralSequencesProb`, Felsenstein pinned − free, class-summed) + the standalone Gibbs term (`ancestral-sampling.ts:ancestralSequencesTerm`) + the summed-out composition helper **`withAncestralSeqs`** (`ancestral-target.ts`), which samples `π(H,anc) ∝ P_seq(all node seqs)·P(align|seqs)` for ANY sequence model `P_seq` — the seam for targets that are NOT Felsenstein-marginalizable (context-dependent / non-reversible substitution, selection/epistasis, neural seq2seq). CLI `--summed-out-msa --summed-out-model fixed-pairhmm|tkf92-identity`; worked example consumers in `summed-out-examples.ts`. A direct mirror of `withIndelOrdering` (owns both factors + `onHistoryProposed` reconcile with rjMCMC density). DB-validated to machine precision (identity golden `logHR≈1e-15`; mixture reconcile-density normalizes `Σ_anc exp=1`). Notes vs the plan below: the summed-out resample op is **MH (independence sampler)**, not `kind:'gibbs'` (Gibbs is exact only for the Felsenstein-marginal target, which the standalone term still provides); the per-branch pairwise factorization is single-class-exact (mixtures are a per-branch approximation); no LaTeX-spec section yet (deferred). — Original plan: **New item — added 2026-06-29 (Ian).** Priority: downstream (≈ after F3.6 phylogeography). An enabling plugin that makes the Felsenstein-**marginalized** internal/ancestral sequences **explicit sampled auxiliary state** — the substitution-side analog of the state-path / indel-ordering plugins (expose-and-sample an integrated-out auxiliary that, by default, we marginalize). Default OFF ⇒ ancestral states stay marginalized ⇒ **bit-identical to today**. **Sampled state:** ancestral residues at each internal node, keyed by (internal node, MSA column) — a new `ChainState.extra` slot (e.g. `'ancestral.sequences'`, a per-internal-node residue assignment per column). **Operators (all Felsenstein-based EXACT conditional/joint draws ⇒ Gibbs, `kind:'gibbs'`):** (i) resample one **ROW / SUBTREE** — redraw one internal node's (or a subtree's internal nodes') residues given the rest, via the up-down / inside-outside conditional (reuses the carried-CLV up-down scorer in `felsenstein.ts`); (ii) resample one **COLUMN / block of columns** — per-column Felsenstein pruning + stochastic traceback down the tree (the classic column-wise ancestral draw); (iii) resample **EVERY internal sequence at once** — full joint up-down sweep per column. **Purpose:** the enabler for **ALTERNATE TARGET LIKELIHOODS that require the realized ancestral sequence** — i.e. targets that are NOT column-factorable / Felsenstein-marginalizable: context-dependent or non-reversible substitution, selection/fitness or epistasis models scoring realized ancestral→descendant changes, ancestral-content priors, ancestral-reconstruction outputs. It decouples the substitution likelihood from Felsenstein marginalization so a plugin can install an ancestral-conditioned factor (the marginalized Felsenstein path stays the default; a target opts into the conditioned form). **Compatibility (`doc/plans/compatibility-by-default.md`):** declares a NEW `EffectClass` `'ancestral'` (so the composition guards include it by construction); needs an `onHistoryProposed` reconcile — ancestral residues are keyed by (node, column), so alignment/topology moves must re-draw created columns, drop removed ones, and re-key under internal-node changes (Felsenstein-based repair, mirroring indel-ordering `reconcileOrdering` + TKF-DP born-only repair). **Validation:** Gibbs-invariance / vs exact-enumerated on a tiny fixture (exact-conditional draws ⇒ leave the target invariant) + bit-identical-when-off. **Reuses:** `felsenstein.ts` (pruning + up-down/inside-outside + the carried-CLV scorer), the partial-order MSA column iteration, and the F5.5 hooks (`stateSchema`, gibbs `operators`, `onHistoryProposed`). |
| F2.10 | Minimal envelopes for topology-change realignment (config option) | ~ | **MECHANISM SHIPPED 2026-06-30** (LaTeX `\secref{minimalrealignenvelope}` + the `(start,end,reach)` `CoordEnvelope` generalisation, `reach` bounding the trailing-D staircase, default `Lx+1` = byte-identical; `minimalRealignBand` + `minimal-envelope-pins` gate).  **Live SPRA/NNIA wiring DEFERRED (Ian-gated):** it inherits the open `local-envelope-alignsubtree-db-broken` root cause (forward `AlignNodes` scores m's sampled split-node frame, reverse `logAlignNodesProb` scores m=j's original frame ⇒ an m-keyed pin is direction-dependent), so default-on needs a frame-invariant pin derivation + the `_stat_db_minimal_envelope` flux gate.  **New item — added 2026-06-29 (Ian).** Priority: downstream (with F2.9). A SAMPLER/move-envelope optimization (the F2.x number is positional — grouped with the recent downstream additions, not a substitution model). **Two parts.** **(1) Move-selection policy (audit + config).** Intended policy: for a topology change, use the NON-realigning move (NNI, PG) when it is possible (the affected branch's matches are all cross-topology-persistent), and fall back to the realigning move (NNIA, PGA) only otherwise. **AUDIT FIRST when this is addressed:** confirm the runner actually behaves this way; if it does not, make "realign-only-when-necessary" a config option — the DEFAULT, unless a pressing reason emerges. **(2) Minimal envelope (the new feature).** When a realigning move IS used (config-driven), build the realignment envelope to realign *as little as possible*: HUG (pin, ~zero width) the match states PRESERVED across BOTH topologies — the cross-topology-invariant matches that span the intervening branches the detached-then-reattached node "slides across" (e.g. matches on branch j↔x that persist across the path j←…→l, whichever of {l,n} is closest to j — precisely the matches that would be eligible for a non-realigning move if they were the only matches on j↔x; node labels per the PGA/SPR kernel surgery, to be pinned at addressing time) — and WIDEN the envelope only to cover the non-persistent matches and the gap regions. **Motive:** make expensive topology-change-driven realignments as CHEAP (small envelope ⇒ less Forward-DP) and as ACCEPT-PROBABLE (pin the confidently-homologous matches; re-sample only what must change) as possible. **Implementation hooks:** a new envelope constructor in `envelope.ts` (alongside `FullEnvelope`/`AlignmentBandedEnvelope`/`LocalAlignmentEnvelope`/`StatePathEnvelope`), fed by the cross-topology-persistent-match set (the SAME predicate that determines non-realigning-move eligibility in PG/NNI); a config flag; wired into the NNIA/PGA realign path. **CORRECTNESS CONSTRAINT (load-bearing):** the envelope MUST be constructed SYMMETRICALLY across the move — identical forward (old→new topology) and reverse (new→old) — or detailed balance breaks. Not hypothetical: see the finding `local-envelope-alignsubtree-db-broken` (a direction-dependent fwd/rev local box ⇒ ~30× over-visit). So the persistent-match/envelope construction must be a function of the move's INVARIANT structure (the topology pair + the pinned matches), not of one direction's transient history; DB-validate (per-state flux / exact-oracle) before shipping. |
| F2.11 | Neural-guided MCMC proposals (RLOO-trained) | ✗ | **FUTURE (planned; not started).** Learn the proposal net π_θ by REINFORCE on a backward-windowed mean-squared-displacement reward, with the sibling leave-one-out (RLOO) baseline native to Multiple-Try Metropolis — reusing `reattachMTM`'s K-sibling structure + DB-exact reverse density (offline training from logged (features, action, reward) trajectories). Buildable plan: `doc/proposals/nn-mcmc-proposal-plan.md` (design note: `nn-mcmc-proposal-design.md`). |
| F2.12 | Branch-specific parameters (plugin machinery) | ✓ | **SHIPPED 2026-07-02.** The per-branch generator-dispatch machinery — an owned slot folded into each branch's Q via the Route-A prefels splice (no felsenstein.ts edit) — landed with two worked examples: the two-ratio **branch-ω** (`--branch-omega`, foreground clade ω vs background ω; `\secref{branchmodel}`) and the full **branch-SITE** model A (`--branch-site-omega`, a site×branch mixture composing per-branch dispatch with the per-site allocation; `\secref{branchsite}`, `ts/substmodels/branch-site-omega.ts`, DB-gated TV=0.00793). See F2.13 for details. |
| F2.13 | Substitution-axis selection / heterotachy plugins (S0/S1) | ~ | **S0 + S1 SHIPPED 2026-07-02 (spec-first).** The viral/pathogen substitution-model fan-out (survey: `doc/findings/substitution-model-roadmap-2026-07-01.md`). **S0 codon site-ω selection mixture (FUBAR/M8-style)** — `ts/substmodels/codon-site-omega.ts` `codonSiteOmegaPrior`, LaTeX `\secref{codonsiteomega}` in the quarantined `doc/tex/substitution.tex`: a per-column ω-class over a FIXED GY94 grid (`\eqref{eq:gy94omega}`), mixture likelihood `\eqref{eq:siteomegamix}`, per-site reassignment Gibbs + CONJUGATE weight draw `w|z~Dir(δ+n)`; literally CAT with the DP frozen to a fixed finite grid; reports per-site P(ω>1); G=1 → Goldman-Yang M0 (bit-checked). `--sample-site-omega` (61-codon model; FIXED alignment). Tests `codon-site-omega.test.ts` + `_stat_codon_site_omega_db.test.ts` (CLOSED-FORM 2-column class-pair posterior, TV<0.02). **S1 covarion / RASER (heterotachy across lineages) — global-ν v1** — `ts/substmodels/raser.ts` `buildRaserCompoundQ`/`raserPrior`, LaTeX `\secref{raser}`: a hidden rate class switches ALONG branches at sampled rate ν ⇒ the dense compound `Q = ν(F−I)⊗I + I⊗diag(r_k·Q_base)` (`\eqref{eq:rasercompound}`), reversible w.r.t. `π(k,x)=w_k·π_base(x)`; the override is the ORDINARY per-column Felsenstein on the m·A compound state (leaf residue x broadcast to {k·A+x}); ν=0 → +Γ, m=1 → base (`\eqref{eq:raserreductions}`, machine-precision). Any alphabet (DNA/protein/codon); composes with `--mixfrag` AND alignment/topology co-sampling (global scalars, no column latent). `--sample-raser`. Tests `raser.test.ts` (reductions + compound-Q reversibility) + `_stat_raser_nu_db.test.ts` (grid-vs-MCMC ν posterior). `\cite{GoldmanYang1994,MurrellEtAl2013,FitchMarkowitz1970,TuffleySteel1998,Galtier2001,PennEtAl2008}`. **S1 per-site ν (RASER increment 2) SHIPPED 2026-07-02** — `ts/substmodels/raser-persite.ts` `raserPerSitePrior` + `raserPerSiteNuPosterior` + `accumulateRaserShiftReport`, LaTeX `\secref{raserpersite}` (`\eqref{eq:raserpersitemix}`): a per-column ν-grid mixture (FUBAR-style, cell 0 = static-rate) + the shift-branch report (Nielsen-2002 stochastic map, endpoint class-change probability; the decode landmine = `augSymToClass(s, A)` with A=base-alphabet-size NOT blockSize=m·A). `--sample-raser-persite` (FIXED-ALIGNMENT, emits `<output>.raser-persite.tsv`; outputs `['site-quantity','node-label','scalar-posterior']`). Tests `raser-persite.test.ts` (decoder pin + G=1 bit-check) + `_stat_raser_persite_db.test.ts` (closed-form 9-cell class-pair posterior, TV<0.02). **F2.12 branch-site ω (the two-ratio branch model — lineage selection) SHIPPED 2026-07-02** — `ts/substmodels/branch-omega.ts` `branchOmegaPrior` + `computeLogSubBranchwise` + `foregroundBranchSet`, LaTeX `\secref{branchmodel}` (`\eqref{eq:branchmodellik}`): a per-BRANCH GY94 generator dispatch (Route-A prefels splice, NO felsenstein.ts edit; the cache landmine = per-branch key must be (class,length) not length) — a foreground clade under its own ω vs a background ω (positive selection on specific lineages). `--branch-omega "A,B"` / `--branch-omega-mode stem|clade` (61-codon; FIXED-TOPOLOGY — κ topology-keyed, but alignment + branch-length moves stay; outputs `['scalar-posterior','node-label']`). Reductions C=1→M0 + degenerate-2-class→M0 (the splice guard) + root-independence (shared-π). Tests `branch-omega.test.ts` + `_stat_goldman_yang_branch_omega_db.test.ts` (2-D (ω_bg,ω_fg) grid-vs-MCMC). **F2.12 full branch-SITE ω (Yang-Nielsen model A) SHIPPED 2026-07-02** — `ts/substmodels/branch-site-omega.ts` `branchSiteOmegaPrior`, LaTeX `\secref{branchsite}` (`\eqref{eq:branchsiteclasses}` 4-class table + `\eqref{eq:branchsitemix}` per-site mixture): the FIRST two-plugin composition (owns ONE factor) — composes the per-branch dispatch of `\secref{branchmodel}` with the per-site allocation of `\secref{codonsiteomega}`, so a foreground clade carries a FRACTION of sites under positive selection (ω2≥1) while the background is purifying/neutral. 4 classes {0,1,2a,2b}, three generators Q(ω0)/Q(1)/Q(ω2) (2b-background=Q(1), the routing landmine); ω-keyed cache; per-site reassignment + conjugate-Dir weights + ω0/ω2 slides; per-site empirical-Bayes P(positive). `--branch-site-omega "A,B"` (61-codon; FIXED alignment + topology; outputs `['site-quantity','scalar-posterior','node-label']`). Tests `branch-site-omega.test.ts` (R1-R5 bit-check reductions to 10dp) + `_stat_branch_site_omega_db.test.ts` (TV=0.00793). `\cite{YangNielsen2002,ZhangNielsenYang2005}`. **REMAINING:** the expected switch COUNT (endpoint indicator shipped); trace-averaged OutputType→renderer plumbing (final-state TSV shipped, shared with codon-site-ω); branch-SITE SBC + moving-topology/alignment (v1 fixed); Rate4Site, MutSel. |
| F3 | Time-trees, relaxed clock, tree priors, calibration, tip-dating | ~ | CORE SHIPPED (F3 increments 1–6, #104–#111, all DB-validated): Mode-2 time-tree (node times, clock rates, derived branch lengths `B_n=rate·dur`), coalescent tree prior, strict + UCLN relaxed clocks, rate–time calibration mandate, time-valid subtree-slide moves (single + MTM, gibbsSPR-in-Mode-2). **Yule pure-birth tree prior SHIPPED 2026-07-01 (spec-first, `\secref{yuleprior}`):** `ts/timetree/yule.ts` `yuleTerm` (ownsTreePrior sibling of the coalescent; density `(N-2)logλ − λL`, conjugate-Gamma λ-Gibbs, Exp root-age prior = Option 1 scale-fix), `--yule` CLI (implies `--time-tree`, mutually exclusive with `--masco`), term-codec, tests. **Constant-rate birth-death (crBD) tree prior SHIPPED 2026-07-01 (spec-first, `\secref{bdpriors}`):** `ts/timetree/birth-death.ts` `birthDeathTerm` (ownsTreePrior sibling of the Yule; origin-conditioned Nee/Stadler reconstructed density `\eqref{eq:bddensity}` with p_0/p_1 process functions + survival conditioning; identifiable reparameterisation net diversification d=λ−μ (Exp prior, multiplicative slide) + turnover ε=μ/λ (Uniform(0,1), logit slide) — no closed-form conjugate under μ>0 so both are Metropolis; ρ fixed default 1; reduces to the origin-Yule at μ=0,ρ=1 — bit-checked), `--birth-death` CLI (implies `--time-tree`, mutually exclusive with `--yule`/`--masco`), term-codec, `birth-death.test.ts` + `_stat_bd_db.test.ts` ((d,ε) slides DB-validated to marginal TV < 0.04 vs an independent importance-sampling reference). **Generative SBC for BOTH SHIPPED 2026-07-01** (`_stat_yule_sbc` χ²=3.8; `_stat_bd_sbc` (d,ε) χ²≈3–5; truth drawn from the term's exact joint by self-normalised importance resampling — NOT a forward simulator, since the crown-conditioned density's times-normaliser Z_times(θ) is θ-dependent so the joint's parameter-marginal ≠ the hyperprior; see `doc/findings/tree-prior-generative-sbc-2026-07-01.md`). **F3.3 monophyly constraints + node-age calibrations SHIPPED 2026-07-01 (spec-first, `\secref{nodecalibration}` + Extension I `\secref{pluggableattach}`):** the regraft kernel's candidate policy is now pluggable (`LogTargetTerm.attachmentPolicy.candidateFilter`, applied identically fwd+rev ⇒ DB-preserving support restriction); `ts/timetree/monophyly.ts` `monophylyConstraintTerm` (`tree.ts` `mrca`/`isMonophyletic`; `graftKeepsClades` predicate validated vs brute force; DB-validated `_stat_db_monophyly_constrained` VIOLATIONS=0 + flux maxDev 0.405) + `ts/timetree/calibration.ts` `nodeAgeCalibrationTerm` (offset+family MRCA density `\eqref{eq:nodeagecalibration}`, binds S monophyletic, providesTimeCalibration; naive-multiplicative composition w/ the Heled&Drummond-2012 double-count flagged as a documented v1 approximation); CLI `--constraint` / `--calibrate` (imply `--time-tree`, start-of-run conformity check). Extension I is the framework prerequisite for the `doc/proposals/nn-mcmc-proposal-plan.md` neural regraft (its P1 `candidateScorer` residual sits on the SAME seam). **F3.5 tip-dating (serial coalescent) SHIPPED 2026-07-01 (spec-first, `\secref{coalescent}`):** the constant-Ne coalescent's interval backbone is now the merged sampling+coalescence timeline (Rodrigo-Felsenstein 1999 — k rises at each dated tip going back, falls at each coalescence; density + Ne-conjugacy unchanged, contemporaneous = Kingman special case). `ts/timetree/coalescent.ts` `coalescentIntervals` heterochronous S; `--dates` now seeds nonzero leaf ages into the Mode-2 tree (auto-satisfies the calibration mandate); the scale-about-origin moves (timesScaling/upDown) gained a tip-date out-of-support `−∞` self-reject guard; bit-identical for contemporaneous data. Tests `coalescent-heterochronous` + `_stat_db_serial_coalescent` (node-time moves sample the serial law, MH-vs-grid). **F3 fossilised birth-death (serially-sampled) SHIPPED 2026-07-01 (spec-first, `\secref{fbd}` in the quarantined phylodynamics appendix `doc/tex/phylodynamics.tex`):** `ts/timetree/fbd.ts` `fbdTerm` (ownsTreePrior sibling of crBD; sampling THROUGH TIME at Poisson rate ψ ⇒ dated tips = fossils / serial pathogen genomes; density `\eqref{eq:fbddensity}` with process functions E(τ)=P(no sampled descendant), q(τ)=4e^{−c1τ}/D² from c1=√((λ−μ−ψ)²+4λψ), c2=−(λ−μ−2λρ−ψ)/c1; removal-on-sampling r=1, NO sampled ancestors; reuses crBD (d,ε) slides + owns `fbd.serialRate` ψ slide; at ψ=0,ρ=1 collapses EXACTLY to crBD p_0/p_1 ⇒ FBD→crBD→Yule bit-check), `--fbd` CLI (implies `--time-tree`, mutually exclusive with `--birth-death`/`--yule`/`--masco`; serial tips via `--dates`), `fbd.test.ts` (E/q ODE cross-checks + reduction bit-check) + `_stat_fbd_db.test.ts` ((d,ε,ψ) slides DB-validated on a DATED tree to marginal TV < 0.05 vs independent importance sampling). Cites Stadler2010/HeathHuelsenbeckStadler2014/MacPhersonEtAl2022/Gavryushkina2014/Stadler2013. **P0 birth-death skyline (BDSKY, R_e(t)) SHIPPED 2026-07-01 (spec-first, `\secref{bdsky}`):** `ts/timetree/bdsky.ts` `bdskyTerm` — the piecewise-constant FBD (the genomic-epidemiology effective-reproduction-number-through-time estimator); epi reparam R_e=λ/δ (per-interval skyline, LogNormal), δ=μ+ψ + s=ψ/δ (shared), removes FBD's λ>μ (R_e<1 = declining epidemic); boundary-matched E-recursion `\eqref{eq:bdskyrecursion}` + density `\eqref{eq:bdskydensity}`, reduces to FBD at L=1; ρ default 0 (serial epidemic). Design + math workflow-verified vs an independent Gavryushkina/Stadler recursion (err 2.7e-15). `--bdsky` CLI; `bdsky.test.ts` (independent numerical-ODE cross-check on ≥3 intervals + L=1 reduction + adversarial guards) + `_stat_bdsky_db.test.ts` ((R_e,δ,s) slides DB, TV<0.05). Cites LoucaPennell2020 (piecewise-constant-only identifiability). **P1a birth-death SIR (BDSIR) SHIPPED 2026-07-01 (spec-first, `\secref{bdsir}`):** `ts/timetree/bdsir.ts` `bdsirTerm` — BDSKY with the per-interval λ_i=β·S(t_i)/N PINNED by a deterministic SIR solve (Kühnert et al. 2014), giving R_0, susceptible population N, prevalence I(t); free (R_0,δ,s,N) with N fixed by default (weakly identified); reduces to constant-rate skyline as N→∞ (exact via frozen S/I0=0). Design + adversarial workflow-verified (young-edge collocation, N→∞ vs exact reduction, λ-monotonicity no-inversion guard). `--bdsir` CLI; `bdsir.test.ts` (collocation vs independent RK4 + reduction + blowup guards) + `_stat_bdsir_db.test.ts` (TV<0.05). **P1b parametric growth coalescent (exp + logistic Ne(t)) SHIPPED 2026-07-02 (spec-first, `\secref{growthcoalescent}`):** `ts/timetree/growth-coalescent.ts` `growthCoalescentExpTerm`/`growthCoalescentLogisticTerm` — the deterministic-demography sibling of the skyline (read a growth rate off dated genomes; BEAST Coalescent-Exp/Logistic). PRESENT-anchored Ne(t) (the anchoring landmine: NOT origin−age, the BDSIR flip is a category error). Exp `\eqref{eq:growthcoalexp}` bit-reduces to constant-Ne at g=0 (Object.is) + keeps the Ne0 Gamma conjugacy; logistic uses the expm1-stable interval integral. Refactored `coalescent.ts` → `coalescentIntervalList` (S stays Object.is-identical; MASCO/serial-coalescent green). `--growth-coalescent-exp`/`--growth-coalescent-logistic` (registry-auto-wired via `selectTreePrior`); `growth-coalescent.test.ts` + `_stat_growth_coalescent_db.test.ts` (exp+logistic, contemporaneous+dated, DB TV 0.007–0.025 vs independent IS). **P2 BDMM (multi-type / structured birth-death-migration) SHIPPED 2026-07-02 (spec-first, `\secref{bdmm}`):** `ts/timetree/bdmm.ts` `bdmmTerm` — the multi-type generalisation of BDSKY + the birth-death analog of MASCO (per-type R_e + forward between-type migration for structured epidemics). Coupled RK4 E-system `\eqref{eq:bdmmEsystem}` + per-lineage g-propagator `\eqref{eq:bdmmGsystem}` (g-migration cross-term +Σm_ij g_j, corrected from the design's − via g's non-negativity; FORWARD migration WITHOUT transpose — distinct from MASCO). K=1 bit-reduces to BDSKY to 7.8e-9; reuses bdsky reparam + mascot leafDemes/migrationGenerator/PositiveVectorSlide. `--bdmm` (per-leaf types via `--bdmm-deme-data`, registry-auto-wired). `bdmm.test.ts` (E==fbdE, K=1→BDSKY, MASCO limit + asymmetric-migration) + `_stat_bdmm_db.test.ts` (6 marginals TV<0.05 vs IS, asymmetric migration). **P3a PhyDyn (ODE-structured SIR COALESCENT) SHIPPED 2026-07-02 (spec-first, `\secref{phydyn}`):** `ts/timetree/phydyn.ts` `phydynTerm` — the coalescent analog of BDSIR (Volz): a deterministic SIR pins the coalescent effective size `Ne(t)=I²/(2f)=N·I/(2βS)` (`\eqref{eq:phydynne}`), giving R_0, recovery rate γ, prevalence. Two Ian-locked decisions: a sampled origin ABOVE the root (NOT origin=rootAge) + δ≡γ PURE RECOVERY (sampling is a non-removing coalescent tip process — the key difference from BDSIR's δ=μ+ψ). Route-A hazard accumulator on the same RK4 grid/interpolant as (S,I) (4e-14 vs route-B). Reductions: frozen-S ⇒ exp-growth coalescent (g=γ(R_0−1)); R_0=1 ⇒ constant-Ne serial coalescent. Registry-driven `--phydyn`. Seed-validity fix (smoke-test-caught, `[[phydyn-seed-validity-landmine]]`): `sampleInitial` seeds a valid origin from the `partial` tree (I(origin)≥#leaves, R_0>1), not the prior. `phydyn.test.ts` (16 — independent-RK4, route-A/B, reductions, guards, seed finite-logProb regression) + `_stat_phydyn_db.test.ts` ((R_0,γ,origin) DB TV<0.05 vs IS). `\cite{Volz2009,Volz2012,VolzSiveroni2018}`. REMAINING: FBD **sampled ancestors** (r<1, degree-2 nodes + SA moves, `\cite{Gavryushkina2014}`); the queued phylodynamics program (P3b EpiInf/BDMM-Prime, `doc/findings/phylodynamics-roadmap-2026-07-01.md`); structured/multi-deme SEIR PhyDyn; sampled tip-date UNCERTAINTY; a calibration-density recovery/SBC test; the Heled-Drummond calibrated-tree-prior correction (v2). |
| F3.6 | Phylogeography (Lemey discrete CTMC + MASCO structured coalescent) | ✓ | **(a) Lemey trait CTMC SHIPPED (tempered `'trait-ctmc'` factor + BSSVS + full CLI, `\secref{trait-ctmc}`); (b) MASCO structured-coalescent term SHIPPED (`mascotTerm`, `ownsTreePrior`, K=1→Kingman) with `--masco` CLI + LaTeX `\secref{masco}` both SHIPPED — v1 deferrals (future increments): single-chain only, constant-Ne, no `--trait-ctmc` compose, DB-invariance (not SBC) gates; F1.6 leafAnnotations-persistence fixed — 2026-06-30, see §0bis headline. **Serially-sampled MASCO SHIPPED 2026-07-01 (F3.6(b), `\secref{masco}` amendment): `mascotLogDensity` merged sampling+coalescence timeline (dated tip = one-hot lineage at its sampling age), `--masco`+`--dates` compose, K=1 reduces to the serial coalescent on dated fixtures (`mascot-serial.test.ts`); mascot.ts moved to `ts/phylogeo/`. Skyline `Ne(t)` still deferred.** New item — added 2026-06-11.  (a) trait CTMC fits F5.5 framework + extensions A–G without new hooks; (b) MASCO requires F3.2 time-trees / Extension H.  Both need `History.leafAnnotations?` (per-leaf static input data, ~30 LOC).  Tree-prior factor override via Extension C with new factor name `'tree-prior'` to enforce single-ownership against Yule/BD/FBD.  MASCO sampled state: tree + per-deme $N_e^{(k)}$ (constant) or $N_e^{(k)}(t)$ (skyline, $K \times T$ scalars in a flat `RealArray` slot) + $K \times K$ migration matrix $M$.  Lineage deme states marginalised in the ODE (point of the approximation).  Ancestral states for diagnostics emitted by post-hoc stochastic mapping in `ts/postproc/`. |
| F4.1 | MCC tree (TreeAnnotator-equivalent) | ✓ | `ts/postproc/mcc.ts` (`maximumCladeCredibility`, `mccToNewick` with BEAST `[&prob=…]`); `postproc-mcc.test.ts`. |
| F4.2 | Consensus MSA with per-column reliability | ✓ | `ts/consensus.ts` is a DAG-MEA decoder (Herman, Novák, Lyngsø, Szabó, Miklós & Hein 2015, *BMC Bioinformatics* 16:108, DOI 10.1186/s12859-015-0516-1) generalising the pairwise MEA decoder of Holmes & Durbin (1998, *J Comput Biol* 5(3): 493–504, DOI 10.1089/cmb.1998.5.493). Plus `ts/fsa/*` = full FSA-style pipeline (BioNJ + Fitch + pair-FB + AMAP + derivatives). |
| F4.3 | Posterior-predictive checks | ✓ | `ts/postproc/posterior-predictive.ts` — 7 default summary stats, two-sided Bayesian p-values, TSV + static HTML; `postproc-posterior-predictive.test.ts`. |
| F4.4 | Stepping-stone marginal-likelihood (Xie 2011) | ✓ | `ts/posterior/stepping-stone.ts` — `betaLadder`, `steppingStoneEstimator`, `steppingStoneBootstrapSE`, `runSteppingStone`.  Runner gained `MCMCConfig.betaPower` so each rung targets the power posterior `π_β(θ) ∝ p(D|θ)^β · p(θ)`.  16 fast tests under `posterior-stepping-stone.test.ts` (analytical constant-logL case; ladder properties; bootstrap SE; betaPower=0/0.5/1 branch behaviour; end-to-end smoke).  Generalised stepping-stone (Fan 2011) and a CLI subcommand are the residual follow-ups. |
| F4.5 | Cross-tool benchmark suite (Snakemake) | ~ | **PARTIAL: a bespoke EvolMoves-vs-BAli-Phy wall-clock bench is shipped** (`scripts/aws/balibase/baliphy-bench.sh`, matched LG08 model + wall-clock, topology-mixing + per-move profile). The Snakemake-orchestrated multi-tool suite is not built. |
| F4.6 | Checkpoint/resume (runner infra) | ✓ | `resumeMCMC` + periodic checkpoint / death-snapshot in `mcmc-runner.ts` (tested). |
| F4.6 | CLI surface for checkpoint/resume | ~ | **REMAINING: no `--checkpoint`/`--resume`/`--snapshot-interval` CLI flags — `resumeMCMC` exists + is tested but is not imported/wired into `ts/cli/evolmoves.ts`; the F4.6 trace-dashboard HTML is also unbuilt.** (Task #26.) |
| F5.1 | WGSL SMIDE Forward (strip / xodds / logmatch / reverse) | ✓ | `webgpu/kernels/wgsl/smide_*.wgsl`; production default for SMIDE per `project_rust_port_initial_2026_06_04.md`. |
| F5.1 | WGSL Felsenstein + gap-block + prefix-scan | ~ | **Felsenstein + prefix-scan SHIPPED; the gap-block GPU kernel is NOT.** `felsenstein_{upward,root_pswm}.wgsl` wired into the production WGSL→WASM→TS selector (`ts/wasm/felsenstein-wasm.ts` via `felsensteinGpuEnabled`), GPU-parity-passing `rust/tests/wgpu_felsenstein_parity.rs`; `triad_prefix_scan.wgsl` GPU-parity-passing `rust/tests/wgpu_triad_prefix_scan_parity.rs` (both validated on the RTX 2080 Ti). The `gapblock_forward_rowscan.wgsl` source is an ORPHANED draft (no dispatcher references it) — the triad gap-block runs on the TS reference tier only (`logGapBlocksProb`/`gapBlockCounts`, `hmm.ts`; used by SampleMidpoint) and was never wired to a GPU kernel. See F5.2. |
| F5.2 | Rust→WASM SMIDE + Felsenstein column + PSWM | ✓ | Production WASM defaults; same memory pointer. |
| F5.2 | Rust→WASM remaining kernels (triad gap, triad forward) | ⊘ | **WONTFIX (Ian, 2026-06-30): the triad gap/forward kernels stay on the TS reference tier — no WASM/GPU port planned.** Only SMIDE Forward + Felsenstein got WASM/GPU kernel PORTS; the triad gap-block and triad forward run on the reference (TS) tier only. **The triad-gap ALGORITHM is NOT retired** — `TriadHMM` (`tkf.ts`) and gap-block scoring (`logGapBlocksProb`/`gapBlockCounts`, `hmm.ts`) are core (SampleMidpoint uses the triad HMM); what is unbuilt is their *accelerated kernel port*. The `gapblock_forward_rowscan.wgsl` source is an orphaned draft (no dispatcher; its Rust parity tests were removed — only stale build fingerprints remain). (The prior "retired entirely in PG Pass-2, `fbd0f9e`/`56464b5`" note was wrong — those commits aren't in history.) |
| F5.5 | Plugin-system architecture (`LogTargetTerm`, `ChainState`, `applyHistoryProposedHooks`) | ✓ | `ts/priors.ts` — typed interface, hook helper, codec registry sketch; first concrete term `exponentialBranchLengthPrior`. |
| F5.5 Stage 1 | Wire `onHistoryProposed` into the runner | ✓ | `ts/mcmc-runner.ts::tryPruneGraftMove` calls `applyHistoryProposedHooks` after PG/PGA kernels return, folds returned `logHR` into M-H acceptance.  2 tests under `priors-onHistoryProposed-wire.test.ts`. |
| F5.5 Stage 2 | `ChainState.extra` tracking through runner + snapshot/resume | ✓ | `currentExtra: Map<string, StateSlot>` tracked in `runMCMC`; initialised from `term.sampleInitial`, patched by accepted PG/PGA's `proposedExtra`, persisted to `MCMCSnapshot.extra` via `serializeExtra`/`deserializeExtra`, restored on `resumeMCMC` via `MCMCConfig.resumeExtra`.  4 tests under `priors-extra-state.test.ts` (sampleInitial population, accept-time patch survival, snapshot/resume round-trip, back-compat for legacy snapshots without `extra` field, no-op for terms without `onHistoryProposed`).  Unblocks F3.4 relaxed clock. |
| F5.5 Phase 3a | Canonical slot registry — sampled-state slots fold into TKF92Params | ✓ | **Refactored 2026-06-10** from the original `LogTargetTerm.paramsOverlay` method to a model-specific canonical slot registry.  `ts/tkf.ts` exports `TKF92_SLOT_SPECS` (currently `'indel.multiplier'`, `'gtr.exchangeabilities'`, `'gtr.frequencies'`) + `tkf92ParamsFromState(extra, baseParams) → TKF92Params` reader (returns baseParams by identity when no canonical slot is set — zero overhead).  `ts/priors.ts` exports `validateCanonicalSlotOwnership(terms, registry)` invoked at chain start to catch kind mismatches and multi-term ownership conflicts.  Runner drops the `currentParams` cache + accept-time rebuild logic entirely; `evalLL` re-derives via `tkf92ParamsFromState` on every call.  Improvements over the old paramsOverlay: (a) order-dependence eliminated, (b) ownership conflicts caught at chain start, (c) slot kinds validated, (d) discoverable for external plugin authors, (e) self-documenting via the `doc` field.  17 tests under `priors-sampled-params.test.ts`. |
| F5.5 Stage 2B | Scheduling term-provided operators alongside built-in move types | ✓ | `Operator.weight?: Real` added; runner flattens `terms.flatMap(t => t.operators)` at startup, sums weights into `totalWeight`, dispatches via a discriminated `MoveSelection`.  When a term-op is selected: call `op.propose(chainState, rng)`, assemble newParams via Phase 3a, evaluate new logL + logPrior, M-H accept on `logHR + targetDelta`.  New `MoveType` variant `'termOperator'` (lumped) + `MCMCResult.termOpAcceptanceCounts: Map<termName.opName, ...>` (per-op breakdown).  4 tests under `priors-term-operators.test.ts`.  This is the LAST F5.5 piece — F2.1 GTR is now a single-file addition (Dirichlet operators on exchangeabilities + frequencies, paramsOverlay assembling Q). |
| F5.5 ext A | Named tempering-axes registry | ✓ | Landed 2026-06-11 (`ca74f2a`).  `TKF92Params.temperatures: Map<string, Real>` + `getTempAxis(p, axisName)`.  Built-in `'sub'` / `'indel'`; plugins register `'coup'`, `'clock'`, etc.  Backward compat via fallback. |
| F5.5 ext B | Decomposed logProb | ✓ | Landed 2026-06-11 (`ca74f2a`).  Optional `LogTargetTerm.logProbDecomposed?(state) → Map<axisName, Real>`.  Per-axis tempering via `sumTermLogProbsTempered`. |
| F5.5 ext C | Likelihood-factor override registry | ✓ | Landed 2026-06-11 (`ca74f2a`).  `LogTargetTerm.likelihoodFactorOverrides`, `'substitution-felsenstein'` first; `makeTKFLogLikelihood(params, factorOverrides?)`; `validateLikelihoodOverrideOwnership`. |
| F5.5 ext D | StringMap + RealMap slot codecs | ✓ | StringMap `ca74f2a` (2026-06-11); RealMap `bf3eb1a` (2026-06-11).  RealMap powers F3.2 `'tree.branchLengths'` canonical slot. |
| F5.5 ext E | Gibbs operator variant | ✓ | Landed 2026-06-11 (`ca74f2a`).  `Operator.kind?: 'gibbs'` accepts deterministically; NaN logAccept still throws. |
| F5.5 ext F | Operator adaptation hook | ✓ | Landed 2026-06-11 (`122f947`).  `Operator.adapt?({acceptanceRate, iter, isBurnIn})` called every 100 iters during burn-in.  Unblocks F5.6 (auto-adaptation for every existing slide op via the hook). |
| F5.5 ext G | Topology-validity hook | ✓ | Landed 2026-06-11 (`122f947`).  `LogTargetTerm.isValidHistory?(history)`; runner force-rejects accepted moves on violation.  Unblocks F3.3 calibration + F3.5 tip-dating constraint shortcuts. |
| F5.5 | BEAST XML → plugin importer | ~ | **PARTIAL: a read-only BEAST XML parser is shipped** (`parseBeastXML`, `ts/io/beast-xml.ts`, `io-beast-xml.test.ts`) — extracts taxa / alignment / model fragments; NOT yet wired to the plugin framework or a CLI `import` path. |
| F5.5 | Worked third-party plugin example (Ka/Ks) | ✓ | **SHIPPED 2026-07-01.** The Goldman–Yang (1994) M0 codon Ka/Ks sampler (`ts/substmodels/goldman-yang.ts`, `goldmanYangKaKsPrior`) — the reference "own a factor + resample a scalar" plugin (plugin-author-guide worked exemplar). Owns `codon.omega` (+ optional `codon.kappa`) `RealArray` slots; overrides `'substitution-felsenstein'` (ext C) by rebuilding a 61-codon reversible GY94 `Q = π_j·(ts?κ:1)·(nonsyn?ω:1)` (unit-rate normalised) from ω/κ and scoring the shared `computeLogSub` (factored out of `makeTKFLogLikelihoodComponents`); resamples ω/κ via multiplicative log-space RW Metropolis slides (proposal HR `log(x'/x)`; ARR σ-adaptation via ext F). Priors Gamma(ω), Gamma(κ). Built on the F2.3 codon machinery (prefix-code alphabet + genetic-code table). **Validated:** `goldman-yang.test.ts` (18 tests — Q reversibility / ts-tv / syn-nonsyn / unit-rate, prior density, override == `computeLogSub`, operator logHR) + `_stat_goldman_yang_omega_db.test.ts` (grid-vs-MCMC ω-posterior detailed-balance gate). Site-specific ω (M1a/M2a/branch-site) remain future → F2.12. |
| F5.5 | Plugin author guide (one-page A–G reference) | ✓ | `doc/plugin-author-guide.md` (2026-06-11). |
| F1.6 | Per-leaf annotation data plumbing | ✓ | Foundational (`9058462`): `History.leafAnnotations` + `LEAF_ANNOTATION_SPECS` + `validateLeafAnnotations`/`loadLeafAnnotationsTSV`/`mergeLeafAnnotations`. **Consumer helpers SHIPPED 2026-06-30:** `--leaf-annotations feature=file` / `--dates` CLI; Stockholm `#=GS` parser; Newick `[&kind=…]` (via `stripNewickMetadata` in `parseStockholm`, bracket-free trees byte-identical); manifest schema (`leafAnnotationAbsPaths`, launch-reproducible). Parse-raw-then-coerce-once; sidecar wins over `#=GS`; DB-neutral (no input ⇒ byte-identical, gated by the full-suite golden). Still library-only (→ BEAST importer, F5.5): BEAST `<attr/>`/`<date/>` → `leafAnnotationsFromBeastTaxa`. |
| F3.2 Phase 1 | Branch-length migration to canonical slot | ✓ | Landed 2026-06-11 (`611ebfd` → `125df75`, 4 commits).  Canonical `'tree.branchLengths'` slot via `branchLengthsFromState` factory; all operators (TS/BS/PG/PGA/NNI/NNIAlign/AS/AB/AN) write via `proposedExtra`; attachment-point logic factored.  Bit-identicality regression test (`branch-length-migration-bit-identical`) pins post-migration trajectory.  See `doc/migration-playbook.md` for the four-stage template (reusable for F2.6 seqLen migration). |
| F3.2 Phase 2 | Time-tree representation (Mode 2) | ✓ | Shipped via the F3 core (increments 1–6, #104–#111, all DB-validated).  `ts/tree-state.ts`: canonical slots `nodeTimes` / `clockRates` / `root`, `deriveBranchLengths` (`B_n = rate·duration`), `isTimeTreeMode` / `validateTreeStateMode`, calibration mandate (`validateCalibrationMandate`).  Mode-2 operators (node-height, times-scaling, up-down, clock-rate slide/swap, time-valid subtree-slide single + MTM) in `mcmc-runner.ts`.  See `f3-timetree-build`. |
| F6.1 | EvolBrew web dashboard (v1 → v2 → v3 tiered) | ✗ | Decision resolved 2026-06-11.  Three-tier roadmap: v1 BEAUti-faithful config-builder (~2000 LOC, M-tier); v2 in-browser launcher + live dashboard via WASM (+500 LOC, S-tier); v3 checkpoint-edit-resume (+1000 LOC, M-tier — marquee feature, no competing Bayesian phylo tool offers it).  Proposal: `doc/plans/evolbrew-dashboard.md`.  Depends on F1.6 manifest schema extension + ≥3 plugin descriptors for v1; v2 needs F5.2 WASM engine (already shipped); v3 leverages F1.3 snapshot/resume + F5.5 extension F adaptation hook (both shipped). |
| F5.6 | Adaptive operator scaling (Atchadé-Roberts-Rosenthal) | ⊘ | **WONTFIX (Ian, 2026-06-30): treeScale/branchScale aren't a meaningful bottleneck, so no adaptive versions planned.** (Open check: confirm the adaptive-operator-scaling × other-features intersection is covered in the combination/interaction matrix.) Prior notes: Replica-swap targets 0.234; AND the F5.5 ext-F `Operator.adapt({acceptanceRate,iter,isBurnIn})` hook (called every 100 iters during burn-in) now drives diminishing-adaptation step-size tuning for every parameter-move slide toward target acceptance ~0.44 — GTR exch/freq, indel κ/rate/r, +Γ α, +I p_inv all self-tune. Remaining: the built-in continuous moves (treeScale, branchSlide) don't yet route through the hook. |
| F5.7 | Auto-tune operator weights | ✓ | M3 PB-12 screen complete (F-std/F-hard/F-big); production config = alignBranchFull workhorse + NNI default-on, band irrelevant, treeScale small-tree-only (`findings/m3-alignbranchfull-screen.md`). |
| F5.8 | IUPAC ambiguity + missing data | ✓ | **All three tiers** (`ts/iupac.ts`): degenerate codes (R/Y/N, B/Z/X, …) decode to multi-one-hot leaf observations via the shared `buildObservationMap` (felsenstein.ts) — exact marginalisation. The WASM (`rust/src/{felsenstein,wasm_api}.rs` obs→augmented CSR table) and WGSL (host-side leaf-init) Felsenstein kernels consume the same table, so all tiers agree: full suite bit-identical for canonical residues; `felsenstein-degenerate.test.ts` pins TS == marginal, `_diag_wasm_degenerate_parity.test.ts` pins WASM ≡ TS (root PSWM + LL). Tolerant FASTA/Stockholm parse (uppercase, `-/./~` gaps, `--strict-input` to reject vs lenient-wildcard); degenerate residues round-trip on output; fixes the `-∞` initial LL on raw BAliBASE. WGSL ≡ WASM confirmed on GPU (`run-felsenstein-prod-parity.ts` injects degenerate residues; 2× RTX 2080 Ti). See `doc/archive/hands-free-and-tolerant-input.md`. |
| F5.10 | Content-addressable column + tree cache | ✓ | **Core SHIPPED + validated** (#62/#63): two-level `paramsHash(Q)`→length **branch-exponential cache** + `paramsHash`→canonical-column-descriptor **column-result cache** + the `TabulatedRateMatrix` time-grid tabulator (`--tabulate-time-grid`); these back F2.4 per-rate-category scoring, and the `columnCoordsKey` content-hash question is CLOSED. ⊘ The further cross-history **tree-hash** Felsenstein memo is **wontfix**: its only stated purpose was "porting `~/tkfdp` into a shared cache", but `~/tkfdp` is the public (pruned) mirror of `~/tkf-dp` — TKF-DP *coevolution* (Potts + dynfield), NOT CAT-style DP-clustering — and F2.5b already shipped complete with its own caching. Revisit only if cross-rung/chain column reuse becomes an actual perf need. |
| F6a | Graphical UI / config builder | ✗ | No GUI yet — see F6.1 (EvolBrew web dashboard / BEAUti-faithful config builder). |
| F6b | Documentation, tutorials & validation campaigns | ~ | Docs extensive (`doc/`, `doc/plugin-author-guide.md`, per-plugin references) and validation campaigns documented (`doc/findings/balibase-*`, `2x2-*`). Remaining: end-user tutorials / getting-started guide. |

**Roll-up (refreshed 2026-06-23).**  Shipped since the original audit: all of F1 (NEXUS/BEAST/Newick-meta IO, Tracer/TreeAnnotator/BAli-Phy/MrBayes writers, manifest+`launch`, the full F1.4 diagnostics + autopilot, F1.5 oracle/SBC, F1.6 leaf-annotation foundation); the **entire F5.5 plugin framework** (Stages 1/2/2B/3a + extensions A–G + author guide); **F2.1 GTR** (DNA+protein, exch/freq sampling, unit-rate-normalized #163), **F2.4 +Γ/+I**, and **indel λ/μ/r sampling** — i.e. λ, μ, r, ρ, π, α, p_inv are all now resampleable; **F3 time-trees + relaxed clock core** (Mode-2, coalescent, strict/UCLN, calibration mandate, time-valid moves); **F4.1 MCC, F4.2 consensus-MSA, F4.3 posterior-predictive, F4.4 stepping-stone, F4.6 checkpoint/resume**; **F5.1/F5.2 GPU+WASM kernels, F5.8 IUPAC, F5.10 caches (core)**, the pluggable-final-target infra (#157), and the CLI↔manifest drift guard (#159).

Genuinely remaining, roughly by leverage-per-PM:

1. **F2.3 codon models** — design now fixed (Ian, 2026-06-23): tokenize into triplets via a multi-character-token alphabet upgrade with a prefix-code uniqueness check; the 61-codon ω-rate-matrix drops into the existing GTR/+Γ/+I + Felsenstein + #163-normalization machinery.  Opens the DNA-coding adoption story.
2. **F2.5b (TKF-DP coevolution — Potts + dynfield)** — ✓ SHIPPED (`--sample-tkfdp` / `--sample-dynfield`, own caching, DB+SBC-validated).  This is what `~/tkfdp` (the public mirror of `~/tkf-dp`) does; it is NOT CAT-style column DP-clustering.  **F2.5 CAT** (PhyloBayes-style per-column class DP) remains a SEPARATE open task (#23).
3. **Complete F3** — Yule + constant-rate birth-death tree priors SHIPPED (2026-07-01); remaining: FBD tree prior, full calibration-node + monophyly constraints (F3.3), tip-dating (F3.5), generative Yule/crBD SBC; then **F3.6 phylogeography** (Lemey trait CTMC fits the F5.5 framework as-is; MASCO needs Mode-2 + a `'tree-prior'` factor override).
4. **F2.6 partitions** + **F2.7 ModelFinder sweep** — reuse the F3.2 canonical-slot migration playbook for the per-partition seqLen/params split.
5. **F6.1 EvolBrew dashboard** (v1 config-builder → v2 WASM launcher → v3 checkpoint-edit-resume) and **F4.5 cross-tool benchmark suite** — adoption surface; v2/v3 leverage already-shipped WASM + snapshot/resume.
6. **F6a GUI** (EvolBrew dashboard) and **F6b docs/tutorials** — the long tail. (Dropped/wontfixed since this list was written: F5.3 JAX, F5.4 BEAGLE, F5.9 codon-frame indels, and the F5.10 cross-history tree-hash layer.)

The headline shift since the original audit: the substitution/indel **parameter-sampling** story and the **time-tree/relaxed-clock** story are both now real, so the residual PM is dominated by codon/CAT/partitions, tree-prior breadth, and the adoption surface (dashboard, benchmarks, GUI) rather than by core kernel gaps.

---

## 1. Phase overview

Five phases, sequential but with internal parallelism between the
language-port track (JAX, Rust/WASM) and the algorithmic-breadth
track (models, priors, moves):

| Phase | Theme | Tier | Months | Parallelisable with |
|---|---|---|---|---|
| **F1** | Foundational correctness + I/O parity | L | 6–10 | — |
| **F2** | Model breadth (subst, indel, sites, partitions) | XL | 10–18 | F3 |
| **F3** | Tree priors + relaxed clock + dating | L | 8–12 | F2 |
| **F4** | Posterior summaries + model comparison + adoption ecosystem | L | 6–10 | F5 (start) |
| **F5** | Performance + plugin system + ports (WebGPU + Rust/WASM; JAX optional) | XL | 12–24 | (some pieces overlap F4) |
| **F6** | Polish, GUI, real-world validation campaigns | M | 4–8 | — |

End-to-end honest estimate: **48–82 person-months of focused work**,
i.e. 3–5 calendar years at the user's expected allocation. The
prioritisation heuristic in §11 says what to drop if N years isn't
enough.

Each phase below is structured: **Goal · Scope · Effort · Dependencies
· Validation criteria**.

---

## 2. Phase F1 — Foundational correctness, I/O, and reproducibility

**Goal.** Ship a CLI that reads standard formats, writes traces other
tools can read, never silently fails, and whose statistical
correctness is verified against an external oracle on a richer fixture
set than what `experiments/oracle/` covers today.

### F1.1 Standard input formats (S)
- **NEXUS reader** (Mesquite-compatible subset): DATA, TREES,
  CHARSET, partition definitions, taxon translation tables.
- **FASTA reader** for unaligned input (with optional NJ initial
  alignment via existing TS code paths).
- **Newick** with metadata-comment extensions
  (`[&support=…,length=…,height_95_HPD={a,b}]`) for reading BEAST /
  TreeAnnotator output back in.
- **BEAST XML import** (read-only, partial): "round-trip the
  BEAST tutorial example" is the bar, not full coverage.

### F1.2 Standard output formats (S–M)
- **BEAST-compatible `.log` trace** (Tracer-compatible TSV).
- **TreeAnnotator-compatible `.trees`** (NEXUS TREES block with
  `[&prob=…]`).
- **BAli-Phy-compatible MAP alignment** (FASTA + per-column
  reliability side-car).
- **MrBayes-compatible `.t` / `.p`** for pipeline consumers.
- All opt-in by flag; native Stockholm stays default.

### F1.3 Error-handling and reproducibility hardening (S)
- Eliminate the remaining bare `try/catch` proposal swallowers.
- Single config-file convention (JSON or YAML) that fully
  determines a run; `evolmoves launch config.yaml` produces
  byte-identical traces from the same seed and data.
- Seed-swept replicates as a first-class CLI mode
  (`--replicates 8 --seed-base 20260603`); outputs go to
  `runs/<run_id>/chain_<n>/` with a `manifest.json` recording
  config + git sha + tool version.

### F1.4 Convergence diagnostics (M)
- **Multivariate R̂** of Vats & Knudson 2021 (improved variance
  estimator; usable on a single chain). *Citation note: Vats &
  Knudson, "Revisiting the Gelman–Rubin Diagnostic", Statistical
  Science 36(4), 2021; verify quote before adding to `refs.bib`.*
- Per-parameter and joint R̂ + ESS in the trace header.
- **Auto burn-in detection** by Geweke-style sliding-window tests,
  with "drop first 10%" fallback. Opt-in via `--auto-burn-in`.
- Topology-trace ESS via symmetric-difference autocorrelation
  (already in `diagnostics.ts`; surface it).
- **Alignment-trace ESS** — not standard in BEAST land; a
  distinctive value-add because joint inference makes alignment
  ESS a first-class diagnostic.

### F1.5 Oracle harness extension (M)
- Extend `experiments/oracle/` to GTR for DNA and LG for protein,
  plus 4- and 5-leaf topologies (emit `RateMatrix` → Machine Boss
  JSON, then compose).
- Resolve the SBC blocker (`SampleSubtree` / `AlignSubtree`
  small-tree mixing failure noted in `experimental-plan.md`) and
  run Tier 1.6 SBC on the full TKF92 4-leaf case.

**Effort tier.** L (≈ 6–10 PM). I/O is mostly mechanical but BEAST
XML import has long tails; convergence diagnostics need careful
testing; SBC needs the kernel-mixing fix from the experimental plan.

**Dependencies.** None external; the
`experiments/oracle/` and `recovery.ts` harnesses already exist.

**Validation criteria.**
- Read in BEAST XML for the BEAST tutorial primates dataset; run
  EvolMoves; load output `.log` in Tracer; ESS / trace plots
  display correctly.
- SBC histogram (`R = 1000` replicates) flat for all scalar
  parameters at the 4-leaf cell.
- Round-trip: NEXUS-in → run → NEXUS-out → re-read produces an
  identical `History` value.
- `evolmoves launch config.yaml` produces bit-identical traces from
  the same seed across two runs.

### F1.6 Per-leaf annotation data plumbing (S–M)

Cross-cutting input-data infrastructure required by F3.3 calibration
nodes, F3.5 tip-dating, F3.6 phylogeography (Lemey trait CTMC + MASCO
demes), and any future plugin that needs per-leaf static input data
not part of the sequence alignment.  Equivalent in role to BEAST's
BEAUti-emitted `<taxon><date/><attr/></taxon>` blocks in the XML
config: per-leaf static data carried into the chain at start, never
sampled, available to LogTargetTerms via a stable read interface.

**Architectural choice — manifest as the canonical artifact.**  The
existing F1.3 `manifest.json` + `evolmoves launch <manifest>` work
already establishes the manifest as the per-run canonical artifact
(records resolved options, input paths, parameters, git SHA,
EvolMoves version).  We extend it with a `data.leafAnnotations`
field carrying every per-leaf annotation the chain consumes.  The
manifest is BEAST XML's role-equivalent — one file, all run state,
versionable, runnable verbatim via `evolmoves launch manifest.json`.
The `launch` round-trip must preserve every annotation byte-exact.

**History extension.**  One new optional field:

```typescript
interface History {
  // ... existing fields
  /** F1.6 — per-leaf static input data, keyed by annotation kind name
   *  (e.g. 'phylogeography.deme', 'sampling.date', 'trait.location').
   *  Plugins read; never written during the chain.  See
   *  LEAF_ANNOTATION_SPECS for registered kinds + per-kind value types. */
  leafAnnotations?: Map<string, Map<Node, unknown>>;
}
```

The inner map's value type is `unknown` because different annotation
kinds carry different value types (strings for demes / traits;
numbers for dates; structures for paired-site coordinates).  The
registry (below) declares the per-kind type and validates at chain
start.

**Annotation kind registry (`LEAF_ANNOTATION_SPECS`).**  Analogous
to `TKF92_SLOT_SPECS` and `TREE_STATE_SLOT_SPECS`: declares each
annotation kind name, its value type, optional validation rules,
and the plugin that consumes it.  At chain start a validator walks
loaded annotations against the registry, catching typos (`'phylo.deme'`
vs the registered `'phylogeography.deme'`), wrong value types, and
required-but-absent annotations (a MASCO chain without a deme for
every leaf fails fast).

```typescript
export const LEAF_ANNOTATION_SPECS = {
    'phylogeography.deme':  { valueType: 'string',  consumer: 'masco-prior + lemey-ctmc' },
    'sampling.date':        { valueType: 'number',  consumer: 'tip-dating + relaxed-clock-priors' },
    'trait.location':       { valueType: 'string',  consumer: 'lemey-ctmc' },
    'trait.host':           { valueType: 'string',  consumer: 'lemey-ctmc' },
    // ... future kinds register here
} as const satisfies Record<string, LeafAnnotationSpec>;
```

**Input paths — multiple sources, one internal representation.**
CLI users author by whichever path is most convenient; all paths
populate the same `History.leafAnnotations` map at chain start.
Plugins never see which source was used.

| Source | Format | Used for | Implementation note |
|---|---|---|---|
| Manifest `data.leafAnnotations` | JSON | Canonical / `launch` reads | New manifest schema field; round-trip preserves byte-exact |
| Sidecar TSV via CLI flag | `taxon\tvalue` | Quick CLI use, one TSV per kind | `--annotation phylogeography.deme=demes.tsv` |
| Stockholm `#=GS` line | `#=GS taxon DE kind=value` | Embed in alignment file | Extend existing Stockholm reader |
| Newick `[&kind=…]` on leaves | tree metadata | Embed in tree file | `ts/io/newick-meta.ts` already exists |
| BEAST XML `<date/>` + `<attr/>` | XML element | Import BEAUti analyses | Extend `ts/io/beast-xml.ts` |
| Regex parse of taxon names | `--parse-dates '(\d{4})'` | The BEAUti Tip Dates pattern | Small CLI helper |

**Source precedence (conflict resolution).**  When multiple sources
populate the same `(kind, leaf)` cell, precedence is:

1. Manifest `data.leafAnnotations` (authoritative; `launch` truth).
2. Explicit CLI flags (`--annotation kind=file.tsv`,
   `--parse-dates '…'`).
3. File-embedded annotations (Stockholm `#=GS`, Newick `[&…]`,
   BEAST XML `<attr/>`).

Any conflict is logged loudly at chain start (a warning line per
disagreement, listing kind / leaf / source-1-value / source-2-value).
The manifest written for `launch` always contains the resolved value;
re-running from a manifest is deterministic.

**Effort.**  ~250 LOC total, mostly in `ts/io/` and `ts/history.ts`:

- `History.leafAnnotations` field + ts-level `Map<…>` machinery: ~30 LOC.
- `LEAF_ANNOTATION_SPECS` registry + chain-start validator: ~30 LOC.
- Manifest schema extension + `launch` round-trip: ~50 LOC.
- Per-input-format readers (Stockholm `#=GS`, Newick `[&…]`,
  BEAST XML `<attr/>`/`<date/>`, sidecar TSV, regex parser): ~80 LOC
  spread across the existing readers.
- CLI flag wiring (`--annotation kind=file.tsv`,
  `--parse-dates`): ~30 LOC.
- Conflict-resolution + log lines: ~30 LOC.

**Foundational subset (can land independently of plugin work).**
The first ~90 LOC — History field + registry + validator + sidecar
TSV loader + CLI flag — is foundational and unblocks all downstream
F3.x plugin work without requiring any specific plugin's
existence.  Empty annotation kinds register fine; plugins extend
the registry when they land.

**Dependencies.**  None.  Foundational subset can land any time;
input-format extensions can land alongside each downstream
plugin's first use.

**Validation criteria.**
- Round-trip: manifest with `data.leafAnnotations` round-trips
  byte-exact through `launch`.
- Stockholm `#=GS` + sidecar TSV + manifest each independently
  produce the same `History.leafAnnotations` map for the same
  underlying data.
- Chain-start validator throws on (a) unregistered kind names, (b)
  wrong value types, (c) annotations referencing leaves that don't
  exist in the tree, (d) required-but-absent annotations
  (MASCO without deme labels, tip-dating without any dated leaf).
- BEAST XML import round-trips a published BEAUti-generated
  phylogeographic analysis: posterior summaries within MC noise of
  the BEAST-published values.

---

## 3. Phase F2 — Model breadth: substitution, indel, site classes,
partitions

**Goal.** EvolMoves should support the substitution-model menu that a
working phylogeneticist expects in 2026, with TKF92 still as the
indel layer (and `r → 0` recovering TKF91). Without this, no real
biological dataset can be analysed properly.

### F2.1 DNA substitution models (M)
Full **GTR** with the standard nested subset: HKY85, F84, K80,
K81/K3ST, JC69, F81 — each as a constraint of GTR with shared
rates / fixed freqs. Equilibrium freqs sampled (Dirichlet, default
α=1) or fixed via `--fix-freqs`; GTR exchangeabilities sampled as
a Dirichlet 6-vector with one rate anchored for identifiability.
*The matrix infrastructure already exists in `submat.ts`
(`DenseRateMatrix` with non-uniform π); the gap is the
parameter-sampling moves.*

### F2.2 Protein substitution models (S–M)
- Existing LG, JTT, WAG; add **Dayhoff**, **mtREV**, **HIVw**,
  **HIVb** as standard fixtures.
- **Empirical-frequency variants** (LG+F etc.): sample protein
  freqs from data, keep LG exchangeabilities.

### F2.3 Codon models (L)
- **M0** (single ω = dN/dS), **M1a/M2a** (selection inference),
  **branch-site** (foreground branches).
- **Frame-preserving TKF92 indel mode** (mandatory): indels in
  multiples of 3. Specify the model in codon-alphabet space
  directly — each codon is an indel-emitting alphabet symbol;
  the 61-codon Q matrix is tractable in `DenseRateMatrix` with
  eigendecomposition + per-branch matrix-expm cache.
- Ka/Ks generalises to "ω as a sampled parameter at any
  partition level" — concretely answering the user's
  "additional parameters and kernels for sampling them"
  requirement.

### F2.4 Site mixtures and rate heterogeneity (M)
- **Discretised-Γ rate multipliers** (Yang 1994 quantile
  discretisation, 4-category default); α sampled (Exp(1) prior).
- **Invariable-sites class** `+I`. The `+I+Γ` identifiability
  concern is warned about at config-load but not refused
  (matches mainstream tools).
- **Site-heterogeneous mixtures**:
  - **C10/C20 protein profile mixtures** (Quang et al. 2008)
    as fixed-mixture `BlockyRateMatrix`.
  - **CAT** (PhyloBayes-style Dirichlet-process mixture) is a
    far larger undertaking — see F2.5.

### F2.5 CAT / Dirichlet-process site mixtures (XL, optional)
Proper CAT needs per-site latent class assignment, DP
splitting/merging moves, shared exchangeabilities across classes.
This is PhyloBayes' moat. Options: (a) full CAT-GTR; (b)
CAT-Poisson (uniform exchangeabilities, freq vectors only —
captures most of CAT's empirical gain on deep phylogeny); (c)
skip and recommend PhyloBayes. Recommended: (b) first; escalate
to (a) only on user demand.

Implementation prerequisite: **F5.10** (content-addressable
column + tree cache) — without it, every DP split/merge proposal
re-Felsensteins every column in the affected classes; with it,
proposals score in O(1) per column lookup.

### F2.5b Dirichlet-process column clustering for coevolution (XL, depends on F5.10)

_Specified by user 2026-06-10._

A distinct DP-mixture model from F2.5 CAT: the latent classes are
COLUMN-WISE clusters (groups of columns whose joint posterior reflects
covariation), not pure substitution-class assignments.  Each cluster
shares a per-cluster parameter set (substitution params, +Γ rate, ...);
the assignment posterior captures observed coevolution between columns.

The user's prior implementation lives in `~/tkfdp` and predates the
EvolMoves codebase; the port consists of (a) factoring out the
canonical-hash + cache layer (F5.10), (b) defining a
`columnDpClusteringTerm` `LogTargetTerm` whose `stateSchema` includes
the column-to-class assignment slot and the per-class params slots,
(c) writing the standard DP split/merge/swap operators on the
assignment slot, (d) `paramsOverlay` returning a partition-tagged
TKF92Params whose Felsenstein consumer reads the per-class params at
each column.

**Column-changing moves.**  Topology / full-realignment moves invalidate
covariant pairings.  The strict path is to **sample $(A,B)$ jointly** and
**decompose** any pair-invalidating operation into exact sub-moves —
unpair (remove the edge) → realign → repair (`reassignColumns`) — which is
exact with no AIS and no carried weight (the construction the user's `~/tkf-dp`
sampler already uses).  Two non-strict shortcuts are **dropped**: the
deterministic re-singleton + post-hoc sweep (non-involutive carry → biased),
and the pseudo-marginal AIS scheme (stored-$\hat Z$ carry-over → stickiness +
stale denominator).  Fixed-alignment and column-preserving runs are exact
immediately.  The one genuinely new plugin piece is an F5.5 extension
(term-supplied alignment-envelope-coords proposer — the "realign between pinned
columns" kernel already exists as `AlignSubtree` + `LocalAlignmentEnvelope`,
just not plugin-exposed).  AIS/annealing survives only as an optional
*efficiency* accelerator (tempered-transitions form, no stored weight) for
lock-in.  Design + open questions: `doc/plans/ais-partition-reinstantiation.md`
Appendix R (esp. R.9); plan: `doc/archive/f25b-dp-column-clustering.md` §4bis.

### F2.6 Partitioned models (M)
Partition columns (codon position, genes, structural classes)
and assign different models, with **linked vs unlinked params**
per partition. The target log-density factors cleanly but
proposal kernels must respect partition boundaries. Without
this many real-world analyses are impossible.

**Plugin framework adequacy.**  Fits the F5.5 plugin framework
+ extensions A–G + Extension C's likelihood-factor override
(per-partition substitution-Felsenstein hooks).  No new hooks.

**`seqLen` ownership migration (concurrent with F3.2's
branch-length migration).**  `history.seqLen` is currently a
direct field that topology moves mutate.  Under F2.6, the
canonical sequence-length state is partition-aware (per-partition
sequence lengths); the same pattern as `'tree.branchLengths'`
applies — define a canonical slot (e.g.
`'sequence.lengths'` for a single global partition, or
`'sequence.partitionedLengths'` for the partitioned case),
write a `seqLenFromState(extra, tree, baseSeqLen)` factory,
migrate operators to write to `extraPatch` instead of mutating
`history.seqLen` directly.  This is the same migration
mechanically as the one F3.2 does for branch lengths; doing both
under one canonical-slot framework is what makes the
substitution-model parallel hold for downstream consumers.

### F2.7 Substitution-model selection (S)
ModelFinder-style AIC/BIC/AICc sweep via ML pre-fits on a
starting tree. Output: `evolmoves modeltest input.fasta`
subcommand recommending a model. Cheap, reduces friction.

**Effort tier.** XL (≈ 10–18 PM, depending on CAT scope). Codon
models alone are M-to-L; partitions are M; CAT-full is L on its
own.

**Dependencies.** F1 (need config + I/O before sweeping models).
Cross-references F5 (each model needs JAX/Rust ports if those land
before F2 finishes).

**Validation criteria.**
- Per-model unit tests for the rate-matrix builder vs known
  reference values from BEAST / MrBayes outputs on a single
  fixed alignment.
- Oracle harness (F1.5) extended to GTR+Γ on the 4-leaf cell.
- Per-model recovery experiments (extend
  `ts/experiments/benchmarks/recovery.ts`) at sufficient
  sequence length that the model is identifiable.
- For each codon model, a positive-selection test on a known
  dataset (e.g. the Tang et al. HIV envelope alignment) reproduces
  PAML / HyPhy's per-site ω classification.

---

## 4. Phase F3 — Tree priors, relaxed clock, calibration

**Goal.** Time-trees, divergence-date estimation, viral phylodynamics.
These are what BEAST is for and where BAli-Phy is weak; with
F2 + F3 we have feature parity for the classical applications
plus the alignment-uncertainty story BEAST cannot tell.

### F3.1 Tree priors (M–L)
- **Yule** (pure-birth, λ), **birth-death** (λ, μ, ρ-sampling),
  **birth-death sampling** (Stadler 2010, explicit tip-sampling
  fraction), **fossilised birth-death** (Heath, Huelsenbeck,
  Stadler 2014 — modern default for tip-dated analyses; requires
  sampled-ancestor moves).
- **Coalescent priors**: constant-Ne (Kingman), exponential-
  growth, Bayesian skyline (Drummond et al. 2005,
  piecewise-constant), and Skygrid (Gill et al. 2013, smooth
  temporal Ne).
- Each prior has its own normalised `logPriorTree`; some need
  new operators (sampled-ancestor moves for FBD; Ne / λ / μ
  parameter-sampling moves; group-size moves for BSP).

### F3.2 Time-tree representation and operators (M)

Introduce a **time-tree mode** as a plugin-driven alternative to
the current free-branch-length tree representation, with NO new
core data-model concepts (no `treeMode` flag, no new History
fields beyond what already exists, no parallel TimeTree type).
The mechanism is the existing F5.5 Phase 3a canonical-slot
registry + factory-function pattern, extended to tree state.

**Architectural design (the substitution-model parallel).**  We
already handle multi-parameterisation in the substitution model:
canonical slots in `extra` (e.g. `'gtr.exchangeabilities'`,
`'gtr.frequencies'`, `'rates.gammaAlpha'`) declare the
"ingredients", a factory function `tkf92ParamsFromState(extra,
baseParams) → TKF92Params` reads the slots and assembles a fresh
params object with a concrete `RateMatrix`, and consumers
(Felsenstein, Pair-HMM) receive the assembled object and use it
without knowing how it was constructed.  We extend the same
pattern to branch lengths:

| Concept | Substitution model (today) | Tree state (under F3.2) |
|---|---|---|
| Canonical slots in `extra` | `'gtr.exchangeabilities'`, `'gtr.frequencies'`, … | `'tree.branchLengths'` (Mode 1) OR `'tree.nodeTimes'` + `'tree.clockRates'` (Mode 2) |
| Slot kinds | `RealArray`, `RealMap` (F3.2 prerequisite) | `RealMap` (BranchKey→Real), `RealArray` |
| Factory function | `tkf92ParamsFromState(extra, baseParams)` | `branchLengthsFromState(extra, tree, baseBranchLengths)` |
| Consumer signature | `params.sub: RateMatrix` (assembled object) | `history.branchLength: Map<BranchKey, Real>` (assembled map) |
| Ownership validation | `validateCanonicalSlotOwnership` | (same validator, generalised to tree-namespace slots) |

The pattern guarantees that consumers don't change — every piece
of code that reads `history.branchLength.get(b)` keeps working
unchanged.  The work is concentrated on the WRITE side: operators
that today mutate `history.branchLength` directly migrate to
proposing changes via `extraPatch['tree.branchLengths']`, and the
runner regenerates `history.branchLength` from `extra` via the
factory after each accepted move.

**No `treeMode` flag.**  The chain's tree-state mode is implicit
in which canonical slots are populated: `'tree.branchLengths'`
present → Mode 1; `'tree.nodeTimes'` + `'tree.clockRates'`
present → Mode 2.  `validateCanonicalSlotOwnership` enforces
mutual exclusion at chain start.  Adding a future third
representation (divergence-time parameterisation, root-anchored
substitution distances, etc.) is just another canonical-slot
schema + factory extension.

**Migration plan (the F3.2 implementation order).**

Phase 1 (no time-tree; just refactor).  Land the canonical-slot +
factory + extraPatch pattern for branch lengths, keeping Mode 1
the only mode.  No `nodeTimes`, no `clockRates`, no root, no
coalescent prior.  Concrete steps:

1. Add a `RealMap` (Map<string, Real>) slot codec to
   `ts/priors.ts`.
2. Declare `'tree.branchLengths'` as a system-owned canonical
   slot (no `LogTargetTerm` owns it; the runner populates it at
   chain start from `history.branchLength`).
3. Implement `branchLengthsFromState(extra, tree,
   baseBranchLengths) → BranchLengthMap` factory.  For now,
   trivially reads the `'tree.branchLengths'` slot.  When Mode 2
   lands, the factory dispatches on which slots are present.
4. Factor the attachment-point proposal out of PG / PGA / NNI /
   NNIAlign.  The factored function has a mode-aware signature
   `proposeAttachmentPoint(history, extra, subtreeRoot, rng) →
   {b, f, logQ}` but the Mode-1 implementation ignores `extra`
   (every $(b, f)$ outside the detached subtree is valid with
   uniform density).
5. Migrate every `history.branchLength.set(b, ℓ)` callsite (PG,
   PGA, NNI, NNIAlign, TreeScaling, BranchSliding, and any
   ancillary kernels) to write the new value to `extraPatch`
   instead.  After accept, the runner applies `extraPatch` to
   `extra` and regenerates `history.branchLength` via the factory.
6. Existing tests must pass unchanged (consumers don't change).

Phase 2 (Mode 2 implementation).  Add the time-tree slots,
operators, and tree-prior consumer.  Concrete steps:

7. Declare `'tree.nodeTimes'` (`RealArray` indexed by Node) +
   `'tree.clockRates'` (`RealMap` BranchKey→Real) as canonical
   slots.  Mutual-exclusive with `'tree.branchLengths'`.
8. Extend `branchLengthsFromState` to dispatch: present
   `nodeTimes` + `clockRates` → derive branch lengths via
   `ℓ_b = clockRate(b) · (t_parent − t_child)`.
9. Implement Mode-2 attachment-point proposer (state-aware:
   skips target branches whose time interval can't accept the
   detached subtree's root; uniform-on-valid-time-range density).
10. Implement Mode-2 state resampler at attachment (samples new
    node times for affected internal nodes + clock rates for
    affected branches, returns `extraPatch` with updates to
    `'tree.nodeTimes'` and `'tree.clockRates'` slots).
11. Implement Mode-2 versions of TreeScaling (becomes
    TimeScaling) and BranchSliding (becomes NodeTimeSliding).
    These are term-ops owned by a built-in `timeTreeStateTerm`.
12. Wire calibration / tip-date / tree-prior LogTargetTerms (F3.1
    consumers) to read `'tree.nodeTimes'` slot.

**Reversibility note (important).**  TKF92 + substitution model
are reversible, so alignment moves (AlignSubtree, AlignBranch,
AlignNode, SplitAndAlign) are mode-agnostic — they read branch
lengths via the assembled `history.branchLength` and never
mutate either source.  The tree prior in Mode 2 is NOT reversible
(Yule / BD / Kingman / MASCO all care about rooting + node times)
but alignment moves don't change topology or node times, so the
tree-prior contribution is invariant under alignment moves
regardless.  This is what makes the move-set migration tractable:
only topology-changing operators (PG, PGA, NNI, NNIAlign,
TreeScaling, BranchSliding) need mode-aware implementations.

**Rate-vs-time non-identifiability calibration menu (Mode 2
only).**  Molecular data only ever sees the product `μ_b · Δt_b`.
A Mode-2 chain without calibration wanders along the rate-time
manifold and never converges on either dimension.  Mode 2 chain-
start validator must enforce at least one calibration source:
(a) tip dates loaded as static input data (F3.5); (b) a
node-age prior on at least one internal node (F3.3); (c) a
prior on the overall clock rate; (d) an informative tree prior
with parameters constraining tree height (F3.1: $N_e$ for
coalescent, $\lambda, \mu$ for BD).

**Effort.**  Phase 1: ~2 PM (refactoring; concentrated on PG/PGA/
NNI/NNIAlign attachment-point factoring + operator migration; all
existing tests must keep passing).  Phase 2: ~3–5 PM (time-tree
operators + tree-prior consumers + Mode-2 attachment-point
proposer; depends on F3.1 tree priors and F3.4 relaxed clock).

**Validation criteria.**
- Phase 1: zero test regressions across the full fast suite.
  Operator behaviour (per-move acceptance rates, posterior
  observables) bit-identical to pre-migration baseline on a few
  reference fixtures.
- Phase 2: time-tree operator empirical-HR tests, analogous to
  the existing `empirical-hr.test.ts` for `AlignNodes`.
  Time-tree-aware NodeSlide / SubtreeSlide / WilsonBalding /
  TreeHeightScale pass detailed-balance tests on small fixtures.
  Cross-mode consistency check: a chain in Mode 2 with strict
  clock and uniform tree prior should converge on the same
  rescaled tree-topology posterior as a Mode 1 chain on the
  same fixture.

### F3.3 Calibration nodes and monophyly constraints (M)
- **Calibration**: prior (usually lognormal or offset-gamma) on
  the time of a specified MRCA.
- **Monophyly constraints**: enforced at *proposal-construction*
  time (not at acceptance) so rejected proposals don't waste
  cycles.
- BEAST XML import (F1.1) maps these directly.

### F3.4 Relaxed clock (M)
- **Strict clock** (baseline).
- **UCLN** (Drummond et al. 2006): iid lognormal per-branch rates.
- **UCED**: iid Γ per-branch rates.
- **Random local clock** (Drummond & Suchard 2010):
  rate-change-points sampled along the tree.
- Local-clock operators: per-branch rate-slide, whole-clade
  rate-slide, swap-two-branches-rates.

**Architectural role.**  The relaxed clock is the canonical
worked example of a state-expanding `LogTargetTerm` under the
plugin contract in F5.5: per-branch rates live as a `RealMap`
slot in `ChainState.extra`, term-local operators
(`mvClockRateSlide`, `mvClockRateSwap`) propose moves on that
slot, and the term's `onHistoryProposed` hook fires whenever a
core topology-changing move (PruneGraft, PruneGraftAlign,
NodeSlide) introduces or removes branches — sampling fresh
rates at new branches and contributing the corresponding
Hastings-ratio terms.  Validating this hook with the relaxed
clock as the first non-trivial user is a deliberate F3-stage
milestone before F5.5 opens to external plugins.

**Auxiliary-rate proposal distribution: UCLN vs autocorrelated.**
The choice of `q` inside `onHistoryProposed` depends on the
clock model.  Under **UCLN** (iid lognormal per-branch),
adjacent-branch rates are independent under the prior, so
drawing a new branch's rate from the marginal prior is
*Gibbs-optimal*: the proposal density exactly matches the
target factor for that auxiliary, and the rate piece of the
M-H ratio reduces to 1 by construction (the prior-cancellation
shown in F5.5 worked example 3).  Acceptance for the move
becomes governed by the topology piece alone — the principled
behaviour, and what BEAST's continuous-rate IGR-style clocks
implement.  (BEAST's *default* UCLN further discretises rates
into N quantile categories per Drummond & Suchard 2008 and
sidesteps the question by permuting category assignments via
separate operators rather than resampling on topology change;
the continuous-rate version here is closer to MrBayes' IGR and
to BEAST 2's continuous-rate parameterisations.)  Under
**autocorrelated clocks** (Kishino & Thorne 2001; Thorne-Kishino
BM-on-log-rate; PhyloBayes' autocorrelated lognormal;
MULTIDIVTIME), the prior couples rates at adjacent
nodes/branches, so the marginal prior on a new node's rate is
much broader than the conditional given its neighbours.
Sampling from the marginal prior would tank acceptance.  The
principled `q` is the **Brownian-bridge full conditional** at
the new interior node — Gaussian (in log-rate) with mean
weighted by the bridge times `(t_mid − t_parent)/(t_child −
t_parent)` and variance reduced accordingly.  This is
Gibbs-optimal under the autocorrelated prior, restoring the
same cancellation property in F5.5 worked example 3.  Either
way the architecture is unchanged: only the inner `q` and the
matching target factor differ.

### F3.5 Tip-dating (S–M, on top of F3.1–F3.4)
Per-sequence sampling dates in the input. For FBD, fossil
sequences without molecular data (morphological-character-only
tips) need partial-data handling. Output **node-age 95% HPD**
on the consensus tree.

### F3.6 Phylogeography (M, on top of F3.2/F3.4)

Two complementary models, both biologically standard in BEAST /
RevBayes / PhyloBayes:

(a) **Discrete-state trait CTMC** \[Lemey, Rambaut, Drummond, Suchard
    2009, *Bayesian Phylogeography Finds Its Roots*, PLoS Comp Biol
    5(9):e1000520; DOI 10.1371/journal.pcbi.1000520\].  Each leaf
    carries an observed discrete trait (geographic location, host
    species, ...).  The trait evolves along the existing phylogeny as a
    CTMC with a $D \times D$ rate matrix $\Lambda$, where $D$ is the
    number of trait states.  Ancestral states at internal nodes are
    \emph{marginalised} via Felsenstein pruning on a one-column trait
    "alignment" (cf. F2.5b's class-marginalisation pattern: never
    sample the latent, sum it out at evaluation time).  BSSVS
    (Bayesian Stochastic Search Variable Selection: Bernoulli
    indicators on each off-diagonal entry of $\Lambda$) lets the
    posterior identify a sparse migration topology.  Standard
    diagnostic output: posterior root-state probabilities + a
    "transition Markov reward" trace per state-pair edge.

(b) **MASCO structured coalescent**  \[Müller, Rasmussen, Stadler
    2017, *The Structured Coalescent and Its Approximations*, Mol Biol
    Evol 34(11):2970–2981; DOI 10.1093/molbev/msx186\].  Generalises
    the Yule / Kingman coalescent of F3.1 to populations partitioned
    into $K$ demes.  Lineages coalesce only within demes (at
    per-deme rates $1/N_e^{(k)}$); migration between demes is governed
    by a $K \times K$ rate matrix $M$.  The exact log-density is
    exponential in lineage × deme combinations; MASCO marginalises
    lineage-deme probabilities by their per-deme marginals,
    delivering near-exact accuracy at $O(N_{\text{lineages}} \cdot K
    \cdot N_{\text{intervals}})$ cost.  Replaces the
    (unstructured-coalescent) tree prior; the migration matrix $M$
    plays the same algebraic role as $\Lambda$ from (a), but acts on
    lineage state in continuous time, not at branchpoints.

    \emph{What is sampled vs marginalised in MASCO}:
    \begin{itemize}
    \item \textbf{Sampled} as MCMC state: (i) the phylogenetic tree
      (topology + node times); (ii) per-deme effective population
      sizes $N_e^{(k)}$ — \emph{either} one scalar per deme (constant)
      \emph{or} the time-varying skyline variant $N_e^{(k)}(t)$
      (piecewise-constant on $T$ time intervals per deme, giving
      $K \times T$ sampled scalars — the structured analogue of
      Heled-Drummond Bayesian skyline); (iii) the $K \times K$
      migration rate matrix $M$.  Constant $N_e$ is the default;
      skyline-$N_e$ is opt-in via a `--skyline-intervals T` flag.
      Time-varying $M$ (skyline-$M$) is permitted by the same ODE
      machinery but is rarely identifiable from typical phylogeographic
      data; we ship constant-$M$ as the default and gate skyline-$M$
      behind an explicit flag.
    \item \textbf{Marginalised} in the likelihood: per-lineage
      per-instant deme assignments $\{z_\ell(t)\}$.  This is the
      load-bearing approximation of MASCO — each lineage's marginal
      probability vector $p_\ell^{(k)}(t)$ evolves independently via
      the forward ODE, decoupling what would otherwise be an
      exponential-in-lineages joint.  Ancestral states at internal
      nodes (e.g.\ "which deme was the MRCA in?") are produced
      automatically as a byproduct: the per-node marginal-deme
      distribution is just $p_\ell^{(k)}(t_{\text{node}})$ for the
      coalescing pair.  No explicit sampling needed.
    \item \textbf{Optional post-hoc stochastic mapping}: for trace
      output that paints individual branches with a sampled
      deme-assignment trajectory (rather than a marginal probability
      distribution), run Müller et al.\ §3.3-style stochastic mapping
      conditional on the converged $(\text{tree}, N_e, M)$ — drawn
      from the posterior, not as MCMC state.  This is a posterior
      summary, akin to TreeAnnotator's branch-coloring of a Lemey
      analysis; lives in `ts/postproc/stochastic-mapping.ts`, not in
      the MCMC chain.
    \end{itemize}

Per-leaf trait / deme labels are static input data (loaded
alongside the alignment), not sampled state — they belong in
History as immutable annotations.  Plumbing: see §F1.6 *Per-leaf
annotation data plumbing*, which carries the canonical machinery
(`History.leafAnnotations`, `LEAF_ANNOTATION_SPECS` registry,
manifest extension, multi-source-with-precedence loader) shared
across F3.3 / F3.5 / F3.6.

**Effort tier.** M (≈ 7–12 PM combined).  (a) is ~3 PM as a
LogTargetTerm + 2 operators.  (b) breaks down as: ~5 PM for the
core constant-$N_e$ MASCO term (depends on F3.2 time-trees and
re-implements the F3.1 tree-prior surface); +1–2 PM for the
skyline-$N_e^{(k)}(t)$ extension (analogous to existing skyline
work on the unstructured side) and the `--skyline-intervals` flag;
+1 PM for `ts/postproc/stochastic-mapping.ts` (post-hoc
deme-assignment trajectory sampling for diagnostic output).

**Dependencies.** (a) is independent — only needs F2's substitution
machinery as a model for Λ's prior + F5.5 plugin framework.  (b)
requires F3.2 (time-trees) and replaces F3.1 as the active tree
prior when MASCO is enabled.

**Plugin framework ramifications.** Both models fit the F5.5 plugin
framework (with extensions A–G already landed) without new hooks,
modulo one small History-level data extension and one slot kind for
the skyline-$N_e$ vectors:

- **Per-leaf annotation data slot on History.**  Specified in §F1.6;
  not duplicated here.  Both (a) and (b) consume
  `History.leafAnnotations.get('phylogeography.deme')` and (for tip-
  dated chains) `History.leafAnnotations.get('sampling.date')`.  The
  F1.6 chain-start validator catches missing or malformed
  annotations before the phylogeography chain starts a single
  iteration.
- **Ancestral state marginalisation.**  Following the F2.5b
  precedent, the trait CTMC term marginalises ancestral states at
  internal nodes rather than sampling them.  No per-internal-node
  slot needed.  Posterior root-state probabilities are read off
  at trace time from the per-iter root-PSWM (Felsenstein already
  computes this).
- **Tree-prior factor override (Extension C).**  When MASCO is
  active, no other tree prior should contribute.  This is the
  canonical use case for extending Extension C's factor registry
  with a new factor name `'tree-prior'`: MASCO registers an
  override; the framework's existing single-ownership validator
  prevents a Yule + MASCO double-count.
- **MASCO requires F3.2 / Extension H (time-trees).**  Already
  planned for F3.2 (Extension H = `sampleHistoryComponents`
  extended to contribute node times).  No additional surface
  needed beyond F3.2's existing scope.
- **Skyline-$N_e$ slot representation.**  The constant-$N_e$ MASCO
  variant uses a `RealArray` slot of length $K$ (one $N_e$ per
  deme) — fits the existing slot kinds.  The skyline-$N_e^{(k)}(t)$
  variant wants a `RealArray` of length $K \times T$ logically
  shaped as `[deme][interval]`; we ship it as a flat `RealArray`
  with shape-metadata in the slot's docstring, since the existing
  codec round-trips `RealArray` losslessly regardless of logical
  shape.  No new slot kind required — the existing `RealArray`
  codec handles arbitrary-length flat arrays, and per-deme /
  per-interval operators (`mvSkylineNeSlide` per cell;
  `mvSkylineNeShift` shift-and-rescale across all cells of one
  deme) work on the flat layout.
- **Operators all fit Stage 2B.**  Λ-entry slides, BSSVS bit flips,
  per-deme / per-interval $N_e$ slides, migration-matrix slides —
  all are standard term-provided operators.  Extension F gives
  BSSVS bit flips adaptive proposal rate adjustment for free.
- **Ancestral state output is a post-hoc deliverable, not chain
  state.**  Per-node marginal-deme distributions come free out of
  the MASCO ODE evaluation (no extra state needed).  For
  single-trajectory deme-coloured branches (TreeAnnotator-style),
  `ts/postproc/stochastic-mapping.ts` runs after the chain, reads
  the converged posterior, and emits a NEXUS/Newick file with
  `[&deme=…]` branch annotations.  No plugin hook needed — it's a
  posterior-summary tool, consumed downstream of the MCMC.

The aggregate is one ~30-LOC History extension (leaf annotations) +
one new factor name (`'tree-prior'`) in Extension C's registry.
No further plugin-framework hooks beyond the seven already landed
(A–G) plus the planned Extension H (F3.2 time-trees).

**Validation criteria.**
- (a) Trait CTMC: replicate Lemey et al. 2009's H5N1 / rabies
  result on the published dataset — posterior root-state
  probabilities + Markov-reward edge ranks within MC noise of
  the published values.
- (b) MASCO: replicate Müller et al. 2017 SI's H3N2 trans-deme
  ancestry pattern — posterior per-deme $N_e$ + migration matrix
  $M$ entries match within published HPDs.
- Cross-tool: parse the same BEAST XML phylogeographic analysis
  via the F5.5 BEAST-XML importer; run EvolMoves end-to-end;
  match BEAST's posterior summaries within MC noise.
- Validation against the simpler Lemey discrete CTMC (a) is the
  cleanest correctness test because the rate matrix has an
  analytic stationary; for MASCO (b), forward-simulation tests
  against the analytic structured-coalescent likelihood at
  small $K, N_{\text{lineages}}$ are the gold standard.

**Effort tier.** L (≈ 8–12 PM). Time-tree representation is the
big architectural change; the rest plugs into the operator framework.

**Dependencies.** F1 (config + I/O). F2 partially (clock models
multiply substitution rates, so substitution models must be in
place). F5 is independent.

**Validation criteria.**
- For each tree prior, a forward-simulation test: simulate
  10⁴ trees from the prior, check the empirical distribution
  of tree height / number of fossil ancestors / etc. matches
  the analytical mean/variance.
- For FBD specifically: replicate the result of a published
  FBD analysis (e.g. Heath et al. 2014 penguin dataset) to
  within MC noise.
- For tip-dated SARS-CoV-2 phylogeny (or HIV, etc.): infer
  root date, compare to BEAST-published estimates.
- Time-tree operator empirical-HR tests, analogous to the
  existing `empirical-hr.test.ts` for `AlignNodes`.

---

## 5. Phase F4 — Posterior summaries, model comparison, ecosystem

**Goal.** Make the *output* of EvolMoves a first-class citizen of the
phylogenetics tooling ecosystem. The MCMC chain is useless if
nobody can extract a publishable tree, a consensus alignment, or
a Bayes factor.

### F4.1 Consensus tree (MCC) (S–M)
TreeAnnotator-equivalent: pick the posterior-sampled tree
maximising the product of clade posteriors. Annotate with
per-clade posterior support, per-node age 95% HPD (time-trees),
per-branch rate posterior + HPD (relaxed clock). Output NEXUS
with BEAST-style `[&…]` metadata, viewable in FigTree / DensiTree.

### F4.2 Posterior alignment consensus with per-column reliability (M)
**This is the flagship distinctive output.** Joint inference
makes the alignment posterior a first-class object; a consensus
alignment with calibrated per-column reliability is something
BEAST literally cannot produce. Two streams to support:

- **(a) DAG-MEA consensus** (Herman, Novák, Lyngsø, Szabó,
  Miklós & Hein 2015, *BMC Bioinformatics* 16:108, DOI
  10.1186/s12859-015-0516-1, generalising the pairwise MEA
  decoder of Holmes & Durbin 1998, *J Comput Biol* 5(3):
  493–504, DOI 10.1089/cmb.1998.5.493): for K posterior-sampled
  MSAs, build a column-DAG (columns merged by residue-mapping
  equivalence, edges from sampled column adjacencies), run the
  longest-weighted-path DP over weights = posterior column
  frequencies, traceback yields the consensus MSA with per-column
  reliability ∈ [0, 1] as the node weight.  **SHIPPED** at
  `ts/consensus.ts` (`buildColumnDAG`, `decodeConsensus`,
  `decodeMEA`).  The 2-leaf reduction recovers the Holmes &
  Durbin (1998) pairwise grid recursion exactly.
- **(b) MAP/consensus alignment with annotated reliability**
  (FSA, Bradley et al. 2009, *PLOS Computational Biology* 5(5):
  e1000392): MAP column at each position plus its posterior
  probability; output FASTA + side-car TSV/GFF.  Not yet
  shipped — and per `feedback_no_invented_algorithm_variants.md`,
  do NOT manufacture a "MAP via log-product of MEA weights" shim
  and attribute it to Bradley et al.; the published FSA method
  is computed offline from per-pair posteriors (the machinery
  `ts/fsa/pair_posteriors.ts` already supplies) and should be
  implemented as such or skipped.

Both computable offline from a chain trace; exposed as
`evolmoves consensus-alignment trace.stk --method {mea,map}`.

*Citations to verify before pinning in `refs.bib`*: Novák et al.
2008 ("StatAlign", *Bioinformatics* 24(20): 2403–2404) for
joint-inference consensus; Lunter, Miklós, Drummond, Jensen &
Hein 2005 ("Bayesian coestimation of phylogeny and sequence
alignment", *BMC Bioinformatics* 6:83) for the canonical
Bayesian-coestimation framing; Herman et al. 2015 and Holmes &
Durbin 1998 for the DAG-MEA decoder actually shipped at
`ts/consensus.ts`; Bradley et al. 2009 for the per-column-
reliability convention.

### F4.3 Posterior-predictive checks (S, extends `experimental-plan.md` §3.3)
Draw `K = 100–1000` posterior histories; simulate forward from
each via `ts/simulator.ts`; compute summary statistics
(alignment length, gap-column fraction, indel-length
distribution, tree depth, mean pairwise identity); report
Bayesian p-value per statistic. Output TSV + a static
`posterior_predictive.html`.

### F4.4 Marginal-likelihood estimation (M)
**Stepping-stone / generalised stepping-stone** (Xie, Lewis,
Fan, Kuo & Chen 2011, *Systematic Biology* 60(2): 150–160).
Explicitly avoid the harmonic-mean estimator — it is
deprecated in the field.

Implementation: a power-posterior chain framework over rungs
`β ∈ [0, 1]` interpolating prior → posterior. The existing
replica-exchange infrastructure already does power posteriors;
the additional work is the stepping-stone estimator +
thermodynamic integration. Add **generalised stepping-stone**
(Fan, Wu, Chen, Kuo, Lewis 2011) for the reference-distribution
acceleration case. Output: log marginal likelihood with
bootstrap SE; supports `BF = exp(logML_1 − logML_2)`.

### F4.5 Standard test-suite for adoption (M)
Cross-tool benchmarks vs **BEAST, BAli-Phy, MrBayes, RevBayes,
PhyloBayes** on standard fixtures. "We match tool X on dataset
Y" is what drives adoption. Candidate datasets:
- **HIV envelope** (gp120): canonical codon-model selection
  benchmark.
- **Ribosomal RNA** (SILVA 18S/16S subsets): structurally
  conserved, alignment-uncertain in loops — exactly where
  joint inference pays off.
- **BAliBASE RV11** subset: hand-curated truth, SP / column-
  score ground truth.
- **Tip-dated viruses** (SARS-CoV-2, influenza HA, HIV-1):
  divergence-time estimation against BEAST results.
- **Yang 1997 small mammal mt dataset**: standard
  DNA-substitution benchmark.

Each gets a Snakemake pipeline under `experiments/baselines/`;
diagnostic-comparison scripts emit plots
(pTopo, SP-score, log-ML gaps, wall-clock).

### F4.6 Run management (S)
**Resume from checkpoint** (already in `runOrResumeMCMC`;
surface to CLI per user memory `feedback_always_use_
checkpoint_resume.md`). **Trace dashboard**: simple static HTML
post-run with trace plots, ESS, R̂, acceptance rates, per-move
wall-clock breakdown.

**Effort tier.** L (≈ 6–10 PM).

**Dependencies.** F1, F2, F3 substantially — most posterior
summaries presume the parameter has been sampled in the first
place. F4.4 (marginal likelihood) needs the replica-exchange
infrastructure plus power-posterior chains.

**Validation criteria.**
- Consensus alignment from a known-truth synthetic dataset has
  per-column reliability that correlates (Pearson `r > 0.7`)
  with the indicator "this column is in the truth alignment".
- Stepping-stone marginal likelihood on a known model agrees
  with BEAST's path-sampling implementation to within 2 nats
  on a small problem.
- Cross-tool benchmarks: EvolMoves recovers the published
  topology with `> 0.9` posterior support on every tutorial
  fixture in `experiments/baselines/`.

---

## 6. Phase F5 — Performance, plugin system, language ports

**Goal.** Make EvolMoves fast enough to run real biology, and
extensible enough that the community can plug in models without
forking the TS source.

### F5.1 WebGPU port (L, per `doc/plans/webgpu-port.md`)
WGSL kernels for `smide_forward`, `triad_forward`,
`triad_gap_forward`, `felsenstein_logprob`.  One shader source
runs from TS-in-browser (`navigator.gpu`), TS-in-Node (`webgpu`
npm + Dawn), and Rust natively (`wgpu` crate).  Per-row log-
rescale at f32 precision; TS↔WGSL parity at `atol≈1e-3`.
**Paired with F5.2** — together they are the production
acceleration tier.

### F5.2 Rust → WASM + native port (L, per `doc/plans/rust-port.md`)
Single-crate dual-target (`crate-type = ["cdylib", "rlib"]`)
following subby's `~/subby/subby/wasm/` pattern.  Same four
kernels as WebGPU; f64 precision; TS↔Rust parity at `atol≈1e-9`.
WASM build = browser CPU fallback when no WebGPU + faster
TS-equivalent everywhere.  Native build = future CLI (deferred)
+ optional GPU host via `--features gpu` calling the same WGSL
shaders.  Paired with F5.1.

### F5.3 JAX port (XL, per `doc/plans/jax-port.md`, OPTIONAL)
**Now scoped as a research/extensibility port, not the primary
reference** (per the project-local tier hierarchy in `CLAUDE.md`).
Audience: TPU users, ML-extensibility researchers, gradient-
based parameter inference.  Same kernel set as F5.1/F5.2 with
JAX-native vectorisation (`jax.lax.scan` + `associative_scan`).
Independent of the production acceleration path; can run in
parallel or be deferred entirely.

### F5.4 BEAGLE integration evaluation (S, then decision point)
BEAGLE (Ayres et al. 2012, *Systematic Biology* 61(1): 170–173)
is the de-facto standard GPU/CPU/SIMD API for phylogenetic-
likelihood computation in BEAST/MrBayes. Two options:
- (a) Link to BEAGLE as an optional likelihood backend.
- (b) Stay self-hosted on WebGPU/WASM (+ optionally JAX) per
  the project-local tier hierarchy.

Recommended: (b) primary, (a) as low-effort opt-in via
`--likelihood-backend=beagle`. **Decision point for user (§10).**

### F5.5 Plugin system: pure functions on first-class state (L)
The user's verbatim requirement: "BEAST-like plugin system for
registering additional parameters and kernels for sampling them
(e.g. Ka/Ks)".

#### Design space (decision point, §10)
- **(a) BEAST-style XML.** Most familiar to phylogeneticists,
  but verbose and TypeScript needs an XML parser. Conventions
  carry over but writing extensions requires Java-shaped
  thinking.
- **(b) RevBayes-style Rev DSL.** A custom interpreted
  language for model specification. Powerful, but we'd be
  building an interpreter — major scope inflation.
- **(c) TS/JSON API.** Plugins are TypeScript modules that
  conform to interfaces.  Configs are JSON.  Most TS-native,
  easiest to integrate with the existing codebase, but
  unfamiliar to BEAST users.

Recommended: **(c) primary, with a (a)-to-(c) BEAST XML
importer for adoption**.

#### Architectural commitment: pure functions on first-class state

Plugins extend the chain by introducing **state** (new
parameters / latent variables), **likelihood terms** that read
that state, **operators** that propose state changes, and
**proposal densities** so the runner can compute Hastings ratios.
Plugin state must round-trip losslessly through JSON for trace
output, checkpoint/resume, and replica-swap fork semantics.

We considered, and rejected, a closure-over-state design (each
term carries its own `_value` and exposes `getValue()` /
`propose()` methods).  Rejected because closures don't serialise,
chains can't be cleanly forked for replica exchange (closures
alias hidden state), term and state are entangled (you can't
unit-test the logProb without instantiating the closure), and
the same term cannot be applied to multiple `ChainState`s.

The committed design: **stateless `LogTargetTerm` objects acting
on a first-class JSON-serialisable `ChainState`**.

```ts
/** Whole-chain state.  Owned by the runner; passed by value to
 *  all pure functions.  Serialises losslessly as JSON. */
interface ChainState {
  history: History;
  /** Term-introduced state, keyed by slot name.  Each value
   *  carries its `kind` tag so deserialisation knows how to
   *  reconstruct it. */
  extra: Map<string, StateSlot>;
}

interface StateSlot {
  kind: string;       // e.g. 'NeArray', 'BranchRates', 'ChangePoints'
  value: unknown;     // narrowed by `kind` via SLOT_CODECS
}

/** Stateless definition of a log-density contribution + the
 *  operators that modify its state slots.  Re-applicable to any
 *  ChainState — no captured per-chain state. */
interface LogTargetTerm {
  name: string;

  /** Static schema: which state slots this term reads or writes.
   *  Empty when the term reads only `state.history`. */
  stateSchema: { slotName: string; kind: string }[];

  /** Pure: ChainState → Real.  Reads `state.history` and the
   *  slots declared in `stateSchema`. */
  logProb(state: ChainState): Real;

  /** Operators contributed by this term.  Registered alongside
   *  the core operator pool. */
  operators: Operator[];

  /** Draw initial values for this term's `extra` slots, given
   *  any state already populated by upstream terms. */
  sampleInitial(
    rng: RandomNumberGenerator,
    partial: ChainState
  ): Map<string, StateSlot>;

  /** Optional: contribute to drawing the initial History.
   *  Multiple terms may contribute different pieces; the runner
   *  composes them in a deterministic order (e.g. a
   *  branch-length prior fills in `branchLength`, then
   *  `SimulateHistory` fills in the alignment/sequences). */
  sampleHistoryComponents?: (
    rng: RandomNumberGenerator,
    partial: Partial<History>
  ) => Partial<History>;

  /** Constraints this term *requires* the tree state to
   *  maintain (e.g. `ultrametric: true` for the coalescent).
   *  The runner validates these at startup. */
  requiredConstraints: Partial<TreeConstraints>;

  /** Optional forward-compat hook: when a core move changes the
   *  topology / branch structure of `state.history` (PruneGraft,
   *  PruneGraftAlign, NodeSlide, …), term-introduced state may
   *  need to be patched — e.g. a relaxed clock must sample a
   *  fresh rate at a reattachment point.  Returns the patch
   *  applied to `extra` and the Hastings-ratio contribution that
   *  goes alongside it.  The runner sums these contributions
   *  into the core move's `logHR` before M-H acceptance. */
  onHistoryProposed?: (
    oldState: ChainState,
    proposedHistory: History,
    rng: RandomNumberGenerator
  ) => { extraPatch: Map<string, StateSlot>; logHR: Real };
}

interface Operator {
  name: string;
  constraints: MoveConstraints;

  /** Pure: state in → proposed state + M-H log Hastings ratio.
   *  `proposed` is a fresh object (no shared references with
   *  `state` beyond immutable sub-objects).  `logHR` is the
   *  proposal-density log-ratio + Jacobian; the runner adds the
   *  full target log-ratio (sum of `term.logProb` differences)
   *  on top. */
  propose(
    state: ChainState,
    rng: RandomNumberGenerator
  ): { proposed: ChainState; logHR: Real };
}

/** Registry: `kind` → (serialise, deserialise) pair.  The trace
 *  logger, checkpoint loader, and replica-swap protocol all use
 *  this to round-trip arbitrary slot values without having to
 *  know about specific plugins. */
const SLOT_CODECS: Map<string, {
  serialize(value: unknown): unknown;
  deserialize(serialized: unknown): unknown;
}>;
```

#### Worked example 1: branch-length prior (no `extra` state)

```ts
function exponentialBranchLengthPrior(rate: Real): LogTargetTerm {
  return {
    name: 'exponentialBL',
    stateSchema: [],   // rate is a hyperparameter, not a slot
    logProb: (state) => {
      let s = 0;
      for (const ell of state.history.branchLength.values()) {
        if (ell <= 0) return -Infinity;
        s += Math.log(rate) - rate * ell;
      }
      return s;
    },
    operators: [],     // existing TreeScaling/BranchSliding mutate bls
    sampleInitial: () => new Map(),
    sampleHistoryComponents: (rng, partial) => {
      const bl = new Map<BranchKey, Real>();
      for (const b of partial.tree!) {
        bl.set(b, sampleExponential(rate, rng));
      }
      return { branchLength: bl };
    },
    requiredConstraints: {},
  };
}
```

Branch lengths live in `state.history.branchLength`, not in
`state.extra`, so the term contributes via
`sampleHistoryComponents` (used by SBC and chain init), not via
`sampleInitial`.  The existing `TreeScaling` and `BranchSliding`
operators already mutate the relevant slice of
`history.branchLength`; this term adds the log-density that
anchors those moves' M-H acceptance ratio.  Until this term
lands, the chain's implicit prior on branch lengths is uniform
on positive reals, which is improper.

#### Worked example 2: skyline coalescent (term-introduced state)

```ts
function skylineCoalescent(
  opts: { K: int; NeHyperprior: ScalarPrior }
): LogTargetTerm {
  return {
    name: 'skylineCoalescent',
    stateSchema: [
      { slotName: 'skyline.Ne',           kind: 'RealArray' },
      { slotName: 'skyline.changePoints', kind: 'RealArray' },
    ],
    logProb: (state) => {
      const Ne  = state.extra.get('skyline.Ne')!.value as Real[];
      const cps = state.extra.get('skyline.changePoints')!.value as Real[];
      return skylineLogDensity(state.history, Ne, cps);
    },
    operators: [
      mvSkylineNeSlide(opts),
      mvSkylineSplitInterval(opts),
      mvSkylineMergeInterval(opts),
    ],
    sampleInitial: (rng, partial) => {
      const K  = opts.K;
      const Ne  = Array.from({ length: K },     () => opts.NeHyperprior.sample(rng));
      const cps = Array.from({ length: K - 1 }, () => /* draw from prior */ 0);
      const m = new Map<string, StateSlot>();
      m.set('skyline.Ne',           { kind: 'RealArray', value: Ne });
      m.set('skyline.changePoints', { kind: 'RealArray', value: cps });
      return m;
    },
    requiredConstraints: { ultrametric: true, tipDated: true },
  };
}

function mvSkylineNeSlide(opts): Operator {
  return {
    name: 'skylineNeSlide',
    constraints: { preserves: [
      'ultrametric', 'tipDated',
      'fixedTotalBranchLength', 'rooted', 'binary',
    ]},
    propose: (state, rng) => {
      const Ne = state.extra.get('skyline.Ne')!.value as Real[];
      const k     = Math.floor(rng() * Ne.length);
      const delta = (rng() - 0.5) * 2;
      const NeNew = Ne.slice();
      NeNew[k] = Math.exp(Math.log(Ne[k]) + delta);
      const extraNew = new Map(state.extra);
      extraNew.set('skyline.Ne', { kind: 'RealArray', value: NeNew });
      return {
        proposed: { history: state.history, extra: extraNew },
        logHR: 0,   // symmetric log-uniform step
      };
    },
  };
}
```

#### Worked example 3: relaxed clock composing with PruneGraft

This is the canonical case for the `onHistoryProposed` hook.  A
UCLN relaxed clock (per F3.4) keeps a per-branch rate slot; when
`PruneGraft` (or any topology-changing core move) introduces
new branches and removes others, the clock plugin patches its
own slot and contributes the corresponding Hastings density.
The core SPR / SPRA kernel in `mcmc.ts` stays agnostic about
which plugins are loaded.

The example as written is the **UCLN (iid lognormal per-branch
rate) case** — adjacent-branch rates are independent under the
prior, so the Gibbs-optimal auxiliary proposal is to sample new
rates from the marginal prior itself.  The autocorrelated
relaxed-clock case (Kishino & Thorne 2001; Thorne-Kishino BM in
log-rate; PhyloBayes-style autocorrelated lognormal) needs the
*conditional* prior given the rates at the surrounding endpoints
— typically the Brownian-bridge full conditional `log r_mid |
log r_parent, log r_child, t_parent, t_mid, t_child ∼
Normal(weighted mean, reduced variance)`.  The architecture is
the same; only the inner `q` changes.  See F3.4 for the
distinction.

```ts
function uclnRelaxedClock(sigma: Real): LogTargetTerm {
  return {
    name: 'uclnRelaxedClock',
    stateSchema: [{ slotName: 'clock.branchRates', kind: 'RealMap' }],
    logProb: (state) => {
      const r = state.extra.get('clock.branchRates')!.value
        as Map<BranchKey, Real>;
      let s = 0;
      for (const rate of r.values()) {
        s += logLognormalPdf(rate, /*mu=*/0, sigma);
      }
      return s;
    },
    operators: [ mvClockRateSlide(), mvClockRateSwap() ],
    sampleInitial: (rng, partial) => {
      const rates = new Map<BranchKey, Real>();
      for (const b of partial.history.tree) {
        rates.set(b, sampleLognormal(0, sigma, rng));
      }
      const m = new Map<string, StateSlot>();
      m.set('clock.branchRates', { kind: 'RealMap', value: rates });
      return m;
    },
    requiredConstraints: { tipDated: true },

    onHistoryProposed: (oldState, proposedHistory, rng) => {
      const oldRates = oldState.extra.get('clock.branchRates')!.value
        as Map<BranchKey, Real>;
      const newBranches = setDiff(proposedHistory.tree, oldState.history.tree);
      const removed     = setDiff(oldState.history.tree, proposedHistory.tree);
      const newRates = new Map(oldRates);
      let logHRcontrib = 0;

      // Reverse-move proposal density of the auxiliary rates that
      // are DESTROYED in the forward move (i.e. would have to be
      // re-sampled by the reverse SPR to recreate the removed
      // branches).  Enters logHR with a plus sign.
      for (const b of removed) {
        const rOld = oldRates.get(b)!;
        logHRcontrib += logLognormalPdf(rOld, 0, sigma);
        newRates.delete(b);
      }

      // Forward-move proposal density of the auxiliary rates that
      // are CREATED at new branches.  Enters logHR with a minus
      // sign.  Together with the +log q(removed) leg above this is
      // the standard Green (1995) rjMCMC accounting for an
      // auxiliary-variable embedding.
      for (const b of newBranches) {
        const r = sampleLognormal(0, sigma, rng);
        newRates.set(b, r);
        logHRcontrib -= logLognormalPdf(r, 0, sigma);
      }

      const patch = new Map<string, StateSlot>();
      patch.set('clock.branchRates', { kind: 'RealMap', value: newRates });
      return { extraPatch: patch, logHR: logHRcontrib };
    },
  };
}
```

The runner's `PruneGraft` operator, after sampling the new
topology, walks the registered terms and calls
`onHistoryProposed` on each, accumulating `extraPatch`es into
the proposed `state.extra` and summing `logHR` contributions
into the operator's returned `logHR`.

**Prior-cancellation property (a sanity check, not an
assumption).**  Because the UCLN auxiliary is drawn from the
*marginal prior itself*, the rate piece of the M-H ratio cancels
exactly with the target ratio the runner adds:

- Target gain from new branches: `+Σ_{b ∈ A} log p_Lognormal(r_b^new)`
- Target loss from removed branches: `−Σ_{b ∈ B} log p_Lognormal(r_b^old)`
- `onHistoryProposed.logHR` (above): `+Σ_{b ∈ B} log p_Lognormal(r_b^old) − Σ_{b ∈ A} log p_Lognormal(r_b^new)`

Sum: zero.  The acceptance probability reduces to the topology
piece alone (the core SPR's `logHR`), which is the principled
Gibbs-from-prior behaviour for UCLN.  This is exactly the
identity the per-move HR-consistency test should check, and is
the acceptance bar referenced in the F3.4 milestone.  An
autocorrelated clock with `q` = Brownian-bridge conditional
satisfies the analogous cancellation against the conditional
prior — the structural identity is the same, only the `q` and
the matching target factor change.

#### Comparison

| Property | This design (pure on first-class state) | Closure-over-state (rejected) | BEAST (stateful `Parameter`) | RevBayes (stateful DAG) |
|---|---|---|---|---|
| `ChainState` is JSON-serialisable | ✓ trivially | ✗ closures can't serialise | heavyweight Java serialisation | heavyweight DAG snapshot |
| Fork a chain (replica exchange) | structural clone of one `Map` | undefined; closures alias | `Parameter.clone()` | DAG copy |
| Term and state independently testable | ✓ | ✗ entangled | ~ (Parameter ↔ Operator coupled) | ~ (DagNode ↔ value coupled) |
| Same term reusable across multiple `ChainState`s | ✓ (stateless) | ✗ one closure = one chain | ~ (operators are state-bound) | ~ |
| Operators see whole state; joint moves clean | ✓ | awkward | ~ | DAG-mediated |
| Serialisation localised | ✓ (`SLOT_CODECS` registry) | scattered across each term | per-`Parameter` `write()` | per-`DagNode` |
| Joint moves over history + plugin state | ✓ (`onHistoryProposed` hook) | awkward | n/a (no alignment state) | n/a (no alignment state) |

RevBayes' DAG is more expressive than what we need — it caches
derived quantities and auto-invalidates on dependency changes.
Our terms read directly from `state.history` and their own
slots; we have no derived-quantity-caching problem and so we
choose the simpler design deliberately.

**Cost.** Every operator structurally clones the
`Map<string, StateSlot>`.  For realistic plugin counts (a few
dozen terms, slot values typically `Real` or `Real[]`), the
clone is < 1 µs per `propose` — negligible against an O(L²)
Forward DP per branch.

#### Registration mechanics

Plugins register at startup via a `plugins/` directory or
explicit `--plugin path/to/plugin.ts` flags.  The runner:

1. Calls each term's `sampleHistoryComponents` in deterministic
   order to compose the initial `history` (topology, branch
   lengths, alignment, sequences).
2. Calls each term's `sampleInitial` in deterministic order
   (later terms see earlier-populated slots) to compose the
   initial `extra`.
3. Validates the union of `requiredConstraints` against the
   constructed `history`.
4. Builds the operator pool from
   `core_operators ∪ ⋃term.operators`.
5. Runs MCMC.  On every `propose`:
   a. Operator returns `{ proposed, logHR }`.
   b. If `proposed.history !== state.history`, the runner
      walks registered terms with `onHistoryProposed`,
      merging `extraPatch`es into `proposed.extra` and
      summing the per-term `logHR` contributions.
   c. Computes `Δ(Σ term.logProb)` between `proposed` and
      `state`; that is the target log-ratio added on top of
      `logHR` for the M-H decision.
6. Serialises `ChainState` via `SLOT_CODECS` for trace,
   checkpoint, and replica swap.

#### Forward-compatibility status

The pure-functions-on-first-class-state architecture is
designed to land incrementally.  In rough order:

- **F1.x — `ChainState` introduction.**  Refactor
  `mcmc-runner.ts` to thread a `ChainState` by value instead
  of the current ad-hoc `History` + per-call args.  Cost:
  bounded; existing kernels already accept a `History`.
- **F1.x — first `LogTargetTerm`: `exponentialBranchLengthPrior`.**
  Lands the term machinery against a stateless example.  Closes
  the improper-prior gap on branch lengths.
- **F3.x — first non-trivial `onHistoryProposed`: relaxed clock.**
  Per-branch rates as a `RealMap` slot, with the topology hook
  resampling rates on new branches under PruneGraft / NodeSlide.
  Validates the forward-compat hook before any external plugin
  has to use it.
- **F5.5 — harden + open.**  Codify the registry, write the
  contract docs, build the BEAST XML importer, ship a worked
  third-party plugin example (Ka/Ks codon-omega) end-to-end.

Doing F1/F3 in this shape *before* opening F5.5 to third
parties ensures the contract is exercised by in-tree terms
with full test coverage before external authors depend on it.

#### Implementation notes (synthesis, 2026-06-07)

Reconciling this design with the in-tree code and the replica-ladder
parallelization plan:

- **The `onHistoryProposed` injection seam is now stubbed in code.**
  `ts/priors.ts` carries the optional `LogTargetTerm.onHistoryProposed` field
  and a pure `applyHistoryProposedHooks(terms, oldState, proposedHistory, rng)
  → { extra, logHR }` helper (walks terms in registration order, merges
  `extraPatch`es copy-on-write, sums `logHR`).  It is a **no-op for every
  current term** (none defines the hook) and is **not yet called from
  `mcmc.ts`** — the structural moves still operate on `History`, not
  `ChainState`.  `PruneGraft` / `PruneGraftAlign` carry a marked
  FORWARD-COMPAT INJECTION POINT comment at their return showing exactly where
  the call lands once they thread a `ChainState` (the F1.x refactor).
- **Hastings accounting for dimension-changing moves — RESOLVED 2026-06-07
  (test still at F3.4).**  When a move both CREATES and DESTROYS branches (SPR
  conserves the count but swaps *which* branches exist),
  `onHistoryProposed.logHR` must include the reverse move's proposal density
  of the auxiliary state it DESTROYS (e.g. the rates on removed branches),
  not only `−log q` of the auxiliary state it creates — the standard rjMCMC
  dimension-matching.  Worked example 3 above now carries both legs (`+log
  q(removed)` and `−log q(new)`), together with a prior-cancellation sanity
  check that the rate piece of the M-H ratio collapses to zero against the
  target's `Σ log p_Lognormal` contributions — the principled
  Gibbs-from-prior behaviour for UCLN, and the identity the F3.4 per-move
  HR-consistency test will check.  F3.4 also distinguishes UCLN (iid;
  marginal-prior auxiliary is Gibbs-optimal) from autocorrelated clocks
  (Kishino-Thorne and friends; the Gibbs-optimal `q` is the Brownian-bridge
  *conditional* given neighbouring rates) — same architecture, different `q`.
- **Determinism.** The hook consumes `rng`, so the runner walks terms in fixed
  registration order; RNG-replay diagnostics then reproduce augmented moves.
- **Replica ladder.** The unit the ladder carries per rung is the whole
  `ChainState` (history + `extra`), not just `History`
  (`replica-ladder-parallelization.md` caveat 9).  `onHistoryProposed` fires on
  MOVES (which change the history), never on a replica SWAP — a swap exchanges
  states/labels and leaves each history intact — so the parallel ladder design
  is orthogonal to this hook.

### F5.6 Adaptive operator scaling (S)
Per Atchadé-Roberts-Rosenthal (cf. existing
`AtchadeRobertsRosenthal2011` entry): adaptive during burn-in,
fixed after (to preserve detailed balance). Target acceptance
~0.234 for random-walk moves, ~0.44 for one-dimensional moves.
The user already adopted 0.234 for replica swap-acceptance per
`replica-ladder-and-kernel-mix-survey.md`.

### F5.7 Auto-tuning of operator weights (M)
Operator weights affect ESS-per-second (per `replica-ladder-
and-kernel-mix-survey.md` §3, the figure of merit is
`ESS_LL_per_second`). An adaptive scheme that periodically
re-allocates weight to higher-yield operators during burn-in
reduces the "tune your operators" friction.

### F5.8 IUPAC ambiguity codes and missing data (S)
Standard handling: leaf vector at an ambiguity-coded site is
the indicator over compatible residues; missing data (`-`,
`?`, `N`) is the uniform indicator (marginalises over residue).
Felsenstein-pruning handles this naturally. Verify and complete
the current code paths.

### F5.9 Codon-aware (frame-preserving) indel mode (M, ties to F2.3)
Per F2.3: indels in multiples of 3 codons; the TKF92 model is
codon-alphabet. Default-off flag, with explicit "only meaningful
for protein-coding alignments" warning.

### F5.10 Content-addressable column + tree cache (M)

_Specified by user 2026-06-10.  High-leverage infrastructure for
site-class mixtures (F2.4 +Γ, F2.5 CAT), Dirichlet-process column
clustering, and Felsenstein speedups on alignments with repeated
column content._

**Goal.**  Memoise per-column likelihoods (and other tree+column-valued
quantities) by `(tree_hash, column_hash)` so that repeated lookups
across rungs, chains, classes, and DP cluster reassignments cost
O(1) instead of an O(N_nodes · |Q|²) Felsenstein pruning pass.

**Hash design (user-specified).**

Two distinct hashes per column, both over `Map<Node, X>` shapes where
gaps are encoded by *omission* of that node's entry from the map (the
user prefers omission over an explicit gap symbol — it's faster to
construct, and the natural canonical form for any per-column subset of
nodes):

| Hash | Domain | Use |
|---|---|---|
| Column-coordinates hash | `Map<Node, SeqPos>` — which leaves/internals have a residue at which sequence position | Indel-pattern caching (which leaves have a residue here); column-equivalence for MSA-DAG operations (`ts/consensus.ts:columnKey` is a string-keyed precursor) |
| Column-data hash | `Map<Node, Character>` — what residue at each non-gap node | Substitution-likelihood caching (Felsenstein column-prob given a tree); CAT / DP-class assignment scoring |

A **tree hash** lives alongside (one per (topology, branch-length-bucket)
key — branch lengths must be quantised or hashed as float bits, see
"Branch-length sensitivity" below).

**Canonicalisation.**  All three hashes use canonical node-ID
relabelling: integers `1, 2, 3, …` assigned in a fixed traversal order
of the tree (e.g. post-order from the root, breaking ties by leaf-name
when relevant).  This makes the hash *content-addressable* — two
columns with the same residue pattern under the same tree topology
hash identically regardless of the project-specific node numbering.

**Use cases.**

1. **F2.4 +Γ rate categories** — cache `Felsenstein(tree, branch_lengths
   × γ_k, column)` per rate-category `k`.  Saves a factor of `K_γ` on
   column scoring per likelihood eval.
2. **F2.5 CAT mixtures** — per-class Felsenstein likelihoods cached
   keyed on `(tree, class_id, column)`.  DP class-reassignment moves
   become O(N_columns · K) lookups instead of full recomputes.
3. **Dirichlet-process column clustering for coevolution** — per the
   user's prior work in `~/tkfdp`, sample column-class assignments
   under a DP prior, with per-(class, column) likelihoods cached by
   (tree, column-content) hash.  Cluster splits/merges reassign
   columns between classes; the cache makes the proposal step O(1)
   per column.
4. **Within-chain Felsenstein speedup** — biological alignments
   commonly have many identical or near-identical columns (conserved
   sites, all-gap columns at insertion-flap boundaries).  Caching
   collapses those to a single computation per (tree, column).
5. **Stepping-stone + replica exchange** — multiple chains / β values
   visit the same (tree, column) pairs frequently when the data
   dominates; cache hits cut the per-rung cost.

**Branch-length sensitivity.**  Likelihoods depend on continuous
branch lengths.  Two design options:

- **(a) Quantise** branch lengths into a small number of bins per branch
  (e.g. log-scale buckets ~10⁻³ apart) before hashing; cache entries
  share across bins.  Lossy but fast.
- **(b) Bit-exact** branch-length hashing (float bits in IEEE 754).
  Lossless; cache hits only when the chain returns to identical
  numerical state.  Lower hit rate but no approximation.

The user's prior `tkfdp` work uses option (b) — exact branch-length
keys are fine when the chain stays on a discrete grid of operator
proposals.  Default to (b); offer (a) as a `--cache-quantise <bins>`
flag for users who prefer the speedup.

**Invalidation.**  Cache slots are keyed by tree-hash so any topology
or branch-length change invalidates only the entries for the previous
tree.  Substitution-model parameter changes invalidate the substitution
slice but not the indel slice (separate hash spaces).  An LRU eviction
policy with a configurable budget bounds memory.

**Implementation order.**

1. `ts/cache/canonical-hash.ts` — `canonicaliseTree(tree, root) →
   { canonicalTree, nodeIdMap }`; `columnCoordsHash(map, nodeIdMap)`;
   `columnDataHash(map, nodeIdMap)`; `treeHash(canonicalTree,
   branchLength, mode)`.  Pure, no side effects.  Use a fast non-
   cryptographic hash (xxhash, FNV-1a, or just multiplicative
   string-hash) — security isn't a concern, only collision rate.
2. `ts/cache/column-cache.ts` — `ColumnCache<V>` map class with LRU
   eviction.  Generic over the cached value `V` (column log-prob,
   per-class breakdown, etc.).  `lookup(treeKey, columnKey) → V | undefined`,
   `store(treeKey, columnKey, value)`.
3. **Felsenstein wrapper**: `ts/felsenstein.ts: ColumnLogProb` gains
   an optional `cache` parameter; when set, look up before computing,
   store after.
4. **Validation**: a parity test — Felsenstein with cache disabled
   matches Felsenstein with cache enabled to bit-equality on a chain
   trace.
5. **Benchmark**: end-to-end ESS/sec on a fixture with many duplicate
   columns; expect a sizeable speedup (factor depends on alignment).

**Effort tier.**  M (~ 2–3 PM).  The hash + cache plumbing is small;
the integration with Felsenstein + benchmark validation is the bulk
of the work.

**Dependencies.**  F5.5 Stage 2 (extra-state tracking) — cache itself
lives outside `ChainState` (it's a run-scoped accelerator, not chain
state), but if the cache surface area grows to include
parameter-conditioned slices (per-class likelihoods), those slices
will be keyed off term-extra-state slot values that already round-trip
via Stage 2.

**Validation criteria.**

- Bit-exact equivalence with the no-cache code path on a chain trace
  (sufficient correctness; the cache is a memoiser, not an
  approximator — option (b) above).
- Measured ESS-per-second speedup on a representative dataset with
  duplicated columns (e.g. 100-leaf 16S rRNA where conserved positions
  dominate).
- Prior-art parity: column likelihoods match those produced by the
  user's `~/tkfdp` cache on overlapping inputs (sanity check that
  canonicalisation conventions agree).

**Effort tier.** XL (≈ 12–24 PM). The ports alone are L each;
plugin system is L; the rest are S–M.

**Dependencies.** F1 (CLI/config first). F2/F3 only loosely:
ports must keep up with new models, but the porting strategy can
be "port the kernel, add models incrementally". F5.4 (plugins) has
no dependency and could move earlier if a contributor needs it.

**Validation criteria.**
- JAX port matches TS to 1e-5 in log-likelihood across the
  full oracle fixture set.
- Rust port matches TS to 1e-9 in deterministic functions.
- Rust → WASM build runs in the browser on the existing
  evolmoves website fixtures (browser-native demo is a
  marketing asset, not a research deliverable).
- A worked plugin example (Ka/Ks codon-model parameter, full
  with proposal kernel) registers cleanly and produces
  posterior estimates matching a hand-coded version.
- ESS-per-second improvement of ≥ 10× on the 8-leaf DNA fixture
  vs the current TS implementation, on a single GPU.

### F5.11 Hamiltonian Monte Carlo for continuous parameters (M–L)

_Added 2026-07-04 (Ian) to the roadmap by the eligibility criteria: (a) plausibly
useful, (b) a competitor (BEAST) feature, (c) a proven quantity._

Gradient-based sampling with auxiliary **momentum**, targeting the **continuous**
parameters — node heights / branch lengths, substitution and clock rates,
tree-prior hyperparameters. BEAST ships HMC for exactly these (large phylogenetic
models), where it dramatically outperforms random-walk operators by using the
gradient `∂ℓ/∂θ` (the analytic branch-length gradient the NN-kernel featuriser
already anticipates) to take long, low-rejection trajectories.

**Why it connects to the NN-kernel program (the reason it surfaced now).** An MCMC
kernel is Markov (memoryless), so a learned proposal cannot carry persistent
"momentum"/agility across moves without breaking detailed balance — *unless* the
persistence is an **auxiliary variable**, which is precisely what HMC's momentum
is. HMC is the principled, valid way to give the sampler the cross-move persistence
that would otherwise be an illegal memory. So it is both a standalone efficiency
feature and the correct baseline against which any "the NN adapts faster / is more
agile" claim (vs F5.6/F5.7 adaptive operator scaling + weights) must be measured.

**Scope precision (do not overstate).** HMC applies to the CONTINUOUS parameters;
topology and alignment stay discrete (no standard HMC there). Extending momentum-
persistence to discrete topology moves is an open research question, NOT what BEAST
does — BEAST's HMC is the continuous-parameter win. v1 = HMC on branch lengths +
substitution/clock rates + heights (needs the reverse-mode gradient of the
Felsenstein + tree-prior log-density; the JAX port F5.3 or a hand-written adjoint
supplies it). Depends on: a differentiable likelihood path.

---

## 7. Phase F6 — Polish, GUI, validation campaigns

**Goal.** Reduce the activation energy for a new user to "I want to
use EvolMoves on my data" from "read the LaTeX, understand the
operator framework, write a config from scratch" to "click here,
upload your FASTA, get an answer".

### F6.1 GUI strategy (decision point — RESOLVED 2026-06-11)

Decision: **EvolBrew** — a web-based dashboard that grows from a
static config-builder (v1) into a live in-browser chain monitor (v2)
into a checkpoint-edit-resume workflow (v3).  Full proposal:
`doc/plans/evolbrew-dashboard.md`.

**Architectural strategy:** EvolBrew is a panel-based UI that
produces an `evolmoves launch`-compatible manifest.json — the BEAST
XML equivalent.  The manifest is the single canonical artifact
(matches F1.3 framing); no proprietary save format.  Plugin discovery
is via per-plugin `PluginDescriptor` metadata, so third-party plugins
appear in EvolBrew without per-plugin dashboard code.  A simple
read-only MSA + tree view is just one of the plugin panels (not a
separate tool).

**Tiered roadmap:**
- **v1 — BEAUti-faithful.**  Static config-builder.  Walk panels,
  download manifest, run separately via CLI.  ~2000 LOC frontend,
  ~80 LOC TS-backend.  M-tier (≈ 4–8 PM).
- **v2 — In-browser launcher + live dashboard.**  WASM engine runs
  chains in the same tab; trace plots / ESS / per-op acceptance
  rates update live.  +500 LOC.  S-tier (≈ 2–3 PM) incremental.
- **v3 — Checkpoint-edit-resume.**  Pause running chain, see observed
  per-op rates, edit operator weights, resume from checkpoint.
  Branch-and-keep workflow; `editLog` field in the manifest records
  the edits for reproducibility.  Marquee feature — no competing
  Bayesian phylo tool offers it.  +1000 LOC.  M-tier (≈ 3–5 PM)
  incremental.  Leverages F1.3 snapshot/resume + F5.5 extension F
  adaptation hook.

Sequencing: v1 lands after F1.6 manifest schema extension + ≥3
plugins with descriptors.  v2 lands after v1 has user traction.  v3
lands after v2 has stabilised.  Remote-run-submission backend (AWS /
cluster orchestration) is a separate post-v3 workstream, NOT a tier.

**Validation criteria:**
- v1: BEAST-tutorial-parity demo (H5N1 phylogeography through
  EvolBrew → posterior match within MC noise).
- v2: posterior from a v2-driven chain bit-identical (within MC
  noise) to the same manifest run via CLI engine.
- v3: pause-resume-without-edit produces bit-identical trajectory to
  the unpaused chain (F3.2 bit-identicality pattern).  `editLog`
  replay via `evolmoves launch` reproduces the edited-chain posterior
  bit-identically.  Operator-weight edits don't bias the eventual
  posterior (verify on simulated ground-truth fixture).

### F6.2 Documentation (S–M)
- **Tutorials** for the standard use cases (DNA + GTR+Γ,
  protein + LG+C20, FBD divergence-time, virus phylodynamics
  with Skygrid, HIV envelope codon-model selection); each a
  Jupyter notebook + config in `examples/`.
- **API docs** via TypeDoc (configured) + auto-extracted spec
  from the LaTeX (`CLAUDE.md` cross-reference table is the seed).
- **Methodology paper** describing the joint-inference advantage,
  positioned against BEAST / BAli-Phy / StatAlign.

### F6.3 Real-world validation campaigns (M)
Beyond `experiments/baselines/` — pick 2–3 published Bayesian
phylogenetic analyses and reproduce end-to-end (BEAST tip-dated
virus; BAli-Phy joint-inference reanalysis; PhyloBayes CAT if
F2.5 lands). Solicit collaboration with a working
phylogeneticist for each.

**Effort tier.** M (≈ 4–8 PM).

**Dependencies.** Everything above.

**Validation criteria.**
- A new graduate student can install EvolMoves and produce a
  publishable phylogeny in under 4 hours from the tutorials.
- At least one published reanalysis where EvolMoves agrees with
  / improves upon the original.

---

## 8. Gap analysis per competitor

### 8.1 vs BEAST 2

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Time-trees, calibration, tip-dating | absent | F3 |
| Relaxed clock (UCLN, random local) | absent | F3.4 |
| FBD, Yule, birth-death priors | absent | F3.1 |
| BEAGLE-backed GPU likelihood | absent | F5.1 (own GPU stack) / F5.3 (BEAGLE opt-in) |
| BEAUti GUI | absent | F6.1 |
| Tracer-compatible `.log` files | absent | F1.2 |
| BEAST XML import | absent | F1.1 |
| Mature codon, partition, model suite | absent | F2 |
| **Joint indel + alignment inference** | **present** | — (existing advantage) |
| **Alignment uncertainty in output** | **present (joint MCMC)** | F4.2 surfaces it |

**BEAST is the dominant Bayesian phylogenetic platform.** EvolMoves'
distinctive value vs BEAST is the principled indel model + joint
alignment inference. BEAST cannot give honest alignment uncertainty
because it conditions on a fixed input alignment; this is the
positioning we lead with.

### 8.2 vs BAli-Phy (Redelings & Suchard)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Joint MCMC over tree + alignment | **present** | — (the central feature; existing parity) |
| Mature substitution-model suite (codon, etc.) | absent / partial | F2 |
| Time-trees, dating | absent | F3 |
| Tracer-compatible output | absent | F1.2 |
| GPU acceleration | absent | F5.1 |
| BAli-Phy command compatibility | absent | F1.2 (output side) |
| Real-data benchmark validation | absent | F4.5 |
| Modern type-checked codebase | **present (TypeScript + strict)** | — (advantage in maintainability) |
| Plugin / extensibility | absent | F5.4 |

**BAli-Phy is the closest competitor by methodology.** It does joint
inference, has been validated extensively, and has codon models
and selection inference (Redelings 2014). EvolMoves' positioning vs
BAli-Phy is: (a) modern stack (TypeScript + JAX/Rust ports +
GPU vs BAli-Phy's mature C++), (b) cleaner LaTeX-first spec,
(c) extensible plugin system, (d) web-deployable via WASM.
BAli-Phy will win on "decades of testing" for years; we win on
"contributor-friendly architecture".

### 8.3 vs RevBayes (Höhna et al.)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Graphical model specification (Rev DSL) | absent | F5.4 (decision: TS/JSON API vs Rev DSL clone) |
| Wide model menu (substitution, demographics) | absent / partial | F2, F3.1 |
| Robust model-comparison via stepping-stone | absent | F4.4 |
| Joint indel-alignment inference | **present** | — |
| Time-trees with FBD | absent | F3 |
| GUI | absent | F6.1 |
| Mature ecosystem (tutorials, papers) | absent | F6 |

**RevBayes is the new-generation tool focused on flexibility.** Its
Rev DSL is genuinely powerful for users who specify exotic models,
and it has overtaken MrBayes in many "I want to customise the
model" niches. EvolMoves' plugin system (F5.4) is the analog;
the decision-point is whether to clone Rev DSL syntax or stay
TS/JSON.

### 8.4 vs MrBayes

| Capability | EvolMoves status | Closes in |
|---|---|---|
| Mature, stable, widely deployed | absent | F6.3 (validation campaigns) |
| BEAGLE-backed GPU | absent | F5.1 / F5.3 |
| Standard model menu | absent / partial | F2 |
| Auto burn-in, multi-chain MCMC, swap criterion | partial (replica-exchange exists) | F1.4 + existing |
| Convergence diagnostics | partial | F1.4 |
| Joint indel-alignment inference | **present** | — |

**MrBayes is the textbook choice for taught Bayesian phylogenetics.**
Its position is the conservative middle-ground tool; we won't
displace it on stability, but we beat it conceptually on
alignment uncertainty (it conditions on a fixed alignment) and
on time-trees + relaxed clocks (BEAST territory it lags on).

### 8.5 vs PhyloBayes (Lartillot et al.)

| Capability | EvolMoves status | Closes in |
|---|---|---|
| CAT site-heterogeneous mixture | absent | F2.5 (optional / scope-flexible) |
| Long-branch attraction robustness | partial (CAT is the field's answer) | F2.5 |
| Deep phylogeny (animal/plant/fungal phyla) | absent | F2.5 + F6.3 |
| Joint indel-alignment | **present** | — |
| Time-trees | absent | F3 |
| Mature ecosystem | absent | F6 |

**PhyloBayes has a real moat on CAT.** Their site-heterogeneous
mixture is the field's standard for resolving deep evolutionary
divergences where homogeneous LG/JTT models fail (long-branch
attraction). Without F2.5, EvolMoves is not competitive for
deep-phylogeny applications.

---

## 9. Strategic narrative (the elevator pitch)

When a phylogeneticist evaluates a new Bayesian inference tool,
they're trading away years of accumulated BEAST/BAli-Phy/MrBayes
expertise, tutorial libraries, and validation papers. The new
tool has to offer something the incumbents can't. EvolMoves'
distinctive value, articulated after F1–F6, runs:

**One: joint inference with honest alignment uncertainty.** BEAST
and MrBayes treat the input MSA as fixed truth, even though every
phylogeneticist knows it isn't. BAli-Phy and StatAlign attempted
joint inference but never reached BEAST-level model breadth.
EvolMoves combines joint inference (à la BAli-Phy) with the model
suite and divergence-time machinery (à la BEAST). The consensus
alignment with per-column reliability (F4.2) is the deliverable
that no other tool can produce honestly.

**Two: a modern, type-checked, contributor-friendly codebase.** The
LaTeX-first specification + TypeScript reference + JAX/GPU port
+ Rust/WASM CPU build means every algorithmic claim has a
machine-checked counterpart, and every model addition has a
clean path through the pipeline. BAli-Phy's C++ and BEAST's Java
are both mature but unwelcoming; the EvolMoves plugin system
(F5.4) lowers the bar for adding new models from "modify the
core" to "write a 200-line plugin".

**Three: web-deployable via WASM.** A Rust→WASM build means
small phylogenetic analyses (under a few minutes of compute)
can run client-side in the browser, with no installation. This
is genuinely new for the field — no Bayesian phylogenetic
inference tool today does this.

**Four: principled indel model, not affine gaps.** TKF92 and its
GGI extensions are real evolutionary models, with the proposal
kernels (`AlignSubtree`, `PruneGraftAlign`) and tempering
machinery validated against an external transducer oracle
(Machine Boss) to ≥ 7 decimals of precision on small fixtures.
The alignment "treatment" is principled, not heuristic.

**What EvolMoves cannot credibly do as well as the incumbents
even after the full roadmap:**

- **Decades of testing.** BEAST has fifteen years of
  user-discovered bugs fixed. We won't have that body of evidence
  for years.
- **Mature specialised models.** RY recoding, CAT-GTR, doublet
  RNA models, amino-acid recoding — many take years to implement
  well. We'll have GTR+Γ+I, codon M0/M1a/M2a, LG/C10/C20; not
  everything PhyloBayes does.
- **GUI familiarity.** BEAUti is decades old. A great web GUI
  still faces activation cost.
- **Cited validation.** F6.3 starts building it; only time
  accrues it.

The honest pitch: *EvolMoves is the right choice today if you
care about indels and alignment uncertainty; it will be the right
choice for standard cases over the 3–5 year roadmap; don't
abandon BEAST for tip-dated SARS-CoV-2 until F3 lands and is
validated.*

---

## 10. Decision points / open questions

These are choices the user has to make explicitly; the plan
above states recommendations but the user's input may revise
the trajectory.

### 10.1 Plugin system DSL: BEAST XML vs RevBayes Rev DSL vs TS/JSON API?
Recommendation: **TS/JSON API primary, BEAST XML importer as
adoption ramp.** Minimises scope (no interpreter), keeps the
codebase consistent, and lets BEAST users bring configs. A Rev
DSL clone is seductive but multi-PM and adds nothing for users
who don't already think in Rev. **Question**: how much weight
on "BEAST refugee ergonomics" vs "TS-native consistency"? If
the former wins, F5.4 becomes L → XL.

### 10.2 BEAGLE integration?
Recommendation: **self-hosted on JAX/WebGPU/WASM** per the
reference-algorithm mandate; `--likelihood-backend=beagle` as
low-effort opt-in (~1 PM). Requiring BEAGLE means a C-library
dependency, its own build/version management, and a non-WASM
backend (precluding F5.2's web-deploy story). **Question**: is
the "BEAGLE-compatible" sticker worth the build-system
complexity? If yes, F5.3 becomes M (~2–3 PM).

### 10.3 Unified config format vs format-per-competitor?
Recommendation: **one unified YAML/JSON config**, plus a
one-way BEAST XML import path. Avoids format-translation hell.
**Question**: should we also *export* BEAST XML and MrBayes
block format for users who want to run the same model in
multiple tools? Each adds ~1 PM to F1.2.

### 10.4 GUI strategy
Recommendation: **web app at evolmoves.org leveraging the WASM
build (F5.2)**. Genuinely novel for the field; BEAUti-clones
are common and don't differentiate. **Question**: is web-deploy
a priority, or "no GUI, just good docs" (S)? Web-app is M–L.

### 10.5 BEAST `Operator` taxonomy: clone or rename?
BEAST has a large `Operator` hierarchy (SubtreeJumpOperator,
WilsonBaldingOperator, ScaleOperator, UpDownOperator, …).
Recommendation: **map the essential 10–15 operator types
directly; invent fresh names for the rest.** The user is the
expert here. **Question**: match BEAST names exactly for
adoption, or freedom to rename (e.g. `BranchSliding` is clearer
than `UniformOperator(branchLengths)`)?

### 10.6 CAT vs CAT-Poisson vs no CAT?
F2.5 is large; PhyloBayes' moat is real. Options: full CAT
(XL), CAT-Poisson (L, captures most empirical gain), no CAT
(recommend PhyloBayes). **Question**: is deep phylogeny
(animals, fungi, plants at phylum level) a target use case, or
are we focused on within-species / divergence-time / virus /
alignment-uncertain use cases?

### 10.7 Time-trees vs subs/site as the default mode
F3 introduces time-trees as a parallel mode. **Question**:
default to time-trees (BEAST convention; what most 2026
phylogeneticists want) or subs/site (BAli-Phy / current
EvolMoves convention)? UX call depending on target audience.

---

## 11. Prioritisation heuristic (~100 words)

Given finite engineering time, build *in the order that
maximises adopters per PM invested*. Three rules:

1. **Ship F1 before anything else.** A tool that can't read NEXUS,
   write `.log` for Tracer, or be `launch config.yaml` is not
   usable, regardless of how good the kernel is. F1 takes ~ 8 PM
   and is the single most adoption-leveraged spend.
2. **F2 substitution-model breadth and F4.2 alignment-consensus
   come next**, in parallel if possible. Models unblock use
   cases; consensus alignment is the distinctive output story.
3. **F5 ports, F3 time-trees, F4.4 marginal-likelihood, and F6
   polish are roughly tied** for next-priority and should be
   ordered by which user (collaborator, reviewer, grant) is
   making the loudest request.

If the user only gets two years of focused work: aim for F1
+ F2 (GTR + Γ + LG + codon-M0) + F4.2 + F5.2 Rust/WASM. Skip
F3 (time-trees) and tell users to use BEAST until F3 lands.
This delivers a defensible "joint-inference alternative for
non-time-tree analyses" — the minimum viable product.

---

## 12. Cross-references to existing planning

| This plan section | Existing-plan reference | Relationship |
|---|---|---|
| F1.5 (oracle harness extension) | `experimental-plan.md` §2.2 | Extends the same harness to GTR + protein. |
| F2.4 (rate heterogeneity) | none | Net-new. |
| F3 (time-trees, relaxed clock) | none | Net-new. |
| F4.2 (consensus alignment) | `experimental-plan.md` §3.2 | Extends the BAliBASE benchmark with FSA-style output. |
| F4.4 (marginal likelihood) | none directly; reuses replica-exchange infrastructure | Stepping-stone needs power-posterior chains, which already exist. |
| F5.1 (JAX port) | `jax-port.md` entire | Cites and adopts. |
| F5.2 (Rust → WASM port) | `rust-port.md` entire | Cites and adopts. |
| F5.5 (adaptive operator scaling) | `replica-ladder-and-kernel-mix-survey.md` §1bis | Adopts the same 0.234-target heuristic. |
| F6.3 (validation campaigns) | `experimental-plan.md` §3.2 | Expands beyond BAliBASE. |

The plans are mutually supporting: `experimental-plan.md`
verifies the kernel; this plan extends the platform; the JAX
and Rust port plans translate the kernel; the tempering survey
tunes the operator mix; this roadmap is the umbrella that
schedules all of them together.

---

## 13. Bibliography notes (verify before pinning)

Citations referenced in the plan, to be added to
`doc/tex/refs.bib` only after the global citation rule is
satisfied (fetch paper, find quote, store in `note`). All have
been confirmed to exist; only the supporting-quote step remains.

| Proposed key | Paper |
|---|---|
| `NovakEtAl2008` | Novák, Miklós, Lyngsø, Hein 2008, *Bioinformatics* 24(20): 2403–2404, "StatAlign". |
| `LunterEtAl2005` | Lunter, Miklós, Drummond, Jensen, Hein 2005, *BMC Bioinformatics* 6:83, "Bayesian coestimation of phylogeny and sequence alignment". |
| `HermanEtAl2015` | Herman, Novák, Lyngsø, Szabó, Miklós & Hein 2015, *BMC Bioinformatics* 16:108 (DOI 10.1186/s12859-015-0516-1), "Efficient representation of uncertainty in multiple sequence alignments using directed acyclic graphs". |
| `HolmesDurbin1998` | Holmes & Durbin 1998, *J Comput Biol* 5(3): 493–504 (DOI 10.1089/cmb.1998.5.493), "Dynamic programming alignment accuracy". |
| `BradleyEtAl2009` | Bradley et al. 2009, *PLOS Computational Biology* 5(5): e1000392, "Fast statistical alignment". |
| `AyresEtAl2012` | Ayres et al. 2012, *Systematic Biology* 61(1): 170–173, "BEAGLE". |
| `XieEtAl2011` | Xie, Lewis, Fan, Kuo, Chen 2011, *Systematic Biology* 60(2): 150–160, "Improving marginal likelihood estimation". |
| `VatsKnudson2021` | Vats & Knudson 2021, *Statistical Science* 36(4), "Revisiting the Gelman–Rubin Diagnostic". |
| `HeathHuelsenbeckStadler2014` | Heath, Huelsenbeck, Stadler 2014, *PNAS* 111(29): E2957–E2966, "The fossilized birth-death process". |
| `DrummondEtAl2006` | Drummond, Ho, Phillips, Rambaut 2006, *PLOS Biology* 4(5): e88, "Relaxed phylogenetics and dating with confidence". |

Existing `refs.bib` entries re-used unchanged:
`RedelingsSuchard2005/2006/2007`, `Redelings2014/2021`,
`HolmesBruno2001`, `WestessonEtAl2012`, `RedelingsEtAl2024`,
`AtchadeRobertsRosenthal2011`, `HukushimaNemoto1996`,
`ThorneEtAl91/92`, `Holmes2017/2020`, `green1995reversible`,
`Durbin98`, `MolerVanLoan2003`, `DormandPrince1980`.

---

## Appendix A. Phase-by-phase deliverable matrix

| Phase | New files / dirs | Modified subsystems | Net-new TS modules (approx) |
|---|---|---|---|
| F1 | `ts/io/nexus.ts`, `ts/io/beast-xml.ts`, `ts/diagnostics/multivariate-rhat.ts`, `experiments/oracle/cases/gtr_*.json` | `cli/evolmoves.ts`, `mcmc-runner.ts` (error handling), `diagnostics.ts` | 4–6 |
| F2 | `ts/substmodels/gtr.ts`, `ts/substmodels/codon.ts`, `ts/substmodels/rate-het.ts`, `ts/substmodels/partition.ts`, `ts/substmodels/cat.ts` (optional) | `submat.ts`, `mcmc.ts` (likelihood), `felsenstein.ts` (rate categories) | 6–10 |
| F3 | `ts/treepriors/yule.ts`, `ts/treepriors/birth-death.ts`, `ts/treepriors/fbd.ts`, `ts/treepriors/coalescent.ts`, `ts/treepriors/masco.ts`, `ts/clock/relaxed.ts`, `ts/calibration.ts`, `ts/timetree.ts`, `ts/phylogeo/trait-ctmc.ts` | `history.ts` (timetree mode + `leafAnnotations?` field), `mcmc-runner.ts` (new operators) | 10–14 |
| F4 | `ts/posterior/mcc.ts`, `ts/posterior/consensus-align.ts`, `ts/posterior/post-pred.ts`, `ts/posterior/stepping-stone.ts`, `experiments/baselines/Snakefile` | `cli/evolmoves.ts` (new subcommands) | 4–6 |
| F5 | `jax/evolmoves_jax/*` (per `jax-port.md`), `rust/evolmoves-*/*` (per `rust-port.md`), `ts/plugins/*` | `mcmc-runner.ts` (adaptive scaling, plugin loading) | 4–8 TS + JAX + Rust crates |
| F6 | `web/*` (web app), `docs/tutorials/*`, `examples/*` | docs (TypeDoc), CI (web build) | 0–2 TS |

Net-new TS modules total: ~30–50 across the full roadmap.
JAX and Rust ports are tracked by their own plans.

---

End of plan.
