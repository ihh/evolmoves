# BEAST2 ↔ EvolMoves compatibility matrix

Which BEAST2 XML constructs the converter (`ts/io/beast-import.ts`,
`beastToEvolMoves`) maps onto EvolMoves CLI flags, and what it can't map.

Last checked against the converter and option registry: **2026-09-27**.

Status legend (automatic conversion, not the entire library surface):

- **✓ full** — a faithful, shipped EvolMoves equivalent.
- **~ partial** — mapped to a close-but-not-identical EvolMoves model, or
  mapped with a caveat (a superset, a re-parameterisation, a default the user
  should review). The converter emits a **warning**.
- **✗ unsupported** — automatic conversion cannot reproduce the construct.
  A manual EvolMoves equivalent may exist; the notes distinguish it from the
  converter's output. Recognized unsupported models are recorded in
  `conversion.unsupported`; a fallback does not make the conversion faithful.

**A structural difference, stated once:** EvolMoves **co-samples the multiple
sequence alignment jointly with the tree**; BEAST takes a **fixed** alignment.
Every conversion therefore carries a warning: to reproduce BEAST's
fixed-alignment semantics, add
`--electric-monk` to `evolmoves mcmc` (or set `options.electricMonk` to `true`
in the imported manifest before `launch`). This holds the alignment fixed,
treats gaps as missing data, and switches off the indel likelihood while
retaining non-realigning tree and parameter moves.
Original columns are preserved with a supplied tree or a tree-less BioNJ warm start.
Conversely, EvolMoves's alignment uncertainty is a capability BEAST lacks.

---

## Input data

| BEAST2 construct | EvolMoves target | Status | Notes |
|---|---|---|---|
| `<data>` / `<alignment>` + `<sequence taxon= value=>` (BEAST2) | alignment FASTA → `-i` (warm-start) or Stockholm | ✓ | Written by `rowsToFasta` / `toStockholm`. |
| `<alignment>` + `<sequence><taxon idref=>…</sequence>` (BEAST1) | same | ✓ | Both sequence shapes parsed. |
| `dataType="nucleotide" / "aminoacid" / "codon"` | alphabet family | ✓ | Normalised; drives substitution mapping. |
| Multiple `<data>` partitions | one partition per run | ~ | Uses the first; warns. Run the converter per partition, or `--families` for a joint fit. |
| `<data idref=…>` reference (no sequences) | — | ✓ | Correctly ignored (not treated as a second alignment). |
| `dataType="standard"` / binary / morphological | manual alphabet + model | ✗ | Explicitly reported as unsupported conversion. EvolMoves supports custom alphabets, but the converter cannot infer a faithful alphabet and substitution model for these data. |

## Tip metadata

| BEAST2 construct | EvolMoves target | Status | Notes |
|---|---|---|---|
| `<trait traitname="date" value="A=x,B=y">` (TraitSet) | `--dates <tsv>` | ✓ | Decimal-year values written to a dates TSV. `traitname="date-backward"` (ages before present) is written as negated ages (`-age`), preserving relative tip ages, with an import warning; mixing forward and backward dates is refused. Numeric values honour `units` (`year`, `month`, `day`). |
| `<date value=>` per-taxon child (BEAST1) | `--dates <tsv>` | ✓ | Same path, including `direction="backwards"` and `units` (`years`, `months`, `days`). |
| `<trait traitname="location">` / typeTrait | `--masco-deme-data` or `--bdmm-deme-data` / trait TSV | ~ | Writes the discrete-trait TSV and wires it for recognized Mascot and BDMM priors. Plain trait-CTMC analyses still require manual `--trait-ctmc` / `--trait-data`. Missing BDMM types produce an explicit unsupported entry. |
| `<attr name= value=>` per-taxon (BEAST1) | trait TSV | ✓ | Same path. |
| Calendar-date STRINGS (`2011-05-03`, `2011-05`) | `--dates <tsv>` | ✓ | Converted to decimal years with the same leap-aware rule as `--dates` sidecars (`2011-05-03` → 2011.334…). A TraitSet `dateFormat` built from `y`/`M`/`d` fields (e.g. `dd/MM/yyyy`, `d MMM yyyy`) is honoured; two-digit years and time-of-day fields are refused. An unparseable date fails the import instead of being truncated. |
| Sampled tip-date UNCERTAINTY (date prior + move) | manual `--date-uncertainty` | ✗ | EvolMoves samples uncertain tip dates with uniform or normal priors. The converter does not map those date priors or emit this flag; reconstruct the uncertainty specifications manually. |

## Tree priors (genealogy)

| BEAST2 construct / package | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `Coalescent` + `ConstantPopulation` | `--time-tree` (constant-Ne coalescent, the default) | ✓ | Contemporaneous or serial (with `--dates`). |
| `Coalescent` + `ExponentialGrowth` | `--growth-coalescent-exp` | ✓ | Ne(t)=Ne0·e^{−g·t}. |
| `Coalescent` + `LogisticGrowth` | `--growth-coalescent-logistic` | ✓ | Present size N0, carrying capacity K, growth g. |
| `YuleModel` | `--yule` | ✓ | Pure-birth diversification. |
| `CalibratedYuleModel` | `--yule` + `--calibrate` | ~ | Yule + the node calibration(s) map separately (MRCAPrior rows). |
| `BirthDeathGernhard08Model` / `BirthDeathModel` | `--birth-death` | ✓ | Constant-rate birth-death (net diversification + turnover). |
| `FossilizedBirthDeath` | `--fbd` | ✓ | Serial sampling through time at rate ψ (dated tips). Requires a rooted binary genealogy; supply one explicitly rather than an unrooted BioNJ starting tree. |
| `SABirthDeathModel` (sampled ancestors) | terminal-tip `--fbd` approximation | ~ | Conversion emits `--fbd` with a warning. Experimental sampled-ancestor operators exist, but general alignment/rate-preserving sampled-ancestor sampling is still deferred; this import is not an equivalent sampled-ancestor analysis. |
| `BirthDeathSkylineModel` / `…Serial` (bdsky) | `--bdsky` (+ `--bdsky-intervals`, `--bdsky-rho`) | ~ | R_e(t) skyline. EvolMoves reparam: R_e, δ=becomeUninfectious, s=samplingProportion. Interval count read from `reproductiveNumber` dimension; explicit priors/change-times need manual review. |
| `BDSIR` (mechanistic SIR birth-death, bdsky package) | manual `--bdsir` | ✗ | Detected by its spec and explicitly reported as unsupported automatic conversion. EvolMoves has a mechanistic SIR birth-death model, but epidemic parameters and priors need manual configuration; the fallback tree prior does not reproduce BDSIR. |
| `BDMM` / `BDMM-Prime` (multi-type BD) | `--bdmm` + `--bdmm-deme-data` | ~ | Auto-wires extracted leaf types. Per-type R_e, migration, ancestral-type reports and optional `--bdmm-origin-freq` sampling are shipped. Review parameterization, priors and skyline settings; the converter does not reconstruct all BDMM/BDMM-Prime settings. |
| `Mascot` distribution | `--masco` + `--masco-deme-data` | ~ | First-order structured coalescent; needs a per-leaf deme trait. Serial tips supported. A `MultiTypeTree` state object alone does not identify a structured-coalescent distribution; generic distribution detection is covered separately by issue #52. |
| `PhyDyn` (SIR/SEIR ODE coalescent) | manual `--phydyn` / `--seir-phydyn` | ✗ | `phydyn.*` specs are explicitly reported as unsupported automatic conversion. Single-population SIR and multi-deme SIR structured-coalescent modes are shipped; arbitrary XML ODE systems are not translated. Review the equations before choosing a manual model. |
| `BayesianSkyline` / `SkyGrid` / `ExtendedBayesianSkyline` | *(fallback)* | ✗ | No non-parametric coalescent skyline in EvolMoves. Fallback: parametric growth (`--growth-coalescent-*`) or `--bdsky` (piecewise-constant BD). Recorded as unsupported. |

## Substitution models

| BEAST2 construct | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `GTR` | `--gtr` | ✓ | General time-reversible; exch/freq sampled (freq on by default). |
| `HKY` / `TN93` / `K80` / `TrN` | `--gtr` | ~ | No HKY/TN93-CONSTRAINED sampler in EvolMoves; `--gtr` is a superset. For the exact single-κ constraint, fix the model matrix. Warns. |
| `JC69` / JukesCantor | manual `--alphabet dna --subst-model jc69` | ~ | Fixed JC69 is built in. The converter emits a warning but no selector; explicitly select JC69 or provide its matrix with `-m`. No substitution-parameter sampling is needed. |
| Empirical protein (LG / WAG / JTT / Dayhoff / cpREV / mtREV / Blosum62) | manual `--subst-model` or `-m` | ~ | Built-in fixed selectors include `lg`, `wag`, `jtt`, `dayhoff`, `mtrev` and `hivb` with `--alphabet protein`. cpREV and Blosum62 require an explicit model JSON. The converter currently warns and emits no empirical-model selector; choose the matching model manually. |
| Protein +C profile mixture (CAT-like) | `--sample-cmixture` / `--sample-cat` | ~ | Not auto-detected from BEAST (BEAST rarely runs these); available in EvolMoves if the user opts in. Not mapped automatically. |
| Codon GY94 / MG94 (single ω, M0) | `--sample-gy-omega` | ✓ | Goldman-Yang dN/dS. Requires a 61-codon model (`-m ecm-rest.json`); κ fixed at 2 unless `--sample-gy-kappa`. |
| Per-site selection (FUBAR / M8 / RenaissanceCounting) | `--sample-site-omega` | ~ | Per-site ω mixture. Fixed alignment and topology. Configure per-site selection manually: the current codon conversion returns the M0 `--sample-gy-omega` fallback before reaching the FUBAR detector. |
| Two-ratio branch model (foreground clade) | `--branch-omega <taxa>` | ~ | The converter resolves an identifiable foreground taxon set and emits the flag (plus mode when recognized). Ambiguous or missing foregrounds produce guidance instead; review the resolved taxa. Fixed topology. |
| Branch-SITE model A (`BranchSiteModel`) | `--branch-site-omega <taxa>` | ~ | Resolves foreground taxa and emits the flag when identifiable, plus recognized `stem`/`clade` foreground scope. Missing or ambiguous foregrounds need manual specification. Fixed alignment and topology. |

## Site model (rate heterogeneity)

| BEAST2 construct | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `siteModel gammaCategoryCount="K"` (+Γ) | `--gamma K` | ✓ | Yang median discrete-Γ. |
| `proportionInvariant` (+I) | `--invariable` | ✓ | Invariable-sites class. |
| RASER / covarion (heterotachy across lineages) | `--sample-raser` / `--sample-raser-persite` | ~ | EvolMoves ships covarion/SSRV (global-ν `--sample-raser`; per-site rate-shift detection `--sample-raser-persite`, reporting per-site P(ν>0) + a shift-branch report), but BEAST's covarion package isn't auto-detected; opt-in in EvolMoves. |

## Clock models

| BEAST2 construct | EvolMoves target | Status | Notes |
|---|---|---|---|
| `StrictClockModel` | `--strict-clock` | ✓ | The converter emits `--strict-clock`, which implies `--time-tree` and selects one shared substitution rate. Plain `--time-tree` instead selects the default UCLN relaxed clock. |
| `UCRelaxedClockModel` (UCLN, lognormal) | `--time-tree` UCLN relaxed clock | ✓ | The default dated-time-tree relaxed clock; tune with `--clock-mean` / `--clock-sd`. |
| `UCRelaxedClockModelExponential` (UCED) | `--time-tree` UCLN | ✗ | EvolMoves ships the LOGNORMAL relaxed clock only; UCLN used as the closest. Recorded as unsupported. |
| Random Local Clock (RLC) | `--time-tree` UCLN | ✗ | No random-local-clock; UCLN fallback. Recorded as unsupported. |

## Calibrations / constraints

| BEAST2 construct | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `MRCAPrior` monophyletic + LogNormal density | `--calibrate "taxa:lognormal:M,S[:offset]"` | ✓ | offset = hard minimum age; `--calibrate` binds monophyly. |
| `MRCAPrior` + Exponential / Gamma / Normal / Uniform | `--calibrate` (matching family) | ✓ | All five `--calibrate` families mapped. |
| `MRCAPrior monophyletic="true"` with no density | `--constraint "taxa"` | ✓ | Pure monophyly constraint. |
| Multiple calibrations | multiple `--calibrate` / `--constraint` | ✓ | Emitted per MRCAPrior. |
| Heled-Drummond calibrated-tree-prior correction | manual `--calibrate-correction` | ~ | Naive multiplicative composition remains the default. The opt-in correction is shipped for whole-tree root and internal-clade age calibrations under the constant-size coalescent; other tree priors are refused. The converter maps calibration densities but does not infer this correction. |

## Things EvolMoves has that BEAST does not (for context)

| EvolMoves capability | BEAST equivalent |
|---|---|
| Joint alignment + tree co-sampling (statistical alignment, TKF92 indel) | none — BEAST fixes the alignment |
| Indel-rate (λ, μ, r) sampling; MixFrag fragment-mixture indels | none |
| TKF-DP / dynfield column coevolution (Potts / latent field) | none |
| MixDom domain-segmented Phylo-HMM | none (partial analogy: partitioning) |
| Alignment-trace ESS / MEA consensus alignment | none (BEAST has no alignment posterior) |

---

## How the converter behaves on an unmapped construct

**Conversion contract:** unsupported constructs must be reported, never silently
dropped; a fallback is not an equivalent analysis.

Recognized unsupported tree priors, clock models, substitution models and input
datatypes are listed in `conversion.unsupported` with a construct and reason.
Where a fallback exists (for example UCED→UCLN), warnings describe it. The CLI
prints both lists to stderr. These are model-specific recognizers, not a complete
validator for every BEAST XML element: review the input XML, emitted flags and
warnings, especially manual-only features listed above.

Roll-up counts the **rows** in the seven construct tables above (some rows group
multiple XML variants), excluding the comparison of EvolMoves-only capabilities:
**47 rows: 24 full (✓), 16 partial (~), 7 unsupported automatic conversions (✗)**.

Remaining manual conversion work includes fixed empirical/JC69 model selection,
tip-date uncertainty, calibrated-prior correction,
arbitrary epidemic ODEs, and custom input alphabets. Strict-clock and identifiable
foreground-clade selection flags are already emitted automatically.
