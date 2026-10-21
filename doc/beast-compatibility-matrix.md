# BEAST2 ↔ EvolMoves compatibility matrix

Which BEAST2 XML constructs the converter (`ts/io/beast-import.ts`,
`beastToEvolMoves`) maps onto EvolMoves CLI flags, and what it can't map.

Status legend:

- **✓ full** — a faithful, shipped EvolMoves equivalent.
- **~ partial** — mapped to a close-but-not-identical EvolMoves model, or
  mapped with a caveat (a superset, a re-parameterisation, a default the user
  should review). The converter emits a **warning**.
- **✗ unsupported** — no EvolMoves equivalent; the converter records it in
  `conversion.unsupported` (**never silently dropped**) and, where a sensible
  fallback exists, uses it with a warning.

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
| `dataType="standard"` / binary / morphological | — | ✗ | EvolMoves is sequence-only (nucleotide/protein/codon). |

## Tip metadata

| BEAST2 construct | EvolMoves target | Status | Notes |
|---|---|---|---|
| `<trait traitname="date" value="A=x,B=y">` (TraitSet) | `--dates <tsv>` | ✓ | Decimal-year values written to a dates TSV. `traitname="date-backward"` (ages before present) is written as negated ages (`-age`), preserving relative tip ages, with an import warning; mixing forward and backward dates is refused. Numeric values honour `units` (`year`, `month`, `day`). |
| `<date value=>` per-taxon child (BEAST1) | `--dates <tsv>` | ✓ | Same path, including `direction="backwards"` and `units` (`years`, `months`, `days`). |
| `<trait traitname="location">` / typeTrait | `--masco-deme-data` (under `--masco`) / trait TSV | ~ | The discrete-trait TSV is always written, but a phylogeography *flag* is auto-emitted only as `--masco-deme-data` when the tree prior is Mascot. A plain Lemey trait-CTMC run (`--trait-ctmc` / `--trait-data`) is not auto-wired — pass the emitted TSV manually. |
| `<attr name= value=>` per-taxon (BEAST1) | trait TSV | ✓ | Same path. |
| Calendar-date STRINGS (`2011-05-03`, `2011-05`) | `--dates <tsv>` | ✓ | Converted to decimal years with the same leap-aware rule as `--dates` sidecars (`2011-05-03` → 2011.334…). A TraitSet `dateFormat` built from `y`/`M`/`d` fields (e.g. `dd/MM/yyyy`, `d MMM yyyy`) is honoured; two-digit years and time-of-day fields are refused. An unparseable date fails the import instead of being truncated. |
| Sampled tip-date UNCERTAINTY (date prior + move) | — | ✗ | EvolMoves fixes dated leaf ages; no tip-date sampling. |

## Tree priors (genealogy)

| BEAST2 construct / package | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `Coalescent` + `ConstantPopulation` | `--time-tree` (constant-Ne coalescent, the default) | ✓ | Contemporaneous or serial (with `--dates`). |
| `Coalescent` + `ExponentialGrowth` | `--growth-coalescent-exp` | ✓ | Ne(t)=Ne0·e^{−g·t}. |
| `Coalescent` + `LogisticGrowth` | `--growth-coalescent-logistic` | ✓ | Present size N0, carrying capacity K, growth g. |
| `YuleModel` | `--yule` | ✓ | Pure-birth diversification. |
| `CalibratedYuleModel` | `--yule` + `--calibrate` | ~ | Yule + the node calibration(s) map separately (MRCAPrior rows). |
| `BirthDeathGernhard08Model` / `BirthDeathModel` | `--birth-death` | ✓ | Constant-rate birth-death (net diversification + turnover). |
| `FossilizedBirthDeath` | `--fbd` | ✓ | Serial sampling through time at rate ψ (dated tips). |
| `SABirthDeathModel` (sampled ancestors) | `--fbd` | ~ | EvolMoves `--fbd` has NO sampled-ancestor moves (each sample is a terminal tip); warns. |
| `BirthDeathSkylineModel` / `…Serial` (bdsky) | `--bdsky` (+ `--bdsky-intervals`, `--bdsky-rho`) | ~ | R_e(t) skyline. EvolMoves reparam: R_e, δ=becomeUninfectious, s=samplingProportion. Interval count read from `reproductiveNumber` dimension; explicit priors/change-times need manual review. |
| `BDSIR` (mechanistic SIR birth-death, bdsky package) | `--bdsir` *(opt-in)* | ✗ | EvolMoves ships `--bdsir` (mechanistic SIR birth-death → R₀, susceptible population, prevalence — the birth-death analog of `--phydyn`), but the **converter does not detect it**; enable manually. Recorded as unsupported auto-detection. |
| `BDMM` / `BDMM-Prime` (multi-type BD) | `--bdmm` | ✓ | Multi-type / structured birth-death-migration (per-type R_e + between-type migration). Per-leaf types via `--bdmm-deme-data` (a leaf→type TSV; use the emitted trait TSV if the XML carries a type trait). v1 is density-only (ancestral-type reconstruction + sampled origin-frequency deferred). |
| `Mascot` / structured coalescent (MultiTypeTree) | `--masco` + `--masco-deme-data` | ✓ | First-order structured coalescent; needs a per-leaf deme trait. Serial tips supported. |
| `PhyDyn` (SIR/SEIR ODE coalescent) | `--phydyn` *(opt-in)* | ✗ | EvolMoves ships `--phydyn` (ODE-structured SIR coalescent → R₀, recovery rate γ, prevalence — the coalescent analog of `--bdsir`), but the **converter does not detect PhyDyn** (its XML encodes an arbitrary ODE); a PhyDyn model falls through to the default coalescent. Enable `--phydyn` manually for the single-population SIR case. Structured/SEIR PhyDyn is a later increment. |
| `BayesianSkyline` / `SkyGrid` / `ExtendedBayesianSkyline` | *(fallback)* | ✗ | No non-parametric coalescent skyline in EvolMoves. Fallback: parametric growth (`--growth-coalescent-*`) or `--bdsky` (piecewise-constant BD). Recorded as unsupported. |

## Substitution models

| BEAST2 construct | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `GTR` | `--gtr` | ✓ | General time-reversible; exch/freq sampled (freq on by default). |
| `HKY` / `TN93` / `K80` / `TrN` | `--gtr` | ~ | No HKY/TN93-CONSTRAINED sampler in EvolMoves; `--gtr` is a superset. For the exact single-κ constraint, fix the model matrix. Warns. |
| `JC69` / JukesCantor | *(fixed -m matrix)* | ✓ | Equal-rate default; run the fixed model matrix (no sampler needed). |
| Empirical protein (LG / WAG / JTT / Dayhoff / cpREV / mtREV / Blosum62) | *(-m model JSON)* | ~ | Supplied via `-m` (e.g. the bundled LG/WAG JSON), not a flag; no substitution-parameter sampling. Warns. |
| Protein +C profile mixture (CAT-like) | `--sample-cmixture` / `--sample-cat` | ~ | Not auto-detected from BEAST (BEAST rarely runs these); available in EvolMoves if the user opts in. Not mapped automatically. |
| Codon GY94 / MG94 (single ω, M0) | `--sample-gy-omega` | ✓ | Goldman-Yang dN/dS. Requires a 61-codon model (`-m ecm-rest.json`); κ fixed at 2 unless `--sample-gy-kappa`. |
| Per-site selection (FUBAR / M8 / RenaissanceCounting) | `--sample-site-omega` | ~ | Per-site ω mixture. FIXED-ALIGNMENT (alignment + topology moves disabled). Detected heuristically from spec/id; converter DOES emit the flag. |
| Two-ratio branch model (foreground clade) | `--branch-omega <taxa>` | ~ | Per-branch ω (PAML two-ratio). The **converter emits no flag** (warning only — the XML clade isn't auto-resolved to leaf names); supply the foreground taxa manually. FIXED topology. |
| Branch-SITE model A (`BranchSiteModel`) | `--branch-site-omega <taxa>` | ~ | The full PAML branch-site test (a fraction of foreground sites under ω₂≥1 vs purifying/neutral background). Converter emits no flag (warning only); supply taxa manually. FIXED alignment + topology. |

## Site model (rate heterogeneity)

| BEAST2 construct | EvolMoves flag | Status | Notes |
|---|---|---|---|
| `siteModel gammaCategoryCount="K"` (+Γ) | `--gamma K` | ✓ | Yang median discrete-Γ. |
| `proportionInvariant` (+I) | `--invariable` | ✓ | Invariable-sites class. |
| RASER / covarion (heterotachy across lineages) | `--sample-raser` / `--sample-raser-persite` | ~ | EvolMoves ships covarion/SSRV (global-ν `--sample-raser`; per-site rate-shift detection `--sample-raser-persite`, reporting per-site P(ν>0) + a shift-branch report), but BEAST's covarion package isn't auto-detected; opt-in in EvolMoves. |

## Clock models

| BEAST2 construct | EvolMoves target | Status | Notes |
|---|---|---|---|
| `StrictClockModel` | `--strict-clock` | ~ | One shared clock rate. **Converter caveat:** the dated-time-tree default is the UCLN *relaxed* clock, so a faithful strict run needs `--strict-clock` — but the converter currently emits only `--time-tree` (⇒ UCLN semantics) with a warning. Add `--strict-clock` manually. |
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
| Heled-Drummond calibrated-tree-prior correction | — | ~ | EvolMoves uses naive multiplicative composition (documented v1 approximation), matching BEAST's older behaviour but not the corrected calibrated tree prior. |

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

It NEVER silently drops. Each unmapped construct is pushed onto
`conversion.unsupported` with a `construct` + a `reason` (the closest EvolMoves
alternative), and — where a defensible fallback exists (skyline→constant-Ne,
UCED→UCLN) — that fallback is emitted with a `warning`.
The caller (the `evolmoves import` subcommand, or the test harness) prints
`warnings` + `unsupported` to stderr so nothing is lost.

Roll-up over the current matrix (the seven construct tables above, excluding
the "things EvolMoves has that BEAST does not" table):
**~47 distinct BEAST constructs catalogued** — roughly **25 full (✓)**,
**14 partial (~)**, **8 unsupported / opt-in-only (✗, with fallbacks)**.

Two known **converter gaps** (code, not doc): `StrictClockModel` emits only
`--time-tree` rather than `--strict-clock` (`ts/io/beast-import.ts`, `mapClockModel`),
and branch-site / two-ratio detection emits a warning but no `--branch-omega` /
`--branch-site-omega` flag. Fixing either in code would upgrade its row's status.
