# Cross-tool benchmark (F4.5) — first live run + EvolMoves profiling

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

**Date:** 2026-07-12. **Case:** `globins-fixed-lg` — 10 globins (159 aa), FIXED alignment, LG, free
branch lengths, uniform tree prior. Tools: EvolMoves vs BEAST2 2.7.7 vs RevBayes 1.3.2 vs BAli-Phy 4.2.
All four installed locally + on PATH (BAli-Phy reuses the existing `~/baliphy`; BEAST bundled-JRE +
OBAMA-for-LG; RevBayes via bioconda/micromamba to dodge the box's glibc 2.31).

## Harness was never validated live — fixed
The F4.5 CLI + BEAST/RevBayes adapters had never run against live tools. Fixes (committed): ESM entry
bug; RevBayes `phyloCTMC`→`dnPhyloCTMC`; BEAST tree `taxonset`/`name=stateNode`, `ConstantPopulation`
FQN, invalid `RandomTree`-uniform-prior → weak fixed-rate Yule, LG→`obama.substitutionmodel.OBAMA_LG`,
`UniformOperator`→tree `Uniform`. (Pre-existing, unrelated: 3 tracer-log parser unit tests fail on main.)

## Correctness — the headline
**EvolMoves ≈ BEAST2 ≈ RevBayes on likelihood** (−2435.6 / −2438.6 / −2438.9; pairwise z = 0.2–1.9) —
a three-way check that EvolMoves' substitution likelihood matches two mature independent implementations.
**BAli-Phy is the outlier** (likelihood −2396.5, treeLength 1.08 vs EvolMoves' 6.0 — shorter trees AND
higher likelihood, internally contradictory) ⇒ likely a log-column/units parsing bug in the baliphy
adapter, not a real model difference. TODO: reconcile the baliphy adapter's columnMap/units.

## Performance — EvolMoves is ~250× slower per iteration
- BEAST does 200k iters in ~1 s; **EvolMoves is ~0.1 s/iter** (interpreted tsx + heavy per-move work).
- EvolMoves has a default **30-min wall-clock cap** (`--max-seconds 1800`), so it silently stopped at
  ~21k of the requested 200k iters (8k on longer seqs). Fixed: the adapter now passes `--max-seconds
  86400`, and the report's new **ESS/move (ESS per 1,000 iters)** table + "iters run" column surface any
  shortfall. ESS/second = throughput (favours compiled tools); ESS/move = move quality independent of
  code speed (the fair EvolMoves-vs-BAli-Phy comparison).
- **Topology barely mixes:** SPR 0.9%, NNI 0.7%, SPRA 0.7%, NNIA 0.7% acceptance — only 5–10 topology
  changes in ~21k iters. This is the known real-protein topology-mixing bottleneck
  (`[[baliphy-topology-mixing]]`, `[[attachment-selection-bottleneck]]`), now quantified vs a live peer.

## Profiling — what to optimize (V8 `--prof`, 3k-iter globins run)
Top JS self-time (of ~36% accounted; ~60% "unaccounted" = native/inlined/mathjs):
| function | self | notes |
|---|--:|---|
Top JS self-time (of ~36% accounted). **CORRECTION (2026-07-12):** the main sequence likelihood DOES
use WASM (`wasmAvailable()` is true; the WASM path packs branch matrices for the WASM DP and never calls
`computeFelsensteinMatrix`). So the TS `computeFelsensteinMatrix` is **NOT the likelihood eval** — it's
the **carried-CLV attachment scoring**, which is **TS-only (no WASM tier)** and called per-candidate-edge
by the default likelihood-weighted attachment (`--reattach-attach likelihood`). The `--prof` bottom-up
mis-attributed 62% of it to `felsensteinMSALogLikelihood` (inlining/async artifact); the real driver is
carried-CLV (`getUpDown`/`scoreEdge`/`getColProb`/`insideOutside`/`pullUp`).
| function | self | notes |
|---|--:|---|
| `computeFelsensteinMatrix` (felsenstein.ts) | **17.5%** | TS Felsenstein DP — driven by **carried-CLV attachment scoring** (TS-only), NOT the likelihood (that's WASM) |
| `insideOutsideMessages` (carried-clv.ts) | 7.1% | carried-CLV inside-outside (TS) |
| `pullUp` (carried-clv.ts) | 6.1% | carried-CLV pull-up (TS) |
| GC | 7.6% | allocation churn (mathjs DenseMatrix + per-move objects) |
| `BuildMSA` (history.ts) | 1.4% | MSA rebuilt per move |

**Optimization targets, ranked:**
1. **Carried-CLV attachment scoring is TS-only (~30% incl., no WASM tier)** — `computeFelsensteinMatrix`
   +`insideOutside`+`pullUp`+`scoreEdge`, called per candidate edge by the likelihood-weighted attachment.
   The single biggest lever: give carried-CLV a WASM tier (as the main likelihood has), and/or reuse
   messages across candidates. AMPLIFIED ~3× by the `C_topology=3` calibration default.
2. **GC 7.6%** — cut allocation churn: mathjs matrices → typed arrays in the carried-CLV / Felsenstein
   hot path.
3. **`BuildMSA` per move (1.4%)** — incremental/cached MSA instead of a full rebuild each iteration.

**Topology move: the benchmark ran the WEAK default moves.** reattachMtm (`--weight-spra-pendant-mtm`)
and BMTR (`--weight-batch-reattach`) — the multiple-try + likelihood-surrogate moves that SHOULD be the
main topology move — are **default 0 (off)**, so the run used plain SPRA/SPR/NNI (~0.7% accept). The
pendant length is the acceptance bottleneck (`[[regraft-branchlen-bottleneck]]`: pendant lever +31). The
adapter now enables reattachMtm as the primary global topology move.

**The `C_topology=3` tradeoff is visible here:** it triples topology-move attachment scoring (carried-CLV)
cost for the ~2× topo-ESS the calibration bought — a deliberate ESS/second-vs-mixing tradeoff to keep in
mind when reading the benchmark.

## Status
ESS/second + ESS/move both reported; profiling done; the full `globins-fixed-lg` run is in progress
(re-render its report with the ESS/move tables once BAli-Phy finishes, since it launched pre-ESS/move).

## Fixed-alignment removed from the benchmark → JOINT rerun (2026-07-13, Ian)
The fixed-alignment case (`--electric-monk`) was NOT a fair EvolMoves benchmark: it DISABLES every
re-aligning move (alignSubtree/Branch/Node, nniAlign, SPRA, reattachMTM), leaving only topology-only
SPR/NNI (~0.7% accept on divergent protein), so it never exercises EvolMoves' strength (joint
alignment+tree via reattachMTM). Ian: "That shouldn't be part of the benchmark. Take it off. Rerun it."
- New case `benchmarks/cases/globins-joint-lg.json` (`fixedAlignment:false`): EvolMoves (reattachMTM,
  `--weight-spra-pendant-mtm 4`) vs BAli-Phy (RS07 indel). BEAST2 / RevBayes cannot co-sample the
  alignment, so they are correctly SKIPPED (`appliesTo(c)=c.fixedAlignment` → `skipped-not-applicable`).
- `chainLength` kept modest (20k, thin 50): joint reattachMTM+carried-CLV is ~0.75 s/iter (measured live —
  the carried-CLV TS attachment scoring is the driver, per the profiling above), so the original 200k
  would take ~40 h. 20k gives ~360 post-burn-in samples for a topology-ESS/move + ESS/second read.
- Shared branch-length prior via the H2 `BenchmarkPriors` schema: `branchLengthMean 0.5` ⇒ EvolMoves
  `--bl-prior-rate 2`, RevBayes `bl ~ dnExponential(2)` — the tools now emit the SAME free-branch-length
  prior instead of each baking its own (RevBayes's old hardcoded `dnExponential(10)` = mean 0.1 was tight
  for divergent globins). The joint rerun is EvolMoves-vs-BAli-Phy, so only EvolMoves's prior is directly
  set here; BAli-Phy keeps its default (documented residual).
- The EvolMoves joint run samples healthily (finite logL ~-2516, tree length ~5.2, no throws) — it is
  slow, not broken.
