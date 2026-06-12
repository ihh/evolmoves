# Plan: Hands-free MCMC + tolerant input tidying

Status: **Commit 1 + Commit 2 landed** (2026-06-12).

- **Commit 1** — Thread A (hands-free) + Thread B (tolerant input, TS-correct);
  fast-suite green.
- **Commit 2** — three-tier IUPAC-aware Felsenstein: an obs→augmented CSR table
  (built from `buildObservationMap`, the shared source of truth) replaces the
  kernels' computed block replication.  Rust kernel (`reset_for_column` +
  `FelsensteinParams.obs_to_aug_*` + the two batch `wasm_api` exports) +
  `build:wasm`; the WASM `WasmModule` interface + marshalling pass the table; the
  WGSL dispatcher's host-side leaf-init uses the same `obsMap`.  The
  `setForceTsFallback`-on-degenerate route is removed (now `noteDegenerate`, just
  informational).  Validated: full suite **bit-identical** for canonical residues
  (the table == legacy expansion), and **WASM ≡ TS** on degenerate input
  (`_diag_wasm_degenerate_parity.test.ts`: root PSWM + full LL; −979.8950 both
  ways), and **WGSL ≡ WASM** on the GPU box (`run-felsenstein-prod-parity.ts`
  now injects degenerate residues: canonical |diff|=7e-6, degenerate |diff|=7e-6,
  both within tol — 2× RTX 2080 Ti, Dawn/Vulkan).  All three tiers numerically
  confirmed IUPAC-aware; no residual.
- **Commit 3** — selectable ESS-stop metric.  Empirically, logL ESS is the wrong
  auto-stop signal for MSA consensus: it decouples from alignment mixing in both
  directions (a fast-logL/slow-alignment model like +Γ stops too early at the
  sample floor; an identical-sequence delta posterior never equilibrates logL —
  branch lengths relax toward 0 — so it never stops and burns the whole budget,
  while the alignment is trivially fixed).  `MCMCConfig.essMetric:'logL'|'alignment'`
  + `mcmc --ess-metric` (default `alignment` under `--auto`) makes the
  `targetESS` stop track `alignmentTraceESS`, which is concordant with logL when
  they agree (LG08) and correct when they diverge.

Two independent threads requested together:

- **Thread A — Hands-free MCMC ("autopilot")**: point it at data and it manages
  itself — auto burn-in, live periodic diagnostics, ESS-targeted auto-stop,
  full mixing report at the end.  Closes the loop the BAliBASE-costing discussion
  exposed (no way to *act* on measured ESS; thinning/run-length set blind).
- **Thread B — Tolerant input tidying**: messy real-world inputs (BAliBASE) just
  work.  IUPAC degenerate residues (R/Y/N in DNA, B/Z/X in protein) decode to
  **multi-one-hot wildcards** in the likelihood instead of barfing.  Unknown
  characters → wildcard (lenient, default) or throw (strict, opt-in).

The two threads share nothing except the CLI; built and tested separately.

---

## Thread A — Hands-free MCMC

### What exists already (recon)
- Runner callbacks are all live: `onProgress`, `onSample`, `onProposal`,
  `onIterStart` (`mcmc-runner.ts` ~387-403, fired 1170/1421/1424/1436).
- Diagnostics are complete (`diagnostics.ts`): `effectiveSampleSize` (Geyer),
  `lugsailESS`/`vatsKnudsonRHat` (single-chain-capable), `geweke`, `autoBurnIn`,
  `alignmentTraceESS`, `topologyTraceESS`, `perParameterESS`, `convergenceReport`.
- CLI already prints a one-shot convergence report under `--verbose`
  (`evolmoves.ts` ~580) and applies `autoBurnIn` post-run (~486).
- **Missing**: nothing uses ESS to *drive* the run — no live reporting, no
  ESS-target auto-stop, no end-of-run mixing summary by default.

### Design
New CLI surface on `mcmc`:
- `--auto` — hands-free mode (auto burn-in ON, periodic diagnostics ON, final
  mixing report ON).  Implies `--auto-burn-in`.
- `--target-ess <N>` — stop once ESS(logL) on the post-burn-in trace ≥ N
  (upper-bounded by `-n` / `--max-seconds`, which become budget caps).
- `--diagnostic-interval <samples>` — cadence of live reports (default: every
  max(50, thinningRecords) thinned samples, ~10 reports over a run).

Runner additions (`MCMCConfig` + loop), minimal and backward-compatible:
- `targetESS?: number`, `essCheckIntervalSamples?: number`, `essMinSamples?`
  (default 50): every `essCheckInterval` recorded samples past `essMinSamples`,
  compute a live auto-burn-in cut then `lugsailESS` on the suffix; break when
  ≥ target.
- `onDiagnostic?: (snap) => void` where `snap = { iter, samples, essLL,
  rHatLL, burnIn, accept }` — fired at the same cadence for live printing.
- `MCMCResult.stoppedReason: 'targetESS' | 'wallClock' | 'iterations'`.
- Hook site: the thinning boundary (`mcmc-runner.ts` ~1408-1418), right after a
  post-burn-in record is pushed.  Only computes ESS on the check cadence so the
  per-iter cost is negligible.

CLI hands-free report (final), printed by default in `--auto`:
- stop reason + iters/samples used + elapsed
- ESS(logL) Geyer + lugsail, R̂(logL) Vats-Knudson, Geweke z
- `alignmentTraceESS`, `topologyTraceESS` on the post-burn-in histories
- top per-parameter ESS (`perParameterESS`)
- per-move acceptance table (already computed)
- **recommended thinning** = ceil(storedSamples / ESS_LL) — the empirical
  decorrelation factor, the exact number the BAliBASE costing needed.

Adaptive thinning: out of scope as a live controller (changes trace cadence
mid-run, complicates resume bit-replay); the recommended-thinning *report* gives
the same information hands-off.

### Files
- `mcmc-runner.ts`: + config fields, + loop ESS-check/onDiagnostic, +
  `stoppedReason`.
- `evolmoves.ts`: + flags, + `--auto` wiring (callbacks → live print), + final
  report block.
- `diagnostics.ts`: reuse as-is (maybe a small `recommendedThinning` helper).

---

## Thread B — Tolerant input + IUPAC multi-one-hot

### Architecture (recon-confirmed)
- Sequences are `SymIndex[]` (single index/position; gap = −1) — but degenerate
  symbols never need to be a *stored set*: they are stored as a single index into
  an **extended observed alphabet** (`base symbols ++ degenerate symbols`) and
  expanded to a base-symbol set only at the two leaf-encoding chokepoints.
- **Likelihood** leaf encoding: `computeFelsensteinMatrix` (felsenstein.ts
  176-181) lights up `invertedObservationMap.get(observedSym)`.
- **Proposal** leaf encoding: `logHistoryRootPSWM` (felsenstein.ts ~320) — same
  inverted-observation-map mechanism; the SMIDE match-odds at mcmc.ts 678-686
  consume its profiles.
- ⇒ Add degenerate keys to the inverted observation map and **both** the target
  likelihood and the alignment proposals see correct multi-one-hot leaves.
  Degenerate indices are ≥ baseLen and are used **only as map keys**, never to
  index the rate matrix or as an internal/ancestral state.

### B1 — `ts/iupac.ts` (new)
- `IUPAC_DNA`: R=AG Y=CT S=GC W=AT K=GT M=AC B=CGT D=AGT H=ACT V=ACG N=ACGT, U=T.
- `IUPAC_PROTEIN` ambiguity: B={D,N} Z={E,Q} J={I,L} X=all20; U→{C}, O→{K}
  (nearest-standard, documented — U/O are specific non-standard aa, not ambiguity
  codes).
- `detectAlphabetKind(baseAlph): 'dna' | 'protein' | 'other'` by symbol set.
- `extendedObservedAlphabet(baseAlph): { alphabet, expansion: Map<SymIndex,
  SymIndex[]>, degenerateStart }` — base ++ degenerate (canonical order); the
  single source of truth for index assignment, used by BOTH parsing and
  felsenstein.
- `tidyResidueChar(c, ext, mode)`: uppercase; base/degenerate/gap pass through;
  unknown → all-wildcard (N or X) in lenient (collect a warning) or throw in
  strict.  Gap chars: `-`, `.`, `~`.

### B2 — Felsenstein leaf (felsenstein.ts)
- A shared `buildObservationMap(alphabetMapping)` that returns the base inverted
  map AND appends degenerate entries: `degenerateIdx → flatten(baseIdx →
  invertedBase[baseIdx])`, derived from `alphabetMapping.observedAlph` (base) via
  `extendedObservedAlphabet`.  Used at both `precomputeFelsensteinParams` (102)
  and `logHistoryRootPSWM`'s leaf encoding — identical degeneracy in likelihood +
  proposals.
- No change to the pruning loop or matrix dimensions.

### B3 — Wiring (evolmoves.ts)
- `loadModel` keeps the base alphabet (rate-matrix size unchanged).  CLI builds
  `extendedObservedAlphabet(base)` once and passes `ext.alphabet` to
  `parseStockholm` / `parseFasta` / `parseMSA` and to `encodeWithGaps` (init), so
  degenerate/lowercase chars get valid indices instead of −∞/throw.
- Output writers re-emit via the extended alphabet (degenerate residues
  round-trip; `alphabet[idx]` already works once `idx` indexes the extended alph).
- `--strict-input` flag on `mcmc` + `init` (default lenient).  A one-line stderr
  summary of what was tidied (e.g. "uppercased 3 rows; 12 'X'→wildcard").

### B-tests
- `iupac.test.ts`: table correctness, strict-throws, lenient-wildcards+uppercase,
  gap normalization.
- `felsenstein-degenerate.test.ts`: leaf 'N' column-logprob == logSumExp over
  {A,C,G,T} one-hot columns; 'R' == marginal over {A,G}; singleton degenerate ==
  one-hot; protein 'X' == all-20 marginal.
- end-to-end: raw BAliBASE BB11025 (lowercase + degenerate) → finite initial LL
  (was −∞), `init` no longer throws.

---

## Order & landing
1. Thread A (runner + CLI + tests) — lower risk, self-contained.
2. Thread B (iupac.ts + felsenstein + wiring + tests).
3. Fast suite green; demo on raw BAliBASE.
4. Amend `competitive-platform-roadmap.md` (add the two ✓ rows) + CLAUDE.md state.
5. Commit ([lambda]) + push.
