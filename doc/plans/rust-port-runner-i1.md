# Rust runner (I1) port plan — runMCMC orchestration over engine_move_chain

**Source:** comprehension workflow wf_deb5711f-ef4 (2026-10-11, 8 agents). The RNG core is already in the engine (bit-identical); the runner is a deterministic recording/reduction layer. Per-aspect specs in the workflow journal.

# Rust Runner Port Plan — bit-identical `runMCMC` orchestration over `engine_move_chain`

## 0. Framing (what this port is and is not)

The RNG-consuming core — `selectMove` draw → proposal draws → accept draw, every adaptation controller (indel σ, GTR/cmixture/mixdom K/S, trait/potts/MASCO/BDMM/SEIR σ, AND the §X4a/§X4b within-class move-weight reweighter `AdaptState`), the length-cap flip, and the per-iter `cur_ll`/`log_prior_full()` series — is **already inside `EngineState::step` / `engine_move_chain` and gated at 0.00e+0**. The runner shell adds **zero RNG draws and mutates no resident chain state**. Therefore every runner increment is a **deterministic recording/reduction function of a trajectory that is already bit-identical**. The only ways it can diverge: (a) non-associative f64 fold-order in ESS/diagnostics math (#106 class), (b) an iteration-index-boundary off-by-one (thinning phase, `iter<burnIn`, adapt-at-99), (c) a mis-ordered enumeration/counter, (d) resident-History snapshot-by-reference instead of clone.

Current substrate (confirmed in source):
- `MoveChainOut` already carries `trace`, `acceptance` (via `runner::summarize_acceptance`), `log_likelihoods[]`, `log_priors[]`, `final_move_weights`, `move_weight_adapt_count`, and every `final_*` resident state field, all sorted canonically.
- `runner.rs` = inc1 (`summarize_acceptance` + `builtin_move_name`). Everything else below is NEW.

---

## 1. Sub-increment ladder (smallest-first; each gated to EXACTLY 0.00e+0)

Each increment ships behind `engine_run_mcmc(config_json) -> RunResultJson` (see §2) and is gated against a real `runMCMC(h0, config)` on the **4/6/8-taxon × DNA/protein** matrix (`gappedDna`/`gappedProt`/`gappedProt8` from `engine-logsub-parity.test.ts` CASES), N>99, non-vacuous per `[[adversarial-review-gates-increments]]`.

### Inc R1 — bare-trace runner (acceptance + per-iter series) — mostly DONE, formalize the entry
- **Build:** wrap the existing `engine_move_chain` output in a `RunResult` serde struct that already projects `iterations`, `acceptanceCounts` (from `summarize_acceptance`), `logLikelihoods[]`, `logPriors[]`. Add `logHRs[]` with the **structural-reject omission** convention (see landmine L7): the engine's `log_hr` is a plain f64; add an explicit `Option<f64>`/sentinel at the `step()` return so a structural skip (no accept draw) is NOT pushed, while a −∞ zero-density reject IS pushed. This requires `step()` to distinguish "no proposal density" (skip) from "rejected". Reuse the existing `MoveTraceRecord`; add a `has_log_hr: bool` field.
- **Observable / gate:** `result.iterations` (int), `acceptanceCounts[mt].{accepted,proposed}` + lumped `termOperator` (int, `toEqual`), `logLikelihoods[]`/`logPriors[]` hex-f64 `expect(maxΔ).toBe(0)` (already proven by `assertSeriesParity`), `logHRs[]` hex-f64 with the omission convention (NEW).
- **Gate name:** `assertBareTraceParity` (extends existing `assertAcceptanceParity`/`assertSeriesParity`).

### Inc R2 — thinning + burn-in classification
- **Build:** a pure post-reduction over the already-emitted per-iter arrays. For `iter in 0..n` (absolute index, resume-aware via `start_iter`), `if (iter+1) % thinning == 0 { if iter < burn_in { burn_in_records += 1 } else { logLikelihoodThinned.push(logLikelihoods[iter]); logPriorThinned.push(logPriors[iter]) } }`. **Select the cached per-iter value — never recompute** (store-don't-recompute, L1). No new float op ⇒ bit-identity follows by construction from R1; the entire risk is index arithmetic.
- **Observable / gate:** `logLikelihoodThinned[]`/`logPriorThinned[]` hex-f64 `toBe(0)`; `burnInRecords` int. **Non-vacuity:** choose `thinning>1` and `burnIn>0` so subsampling and discard actually happen and differ from the `thinning=1/burnIn=0` baseline.
- **Caveat threaded here:** `burnIn>0` makes the adapt boundary `(iter+1)%100==0 && iter<burnIn+100` fire at *different* iters — the engine HARDCODES `BURN_IN=0` (engine.rs:17701). So R2's burnIn>0 gate MUST thread `burn_in` into `step()`'s adapt gate, or restrict R2's burnIn>0 case to **non-adapting configs** and defer burnIn>0×adaptation by name (see §5). Ship R2 with burnIn>0 only for non-adapting move sets; add burnIn threading as a dedicated sub-step before any adapting burnIn>0 gate.

### Inc R3 — sampled-history accumulator (the first in-loop snapshot)
- **Build:** this is the first increment that CANNOT reduce post-hoc — the engine mutates ONE resident `s.history` in place, so at each thinned post-burn-in boundary the loop must **deep-clone** the resident History (pairwise + seqs + edges + branch lengths + Mode-2 node_times/clock_rates) into `sampled_histories[]`, and (if `recordExtras`) snapshot the sampled owned slots into `sampled_extras[]`. Move the thinning check INTO the `engine_move_chain` loop (supersede the scalar-only loop). `recordSampled` DEFAULT is TRUE (`recordSampledHistories ?? !skipSampledHistoriesStorage`) — snapshot by default.
- **Observable / gate:** each retained History's MSA (per-branch pairwise), topology edges, branch lengths, seqLen, and Mode-2 state — byte-identical at the thinned indices. Reuse the existing `final_pairwise`/`final_seqs`/`final_edges` canonical-sort serialization, now applied per-record. `sampledExtras[]` = the sampled-slot snapshots (the final-state slot gates extended to the record set).
- **Gate name:** `assertSampledHistoryParity` (reuse the §X4a final-MSA path per record).
- **Landmine:** clone, never reference (L3). Snapshot order = thinned-post-burn-in order.

### Inc R4 — observability + aux counters (acceptanceRates map, perIter, lengthCapRejections, moveObs)
- **Build:** `lengthCapRejections` requires **splitting the engine's conflated accept bool**: the engine folds `respects_length_cap` into the accept decision (engine.rs:4285, 18568). The runner needs the raw `accept_draw < log_accept` decision AND the cap flag separately; count a `lengthCapRejection` only where raw-accept TRUE but cap FALSE. Expose both from `step()` (`raw_accepted: bool`, `cap_ok: bool`). `moveObs.sumEsjd += dT*dT` (every move, `dT=(currentLL+currentPrior)-_targetBefore`), `sumRfJump`/`topoChanges` (accepted topology moves — reuse the §X4b `robinson_foulds`). `perIterMoveType`/`perIterAccepted` (recordPerIter). `acceptanceRates` Map projection. `termOpAcceptanceCounts` keyed `${termName}.${op.name}` (needs the term-op u8→name map — the lumped `termOperator` is already there).
- **Observable / gate:** `lengthCapRejections` int; `moveObs.sumEsjd` hex-f64 (gateable only if the engine accumulates the SAME `dT` in the same `+=` order — it already computes `adapt_t_before`); `perIterMoveType`/`perIterAccepted`; `termOpAcceptanceCounts` map.
- **EXCLUDE from gate:** `wallByMove`/`wallClockByMoveType` (Date.now, host-dependent) — emit zeroed, as TS trace projection already does.

### Inc R5 — ESS / auto-burn-in / R-hat scalar stack (the #106 canary, pure functions)
- **Build:** port the scalar diagnostics stack `autocorrelation`, `effectiveSampleSize` (Geyer initial-positive-sequence), `lugsailBatchMeansVariance`, `pooledWithinVariance`, `vatsKnudsonRHat`, `lugsailESS`, `geweke`, `autoBurnIn` into `trace_diag.rs` (alongside the already-ported `distance_trace_ess`/`windowed_structure_ess`/`aln_dist`/`topo_dist`/`distinct_count`). Then the History-trace wrappers `alignmentTraceESS`/`topologyTraceESS` at **maxLag=200** (the stop cadence) over the thinned HistSig stream, `mixedTraceESS`, `distinctAlignmentCount`/`distinctTopologyCount`, and the `traceStopESS` orchestrator (compute-only, no stop yet). The classical multi-chain `rHat` is NOT needed.
- **Observable / gate:** feed a FIXED hex-serialized f64 trace (captured from a real TS `result.logLikelihoodThinned`) into each scalar fn and assert bit-identical scalars — this is the right granularity to catch association traps BEFORE they manifest as a stop drift. Then feed the captured thinned `sampledHistories` and assert `alignmentTraceESS`/`topologyTraceESS`/`mixedTraceESS` at maxLag=200. Expose a wasm entry returning the full `TraceStopESS` struct `{essLL, essAlignment, essTopology, essTarget, rHatLL, burnIn, postBurnIn}` per check.
- **Gate name:** `assertEssParity` (pure-function diff, no chain replay).

### Inc R6 — adaptive move-weights SURFACING + classWeights≠1 (the LIVE CLI-default path)
- **Build:** the §X4 `AdaptState` reweighter is ALREADY in-engine (`final_move_weights`/`move_weight_adapt_count` emitted). TWO gaps make it CLI-default-faithful: (1) **classWeights≠1** — the CLI default is `classWeightTopology=3` (run-analysis.ts:64); the engine seeds `raw` with EFFECTIVE weights and would compute `floorE + reserveE·share` where TS computes `(floor + reserve·share)·C_class`. These agree in exact arithmetic (reweight is positively-homogeneous degree-1) but are DIFFERENT f64 op sequences ⇒ ULP ⇒ eventual selection desync. FIX: track raw `m_i` + per-move `C_class` at the wasm boundary (new args or in `adapt_json`), reweight RAW to the RAW class total, THEN multiply by `C` in TS's exact order, report `final_move_weights` as RAW. (2) extend `adapt_move_class` + `parse_adapt`'s weight list + `set_move_weight` to the FULL `mwInitial` declaration order (beyond the hardcoded 9 Mode-1 builtins) for any active move set.
- **Observable / gate:** per-BOUNDARY epoch `mwCur` (RAW `m_i`) vs `result.finalMoveWeights`, `mwAdaptCount` vs `result.moveWeightAdaptCount`, PLUS the full per-iter trace (a 1-ULP weight error eventually flips a selection threshold — the finest canary) and final MSA. **The gate MUST set `classWeights={topology:3}`** (currently untested — the §X4a/b gates use C_class=1). Add a per-boundary `mwCur` snapshot trace field for the finer "weights per epoch" localisation of the first diverging epoch.
- **Gate name:** `assertAdaptWeightsParity` (extend §X4a/§X4b).

### Inc R7 — `--target-ess` auto-stop (the one readout that changes control flow)
- **Build:** wire the `traceStopESS` stop decision into the loop: after the thinned record is stored, `if targetESS set and n>=minN and n%cadence==0`, compute `traceStopESS(logLikelihoodThinned, sampledHistories, essMetric, {maxLag:200})`, and `if essTarget>=targetESS { stoppedReason='targetESS'; break }`. The break fires AFTER the move+series-push+thinned-store, BEFORE callbacks — no extra draw at the stopping iter. Port the INLINED topology frozen-guard (`distinctTopologyCount<=1 ? NaN`), NOT via `topologyTraceESSGuarded`.
- **Observable / gate:** the STOP ITERATION (`result.iterations` exact), `result.stoppedReason` ('targetESS' vs 'iterations'), and that the trajectory up to the stop is bit-identical (inherited from §A0). **Non-vacuity:** N/thinning/targetESS chosen so the stop fires before N.
- **Gate name:** `assertTargetEssStop`.

### Inc R8 — trace projection + final assembly + MCMCResult shape completion
- **Build:** the `MCMCTrace` projection: `trace.logLikelihood = logLikelihoodThinned` (THINNED, not per-iter), `sampledHistories`, `totalSeqLength=map(seqLenSum)`, `maxSeqLength=map(seqLenMax)`, `wallClockMs=map(()=>0)` (all zeros), `errorCounts`=all-0 map (strictMoves is a NO-OP — never count, always propagate), `treeDistance/alignmentDistance=[]` (empty on default path). `finalHistory`/`finalExtra` (have), `finalRngState` (NEW — see §5 I3), `finalMoveState` (NEW — per-op serializeState). Config validation throws: `thinning>=1`, `burnIn>=0`, `totalWeight>0` incl. NaN-catch, `betaPower∈[0,1]`.
- **Observable / gate:** full `MCMCResult` field-by-field; `errorCounts` all-zero; trace projection fields.

---

## 2. Gating harness design

**WASM entry:** add `engine_run_mcmc(config_json: &str) -> String` — a **config-STRUCT-driven** serde entry (NOT extending `engine_move_chain`'s 60+ positional args; the `sampler-protocol.ts` public API wants a config payload). It constructs an `EngineState` (reusing `EngineState::new`), runs the full runner loop in Rust, returns JSON matching TS `MCMCResult`. It **subsumes** `engine_move_chain`'s loop: per-iter series (done) + the in-loop thinning/burn-in classification + sampled-history snapshots + targetESS check + acceptance/moveObs/lengthCapRejections/perIter + the trace projection + final RNG/move-state.

**Anchor:** the existing `engine_move_chain` trace (per-move `{move_type, log_hr, accepted}`) is the trajectory anchor — it is already gated bit-identical, so `engine_run_mcmc` must reproduce the SAME trace internally (assert `engine_run_mcmc`'s internal trace == `engine_move_chain`'s trace for the same seed/config as a self-consistency check).

**MCMCResult JSON fields to compare (field-by-field, EXACTLY 0.00e+0):**
| Field | Type | Compare | Increment |
|---|---|---|---|
| `iterations`, `burnInRecords`, `lengthCapRejections` | int | `toEqual` | R1/R2/R4 |
| `acceptanceCounts[mt].{accepted,proposed}`, `termOperator`, `termOpAcceptanceCounts` | int map | `toEqual` | R1/R4 |
| `logLikelihoods[]`, `logPriors[]` | hex-f64 | `maxΔ===0` | R1 (have) |
| `logHRs[]` | hex-f64 | `maxΔ===0` + omission | R1 |
| `logLikelihoodThinned[]`, `logPriorThinned[]` | hex-f64 | `maxΔ===0` | R2 |
| `sampledHistories[]` (per-record MSA/topology/BL/Mode-2) | bytes | byte-identical | R3 |
| `sampledExtras[]` (sampled slots) | bytes | byte-identical | R3 |
| `moveObs.sumEsjd` | hex-f64 | `===0` | R4 |
| ESS struct `{essLL,essAlignment,essTopology,essTarget,rHatLL,burnIn,postBurnIn}` | hex-f64 | `===0` | R5 |
| `finalMoveWeights` (RAW), `moveWeightAdaptCount` | hex-f64/int | `===0` | R6 (have, +classWeights) |
| `stoppedReason`, stop-`iterations` | enum/int | `toEqual` | R7 |
| `finalRngState` (hex), `finalMoveState` (per-op blob) | bytes | byte-identical | R8/I3 |
| **EXCLUDE:** `wallClockByMoveType`, `wallClockMs`, `tierUsage` | — | non-deterministic (Date.now) | — |

**Harness:** extend `engine-logsub-parity.test.ts`'s runner section. For each increment, call `engine_run_mcmc` with the SAME `(history, q/pi, indel, move-weights, seed, N, thinning, burnIn, targetESS, adapt, classWeights)` as a `runMCMC(h0, config)`, then assert each field. **PIN every required `MCMCConfig` field** — `bandWidth: Infinity`, `subtreeExpansionProb`, and the full required set (the `[[engine-parity-required-config-fields]]` landmine — omitting these fakes an engine bug). Run every gate over 4/6/8 × DNA/protein, N>99, with a `thinning>1` case, a `burnIn>0` case, a `targetESS` case, and a `classWeightTopology=3` case — confirming each DIFFERS from its baseline.

---

## 3. Already-in-engine vs NEW

**ALREADY in engine (do NOT re-port, gated 0.00e+0):**
- The entire RNG-consuming move loop: `selectMove` draw order (the fixed cumulative fold `wAS..wTVS` then term-ops), every move's proposal + accept draws, the fork-seed child RNG, canonical candidate enumeration — §A0..§A5/§X1-X5/§29.
- Per-iter `log_likelihoods` (carried `cur_ll`) + `log_priors` (`log_prior_full()`, CLI-order flat fold engine_prior→owner→mixdom→trait→bl→mode2) — `MoveChainOut`, §P3 inc2.
- Acceptance aggregation — `runner::summarize_acceptance` + `builtin_move_name`, §P3 inc1.
- All hundred-boundary op-adaptation (indel σ, GTR/cmixture/mixdom K/S, trait/potts/MASCO/BDMM/SEIR σ) with burnIn=0 single-finalise-at-iter-99.
- The §X4a (esjd) + §X4b (mixed: RF²/`robinson_foulds` + `windowed_structure_ess` + `mixed_adapt_scores` + hist-sig ring) `AdaptState` reweighter → `final_move_weights` + `move_weight_adapt_count`.
- Length-cap folded into each move's accept bool.
- Final resident state for every family (sorted canonically).
- `trace_diag.rs`: `distance_trace_ess` (Geyer), `aln_dist`/`topo_dist`/`distinct_count`, `windowed_structure_ess`, `mixed_adapt_scores`.

**NEW (the runner port):**
1. Thinning + burn-in classification → `logLikelihoodThinned`/`logPriorThinned`/`burnInRecords` (R2).
2. In-loop sampled-History CLONE snapshots + `sampledExtras` (R3).
3. `lengthCapRejections` as a separate counter (split the conflated accept bool) (R4).
4. `moveObs` (sumEsjd always, sumRfJump/topoChanges), `perIterMoveType`/`perIterAccepted`, `termOpAcceptanceCounts` keyed (R4).
5. The scalar ESS stack: `autocorrelation`/`effectiveSampleSize`/`lugsailBatchMeansVariance`/`pooledWithinVariance`/`vatsKnudsonRHat`/`lugsailESS`/`geweke`/`autoBurnIn` + the maxLag=200 History-trace wrappers + `traceStopESS` orchestrator (R5).
6. classWeights≠1 raw/effective split + general active-move set for adaptation (R6).
7. `--target-ess` stop decision + `stoppedReason` (R7).
8. `logHRs` structural-reject omission (explicit Option in `step()`) (R1).
9. `MCMCTrace` projection + config validation + `finalRngState`/`finalMoveState` serialization (R8).
10. The `engine_run_mcmc` config-struct wasm entry (R1, grows per increment).

---

## 4. Consolidated LANDMINE list + mitigations (#106 + index + RNG + enumeration)

**#106 float-association / fold-order** (reproduce the EXACT JS iteration order, not a "mathematically equivalent" one):
- **L1 store-don't-recompute:** thinned LL/prior = the CACHED `cur_ll`/`log_prior_full()`, NEVER a fresh eval (would reorder a sum). *Mitigation:* select the already-gated per-iter value.
- **L2 ESS stack folds:** `autocorrelation` (sequential `reduce` mean/variance + forward lag sum, no Kahan); `lugsailBatchMeansVariance` (nested `grand`, batch means `+=`, `b1=max(1,floor(sqrt(n)))`, `b2=max(1,floor(b1/3))`, `lug=2*t1-t2` with `>0?:t1` fallback); `vatsKnudsonRHat` (`sqrt(max((n-1)/n + tauL/(n*s2),0))` exact op order); `lugsailESS` (`((m*n)*s2)/tauL` left-to-right); `effectiveSampleSize` (Geyer `k+=2` pair-sum, `pair<=0` break — truncation index is fold-sensitive). *Mitigation:* unit-gate each fn against a fixed hex trace BEFORE the stop gate; `f64::sqrt`==`Math.sqrt` (IEEE correctly-rounded, SAFE, not a DetMath seam) but the `floor` branches must match.
- **L3 autoBurnIn scan:** `for f=0; f<=0.5+1e-9; f+=0.05` — 0.05 is not representable; the accumulated set {0,0.05,0.1,0.15000000000000002,…} and whether f≈0.5 is included depend on EXACT accumulation. *Mitigation:* loop `f += 0.05` (NOT `f = i*0.05`) with the same `<= 0.5 + 1e-9`; `cut=floor(n*f)`; first-stationary-wins else `floor(n*0.1)`.
- **L4 distanceTraceESS:** `maxLag=max(2,min(maxLag,floor(N/2)))`, strided `stride=max(1,floor((N-t)/cap))` (cap=1000), numerator ascending-i ONE final divide, d̄_∞ ascending-t tail `floor(maxLag*0.5)`, Geyer `ρ(t)=1−dt/dInf` with `k+=2`+`≤0 break`, clamp `N/(1+2·sumRho)`. *Mitigation:* already correctly flagged in `trace_diag.rs` — reuse at maxLag=200.
- **L5 adapt reweight:** `factor=Util.exp(gain·Util.log(max(ratio,1e-12)))` — `Util.exp`/`Util.log` must bind the wasm libm (DetMath `.dexp()`/`.dln()`), NOT bare `f64::exp`/`ln` (`[[rust-detm-libm-seam]]`). All `members`/`totalEsjd`/`meanSum`/`adjSum` sums in FIXED order.
- **L6 classWeights≠1 ULP:** reweight RAW `m_i` to RAW class total, THEN `·C_class` in TS order — NOT seed `raw` with effective weights (R6).
- **L10 alignmentDistance / counters:** `totalPairs`/`diffPairs` across the nested i<j leaf-pair loop ascending, ONE final divide; `totalSeqLength` folds `h.seqLen.values()` in Map order.

**Iteration-index-dependent branches:**
- **L-idx burn-in/thinning:** `(iter+1)%thinning===0` and `iter<burnIn` against the ABSOLUTE 0-based `iter` (resume-aware via `start_iter`; modulo phase is GLOBAL, not per-epoch). burnIn in ITERATIONS; `burnInRecords` counts thinned records with `iter<burnIn`. *Mitigation:* carry absolute iter = `start_iter + local`; NEVER `iter%thinning`, NEVER thinned-record-count<burnIn.
- **L-adapt99:** adapt fires at `(iter+1)%100==0 && iter<burnIn+100`; the single `isFirstPostBurnIn` finalise at iter 99 even at burnIn=0 (`[[rust-port-adaptation-fires-at-iter99]]`). The engine HARDCODES `BURN_IN=0` — any burnIn>0 run MUST thread `burn_in` into `step()`'s adapt gate or weights desync for the rest of the chain (the single most likely resume/burnIn drift). *Mitigation:* gate burnIn>0 only after threading; defer burnIn>0×adaptation by name.
- **L-mwreset:** #71 retune at `(iter+1)%mwAdaptInterval==0`, `gain=gain0/(1+0.1·count)`, esjd window RESET per interval while mixed esjd/rf2/prop stay CUMULATIVE. Dead window (`totalEsjd==0` or `meanOfMeans==0`) ⇒ reweight returns false ⇒ no `count++`, no change (keeps adaptCount in lockstep).

**RNG placement:**
- **L-rng:** the runner shell draws ZERO RNG; retuned weights/σ take effect NEXT iter (stream unchanged, only the u→move threshold shifts). The targetESS break fires AFTER the move commits, BEFORE callbacks — no extra draw at the stop. *Mitigation:* never insert a draw in recording/adapt/stop paths; fire the break at the EXACT crossing iter.
- **L7 logHRs omission:** TS pushes only when `outcome.logHR!==undefined` (structural reject = no draw, not pushed; −∞ zero-density reject IS pushed). *Mitigation:* explicit `Option<f64>`/`has_log_hr` at `step()`.

**Non-canonical accumulation / enumeration:**
- **L-enum:** acceptanceCounts key SET + order = `BUILTIN_MOVE_TYPES`; the move-code→name map must stay complete (an unmapped builtin silently lumps into `termOperator`); `distinctTopologyCount`/`distinctAlignmentCount` dedupe by `Array.from(set).sort().join(';')` — ASCII keys ⇒ Rust byte-lex sort matches TS UTF-16 for EQUALITY (count only); final-state read-outs sort by node/(lo,hi) (already done). Any Map/Set feeding a SUM must be canonicalized (`[[canonical-enumeration-ledger-reproducibility]]`).

**Other:**
- **L-clone:** `sampledHistories`/`sampledExtras` push REFERENCES in TS (safe — moves return fresh objects); the Rust engine mutates ONE resident History ⇒ MUST deep-clone per retained record (correctness, not just perf).
- **L-wall:** Date.now wall-clock NEVER feeds the chain and stays out of any gate/ledger output; `wallClockMs=zeros` by construction.
- **L-strict:** `strictMoves` is a NO-OP — a kernel exception is ALWAYS propagated (annotated iter+move), NoTracebackPath is a clean in-kernel structural reject, `errorCounts` ALWAYS zeroed. Do NOT port the stale sync-API count-don't-throw.
- **L-cap:** `lengthCapRejections` requires splitting the engine's conflated `accept_draw<log_accept && respects_length_cap` into raw-accept + cap decisions (count only where cap flipped a raw-accept).
- **L-beta:** `betaPower=0` ⇒ newLL/currentLL both 0 (likelihood drops out); the β wrapper gates the await. `betaPower≠1` scales recorded `logLikelihood` by β.

---

## 5. DEFER-BY-NAME (so the first gate is achievable)

None of these change the select/propose/accept trajectory:
1. **Replica MC³ / multifamily [I2]** — `replica-mcmc.ts`/`multifamily-mcmc.ts` are orchestration shells over per-rung/family `runMCMC` with index-derived fresh seeds (`seed+c*1_000_003+totalIterDone*31`; `seed+(round*N+f+1)*STRIDE`; swapRng `seed+0x99999`; gRng `(seed^0x9e3779b9)>>>0`). Separate driver; §P3 inc12-15/17. The cold-rung `traceStopESS` reuses R5/R7.
2. **Checkpoint / resume [I3]** — the `MCMCSnapshot` writer (cigartree History + node-pairs NOT the internal `BranchKey` packing, `extra` slot-codecs with sorted slot-name/map-key, `rngState` hex, per-op `serializeState`, `manifestHash`), `resumeMCMC`, the `resumeRngState`/`resumeMoveState`/`resumeExtra`/`resumeIter` trio, `CheckpointStore` seam. Requires NEW: a `MersenneTwister` MTState accessor + hex codec (mt/mti are private — rng.rs:21-23), `resume_iter` seeding `self.iter` (engine hardcodes iter:0), full History→node-pair serialization, per-op serialize/restoreState. §P3 inc6-7. `finalRngState`/`finalMoveState` as the resume PAYLOAD ship in R8; the fs/store write + resume threading defer.
3. **`--target-ess`/`--auto` non-determinism** — R7 ships the single-chain ESS stop; the bare-`--auto` MULTICHAIN ASDSF stop (`multichain-mcmc.ts`, split-frequency, K≥2) is a DIFFERENT subsystem (§P3 inc17). Checkpoint/resume under the stop is REFUSED in TS (non-deterministic length) — keep the refusal.
4. **burnIn>0 adaptation** — multiple hundred-boundary σ adaptations; engine hardcodes `BURN_IN=0`. Thread `burn_in` into `step()` before gating burnIn>0×adapting configs.
5. **Diagnostics / observability readouts** — `onDiagnostic` live display, `convergenceReport`/`perParameterESS`/multi-chain `rHat`, `--auto-burn-in` output trimming, NN trajectory logging, `moveObs` as a trace field (compute in R4, expose later), `classEss`/`computeClassEss` (web-worker), consensus (`decodeMEA`), the OutputType→renderer trace-report plumbing.
6. **Callbacks** — `onProposal`/`onSample`/`onSampleState`/`onThinnedSample`/`onProgress`/`onIterStart`/`onDiagnostic` + `cooperativeYield`/`shouldStop` cancellation (host streaming, no bit-impact). `stoppedReason='cancelled'` defers with them.
7. **Still-unported builtins** — alignBranchFull/alignNodeFull/tkfdpTopology/batchReattach have weight 0 in gated configs (exact no-op adds); Mode-2 dated-move weight adaptation.
8. **`treeDistance`/`alignmentDistance`** trace arrays — populated only with `config.referenceHistory`; empty on the default path (gate them empty).

**Minimal first increment (R1+R2):** fixed `numIterations`, `thinning` gate + burnIn=0 + `logLikelihoodThinned`/`logPriorThinned` + acceptanceCounts (have) + per-iter logL/logPrior (have) + `logHRs` omission — a pure post-reduction over data the engine already produces, no in-loop snapshot, no serialization.

---

## 6. Composition with I5 (I/O) + I6 (native binary) → "a native `evolmoves` runs a chain bit-identically to the TS CLI"

The runner port is the central spine between I5 and I6:
- **I5 (native I/O — `[[rust-port-io-layer]]`):** supplies the INPUT side — native Newick/Stockholm/FASTA → `HistoryData` assembly (decimal-year dates, `#=GS` annotations already bit-identical) and the OUTPUT side — the `MCMCResult` → Stockholm/trace/BEAST-log writers. The runner's `MCMCResult` JSON is exactly what I5's writers consume. I5 has no native consumer yet; the native runner IS that consumer. Sequence: finish I5's FASTA/Stockholm→History assembly, then feed it into `engine_run_mcmc`.
- **I6 (native binary):** a thin `clap` CLI that (a) parses the same options-spec flags, (b) builds the `MCMCConfig`/`HistoryData` via I5, (c) calls `engine_run_mcmc` (the R1-R8 runner), (d) writes via I5. The manifestHash fingerprint (I3) proves run-identity across TS-CLI and native-CLI.
- **The end-to-end bit-identity claim** = the composition gate: a native `evolmoves mcmc --seed S --iterations N --thinning T -o out.sto` produces a `-o` Stockholm BYTE-IDENTICAL to the TS CLI's — which decomposes into (I5 input parity) ∘ (runner `sampledHistories`/`finalHistory` parity, R3/R8) ∘ (I5 output parity). Each already gates to 0.00e+0 independently; the composition gate is the `cli-checkpoint-resume.test.ts`-style straight-run byte-compare, now TS-CLI vs native-CLI. Checkpoint/resume (I3) extends it to the N==N/2+N/2 split-run contract once the MTState codec + `resume_iter` seeding ship.

The runner port is sequenced BEFORE I6's wiring and AFTER I5's History-assembly half; R1-R4 can proceed in parallel with I5 since they gate against in-memory `runMCMC`, not file I/O.