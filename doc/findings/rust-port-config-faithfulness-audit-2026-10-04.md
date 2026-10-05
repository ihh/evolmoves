# Rust-port Audit 4 — config-default faithfulness (`config.X ?? default` surface)

**Date:** 2026-10-04. **Method:** a 14-agent adversarial workflow (`config-default-faithfulness-audit`):
4 parallel map slices (config-behavior / engine-surface / gate-coverage / CLI-default) → synthesis →
9 parallel adversarial verifiers. Motivated by the #91 finding, whose root cause was a move dispatch
reading `config.minimalRealignEnvelope ?? true` so an OMITTED gate field selected a non-CLI-default path
the engine never implemented. This audit swept the WHOLE behavior-gating `config.X ?? default` surface for
the same class.

## Headline: 0 CLI-default divergences

**The Rust engine (`engine_move_chain`/`EngineState`) is bit-identical to TS `runMCMC` for every config the
default `evolmoves mcmc` run produces.** All 9 REAL findings require an explicit NON-default CLI flag or a
programmatic (non-CLI) config; none is reachable at the CLI default. This is the strongest possible
confirmation of Phase-1 CLI-default fidelity across the config dimension (complementing the 516/516
engine-logsub-parity suite).

## The findings = the Phase-1 ↔ P3 scope boundary

The engine is **Mode-1 + Mode-2 single-chain, T=1, full-envelope**. It has NO parameter for these behaviors,
so it HARDCODES one value each. At the CLI default every one of these resolves to the engine's hardcoded
behavior (hence 0 cli-default divergences); a non-default config selects the other behavior, which the engine
cannot represent. These are the **faithful-port obligations the #82 native runner must discharge** — each
must be either PORTED into the engine or REFUSED (loud error) at the TS→engine config-translation boundary.
Never silently routed (the dont-silently-reduce-scope / faithful-port discipline).

### Fixed in this pass
- **`reattachAttachBeta` dated default drift (latent TS bug, now fixed).** `core-moves.ts:299` (timeValidSlideMtm)
  and `:313` (timeValidSlide) resolved the DATED likelihood-attach β via `config.reattachAttachBeta ?? 1`,
  while `mcmc-runner.ts:4127` (Mode-1) uses `?? 0.1` with an explicit comment that the `?? 1` "was an API≠CLI
  drift — audit M2, 2026-07-13". The M2 fix missed the two dated sites. Fixed both `?? 1` → `?? 0.1`.
  Byte-neutral at the CLI default and for every gate (beta is always set explicitly; options-spec default
  0.1, manifestRole binding) — it only changes the DATED default when a programmatic caller sets
  `reattachAttach:'likelihood'` and OMITS the beta. (Verdict was REAL-gate-only; the engine takes an explicit
  `attach_beta` scalar and is faithful to whatever it is handed, so this is purely a TS-consistency fix.)

### Deferred-by-name (refuse-or-port at #82)
| field / behavior | CLI reachability | engine hardcodes | obligation |
|---|---|---|---|
| **`--band-width <finite>`** (`bandWidth`) | real CLI flag, default Infinity | full envelope | port banded-envelope realign, or refuse finite band. (Discouraged usage — "no band for hard alignments".) |
| **`--minimal-realign-envelope`** (`minimalRealignEnvelope`) | real CLI flag, default false; **reaches the DEFAULT reattachMtm** (`core-moves.ts:259 ?? false`, realign default true, pin-guard `mcmc-runner.ts:3033` fires) | full envelope / no pins | port the F2.10 Part-2 pin machinery (`crossTopologyPersistentPinColumns` + symmetric fwd/rev envelope), or refuse. Was "Remaining P2"; the audit sharpens it to **CLI-flag-reachable on the default mover**. |
| **`--local-envelope`** (`proposeEnvCoords`/`logEnvCoordsProposalProb`) | real CLI flag, default off; hits alignSubtree (default weight 5) | no env-coord path | port the uniform-admissible env-coord proposal (anchor draw + windowed realign + the `log q(env)` HR term), or refuse. |
| **`--adapt-weights`** (`adaptMoveWeights` + interval/gain/objective) | real CLI flag, default off | fixed construction-time weights | port ESJD/RF² reweight at the iter boundary (same gain/clamp/renorm), or refuse. (checkpoint/resume already refuses it.) |
| **`--weight-{slice-branch,slide-node,slide-node-align,spra} >0`** (unported moves) | real CLI flags, default 0 | moves don't exist (selectMove `total` omits them) | port sliceBranch (Gibbs log-slice), slideNode, slideNodeAlign, pruneGraftAlign (realigning K=1 SPRA), or refuse a positive weight on any. **selectMove `total` desyncs from iter 0 if any is >0.** |
| **`reattachRealign:false`** | NO CLI flag; programmatic MCMCConfig only | reattachMtm always realigns (`engine.rs:13154` "realign (always here)") | port the non-realigning arm (dispatch to `prune_graft_forward`, no w_z weight), or refuse. |
| **`betaPower < 1`** | NOT `evolmoves mcmc`; only `evolmoves marginal-likelihood` (stepping-stone, Xie 2011) | T=1 (no β) | scale ONLY the LL delta (not the prior) by β in the accept, or refuse non-1 β (engine is spec'd T=1). |
| **`minimalEnvFlankErode > 0`** | NO CLI flag; programmatic only; requires minimalRealignEnvelope:true | no pin/erode machinery | companion of minimalRealignEnvelope — port together or refuse together. |

## Why this is not urgent (but must be tracked)
Today the ONLY consumer of `engine_move_chain` is the parity test suite, which hand-writes each config. There
is no production path that translates a CLI/`runMCMC` config into the engine — that is the #82 native runner
(P3, not built). So none of these is a live production divergence; they are **obligations on #82**. The
lesson from #91 applies to the gates too: a parity gate that exercises reattachMtm/nniAlign/alignSubtree MUST
pin `minimalRealignEnvelope:false`, `bandWidth:Infinity`, and not set `localEnvelope`/`adaptMoveWeights`/the
unported-move weights, else it tests a path the engine can't match (the engine-parity-required-config-fields
discipline).

## Deliverables
- `reattachAttachBeta` dated drift fixed (`core-moves.ts`).
- This inventory recorded on task #82 (native runner) as its refuse-or-port checklist and on #28 (the
  config-gate / throw-vs-reject tail) as the refusal-guard worklist.
- Full agent transcripts: `subagents/workflows/wf_33ac2e0e-d35/journal.jsonl`.
