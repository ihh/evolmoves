# reattachMtm/pruneGraft/nni logHR divergence under an invariant class (+I) — RESOLVED: TWO TS reference bugs, the engine was correct (2026-09-26)

**Status:** RESOLVED. The divergence was NOT an engine bug. It was **two pre-existing bugs in the
TypeScript reference** (`ts/mcmc-runner.ts`), both of the SAME class: a single-class substitution
**fast-path** silently ran under a `+I`/`+Γ` **rate mixture** (which is folded into a BLOCKY
`params.sub` by `tkf92ParamsFromState`, NOT registered as a `factorOverride`), and mis-scored the
**invariant/identity block**. The Rust engine's full `column_log_prob_probspace` peel was correct
throughout (it matches the exact score to ~1e-14). Fix: make TS fall back to the exact/full
computation under a mixture; the engine is unchanged. All 7 align+topology moves are now
bit-identical to `runMCMC` under +Γ AND +I+Γ on the 4/6/8-taxon × DNA/protein matrix.

## The two TS bugs

### Bug 1 — the reattach WEIGHT `logLHPrime` peeled/up-down fast-path (DB-affecting)

`reattachMTMProposal` (used by reattachMtm, pruneGraft, nni, nniAlign) computes the MTM candidate
weight likelihood `logLHPrime` via three incremental-CLV fast-paths — `usePeel` / `usePeelBatch`
(the `contentKeyedWholeTreePeel` up-down sweep) and `useFastLogSub` (`makeCarriedCLVScorer.
scoreExternalHPrime`). These are the substitution optimisation for the weight and are valid ONLY
for a single dense reversible class ("PLAIN-Q"). `useFastLogSub` guards on
`factorOverrides.size === 0`, but a +I/+Γ mixture is NOT a factorOverride here — it is a blocky
`params.sub` — so the guard did not catch it, and the up-down peel mis-scored the invariant class.

- **Symptom:** `logLHPrime` (peeled) ≠ full `computeLogSub` by up to ~4 nats under +I on histories
  large enough to cross the `kStar(b)` fast-path threshold.
- **Impact:** DB-affecting — a wrong weight is a wrong accept ratio (masked in the repro chain
  because the specific moves rejected on both sides, but a general run could flip an accept).
- **Fix:** `const subIsSingleClass = params.sub.getConnectedComponents().length === 1;` now gates
  `usePeel`/`usePeelBatch`/`useFastLogSub`. Under any mixture the weight falls back to the exact
  full `computeLogSub` — bit-identical for single-class/+Γ (where fast == full), correct for +I.

### Bug 2 — the D3 likelihood-attach SELECTION scorer's up-down peel (proposal-only)

The likelihood-weighted attach (`likelihoodWeightedAttachmentProposal`, the CLI-default
`reattachAttach:'likelihood'`) scores each candidate edge with `makeCarriedCLVScorer.scoreEdge`
(an amortised inside+outside CLV sweep over the CONTRACTED tree). On a **degenerate** host — a
degree-2 pass-through node, or a zero-length sequence — the sweep mis-combines a mixture's
invariant/identity block, so `scoreEdge` diverges from the exact per-edge `scoreCarriedEdgeSub`.

- **Localisation (the decisive 3-way, protein-8, +I+Γ, a degree-2-node history):**
  `TS-exact = −135.21593733615242`, **`engine = −135.2159373361524` (Δ 2.8e-14 — CORRECT)**,
  `TS-peel = −139.522` (Δ **4.306** — WRONG). Under +Γ alone (no invariant class) the same
  degree-2 history gives `peel − exact = 0.000e+0` (bit-identical) — so it is the INVARIANT class
  that breaks the peel, not the degree-2 topology per se.
- **Impact:** proposal-only (DB-safe by the MH/Extension-I firewall — it mis-ranks attachment edges
  and reports a wrong attach `q`, but the accept uses the correct weight), yet it breaks
  bit-identity of the likelihood-attach `logHR` (~0.3 nat on protein-8 +I+Γ).
- **Fix:** `scoreAll` (and the BMTR batch `scoreG`) fall back to the exact `scoreCarriedEdgeSub`
  when `params.sub` is multi-class AND the scored history is degenerate
  (`historyIsAttachDegenerate` = any degree-2 node or zero-length sequence). Single-class / +Γ /
  non-degenerate keep the amortised fast path (peel == exact there ⇒ bit-identical, no perf cost on
  the common run). The perf fall-back only fires on rare degenerate mixture histories.

## Why the earlier localisation missed it

The scaffolding `engine_prune_graft_align_forward_mix` / `engine_carried_clv_score_edge_mix` gates
proved the engine byte-identical to TS on the STARTING fixtures (non-degenerate) and to the full
`computeLogSub` breakdown — so every COMPONENT looked correct. But `runMCMC`'s reattach path uses
the peeled/up-down FAST-PATHS (weight + attach scorer), and the divergence only appears on the
DEGENERATE histories the evolving chain produces (empty-seq / degree-2 nodes), which the pristine
fixtures never have. The original hypothesis (an `isValidHistory` rejection cloaking a bug) was a
red herring — empty nodes do not invalidate a history — but the instinct that the rejection cloaked
a bug was correct: two fast-paths were silently wrong under +I.

## Regression gate

`ts/__tests__/engine-logsub-parity.test.ts` — the "P2 (mixture × align/topology)" gate now loops
over `{+Γ, +I+Γ}`: all 7 align+topology moves (alignBranch, alignNode, alignSubtree, reattachMtm,
pruneGraft, nni, nniAlign) × 3 fixtures × 2 mixtures = 54 tests, uniform AND likelihood attach,
0 selection/accept mismatches, final MSA bit-identical, maxHRΔ ≤ 5.7e-14. The +I+Γ half is the
regression for both bugs.

**Plus the ultimate combination** (`P2 (sampled +I+Γ × reattachMtm)`): a chain that SAMPLES the
mixture (pInvSlide + alphaSlide active) WHILE reattachMtm (likelihood attach) uses the EVOLVING
`params.sub` each iteration — so both fixes track a mixture that CHANGES on every accepted param
move (the realistic +I+Γ run). N=100, 4/6/8-taxon × DNA/protein: final (p_inv, α) + branch lengths
+ MSA all Δ=0.00e+0, maxHRΔ ≤ 8.53e-14, non-vacuous (p_inv 0.2→~0.7, α 0.5→1.86, 19 reattach
accepts each). This is the align-free param-sampling gate (1b/2b) and the fixed-mixture mix-align
gate combined — the piece each covered only half of.

## Deferred (named)

- Root-cause repair of the carried-CLV up-down peel's invariant-block handling on degree-2 nodes
  (a perf-recovery task — recover the fast path on degenerate mixture histories, which are rare).
  The current fix disables the peel where it is wrong; it does not fix the peel itself.
- A degree>3 multifurcation under +I is not exercised by the current fixtures; `degree-2 ∨
  empty-seq` is the characterised trigger.
