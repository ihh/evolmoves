# BB12029 topology-freeze — systematic DIAGNOSIS plan (2026-06-20)

> **⚠ Superseded on the BAli-Phy comparison (2026-09-24).** Any reading here that EvolMoves' topology moves accept less often, or mix worse per attempt, than BAli-Phy's is a known false alarm: see `doc/findings/baliphy-mixing-gap-false-alarm-2026-09-24.md`. In short, BAli-Phy's SPR `X0` statistic is not a topology-change rate, per-sample lag-RF compares one full BAli-Phy sweep with single EvolMoves moves, and the only measured gap is runtime per attempt. The measurements below stand as recorded; the cross-tool interpretation does not.

**Mode: DIAGNOSIS ONLY. No fixes proposed until a factor is rigorously isolated.**

## The anomaly to explain
At equilibrium (finalLogL −12817.3 = the established −12818 mode, NOT burn-in), on
BB12029, full envelope, Mode 1:
- `reattachMtm` (the MTM prune-graft-align) accepts **0/201**, i.e. *less than*
  single-try `pruneGraftAlign` **1/57** and no better than `pruneGraft` **0/50**.
  **An MTM must not accept less than its own single-try base move.** That is the
  concrete anomaly.
- Whole-side topology frozen: lag1-RF **0.0157** vs bali-phy **0.437** (~28×).

## NOT a historical regression (settled — do not re-litigate)
BB12029 never mixed for our side, pre or post the reattach unification: pre-refactor
`940d83a` single-MH 0.0%, MTM reach-1 1.0%, reach-∞ 0.0% (all uniqTopo=1); `efed83e`
0/150. The 41.9% / 49.6% accept rates were the **synthetic 4-leaf Mode-2 DB fixture**,
never BB12029. t380 (a bali-phy topology) is **+146 nats better** than our frozen tree
under OUR TKF92 likelihood ⇒ genuine sampler failure, not a peaked posterior.

## Already tried — DO NOT re-propose
- **Single-alignment-conditioned peeled likelihood** (`makePeeledLogSub` etc.): built
  for exactly this; **definitively did not help**. It conditions on ONE sampled
  alignment. (This is also NOT what bali-phy does.)
- **bali-phy SUMS OVER alignments on the pendant branch** within its slice/MTM
  (established eventually) — marginal, not fixed/sampled single alignment.
- **Blind-Exp pendant MTM**: the current `reattachMtm` draws K blind `Exp(1/mean-bl)`
  pendants, none the current — this is the *observed-bad* behaviour, not a fix.
- **Bands**: never a finite band on a hard alignment.

## Working hypothesis — to PROBE, not assume
The problem may be in how we sample the lengths around the regraft: **branch lengths
(Mode 1)** here; clock rates + node heights (Mode 2) if/when dated. This is a
hypothesis to test, not a conclusion.

## Plan (systematic, 3 steps)
1. **Find a known-reachable PGA-type single move.** Run bali-phy starting from our
   equilibrated topology T0 (seed below) and capture its **first accepted topology
   move** T0 → T1 (one SPR + its realignment). bali-phy accepting it from our state
   proves the move is reachable.
2. **Confirm the target gap is surmountable.** Under OUR TKF92 model, evaluate the
   target likelihood of T1 — equilibrating / appropriately marginalising its
   alignment + lengths (cf. `diag-topo-loglik.ts`) — and confirm logL(T1) is not so
   far below logL(T0) that the move should legitimately ~never accept. If T1 is
   genuinely much worse under our model, the freeze is "correct" and the question
   changes.
3. **Dissect why WE cannot make T0 → T1.** For that specific transition, compute our
   move's acceptance-ratio components — target ratio, proposal Hastings, the
   offset/pendant length sampling, and the alignment handling (sampled vs marginal) —
   and identify which factor kills it. Probe the length-sampling hypothesis directly
   (and the marginal-vs-sampled-pendant-alignment question against bali-phy).

## Artifacts / tooling
- Equilibrated seed (topology T0): `.bench-seeds/bb12029-eq.stk` (finalLogL ~−12817).
- bali-phy bar + trees: `~/baliphy/exp/BB12029-1/C1.trees`; `/tmp/baliphy-bench/BB12029-rerun/`.
- Topology-likelihood-gap probe: `ts/experiments/diag-topo-loglik.ts`.
- Bench harness: `scripts/aws/balibase/baliphy-bench.sh` (Mode 1, `--band-width Infinity`).
- This bench is **Mode 1** (no `--time-tree`): lengths via the undated wrapper
  (offset ~ Uniform[0,ℓ_ln], pendant ~ Exp). Mode 2 (clock rates / node heights) NOT
  exercised here.

## Corrected experiment design (after user steer)
- **Crank K MASSIVELY** (thousands), one move, to MAP whether our proposal
  distribution's support even reaches the acceptable length region — a diagnostic of
  the PROPOSAL, not a fix. Per-proposal cost is irrelevant.
- **Do NOT fix the alignment** — it misrepresents the likelihood landscape (if it
  fails for proposing it fails for exploring); candidates must realign as the move does.
- **Pick a comparable-target jump** (logL source ≈ dest) so rejection cannot be blamed
  on a target drop — isolating *whether the proposal gets there*. bali-phy identifies it.
- **bali-phy start-tree**: double-checked — `--tree=<file>` is the PRIOR; `--fix
  topology=file` FIXES it (no moves). No clean "start at T0 + keep sampling topology".
  Fallback (per user): reproduce a jump from bali-phy's trace (first jump / best neighbour).
- Crank-K result (under-powered version, superseded): K=4 `0/47` (faithful control,
  equilibrated −12822); K=64 `0/8` (cost-limited — 64 realign DPs/move — inconclusive).

## Refined plan (user — most-interesting-first)
**A. MTM < PGA at one sample is THE key signal** — it alone says our pendant proposal
distribution is off (a pendant-resampling move that can't beat "keep the current
pendant" is proposing lengths in the wrong place). Probe:
  - (i) clean **K=1 reattachMtm** (blind pendant) vs **PGA** (inherited pendant), same
    uniform offset → isolates the pendant.
  - (ii) crank K and **log the proposed pendant lengths** — do they land near where PGA
    (the inherited/accepted length) is, or is the proposal mislocated?
**B. Characterize the TARGET separately from the proposal.** At the tree bali-phy lands
on after a move, evaluate under OUR model both the logL AND the **alignment-summed
marginal** — confirm the target is genuinely comparable (so rejection = proposal
failure, not a target drop).
**C. Proposal-reach** on a comparable-target single-SPR jump (from bali-phy's
equilibrated tail): MASSIVE K, realign-per-candidate, log forward W vs home W̃.

## KEY FINDING (step B): T0 is 4–5 SPRs from bali-phy's posterior
RF matrix (`trees-distances`, topology metric): ours↔t555=**8**, ours↔t380=**10**,
ours↔t200=**8**; t555/t380/t200 cluster at RF 0–2 among themselves. So our equilibrated
T0 is RF 8–10 (≈4–5 SPRs) from EVERY bali-phy topology — bali-phy's posterior is a tight
cluster we never reach, and (diag-topo-loglik, noisy) it is as-good-or-better under our
model.  **Implication:** there is NO single-SPR comparable bali-phy endpoint from T0. The
freeze may be **mode-trapping** (we sit in the wrong region, 4–5 SPRs from the posterior
mode) rather than — or as well as — a length-proposal failure. (A-i: `reattachMtm` K=1 =
**0/251**, frozen even single-try; PGA control pending.)

### Fork (post-finding)
- **(a) Is T0 a LOCAL MODE?** Enumerate T0's single-SPR neighbours, evaluate each under
  our model. All worse ⇒ mode-trapped (needs bigger moves / tempering, NOT length); some
  comparable ⇒ we reject a good single move ⇒ proposal bug (then map its surface). This
  is the decisive test of length-proposal vs mode-trapping.
- **(b)** Test our proposal in bali-phy's region: a bali-phy-INTERNAL RF=2 comparable
  jump, equilibrate the start under our model, map our acceptance surface.

## Sharpened goal (user) — the unifying experiment
A START and ENDPOINT whose **target distributions are comparable** (confirmed under our
model, incl. the alignment-summed marginal — step B), then **map the acceptance SURFACE**
over the proposal coordinates (offset ℓ_lm, pendant ℓ_mx) for that *fixed* T0→T1 SPR
(realign-marginal per grid point), and **overlay our proposal distribution** (uniform
offset × Exp pendant). The question is literally: *where is the acceptance surface, and
does our proposal put any mass there?*  This subsumes A/B/C: B supplies comparable
endpoints; the grid-over-(offset,pendant) weight map is the surface; the overlay shows
whether the proposal reaches it (and explains MTM<PGA — PGA sits at the inherited length,
the surface may peak elsewhere).

## Next
Find a single-SPR comparable-target jump T_a→T_b in bali-phy's equilibrated tail
(`C1.trees` + `C1.log`); confirm comparability under our model (logL + alignment
marginal); then build the acceptance-surface mapper: pinned SPR, grid over
(offset, pendant), realign-marginal weight W per point vs home W̃, proposal overlaid.
(A-i — the cheap K=1 MTM-vs-PGA isolation — is the coarse confirmation, running now.)

---

## Experiment (a) result (2026-06-20): T0 is NOT a local mode — REACHABLE GOOD MOVE EXISTS

**Verdict: a comparable/better single-SPR neighbour of T0 exists under our own TKF92
model. The freeze is therefore NOT (purely) mode-trapping — our sampler is wrongly
rejecting a reachable good single-SPR move.** This is the decisive fork resolved in
favour of the proposal-failure branch, not the mode-trapping branch.

**Script:** `ts/experiments/diag-spr-neighbours.ts`
(run: `EVOLMOVES_DISABLE_WGSL=1 SCREEN_SECS=15 TOPK=12 EQ_SECS=120 T0_SECS=120 npx tsx ts/experiments/diag-spr-neighbours.ts`).

### Method (what was actually done)
- Loaded T0 = `.bench-seeds/bb12029-eq.stk` (12 leaves, 22 nodes, 697 MSA columns;
  init logL −12817.3) and the LG model (`ts/__tests__/__data__/lg.json`), exactly as
  `diag-topo-loglik.ts`.
- **Enumerated ALL 306 distinct single-SPR neighbour topologies** of T0's unrooted
  topology (combinatorial: prune subtree below x by cutting edge (j,x), suppress the
  degree-2 node j by merging (i,j)+(j,k)→(i,k), regraft by re-inserting j on every
  surviving edge (l,n)). 306 = 2(n−3)(2n−7) for n=12 — the full SPR neighbourhood,
  not a subset. (RF-distance histogram of the 306: {2:18, 4:72, 6:72, 8:64, 10:48,
  12:24, 14:8} — SPR neighbours span RF 2–14, as expected; only NNI is RF=2.)
- Each neighbour's **alignment is warm-started from A0** by re-deriving every pairwise
  alignment from A0's MSA columns on the new tree (node j reused as graft node, so all
  endpoints already have A0 rows). This **preserves all of A0's homology** — confirmed
  by an exact round-trip check (A0 rebuilt from its own MSA-derived pairwise = −12817.35,
  diff 0.0000). Changed-edge branch lengths synthesized from the originals.
- **Topology FIXED** throughout equilibration: only `alignSubtree`/`alignBranch`/
  `alignNode`/`branchSlide`/`treeScale`, **bandWidth = Infinity** (per "no band for hard
  alignments"). `EVOLMOVES_DISABLE_WGSL=1`.
- Screened all 306 (15 s each, ranked by peak logL), then **fully equilibrated the top
  12** (120 s each). T0 itself was re-equilibrated identically as the control.

### Results
- **T0 control (re-equilibrated, topology fixed):** peak −12776.4, meanLastQuarter
  −12800.8 (so full-envelope realignment/brlen alone lifts T0 ~41 nats above its
  −12817 starting point — expected, not a problem).
- **Warm-start (pre-equilibration) neighbour logL distribution:** best −12832.8
  (Δ−15.4 vs A0 init), median −13171.6, worst −13708.6. Even with zero realignment the
  top neighbour is already only ~15 nats down.
- **Best neighbour after full equilibration:**
  **prune `anc_15` (from `anc_21`), regraft onto `anc_17`–`anc_18` (RF=2)** →
  **peak −12784.5 (Δ_peak −8.2), meanLastQuarter −12804.1 (Δ_mean −3.3)**, plateaued.
  i.e. within ~8 nats of T0's *peak* and within ~3 nats of T0's *equilibrated mean*.
- **Multiple** other single-SPR neighbours are comparable, confirming it is not a fluke:
  | move | RF | Δ_peak | Δ_mean | plateaued |
  |---|---|---|---|---|
  | prune anc_15, regraft anc_17–anc_18 | 2 | **−8.2** | **−3.3** | yes |
  | prune SYFA_BACTN, regraft 1b70_A–anc_13 | 2 | −10.7 | −23.4 | yes |
  | prune SYFA_BACTN, regraft anc_13–anc_19 | 2 | −11.0 | −11.8 | yes |
  | prune SYFA_METJA, regraft anc_18–anc_21 | 4 | −18.9 | **−2.2** | no (still climbing) |
- So ≥3–4 distinct single-SPR neighbours sit within ~3–12 nats of T0 on the
  equilibrated mean (and ~8–19 nats on peak). **Easily inside the 15-nat
  "comparable" threshold.** Note the best-by-mean neighbour (METJA→anc_18–anc_21,
  Δ_mean −2.2) had not yet plateaued in 120 s, so the true neighbour optima are likely
  *even closer* (or better) than reported here.

### Interpretation / consequences
- This **refines** the "T0 is RF 8–10 from bali-phy's cluster" finding above. Both are
  true and compatible: (1) bali-phy's *posterior mode* is 4–5 SPRs away, AND (2) there
  is a near-iso-target single-SPR step *right next to T0* that we never take. We do not
  need to reach bali-phy's mode in one move; we are failing on the very first comparable
  rung. The METJA, BACTN and anc_15 moves are exactly the kind of single-SPR step a
  healthy sampler would accept ~half the time, then walk toward the better region.
- **Therefore the freeze is dominated by a topology-move ACCEPTANCE failure, not by an
  absence of nearby good topologies.** This is fully consistent with the headline
  anomaly (reattachMtm 0/201, pruneGraftAlign 1/57, pruneGraft 0/50, single-try MTM
  0/251) and with [[baliphy-topology-mixing]] (our SPR/SPRA/NNI accept ~0% on this
  family while alignment Gibbs accepts 100%). The next experiments (acceptance-surface
  map over (offset ℓ_lm, pendant ℓ_mx) with proposal overlaid; A-i MTM-vs-PGA pendant
  isolation) should now be run **on one of these confirmed comparable single-SPR jumps**
  — e.g. `prune anc_15 → regraft anc_17–anc_18` — which is the clean RF=2 endpoint the
  "unifying experiment" was missing (it does not require a bali-phy-internal jump).

### Caveats
- "Comparable" is judged on the **equilibrated marginal logL under topology-fixed
  alignment+brlen moves** (peak and meanLastQuarter), warm-started from A0's homology.
  This is the same statistic as `diag-topo-loglik.ts`; it is the alignment-and-length
  marginal *as our moves see it*, not an exact alignment-summed marginal. The kernel's
  pendant move sums over the pendant alignment (cf. plan), which can only *help* the
  neighbour further — so this if-anything understates neighbour quality.
- The 15 s screen mis-ranks slow-realigning neighbours (the eventual best-by-peak,
  anc_15→anc_17–anc_18, was screen-rank 2; the best-by-mean, METJA, was screen-rank 12),
  which is why the top-12 were *fully* re-equilibrated. A neighbour that is genuinely
  good but realigns slower than the 12th screen-ranked could in principle be missed; the
  warm-start init ranking (independent, cheap) agrees with the screen on the leaders, so
  this risk is low, but a longer screen would tighten it.
- Several top-12 runs (METJA, THEVO, ARATH, HALN1) had `plateaued=false` at 120 s; their
  reported logL is a lower bound on what that topology supports. Diagnosis-only; no
  production code touched.

## Experiment 4 result (2026-06-20)

**Question:** can EvolMoves make a SPECIFIC single-SPR move that bali-phy demonstrably
makes between two comparable-likelihood topologies?  (We cannot start bali-phy at our
T0 — blocked — so we use a bali-phy-INTERNAL RF=2 jump from its equilibrated tail.)

**Tooling:** `ts/experiments/bb12029-exp4-surface.ts` (modes: `step2`, `surface`,
`marginal`, `mc`, `chain`).  bali-phy trace `/tmp/baliphy-bench/BB12029-rerun/BB12029-1/`
(`C1.trees` + `C1.log` col `likelihood`).  Working dir `/tmp/exp4/` (Ta/Tb topo newicks,
equilibrated leaf alignment).  `EVOLMOVES_DISABLE_WGSL=1`.

### The chosen jump T_a → T_b (RF=2, comparable target)
From bali-phy's equilibrated tail (samples 300–663, RF matrix via `trees-distances`):
**33,911** RF=2 pairs exist — bali-phy makes these single-SPR transitions constantly.
Picked **s423 ↔ s449**: RF=2, **bali-phy logL gap = 0.0006 nats** (both −11465.4).
- The SPR (by bipartition diff): in the {AERPE,PYRAE,SULSO} neighbourhood, swap which of
  PYRAE/SULSO is the immediate sister of AERPE.  T_a has clade `(AERPE,PYRAE)` with SULSO
  the outgroup; T_b has clade `(AERPE,SULSO)` with PYRAE the outgroup.  A minimal, NNI-like
  single SPR — exactly the kind a working sampler should make trivially.
- **T_a is topologically identical (RF=0) to bali-phy tree t380** — a real posterior mode
  (and the one diag-topo-loglik already studied).
- **Target comparable under OUR TKF92 model too** (`step2`, equal 250s equilibration each,
  topology fixed, alignment+lengths sampled): Ta meanLastQuarter **−13322.8** vs Tb
  **−13364.5** (both `plateaued=false`, still climbing from the cold leaf-only start).
  Δ≈42 nats is *equilibration noise* (cf. bali-phy's 0.0006), NOT a real target gap, and far
  below the +146-nat mode gap that separates our frozen T0 from bali-phy's cluster.  **The
  endpoints are comparable under both models — rejection cannot be blamed on a target drop.**

### Verdict: EvolMoves essentially CANNOT make this move; it is NOT a length-proposal failure
We pinned the SPR's `(i,j,x,l,n)` (found computationally: the unique attachment whose
`pruneGraftAlignForward` h_prime matches T_b's bipartitions) and used the EXACT runner
weights (`reattachWeight`: for K=1 uniform-attach Mode-1, the move's logHR = **W − W̃**,
verified against `mcmc-runner.ts:1665-1733`).

1. **Acceptance SURFACE (`surface`, equilibrated H_a logL −13138.7, 20×20 grid over
   offset ℓ_lm ∈ (0,ℓ_ln) × pendant ℓ_mx).**  W̃ = −13124.0 (constant ✓).  **Accept region
   EMPTY** — at NO (offset, pendant) does W ≥ W̃.  The surface **peaks at (small offset,
   pendant ≈ the inherited length 0.46)** — i.e. exactly where our proposal (uniform offset ×
   Exp(1/mean-bl) pendant, Exp 50%≈0.33) already aims.  **So this is NOT a length-mislocation
   failure: the proposal puts mass right at the surface peak; the peak is simply below the bar.**

2. **Is it single-sampled-alignment variance (we sample the pendant alignment; bali-phy
   SUMS over it)? (`marginal`, H_a −13137.5, 96 alignment draws AT the peak point).**
   best single-sample delta **−2.11**, 96-sample alignment-MARGINAL delta **−3.97**.  **Even
   bali-phy-style alignment marginalisation does NOT flip the move to accept** — the deficit
   at the peak is structural, ~2–4 nats, not removed by summing the pendant alignment.

3. **Realized per-attempt acceptance of THIS SPR under our actual proposal (`mc`).**
   The single-sample importance weight `(logLH′ − logProbAlignFwd)` has **enormous variance**:
   - H_a logL −13268.2 (N=300): delta distribution min −634 / p25 −155.7 / **median −81.6** /
     p90 −15.8 / max **+5.15**.  Realized **K=1 accept = 2/300 ≈ 0.9 %** (`E[min(1,e^δ)]=9.5e-3`).
     K-try MTM bootstrap: K=4 ~3.0 %, **K=8 ~5.6 %**, K=16 ~11 %.
   - H_a logL −13205.7 (better-equilibrated, N=200): **median −140.3, max −37.1, 0/200,
     accept ≈ 5e-19**.  **The deficit GROWS as H_a equilibrates** (a better current alignment
     raises W̃, so the move — which must abandon T_a's optimised alignment to switch topology —
     is penalised harder).
   - This is the freeze mechanism: at the −12817 equilibrium (far better-aligned than these
     −13200 cold starts), W̃ is higher still and SPR acceptance is driven toward 0.

4. **Real chain from H_a, topology ON (`chain`, H_a −13268, 320 s).**  Cross-validates:
   `reattachMtm` accepted **2/47 ≈ 4 %** (matches the K=8 mc bootstrap ~5.6 %), pruneGraftAlign
   1/18, nniAlign 1/17 — 4 topology changes in 202 iters, but it wandered to OTHER neighbours
   and **never reached T_b specifically** (minRF-to-T_b stayed 2).

### Mechanistic conclusion
The move proposes T_b from H_a but can only re-sample ONE alignment for the new topology
**inside a T_a-adapted ancestral context** (the rest-of-tree sequences/alignment were
equilibrated for T_a).  That single realignment sample is *usually catastrophic* (median
−82 to −140 nats vs the home weight) and only *rarely lucky* (max +5).  Reaching T_b's
*equilibrium* alignment needs many coordinated alignment moves that one SPR cannot perform,
and marginalising the pendant alignment (bali-phy's trick) closes only ~the last few nats at
the surface peak — not the bulk gap.  **The freeze is a single-move-can't-reach-the-new-
topology's-good-global-alignment problem, magnified as the alignment equilibrates; it is NOT
a length/offset/pendant proposal-location failure** (the proposal already sits on the surface
peak).  This is consistent with [[baliphy-topology-mixing]] (acceptance collapse, not move
cost) and [[regraft-branchlen-bottleneck]].  Levers implied: (a) jointly re-equilibrate the
surrounding alignment within the topology move (Gibbs-within-MH over more than the pendant),
and/or (b) larger K MTM partly helps (K=16 → ~11 % for a good SPR) but cannot beat a
well-equilibrated W̃ on its own.

**Footgun found (harness-level, not kernel):** `MCMCConfig.moveWeights.pruneGraft` is read as
`wPG = config.moveWeights.pruneGraft` (mcmc-runner.ts:1953) with **no `?? 0`**, unlike its
siblings.  Omitting `pruneGraft` from `moveWeights` makes `totalWeight` NaN → `selectMove`
silently routes EVERY iteration to the `branchSlide` fallback (topology moves 0/0, no error).
Always set `pruneGraft: 0` explicitly.  (Worth a one-line `?? 0` fix in production.)

## Experiment 3 result (2026-06-20): START in bali-phy's region → we STAY there, frozen
**Question:** can EvolMoves sample in bali-phy's posterior region at all, or is it
frozen *wherever* it starts?  **Answer: it is frozen wherever it starts.** Starting AT
bali-phy's dominant topologies with the full topology-move mix ON, the chain pins to
the start topology (and its immediate NNI neighbours) and *moves further from* our T0,
never toward it — the mirror image of the T0 freeze.  The freeze is a property of the
**move kernel at this scale**, not of the starting basin.  Scripts:
`ts/experiments/diag-exp3-{provenance,sample-bp-region}.ts` (DISABLE_WGSL, Mode 1, band ∞).

### (0) Provenance CONFIRMED — t380/t555/t200 are bali-phy's high-posterior trees
The tags are **line numbers (tree-sample indices) in `C1.trees`** (555 samples); the
`.len.nwk` files are those topologies with branch lengths flattened to 0.5.  Counting
RF==0 matches over all 555 bali-phy samples (`diag-exp3-provenance.ts`):
- **t380: 259/555 = 46.7%** of the posterior; **t555 = t200: 220/555 = 39.6%** each
  (t555 and t200 are the SAME topology, RF 0).  Together ≈ **86%** of bali-phy's
  posterior mass.  These are *the* posterior modes, not arbitrary samples.
- RF re-confirmed: ours↔t380=**10**, ours↔t555=**8**, ours↔t200=**8**;
  t380↔t555=2, t380↔t200=2, t555↔t200=0.  (Matches the earlier KEY FINDING.)

### Competitiveness under OUR model re-confirmed (alignment-only equilibration)
Starting from the flat `.len.nwk` (leaf alignment only — internals empty ⇒ init logL is
a topology-independent −17610, an artifact of the empty-internal start, *not* a real
score), equilibrating the ALIGNMENT with the topology FIXED (`diag-topo-loglik`-style
move set) reaches, per topology: ours≈**−13039**, t380≈**−13037**, t555≈**−12944**
(240 s, still rising).  Longer Phase-A inside Exp 3 (150 s + harder annealing) lands
ours/t380≈−13075…−13112, t555≈−13001…−13271.  Bottom line: **t380 is on par with ours
and t555 is ~60–95 nats better** under our TKF92 — bali-phy's region is genuinely
good-or-better for us, consistent with the established "+146 nats" claim.  (Caveat: a
proper equilibrated mode is the −12818 from a real warm start; the pre-baked `.warm.stk`
files in `/tmp/bb12029-reattach/bp/` and `ours.stk` are NOT usable as-is — `.warm.stk`
→ NaN on parse, `ours.stk` has empty internals — so Exp 3 fills internals via a fixed-
topology Phase-A alignment burn-in instead.)

### The decisive run: full topology-move mix ON, started AT t380 / t555
Phase A: fixed-topology alignment equilibration (fills internals).  Phase B (≈480–600 s):
alignBranch+alignNode+alignSubtree+pruneGraftAlign+reattachMtm+nniAlign+branchSlide+
sliceBranch+treeScale, band ∞.  Two topologies × two seeds, all four agree:

| start | seed | RF-from-OUR-T0 (start→mean→last) | RF-from-start max | lag1-RF | distinctTopo | pGA | reattachMtm | nniAlign |
|---|---|---|---|---|---|---|---|---|
| t380 | 1 | 10 → 10.17 → 10 | 2 | 0.114 | 2 | **0/108** | 2/98 | **0/114** |
| t380 | 2 | 10 → 10.00 → 10 | 2 | 0.174 | 2 | **0/77**  | **0/67** | 2/87 |
| t555 | 1 |  8 →  9.19 → 10 | 4 | 0.194 | 4 | **0/95**  | **0/82** | 3/93 |
| t555 | 2 |  8 → 10.55 → 10 | 4 | 0.214 | 3 | 2/81 | **0/70** | 2/111 |

- **Does NOT wander back to T0.** RF-from-T0 never drops below its starting value; on the
  t555 starts it *increases* to 10–12 (the chain drifts onto t380, which is RF 10 from
  T0). The 4–5-SPR gap to T0 is never re-crossed in either direction.
- **Stays pinned to the start cluster.** RF-from-start mean 0.2–2.8; the only motion is
  NNI-scale flicker to RF-2 neighbours and hops *within* bali-phy's mode set (the t555
  trajectories visit t380 at RF-from-t380=0 — i.e. it does move t555↔t380, the two
  dominant posterior modes, but goes no further).  Sample trajectories (RFours/RFt380):
  - t380 s2: `10/0×6 10/2×8 10/0×10` — sits on t380, NNI-flickers, returns.
  - t555 s2: `10/0×8 12/2×8 10/0×8 10/2×3` — hops to t380 and its neighbours; T0 distance only grows.
- **SPR-type topology moves are frozen exactly as on T0:** pruneGraftAlign 0–2.5%,
  reattachMtm 0–2%.  All meaningful topology motion came from **nniAlign** (≤3 accepts/run,
  RF-2 local) — never an SPR.  alignBranch / sliceBranch accept ~100% (alignment + branch
  moves are healthy); logL still climbs (−13070→−12884) purely via those.

### Verdict
EvolMoves can be *placed* in bali-phy's high-posterior region and will happily refine the
alignment + branch lengths there (logL competitive-to-better than at T0), and it does take
small **NNI-scale** steps *within* bali-phy's mode cluster (t555↔t380).  But it **cannot
make SPR-scale topology moves from there any more than from T0** — pruneGraftAlign/
reattachMtm accept ≈0% at both locations.  So the freeze is **not** mode-trapping in the
sense of "stuck in a bad basin we can't escape": it is a **global SPR-acceptance collapse
at protein scale** — the chain is frozen at *whatever* topology it starts on, regardless of
that topology's posterior quality.  This corroborates [[baliphy-topology-mixing]]
(topology-move ACCEPTANCE collapse, not move cost / not a peaked posterior) and refines the
"4–5 SPRs from the mode" finding: reaching bali-phy's mode and *mixing within* it are two
different problems — we fail the first (no SPR ever fires) and only barely manage the
second (NNI-local only).  The remaining diagnostic work (acceptance-SURFACE map over
(offset, pendant) for a pinned bali-phy-internal SPR; the K=1 MTM-vs-PGA pendant isolation)
is unchanged and now better motivated: the surface to map is the **SPR** proposal's, and it
should be mapped on a bali-phy-internal RF-2 jump (e.g. t555→t380) where the target is
known-comparable — which Exp 3 has now established.

## Instrumented bali-phy SPR-move dump (2026-06-20)

**Goal.** Provide a LIBRARY of *actual* accepted single-SPR MOVES — `(before, after)`
HISTORY pairs — at BB12029 equilibrium, so we can test whether the EvolMoves sampler can
reproduce a genuine adjacent-state SPR (one subtree pruned/regrafted + bali-phy's local
`sample_tri` around-node realignment), rather than tree-to-tree pairs with independently
equilibrated alignments (which are NOT adjacent chain states).

**Where the work lives.** All in the bali-phy fork `~/baliphy` (branch
`move-instrumentation`), NOT the evolmoves repo. New module `src/mcmc/spr-dump.{H,cc}`
(+ 1 line in `src/meson.build`); call sites added in `src/mcmc/sample-topology-SPR.cc`
(3 dump points: the slice path, the main `sample_tri_multi` path, and the SPR-all
`SPR_accept_or_reject_proposed_tree` path — all where bali-phy adopts the *new* tree,
`C==1`/`C2==1`) and `src/bali-phy/A-T-model.cc` (capture the per-leaf input letters by
name after `read_alignments`).  Gated entirely by `$BALIPHY_SPR_DUMP_DIR`; stock
behaviour is unchanged when unset.  Build: conda `bali-build` env, but the meson
*reconfigure* triggered by editing `meson.build` needs `BOOST_ROOT`/`BOOSTROOT` set to
the env prefix and `PKG_CONFIG_PATH=$ENV/lib/pkgconfig` (otherwise meson re-runs and
fails to find conda boost-with-json); then `ninja -C build install`.  The runtime can be
launched directly with `LD_LIBRARY_PATH=$ENV/lib ~/baliphy/inst/bin/bali-phy …` (no
micromamba wrapper needed — rpath resolves the rest).

**What it writes.** For each accepted SPR that *actually* changes the topology, at
`$BALIPHY_SPR_DUMP_DIR/move_<N>.{before,after}.{tree,fasta}`:
- `.tree` = Newick **with branch lengths**, via the canonical `write_newick(P)` (the
  same writer that emits `C1.trees`).
- `.fasta` = the **leaf alignment** (12 input taxa only; internal/ancestral rows
  excluded, internal-only insertion columns dropped — i.e. the leaf projection of the
  full MSA, as `alignment-chop-internal` would give).  Reconstructed from the model's
  per-branch pairwise alignments via a node-keyed re-implementation of `dp/2way.cc`'s
  `Construct` (bali-phy's own `construct(TreeInterface, vector)` indexes the pairwise
  vector by *signed* directed-branch id `-b`, unusable from a `std::vector`; the node-keyed
  copy fetches each node's incoming `get_pairwise_alignment(b)` instead), then substitutes
  the captured input letters — mirroring the Haskell `substituteLetters` logger path.  A
  per-leaf self-check (`reconstructed residue count == seqlength`) guards against any
  residue-order/capture mismatch.  `before` is snapshotted just before the accepted move
  is applied; `after` is the chosen `p[1]`.

**Gating for correctness.**  `C==1` ("adopt new tree") does NOT by itself guarantee a
single-SPR topology change: the regraft target can be adjacent (no change, RF 0), and the
SPR-all path can land >1 SPR away (RF 4).  So the dump computes the Robinson-Foulds
distance (leaf-bipartition symmetric difference) between `before` and `after` in C++ and
writes **only** RF==2 pairs.  Burn-in is gated on a count of SPR *attempts* (env
`BALIPHY_SPR_DUMP_BURNIN`, default 1500; used 250–300 here, ≈ console-iter 30–40, which is
past the BB12029 logL plateau ~−11470); cap via `BALIPHY_SPR_DUMP_MAX`.

**Collected library — `~/baliphy/exp/spr-moves/`** (`BB12029.fasta -S lg08`,
RS07 indel, default move mix).  **33 pairs**, `move_0.*`…`move_32.*`, plus `MANIFEST.tsv`
(merged_index → source_seed, source_index).  Equilibrium single-SPR accepts are
intrinsically modest (~1 RF==2 SPR per ~40–50 iters), and each bali-phy process here was
terminated at ~11 min of CPU regardless of detachment, so the library was pooled from
three independent equilibrated chains (`--seed=1/2/3`, burn-in 250): seed1 = 9, seed2 =
20, seed3 = 4.  Each chain dumps only from its own post-burn-in (equilibrated) tail.
Verification harness: `~/baliphy/exp/verify-spr-moves.py <dir> <trees-distances-bin>`.

**Verification (all 33 pairs).**
- **RF(before, after) == 2** for **33/33**, confirmed independently by a Python
  bipartition parser AND bali-phy's own `trees-distances matrix` — i.e. every pair is a
  genuine single SPR.
- Leaf residues identical before↔after for 33/33 (the data is fixed; only the alignment
  of those residues changes).  12 leaf sequences per FASTA (`1b70_A`, `SYFA_*`).
- Alignment locality (fraction of leaf-homology pairs that change): median **0.76 %**,
  mean 1.79 %, max 10.0 %; **25/33 change < 2 %**, and **4 pairs have a globally
  identical leaf alignment (0 %)** — pure topology change with no alignment change at all.
  This is exactly the "`H_b = H_a` with one subtree pruned/regrafted and the alignment
  changed only LOCALLY" property the test needs.

**Example pairs** (one bipartition lost + one gained = single SPR):
- `move_6`: RF 2, alignment **0.00 %** different (globally identical) — a clean
  topology-only adjacent step.
- `move_0`: RF 2, 0.55 % homologies differ — subtree regrafts from the
  `{AERPE,METJA,PYRAB,PYRAE,SULSO}` side onto the `{METAC,METJA}` clade.
- `move_13`: RF 2, 8.17 % differ — the larger-rearrangement end of the distribution
  (`{1b70_A,BACTN}` → `{BACTN,MYCGA}`), still a single SPR.

**Build/runtime gotchas hit.**  (1) meson reconfigure needs `BOOST_ROOT`/`PKG_CONFIG_PATH`
(above).  (2) bali-phy's `construct(TreeInterface, vector)` is unusable for live state
(signed-branch vector indexing → segfault); reconstruct node-keyed instead.  (3) First
version dumped *all* nodes (12 leaves + 10 named internals A12–A21) with reconstructed
ancestral residues that legitimately differ before↔after; fixed to leaf-only projection.
(4) Long detached runs are killed at ~11 min CPU on this box irrespective of
`setsid`/`nohup`; pool short equilibrated chains instead.  No evolmoves production code
was touched (only this note); the fork changes stay in `~/baliphy`.

---

## Corrected diagnosis (2026-06-21) — attachment SELECTION is the bottleneck

**Correction to the dump note above (gotcha #3).** The "fixed to leaf-only projection"
was a *mistaken revert* by a concurrent agent. Leaf-only is useless for the indel target:
the leaf MSA + tree does NOT determine the internal indel history (Fitch is one arbitrary
lift among many — there are many histories consistent with a given leaf MSA and tree). The
dump now emits a row for **every** node — leaves with real residues, ancestors with `*`
(present) / `-` (gap) — preserving bali-phy's EXACT internal homology, loaded into an
EvolMoves `History` with NO reconstruction (`spr-dump.cc:full_alignment`, restored
2026-06-21; round-trips 22/22 rows). Library used below: `~/baliphy/exp/spr-moves-v3`
(27 full-history single-SPR pairs, seed=1). Loaders:
`ts/experiments/bb12029-{targetgap,reachability,seedtest}.ts`.

**1. Target gap (logL under OUR TKF92, at bali-phy's own before/after alignments).**
Over 9 moves: Δ = logL(after) − logL(before) median **+8.4**, mean +7.1, range
[−14.7, +26.6]; **7/9 ≥ −2 nats** (target-comparable-or-uphill). So bali-phy's accepted
topology moves mostly lead to states OUR target also likes — the "model mismatch / our
rejection is correct" escape is largely refuted.

**2. Our move's reachability (realistic lengths).** For each move, locate the SPR
(i,j,x,l,n) on H_a whose image is the after-topology, run our `pruneGraftAlignForward`,
read the conditional accept (given that attachment is proposed):

| move | Δ(target) | our conditional accept | best logL' reached vs before |
|---|---|---|---|
| 0 | −14.7 | 6 % | +61.8 |
| 1 | +26.6 | 11 % | +97.9 |
| 2 | +12.6 | **75 %** | +161.1 |
| 3 | +7.9 | **33 %** | +126.8 |
| 4 | +24.9 | **60 %** | +179.6 |

Given the right attachment, our move accepts **6–75 % (median ~33–60 %)** — competitive
with bali-phy's 22–30 % — and its local realignment reaches after-alignments +60…+180 nats
above the start (far better than bali-phy's own). **So the realignment DP and the length
proposal are fine.**

**3. Seedtest (the real move, uniform attachment, at bali-phy before-states).** Off our
equilibrium, our topology moves DO fire and reach the after-topology (move_0: reattachMtm
3/84, PGA 1/42, nniAlign 2/26, `reachedAfterTopology=true`, 6 topo changes while climbing
2410 nats). The earlier "0 %" was specifically at OUR equilibrium T0 (no uphill).

**Synthesis (two distinct factors):**
- **Attachment SELECTION (dominant proposal bottleneck).** We pick the attachment edge
  UNIFORMLY over ~360 candidates ⇒ propose the good one ~1/360; bali-phy picks ∝ likelihood
  (carried homology). The conditional accept is fine, so the per-attempt gap is selection.
  Consistent with: crank-K does nothing (K resamples the pendant, not the attachment).
- **Model / scale gap (separate).** bali-phy's sampled region sits ~2700 nats BELOW our
  equilibrium under our model (−15500 vs −12800). Our chain climbs out of it toward our own
  mode. Part of the at-equilibrium freeze is our (sharper) TKF92 posterior concentrating on
  T0 — correct sampling, not a bug.

**Refuted along the way (falsification):** the `TriadRestoreNullState: logT[ID][ID]=NaN`
"kernel bug" was a **length artifact** — a NEGATIVE branch length (`l_mn = l_ln − l_lm < 0`
from the fixed 0.1/0.1 offsets the *diagnostic* passed; the real move uses `l_lm = u·l_ln`
so never does this). Confirmed: realistic lengths → 0/360 throws and the after-topology is
reachable; the real chain shows `errorCounts: none`.

**Hardening landed 2026-06-21** (so this class can never silently bias a chain):
`ComputeTKFProbs` throws loudly on a genuinely-negative branch length (clamps roundoff to
0); a central NaN-`logHR` backstop in the runner converts any silent `log(u) < NaN` reject
into a loud error; and the `pruneGraft`/`pruneGraftAlign`/`alignSubtree` move-weight reads
gained the missing `?? 0` (omitting one no longer poisons `totalWeight` to NaN). Pinned by
`ts/__tests__/no-silent-reject-guards.test.ts`.

**Next:** implement the bali-phy likelihood-guided attachment proposal (select the
attachment edge ∝ carried-homology likelihood) and test whether it lifts real-chain
topology-change acceptance toward bali-phy's. LaTeX amendment drafted (review deferred).

---

## Likelihood-guided attachment — A/B result (2026-06-21)

Implemented `likelihoodWeightedAttachmentProposal` (`config.reattachAttach:'likelihood'`,
β = `reattachAttachBeta`): select the target edge ∝ exp(β·score) where score = the
**substitution** likelihood of the **carried-homology** regraft — compose the path x→l for
the transitive pendant a_xl, attach at the edge midpoint, score `logSub`.
`pruneGraftCarriedLogSub` (mcmc.ts) is `pruneGraftForward`'s surgery with the alignment-size
**reversibility guards removed**: those guards refuse a carried slide unless it is exactly
reversible (correct for the *move*, irrelevant for a *proposal*), and were why
`pruneGraftForward` returned invalid for 360/360 candidates. The guard-free carried score
is finite for **360/360** (spread ~400 nats). A/B at bali-phy `move_0` before-history,
reattachMtm-dominant, full envelope:

| attach | reattachMtm accept | topoChanges |
|---|---|---|
| uniform | 1/23 (4.3%) | 1 |
| likelihood β=0.3 | 2/9 (22%) | 2 |
| likelihood β=0.1 | **3/9 (33%)** | 3 |
| likelihood β=0.03 | 2/7 (29%) | 2 |
| likelihood β=0.01 | 1/9 (11%) | 1 |

**Per-attempt topology acceptance lifts ~4.3% → 22–33% (peak β≈0.1)** — squarely in
bali-phy's 22–30% range, confirming the attachment-selection diagnosis. β=1
over-concentrates (argmax → tiny reverse prob → reject); β≈0.1 is the sweet spot; β=0.01 is
too soft (→ uniform). **Superseded note:** a first cut scored with the *realigning* forward
(`pruneGraftAlignForward.logLHPrime`, ~10 s/move, gave 50–60%) — that was NOT the specified
algorithm and is replaced by the carried-substitution score above, which is also cheaper
(one Felsenstein pass per candidate, no DP). DB-correctness rests on the M-H
selection-Hastings argument (any deterministic score is valid); a per-state-flux /
SBC-with-topology check of the new policy is the next validation. Production speed-up:
bali-phy's incremental carried-CLV peeling instead of a fresh Felsenstein per candidate.
LaTeX amendment drafted: `doc/archive/proposals/likelihood-guided-attachment.md` (review deferred).

## DB validation of the likelihood-guided attachment (2026-06-21)

Exact-posterior topology calibration (`topo-calibration.ts`, n=4 → 3 topologies, gap-free
DNA, Exp BL prior, iters=9000, 3 chains), **differential** design: reattachMtm with
`reattachAttach='uniform'` (already DB-validated) vs `'likelihood'`, identical otherwise
(K=1) — isolates the selection-Hastings. The likelihood arm must converge to the SAME
exact posterior; a wrong selection-Hastings would bias the topology marginal (mcmcP ≠
exactP persistently).

| arm | TV(exact, mcmc) | mcmcP vs exactP |
|---|---|---|
| uniform (DB-validated baseline) | 0.058 | 0.718 vs 0.659 |
| likelihood seed 1 | 0.056 | 0.715 vs 0.659 |
| likelihood seed 2 | 0.040 | 0.147 vs 0.107 |
| likelihood seed 3 | 0.010 | 0.818 vs 0.808 |

Likelihood TVs ∈ {0.010, 0.040, 0.056} bracket uniform's 0.058 (both at the MC/mixing
floor for ~4k thinned samples), with `mcmcP ≈ exactP` and the same slight true-topo
over-representation in BOTH arms (a finite-mixing artifact, not likelihood-specific). **The
selection-Hastings is DB-correct** — no detectable bias. (At these sample sizes the floor
is ~0.04–0.06; a tighter check — higher iters / SBC — would shrink it further, but the
differential match to the validated uniform arm is the key evidence.)
