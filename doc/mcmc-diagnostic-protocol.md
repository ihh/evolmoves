# MCMC Convergence Failure: Diagnostic Protocol

A standing checklist for systematically diagnosing and isolating MCMC
convergence failures in evolmoves.  Read this BEFORE starting any
new MCMC-bug investigation.  Mined from author feedback across the
2026-05-23 → 2026-05-25 sessions.

The protocol is sequential.  Do not skip ahead; each phase produces
the evidence the next phase needs.  Do not declare success or "Eureka"
without quantitative validation at each stage.

## Standing rules (apply throughout)

1. **Evidence before diagnosis.**  Hunches are not diagnoses.  Each
   claim needs a quantitative measurement.  Bias persistence after a
   "fix" means the fix wasn't the (whole) bug — keep investigating.
2. **Don't bucket.**  Log proposals and acceptances at the per-state
   level (fully-specified history; with branch-length binning if the
   chain varies branch lengths).  Bucket-level metrics (e.g.,
   `multiLeafMatchKey`) MASK fine-grained DB violations and have led to
   false conclusions in this project.
3. **Test code, not production code, during investigation.**  All
   investigation lives in `ts/__tests__/_*.test.ts` and
   `ts/experiments/`.  Do not change `ts/` production code or
   `doc/tex/` until the bug is fully isolated AND theoretically
   understood.
4. **LaTeX is primal.**  Propose LaTeX amendments before TS changes
   that change behavior.  When you find a TS-vs-LaTeX discrepancy,
   flag it; let the human decide which side to fix.
5. **NaN is a red flag.**  `NaN < log(rng)` evaluates to false, so a
   NaN logHR silently auto-rejects.  Always guard.  Unenveloped
   Hastings ratios should be finite per the LaTeX spec.
6. **Resist 'Eureka' announcements.**  Quantitative validation
   precedes claims of resolution.  Be honest when a fix didn't (or
   only partly) work.
7. **Be relentless.**  Keep amassing evidence until you know EXACTLY
   where the problem is.  Then ask for input — not before.
8. **Methodology applies to ALL move kernels.**  AlignSubtree,
   PruneGraftAlign, PruneGraft, TreeScale, BranchSlide.

## Phase 1 — Establish the SYMPTOM

Goal: a reproducible, quantitative description of the failure.

**Phase 1a — VERIFY THE HISTORY KEY IS INJECTIVE (mandatory).**
Before running any per-state DB measurement, run a short chain (≤30 s)
and verify that whatever `historyKey()` function you're using is
INJECTIVE with respect to `logπ`: for every key observed, all
observations of that key must give bitwise-identical `logπ`.  If even
a single collision (same key, different logπ) is found, the key is
COLLAPSING distinct histories and the diagnostic is broken.  Fix the
key BEFORE doing anything else.  Sample code in
`ts/experiments/diag-check-key-uniqueness.ts`.

A typical pitfall: keying on `BuildMSA()` output (column-by-column
node positions) is INSUFFICIENT.  The MSA derived from a history can
collide for distinct pairwise-alignment configurations.  The minimal
sufficient key is `(pairwise alignments per branch, seqs per node,
seqLen per node)` — exactly the fields `makeTKFLogLikelihood` reads.

**Phase 1b — Measure per-state bias.**
- Run the chain on the failing fixture.  Long enough to get sample
  counts ≥ 20 per state of interest.
- Bucket as little as possible.  Use the verified-injective history
  key.  Bin branch lengths only if the chain varies them.
- For each visited state h, compute:
  - `N_visits(h)` — number of iterations where the chain was at h.
  - `logπ_chain(h)` — chain's claimed target log-density.
  - `visit / exp(logπ)` — should be CONSTANT across all visited h
    under DB at chain target.
- Compare empirical bucket-level distribution to the target (use
  `boss-exact` oracle or analytical formula).  Compute TV.
- Identify the highest-bias states.

Output: a table of (state, visits, logπ, visit/exp(logπ)) with the
biased states clearly marked.

## Phase 2 — Confirm the SYMPTOM is real (not noise)

Goal: rule out finite-N sampling noise.

- Re-run with a different seed.  Same bias pattern?  → systematic.
- Run a longer chain.  Bias stabilizes (real bug) or fades (slow
  mixing)?
- Compute z-score for each biased state: `z = (visits - expected) /
  sqrt(expected)`.  Require z > 5 for "definitive systematic bias".
- For very-rare states (expected visits < 1): the test loses power;
  ignore them or sum into a single "rare-states" bucket.

Output: per-state z-scores.  Declare which biases are real.

## Phase 3 — Isolate the MOVE TYPE

Goal: identify which kernel(s) cause the bias.

- Run with `moveWeights: { K: 1.0, others: 0 }` for each move kernel
  K ∈ {alignSubtree, pruneGraftAlign, pruneGraft, treeScale,
  branchSlide}.
- For each K, repeat Phase 1/2 measurement on the failing fixture.
- The bias appears with kernel K alone → K is implicated.
- The bias appears only with combined kernels → the bug is in
  move-selection or kernel-interaction.

Output: list of implicated kernels.

## Phase 4 — Isolate the per-(src, tgt) ASYMMETRY

Goal: identify specific transitions where the kernel misbehaves.

For each implicated kernel K and each high-bias state, drill into
per-(src, tgt) statistics.

- For each ordered (src, tgt) pair, log:
  - `N_proposed(src → tgt)` — how often K proposes this transition.
  - `N_accepted(src → tgt)` — how often it's accepted.
  - mean of the breakdown components (logHR, logRewind, etc).
- At chain stationary, expect `N_acc(src→tgt) ≈ N_acc(tgt→src)`.
  (This is the canonical regression test per LaTeX line 2735.)
- For DB at chain target: expect `N_visits(src)/N_visits(tgt) ≈
  exp(logπ_src - logπ_tgt)` for each reciprocal pair.
- Compute deviations.  Identify the specific (src, tgt) pairs that
  contribute most to the bias.

⚠ Note: N(i→j accepted) vs N(j→i accepted) reveals SOME issues, not
all.  At chain stationary the chain has DB at its own (possibly
biased) stationary, so N_acc may be symmetric even when DB at TARGET
fails.  To detect THAT, use visit/exp(logπ) deviation.

Output: a list of (src, tgt) pairs with quantified DB violation.

## Phase 4b — Focused per-state proposal probe (RECOMMENDED)

Once Phase 4 identifies specific suspect source states, the chain itself
is a SLOW way to gather per-(src, tgt) statistics — rare states are
revisited slowly.  Use this tactic instead:

1. Run a short chain (just long enough to identify top-bias states and
   CAPTURE a snapshot `h_pre` at the first visit of each).
2. For each captured snapshot, call `AlignSubtree(rng, ..., h_pre, ...)`
   directly in a tight loop N times (N ≈ 10k–100k).  This generates
   independent draws of the kernel's proposal distribution FROM that
   exact state.
3. For each draw, record `(tgt_key, logHR, components, simulated_accept)`.
   Tally per-tgt frequencies and acceptance.
4. Now you have orders-of-magnitude more statistical power per
   `(src, tgt)` pair than waiting for the chain to revisit `src`.
   You can compute `Q_emp(tgt|src)` reliably even for rare targets,
   and check whether MH acceptance rate matches the per-iter
   `min(1, exp(logHR_i))` mean.
5. If the chain's full integration test reveals the bug is on
   transitions **into** a problem state, capture h_pre snapshots for the
   states that **feed** into the problem state and probe them the same
   way.

Example diagnostic: `ts/experiments/diag-focused-propose.ts`.

**Log forward AND reverse proposal density components SEPARATELY in the
breakdown.**  The kernel's `logHR` is the log of a ratio:
`logHR = log[π(h')Q(h,ψ|h',ψ') / (π(h)Q(h',ψ'|h,ψ))]`.  Per-iter,
`rewindLogHR = sum_iter (log h_2 - log h_1)`, conflating the forward
density `h_1 = Q_fwd_iter` and reverse density `h_2 = Q_rev_iter`.
For DB-diagnosis, log `sum log h_1` and `sum log h_2` separately so
the diagnostic can compare them directly without algebraic
reconstruction.  Same for `logProbSampledPathsFwd` vs
`logSampledPathsProbRev_usingPostRebuild` (these are already separate
fields, but ensure consumers don't collapse them prematurely).

Important caveat: this tactic only narrows OUTGOING transitions from
the captured source.  If the bug is symmetric (one side has wrong Q,
the other side has compensating wrong Q so reciprocal pair empirical
α matches at chain stationary), focused probe from one source alone
may not reveal it — drill into BOTH sides.  The full-chain integration
test (Phase 1–4) remains the correct end-to-end check.

## Phase 5 — Distinguish PROPOSAL vs ACCEPTANCE bug

Goal: narrow to a single MCMC sub-component.

For each specific (src → tgt) pair from Phase 4:

- **Empirical Q_emp(tgt | src)** = `N_proposed(src → tgt) /
  N_visits(src)`.  This is the empirical proposal frequency.
- **Kernel's claimed Q** from breakdown components: typically
  `exp(mean(logRewind + logSamplePathsRev - logSamplePathsFwd))`.
- **Empirical α** = `N_acc(src → tgt) / N_proposed(src → tgt)`.
- **Predicted α** = mean of `min(1, exp(logHR_i))` over proposals
  making this transition.

If `α_emp ≠ predicted α` (significantly): the ACCEPTANCE rule has a
bug.  E.g., NaN logHR auto-rejects.

If `Q_emp ≠ kernel's claimed Q`: the SAMPLER's marginal distribution
disagrees with the kernel's density formula.

If both match but DB at target still fails: the **formula** for the
Hastings ratio is wrong — kernel uses the wrong Q-ratio or the wrong
π-ratio.  Drill into the LaTeX spec for that move.

Output: identify which sub-step (proposal density / acceptance
formula / sampler) has the bug.

## Phase 6 — Localize the broken function

Once narrowed to a sub-step, write a focused test for each helper:

- **SamplePaths** vs **logSampledPathsProb**: sample many ψ from a
  fixed history; check empirical bucket probabilities match the
  density.  Sampler/density consistency at machine precision.
- **SampleMidpoint** vs **logSampledMidpointPathProb**: ditto.
- **AlignNodes** vs **logAlignNodesProb**: ditto.
- **SplitTriadPath** vs **ComposeTriadPath**: round-trip must be
  identity for any valid triad path.

Tests are at machine precision (max realized-vs-thy |Δ| < 1e-10).

For non-trivial proposals, also test **density evaluation against
enumeration** (sum density over all paths = 1).

Output: a failing focused test.

## Phase 7 — Trace the broken line

Read the function and the corresponding LaTeX.  Trace through the
specific input that triggers the failure.  Identify the line of code
(or LaTeX) that's wrong.

## Phase 8 — Propose & validate fix

- If the bug is in LaTeX: propose amendment in writing (per CLAUDE.md).
  Quote exact passages.  Get human approval BEFORE editing.
- If the bug is in TS: write the fix, ensure it doesn't regress the
  fast suite.
- **Re-run Phase 1 measurement.**  The symptom must DEMONSTRABLY
  vanish for the fix to be claimed.
- If symptom partly improves but persists: the fix wasn't the only
  bug.  Return to Phase 1, treating the residual as a fresh symptom.
- Add a regression test at the deepest level (preferably per-state DB
  test on the originally-failing fixture).

## Anti-patterns to avoid

- **Hunch-driven fixes.**  "I think X causes the bug; let me change X
  and re-run."  Production code churn for weak hypotheses.
- **Bucket-level conclusions.**  Aggregating histories into coarse
  buckets hides fine-grained DB violations and has misled prior
  diagnoses.  Use fully-specified history keys.
- **Confidently declaring success.**  Always validate quantitatively.
  A new "Eureka!" without before/after numbers is suspect.
- **Adding LaTeX edits without approval.**  CLAUDE.md is explicit:
  propose, await approval, then edit.
- **Trying many variants quickly.**  Each variant needs theoretical
  justification.  Random variant-trying is wasted work.
- **Polling background tasks instead of investigating.**  Use the
  wait time for read-only theoretical analysis (mathematics, LaTeX
  re-read, code trace), not for filler tool calls.
- **Bug aliasing.**  Two bugs can masquerade as one; one bug can
  produce multiple symptoms.  Don't assume the first-found bug was
  the only one.
- **Inventing names not in the LaTeX.**  If your explanation uses
  terms (e.g. "σ-form", "π''-set", "T-fibre") that don't appear in
  `doc/tex/main.tex`, you're not yet anchored.  Stick to LaTeX
  variable names — `\psi`, `\statepath`, `\statepath_{lm}`, etc. —
  and the exact code identifiers they map to.
- **Quoting numbers without inspecting what they represent.**  "9
  forward paths" is empty unless you can list the 9 state paths and
  say what each one means.  Empirical aggregates need at least one
  concrete instance per claim.
- **Trusting the framework documentation OVER the algorithm body.**
  Algorithm preambles, comments, and prose can be wrong (especially
  if a Claude session wrote them).  When a preamble and the algorithm
  body disagree, the algorithm body is what the LaTeX says; the
  preamble is interpretation.  Suspect the preamble.
- **Skimming code/LaTeX instead of reading line by line with
  variable correspondence.**  This is hard, slow work and there is no
  shortcut for it.  Skimming produces wrong claims fast.

## Case study: σ-vs-statepath bug in AlignSubtreeRewindSplits (2026-05-30)

The bimodal-fixture chain bias was localized to a one-line TS-vs-LaTeX
discrepancy after weeks of misdirection.  Diagnostic methods that
worked, in order:

**1. One concrete proposal trace, end to end.**  Pick the bug channel
(`rootNode=C`, `orderedLeaves=[B, A]`) on the bimodal fixture.  Find a
seed (via a small search loop) where the chain at h=S3 samples a
non-σ-form phi at the DEG rewind iter AND reaches h'=S1.  Instrument
the rewind to print `history_prime` between iters.  Read the trace.

What this exposes: the input arguments to each helper at each iter,
the alignments in `history_prime`, the iter outcomes the chain
sampled.  Mismatched (history, path) pairs jump out.

**2. Line-by-line LaTeX-vs-TS comparison.**  Match each LaTeX algorithm
line to its TS implementation.  Specifically for `\alignsubtreerewind`:

| LaTeX (lines 2860-2890)                        | TS (`ts/mcmc.ts`)                |
|---                                             |---                               |
| `\For{splits in reverse} ...`                  | `for (let i = splits.length - 1; i >= 0; i--)` |
| `\statepath \gets \emptyset` (line 2868)       | `const postRebuildPaths = new BranchPaths(); ... initialize from sampledPaths` |
| `\splitandalign(..., \statepath_{ln}, ...)` (line 2873)  | `SplitAndAlign(..., postRebuildPaths.get(l, n)!, ...)` |
| `\splitandalignprob(..., \psi, ...)` (line 2874) | `logSplitAndAlignProbDecomposed(..., sampledPaths.get(l, n)!, ...)` |
| `\statepath \gets \statepath \cup \{...\}` (line 2876, 2882)  | `postRebuildPaths.set(...)` after each iter |

Each LaTeX variable name maps to a specific TS identifier.  Verify
every mapping.  The bug here was that `phi_ln` in TS pointed to
`splits[i].phi_ln` (= peel-time `\psi_{ln}`) where the LaTeX wants
`$\statepath_{ln}$` (= the accumulating value, just-sampled by prior
DEG iter).

**3. Targeted modification → re-measure.**  Once a discrepancy is
identified, modify ONE LINE in TS to match the LaTeX (the user
authorized this as diagnostic, not a fix-attempt).  Re-run the
quantitative measurement (in this case, the 5K-trial per-channel
forward/reverse multiplicity counts and the 20K-iter bias chain).
If the symptom is the bug, the measurement moves toward target.

The change here collapsed forward/reverse iter-tuple cardinality from
9/20 to 1/1 on the bug channel (= restored bijection), and reduced
the free-chain bias from 5.6× to 3.0× — strong but partial
verification.

**4. Restricted 2-state chain to isolate the relevant pair.**  When
the free-chain bias only partly improved, the question was: is the
residual bias still on (S1, S3), or has it moved to other pairs?
Run a chain that rejects every proposal whose destination is not in
{S1, S3}.  Measure the S3/S1 visit ratio vs target.

This is the SHARPEST possible isolation: the chain's dynamics on the
specific state pair, with all other transitions removed.  In this
case the restricted chain converged to target (bias 1.10× = noise),
proving the (S1, S3) channel itself is fixed.  Any residual is
elsewhere — likely Poisson noise on rare-state visits.

**5. σ-invariance per (rootNode, leaves) channel.**  For each
distinct (rootNode, leaves) channel that connects two states of
interest, measure `mean(rewindLogHR forward) + mean(rewindLogHR
reverse)`.  Under correct DB this sum is 0.  Before the fix, this
diagnostic showed +0.975 nat on the bug channel (= the principal
violator).  After the fix, all channels show 0.000 nat.

This gives a quantitative per-channel score that the bug is closed.

### General lessons from this bug

- Multiple agents going parallel with different abstract framings
  ("multiplicity", "T-fibre", "Q-marginal-vs-point") all missed it.
  The bug was in plain sight in the LaTeX text, but you had to read
  carefully and trust the algorithm body over the prose preamble.
- The user's repeated pushback for grounded, concrete analysis with
  LaTeX variable names was correct.  Abstract framings that don't
  tie back to specific code lines and LaTeX symbols should be treated
  as half-formed hypotheses, not findings.
- One concrete end-to-end proposal trace gave more information than
  several rounds of aggregate measurements.  When you can name a
  specific seed that reproduces the symptom, you can inspect every
  intermediate value.
- The "fix" was a one-line change.  The investigation to find it was
  long.  Plan for this asymmetry.
