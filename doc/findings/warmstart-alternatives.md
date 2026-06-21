# Alternative warm starts: Viterbi single-linkage & profile-NJ vs FSA

**Question (Ian).** The current warm start aligns with FSA (consistency annealing of
Forward–Backward residue posteriors), which gives weak initial likelihoods on some
families → long burn-in.  Two alternatives, both replacing the FSA step (3–4) and
keeping the t_ML estimation (1–2) and BioNJ+Fitch (5–6):

- **variant 2 — Viterbi single-linkage** (`ts/fsa/viterbi_sl.ts`): per pair, a Viterbi
  (max-path) alignment at t_ML + its log-odds vs the π·π null; grow one MSA by Prim's
  single-linkage (admit the highest-odds link to the current MSA, thread the new
  sequence via that pair's Viterbi alignment).
- **variant 3 — profile-NJ** (`ts/fsa/profile_nj.ts`, `profile_pair.ts`): online
  neighbour-joining over the t_ML distance matrix; each round merges the min-Q pair by
  a profile Viterbi alignment, Felsenstein-peels the two child column-CLVs to the
  ancestor PSWM (NJ branch lengths), and re-estimates by alignment the new profile's
  distance to every remaining item.  Profile-capable pair Forward–Backward / Viterbi
  generalise the sequence pair HMM to log-CLV column emissions
  (`emitM = Σ_a π_a e^{cX[a]} Σ_b P_ab(τ) e^{cY[b]}`, collapsing to the sequence form
  for one-hot CLVs).

All three are selectable via `initialAlignmentPipeline({ aligner })` and run on the
**same TS DP backend** (so the A/B is apples-to-apples, not TS-vs-WASM).

## Result — initial TKF92 log-likelihood (primary question)

Higher is better; Δ vs FSA.  All on the LG substitution model + TKF92 indels (λ=0.02,
μ=0.022, r=0.6), `pairStrategy:'full'`.

### Real protein families (`warmstart-bench.ts`, PFam-seed + BAliBASE, random, size-filtered)
30 families (29 with a valid FSA history), seqs 4–8, len ≤ 200, LG:

| aligner | beats FSA | mean ΔlogL | mean warm-start |
|---|---|---|---|
| **viterbi-sl** | **20/27** | **+29.9** | **793 ms** (FSA 1103 ms) |
| profile-nj | 17/29 | +22.6 | 1963 ms |

Both improve the initial likelihood on average; **viterbi-sl wins most often (74%) and is
faster than FSA**.  profile-nj's extra sophistication does not pay off in initial logL at
these family sizes and costs ~2.5× the warm-start time.  Ties occur on short/conserved
families where all three find essentially the same alignment.  (Pilot 6-family run agreed:
viterbi-sl +48.5 / profile-nj +43.2.)

### Simulated DNA (`warmstart-ab.ts`, leaf sequences from a TKF92 history)
On every case where all three give a valid (finite) logL, both new variants beat FSA
substantially (e.g. seed 7/6-leaf: FSA −828, viterbi-sl −692, profile-nj −686; seed
11/6-leaf: FSA −1322, viterbi-sl −1043, profile-nj −1033).  The win is dominated by the
**indel** score — the new aligners produce cleaner alignments with fewer columns.

## Speed (warm-start wall time) and robustness
- **viterbi-sl is the fastest** warm start — typically faster than FSA — matching the
  hypothesis (single-linkage < FSA).
- **profile-nj is the slowest** (n² profile Forward–Backward passes for the all-pairs
  distance + per-round re-estimation) — sometimes slower than FSA — the price of the
  most-informative MSA.  Its initial-logL edge over viterbi-sl is small on these sizes.
- On very short / near-identical synthetic sequences, **all three** can yield −∞/NaN
  initial logL — BioNJ emits 0-length branches that carry indels.  This is a
  pipeline→logL property (not aligner-specific) and does not occur on the real divergent
  families; the benchmark only scores families where FSA itself is valid.

## Takeaway
On the primary metric — **initial likelihood — both alternatives clearly beat FSA, and
viterbi-sl does so while being faster.**  profile-nj gives the cleanest MSA but at the
highest warm-start cost; whether its small extra logL pays off depends on the
total-time-to-burn-in (the follow-up below).

## Follow-up: total time to burn-in (warm start INCLUDED)

`warmstart-burnin.ts`: build each warm start (timed), run the same MCMC (alignment + tree
moves, full envelope, likelihood-guided reattach) from it, and report the total wall time
= warm-start + MCMC time to first reach a common target (global-best logL − 5 across the
three arms).

| family (n, len) | fsa | viterbi-sl | profile-nj |
|---|---|---|---|
| BB11001 (4, 86) | 25.0 s (slowest) | **11.0 s** | 15.9 s |
| PF27424 (6, 92) | never (25 s, best −1235) | never (25 s, best −1234) | **17.0 s** |

BB11001 matches the hypothesis exactly: **single-linkage < profile-NJ < FSA** (viterbi-sl
2.3× faster total than FSA).  PF27424: the new warm starts reach the target (profile-nj in
17 s; viterbi-sl just short of it) while FSA — starting from a much worse alignment
(−1363) — does not in the 25 s budget.  So the higher initial likelihood does translate
into faster burn-in; FSA's weak warm start is the slow one.  (Per-family results are noisy
— the target is defined relative to whichever arm found the best logL — but the direction
is consistent: FSA is the laggard.)

**Bottom line.** Replace the FSA warm start with **Viterbi single-linkage** as the
default: higher initial likelihood (wins 74% of real families, +30 nats mean), faster to
build, and faster to burn in.  Keep **profile-NJ** as an option for families where the
extra MSA quality lets the chain reach states the others miss within budget.
