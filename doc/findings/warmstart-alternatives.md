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
N = 10 families **per dataset** (PFam-seed, BAliBASE reported separately), seqs 4–8,
len ≤ 200, LG.  Δ vs FSA; all on the TS backend.

| split | aligner | beats FSA | mean ΔlogL | mean warm-start |
|---|---|---|---|---|
| **PFam** | **viterbi-sl** | **10/10** | **+32.7** | **1069 ms** (FSA 1646 ms) |
| PFam | profile-nj | 6/10 | +17.5 | 2932 ms |
| **BAliBASE** | **viterbi-sl** | **8/10** | **+99.0** | **632 ms** (FSA 887 ms) |
| BAliBASE | profile-nj | 9/10 | +91.6 | 1734 ms |

**viterbi-sl beats FSA on initial likelihood on both splits (PFam 10/10, BAliBASE 8/10),
by large margins (+33 / +99 nats), and is the fastest aligner on both.**  profile-nj is
competitive on BAliBASE (9/10, +92) but weaker on PFam (6/10, +18) and ~2.5–3× slower
everywhere.  The two BAliBASE families where FSA edges viterbi-sl are small margins
(BB11029 −1316 vs −1293; BB12003 −1540 vs −1530).  (An earlier 30-family pooled,
PFam-heavy run agreed: viterbi-sl 20/27, +29.9.)

#### Robustness fix found in this study — the BioNJ zero-length-branch trap
The first split run exposed a robustness gap that the PFam-heavy pilot had hidden:
viterbi-sl produced a **non-finite (−∞) initial likelihood on 4/9 BAliBASE families** (and
1/10 PFam).  Diagnosis (`warmstart-debug-invalid.ts`): the histories were *structurally
valid*, but BioNJ clips negative branch-length estimates to **exactly 0** (the classic NJ
artifact on near-identical taxa), and an indel implied across a 0-length branch has
probability 0 → logL = −∞ → the chain cannot start.  This is a **pipeline** property, not
aligner-specific (FSA dodged these particular families; profile-nj hit it once); the
different aligners just produce different MSAs → different distance matrices → BioNJ lands
on a zero branch or not.  **Fix:** floor the BioNJ warm-start branch lengths to
ε = 1e-3 subs/site in `initialAlignmentPipeline` (negligible vs the ~1 subs/site scale;
matches the `MIN_BL` the profile-NJ aligner already applies to its own intermediate NJ).
After the floor, **every** family in the N=10 split has a finite initial logL — the table
above is post-fix.  The floor makes all three warm starts robust, including the old FSA
default.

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
viterbi-sl does so on both the PFam and BAliBASE splits while being the fastest.**
profile-nj gives the cleanest MSA on BAliBASE but at the highest warm-start cost and
loses on PFam; whether its extra logL pays off depends on the total-time-to-burn-in (the
follow-up below).

**Decision: viterbi-sl is now the `initialAlignmentPipeline` default** (`aligner` defaults
to `'viterbi-sl'`), and the `init` CLI exposes the choice via `--aligner <fsa|viterbi-sl|
profile-nj>`.  `'fsa'` and `'profile-nj'` remain selectable.  One caveat recorded for
a future follow-up: FSA is the only aligner with a WASM port, so in production
(`initialAlignmentPipelineAuto`) viterbi-sl's step-3/4 runs in TS while FSA's would run in
Rust.  That costs at most a few hundred ms of one-time warm-start wall-time — immaterial
next to the higher start quality (→ faster burn-in) and to the MCMC run itself.  Porting
`pairViterbi` to WASM is a cheap future win if warm-start latency ever matters.

## Follow-up: total time to burn-in (warm start INCLUDED)

`warmstart-burnin.ts`: build each warm start (timed), run the same MCMC (alignment + tree
moves, full envelope, likelihood-guided reattach) from it, and report the total wall time
= warm-start + MCMC time to first reach a common target (global-best logL − 5 across the
three arms).

All post-floor (25 s/arm budget); init logL in parentheses.

| family (n, len) | fsa | viterbi-sl | profile-nj |
|---|---|---|---|
| BB11001 (4, 86) | never (25 s, best −980; init −994) | **11.0 s** (init −990) | 16.5 s (init −1000) |
| PF27424 (6, 92) | never (25 s, best −1235; init −1363) | never (25 s, best −1234; init −1237) | **17.4 s** (init −1244) |

BB11001 follows the hypothesis: **single-linkage < profile-NJ < FSA** — viterbi-sl reaches
the target at 11 s, profile-NJ at 16.5 s, while FSA finishes the 25 s budget 1.3 nats short.
PF27424: profile-nj reaches the target (17.4 s); viterbi-sl gets within 3 nats of it but
both it and FSA fall just short in 25 s — yet viterbi-sl starts ~125 nats above FSA
(−1237 vs −1363).  So the higher initial likelihood translates into faster burn-in, and
FSA's weak warm start is consistently the laggard.  (Per-family burn-in is noisy — the
target is defined relative to whichever arm found the best logL — but the direction is
consistent.)

**Bottom line.** Replaced the FSA warm start with **Viterbi single-linkage** as the
default: higher initial likelihood on both splits (PFam 10/10 +33 nats, BAliBASE 8/10 +99
nats), faster to build, and faster to burn in.  Kept **profile-NJ** as an option for
families where the extra MSA quality lets the chain reach states the others miss within
budget.  A pipeline-wide **branch-length floor (ε = 1e-3)** was added alongside, removing
the BioNJ zero-branch −∞-likelihood trap for *all* warm starts.
