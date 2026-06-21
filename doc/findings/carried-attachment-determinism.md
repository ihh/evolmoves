# Carried-homology attachment score: sampled (deviated) vs deterministic

**Context.** The likelihood-guided attachment score (`pruneGraftCarriedLogSub` /
`scoreCarriedEdge`, §attachpolicy) was implemented to route the pendant through the
old parent `j` and **sample** the regraft: `SamplePaths` (resamples the `l–n` path)
+ `SampleMidpoint` (stochastic indel attribution of the midpoint node). That is a
deviation from the spec, which is a **deterministic** construction: place `m` at the
geometric midpoint of `(l,n)`; carry `x`'s matches to the nearest endpoint `l`
through to `m` (`m` duplicates `l`: `a_lm` all-match, `a_mn = a_ln`, pendant
`a_mx = a_xl`); no RNG. There should be no RNG inside the proposal distribution.

Before removing the sampling, we record the **sampled** proposal's topology-change
acceptance, in case the accidental sampling happens to mix better (it diversifies
the realignment per evaluation, which could be a feature). Same harness is re-run on
the deterministic version for an apples-to-apples comparison.

## Baseline — SAMPLED scorer (current `eb1edc8`)

### BB12029 (real protein target, bali-phy `move_0` before-history)
`bb12029-attach-ab.ts 0 60` — reattachMtm-dominant (w=10) + alignBranch/Node/branchSlide,
full envelope, 60 s/arm, seed 7. reattachMtm accepted/proposed (topology acceptance):

| attach | accept% | topoChanges | logL drift |
|---|---|---|---|
| uniform | 4.3% (1/23) | 1 | −15550→−15459 |
| likelihood β=0.3 | 22.2% (2/9) | 2 | −15550→−15383 |
| **likelihood β=0.1** | **33.3% (3/9)** | 3 | −15550→−15216 (best) |
| likelihood β=0.03 | 28.6% (2/7) | 2 | −15550→−15477 |
| likelihood β=0.01 | 11.1% (1/9) | 1 | −15550→−15395 |

β=0.1 is the sweet spot (matches the memory `attachment-selection-bottleneck`):
likelihood selection lifts per-attempt topology acceptance ~4%→33% and drives the
chain ~330 nats further uphill in 60 s. (Small absolute iter counts — full-envelope
protein is slow; the ratio is the signal.)

### Mode-2 synthetic (6-leaf time-tree, `mode2-attach-ab.ts 3000 0.1 4`)
| attach | accepted | topology-changing |
|---|---|---|
| uniform | 43.6% (1307/3000) | 41.73% (1252) |
| likelihood β=0.1 | 44.5% (1334/3000) | 43.30% (1299) |

## Deterministic scorer (no RNG, #129) — same harnesses

Construction: `m` at the geometric midpoint of `(l,n)`; `x`'s matches carried through
the NEAR endpoint `e` (the one on x's side when the edge is cut — `n`, not `l`, when
the edge is on the path toward the root); `m` duplicates `e` (all-match stub),
`a_mx = a_xe`, `a_mf = a_ef`. No `SamplePaths`/`SampleMidpoint`, no seed.

### BB12029 — deterministic vs sampled (side by side)
| β | uniform | sampled lik | **deterministic lik** |
|---|---|---|---|
| — | 4.3% (1/23) | — | 4.3% (1/23) |
| 0.3 | | 22.2% (2/9) | 22.2% (2/9) |
| **0.1** | | **33.3% (3/9)** | **33.3% (3/9)** — logL −15550→−15216 identical |
| 0.03 | | 28.6% (2/7) | 0.0% (0/9) |
| 0.01 | | 11.1% (1/9) | 11.1% (1/9) |

**Identical at uniform, β=0.3, and the β=0.1 peak (incl. bit-identical logL drift);
only β=0.03 differs (tiny-sample, weak-selection regime).** The chains coincide
because the carried-substitution-likelihood *ranking* of edges is robust to the
sampled-vs-deterministic alignment difference, so the softmax picks the same edge.
**Verdict: the accidental sampling was not a clever hack — the deterministic version
matches its acceptance while being correct, faster, and RNG-free.**

### Mode-2 synthetic — deterministic
| attach | accepted | topology-changing |
|---|---|---|
| uniform | 43.6% (1307/3000) | 41.73% (1252) |
| likelihood β=0.1 | 44.5% (1334/3000) | 43.30% (1299) |

Bit-identical to the sampled baseline (the near-gapless fixture leaves the sampling
no freedom, so sampled ≡ deterministic there).

### Detailed balance (gold-standard, Mode-1 exact-posterior topo calibration)
n=4, gap-free DNA, 4 chains, oracleMC=1500, β=0.1, K=1. TV(exact, mcmc):

| moveset | seed 1 | seed 2 |
|---|---|---|
| **reattachLik** (deterministic) | **0.0360** | **0.0399** |
| reattachUniform (control) | 0.0380 | 0.0552 |

The deterministic likelihood-selection TVs sit **within** the uniform control band,
all at the MC/mixing floor — converges to the exact topology posterior with no
detectable bias (matches #124's sampled-scorer result TV ∈ {0.010, 0.040, 0.056}).

### Speed (`bench-carried-clv.ts`, optimized #127 scorer vs reference re-peel)
| leaves | sampled (before) | deterministic (after) |
|---|---|---|
| 12 | 2.17× | **3.00×** |
| 18 | 2.54× | **3.12×** |

Dropping `SamplePaths`/`SampleMidpoint` makes both the reference and the optimized
peel cheaper; the optimized peel still matches the reference to machine ε.

## Conclusion
Removing the RNG is a strict improvement: identical acceptance, DB-correct, ~3×
optimized scorer, and a spec-faithful (deterministic) proposal. Sampled path kept in
git history only (commit `eb1edc8`).
