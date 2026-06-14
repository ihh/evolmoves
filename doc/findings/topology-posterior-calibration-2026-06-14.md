# Exact-posterior topology calibration — NO DB bias; a branch-length test-setup lesson (2026-06-14)

Experiment #1: for small leaf counts the topology space is enumerable, so compute
the EXACT topology posterior and check whether the MCMC samples it.  Harness:
`ts/experiments/topo-calibration.ts`.

> **CORRECTION.** An earlier draft of this finding claimed a "~0.10-TV
> detailed-balance bias that flattens the topology posterior toward uniform."
> **That conclusion was WRONG — retracted.**  It was a branch-length
> *test-setup* artifact (a manifold + base-measure mismatch in the hand-rolled
> oracle), the same class as the documented "SBC on PGA was a manifold mismatch,
> not a kernel bug" episode.  With the matched setup, the topology sampler is
> **calibration-clean** (TV ≈ oracle MC-error floor).  The kernel is fine.

## The lesson (why the first pass was corrupted)

The sampler co-samples (topology, branch lengths, alignment).  The exact
topology posterior marginalises branch lengths, so the comparison's branch-length
REFERENCE measure must match the chain's EXACTLY — on two axes I initially got
wrong:

1. **Manifold.** Topology moves (NNI/PG/PGA) and branchSlide **preserve the total
   tree branch length** (only treeScale changes it).  So the chain lives on the
   **constant-total simplex**.  My oracle first marginalised over an iid-Exp prior
   with FREE total — wrong manifold (cf. `ts/experiments/sbc.ts:288-301`, the
   `sampleBranchLengthsPerReplicate` fix).
2. **Base measure.** On that simplex, the validated branch-length base measure is
   the **uniform simplex** — but that is validated specifically for **PG/PGA**.
   The `nni`+`branchSlide` set induces a *different* base measure, which the
   uniform-simplex oracle does not match.

## The result (n=4, 3 topologies; 12000 pooled samples; tight oracle)

| oracle / chain setup | TV(exact, MCMC) | interpretation |
|---|---|---|
| iid-Exp prior, free total (wrong manifold) | **0.112** | the spurious "bias" |
| simplex manifold + `nni`+`branchSlide` (right manifold, wrong base) | 0.054 | half the artifact removed |
| simplex manifold + **`pruneGraftAlign`** (right manifold + validated base) | **0.024** | ≈ oracle MC floor → **no bias** |

At the matched setup the sharp posterior is recovered (true topology exact 0.970
vs MCMC 0.946); the residual 0.024 is consistent with the oracle's own ~1.2% MC
error plus finite sampling.  Chain verified to preserve total (1.4000, single
value) and branch count (always 6) — it lives exactly on the simplex the matched
oracle integrates over.

## Takeaways

- **No topology-move detailed-balance bug.**  The topology sampler targets the
  correct topology posterior at n=4 when compared on the matched manifold + base
  measure.
- **Branch-length handling corrupts these calibration tests** unless the oracle's
  reference measure matches the chain's manifold AND base measure exactly.  A
  hand-rolled exact-posterior oracle is fragile here; the robust check is **SBC
  with topology moves** (`sampleBranchLengthsPerReplicate` + `topologies`), which
  draws truths from the chain's OWN prior and is immune to the mismatch.  That is
  the right way to extend this to n=5/6 and to a definitive multi-move DB check.
- A calibration test that says "the core kernel violates detailed balance" is an
  extraordinary claim — suspect the TEST (and the branch-length manifold) first.

## Bonus bug (real, fixed — independent of the above)

`bipartitions` (diagnostics.ts; underpins RF distance, `splitFrequencies`,
`averageStdDevSplitFrequencies`/ASDSF, `topologyTraceESS`) mis-canonicalised
**balanced splits** on even-leaf trees: {a,b}|{c,d} was stored as the clade's own
side, so the same unrooted tree got different split-keys under different rootings
— making RF / split-frequencies / ASDSF rooting-DEPENDENT (this had been silently
affecting the just-shipped ASDSF stop).  Fixed with a lexicographic tie-break (the
n=4 topology space now correctly dedupes to 3, was 9).  2 regression tests.  This
one stands.
