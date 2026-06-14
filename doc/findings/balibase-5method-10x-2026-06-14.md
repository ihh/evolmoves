# BAliBASE 5-method accuracy — 10× wall-clock campaign (2026-06-14)

Five-method accuracy comparison on the 10× wall-clock BAliBASE campaign
(`s3://evolmoves-results/balibase-campaign/20260613T231844Z/`). The cloud run
(`scripts/aws/balibase/run-campaign.sh`, `MCMC_MULT=10`) scored only three
methods inline; the warm-init and FSA-on-trace methods were scored **post-hoc,
locally** from the S3 artifacts (no extra cloud compute), via
`scripts/aws/balibase/summarize5.py`.

## Campaign characterisation (95 OK families)

The instance hit its 6 h cap with **95/218** families fully completed (OK) —
the giants ate the makespan (longest-first scheduling), so this is the easy-to-
medium half of BAliBASE, skewed toward RV40 (n=34) and RV20 (n=19).

- **Samples/family:** mean 152 ± 39 (min 45, max 268, median 153).
- **MCMC wall/family:** mean 7581 s (~2.1 h), max 20893 s (~5.8 h).
- **Stop reason:** `wallClock` for **all 95** — the alignment-ESS target (100)
  was never reached even at 10× budget. The chains remain **mixing-limited, not
  budget-limited**; 10× wall bought more samples, not convergence.

## The five methods

1. **MUSCLE** — progressive-alignment baseline (`muscle -align`).
2. **EM warm-init** — EvolMoves' sequence-annealing warm start
   (`evolmoves init`, top-K, modelled on FSA/AMAP). The MCMC *starting*
   alignment, a point estimate — scored here as a method in its own right.
3. **EM MCMC+TCS** — TCS-objective MEA consensus over the posterior trace
   (column-DAG decoder; maximises expected column recall).
4. **EM MCMC+SPS** — SPS-objective MEA consensus (maximises expected pair recall).
5. **EM MCMC+FSA** — FSA sequence-annealing run on the **trace-implied posterior
   pairwise residue-alignment marginals** (`consensus-alignment --method fsa`),
   i.e. FSA used as the MCMC consensus decoder.

All five scored with the campaign's own `score-msa` (full-length + core-blocks),
on the **matched subset** (all 95 OK families were fully scored by all 5 methods).

## Results — overall (n=95), mean recall

| method        | fSPS   | fTCS   | cSPS   | cTCS   |
|---------------|--------|--------|--------|--------|
| MUSCLE        | **0.7207** | **0.3103** | **0.8947** | **0.5714** |
| EM warm-init  | 0.5844 | 0.2950 | 0.7519 | 0.4127 |
| EM MCMC+TCS   | 0.5982 | 0.2721 | 0.7705 | 0.3788 |
| EM MCMC+SPS   | 0.6095 | 0.2676 | 0.7819 | 0.3780 |
| EM MCMC+FSA   | 0.5922 | 0.2816 | 0.7645 | 0.3689 |

(SPS = pair recall, TCS = column recall; f = full-length, c = core blocks.
Per-reference-set breakdown — RV11/12/20/30/40/50 — is in `summary5.txt`
alongside the run in S3.)

## What it says

1. **MUSCLE still leads on every aggregate metric** — and wins **fSPS (pair
   recall) on all 95/95 families**. This is the same model-ceiling result as the
   earlier 1× run: a single LG08+TKF92 posterior, mixing-limited, does not beat
   MUSCLE's heuristic on BAliBASE. 10× wall did not change the ranking.

2. **On column recall (fTCS), EvolMoves beats MUSCLE on 44/95 families** (MUSCLE
   best on 51). So the model isn't dominated everywhere — column-level structure
   is where the posterior is competitive, family by family.

3. **FSA-on-trace beats both MEA decoders on column recall.** Among the EvolMoves
   *MCMC-consensus* methods, fTCS ranks FSA (0.2816) > TCS-MEA (0.2721) >
   SPS-MEA (0.2676); per-family, FSA wins fTCS on 24 families vs TCS-MEA 6 /
   SPS-MEA 11 (EvolMoves-only tally). The user's question — "is FSA-on-trace a
   better consensus than MEA?" — answers **yes, for whole-column recovery**. The
   column-DAG MEA decoders trade column recall for pair recall; FSA on the
   posterior marginals recovers more intact columns.

4. **The MEA objectives behave as designed but mildly.** SPS-MEA gives the best
   EvolMoves pair recall (fSPS 0.6095, cSPS 0.7819); TCS-MEA does *not* lead on
   column recall here (FSA does). At ~150 mixing-limited samples the objective
   signal is weak.

5. **MCMC barely improves on its own warm-init.** Overall fSPS rises only
   ~0.01–0.02 from warm-init to the MEA consensuses, and on fTCS the MEA
   consensuses sit *below* warm-init (0.295) — warm-init has the best EvolMoves
   column recall of all (best-fTCS among EvolMoves on 54/95 families). FSA-on-
   trace (0.2816) recovers most of the column recall the MEA decoders lose,
   landing just under the warm start. Consistent with mixing-limited chains: the
   posterior-mean alignment is not yet improving on the point estimate.

## Why MCMC ≈ warm-init: the topology never mixed

Per-family ESS of the trace, measured directly (`topologyTraceESSGuarded` /
`alignmentTraceESS`; 42/95 families — the smaller/faster half completed before
this probe was stopped):

- mean **alignment**-ESS ≈ 55, mean **topology** (RF)-ESS ≈ 42 — and the gap is
  worse than the means show, because topology mixing is **bimodal**:
  - **32/42 — topology genuinely slower:** single-digit RF-ESS (e.g. BB12029
    tESS 2.2 at aESS 65; BB11018 3.0/79) while the alignment sits at 40–90.
  - **10/42 — frozen:** the chain visited **one** topology, so the RF-distance
    trace is constant and the *raw* `topologyTraceESS` returns N (= n samples),
    masquerading as "converged". `topologyTraceESSGuarded` flags these as
    `frozen` rather than reporting the artifact.
  - **0/42 — topology genuinely mixing well.**

So at these (mixing-limited, all-`wallClock`) budgets the posterior consensus is
formed over a near-fixed tree → the consensus ≈ the warm-init point estimate,
which is exactly the row-5 observation above. The lever is the **sampler**
(replica exchange — now wired, with the adaptive ladder + per-rung adaptive
weights), not the consensus decoder or the wall-clock budget.

Note also that **single-chain topology ESS is the wrong auto-stop target**: you
would run forever on the genuine-slow half and stop instantly (falsely
"converged") on the frozen half. The proper convergence gate is **ASDSF across
≥2 independent chains** — now the DEFAULT hands-free stop (`evolmoves mcmc
--auto`, `ts/multichain-mcmc.ts`): it stops only when the chains *agree* on the
split posterior (ASDSF < 0.01), which is robust to freezing (two chains frozen
on the same tree → ASDSF 0 = converged; on different trees → ASDSF large = keep
going). The old single-chain alignment/logL-ESS stop is opt-in via
`--target-ess`.

## Caveats

- **Partial benchmark (95/218).** The completed half skews easy/medium; the hard
  giants (which most stress the model) are under-represented. Not comparable to a
  full-BAliBASE MUSCLE number.
- **Mixing-limited, not converged** (all `wallClock`). These are lower bounds on
  what the model+sampler can do at convergence, not its ceiling.
- **Single model (LG08 + fixed TKF92).** No +Γ, no GTR, no per-column rates.
- Margins ≤ 0.01 are ties at this n.

## Reproduce (local, from S3 artifacts)

```bash
B=s3://evolmoves-results/balibase-campaign/20260613T231844Z
aws s3 cp "$B/results.d/" rd/ --recursive --profile tkf-gpu          # 3-method scores
aws s3 cp "$B/warm/"      warm/ --recursive --profile tkf-gpu        # warm-init MSAs
aws s3 cp "$B/traces/"    traces/ --recursive --profile tkf-gpu      # posterior traces
# header + rows -> results3.tsv ; score warm/<F>.stk and (consensus-alignment
# --method fsa on traces/<F>) vs bench1.0/bali3/ref/<F> -> warm.scores, fsa.scores
python3 scripts/aws/balibase/summarize5.py results3.tsv warm.scores fsa.scores
```

Refs: `~/bio-datasets/data/bench1.0/bali3/{in,ref}/`. Score files + `results5.tsv`
+ `summary5.txt` uploaded to the run prefix under `analysis5/`.
