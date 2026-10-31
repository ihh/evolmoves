# MixDom `mixdomExchGibbs` — a 1-ULP exch-slot residual traced to the exch RE-EXTRACTION round-trip (2026-10-01)

## Status: ROOT-CAUSED — the exch move reads the "current exch" via a lossy Q round-trip, not the raw slot

The MixDom training chain (`--sample-mixdom` + training, §A0, task #81) was trajectory-bit-identical to
`runMCMC {mixdomTrainTarget}` (0 selection/accept mismatches, final MSA/ψ/BL/freq/indel/ν/κ bit-identical)
EXCEPT a **7.1e-15 logHR residual + 4.4e-16 (2-ULP) final exch-slot residual isolated to the exch move
(`mt=90`), PROTEIN ONLY** (DNA 0.00e+0). First-diverge iter 50 (protein-6) / 48 (protein-8).

## Exhaustive isolation (every component bit-identical EXCEPT the stored exch)

Per the canary rule, each candidate was eliminated to 0.00e+0:
- **cond (shape, rate)** fed to the gamma sampler: engine vs TS computed on the exact entering state —
  **nDiff=0/190, maxΔ=0.00e+0** (incl. `pi` = `getEqmProbs()` = raw freq, Δ=0).
- **E-step `nij`/`ti`/`rootOcc`/`domainMass`** (`holmes_rubin_mixdom_estep`) on the captured chain states —
  **maxTiΔ=maxNijΔ=0.00e+0** (the gamma / FB / eigensolve / branch-propagator all match; TS `symEig`
  already routes through the engine's WASM nalgebra via `symeig-wasm.ts`).
- **The gamma sampler** `sample_gamma_block` vs TS `sampleGamma` over a shape×rate×seed grid incl. large
  protein shapes (1…200) — **worst Δ=0.00e+0**.
- **The rng stream** at the exch move — the first 15 draws engine-clone vs TS-op-wrapped — **all bit-identical**
  (MT19937 lockstep; accMismatch=0, so selection + accepts never desync).

With cond + sampler + rng all bit-identical, the resampled block MUST be bit-identical — yet the stored
exch slot diverged. The contradiction resolved at the slot READ.

## Root cause — TS re-extracts exch from the built Q (`extractExchFlat`), a 1-ULP round-trip

`MixDomExchOperator.propose` (`ts/substmodels/mixdom-train.ts`) takes the "current exchangeabilities" as

```
const exFull = mixDomSlotsFromParams(stCur.params).exchangeabilities;   // ndom·nExch
```

`mixDomSlotsFromParams` calls `extractExchFlat(dom.rateMatrix)` = `M[a][b] / π[b]`. But `dom.rateMatrix` was
built by `buildGtrRateMatrix(S, π, …, normalize=false)` as `M[a][b] = S·π[b]`. So the extracted value is

```
S' = (S · π[b]) / π[b]   ≈ S  ± 1 ULP   (the multiply-then-divide does NOT round-trip exactly)
```

`extractExchFlat(buildGtrRateMatrix(e, f))` differs from raw `e` in **19/190** elements (protein, maxΔ≈8.7e-19);
`rt[0]=0.0036712340747097633` vs raw `e[0]=0.0036712340747097638`. **DNA (A=4) round-trips cleanly for its
specific values ⇒ 0.00e+0; protein (A=20) does not.**

The move then writes `exNew = exFull.slice()` (ALL domains, round-tripped) with only domain `d`'s `blk`
elements overwritten by fresh gamma draws, and patches that as the new slot. So **every accepted exch move
round-trips the ENTIRE exch slot (all domains) through the built Q**, and `newPrior = sumPrior(proposed)`
scores the round-tripped slot.

The engine's exch arm used the **raw** stored exch (`md.params.domains[d].exch.clone()`) and wrote only
domain `d` back — so after the first accepted exch move the engine's slot (raw) and TS's slot (round-tripped)
diverged by 1 ULP, compounding over the chain and surfacing in `−Σexch` (the param-prior, derivative −1) as
the 7.1e-15 logHR near-cancellation against the conjugate `gammaBlockLogQ`.

## The fix (rust/src/engine.rs exch arm, mt=90)

Match TS's `mixDomSlotsFromParams → extractExchFlat`: in the exch move, read the current exch as
`extractExchFlat(build_gtr_q(stored_exch_dd, freq_dd))` = `Q[i·A+j]/freq[j]` per pair, for the op/cond
(`dom_exch_cur`) AND, on the proposed state scored by `new_prior`, for ALL domains (domain `d` additionally
carries the resampled `blk`). The E-step (`per_cur`) still runs on the pre-round-trip current slot (TS
`stCur` = eStep on the current slot), so cond is unchanged. On reject, revert every domain's exch to the
pre-move snapshot (TS keeps the old slot on reject; it only patches `exNew` on accept).

DNA stays 0.00e+0 (its values round-trip exactly); protein drives to 0.00e+0 (gate §A0-MixDom-B/2).

## ★ Follow-up (2026-10-31) — the SAME round-trip in the OTHER direction, on the PLAIN `--mixdom` path

This document covers the **sampled** path (`--sample-mixdom`), where TS genuinely round-trips and the engine
had to be taught to. The **plain** `--mixdom` path is the mirror image: TS sets no `mixdom.*` slot, so
`mixDomParamsFromSlots` returns `base` unchanged and TS evaluates the RAW `Q[a][b] = sExch[a][b]·pi[b]` in
one multiplication — while `rust/src/models/mixdom_d3f1.rs`'s wire was pushing the round-trip there too,
for 181-of-200 divergent trace rows (up to 16 ULP). Fixed by making the wire's `exch` encoding PER-PATH.
See `doc/findings/rust-port-mixdom-exch-roundtrip-2026-10-31.md`.

So the `exch` encoding is NOT a single project-wide convention: **it is whatever the TS producer on that
code path evaluates**, and the two producers differ by 1 ULP on 57 of 1140 d3f1 off-diagonals.
