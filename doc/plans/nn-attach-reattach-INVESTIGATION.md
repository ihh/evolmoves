# Axis C — reattachment-location / mixing investigation (PARKED 2026-07-09)

**Status:** PARKED. This was `tree-mp-framework.md` §0 (the reattach-move / mixing state-of-play +
the E-A…E-E worklist). The neural-kernel program has refocused onto axis A (move-type proposal;
`nn-movetype-policy.md`). This worklist is kept intact and resumable — the reattachment default is
the carried-CLV surrogate; the neural attachment residual seam is quarantined under `ts/nn/attach/`.
Resume here if returning to neural reattachment scoring (axis C).

---

## 0. STATE OF PLAY + HANDOFF (2026-07-04) — read this first

**We are pausing here (Ian taking a breather). Nothing below is building yet.** This section is the single
discoverable entry point for whoever picks the branch up. The neural-framework design (§1–§8) is intact and
unchanged; what follows is where the *reattach-move / mixing* thread actually stands and what the next
experiment is — reconciled with the pre-existing production diagnostics, NOT just this session's synthetic runs.

### 0.1 Honest status — four controls, all consistent, none conclusive
This stage is **not decisively mapped**; we have poked in a few directions and they agree, that is all:
1. **Firewall control** (`_stat_nn_control_firewall.test.ts`) — selection weighting cannot move the stationary
   law (DB-safe, Extension-I). Real, and load-bearing for any learned scorer.
2. **Linear-on-geometry residual ≈ base** once trained on-policy with reward `[1,0,0]` — no headroom in the
   local likelihood axis (matches [[nn-kernel-signal-thesis]]).
3. **E1 null** (`ts/experiments/nn-oracle-mixing.ts`) — a *toward-truth* selection oracle barely moves reattach
   acceptance (16.9→14.6 %) or meanRF-to-truth. Selection is not the acceptance bottleneck.
4. **Realign decomposition** (run `bqv6rh5gk`, 2026-07-04) — **PG ≈ PGA (~16 % both)**: turning the alignment
   resample OFF barely changes acceptance, so the alignment is not the cap on the synthetic fixture either.

### 0.2 The mechanism: sSubst is a scoring↔proposing PROTOCOL MISMATCH
`sSubst` (`scoreCarriedEdgeSub`, `mcmc-runner.ts:553`) is the carried-homology **substitution-only** log-lik of
the *no-realign* regraft, evaluated at the branch **MIDPOINT** (`0.5·lLn`) with the **inherited** pendant. But
the default proposal attaches at a **random** offset (`l_lm = rng()·lTarget`, `mcmc-runner.ts:1788`) with the
inherited pendant (`:1789`). The scored config ≠ the proposed config — so feeding `sSubst` straight in gives
~16 %, not ~100 %. This is a proposal-design mismatch, **not** a training bug. Ian's two fixes to approach 100 %:
(a) **score and propose with the same attachment protocol** (and the *full* factors, not substitution-only);
(b) **propose staying** — a Metropolized-Gibbs / MTM over `{stay ∪ candidates}` self-transitions when the
current config is best, which is what lets acceptance climb.

### 0.3 RECONCILIATION — the branch-length kernel ALREADY EXISTS (corrects "offset is the cap")
The earlier "the random offset is the killer" framing was **under-resolved**: the E1/decomposition harnesses ran
the **weak default path** (random offset + inherited pendant) — they never set `pendantTries`. That path is
exactly the #103 "random split" regime. The lever ranking was already established by the production-faithful
`ts/experiments/branchlen-spr-diagnostic.ts` (#103, BB12029, fast-LL drift = 0):

| scope | Δ vs H0(opt) | recovers |
|---|---|---|
| random split (`ℓ_lm=u·ℓ_ln`, `ℓ_mx=ℓ_jx`) | −21.7 | — |
| offset only (best `u`) | −20.4 | **+1.3 — offset is NOT the lever** |
| **+ pendant `ℓ_mx`** | **+11.0** | **+31 — the pendant IS the lever** |
| local-3 (`ℓ_lm,ℓ_mn,ℓ_mx` free) | +23.2 | +12 more |
| all branches | +35.7 | +13 more (later branch-slides do this) |

The offset+pendant MTM is **already spec'd, implemented, and CLI-wired**: `\spraPendantMTM` (`main.tex:4117`) —
a K-try Liu–Liang–Wong MTM over (offset, pendant) pairs with the `w_z` augmented-target form; `reattachMtm`
pendant path in `mcmc-runner.ts` (~`:2098–2199`); CLI `--pendant-tries <K>` (default 4), `--pendant-rate <r>`.
See [[regraft-branchlen-bottleneck]]. **So the "kernel that proposes branch lengths (midpoint, pendant)" Ian
asked about is mostly already built** — the residual `~−12` nats is INDEL-driven (the re-threaded alignment
hasn't relaxed to the new topology).

### 0.4 Next-step map (the actual worklist when we resume)
- **E-A — benchmark the existing pendant MTM on a HEADROOM fixture.** It was never enabled in the mixing
  harnesses. Turn on `pendantTries` and measure reattach acceptance + topology-ESS vs the random-offset /
  inherited-pendant default, paired seeds, CPU-isolated ([[timed-ab-needs-cpu-isolation]]). Ladder:
  random-split → offset-only → +pendant → local-3, mirroring the #103 nat table but on ACCEPTANCE / ESS. Does
  it lift acceptance out of the ~16 % regime?
- **E-B — DB gate for `\spraPendantMTM` (MISSING, blocking).** No `_stat_*_db` test exercises the pendant MTM
  today. It is spec'd+shipped+CLI-wired but never DB-validated — a real gap. Reason the LLW `w_z` reversibility
  first, add a flux/DB backstop ([[reason-dont-experiment-for-db]]). This blocks trusting any E-A number.
- **E-C — Gibbs-consistency + "propose staying" (Ian's refinement, §0.2).** The current MTM neither includes a
  "stay" candidate nor selects against the full-factor target of the exact proposed config. Test whether closing
  both gaps takes acceptance toward ~100 % (LaTeX-first amendment on top of §spraPendantMTM).
- **E-D — the indel-barrier residual (~−12 nats).** Even at MLE branch lengths the hardest families keep an
  indel deficit. Named relief: mild indel tempering on topology moves, or pairing with the realign-marginal.
- **E-E — ONLY THEN the neural question.** Does a learned kernel add anything on top of a Gibbs-optimal
  pendant / local-3 move? Per [[nn-kernel-signal-thesis]] the winnable axes are long-horizon strategy + the
  move-DISTRIBUTION head, not reproducing the local likelihood. §1–§8 + the reproduce-`sSubst` line are the
  substrate for E-E; the branch-length move is the more immediate, likelihood-grounded lever, and it's mostly
  already built.
- **Mode-2 analog (named):** offset/pendant have node-height/stem-time equivalents in `--time-tree`; the
  time-valid slide MTM (`doc/proposals/f3-timevalid-slide-mtm.md`) is the seam. A pendant-time resample is the
  Mode-2 version of E-A.

### 0.5 Pointers
- **Move code:** `mcmc-runner.ts` — random default path `:1788–1789`; `\spraPendantMTM` pendant MTM `~:2098–2199`;
  `sSubst` `scoreCarriedEdgeSub` `:553`; likelihood-weighted selection `:582+`.
- **Spec:** `main.tex` §spraPendantMTM (`:4117`). **Diagnostic:** `ts/experiments/branchlen-spr-diagnostic.ts`
  (#103, the lever table). **Mixing harnesses:** `nn-oracle-mixing.ts` (E1), `nn-measure.ts` (A/B).
- **Findings (numbers):** `doc/findings/nn-residual-measurement-2026-07-03.md` (2026-07-04 update).
- **Memory:** [[regraft-branchlen-bottleneck]], [[nn-kernel-signal-thesis]], [[nn-kernel-status]],
  [[reason-dont-experiment-for-db]], [[timed-ab-needs-cpu-isolation]].

