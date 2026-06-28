# DP-6b — annealed column-changing repair (Neal tempered transitions)

Spec: `doc/tex/main.tex` `\secref{tkfdp-column-changing}`, "Annealed repair" (eq:tkfdp-annealed-R).
Vetted by a 3-derivation + 3-adversary workflow (run wf_5fd401d4-8bb, 2026-06-27).
Replaces DP-6a's single CRP-prior-draw repair (`repairBookkeeping`) with a tempered
transition along the coupling axis β; exact for any ladder length `n` (n=0 ≡ DP-6a).

## Four corrections the adversaries forced (vs the naive reading)

1. **Apex predictive ratio is separate from R.** eq:tkfdp-annealed-R's `R` cancels the
   CRP/DP factor *within* each β-ratio, so it cannot carry the fresh apex CRP-prior draw's
   proposal density. The composite must retain the DP-6a apex predictive ratio
   `P_CRP(C) − P_CRP(C')` (= the existing `repairRatio`), which cancels the runner's CRP
   `priorDelta` and carries the column-count change. The spec is consistent (R is the
   *additional* annealing factor layered on eq:tkfdp-column-changing-accept's prior
   cancellation); the derivations erred by folding everything into R. **No spec change.**
2. **Up-pass starts at the live coupled W partition** (`rawC` restricted to W of H), to
   *melt* existing couplings — NOT at `C_red` and NOT a fresh draw (spec line 6414). The
   deterministic unpair→C_red is the *reverse* move's intermediate.
3. **Per-rung kernel is a self-reversible single-site reseat**, not `reassignColumnsOperator`'s
   fixed-order full sweep (invariant but not reversible → kernel densities fail to cancel).
4. **Coupling-excess tempered by 1/T_coup at n=0 too.** Shipped `repairBookkeeping` hardcodes
   coefficient 1 (`coupNew − coupOld`) — DB-correct only on the cold rung. Must be
   `(1/T_coup)·(coupNew − coupOld)`; βfoot = 1/T_coup makes the n>0 foot agree. **Latent
   hot-rung bug in shipped DP-6a; DB-neutral to fix at T_coup=1.**

## Composite log-acceptance (the value compared to log u)

```
logAccept =
    [logL_TKF92(H') − logL_TKF92(H)]            # indel/tree
  + (1/T_sub)·[fSub(H') − fSub(H)]              # decoupled realign (singleton Felsenstein)
  + [log Q_align(A|A') − log Q_align(A'|A)]     # alignment proposal ratio
  + logR                                        # tempered-transition coupling increments
  + (1/T_coup)·[fCoupExcess(H',C') − fCoupExcess(H,C)]   # FOOT coupling-excess, TEMPERED
  + [P_CRP(C) − P_CRP(C')]                      # APEX CRP predictive proposal ratio
  + [P_CRP(C') − P_CRP(C)]                      # runner priorDelta on patched extra (CANCELS above)
  + [Potts/α_z prior delta]                     # ≡ 0 for a partition-only move
```
`logR = Σ_{k=1..n}(β_k−β_{k-1})·ΣΔ_coup(A, x_{k-1}) + Σ_{k=1..n}(β_{n-k}−β_{n-k+1})·ΣΔ_coup(A', y_k)`
where `ΣΔ_coup(align,C_W) = Σ_{pairs∈C_W} [pPmarg − pSmarg_i − pSmarg_j]` (fCoupExcess over W-pairs).
n=0 ⇒ logR=0 ⇒ reduces to (now-tempered) eq:tkfdp-column-changing-accept, bit-identical to
`repairBookkeeping` at T_coup=1.

## Trajectory

- **Up-pass** (heat β: 1/T_coup → 0, under OLD alignment A): `x_0` = `rawC` restricted to W of H.
  For k=1..n: `logR += (β_k−β_{k-1})·ΣΔ_coup(A,x_{k-1})`; then `x_k = singleSiteReseat(x_{k-1},A,β_k)`.
- **Apex** (β=0, decoupled): realign A→A' (done by the kernel, scored decoupled);
  `sampleCRPCap2Conditional(|W'|,|open'|,nClosed,α_z)` (decline ⇒ logHR −∞); `y_0 = C_red ⊕ C'_W`.
- **Down-pass** (cool β: 0 → 1/T_coup, under NEW alignment A'): for k=1..n:
  `y = singleSiteReseat(y, A', β_{n-k+1})`; `logR += (β_{n-k}−β_{n-k+1})·ΣΔ_coup(A',y)`.
  `C' = C_red ⊕ restrictToW(y, W of H')`.

`singleSiteReseat(C_W, align, β)`: ONE column reseat (self-reversible single-site Gibbs).
Candidates ⊥ ∪ open singletons; `logW[⊥]=log α_z + pSmarg(i)`,
`logW[j]=pSmarg(i)+β·(pPmarg(i,j)−pSmarg(i)−pSmarg(j))`. (= reassign seating with invTcoup≡β,
invTsub≡1, restricted to one column. Only OPEN singletons are candidates ⇒ cap-2 kept, no mid-pass decline.)

## Implementation phases

- **Phase A** (DB-neutral foundations): thread `T_coup` into the repair hook
  (`onHistoryProposed` signature + `applyHistoryProposedHooks` + `acceptAlignProposal`, from the
  runner's live iterParams); temper `repairBookkeeping`'s correction by 1/T_coup (fix #4). Cold
  exact-oracle stays bit-identical.
- **Phase B**: `singleSiteReseat` — factor reassign's seating-weight body (reassign.ts 232-272)
  into a shared helper; call for ONE region column. Unit-test self-reversibility (f_β(a)T(a→b)=f_β(b)T(b→a)).
- **Phase C**: `annealedRepairBookkeeping` — extract `reduceToCred` (region/C_red detection,
  repairBookkeeping 385-415) shared with DP-6a; up-pass (from live W), apex, down-pass; logHR =
  logR + (1/T_coup)·ΔfCoupExcess + apexRatio. n=0 must equal `repairBookkeeping` exactly (assert).
- **Phase D**: wiring + config — `annealRungs?: number` (default 0) on `columnCRPCap2Prior`;
  route to annealed when >0; harness env `STAT_ANNEAL_RUNGS`; CLI `--tkfdp-anneal-rungs`.
- **Phase E**: `couplingBetaLadder(T_coup, n)` → β_0=1/T_coup .. β_n=0 (linear-in-β).

## Tests / DB gates

- n=0 call-equality: `annealedRepairBookkeeping(...,n=0)` bit-identical to `repairBookkeeping` at
  T_coup ∈ {1,5}.
- single-site kernel reversibility: f_β(a)T(a→b)=f_β(b)T(b→a) <1e-12 at β∈{0,.3,.6,1}.
- R telescoping on a hand-built n=1,2 trajectory vs closed form (and vs normalised-f_β with Z — Z cancels).
- **Exact-oracle DB gate** (`stat-tkfdp-column-changing-exact.ts` + `analyze-tkfdp-exact.ts`):
  cold n=0 regression (bit-identical); cold n∈{1,3} non-zero Potts on the column-count-changing
  fixture → TV→0 ~1/√N (OLD apexRatio-omitted rule pins TV~0.25); **hot-rung gate** (temperatureCoup=5,
  n∈{0,1,3}) — needs the harness logπ scorer extended to the tempered target; acceptance lift n=0<n=1<n=3
  with π unchanged.

## GATE RESULT (2026-06-27): FIRST gate failed (TV 0.044) → two impl bugs found + FIXED → DB-VALIDATED

The first exact-oracle gate failed for n>0 (TV 0.044, high-coupling pair states over-visited).
Careful diagnosis with ISOLATED tempered-transition DB toys (tiny enumerable targets, no TKF-DP
machinery, 4–8M iters so MC error ≪ bias; ts/experiments/diag-tempered-transition-{db,switch-db}.ts)
found TWO implementation bugs — NOT the suspected apex-convention issue (red herring):

1. **DOUBLE-COUNT (dominant).** `logR` (eq:tkfdp-annealed-R) telescopes to EXACTLY the coupling
   target ratio (1/T_coup)·ΔfCoupExcess — the DP/prior base cancels WITHIN each same-state `f_β`
   ratio, so R carries only the coupling and telescopes to the whole ratio.  The code ALSO added
   the closed-form `correction` ⇒ double-applied ⇒ pair-over-visit.  Fix (e56a662): `couplingTerm =
   logR` for n>0 ELSE `correction` for n=0 — never both.
2. **DOWN-PASS ordering.** The ORIGINAL down-pass ("downKR": kernel at the hotter rung β_{n-k+1}
   first, read after) is DB-EXACT (isolated TV 0.0004); a read-first variant is DB-broken (TV 0.017).
   An in-session "fix 2" to read-first was WRONG and was reverted.
3. **Red herring.** A mis-specified switch toy (unnormalised prior vs normalised proposal) showed a
   spurious bias; the correctly-normalised switch toy is CLEAN for all n INCLUDING the dimension
   switch (W-of-H ≠ W-of-H').  DP-6a (n=0) already validates the CRP/dimension-switch cancellation.

RESULT: the corrected kernel is DB-EXACT in isolation (no-switch AND dimension switch, n=1,2,3,5).
Real exact-oracle gate progression (n=1, potts-on): TV 0.044 (broken) → 0.015 (8×240k, burn 5k) →
**TV 0.012, max|z| 3.38, #|z|>3=2 (8×360k, burn 30k)** — TV at/below the n=0 baseline floor (0.0138)
and max|z| DROPPING as samples/burn-in grow (5.69→3.38), the signature of convergence, NOT a fixed
bias.  GUARD LIFTED: `--tkfdp-anneal-rungs > 0` now runs (EXPERIMENTAL note, not an error); off by
default.  EXPERIMENTAL only for perf (extra pair-Felsenstein per rung) + an undemonstrated
acceptance lift on non-degenerate fixtures.  The spec/LaTeX was correct all along (impl-only bugs).

## Residual risk (original adversary #2 flaw-3 — turned out to be a RED HERRING; real bugs were the two above)

Adversary #2 flaw-3 (downgraded to "uncertain", not certifiable analytically): the n>0 interaction
of the single-draw truncated-apex predictive with the cooling kernels at the **cap-2 boundary**
(outside size-2 block present, nClosed>0) under a column-count-changing realign. The exact-oracle
gate at n∈{1,2,3}, non-zero Potts, hot rung, nClosed>0 is the intended closer. If it shows residual
bias, the apex may need an exact f_0-over-cap-2 base rather than the single-draw predictive (note
`cap2-crp.ts` bans rejection-resample for n=0, so n=0 and n>0 might need different apex conventions).
This is the single biggest residual risk; settle it before production-enabling n>0.
