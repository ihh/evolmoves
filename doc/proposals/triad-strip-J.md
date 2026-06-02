# Proposal: completely excise the J state from LaTeX and code

## Motivation

The 6-state TKF92 conditional pair HMM with J was a slightly better proposal
density than the 5-state joint pair HMM (better matches the GGI-like target
distribution that allows nested/overlapping indels across branches via cond-pair
HMM re-parsing of fragment boundaries), at the cost of significantly more code
and DP overhead (sJ/Dj states in the triad, smideToCondPair conversion, J/I
guards, J/I-aware SplitTriadPath/ComposeTriadPath, etc.).

User judgment: the DP speedup and code simplification outweigh the proposal-
match cost on nested-indel proposals. The 13-state TKF91-base + boundary-
preserving r-correction triad is the chosen proposal.

This is a **complete excision**. The J state, sJ/Dj triad states, the 6-state
conditional pair HMM, and all SMIDE→SMIDEJ converters should not appear
anywhere in code or LaTeX after this change.

## Survey of J references in `doc/tex/main.tex`

Macros (lines 278, 280-281):
```
\newcommand\jmp{{\tt J}}
\newcommand\stajmp{{\tt sJ}}
\newcommand\deljmp{{\tt Dj}}
```
→ remove `\jmp`, `\stajmp`, `\deljmp`; add `\newcommand\stains{{\tt sI}}`.

§"TKF92 conditional pair HMM transition matrix" (`\seclabel{tkfcondmatrix}`,
lines 1613-1645): the entire 6-state cond pair HMM transition matrix section
including its derivation paragraph. → **delete in full**.

§"TKF92 conditional pair HMM" (line ~1646-1673, including its state list,
emission table, state-type list, structural-zeros + 5-state-recovery
paragraphs): the entire 6-state cond pair HMM definition. → **delete in
full**, including the "Recovery of the 5-state Pair HMM" paragraph (since
there is no longer a 6-state form to recover from).

"Note: TKF91 hidden inside TKF92" paragraph (line 1675): user requested
deletion. → **delete in full**.

§"TKF92 triad HMM" (lines ~1677-1790): rewrite as described in §"New triad
construction" below.

§"Single sequence HMM adapter" (lines 2073-2150): the adapter references the
6-state cond pair HMM and the J-aware decomposition. Each `\jmp`, `\stajmp`,
`\deljmp` reference needs to be removed; the adapter algorithm needs to
reflect the 13-state triad.

§"Marginal likelihood DP" (lines 3266+): currently calls `\condpairhmm`. →
replace with calls to `\jointpairhmm` (computing P(desc|anc) via stochastic
traceback on the joint pair HMM is equivalent for sample purposes; for the
marginal likelihood DP we use the joint pair HMM and divide by the singlet
contribution, or equivalently compute via the joint × joint / singlet
decomposition).

Helpers:
- `\splittriadpathtojointcondpaths` (a 6-state-aware split): replace with a
  5-state-symmetric variant that takes a 13-state triad path and returns
  two SMIDE state paths.
- `\composetriadpathfromjointcondpaths` (a 6-state-aware compose): same
  treatment.

## New section structure (§3.6.1 — §3.6.10)

The user's prescription, applied in full:

| § | Title | Status |
|---|---|---|
| 3.6.1 | TKF91 model transition probabilities | KEEP (already exists) |
| 3.6.2 | The TKF91 equilibrium length distribution | NEW |
| 3.6.3 | The TKF91 joint pair HMM transition matrix | NEW — `\tkfNineOneJointPairMatrix` (or similar) |
| 3.6.4 | The TKF91 conditional WFST transition matrix | NEW — `\tkfNineOneCondPairMatrix` (and ensure WFST is formally defined somewhere) |
| 3.6.5 | The TKF92 equilibrium length distribution | KEEP |
| 3.6.6 | The TKF92 joint pair HMM transition matrix | KEEP, but rename `\jointpairmatrix` → `\tkfNineTwoJointPairMatrix` for symmetry |
| 3.6.7 | The TKF92 joint pair HMM | KEEP, but rename `\jointpairhmm` → `\tkfNineTwoJointPairHMM` |
| 3.6.8 | The TKF91 triad HMM | NEW (first part of current "TKF92 triad HMM" section, up to "Note on sJ/Dj"; text updated to clarify it's TKF91-based: built from `\tkfNineOneJointPairMatrix × \tkfNineOneCondPairMatrix`) |
| 3.6.9 | The TKF92 triad HMM | NEW (gives the r-correction recipe and the HMM boilerplate `\Phi, \Omega, {\bf y}` etc. that used to be in the current §"The TKF92 joint pair HMM" / triad combined section) |
| 3.6.10 | Triad gap subgraph as a Pair HMM | KEEP (user flagged the section as verbose / not matching algorithm style of the rest; recorded as future tidy-up, not done in this refactor) |

The "Note on the sJ and Dj states" paragraph (current line 1762) is
**deleted in full**.

The "Note: TKF91 hidden inside TKF92" paragraph (current line 1675) is
**deleted in full**.

The current §"TKF92 conditional pair HMM transition matrix" and §"TKF92
conditional pair HMM" sections (lines ~1613-1673) are **deleted in full**:
the 6-state TKF92 conditional pair HMM goes away as a LaTeX object.

### Step 1 — TKF91 triad (§3.6.8)

Define the **TKF91 triad HMM** as the product:

```
TKF91TriadHMM(λ, μ, Q, π, ℓ_1, ℓ_2)
  = TKF91JointPairHMM(λ, μ, Q, π, ℓ_1)
  × TKF91CondPairHMM(λ, μ, Q, π, ℓ_2)
```

handled by the triad-product rules in lines 1707-1738 of the current
LaTeX (the Y/Z update rules), restricted to 5-state Y and 5-state Z with
no J to worry about.

State set (13 states):
```
\states = { SS, sI, MM, mI, MD, IM, iI, ID, Ds, Dm, Di, Dd, EE }
```

Transition matrix: 13×13 product table, entries `t(XY, X'Y') = ty(X→X') ·
tz(Y→Y')` where `ty, tz` are TKF91 single-branch transitions.

### Step 2 — TKF92 boundary-preserving r-correction (§3.6.9)

Apply uniformly to triad transitions:
- **Self-loop**: `t(XY, XY) ← r + (1−r) · t(XY, XY)` for every triad state
  XY with a non-zero TKF91 self-loop weight.
- **Off-diagonal**: `t(XY, X'Y') ← (1−r) · t(XY, X'Y')` for X'Y' ≠ XY.

This preserves row stochasticity (sum of outgoing = 1) and is mathematically
identical in structure to how `TKF92JointPairHMM` is constructed from TKF91-
shape transitions at `ts/tkf.ts:156-167`.

§3.6.9 also carries the standard HMM-boilerplate (`\Phi`, `\Omega`, `{\bf y}`,
`\statetype`, etc.) for the TKF92 triad, ported from the current
"TKF92 triad HMM" section's end matter.

**Model trade-off note** (record in the LaTeX, in §3.6.9): the resulting
13-state TKF92 triad is *boundary-preserving* — fragment boundaries on the
first branch are preserved into the second branch. This makes the triad a
slightly less-faithful proposal density relative to `makeTKFLogLikelihood`,
which (correctly, for the GGI target model that TKF92 approximates) treats
each branch as an independent TKF92 process whose conditional HMM re-parses
fragment boundaries. Nested or overlapping indel events across the two
branches that the target allows will be slightly disfavoured by the
13-state triad proposal. The DP speedup and code simplification justify
the trade-off.

### Macro renames + new macros

New:
- `\stains` = `sI` (replaces `\stajmp = sJ`).
- `\tkfNineOneJointPairMatrix`, `\tkfNineOneJointPairHMM` (or similar
  naming convention; final choice up to LaTeX style) — TKF91 joint pair
  HMM and its transition matrix.
- `\tkfNineOneCondPairMatrix` — TKF91 conditional pair HMM transition
  matrix.
- A formal definition of "WFST" somewhere accessible (suggest §"Notation"
  / very early in the document).

Renames:
- `\jointpairmatrix` → `\tkfNineTwoJointPairMatrix`
- `\jointpairhmm` → `\tkfNineTwoJointPairHMM`
- (Optional: provide deprecated-alias macros pointing at the new names
  during the transition.)

Deletions:
- `\jmp` (the J pair-HMM state symbol)
- `\stajmp` (the sJ triad state)
- `\deljmp` (the Dj triad state)
- `\condpairhmm`, `\condpairmatrix` (and all their consumers in the
  prose — replaced by the triad construction at §3.6.8-9)
- `\regularizedsinglet` and `tkf92RegularizedSingletLogProb` references
  (the regularized form was the 5-state lump of the 6-state cond; with
  the 6-state form gone, there's no "regularized" alternative to
  distinguish).

## TypeScript / test impact

### Code to delete

- `ts/tkf.ts`:
  - `CondPairStateIndex` enum (S, M, I, D, E, J) — delete.
  - `CondPairStatePath` type — delete.
  - `NUM_COND_STATES`, `COND_NONEND` constants — delete.
  - `TKF92CondPairHMM` class — delete.
  - Rewrite `TriadHMM` constructor: takes only `TKF92JointPairHMM` (5-state)
    or a similarly-shaped 5-state TKF92 cond, with internal r-correction at
    the triad-transition level.
  - `SplitTriadPath`: replace with 5-state-symmetric split returning
    `[SmideStatePath, SmideStatePath]`.
  - `ComposeTriadPath`: replace with 5-state-symmetric compose.
  - `TriadStateToYZ`: returns `[SmideStateIndex, SmideStateIndex]`.
  - All runtime guards added against J/I confusion (task #67).

- `ts/mcmc.ts`:
  - `smideToCondPair` helper (line 503) — delete.
  - The `phi_mn_cond` intermediate (line 400) — `phi_mn` is just a
    `SmideStatePath`.
  - All `CondPairStateIndex` imports and references.

- `ts/simulator.ts`:
  - Rewrite `ForwardSampleBranch` to use `TKF92JointPairHMM` (stochastic
    traceback on the joint pair HMM samples P(desc|anc) equivalently for
    sampling purposes — the singlet's ancestor-length contribution is the
    same on every traceback step).
  - Remove `CondPairStateIndex` import + `toSmide` conversion.

- `ts/marginal.ts`: **delete entirely**. It is test-only oracle code (no
  production-code consumer); the boss-fixture-based comparison in
  `oracle.test.ts` already provides the ground-truth marginal-likelihood
  reference. With marginal.ts gone, there is no in-TS consumer of any
  cond-pair-HMM-like object outside the triad construction itself.

### Tests to update / re-bake

- `ts/__tests__/tkf.test.ts`: drop tests for `CondPairStateIndex` enum;
  drop tests for the 6-state cond pair HMM. Add a test for the boundary-
  preserving r-correction (verify row-stochasticity, verify equivalence
  with TKF92 joint pair HMM at r=0).
- `ts/__tests__/marginal.test.ts`: **delete** (marginal.ts is going away).
- `ts/__tests__/oracle-stationarity.test.ts`: **delete or rewrite** to
  use boss fixtures (currently depends on marginal.ts as the stationarity
  oracle).
- `ts/__tests__/oracle.test.ts`: re-bake fixtures (boss oracle uses 6-state
  WFST currently; needs regeneration with the new 5-state TKF91 cond +
  r-correction form). Update the bossToEvol remap.
- `ts/__tests__/_stat_*.test.ts` (per-state DB, SBC, AS HR consistency):
  re-baseline. These passed under the 14-state form; they should still
  pass under the 13-state form numerically (the kernel is target-correct
  in both — only proposal density changes), but per-state visit counts
  and HR distributions will differ. Tolerances may need adjustment.
- `ts/__tests__/simulator-regression.test.ts`: update for new simulator
  implementation; the regression check (Lx, bl varied → finite logZ) still
  applies but the internal allocation changes.
- All tests under `ts/__tests__/_alignsubtree_*` etc. that exercise the
  J/I machinery — most should keep passing if the kernel is target-correct;
  re-run and triage on signal.

### Boss oracles to regenerate

- `experiments/oracle/fixtures/raw/branch_unary_id.json` and other
  branch-unary fixtures: emit from a 5-state TKF91 conditional WFST +
  r-correction at the triad-product level, not from the 6-state TKF92
  cond pair HMM directly. (Discuss whether boss output should be the
  TKF92 triad or its TKF91 base + r-corrected variant separately.)

## Plan of work (post-approval)

1. Apply the LaTeX amendments listed above. Verify the document compiles.
2. Rewrite `ts/tkf.ts`: delete CondPair types/classes/helpers; rewrite
   TriadHMM constructor; update SplitTriadPath / ComposeTriadPath.
3. Update consumers (`ts/mcmc.ts`, `ts/simulator.ts`, `ts/marginal.ts`).
4. Drop `ts/__tests__/temperature.test.ts` references to cond pair HMM
   if any (just restored in commit `4777ab7`; check).
5. Run fast suite; expect failures in oracle/marginal tests. Re-bake.
6. Run stat suite; triage residual numerical shifts.
7. Regenerate boss oracle fixtures with new shapes.
8. Final commit; push.

Estimated scope: half-day to a day of focused work after LaTeX approval.

## Open questions for the user

- ~~**Marginal DP rewrite**~~: **resolved 2026-06-01** — `marginal.ts` will
  be deleted entirely; boss fixtures in `oracle.test.ts` provide the
  comparison oracle.
- **TKF91 conditional pair HMM as a LaTeX object**: introduce it as a
  separate WFST with its own section (like the joint pair HMM has one),
  or inline its definition into the triad construction?  With marginal.ts
  gone there is **no consumer of the TKF91 cond outside the triad
  itself**, so inlining is cleaner; but a brief standalone definition
  may aid the narrative.  Default: **inline into the triad construction**
  unless you prefer otherwise.
- ~~**Keep `\condpairhmm` as a deprecated shim?**~~: **resolved 2026-06-01**
  — remove outright per "no condpairhmm anywhere" rule.
