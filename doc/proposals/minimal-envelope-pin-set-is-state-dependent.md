# Proposed amendment — `\secref{minimalrealignenvelope}`: the pin set is STATE-dependent, not invariant

**Status:** applied 2026-12-12 on Ian's direct instruction ("you need to update the spec on that
point. Then implement"). Main-body edit, so recorded here per the standing amendment rule.

## 1. The passage (main.tex:1531-1552, verbatim)

> The pin set $P$ must be a deterministic function of the move's INVARIANT structure: each pin
> is an anchor column matched across the realigned branch (the attaching node's residue matched
> to $x$'s) and present in BOTH $\buildmsa(\history)$ and $\buildmsa(\history')$ --- a column the
> realign neither creates nor destroys.
> [...]
> Because each frame re-resolves the \emph{same} invariant columns, the construction is
> direction-invariant even though the numeric cells differ --- which is why the local envelope
> (the two-pin case) is detailed-balance-correct with no extra Hastings factor.

## 2. Why it is wrong

The passage is **internally inconsistent**. It states two requirements that cannot both hold:

- *"present in BOTH `BuildMSA(H)` and `BuildMSA(H')`"* — a TWO-SIDED test, and the correct one.
- *"a deterministic function of the move's INVARIANT structure"* / *"each frame re-resolves the
  same invariant columns"* — asserts the set is computed ONCE from `{i,j,k,l,n,x}`.

The realign resamples `a_mx`. So `H'` can carry an `(m,x)` match that `H` does not, and that
column is pinnable in the reverse direction while being **absent** — hence unpinnable — in the
forward one. The pinnable set therefore genuinely differs between directions, and no
invariant-only function can compute it.

The consequence is a detailed-balance failure, established by proof earlier today:

1. `SampleMidpoint` is sigma-invariant, so the `(l,n)` match columns are identical in `H` and `H'`.
2. `x`'s subtree meets the rest of the tree only through the pendant branch, so an `x`-residue `p`
   unmatched in `a_jx(H)` sits in a column containing no node outside `x`'s subtree.
3. Pins are a subset of the EXISTING matches of `a_jx(H)`, so `p` is unpinned forward and the
   realign may match it.
4. Matching `p` into an `(l,n)` match column that reaches `i` or `k` yields a column the reverse
   kernel pins and cannot un-make: `q(H' -> H) = 0`, against a finite computed reverse density.

Scoring the reverse under the FORWARD pin set cannot detect this: `P(H)` is a subset of the old
path's own matches, so the membership guard can never fire.

## 3. The amendment

Both paragraphs are rewritten (full replacement text applied to main.tex). In summary:

- The pin set is a deterministic function of **the state the direction being scored proposes
  from**: forward uses `P(H)`, reverse uses `P(H')`. The two need not coincide, and the reason
  (`a_mx` is resampled) is stated.
- Detailed balance requires each direction's density under **its own** kernel's envelope, with the
  membership guard closing both directions; the self-reject case is named explicitly.
- The false universal claim is replaced by the TRUE special case it was generalising from: for the
  LOCAL envelope both pins are fixed by the invariant attachment, so there `P(H) = P(H')` and the
  construction is direction-invariant with no extra Hastings factor.

## 4. Downstream

- `rust/src/engine/topology/regraft.rs` — `prune_graft_align_forward` already computes
  `pin_cols_rev` from `h_prime` (commit `0ab250b4`); the amendment makes the spec match the code
  rather than the reverse.
- `ts/mcmc.ts:2616` — the TypeScript still threads ONE pin set into both frames. Logged as a
  deliberate tier divergence (fixed-in-Rust) in `doc/plans/rust-endgame.md`; unchanged here.
- **NOT addressed by this amendment:** the implementation's `{j,x,e,i,k}` five-way conjunction is a
  SEPARATE, already-logged divergence (over-conservative; Ian 2026-12-12). Measured on BB12029 it
  pins ~406 of ~500 columns, freezing ~80% of the alignment. That is a mixing defect, not this
  detailed-balance one, and is not touched here.

## 5. Found during implementation (2026-12-13)

**FIXED — a detailed-balance break at K>1, independent of the pin set.** `reattach_weight`
(`regraft.rs`) mapped a non-finite `w_home` to `NEG_INF`. But `w_home` carries the reverse density
in its DENOMINATOR, so a `-inf` reverse density (the membership guard firing) gives `w_home = +inf`
— weight INFINITE, i.e. reject — and `is_finite()` conflated that with weight ZERO. `log_sum_exp`
then dropped the home trial, leaving `log_zr` finite and the move acceptable against a true
`q(H'->H) = 0`. Reachable only at K>1, i.e. `reattach_mtm_move` at its default `--pendant-tries 4`,
which is the default topology mover and the only K>1 kernel the minimal envelope is wired into.
✔ This is the measured 23x over-acceptance (721/5148 accepts vs 31/5172 full-envelope) and the
~160-nat downhill drift from a high-posterior start. Fixed by preserving the sign of the infinity;
gated by `a_zero_reverse_density_forces_a_reject_at_every_k`, a deterministic arithmetic assertion
with no chain, seed or threshold (a flux gate may not clear `min_pairs` on this rare class).
Found by adversarial review, not by me.

## 6. STILL OPEN — the pin PREDICATE is unresolved

⛔ Neither predicate tried implements "cross-topology-persistent", and both over-pin:

| predicate | measured |
|---|---|
| `{j,x,e,i,k}` (five-way, original) | 406 of ~500 columns on BB12029 — ~80% of the alignment frozen |
| `{j,x}` (the spec's one-line description, taken literally) | **1 distinct alignment state** on the adjacent-ins/del fixture — 100% frozen |

The section's opening says the envelope realigns "only the span of the pendant alignment whose
homology a topology move DISTURBS, while holding the cross-topology-persistent matches fixed".
Separating disturbed from persistent is the whole content of that phrase and neither predicate does
it. ⛔ Do NOT invent a third criterion; the spec needs to say what persistence means.

## 7. Perf, recorded not fixed

With the minimal envelope on, every one of the K forward trials builds `BuildMSA(h_prime)` + its pin
set + a second per-frame pin resolution solely to produce `log_w_home`, and only the SELECTED trial's
`log_w_home` is ever read. At K=4 that is three discarded MSA builds and pin resolutions per attempt.
The discarded reverse DP is pre-existing; the discarded `BuildMSA` + pin build is new with `0ab250b4`.
