# Proposed LaTeX amendment: `\alignsubtreerewind` deg-case context

> **🚫 RETRACTED 2026-05-27.** The premise of this proposal — that the deg
> branch's `\history^0` argument violates matched-rev DB — was based on
> identifying matched-rev pairs by `reverse(L)`. The correct identification
> is **same L** (forward and matched-rev share the same orderedLeaves; rev
> rewinds in the same order as forward, traversing the same intermediate
> states up to alignment differences from sampling). Under same-L pairing,
> **all 422 matched pairs show 0 iter-level DB violations** — the current
> LaTeX is correct. The 4× state-1 bias on the bimodal fixture has a
> different cause that remains to be found. Preserving this proposal in
> retracted form as a record of the analytical mis-step.
>
> _Lesson:_ before claiming a kernel-correctness fix based on per-channel
> empirical analysis, verify the matched-pair filter against the LaTeX's
> involution convention. The leaf-ordering convention determines what counts
> as a "matched pair," and getting that wrong manufactures spurious
> violations.

**Status:** RETRACTED (preserved for the record). Original status was AWAITING APPROVAL (per `CLAUDE.md`'s rule that LaTeX is primal and not edited without explicit per-change permission).

**Scope:** Single algorithmic fix in `\alignsubtreerewind` plus a clarifying paragraph in the surrounding preamble. No changes to `\alignsubtree`, `\alignsubtreerecord`, `\splitandalign`, `\splitandalignprob`, `\alignnodes`, or `\alignnodesprob`.

**Tracking:** Task #58.

---

## 1. Why this change is necessary (evidence)

### 1a. Empirical chain bias

Multi-seed detailed-balance report on the bimodal direct-repeat fixture `marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_0101v01v01.json` (10 seeds × 200k iter, AS-only):
- 28 biased states (|z_real| > 3).
- State 1 (logπ = −22.96) over-visited by 4.04× (mean 36.5 visits/seed vs. expected 9.38).
- Z-score = 12.0, robust to alternative seedings and the recent anc/desc heuristic fix.

Two control fixtures (`01v01v01`, `01v10v01`) on the same kernel show 0–1 biased states (clean). So the bias is **specific to alignment-ambiguous direct-repeat fixtures**, not a generic kernel error.

### 1b. Per-channel matched-rev DB violation localized to the deg case

Targeted 4-seed × 1M-iter run on the same bimodal fixture, capturing full ψ, ψ′, subtree, leaves, per-iter records for every AS call touching the top-3 biased states. Found 269 matched-reverse channel pairs `(h, ψ, h′, ψ′, S, L) ↔ (h′, ψ′, h, ψ, S, reverse(L))`.

For each matched pair, the per-channel M-H identity says `logHR_F + logHR_R = 0` exactly. After algebraic cancellation of π-ratio and SamplePaths-ratio terms (which are by construction exact inverses), this reduces to:

```
rewindLogHR_F + rewindLogHR_R = 0   (matched-rev iter-sum identity)
```

Empirical result on the 269 matched-rev pairs:
- |sumRew| < 1e−9 (effectively zero): **33 pairs** (12%).
- |sumRew| ≥ 1e−3 (substantial): **236 pairs** (88%).
- Max |sumRew|: **1.477 nats** (factor 4.4).
- Mean |sumRew|: **0.275 nats** (factor 1.32).

Decomposing `rewindLogHR` into the midpoint component (from `\splitandalignprob`) and the align component (from `\alignnodesprob`):
- std/std matched iter-pairs (253 pairs): mean |Δ| = **0.005 nats** — essentially numerical noise.
- deg/deg matched iter-pairs (269 pairs): mean |Δ| = **0.24 nats**.
- Σ |sumMid| = **0** across all 269 channels.
- Σ |sumAlign| = **73.9 nats** — accounts for 100% of the violation.

So `\splitandalignprob` is correct; **`\alignnodesprob` (when invoked from the deg branch with `\history^0` as its history argument) is the entire source of the matched-rev DB violation**.

### 1c. Root cause confirmed by RNG-replay

Picked a forward AS call with `nDegIters=1`, `nStdIters=1`, `|sumLog_h_2 − sumLog_h_1| > 0.3`. The forward trajectory has:

| | tree topology |
|---|---|
| `\history^\flat` (returned by `\alignsubtreerecord`) | 2 branches: just A-R direct (P merged out by std peel) |
| `\history^0` for the deg iter (saved at peel) | 4 branches: A-P, B-P, P-R, R-C (full source tree — deg was peeled first) |
| forward's `\history'` at the deg iter | 4 branches with P inserted (post-std-iter, freshly-sampled paths) |

For matched-reverse direction with reversed `\leafset'`:

| | tree topology |
|---|---|
| matched-rev's `\history^\flat` (after rev's peel) | 2 branches: A-R direct (same as forward's) |
| matched-rev's `\history'_R` at its deg iter (which is FIRST in rev's rewind) | 2 branches: just historyFlat (no std iter has run yet) |

Forward's evaluator uses `\history^0` (4-branch). Matched-rev's sampler operates on a 2-branch tree. `\alignnodesprob` queries m=R's PSWM via Felsenstein over m's residual subtree — and that subtree has different topologies in the two contexts (A & B contributing via P in fwd's `\history^0`; only A contributing directly in matched-rev's `\history'_R`). So `\alignnodesprob` returns different densities for the same `ψ_mx` argument.

Empirically for this specific iter:
- `\alignnodesprob` at `\history^0` (current LaTeX) = **−1.288**
- `\alignnodesprob` at `\history^\flat + (m,x)` (proposed) = **−0.982**
- matched-rev's sampler density at `\history^\flat_R + (m,x)` = **−0.982**

The proposed value matches matched-rev's sampler context to **0.000000 nats** (bit-exact).

### 1d. Why the std case doesn't have this problem

The existing preamble (lines 2738–2761) argues that `\splitandalignprob` reads only the `(l,m)`, `(m,n)`, `(m,x)` subalignment, which is described by the shared ψ-paths — so forward's `\history^0` and matched-rev's analog state agree on this subset (even though they disagree on the rest of the tree).

For the deg case, this argument silently fails. `\alignnodesprob`'s computation includes m's Felsenstein PSWM over m's full residual subtree — a region not described by any ψ-path. The two directions' contexts disagree on that region, and the disagreement is exactly the per-iter DB violation.

---

## 2. The proposed amendment

### 2a. Change to `\alignsubtreerewind` (lines 2861–2890)

**Quoted current passage** (lines 2866–2886):
```latex
\begin{algorithmic}
\State $h \gets 1$
\State $\statepath \gets \emptyset$ \Comment{Initially empty path set; ...}
\State $\history' \gets \history^\flat$ \Comment{Start from the fully-peeled history; ...}
\For{$(l,m,n,x,\history^0,\history^{(x)},\ell_{lm},\ell_{mx},a_{mx})$ in $\splits$, iterated in reverse}
\If{$n \neq \bot$}
\Comment{Standard split-and-align: ...}
\State $\statepath_{lm}, \statepath_{mn}, \statepath_{mx}, \history'', h_1 \gets \splitandalign(l,m,n,x,\history',\history^{(x)},\statepath_{ln},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $h_2 \gets \splitandalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$
\Comment{$\history^0$ is the matched reverse direction's state-at-end-of-iter, ...}
\State $\statepath \gets \statepath \cup \{\statepath_{lm},\statepath_{mn},\statepath_{mx}\}$
\Else
\Comment{Degenerate ($\sibs=\emptyset$ at peel): ...}
\State $\statepath_{mx}, \history'', h_1 \gets \alignnodes(m,x,\history',\history^{(x)},\ell_{mx},a_{mx},K,\envcoords,\params)$
\State $h_2 \gets \alignnodesprob(m,x,\history^0,\psi_{mx},\statepathtopairalign(\statepath_{mx}),K,\envcoords,\params)$
\Comment{$\statepath_{mx}$ is the freshly-sampled path from the line above; ...}
\State $\statepath \gets \statepath \cup \{\statepath_{mx}\}$
\EndIf
\State $h \gets h \times h_2 / h_1$
\State $\history' \gets \history''$
\EndFor
```

**Proposed replacement**:
```latex
\begin{algorithmic}
\State $h \gets 1$
\State $\statepath \gets \emptyset$ \Comment{Initially empty path set; ...}
\State $\history' \gets \history^\flat$ \Comment{Start from the fully-peeled history; the std branch updates this with freshly-sampled paths.}
\State $\history^\dagger \gets \prebuild(\splits,\history^\flat)$
\Comment{Parallel state built from $\history^\flat$ by replaying $\splits$ in PEEL order using each split's saved $a_{mx}$ alignment.  At the end of $\prebuild$, $\history^\dagger$ has all leaves attached except the one corresponding to the first split entry.  See \algoref{prebuild} below.}
\For{$i = |\splits| - 1$ down to $0$}
\State $(l,m,n,x,\history^0,\history^{(x)},\ell_{lm},\ell_{mx},a_{mx}) \gets \splits[i]$
\If{$n \neq \bot$}
\Comment{Standard split-and-align: reattach $x$ at midpoint $m$ of the $l$-$n$ branch that the corresponding peel created.}
\State $\statepath_{lm}, \statepath_{mn}, \statepath_{mx}, \history'', h_1 \gets \splitandalign(l,m,n,x,\history',\history^{(x)},\statepath_{ln},\ell_{lm},\ell_{mx},\guidemsa,K,\envcoords,\params)$
\State $h_2 \gets \splitandalignprob(l,m,n,x,\history^0,\psi,\buildmsa(\history''),K,\envcoords,\params)$
\Comment{$\history^0$ supplies the (l,m),(m,n),(m,x) subalignment which is invariant under the matched-rev mapping by the $\psi$-path argument in the preamble.  No change for std.}
\State $\statepath \gets \statepath \cup \{\statepath_{lm},\statepath_{mn},\statepath_{mx}\}$
\Else
\Comment{Degenerate ($\sibs=\emptyset$ at peel): $m$ persists as a dangling internal node; reconnect $x$ to $m$ via $\alignnodes$.}
\State $\statepath_{mx}, \history'', h_1 \gets \alignnodes(m,x,\history',\history^{(x)},\ell_{mx},a_{mx},K,\envcoords,\params)$
\State $h_2 \gets \alignnodesprob(m,x,\history^\dagger,\psi_{mx},\statepathtopairalign(\statepath_{mx}),K,\envcoords,\params)$
\Comment{Use $\history^\dagger$ rather than $\history^0$: see deg-case preamble below for the invariance argument.  $\history^\dagger$ here contains the $(m,x)$ branch (placed there by $\prebuild$ / the just-passed un-prebuild step), so $\alignnodesprob$'s internal $\deletebranch(m,x,\cdot)$ succeeds.}
\State $\statepath \gets \statepath \cup \{\statepath_{mx}\}$
\EndIf
\State $h \gets h \times h_2 / h_1$
\State $\history' \gets \history''$
\State $\history^\dagger \gets \unprebuildstep(\history^\dagger,\splits[i-1])$ if $i > 0$
\Comment{Peel one leaf off $\history^\dagger$ to prepare for the next iter, mirroring how the matched-rev's $\history'_R$ would NOT have that leaf attached at its corresponding iter.}
\EndFor
\\
\Return $\history', \statepath, h$
\end{algorithmic}
```

### 2b. New auxiliary algorithms `\prebuild` and `\unprebuildstep`

Add as new algorithm boxes after `\alignsubtreerewind`:

```latex
\begin{algorithm}
\caption{$\prebuild(\splits,\history^\flat)$}
\alglabel{prebuild}
\index{\prebuild}
\algrequire{Splits list (in record order); the fully-peeled history.}
\algensure{$\history^\dagger$ initialized to the matched-rev direction's $\history'_R$-equivalent state at the FIRST rewind iter --- i.e., $\history^\flat$ with leaves $[x_0, x_1, \ldots, x_{N-2}]$ reattached using their peel-recorded alignments.}
\begin{algorithmic}
\State $\history^\dagger \gets \history^\flat$
\For{$j = 0, 1, \ldots, |\splits| - 2$}
\State $(l_j,m_j,n_j,x_j,\history^0_j,\history^{(x_j)},\ell^{(lm)}_j,\ell^{(mx)}_j,a^{(mx)}_j) \gets \splits[j]$
\If{$n_j \neq \bot$}
\Comment{Reverse the std peel: split the merged $l$-$n$ back into $l$-$m$-$n$ and attach $x_j$ at $m_j$, using the alignments saved in $\history^0_j$.}
\State $\history^\dagger \gets \splitbranchfromsaved(l_j,m_j,n_j,\history^\dagger,\history^0_j,\ell^{(lm)}_j) $
\State $\history^\dagger \gets \addbranch(m_j,x_j,\history^\dagger,\history^{(x_j)},\ell^{(mx)}_j,a^{(mx)}_j)$
\Else
\Comment{Reverse the deg peel: just add the $(m_j, x_j)$ branch.}
\State $\history^\dagger \gets \addbranch(m_j,x_j,\history^\dagger,\history^{(x_j)},\ell^{(mx)}_j,a^{(mx)}_j)$
\EndIf
\EndFor
\\
\Return $\history^\dagger$
\end{algorithmic}
\end{algorithm}

\begin{algorithm}
\caption{$\unprebuildstep(\history^\dagger,\splitentry)$}
\alglabel{unprebuildstep}
\index{\unprebuildstep}
\algrequire{Current $\history^\dagger$; the next peel-order split to undo.}
\algensure{$\history^\dagger$ with that split's leaf and (if std) re-inserted midpoint removed --- i.e., one leaf shorter, mirroring matched-rev's $\history'_R$ at the next rewind iter.}
\begin{algorithmic}
\State $(l,m,n,x,\history^0,\history^{(x)},\ell_{lm},\ell_{mx},a_{mx}) \gets \splitentry$
\If{$n \neq \bot$}
\State $\history^{(m)}, \history^{(x)}, \cdot, \cdot \gets \deletebranch(m,x,\history^\dagger)$
\State $\history^{(ln)}, \cdot, \cdot \gets \mergebranches(l,m,n,\history^{(m)})$
\State $\history^\dagger \gets \history^{(ln)}$
\Else
\State $\history^{(m)}, \history^{(x)}, \cdot, \cdot \gets \deletebranch(m,x,\history^\dagger)$
\State $\history^\dagger \gets \history^{(m)}$
\EndIf
\\
\Return $\history^\dagger$
\end{algorithmic}
\end{algorithm}
```

### 2c. New preamble paragraph (insert between current lines 2761 and 2763)

```latex
\paragraph{Degenerate case caveat: $\history^\dagger$ as parallel state.}
The bulleted invariance argument above relies on $\splitandalignprob$ reading
only the (l,m),(m,n),(m,x) subalignment around $x_i$, which is described by
the shared $\psi$-paths.  The degenerate-case $\alignnodesprob$, by contrast,
queries $m$'s Felsenstein PSWM via $\logHistoryRootPSWM$ over $m$'s entire
residual subtree --- a region not described by any $\psi$-path, and which can
differ in topology between forward's $\history^0$ and the matched-rev's
state at the corresponding iter (because intervening std iters in the
respective rewinds may re-insert or merge out midpoint nodes adjacent to $m$).

To preserve matched-rev symmetry without sacrificing the std-case
invariance, the rewind maintains a parallel history $\history^\dagger$
that --- by construction --- equals the matched-rev's $\history'_R$ at the
corresponding rewind iter (for the matched-rev call that goes from
$\history'$ back to $\history$ with $\leafset'$ reversed).  $\history^\dagger$
is initialized by $\prebuild$ to a state with $|\splits|-1$ leaves attached
using each split's saved peel-time alignments, then shrunk by one leaf per
rewind iter via $\unprebuildstep$.  When the deg branch's $\alignnodesprob$
is evaluated at $\history^\dagger$, it produces the same density that the
matched-rev's $\alignnodes$ sampler would have computed in its own
$\history'_R$ context --- restoring the per-channel identity
$\rewindLogHR_F + \rewindLogHR_R = 0$.

The std branch is unaffected: $\history^0$ still gives the correct
$h_2$ because the (l,m),(m,n),(m,x) subalignment-only invariance holds for
$\splitandalignprob$.  The change is localized to the deg-case
$\alignnodesprob$ argument.
```

### 2d. Update the existing `\history^0`-comment in the std branch

The current comment at line 2875 reads:
```latex
\Comment{$\history^0$ is the matched reverse direction's state-at-end-of-iter, and $\buildmsa(\history'')$ is its MSA; see the preamble for the augmented-MH invariants.}
```

Change to:
```latex
\Comment{$\history^0$ supplies the (l,m),(m,n),(m,x) subalignment which is invariant under the matched-rev mapping by the $\psi$-path argument in the preamble.  This subset-only invariance is the std case's saving grace; the deg case, which queries m's full residual subtree, uses $\history^\dagger$ instead --- see the deg-case caveat in the preamble.}
```

---

## 3. Why this fix is right (mathematical justification)

**Claim**: For matched-rev channel pairs (forward call at h with channel `(ψ, S, L)`, matched-rev call at h′ with channel `(ψ′, S, reverse(L))`), the matched-rev iter corresponding to forward rewind iter k operates with `history_prime_R` having the FIRST `(N−1−k)` peeled leaves (in forward's peel order) reattached using h^0-saved alignments.

**Justification sketch**: 
- Forward iter k processes the leaf at `\splits[N−1−k]` (forward's `(N−1−k)`-th peeled = peel index `N−1−k`).
- Pairing by leaf: matched-rev's iter that processes the same leaf is rev's iter `j` such that rev's `j`-th-peeled leaf (= forward's `(N−1−j)`-th peeled) equals forward's `(N−1−k)`-th peeled. So `j = k`.
- Wait — this gives `j = k` if rev's peel order is the reverse of forward's. With rev's `\leafset'` reversed, rev's first pop is forward's first pop too (both pop from end of their respective lists)... actually let me recheck. With forward `\leafset' = [B, C]` and rev `\leafset' = [C, B]` (reversed): forward pops C first, rev pops B first. So forward's peel order is C, B; rev's peel order is B, C. Each side peels in the opposite order. ✓
- Rev iter `j` processes rev's `(N−1−j)`-th peeled leaf (since rev's rewind is reverse of rev's peel). For matched leaf with forward iter k, we need rev's `(N−1−j)`-th peeled leaf == forward's `(N−1−k)`-th peeled leaf == rev's `k`-th peeled leaf (since rev's order is forward's reversed). So `N−1−j = k`, giving `j = N−1−k`.
- Rev's `\history'_R` BEFORE rev iter `(N−1−k)` has leaves [rev's 0-th-peeled, ..., rev's `(N−2−k)`-th peeled] reattached = leaves [forward's `(N−1)`-th peeled, ..., forward's `(k+1)`-th peeled] reattached = forward's peel indices `{k+1, k+2, ..., N−1}`.

Wait that's `{k+1..N−1}`. But empirically for our `[1,3]` case (`k = 1`, the deg iter), `\history^\dagger` was `historyFlat` (no leaves) — i.e., empty set. With my formula `{k+1..N−1} = {2..1} = ∅`. ✓ Consistent.

For `k = 0` (the std iter), `\history^\dagger` should = `{1..1} = {forward peel index 1}` = forward's second-peeled leaf = leaf B (in our `[1,3]` case `\leafset'=[1,3]` popping 3 first then 1, so forward peel order is [C, B], indices 0=C, 1=B). So `\history^\dagger` at k=0 has leaf B attached. Hmm.

Actually wait — looking at my earlier replay test output for `[1,3]`:
> At forward iter 0 (rewind iter 0, std for x=B): `\history^\dagger` should = `historyFlat + (R, C)` (C attached).

Hmm that's leaf C, not B. Let me re-derive.

Forward `\leafset' = [B, C] = [1, 3]`. Pop returns last element. So pop 3 (= C) first; peel index 0 = C. Then pop 1 (= B); peel index 1 = B.

So forward peel order: C, B. Forward peel index 0 = C, index 1 = B.

Forward rewind iter k processes peel index `N−1−k`. For k=0: peel index 1 = B. ✓ (matches the std iter).

Rev `\leafset' = [C, B] = [3, 1]`. Pop returns last. Pop 1 (= B) first; rev peel index 0 = B. Then pop 3 (= C); rev peel index 1 = C.

So rev peel order: B, C. Rev peel index 0 = B, index 1 = C.

For matched leaf B at forward iter 0: rev iter `j` processes leaf B when rev's rewind index `N−1−j` = rev peel index 0 (since B is rev's 0-th peeled). So `j = N−1` = 1. ✓ (matches my earlier python pairing forward[0] ↔ rev[1]).

Rev iter 1 processes rev's 0-th-peeled leaf = B. Rev's `\history'_R` BEFORE rev iter 1 = state after rev iter 0 = leaf C attached (rev iter 0 processes rev's 1-th-peeled leaf = C). So `\history^\dagger` at forward iter 0 has leaf C attached. ✓ matches my empirical finding.

For matched leaf C at forward iter 1: rev iter `j` processes leaf C when rev's rewind index `N−1−j` = rev peel index 1. So `j = N−1−1 = 0`. Rev iter 0 processes leaf C. Rev's `\history'_R` BEFORE rev iter 0 = historyFlat = no leaves. ✓ matches.

So `\history^\dagger` at forward iter k has leaves attached corresponding to:
- "leaves rev has reattached BEFORE rev iter `(N−1−k)`"
- = rev peel indices `{N−2−k, N−3−k, ..., 0}` (rev iter j reattaches rev peel index `N−1−j`; iters 0..(N−2−k) reattach rev indices `(N−1..k+1)`)
- = forward peel indices `{0, 1, ..., N−2−k}` (since rev peel index = N−1 − forward peel index)

So `\history^\dagger` at forward iter k has the FIRST `(N−1−k)` peeled leaves (forward indices `0..N−2−k`) attached.

This matches `\prebuild` building up `[X_0, X_1, ..., X_{N−2}]` initially and `\unprebuildstep` peeling them off in PEEL ORDER (X_{N−2} first, then X_{N−3}, etc.).

Verifying: at forward iter 0, `\history^\dagger` has indices `{0..N−2}` attached. At forward iter k+1, indices `{0..N−3−k}` attached. So between iter k and k+1, we remove index `N−2−k` — which is forward peel index `(N−2−k)`. In peel order, that's `\splits[N−2−k]`.

In the rewind loop, at iteration `i` of the for-loop, `\splits[i]` is processed. `i = N−1−k`. So at `i`, we want to remove `\splits[N−2−k] = \splits[i−1]` from `\history^\dagger`. ✓ matches my pseudocode `\unprebuildstep(\history^\dagger, \splits[i−1])`.

OK the math checks out.

---

## 4. Caveat re. type-mismatched matched-iter pairings

In some `\leafset'` configurations (e.g., when both leaves are siblings under a single internal node, as in `\leafset' = [A, B]` for a tree `((A,B)P, C)R`), the forward rewind's iter k for leaf X has a DIFFERENT type (std vs deg) than the matched-rev's iter `N−1−k` for the same leaf X. Specifically:
- Forward: process B std (peel iter 0), then A deg (peel iter 1).
- Rev (reversed leafset): process A std (peel iter 0), then B deg (peel iter 1).
- Matched pair `forward[0] (deg, A) ↔ rev[1] (std, A)`: type mismatch.

For such type-mismatched matched iters, the LaTeX's matched-rev DB identity does NOT hold structurally regardless of which history we use for `h_2`. The fix in this proposal restores matched-rev DB for the type-matched cases (which appear in all 269 matched pairs in the empirical bimodal data), but does not address the type-mismatched case.

Empirically, the multi-seed report's 4× over-visit on state 1 is fully explained by type-matched deg/deg violations (Σ |sumAlign| accounts for the entire violation, and the per-iter magnitude 0.24–1.5 nats matches the chain-level bias). So the fix should resolve the observed bimodal bias.

If the type-mismatched case turns out to also be biased on other fixtures, a separate amendment will be needed — but that's outside this proposal's scope.

---

## 5. Downstream TS code changes required if this LaTeX amendment is approved

| File | Change |
|---|---|
| `ts/mcmc.ts:1660–1693` (deg branch of `AlignSubtreeRewindSplits`) | Replace `history_0` with `history_dagger` (constructed once via the new `prebuild` helper, mutated by `unprebuildstep` after each iter). |
| `ts/mcmc.ts` | Add `prebuild` and `unprebuildstep` helpers (or inline equivalents). |
| `ts/__tests__/_alignnodes_context_replay.test.ts` | Already verifies the fix on a single iter (Δ to log_h1_R = 0.000000 nats). Keep as smoke test. |
| `ts/__tests__/_stat_db_report_multi.test.ts` | Re-run after fix; expect biased-states count to drop from 28 → near 0. |

No changes needed to: `ts/tkf.ts`, `ts/hmm.ts`, `ts/smide.ts`, `ts/felsenstein.ts`, `ts/history.ts` (the `AddBranch`, `DeleteBranch`, `MergeBranches`, `SplitBranch` primitives are all reused). 

No changes needed to: `\alignsubtree`, `\alignsubtreerecord`, `\splitandalign`, `\splitandalignprob`, `\alignnodes`, `\alignnodesprob` in the LaTeX.

---

## 6. Validation plan post-fix

1. Re-run `_alignnodes_context_replay.test.ts`: should pass with bit-exact match on the single-iter check.
2. Run full `npm test`: 401 tests should still pass.
3. Re-run multi-seed DB report on bimodal `0101v01v01`: expect biased-states count to drop from 28 → near 0, and state-1 4× over-visit to clear.
4. Re-run multi-seed DB report on control fixtures `01v01v01` and `01v10v01`: should remain clean (they were clean before, fix shouldn't introduce regression).
5. Re-run targeted matched-rev DB diagnostic (`diag-targeted-pair-aux.ts`): expect mean |sumRew| to drop from 0.275 nats → < 1e−9.
