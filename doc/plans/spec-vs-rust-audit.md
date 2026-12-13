# QUEUED: a thorough spec-vs-Rust audit

**Status: QUEUED (owner-requested 2026-12-12). Not started. Do this when the performance
chase is done.**

## Why

The Rust port's canonical rule is that `doc/tex/main.tex` is definitive and the code is the
bug when they disagree. Two spec VIOLATIONS were nonetheless found *by chasing a performance
gap*, not by reading the spec — which means the rule was not being enforced by anything.
Both cost real performance and days of misdirected diagnosis.

### Violation 1 — peel rooting (accidental, unrecorded)

- **Spec**: `\alignnodes` (main.tex:3046) "The newly joined tree will (for our purposes) be
  rooted at $m$"; `\splitandalign` (:3127) "rooted at $l$". `\columnprob` (:882) holds "for
  any $\rootnode \in r$" — root-independence is the licence that makes the local root free.
- **Code**: every peel call site uses `canonical_root` = `max(node id)` (`tree.rs`), e.g.
  `likelihood.rs:883`, `:1048`, `:1109`, `align/kernels.rs:48,236,369,1038`.
- **Cost**: forfeits the O(1) dirty-CLV set. MEASURED: our peel scales as `B = 2N-2`
  (predicted 5.12x over N 8->32, measured 4.84x); BAli-Phy's `select_root(b)` +
  memoisation gives `d ~ 1.07` dirty branches per candidate. On BB12029 that is ~11x on a
  term which is ~35% of the attempt.

### Violation 2 — minimal realign envelope default (deliberate, recorded, but mis-costed)

- **Spec**: `\secref{minimalrealignenvelope}` (main.tex:1477) states the envelope is "used
  by `\prunegraftalign` / NNIA ... holding the cross-topology-persistent matches fixed".
- **Code**: `--minimal-realign-envelope` is an opt-in flag defaulting OFF.
- **Why it was defaulted off**: a measured RFdist/sec loss of 0.34x (see the F2.10 landmark
  in CLAUDE.md and `[[minimal-envelope-topology-mixing-loss]]`).
- **⚠ Why that decision must be RE-DERIVED**: the cost half of that trade was measured
  against the *masking* implementation of the envelope, which iterated the full rectangle
  and spent 110,349,460 Ir/attempt in `Envelope::visits`. After `7935052d` the enveloped DP
  is band-compact and is MEASURED 57x cheaper at L=299 (and the saving grows with L). The
  trade was "1.18x cheaper for 3x worse mixing"; the cost side is now wrong by a large
  factor and the RFdist/sec A/B has to be re-run before the default is settled either way.

## Scope of the audit

Walk `main.tex` (plus the four appendix .tex files) section by section against the Rust
engine. For each algorithm/equation:

1. Does a Rust counterpart exist? (name it, or record the gap)
2. Does it compute what the spec says, including **which node things are rooted/oriented at**
   and **which envelope/pin set is passed**?
3. Where the code takes a CONFIGURATION choice the spec states unconditionally, is that
   divergence DECLARED with its justification and its justifying measurement?

⛔ The two found so far were both invisible to every gate, because every gate is either a
differential tier comparison (both tiers share the divergence) or a byte-identity pin (which
freezes the divergence). A correctness gate cannot see "the spec said root at m". The audit
is a READING exercise and must be budgeted as one.

## Deliverable

A register, in the shape of the existing W5/W12 registers: one row per spec section, with
`rustCounterpart` / `violation` / `declared` / `measuredJustification`, checked by a test
that every `violation: yes` row carries a non-placeholder justification — so a future
violation cannot enter silently the way these two did.


## Owner's framing (2026-12-12)

> "I'd personally say rooting at max(node id) is a spec violation too"

Recorded as such.  Note also that the project's OWN design proposal
(`doc/proposals/incremental-subst-clv.md` §3, 2026-07-15) already names the defect in as many
words — *"`computeLogSub` today roots at `max(node id)` (a fixed, arbitrary node), so the dirty
path runs the whole way to `max` — worst case ... the same reason BaliPhy roots at the moving
attachment node rather than a fixed root"* — and its Phase 3 was deferred as "optional".
⇒ the spec said it, the design proposal said it and named BAli-Phy, and the implementation did
neither.  **Three independent written sources, none of which was enforced by any gate.**  That
is the case for making the audit's deliverable a CHECKED register rather than a prose review.

### Violation 3 — the pin set UNDER-PINS relative to the specified construction

Found 2026-12-12 when Ian asked *"The minimal alignment envelope should be defined in the
spec. Please double check that"* — ⚠ and it is: I had said the predicate was not specified.
That was wrong.

- **Spec** (main.tex:1531): *"The pin set `P` must be a deterministic function of the move's
  INVARIANT structure: each pin is an anchor column matched across the realigned branch (the
  attaching node's residue matched to `x`'s) and present in BOTH `BuildMSA(H)` and
  `BuildMSA(H')` --- a column the realign neither creates nor destroys. Such a column is
  RE-RESOLVED PER FRAME into its `(m,x)` cell via `AlignedPos` ... A column failing the
  validity test in either frame is demoted to the free band, symmetrically."*  And §1480 gives
  the construction's purpose as holding *"the cross-topology-persistent matches"* fixed.
- **Code**: `crossTopologyPersistentPinColumns` (`ts/mcmc-runner.ts:214`,
  ported at `rust/src/engine/topology/regraft.rs:48`) requires a 5-way conjunction
  `{j, x, e, i, k}`, whose own doc admits *"Requiring all of `{i, j, k, e, x}` is
  CONSERVATIVE"*.  The two extra conjuncts exist only so the reverse `AlignedPos` resolves for
  EITHER choice of reverse relay `relayRev = nearFarEndpoints(H', x, i, k)[0]`.
- ★ **The spec-faithful criterion is ALREADY IN THE SAME FILE**: `pendantPersistence`
  (`:162`) keeps a pendant match iff `x`'s residue is co-columnar with the near endpoint `e`
  — the 3-node `{j, x, e}` rule, i.e. exactly the spec's.  It is used by
  `allMatchesPersistent` (the realign downgrade) and NOT by pin selection.
- **Cost**: we pin a strict SUBSET of the set the spec says to hold fixed.  ✔ MEASURED
  consequence: the pinned band is only **3-17 % occupied**, so the realign DP is far wider
  than the specified construction.  DB-safe (dropping pins always is), but it is not the
  specified sampler.
- **Fix**: `relayRev` is a pure function of H''s TOPOLOGY (the drawn `l_em`/`l_mx` do not enter
  `nearFarEndpoints`), so it is computable at pin-selection time and the hedge is unnecessary.
  ⚠ Needs `_stat_db_minimal_envelope` re-validation, not an argument — the doc names the
  failure it is guarding against (*"never pinned in only one direction --- the ~30×
  `local-envelope-alignsubtree-db-broken` footgun"*), and asymmetric pinning breaks DB.
