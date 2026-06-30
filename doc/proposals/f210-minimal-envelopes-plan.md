# F2.10 minimal envelopes — implementation plan (the remaining increment)

**Status: SPECCED, not built.**  This is the one queued item I deliberately did NOT implement in
the marathon session: it is the single most detailed-balance-symmetry-sensitive task in the
roadmap — deep surgery on the CORE topology-realign path (`mcmc.ts` `pruneGraftAlignForward` /
`SplitAndAlign`, `mcmc-runner.ts` `reattachMTM`), with the load-bearing constraint that the
envelope be a pure function of the move's INVARIANT structure (symmetric forward/reverse) or
detailed balance breaks — the `local-envelope-alignsubtree-db-broken` ~30× over-visit class.  The
spec mandates "default OFF until the flux DB gate passes."  This is genuinely fresh-care work, not a
session-tail task; the full plan (from the design workflow) is here so it can be done cleanly.

## Part 1 — `realignOnlyWhenNecessary` (DB-safe dispatch downgrade)

Audit (done): the runner has no realign-only policy — `pruneGraftAlign`/`pruneGraft`/`nniAlign`/`nni`
are independently weighted (`mcmc-runner.ts:2646-2649`), all routing through `reattachMTM`
(`:2004`) with `opts.realign` true (PGA/NNIA) vs false (PG/NNI).

- Add `MCMCConfig.realignOnlyWhenNecessary?: boolean` (default true).
- New `crossTopologyPersistentMatches(history, attachment)` (pure function of the attachment
  `{i,j,k,l,n,x}`, `mcmc-runner.ts:90`): a match on the pendant branch `j↔x` is cross-topology-
  persistent iff x's homology to the surrounding residues is identical in the old topology (x at j,
  between i,k) and the new (x at m=j, between l,n).  Reference the carry mechanism
  `buildCarriedHPrime` (`mcmc.ts:2498`): x's matches carry through the NEAR endpoint `e` of (l,n)
  (`nearFarEndpoints`); the move is UNNECESSARY iff every match on j↔x carries faithfully (the
  non-realigning PG/NNI reproduces the same MSA).
- In `reattachMTM` after `att` is sampled (`mcmc-runner.ts:2116`): if `realignOnlyWhenNecessary &&
  opts.realign &&` all-persistent → set `opts.realign=false` (downgrade to the carried-homology PG/NNI).
  DB-SAFE: PG/NNI are already DB-validated, so a downgraded move adds no new acceptance math; the only
  risk is a too-aggressive predicate → a MIXING regression (make the predicate CONSERVATIVE).
- Gate: the existing topology DB gate (`_stat_db_tkfdp_topology` / the SPR/NNI DB tests) must stay
  green with the flag on; + a unit test that the predicate flags all-persistent correctly.

## Part 2 — `MinimalRealignEnvelope` (the new feature; DB-critical)

- NEW `envelope.ts` export `MinimalRealignEnvelope(hmm, Lx, Ly, N, stateType, A, bandWidth, pins)`:
  a MULTI-pin generalization of `LocalAlignmentEnvelope` (`envelope.ts:214`).  Given the guide `A`
  + an ORDERED list of pinned pairwise match cells `pins` (the persistent matches), it PINS each
  (~zero width: forced match at the pin cell) and frees a band (banded around the guide) BETWEEN
  consecutive pins (the non-persistent matches + gaps).  The pin-forcing must be a bottleneck — use
  the SAME `+1` 1-based-DP-cell mapping as `MakePairGuide:876` / `GetPairwiseEnvelopeCoordinates:925`
  / `local-envelope-pins.test.ts`.  Empty pin set ⇒ fall back to `AlignmentBandedEnvelope`/`FullEnvelope`
  (NO zero-width box → −∞/NaN HR).
- Carrier: widen `EnvelopeCoordinates` (`history.ts:531`) to >2 anchors (or a parallel
  `MinimalEnvelopeCoordinates`); `MakeEnvelope` (`history.ts:947`) dispatches to it; the existing
  2-anchor path stays bit-identical when no multi-pin set is supplied.
- Symmetric wiring (LOAD-BEARING): thread ONE `minimalEnv` from `reattachMTM` (`:2133-2137` forward
  closure) into `pruneGraftAlignForward` (`mcmc.ts:2257`); replace the hardcoded `envcoords=null`
  (`:2322`) and pass the IDENTICAL env-coords to BOTH `SplitAndAlign` (`:2323`) AND the reverse
  `logSplitAndAlignProbDecomposed` (`:2328`).  The pin set is built ONCE from the invariant
  `{i,j,k,l,n,x}` (NOT from the sampled guide).  `logAlignNodesProb`'s reverse-density membership
  guard (`mcmc.ts:682-691`) must get the SAME multi-pin env so a reverse path that un-pins a
  persistent match scores −∞ symmetrically.  Model the forward/reverse proposer pair on the F2.5b
  pinned-realign hook (`cluster/column-crp.ts:190`, `cluster/pinned-realign.ts:79`), which already
  resolves the SAME pins on the pre-move guide (forward) and the post-move MSA (reverse) by the
  invariant labels.  Prefer a DETERMINISTIC pin set (no rng ⇒ env-proposal Hastings 0).
- Gates: (1) NEW `_stat_db_minimal_envelope` flux gate (clone `_stat_db_tkfdp_topology` +
  `stat-tkfdp-topology-flux-db.ts`): chain on NNIA/PGA with the minimal env ON, bin by canonical
  (topology ⊕ alignment) key, per-pair flux balance `maxZ<4`, `maxDev<0.25`, non-vacuity.  Continuous
  branch lengths ⇒ flux (not exact-oracle), same rationale as `_stat_db_tkfdp_topology.test.ts:8-10`.
  (2) NEW `minimal-envelope-pins.test.ts` (clone `local-envelope-pins.test.ts:84-108`): enumerate
  every admitted path, assert all persistent pins stay matched + interior free.
- Default flip: minimal envelope ON only AFTER the flux gate is green; both off ⇒ bit-identical to
  today (`envcoords=null` exactly as `mcmc.ts:2322`).

## Risks (from the design pass)
- Direction-dependent envelope (the ~30× footgun) — build the pin set from invariant structure, not
  the forward guide.
- Asymmetric pin→DP-cell mapping (the `+1` must be applied identically at every pin).
- Wiring only one direction (pass the SAME env to forward SplitAndAlign + reverse density).
- RNG-replay drift (deterministic pin set ⇒ zero rng).
- Part-1 predicate too aggressive (conservative ⇒ a mixing regression at worst, DB-neutral since
  NNI/PG are exact).
- Empty/degenerate pin set ⇒ fall back to banded/full (no zero-width box).
