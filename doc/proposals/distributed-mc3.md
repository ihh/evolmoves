# Distributed MC³ over the EvolBrew ledger

**Status:** OPEN design proposal (2026-09-29). No LaTeX change is proposed: MC³ correctness
(`\secref{tkfdp-tempering}` swap criterion, the replica runner) is unchanged; only *where* the rung
blocks execute changes. The one new correctness obligation is the straggler rule (§5), which is a
statement about the existing MH swap move, not a new move.

## 1. Motivation

The shared ledger (`ts/ledger/`, api.evolbrew.org) distributes **independent** chains: each `chainId`
is a linear hash chain of fixed-size epochs, each a pure function of (manifest, checkpoint), verified by
re-running (`wasm-f64`) or by redundancy/reputation (`gpu-f32`). MC³ (`--replica`) is our strongest
mixing tool on hard protein posteriors, but its K rungs currently run on one machine (serial, or a
local worker pool with `--rung-concurrency > 1`). Distributing rungs across volunteers lets a ladder be
wider and each rung heavier than one browser tab can afford.

## 2. Why it fits

`runReplicaMCMC` (`ts/replica-mcmc.ts`) already has the ledger's shape:

- **Rung blocks are pure functions.** Every swap round, rung slot `c` runs `runMCMC(state, buildRungSubConfig(c, …))`
  for `swapInterval` iterations. The seed is `config.seed + c·1_000_003 + totalIterDone·31` — a function of
  **ladder position and round**, not carried RNG state — and the temperatures `(T_sub, T_indel, T_coup)[c]` and
  within-class `moveWeights` also belong to the position. Owned slots ride along via `resumeExtra`.
- **The swap step is small and deterministic.** It needs only the untempered per-rung energies
  `(f_sub, f_indel, f_coup)` and a dedicated stream `swapRng = seededRNG(seed + 0x99999)` (with a stored call
  count), sweeping adjacent pairs `c = 0..K−2` in order.
- **Label-swapping is already the parallel path.** With a worker pool, an accepted swap *relabels workers*
  (`pool.applySwap(c)`) — no state crosses the wire — and this is bit-identical to the serial path's state swap.

So the distributed protocol is: rung blocks computed remotely, plus a cheap "join" step between rounds.

## 3. Protocol

### 3.1 Identities

- **Lineage** `ℓ ∈ {0..K−1}`: one state trajectory. It keeps a linear hash chain with `chainId = runId/ℓ`,
  so `linksTo` (`ts/ledger/block.ts`) is unchanged: `prevStateHash` of round r+1 = `nextStateHash` of round r.
- **Slot** `c`: a ladder position (temperatures, seed derivation, move weights). The mapping
  `slotOf: lineage → slot` is a permutation that changes only at join blocks.

This is the parallel path's worker-relabelling exactly: lineage = worker, slot = rung.

### 3.2 Rung block

An ordinary `BlockClaim` with `steps = swapInterval`, `height = round`, plus a committed **`rungContext`**:

```
rungContext = { runId, round, slot, joinBlockId /* the join that assigned this slot */ }
```

Temperatures, seed, and move weights are *derived* from `(manifest, slot, round, join state)` — not
free inputs — so a verifier recomputes them instead of trusting them. `rungContext` goes inside the
signed digest (it changes the function being claimed).

Execution uses the replica runner's per-block seeding (`buildRungSubConfig`), **not** `runEpoch`'s
carried MT stream: a new `runRungBlock(cp, rungContext, manifest)` in `ts/ledger/` wraps the
`buildRungSubConfig` + `runMCMC` call. `runEpoch` is unchanged.

### 3.3 Join block

Produced once per round after all K rung blocks for that round exist:

```
JoinClaim = {
  runId, round, manifestHash,
  rungBlockIds[K],                 // indexed by slot
  energies[K] = (f_sub, f_indel, f_coup),
  swapRngIn, swapRngOut,           // call counts on the swapRng stream
  slotOfIn[K], slotOfOut[K],       // the permutation before / after the sweep
  swapStats, ladderOut?, moveWeightsOut?   // adaptive ladder / adaptive weights, if enabled
}
```

**Verification is always audit tier.** `energies` are recomputed at `wasm-f64` from the K committed
`nextState`s (one likelihood evaluation per rung, i.e. `makeRungComponents`), then the sweep is
replayed. Even when rung blocks are `gpu-f32` (statistical trust), the swap decision is bit-exact. This
closes the obvious attack of fudging an energy to win the cold slot. Anyone can produce a join block;
it is a pure function of committed data, so duplicates are identical and deduplicated by id.

Ladder adaptation (`adaptLadder`) and adaptive move weights (#71) live entirely in the join block as
functions of committed swap history. That keeps the existing diminishing-adaptation argument, and every
adaptation step can be verified.

### 3.4 Samples

Posterior samples are the thinned states of whichever lineage held slot 0 in each round, read off the
join chain. Hot-rung blocks are real work credited by `rank.ts` like any block (verified `steps`). Any
cold-slot weighting is a policy decision, not a correctness one.

### 3.5 Server

Stays plugin-agnostic and judgement-free, as today: it stores rung + join blocks, exposes
"open work for round r" (the K `(lineage, slot)` assignments), and never evaluates a likelihood.
New storage: a `JoinsTable` alongside blocks (all three `StoragePort` stores + SAM).

## 4. The acceptance gate

**A distributed run must be byte-identical to `runReplicaMCMC` with the same manifest.** Build a local
harness in which K in-process "volunteers" produce rung blocks (in arbitrary order, including mid-block
resume via `epochIter`) and a join producer advances rounds. Then assert:

1. the cold-chain trace and final state are byte-identical to `--replica --rung-concurrency 1`;
2. every rung block and join block re-verifies;
3. a tampered energy, permutation, or `rungContext` fails verification.

This is the correctness proof. Nothing downstream needs a new DB gate, because the executed kernel is
the existing, DB-validated replica runner.

## 5. Stragglers — the one real correctness trap

MC³ needs a barrier: round r's join needs all K rung blocks. The tempting fix — *attempt only the swaps
whose rungs are ready* — **breaks detailed balance.** Rung runtime depends on its state (longer
alignments and deeper trees are slower), so choosing which swap moves to attempt by readiness is a
state-dependent move selection whose proposal probability is not accounted for.

**Rule:** which swaps are attempted in a round must be a function of `(manifest, round)` only (the
current full adjacent sweep), never of arrival time or of which volunteer is up. Safe latency tools:

- **Reassignment.** A rung block is a pure function of its inputs, so after a timeout any volunteer may
  compute it (from the lineage's last checkpoint; the partial-epoch `epochIter` resume already gives
  bit-identical blocks from chunked work). First valid block wins; `wasm-f64` duplicates are identical.
- **Redundancy.** Assign each (lineage, round) to r volunteers; this also serves the `gpu-f32` quorum.
- **Large `swapInterval`.** Pay the barrier rarely; swap acceptance per round is unaffected.
- **Speculative continuation is NOT allowed** past an unresolved join for any lineage (its next slot,
  and therefore its temperature and seed, is unknown).

## 6. Blockers and scope

- **Plugin terms / Mode 2.** Remote rungs rebuild the target from the manifest, which needs a term-codec
  spec per active term. This is the same blocker as local `--rung-concurrency > 1` for Mode-2 tree priors
  (task #37 follow-up). v1 scope = what the local parallel path already supports; fixing the codecs
  unblocks both.
- **Adaptive ladder / adaptive weights** are serial-path-only locally today (`adaptLadder`,
  `adaptMoveWeights`). Moving them into the join block (§3.3) is what lets them run distributed; the §4
  gate must include a run with each enabled.
- **`finalTarget` overrides** are refused on the parallel path today and stay refused in v1.
- **State transfer.** Only on reassignment (fetch the lineage checkpoint). Normal rounds move scalars +
  hashes only.
- **`gpu-f32` rung blocks** carry statistical trust, as for independent chains. The join is still exact
  given the committed states; a forged-but-plausible rung state is a dispute/bisection matter (the
  deferred fraud-proof protocol), not a join matter.

## 7. Increments

1. `BlockClaim` gains an optional `rungContext` (absent ⇒ digest unchanged ⇒ existing blocks and ids
   byte-identical); `JoinClaim` type + `verifyJoin`; `runRungBlock` wrapping `buildRungSubConfig`.
2. The local multi-volunteer harness + the byte-identity gate of §4 (the make-or-break test).
3. Server: `JoinsTable`, round/work-assignment routes, timeout + reassignment, optional redundancy.
4. EvolBrew UI: "contribute a rung" in the existing contribute flow; the cold-slot trace in the results view.
5. Mode-2 / plugin term codecs (shared with the local parallel-rung follow-up).

## 8. Open questions

- Should `runId` be a separate manifest-pinned identifier, or `manifestHash` itself (one MC³ run per manifest)?
- Is the fixed adjacent sweep the right swap schedule at large K, or should the manifest pin a
  deterministic even/odd alternation (allowing both halves of a round's swaps to be computed independently)?
  Either choice is DB-safe as long as it depends only on `(manifest, round)`.
- Credit policy for hot rungs vs the cold rung (§3.4).
