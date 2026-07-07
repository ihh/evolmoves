# EvolBrew ledger server — design outline (Ian, 2026-07-06)

The server side of the crowdsourcing ledger.  Companion to the client crypto foundation
(`ts/ledger/{identity,block,state-digest,transition}.ts`, shipped) and the roadmap's
"Verifiable crowdsourcing ledger" section.  **Deliberately thin for the first pass.**

## Layering (build in this order)
- **L0 — thin public record.** A DynamoDB layer that *verifies signatures*, *dedups*, *stores* blocks +
  state blobs, and *serves* them (public read).  No MCMC logic, no trust decisions.
- **L1 — simple assignment.** For a project (= a manifest), find the chain frontier(s) — the most recent
  state with no outgoing block — and hand one to the next volunteer.  Admin seeds N initial chains.
- **L2+ — reputation / redundancy / statistical anti-cheat / the audit tier.** Deferred.  Periodic jobs
  that build reputation, assign redundant work for corroboration, flag ESS/ASDSF anomalies, and adjudicate
  `wasm-f64` audit-tier disputes.

## Runtime
AWS **Lambda (Node) + API Gateway + DynamoDB** (serverless, cheap, scales; matches the project's existing
AWS use).  **The Lambda reuses `ts/ledger` directly** — `verifyBlock`, `linksTo` are the same code the
client signs with, so verification is never re-implemented.  Big state blobs (> DynamoDB's 400 KB item
limit) spill to **S3** (the DynamoDB item then holds an S3 pointer); small states inline.

## Data model — single-table DynamoDB (`EvolLedger`)
Entity-prefixed PK/SK so all L0/L1 access patterns are point-reads or narrow queries (no scans).

| Entity | PK | SK | Attributes |
|---|---|---|---|
| **Manifest** | `M#<manifestHash>` | `META` | the RunManifest JSON (the project config; pins model + — later — kernel hash + tier) |
| **Chain frontier** | `M#<manifestHash>` | `C#<chainId>` | `frontierStateHash`, `frontierHeight`, `frontierRng` (seedOut of the tip), `tier`, `status`, `leases[]` |
| **Block** | `M#<manifestHash>#C#<chainId>` | `B#<height:012d>#<blockId>` | the full `SignedBlock` + `receivedAt` |
| **State blob** | `S#<stateHash>` | `S` | serialized `ChainState` (cigartree JSON + extra) + rng, or an S3 pointer |

Access patterns (all indexed, no scans):
- **list a project's chains + frontiers** → Query `PK = M#<manifestHash>`, `SK begins_with C#`.
- **a chain's blocks in order** → Query `PK = M#<manifestHash>#C#<chainId>` (ascending height).
- **the chain tip** → same, `ScanIndexForward=false, Limit=1` (a backstop; the frontier record is the fast path).
- **dedup** → the Block SK embeds `blockId` (content address); a conditional `PutItem(attribute_not_exists)`
  makes re-submission idempotent (the wire protocol's "store + dedup").
- **fetch a state to continue** → GetItem `PK = S#<frontierStateHash>`.

**The frontier record is the key optimization:** rather than derive the frontier by scanning blocks, keep
`frontierStateHash`/`frontierHeight`/`frontierRng` on the per-chain record and advance it atomically on each
accepted submit.  So "find the most recent state with no outgoing block" is a single Query.

## API (thin)
- `GET /manifests/{h}` → the RunManifest (a volunteer needs it to configure the run).
- `GET /checkout?manifest=<h>[&chain=<id>]` → pick an open chain for the project (L1: round-robin / fewest
  leases), return `{ chainId, nextHeight, frontierStateHash, state, rng, tier }`.  Optionally write a
  short-TTL **lease** so two volunteers don't grab the same frontier at once (or omit leases and let the
  first submit win — see redundancy).
- `POST /submit` `{ block: SignedBlock, nextState }` →
  1. `verifyBlock(block)` — signature (L0).
  2. `block.prevStateHash === chain.frontierStateHash` (extends the current frontier) and
     `block.height === chain.frontierHeight + 1` and `block.manifestHash === <h>`.
  3. Idempotent `PutItem` of the Block (dedup on `blockId`) + the `nextState` blob (dedup on `stateHash`).
  4. **Conditional** advance of the frontier record: `frontierStateHash = block.nextStateHash`,
     `frontierHeight += 1`, `frontierRng = block.seedOut` — guarded on the old frontier (first-submit-wins;
     a late submit against a stale frontier 409s).
- `GET /chains/{manifest}/{chain}/blocks` and `GET /blocks/{id}` → the public record.

## L1 assignment algorithm (first pass — linear chains, first-submit-wins)
1. Admin posts the manifest + N **seed chains** (each `chainId` = a distinct RNG seed; each an independent
   parallel trajectory), frontier = the shared initial state.
2. `checkout`: choose the open chain with the fewest active leases (or round-robin), return its frontier
   state + rng + `nextHeight`.
3. Volunteer runs a fixed increment in-browser, `buildBlock(...)`s a signed block, `submit`s it.
4. The conditional frontier advance keeps each chain **linear**.  A block that extends a *stale* frontier
   (someone else advanced first) 409s → the client re-checks-out.  Result: a set of linear chains growing
   in parallel, exactly the wire protocol's model.

## Redundancy / forks (deferred to L2, noted now so L0/L1 don't preclude it)
The mass tier is `gpu-f32` (not bit-reproducible), so two volunteers extending the *same* frontier will
produce *different* valid next states — a legitimate **fork**, not fraud.  L2 turns each chain into a DAG:
assign a frontier to k volunteers, keep all valid branches (each a valid posterior sample), and use
agreement-within-tolerance + reputation + ESS/ASDSF anomaly detection as the anti-cheat.  L0's content-
addressed, append-only, signature-verified store already supports forks (a fork is just another Block with
the same `prevStateHash`); L1's "linear, first-wins" is the simplest starting policy, swappable for the DAG
policy without touching the data model.

## What L0/L1 explicitly do NOT do
No re-execution, no trust scoring, no bit-exact adjudication (that's the `wasm-f64` audit tier, L2+), no
kernel-hash enforcement yet (the manifest-schema field is pending).  The first pass is: a signed,
deduped, publicly-readable append-only log + a frontier-assignment broker.
