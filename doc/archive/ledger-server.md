# EvolBrew Ledger Server — architecture

A distributed **proof-of-computation ledger** for crowdsourced MCMC. Volunteers extend chains of exact,
reproducible epochs; the server schedules work, verifies posted blocks, deduplicates them, and maintains a
reputation-weighted leaderboard. The "proof" is **bit-exact reproducibility** (the WASM-everywhere determinism
work) plus **reputation-weighted concordance** (independent volunteers posting the *identical* next block).

Centralised now (one server) as a convenience; the design is intrinsically distributed — a block is a
self-contained, signed, independently-verifiable claim, so the "server" is only an index + scheduler.

---

## 1. Shape (FaaS-ready)

```
Express shell (routing only)
   └─► stateless handler fns  (submitManifest · getWork · postBlock · leaderboard)
         └─► StoragePort  (SqliteStore now → DynamoDbStore later)
   [cron] recomputeReputation  (standalone script → EventBridge-scheduled Lambda later)
```

- The **Express shell** does nothing but parse/route/serialise. Each endpoint is a pure
  `handler(port, input) → output` — a future Lambda with zero code change.
- All persistence goes through the **`StoragePort`** interface; no handler touches SQL. The interface is
  key-access / single-table-friendly (no multi-row transactions the handlers depend on) so a DynamoDB impl
  drops in.
- Crypto/block/epoch logic is **reused from the kernel** (`ts/ledger/{identity,block,epoch,state-digest}.ts`);
  the server is a thin consumer, never a re-implementation.

## 2. Identity & auth — no passwords

The **Ed25519 signing key IS the identity** (`ts/ledger/identity.ts`). Everything else follows:

- **Manifest ownership** → the owner signs the manifest; the signature is the proof (and the future login).
- **Visibility** (private data vs public leaderboard) → two **unguessable capability URLs**. No auth server;
  composes with a real access layer later.
- **Email** (optional, in the manifest) → contact / future account-linking, **not** password recovery. Key
  loss ⇒ mint a new key.
- **Accounts/payments** are a future overlay (an account *owns* a home key, proven by signing). Not built,
  not precluded.

### Multi-key consolidation (mutual KeyClaim)
A user on several browsers has several keys. A **home key cross-signs** the browser keys and the leaderboard
merges the cluster into one identity. **Fix required:** `block.ts:signKeyClaim` today has only the home key
sign — that lets a home key falsely claim a high-rep key it doesn't control. Make it **mutual**: the
ephemeral/browser key must **counter-sign** ("yes, home owns me"); merge a cluster only when *both* signatures
verify. (This is also the anti-poaching guarantee for consolidation — you can only merge keys you hold.)

## 3. Data model

| Table | Key | Fields |
|---|---|---|
| **manifests** | `manifestId = H(M, data, N)` | manifest (model+data+epoch-size N), `ownerPubkey`, `ownerSig`, `email?`, `createdAt` |
| **blocks** | `blockId` | `manifestId`, `chainId` (seed), `height`, `prevBlockId`, `nextStateHash`, `seedIn`, `seedOut`, `signer`, `signature`, `tier`, `postedAt`, `firstPoster` |
| **keyclaims** | `(home, ephemeral)` | `homeSig`, `ephemeralSig` (both required) |
| **reputation** | `signerId` | `reputation` (recomputed), `lastUpdated` |

`blockId`, `blockDigest`, `verifyBlock`, `linksTo` come from `ts/ledger/block.ts`; the epoch/state machinery
(`LedgerCheckpoint`, `runEpoch`, `serializeCheckpoint`, `verifyCheckpointChain`) from `ts/ledger/epoch.ts`.

## 4. Concepts (precise)

- **Chain** = one seed's trajectory from a manifest's genesis. A manifest has *many* chains (independent
  posterior samples); anyone may seed as many as they like.
- **Block / epoch** = exactly **N** iterations (N immutable per manifest), `f(X, M, N, S) → (X', S')`, signed.
  N does double duty: the ledger block size **and** the trace thinning interval.
- **Concordant blocks** = independent signers posting the **byte-identical** next block on the same parent.
  Because `f` is deterministic, honest volunteers always agree — **concordance is the verification**. It
  defends against independent bugs (they won't coincide on the same wrong block).
- **Confirmed transition** = a parent whose concordant children's **summed signer reputation ≥ `THRESHOLD`**.
  Reputation-weighting is what defends against Sybil collusion (many cheap identities posting a fake
  concordant block sum to ~0 reputation).

## 5. Handlers

### `submitManifest(manifest, ownerSig)`
Open: anyone who signs may post. Verify `ownerSig` against the manifest digest; store. The owner (or anyone)
may then seed chains (genesis blocks, distinct seeds). Genesis anchors on `H(M)` + `H(genesis state)`.

### `getWork(manifestId)` — the scheduler
1. Pick a **chain**, weighted toward **shorter** ones (spread effort ⇒ many chains of moderate length for
   good coverage; spawn a fresh seed if all chains are long).
2. Within that chain return the **earliest under-confirmed** block = the next block after the longest
   fully-confirmed prefix. Sequential confirmation: never build k+1 on an unconfirmed k. The volunteer either
   **confirms** it (re-run → post the identical child) or, if it's childless, **extends** it.
3. **Cooldown**: don't hand out a block extended in the last *T* seconds (avoid two volunteers redundantly
   extending the same parent).
4. Return `{ state, seedOut, manifest }` (the resume checkpoint).

A contested block self-heals: a discordant fork just means the concordant child keeps accruing reputation
until it crosses `THRESHOLD`, and the frontier advances.

### `postBlock(signedBlock)`
1. **Verify the signature** (`verifyBlock`); reject if bad.
2. **Check linkage** (`linksTo` the claimed parent, right manifest/height); reject orphans.
3. **Dedup by `blockId`**: if new, record the signer as **`firstPoster`** (discovery). If it already exists,
   this post is a **confirmation** — record the confirming signer, **do not** overwrite `firstPoster`.
4. **Anti-poaching**: discovery credit binds to `firstPoster` (earliest `postedAt`); copying a freshly-posted
   block off the feed earns only a *confirmation* edge, never the discovery.

### `getLeaderboard()`
Read `reputation`; aggregate across each signer's mutually-cross-signed key cluster.

### `recomputeReputation()` — periodic
The reputation model (§6). Standalone script → future scheduled Lambda.

## 6. Reputation — EigenTrust / personalised-PageRank on a proof-of-work endorsement graph

**The endorsement graph is derived, not declared, and proof-of-work-backed.** When veteran Y independently
re-runs and posts the byte-identical block newbie X discovered, that concordance *is* an endorsement — an edge
**Y → X**. Forging an edge requires actually re-running X's N-iteration transition, so unlike a hyperlink,
every trust edge costs real computation.

**Reputation is the anchored eigenvector:**
```
r = (1 − d)·p  +  d·Cᵀ·r
```
- `C[Y][X]` = Y's row-normalised endorsement weight toward X (share of Y's confirmations landing on blocks X
  discovered). Row-normalisation caps any one signer's outflow.
- `p` = a pre-trusted **anchor** distribution (maintainers + a small **base for verified IDs**). The anchor is
  the Bayesian prior and the Sybil defence: a closed Sybil ring has ~0 inflow from the anchors, so ~0 rank,
  *and* each fake endorsement still costs a real re-run. It's also the bootstrap for the zero-rep newcomer.
- Fold in each signer's own **Beta** concordant-vs-discordant *rate* as a self-weight (reliable-because-
  accurate, separate from trusted-because-endorsed).
- **Penalise discordance** — a signer whose child disagrees with the concordant consensus (a determinism bug
  or fraud; also a free kernel-correctness alarm). Discordance is handled here, not in the scheduler.
- **Recency-decay** edges so reputation tracks current behaviour.

Solve by power iteration each cycle. The `ledger.tex` appendix formalises this as the mean-field / eigenvector
fixed point of a Bayesian trust model (latent signer honesty `θᵢ ~ Beta`, latent block correctness,
concordance as the likelihood) — that's the probabilistic justification, not a heuristic. Lineage: PageRank
(Brin & Page), EigenTrust (Kamvar et al.), Beta reputation (Jøsang & Ismail).

**Mechanism check (the newbie/veteran story):** a veteran Y confirming newbie X's block adds edge Y→X with
weight ∝ `r_Y`, so X's rank jumps ≈ `d·r_Y` on the next recompute — a lot, because Y is trusted. A hundred
newbies confirming add ≈ 0. That's PageRank's "a link from a high-rank node is worth more," now
proof-of-work-real: Y's endorsement cost Y a re-run.

## 7. AWS translation (design targets)

| Now | Later |
|---|---|
| Express route | API Gateway → **Lambda** (per handler) |
| `SqliteStore` | `DynamoDbStore` (single-table; `blockId`/`manifestId`/`signerId` as keys) |
| `recomputeReputation` script | **EventBridge**-scheduled Lambda |
| local files / env config | S3 (large states) + SSM/env |

The handlers being pure `(port, input) → output` and the `StoragePort` being key-access-only are exactly what
make this lift-and-shift, not a rewrite.

## 8. Status — SHIPPED (2026-07-07)

All of it is built, tested, and committed under `ts/ledger/` (10 test suites / 41 tests):

| Piece | File | Tests |
|---|---|---|
| Reputation (anchored PageRank + consolidation) | `reputation.ts` | `ledger-reputation.test.ts` |
| Mutual-KeyClaim (both signatures) | `block.ts` | `ledger.test.ts` |
| StoragePort + InMemoryStore | `storage.ts` | (via handlers) |
| SqliteStore (persistent) | `sqlite-store.ts` | `ledger-sqlite-store.test.ts` |
| Handlers (submit/post/keyclaim/work/recompute/leaderboard/data/board) | `ledger-handlers.ts` | `ledger-handlers.test.ts` |
| Capability-URL views (data / board) | `ledger-handlers.ts` | `ledger-handlers.test.ts` |
| HTTP shell | `server.ts` | `ledger-server.test.ts` |
| Host-agnostic client | `ledger-client.ts` | `ledger-client.test.ts` |
| Browser wiring (post each epoch) | `web/src/ledger/post-epoch.ts`, `useSampler.ts` | (e2e via client) |

The math is in `doc/tex/ledger.tex` (`\secref{ledger}`, amendment waiver). Run the server:
`LEDGER_DB=ledger.db LEDGER_ANCHORS="<pubkeyHex>:1" npm run ledger-server` (in-memory if `LEDGER_DB` unset).

**Remaining (deployment, not code):** a `DynamoDbStore` (same `StoragePort`, single-table) + the
API-Gateway→Lambda + EventBridge wiring when EvolBrew goes to AWS; a UI to paste a ledger URL into the run.
Reuses `ts/ledger/*` throughout; the server stays a thin, testable consumer of the kernel's crypto + epoch
machinery. See also `doc/plans/wasm-everywhere.md` (the bit-exactness this ledger's verifiability rests on).

## 9. Execution tiers & GPU reputation

A chain runs at one of two execution tiers (`ts/ledger/block.ts:LedgerTier`): **`wasm-f64`** (bit-exact,
cross-engine reproducible) or **`gpu-f32`** (WebGPU, *not* bit-reproducible). The tier is a **signed,
immutable manifest field** (`ManifestRecord.tier`, default `wasm-f64`) — part of what `manifestId` commits to,
so a chain's trust class is fixed at creation and a consumer of its results knows from the manifest whether
they are bit-exact-verifiable or statistically-trusted. `postBlock` rejects any block whose `tier` ≠ the
manifest's tier. **Chains are single-tier** (see "no mixing" below).

### Why GPU blocks cannot be verified by recomputation
The MCMC chain is a *branching* dynamical system, not smooth chaos: each iteration's accept/reject test
`log u < logHR` and discrete topology/alignment moves mean a ~1e-7 float32 difference need only straddle one
acceptance boundary to flip an accept into a reject — after which the two trajectories take different
topologies and are **independent**. So `P(two runs still identical after n steps) ≈ (1−p)ⁿ → 0` quickly. After
divergence a *correct* and a *buggy* GPU run both produce endpoint states that are just draws from the
posterior; their state-distance is the posterior's own spread, **independent of correctness**. There is no
tolerance band separating right from wrong — only the sampled *distribution* differs, so only a per-chain,
many-sample distributional test can say anything, and that is the convergence-diagnostic research problem, not
a per-block verifier. Hence **GPU blocks are not verified per-block.**

### Reputation is tier-partitioned; trust flows CPU → GPU through the signing key
- **`rep_cpu`** is the EigenTrust of §6, computed **only from `wasm-f64` concordance edges** (GPU blocks are
  never byte-identical, so they contribute no concordance edges anyway — the graph is naturally CPU-only).
- **`rep_gpu(key) = α · rep_cpu(key)`** (`α < 1`, default 0.5): a signer's GPU output is trusted in proportion
  to the *bit-exact* reputation they have earned, on the **same signing key**. There is no GPU-derived
  reputation, because GPU work can't be verified per-block. This **relocates Sybil resistance to the CPU
  tier**: you cannot earn GPU trust without first doing verifiable, proof-of-work-backed CPU work. A GPU-only
  key has `rep_gpu = α · 0 = 0`.
- A `gpu-f32` chain has **no confirmation gate** (nothing can be confirmed by re-run), so its scheduler simply
  extends the frontier; `rep_gpu` weights *whose* GPU contributions the leaderboard credits, not a
  confirmation threshold.

### Deferred: the distributional audit (closes the defection gap)
The one residual risk in the CPU→GPU transfer is a high-`rep_cpu` signer defecting on GPU undetectably.
Bound it later with the only viable slice of "statistical tolerance": periodically compare a signer's GPU
chains against a `wasm-f64` reference on the same manifest, and dock **`rep_gpu`** (never `rep_cpu`) for a
signer whose GPU chains systematically sample the wrong posterior. Per-chain, many-sample, not a per-block
verifier — a slow reputation adjuster, deferred until there is collected GPU data to calibrate it.

### No mixed-tier chains
A `gpu-f32` block is non-reproducible, so a `wasm-f64` block built on top of it resumes from a state no
verifier can reproduce — **one GPU block poisons the entire verifiable suffix**. Mixing gains nothing over
pure chains and destroys the clean per-chain trust tier, so a chain is single-tier by the manifest's `tier`.

### Exposure (UI + CLI)
The tier is honestly coupled to the compute backend — you can't claim bit-exact while running GPU. The EvolBrew
UI derives it from the compute-backend radio ("CPU/WASM — bit-exact" vs "GPU — statistical"); the CLI's `--gpu`
flag does the same (default off ⇒ CPU/WASM/`wasm-f64` + bit-exact & reproducible; on ⇒ WebGPU/WGSL/`gpu-f32`,
faster but not bit-reproducible). Node WebGPU comes from the `webgpu` npm package via `ts/webgpu/host.ts`,
with per-op CPU fallback when no device is present. `--ledger-tier` additionally lets a manifest author
*declare* a crowdsourced chain's accepted tier.

Spec: `doc/tex/ledger.tex` `\secref{ledgertiers}`.

## 10. Reproducibility firewall (SHIPPED 2026-07-08)

The `wasm-f64` audit tier requires the MCMC trajectory to be a **pure function of `(manifest, checkpoint)`**
— checkpoint = `history + extra + rngState + moveState`. Everything else is a leak. This arc closed them all,
enforced so they can't regress. Design record + memory: `project-reproducibility-firewall`.

### The firewall lint
`ts/__tests__/kernel-firewall-guard.test.ts` scans the kernel closure (ts/ minus cli/io/experiments/webgpu/
wasm-shims/tests/ledger-server) and fails on any `process.env`, `Date.now`/`performance.now`/`new Date`,
`Math.random`, or `fs` — `WIDENING_BACKLOG` **empty**. 9 boundary/orchestration files are `isExempt` with
documented reasons (their ambient reads are run-scoped and never feed the chain). This is the durable guard,
the same ratchet as the det-math seam-guard.

### What each leak class became
- **Env vars** (~16 kernel reads): trajectory leaks DELETED (`EVOLMOVES_DISABLE_EIGEN_EXPM`,
  `DYNFIELD_REPAIR_AGENT_VERSION`); cache toggles DELETED (caches always on); diagnostics RELOCATED to
  set-once/param hooks; the WASM/TS backend → `ts/backend-policy.ts` `setBackend`/`getBackend` (default wasm),
  `DISABLE_WGSL` → `setGpuPolicy('neither')`. No CLI `--backend` flag (deliberate — programmatic/test API only).
- **Time**: removed `MCMCConfig.maxWallClockSeconds` + the kernel `Date.now`. The wall-clock limit is now a
  **caller property** — `ts/run-controls.ts` `wallClockShouldStop(seconds)` builds the `shouldStop` the caller
  passes in; callers keep their 1800 s default. Added `MCMCResult.iterations` (actual count run).

### Partial epochs — external interruption is fine
A chain may run FEWER than N iterations (wall-clock / `shouldStop` / `targetESS`); it just can't be **posted**
until `iteration mod N == 0`. `runEpoch` returns a resumable mid-epoch checkpoint (`LedgerCheckpoint.epochIter`
+ frozen `epochStart` anchors) with `height`/`blocks` unchanged; the block is produced only at the N-boundary
and spans the whole `[start, start+N]`, so **997 + 3 more iterations ≡ one continuous 1000-iteration epoch,
bit-for-bit** (`burnIn:0` + `adaptMoveWeights:false` make the trajectory iteration-index-independent). Kernel-
side auxiliary move state (adaptation, dynfield's round-robin cursor) rides `moveState` alongside `rngState`.

### Provenance attestation (signed, not in `blockId`)
Blocks carry `code: CodeProvenance` + `platform` as a signed attestation the poster's signature covers
(`digestFields(ATTEST_DOMAIN, [blockId, canonicalJson(code), canonicalJson(platform)])`) but which is **NOT in
`blockId`** — so two honest posters producing the same transition still collide on `blockId` (concordance
intact), while the provenance is non-strippable + tamper-proof. `CodeProvenance` is extensible (sorted-key
`canonicalJson` ⇒ forward-compatible); `hash`/`commit`/`dirty` are build-baked (`scripts/emit-kernel-provenance.mjs`).

### `manifestRole` — a CLIENT-side pre-flight, not a server gate
`OptionSpec.manifestRole ∈ {binding, non-binding, tier-forcing}` (guard-tested — every option must declare one).
The check is **client-side only**: the server stays reproducibility-agnostic because concordance already
self-excludes non-reproducible manifests (they never confirm), and a server whitelist would centralize plugin
approval — which we explicitly rejected (a deterministic third-party plugin earns trust via concordance, no
admin blessing). `non-binding` → warn + post; **`gpu` = `tier-forcing` → decline to post** (a manifest declares
WHAT the result is, not HOW; `gpu` is an unenforceable/uncheckable "how", already recorded in the platform attestation).
