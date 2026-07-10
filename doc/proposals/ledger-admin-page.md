# Ledger admin page — design proposal

**Status:** proposal (2026-07-08, Ian). Not yet built.
**Goal:** a chain-owner / maintainer surface for the EvolBrew crowdsourcing ledger — distinct from the
solo-runner config page and from the public leaderboard. Everything here is an **admin action on a chain**,
authenticated by the chain's owner capability (not the public block-posting path). Companion to
`doc/archive/ledger-server.md` (the server) and the "Ledger admin options" note in
`doc/archive/evolbrew-roadmap.md`.

## Why a separate page
The solo config page produces a manifest and runs it locally; the leaderboard is public read-only. Neither is
where a maintainer *operates a crowdsourced chain*. These are owner-authenticated, low-frequency operations —
they don't belong on the runner page (a whole panel for them there would be premature, per the 2026-07-08
decision) and they must not be exposed to arbitrary contributors.

## Capabilities
- **Create chain(s)** — seed a new chain (or N parallel chains) from a manifest: pick the manifest, the epoch
  size N, the tier (`wasm-f64` bit-exact vs `gpu-f32` statistical), and the genesis state/seed. N-chains lets a
  maintainer run replicates (e.g. a GPU chain alongside a CPU reference for comparison).
- **Scheduling policy** — how the scheduler hands work to volunteers: which chains are active, relative
  priority/weighting across a maintainer's chains, per-chain concurrency, and the **max-iteration "finished"
  threshold** (when a chain reaches it, the scheduler stops presenting it as available work — the chain is
  complete).
- **Progress tracking** — per-chain height, iterations completed, confirmed vs unconfirmed blocks, contributor
  count, reputation-weighted concordance, ESS/convergence readouts (reuse the dashboard's diagnostics), and
  the compute-tier mix (which platforms/GPUs contributed — from the block `platform` attestation).
- **Signer allowlist (restrict contributions)** — a chain may be **restricted to a whitelist of signing keys**
  (opt-in): only allowlisted signers' blocks are accepted, for controlled/private/collaborator-only runs. This
  is an ACCESS control on *who may contribute*, orthogonal to the reputation/concordance trust model (which
  governs *which blocks are believed*). Default = open (anyone may contribute; trust is earned via
  concordance). The allowlist is a chain property the owner edits; enforced server-side at `postBlock`.
- **Close / reopen chains** — a maintainer can close a chain (no further blocks accepted; frozen for
  archival/publication) and reopen it (resume accepting work). Distinct from the "finished" threshold (which is
  a scheduling stop, not a hard close).

## Auth / trust
Owner-authenticated via the chain's owner capability URL / key (the ledger already mints capability URLs;
see `ledger-server.md`). Admin actions are signed by the owner key and server-verified. The signer allowlist +
close/reopen are owner-only mutations; the scheduler + progress are owner-readable.

## Open questions
- Which admin settings (if any) belong in the signed manifest vs are mutable owner policy? Current lean
  (2026-07-08): scheduling, allowlist, close/reopen, and the finished-threshold are **mutable owner policy, NOT
  in the manifest** — the manifest declares *what the result is*, not how the chain is operated.
- Multi-owner / delegated admin (a team operating a chain) — deferred.
- Relationship to the DynamoDbStore (the one remaining AWS piece) for a hosted multi-tenant admin surface.
