# Desktop build: what it needs from the native engine

**Status: open requests, not decisions.** *(Created 2026-09-26; revised the same day for the
all-Rust engine.)*

This file exists so there is **one short path** to hand the Rust-port work, instead of asking it to
read a UI proposal. It is the single source of truth for these items; the desktop design that
motivates them is `doc/proposals/evolbrew-mega-lessons-ui.md` §4, which points here.

> **This file amends nothing in `doc/plans/rust-port.md`.** That plan is being executed on its own
> branch and owns every decision about the engine. What follows is a downstream consumer stating what
> it would need in order to exist; each item is for that plan to accept, defer, or reject.

## Changed since the first version (if you already read this file)

The first version listed **four** requests and assumed the TypeScript worker would keep computing the
UI's derived payloads. Ian's clarification (2026-09-26) — *the entire engine moves to Rust, all MCMC
orchestration included; only the web UI stays TypeScript* — changes that:

- **New request 1 (generated protocol types).** Did not exist before, and it is now the top item.
- **Request 2 grew.** "A streaming per-sample progress sink" → **emit the full `FromWorker` message
  set**, including the three derived payloads the TS worker computes today (`LiveSnapshot`,
  `RunSummary.classEss`, `ResultsMsg`). Those computations now move to Rust too.
- **Request 3 (capabilities) gained a GPU half** — report the detected adapter and which optional
  capabilities are actually enabled, because native and WASM will run different GPU capability sets.
- **Requests 4 and 5 (exec mode in artifacts; engine-agnostic `MCMCSnapshot`) are unchanged** — they
  were 3 and 4 before.

Nothing was withdrawn, and nothing here amends `rust-port.md`.

## Context

**Assumption (Ian, 2026-09-26): the entire engine moves to Rust — all MCMC orchestration included.
The only thing staying in TypeScript is the web UI.**

That makes the desktop build straightforward and the boundary sharp:

- The **front end is the same code** for evolbrew.org and the desktop app. Electron's renderer is
  Chromium, so `web/` builds unchanged — same React/TSX, same CSS, same NGL and react-msaview.
- The **engine is the same Rust**, compiled two ways: to WASM for the browser, and to a native binary
  the desktop app runs as a **sidecar process**. The FFI boundary is crossed once per *run*, not once
  per kernel call — which is what distinguishes this from the napi-rs addon `rust-port.md` §4.1
  considered and rejected.
- The desktop's native sidecar reaches **native GPU** (`rust-port.md` §7.3) — Vulkan / Metal / DX12
  via wgpu, with the larger buffers, push constants, f64, timestamp queries and subgroups the browser
  WebGPU spec forbids. The renderer's own WebGPU is then only for visualisation.

## The protocol is the contract — and it is already written

The UI has never called the kernel directly. It posts typed messages across a Worker boundary,
defined in `web/src/sampler-protocol.ts` and owned by `web/src/useSampler.ts`:

- `ToWorker` = `start` (carrying the `RunManifest`) · `runMore` · `cancel`
- `FromWorker` = `setup` · `progress` · `sample` · `msa` (a `LiveSnapshot`) · `results`
  (`ResultsMsg`) · `done` (a `RunSummary`) · `diag` · `error`

Web and desktop differ **only** in what sits behind that boundary — a Worker running WASM, or IPC to
the native sidecar. Every panel above `useSampler` is untouched either way.

**The consequence of the all-Rust decision is that this protocol stops being a browser implementation
detail and becomes the engine's public API.** Several `FromWorker` payloads are things the TypeScript
worker currently *computes* rather than passes through:

| Payload | What it carries today |
|---|---|
| `LiveSnapshot` (`msa`) | Leaf **and** ancestral rows in one deterministic ladderized order, per-row tree x-coordinates, parent-row indices, plus the optional K-draw "boil" of ancestral posterior samples |
| `RunSummary.classEss` (`done`) | Per-move-class ESS and wall-clock, combined into the ESS-per-second guidance |
| `ResultsMsg` (`results`) | MEA consensus alignment, MCC consensus tree (plain and clade-annotated Newick), MEA/MCC scores, per-column reliabilities |

Under the all-Rust plan those computations move into Rust, so **the engine has to emit these messages,
not just raw samples**. That is a bigger ask than "stream progress", which is why it is stated here
rather than assumed.

## The requests

Each is cheap if considered while the engine is being built and awkward to retrofit. In rough order of
how expensive they are to add late:

1. **Generate the protocol types from Rust, don't hand-maintain two copies.** If the engine emits
   these messages, define them once as Rust types and generate the TypeScript (`serde` + `ts-rs` /
   `typeshare` / `schemars`), with `sampler-protocol.ts` becoming generated output rather than a
   hand-written file. Two hand-maintained copies of a 9-variant discriminated union across a process
   boundary will drift, and the drift shows up as a silently blank dashboard panel rather than a
   compile error.
   *Why now:* it is a project-structure decision, not a code change, and it is nearly free at the
   start.

2. **Emit the full message set, streaming.** Per-sample and per-epoch messages on stdout (JSONL or
   framed msgpack), covering the `FromWorker` variants above — not only end-of-run outputs. The
   desktop dashboard shows the same live trace, live MSA and ESS guidance the browser does, and it can
   only do that if the engine streams them.
   *Why now:* threading progress emission through a run loop afterwards is invasive; leaving the seam
   in place while the loop is written is nearly free. (The existing `--nn-log-trajectories` JSONL sink
   is the precedent for the mechanism, not for the message set.)

3. **A capabilities query.** `evolmoves-native capabilities --json`: the plugin set the engine supports
   (`nativeSupported`), version, build fingerprint, available execution modes, and — importantly, given
   the native GPU ambition — **the detected GPU adapter and which optional capabilities are actually
   enabled** (f64, push constants, timestamp queries, subgroups, buffer limits). Also that the binary
   runs correctly with no GPU present.
   *Why now:* without it the desktop app hardcodes a support list that drifts. The GPU half matters
   because the native and WASM builds will run *different* GPU capability sets, so the app should be
   able to tell the user which numeric tier actually produced their run rather than guessing.

4. **Execution mode recorded in the output and in the checkpoint.** A desktop user wants throughput —
   threads, reordered reductions — which the ledger's audit tier forbids (`rust-port.md` §6). If the
   artifact states which mode produced it, audit-tier eligibility is a property of the artifact that
   any consumer can check, rather than an assumption living in UI code. The web app already has the
   shape of this gate (`contributeBackendOk` disables contribution on the non-reproducible backend).
   *Why now:* it changes output/snapshot **contents**, and format decisions are the expensive kind to
   revisit.

5. **Keep `MCMCSnapshot` engine-agnostic.** P3 already targets `--resume` interoperating across builds;
   keeping the snapshot free of native-only fields extends that to **cross-engine** resume, so a run
   started in the browser on WASM can be finished on the desktop natively, and vice versa.
   *Why now:* free to preserve, expensive to remove once present.

## What this does not ask for

- No change to the determinism rules of `rust-port.md` §6. They already cover the hazard the desktop
  build would otherwise have raised (`libm` transcendentals diverging between wasm-std and platform
  libm), and item 4 exists precisely so a throughput-mode desktop run cannot be mistaken for an
  audit-tier one.
- No new run contract. The `RunManifest` remains what starts a run, on both backends.
- No commitment to a shell, a bundler, or a release channel. Those are the desktop build's problems.
