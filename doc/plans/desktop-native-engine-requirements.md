# Desktop build: what it needs from the native engine

**Status: open requests, not decisions.** *(Created 2026-09-26.)*

This file exists so there is **one short path** to hand the Rust-port work, instead of asking it to
read a UI proposal. It is the single source of truth for these four items; the desktop design that
motivates them is `doc/proposals/evolbrew-mega-lessons-ui.md` §4, which points here rather than
restating them.

> **This file amends nothing in `doc/plans/rust-port.md`.** That plan is being executed on its own
> branch and owns every decision about the engine. What follows is a downstream consumer stating what
> it would need in order to exist; each item is for that plan to accept, defer, or reject. Nothing
> here is a commitment made on its behalf.

## Context in one paragraph

The planned desktop build (Electron or Tauri — undecided, and deliberately not a blocker) packages the
existing EvolBrew renderer and runs the **P3 native binary as a sidecar process**, crossing the
FFI boundary **once per run** rather than once per kernel call. That is what makes it different from
the napi-rs addon `rust-port.md` §4.1 considered and rejected: the per-call cost that ruled the addon
out does not arise. The IPC protocol already exists and needs no design — it is the existing
`manifest.json` + `evolmoves launch` contract. The bundled WASM engine remains the per-run fallback,
selected via the `nativeSupported` plugin flag of §4.3.

**Consequence worth noting:** because the sidecar is an ordinary native process, the native GPU work of
`rust-port.md` §7.3 is reachable from the desktop app **regardless of which shell renders the UI**. The
shell's webview constrains only the renderer-side WebGPU path used for visualisation. The GPU ambition
therefore does not depend on, and should not be gated by, the Electron-vs-Tauri decision.

## The four requests

Each is cheap if considered while P3 is being built and awkward to retrofit afterwards. In rough order
of how expensive they are to add late:

1. **A capabilities query.** Something like `evolmoves-native capabilities --json`, reporting: the
   plugin set the native engine supports (`nativeSupported`), version, build fingerprint, the available
   execution modes, and — if the GPU feature is compiled in — the detected adapter and which optional
   capabilities it offers. Also useful: that the binary runs correctly with **no GPU present**, so the
   desktop app need not probe before launching.
   *Why now:* without it the desktop app hardcodes a list of what the native engine supports, and that
   list will drift silently as plugins are ported.

2. **A streaming progress sink.** Per recorded (thinned) sample on stdout as JSONL, so the desktop can
   show the live trace and diagnostics the browser Worker already shows, rather than waiting for the run
   to finish. There is precedent in the existing per-move JSONL trajectory logger
   (`--nn-log-trajectories`); the ask is only that the native runner keep a **generic per-sample
   callback** rather than writing outputs solely at completion.
   *Why now:* threading a progress callback through a run loop afterwards is invasive; leaving the seam
   in place while the loop is being written is nearly free.

3. **Execution mode recorded in the output and in the checkpoint.** A desktop user wants throughput —
   threads, reordered reductions — which the ledger's audit tier forbids (`rust-port.md` §6). If the
   artifact states which mode produced it, audit-tier eligibility becomes a property of the artifact
   that any consumer can check, rather than an assumption living in UI code. The web app already has the
   shape of this gate (`contributeBackendOk` disables contribution on the non-reproducible backend).
   *Why now:* it is a change to output/snapshot **contents**, and format decisions are the expensive
   kind to revisit.

4. **Keep `MCMCSnapshot` engine-agnostic.** P3 already targets `--resume` interoperating across builds;
   keeping the snapshot free of native-only fields extends that to **cross-engine** resume, so a run
   started in the browser on WASM can be finished on the desktop natively, and vice versa. That is a
   genuinely good feature and it costs nothing so long as nothing native-specific creeps in.
   *Why now:* free to preserve, expensive to remove once present.

## What this does not ask for

- No change to the determinism rules of `rust-port.md` §6. They already cover the one hazard the desktop
  build would otherwise have raised (`libm` transcendentals diverging between wasm-std and platform
  libm), and item 3 above exists precisely so a throughput-mode desktop run cannot be mistaken for an
  audit-tier one.
- No new IPC or serialisation format. The manifest is the contract.
- No commitment to a shell, a bundler, or a release channel. Those are the desktop build's problems.
