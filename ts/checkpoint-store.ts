/**
 * Pluggable checkpoint storage for the MCMC runners (web-readiness §2-D/§3).
 *
 * The single-chain runner (`ts/mcmc-runner.ts`) and the replica runner
 * (`ts/replica-mcmc.ts`) persist a periodic chain snapshot for kill/resume.
 * Historically they wrote it straight to disk via `fs.writeFileSync` /
 * `fs.readFileSync` — the ONLY node-builtin dependency in either module, and the
 * thing that kept them out of a browser / Web-Worker bundle.  This module lifts
 * that behind a small {@link CheckpointStore} interface so the runners depend on
 * the INTERFACE, not on `fs`:
 *
 *   - {@link fsCheckpointStore} — the Node adapter (reads/writes a `path`); the
 *     default the runners fall back to when a caller supplies a `snapshotPath`
 *     and no explicit store, so Node behaviour stays byte-identical.  It is only
 *     ever reached on Node: the runners obtain it via a guarded lazy `require`
 *     (the same pattern as `ts/wasm/wasm-loader.ts`), never a static import, so
 *     this `fs`-importing module never enters a browser import closure.
 *   - {@link memoryCheckpointStore} — an in-memory adapter (holds the last saved
 *     JSON string) for tests and as a browser-safe injectable default.
 *
 * The interface is SYNCHRONOUS, mirroring the original `writeFileSync` /
 * `readFileSync` call sites exactly, so threading a store through the runners
 * needed no async changes anywhere downstream.
 */
import * as fs from 'fs';
import type { CheckpointStore } from './checkpoint-store-memory';

// The `fs`-free half (interface + in-memory adapter) lives in
// `./checkpoint-store-memory` so a browser/Worker bundle can import it without
// dragging this module's `import * as fs` into the closure.  Re-export both so
// every existing Node caller of `./checkpoint-store` keeps one import site.
export type { CheckpointStore } from './checkpoint-store-memory';
export { memoryCheckpointStore } from './checkpoint-store-memory';

/**
 * Node filesystem adapter.  `save` writes `JSON.stringify(snapshot)` to `path`;
 * `load` returns the file contents, or `null` when the file does not exist.
 * Byte-identical to the pre-refactor inline `fs` calls.  Node-only — never
 * pulled into the browser import closure (the runners obtain it lazily).
 */
export function fsCheckpointStore(path: string): CheckpointStore {
    return {
        save(snapshot: unknown): void {
            fs.writeFileSync(path, JSON.stringify(snapshot));
        },
        load(): string | null {
            return fs.existsSync(path) ? fs.readFileSync(path, 'utf-8') : null;
        },
    };
}

// memoryCheckpointStore is re-exported at the top of this file from
// ./checkpoint-store-memory (the fs-free half).
