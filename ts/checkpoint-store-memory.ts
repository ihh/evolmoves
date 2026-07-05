/**
 * The `fs`-FREE half of the checkpoint-store abstraction (web-readiness §2-D/§3).
 *
 * This file exists SOLELY to keep the {@link CheckpointStore} interface and the
 * in-memory adapter out of any module that eagerly `import`s `fs`.  A Web Worker
 * / browser bundle that wants an injectable in-memory checkpoint store imports
 * from HERE, never from `ts/checkpoint-store.ts` (which keeps `import * as fs`).
 *
 * Why the split (the Vite `__vite-browser-external` footgun): even though the
 * runners obtain `fsCheckpointStore` via a guarded lazy `require`, a STATIC
 * `import { memoryCheckpointStore } from './checkpoint-store'` would drag that
 * module's top-level `import * as fs from 'fs'` into the browser import closure.
 * Rollup/Vite then rewrites the unresolved `fs` to a `__vite-browser-external`
 * stub and warns; worse, the taint spreads through any type-only edge that is
 * not a pure `import type`.  Splitting the fs-free symbols into their own module
 * makes the browser edge point at a genuinely node-builtin-free file.
 *
 * `ts/checkpoint-store.ts` re-exports both symbols from here, so every existing
 * Node caller keeps a single import site and stays byte-identical.
 */

export interface CheckpointStore {
    /** Persist `snapshot` (JSON-serialised), overwriting any prior snapshot. */
    save(snapshot: unknown): void;
    /** Return the last-saved snapshot as a JSON string, or `null` if none. */
    load(): string | null;
}

/**
 * In-memory adapter: holds the last saved snapshot as a JSON string.  Useful in
 * tests (no temp files) and as a browser-safe default (no `fs`).  A fresh store
 * `load`s `null` until the first `save`.
 */
export function memoryCheckpointStore(): CheckpointStore {
    let saved: string | null = null;
    return {
        save(snapshot: unknown): void {
            saved = JSON.stringify(snapshot);
        },
        load(): string | null {
            return saved;
        },
    };
}
