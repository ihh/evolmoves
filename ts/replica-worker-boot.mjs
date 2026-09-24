// Bootstrap for the rung worker (#21).  A `worker_threads` worker cannot load a
// `.ts` module directly, and `--import tsx` on the worker's execArgv does NOT
// inject the loader (verified 2026-06-07, tsx 4.21 / node 20).  The working
// recipe is to register the tsx ESM loader INSIDE the worker thread here, then
// dynamically import the real `.ts` worker.  See
// doc/plans/replica-ladder-parallelization.md §"Worker-loading".
// Each worker thread has its own globalThis: stash Node's createRequire BEFORE the kernel graph loads so the
// WASM loader works under ESM on Node < 20.16 (see ts/wasm/node-preload.ts).
import { createRequire } from 'node:module';
globalThis.__evolmovesNodeCreateRequire ??= createRequire;
import { register } from 'tsx/esm/api';
register();
await import('./replica-worker.ts');
