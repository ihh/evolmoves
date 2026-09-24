// Bootstrap for the family-pool worker (F2.8).  A `worker_threads` worker cannot
// load a `.ts` module directly, and `--import tsx` on the worker's execArgv does
// NOT inject the loader.  The working recipe (mirroring `replica-worker-boot.mjs`)
// is to register the tsx ESM loader INSIDE the worker thread here, then
// dynamically import the real `.ts` worker.
// Each worker thread has its own globalThis: stash Node's createRequire BEFORE the kernel graph loads so the
// WASM loader works under ESM on Node < 20.16 (see ts/wasm/node-preload.ts).
import { createRequire } from 'node:module';
globalThis.__evolmovesNodeCreateRequire ??= createRequire;
import { register } from 'tsx/esm/api';
register();
await import('./family-worker.ts');
