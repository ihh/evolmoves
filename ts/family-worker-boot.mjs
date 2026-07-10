// Bootstrap for the family-pool worker (F2.8).  A `worker_threads` worker cannot
// load a `.ts` module directly, and `--import tsx` on the worker's execArgv does
// NOT inject the loader.  The working recipe (mirroring `replica-worker-boot.mjs`)
// is to register the tsx ESM loader INSIDE the worker thread here, then
// dynamically import the real `.ts` worker.
import { register } from 'tsx/esm/api';
register();
await import('./family-worker.ts');
