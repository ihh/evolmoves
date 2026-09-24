/**
 * Node-only preload: make `createRequire` available to `wasm-loader.ts` on EVERY Node version.
 *
 * `package.json` is `"type": "module"`, so under tsx/ESM a bare `require` is undefined, and the
 * loader's ESM path needs `process.getBuiltinModule` (Node ≥ 20.16 / 22.3).  On older Node there
 * is NO synchronous way to reach a builtin from ESM — and the loader MUST be synchronous, because
 * `detmath.ts` binds its transcendentals eagerly at module load (an awaited init would come too
 * late and leave it on the non-deterministic `Math.*` fallback).  A static `import` is synchronous
 * but would break the browser bundle if it lived in the loader itself, so it lives HERE, in a
 * module only Node entry points import.
 *
 * Import this FIRST in a Node entry point (before anything that reaches `mathutil`/`detmath` or a
 * WASM shim): ES modules evaluate their imports in order, so this runs before the loader is used.
 * Never import it from `ts/browser.ts` or anything in the web graph.
 */
import { createRequire } from 'node:module';

(globalThis as unknown as { __evolmovesNodeCreateRequire?: typeof createRequire })
    .__evolmovesNodeCreateRequire ??= createRequire;
