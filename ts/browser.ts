/**
 * Browser kernel entry — the fork-free, node-builtin-free re-export surface for
 * running the EvolMoves MCMC kernel in a browser / web worker.
 *
 * WHAT THIS IS: a curated barrel over ONLY the browser-safe kernel modules.  The
 * transitive static-import closure of everything re-exported here is verified
 * free of node builtins (`fs`/`path`/`child_process`/`os`/`worker_threads`/…)
 * and node-only packages (AWS SDK, the `webgpu` npm shim) — 102 modules, all
 * clean (see the audit in the EvolBrew-0B report).  A node-side
 * `import('./browser')` therefore resolves without throwing, and a bundler
 * (Vite) can tree-shake it into a browser build.
 *
 * WASM: the seven `ts/wasm/*-wasm.ts` shims obtain the compiled Rust kernel via
 * the shared {@link wasm/wasm-loader}.  In a browser you MUST
 * `await initBrowserWasm()` once, up front, BEFORE the first MCMC step — that
 * fetches + instantiates the `--target web` artifact; afterwards the shims read
 * it synchronously.  Skipping it makes the first hot-path shim throw a clear
 * "await initBrowserWasm() first" error (fail-loud — the project convention),
 * NOT silently degrade to the slow TS path.  Node needs no init call (the shims
 * lazily `require` the `--target nodejs` artifact on first use).
 *
 * WHAT THIS IS NOT (deliberately EXCLUDED — they drag node builtins or are
 * out-of-scope for a v1 in-browser single-chain run):
 *   - `ts/mcmc-runner.ts` — kept excluded for the v1 in-browser surface (the React
 *     layer drives the kernel move functions directly for now).  It is NO LONGER
 *     `fs`-blocked, though: its only node builtin (the checkpoint snapshot
 *     write/read) now goes through the injected `CheckpointStore` seam
 *     (`ts/checkpoint-store.ts`), with the `fs` adapter obtained via a guarded
 *     lazy `require`, so a Web Worker CAN import the runner and checkpoint via a
 *     `memoryCheckpointStore()` (web-readiness §2-D/§3).
 *   - `ts/replica-*` / `ts/multichain-*` / `ts/multifamily-*` / worker-pool
 *     (v1 is single-chain in-browser; no `worker_threads`).
 *   - `ts/io/*`, `ts/cli/*`, `ts/leaf-annotations.ts` (all `fs`).
 *   - `ts/fsa/pipeline.ts` (drags `ts/wasm/fsa-wasm.ts`; browser warm-start is a
 *     Node-only path in v1 — do not re-export pipeline here).
 *   - `ts/phylogeo/trait-ctmc.ts` (the Lemey trait CTMC self-registers a leaf-
 *     annotation kind, which pulls in `ts/leaf-annotations.ts` → `fs`).  MASCO
 *     (`ts/phylogeo/mascot.ts`) IS re-exported (it is annotation-free at import).
 *   - AWS SDK / DynamoDB result-store modules.
 */

// --- WASM init handshake (the one browser-specific call) --------------------
export { initBrowserWasm, isBrowser, getWasmModuleSync } from './wasm/wasm-loader';

// --- Core kernel ------------------------------------------------------------
export * from './mathutil';
export * from './sequence';
export * from './tree';
export * from './pairalign';
export * from './msa';
export * from './hmm';
export * from './submat';
export * from './iupac';
export * from './smide';
export * from './tkf';
export * from './envelope';
export * from './felsenstein';
export * from './history';
export * from './cigartree';
export * from './mcmc';
export * from './priors';
export * from './simulator';
export * from './consensus';
export * from './rng';
export * from './gpu-policy';
export * from './tier-usage';

// --- Ancestral-sequence sampling / summed-out target ------------------------
export * from './ancestral';
export * from './ancestral-sampling';
export * from './ancestral-target';

// --- Host-agnostic run assembly (S2.3b) — the browser-safe input resolver that
//     turns parsed opts + an injected FileResolver into the runnable {initialHistory,
//     params, alphabet, …}. Its static closure is node-builtin-free (fs arrives only
//     via the injected resolver); re-exported here to assert that. ---
export * from './evolbrew/build-run';

// --- Plugin / registry surfaces (pure declarations; no import-time side effects) ---
export * from './plugin-registry';
export * from './factor-registry';
export * from './timetree/tree-prior-registry';

// --- Kernel cache management: flush + trace the module-global content-addressed caches, so a caller
//     (a reused web worker, a new family in a multi-family run, a resume boundary) can guarantee a
//     clean slate or inspect cache state.  ([[checkpoint-resume-safety-class]].) ---
export { resetAllKernelCaches, kernelCacheStats, listKernelCaches } from './cache/cache-registry';

// --- Host-agnostic agent capability API (MCP increment 1, Layer 1) — the browser-safe tool
//     functions + AGENT_TOOLS descriptors that BOTH the Node MCP server (ts/mcp/server.ts, NOT in
//     this barrel) and a future browser agent call.  Its static closure (plugin-registry-index,
//     manifest-builder, options-spec) is node-builtin-free; re-exported here to assert that. ---
export * from './agent/tools';

// --- Substitution-model plugins (namespaced to avoid barrel name collisions) ---
export * as gtr from './substmodels/gtr';
export * as gamma from './substmodels/gamma';
export * as invariable from './substmodels/invariable';
export * as cmixture from './substmodels/cmixture';
export * as codon from './substmodels/codon';
export * as goldmanYang from './substmodels/goldman-yang';
export * as codonSiteOmega from './substmodels/codon-site-omega';
export * as branchOmega from './substmodels/branch-omega';
export * as branchSiteOmega from './substmodels/branch-site-omega';
export * as raser from './substmodels/raser';
export * as raserPersite from './substmodels/raser-persite';
export * as mixfrag from './substmodels/mixfrag';
export * as mixdom from './substmodels/mixdom';
export * as mixdomTrain from './substmodels/mixdom-train';
export * as holmesRubin from './substmodels/holmes-rubin';
export * as gtrPooled from './substmodels/gtr-pooled';
export * as gtrBlockGibbs from './substmodels/gtr-blockgibbs';
export * as indelRates from './substmodels/indel-rates';

// --- Column-clustering / covariation plugins (namespaced) -------------------
export * as cat from './cluster/cat';
export * as columnCrp from './cluster/column-crp';
export * as columnDynfield from './cluster/column-dynfield';
export * as covariationModel from './cluster/covariation-model';

// --- Time-tree priors + Mode-2 machinery (namespaced) -----------------------
export * as coalescent from './timetree/coalescent';
export * as clocks from './timetree/clocks';
export * as yule from './timetree/yule';
export * as birthDeath from './timetree/birth-death';
export * as fbd from './timetree/fbd';
export * as bdsky from './timetree/bdsky';
export * as bdsir from './timetree/bdsir';
export * as bdmm from './timetree/bdmm';
export * as growthCoalescent from './timetree/growth-coalescent';
export * as calibration from './timetree/calibration';
export * as monophyly from './timetree/monophyly';

// --- Phylogeography (structured coalescent; annotation-free at import) -------
export * as mascot from './phylogeo/mascot';
