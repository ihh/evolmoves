/**
 * wgsl-bundle.ts — eagerly inline every WGSL kernel source as a string at build time.
 *
 * The kernel's `ts/webgpu/host.ts` `loadShaderAsync` used to `fetch('./wgsl/<name>')`
 * at runtime in the browser.  On the deployed GitHub-Pages site the sampler Worker
 * lives at `/evolmoves/assets/sampler.worker-*.js`, so `./wgsl/...` resolved to
 * `/evolmoves/assets/wgsl/...` — a directory that does not exist (the `.wgsl` files
 * are never copied into `dist`), so every GPU dispatch 404'd (first hit: the batched
 * Forward on a batchReattach move).
 *
 * Vite's `import.meta.glob(..., { query: '?raw', eager: true })` inlines each `.wgsl`
 * file as a JS string constant in the bundle, so there is NO runtime fetch and the
 * result is immune to the base path / worker location.  The app + the Worker call
 * `setBrowserShaderSources(wgslBundle)` at startup (they are separate module graphs).
 *
 * NOTE: this file MUST be Vite-compiled (`import.meta.glob` is a Vite transform);
 * it lives under `web/src/` and is never imported by Node code or `ts/`.
 */

// Keyed by the glob-relative path (e.g. `../../webgpu/kernels/wgsl/smide_forward_strip.wgsl`).
const rawModules = import.meta.glob('../../webgpu/kernels/wgsl/*.wgsl', {
    query: '?raw',
    import: 'default',
    eager: true,
}) as Record<string, string>;

/** `basename.wgsl -> source string`, matching the argument `loadShaderAsync(basename)` expects. */
export const wgslBundle: Record<string, string> = Object.fromEntries(
    Object.entries(rawModules).map(([p, src]) => [p.split('/').pop() as string, src]),
);

/** Number of bundled shaders — a startup sanity check (expected 20). */
export const wgslBundleCount = Object.keys(wgslBundle).length;
