/**
 * Browser-build stub for the Node-only `webgpu` npm package (Dawn bindings).
 *
 * WHY THIS EXISTS
 * ---------------
 * `ts/webgpu/host.ts` reaches for the `webgpu` npm package in exactly one place —
 * a dynamic `import('webgpu')` inside the Node-only branch of `tryGetHost()`
 * (the `else` of `isBrowser()`). In the browser, `tryGetHost()` always takes the
 * `navigator.gpu` branch and NEVER evaluates that import; the package is only ever
 * used from Node/CLI.
 *
 * The real `node_modules/webgpu/index.js` statically imports `createRequire` from
 * the `module` builtin, which Vite/Rollup cannot resolve for a browser bundle
 * (it maps node builtins to `__vite-browser-external`, which has no `createRequire`
 * named export). That breaks `web`'s production `vite build` even though the code
 * is never run in the browser.
 *
 * `web/vite.config.ts` aliases the bare `webgpu` specifier to this file for the
 * browser build ONLY, so Rollup never pulls the Node package (or its node builtins)
 * into the bundle. The Node/CLI path (`npm run test:webgpu`, the CLI) is untouched —
 * it does not go through Vite.
 *
 * These exports mirror the shape `host.ts` reads (`create`, `globals`) purely so
 * that, in the impossible event the Node branch were reached in a browser, it fails
 * loudly inside `tryGetHost()`'s try/catch (→ returns `null` → graceful CPU/WASM
 * fallback) instead of a cryptic "m.create is not a function".
 */

export function create(): never {
    throw new Error(
        "The Node-only 'webgpu' package is not available in the browser build; " +
            'the browser uses navigator.gpu via tryGetHost() instead.',
    );
}

export const globals: Record<string, unknown> = {};

export default { create, globals };
