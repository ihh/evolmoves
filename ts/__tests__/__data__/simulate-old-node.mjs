// Test preload: simulate a Node < 20.16 host (no process.getBuiltinModule) so the ESM WASM-load path
// must go through ts/wasm/node-preload.ts.  Used by cli-wasm-load.test.ts.
delete process.getBuiltinModule;
