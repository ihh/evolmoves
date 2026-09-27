import { defineConfig } from 'vitest/config';

// Node-environment unit tests for the web app.  The full DOM/component suite runs under the
// browser toolchain; here we run the pure-logic, node-safe specs.
export default defineConfig({
    test: {
        environment: 'node',
        // `src/agent/**` (the in-browser assistant) + `config-flags` + the structure-pipeline pure-logic
        // unit tests (§3.4 viewer→structure pipeline: accession resolution, column→structure mapping,
        // palette colour — all with `fetch` injected/mocked, no network).  All node-safe (no DOM); the
        // rest of the web tree still runs elsewhere (see jest.config.mjs, which excludes `/web/`).
        include: [
            'src/agent/**/*.test.ts',
            'src/__tests__/config-flags.test.ts',
            'src/__tests__/interface-inputs.test.ts',
            'src/__tests__/manifest-options.test.ts',
            'src/__tests__/structure-pipeline.test.ts',
            'src/__tests__/ess-guidance.test.ts',
        ],
    },
});
