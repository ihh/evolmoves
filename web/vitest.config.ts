import { defineConfig } from 'vitest/config';

// Minimal vitest setup for the web app.  SCOPED to `src/agent/**` plus the node-safe
// `config-flags` wiring spec: the other `web/src/__tests__` DOM/parsing suites are not yet on
// vitest (a future increment can migrate the whole web test tree and widen this glob).  Root Jest
// ignores `/web/`, so nothing double-runs.
export default defineConfig({
    test: {
        environment: 'node',
        include: ['src/agent/**/*.test.ts', 'src/__tests__/config-flags.test.ts'],
    },
});
