import { defineConfig } from 'vitest/config';

// Minimal vitest setup for the web app.  SCOPED to `src/agent/**` for now: the other `web/src/__tests__`
// suites run through the repo-root Jest (they are not in Jest's ignore list), so restricting vitest's
// `include` here keeps the two frameworks from double-running the same specs.  A future increment can
// migrate the whole web test tree to vitest and widen this glob.
export default defineConfig({
    test: {
        environment: 'node',
        include: ['src/agent/**/*.test.ts'],
    },
});
