export default {
  testEnvironment: 'node',
  extensionsToTreatAsEsm: ['.ts'],
  transform: {
    '^.+\\.ts$': ['@swc/jest', {
      jsc: {
        parser: { syntax: 'typescript' },
        target: 'es2020',
      },
      module: { type: 'es6' },
    }],
    // `@noble/*` (ledger crypto) ships pure-ESM `.js`; transform it (SWC → CommonJS) so Jest can load it.
    '^.+\\.js$': ['@swc/jest', {
      jsc: { parser: { syntax: 'ecmascript' }, target: 'es2020' },
      module: { type: 'commonjs' },
    }],
  },
  // Default is to ignore ALL of node_modules for transforms; make an exception for the ESM-only @noble.
  transformIgnorePatterns: ['/node_modules/(?!(@noble)/)'],
  // Two tiers of long-running statistical tests, both excluded by default:
  //   _stat_*.test.ts        — minutes-to-tens-of-minutes each, suite ~1-2h.
  //                            Run via `npm run test:stat` (nightly / on demand).
  //   _ultrastat_*.test.ts   — hour-plus each, suite many hours.
  //                            Run via `npm run test:ultrastat` (weekly /
  //                            pre-release).
  // See ts/__tests__/STAT_TESTS.md for details.
  // `ts/webgpu/` is intentionally NOT covered by Jest — the `webgpu`
  // npm package is pure ESM and can't be loaded through Jest's
  // @swc/jest CommonJS-Resolution-Plus-ESM-Transform path on Node 20.
  // The TS WebGPU dispatchers are validated via standalone Node scripts
  // under `ts/webgpu/scripts/`, invoked from `npm run test:webgpu`.
  // `/web/` is excluded wholesale: the React app's tests run under vitest (`web/src/**`, e.g.
  // `web/src/agent/__tests__/`) or Playwright (`web/playwright/`), never root Jest (which lacks vitest).
  //
  // ENV-DEPENDENT suites — excluded from the default fast suite because they fail on optional
  // setup that isn't part of the kernel, NOT on anything a code change here would break (they
  // were the chronic "4 failed suites" noise; see the [[kill-recurring-false-alarms]] rule).
  // Run them, WITH the relevant setup in place, when working on those areas:
  //   `npm run test:env` runs all three at once, or target one by name, e.g.
  //   `npx jest ledger-sqlite-store --testPathIgnorePatterns=/node_modules/`.
  //   - benchmarks.test.ts       needs the benchmark fixtures on disk.
  //   - ledger-sqlite-store      needs the `better-sqlite3` native binding built.
  //   - mcp-server               needs the `@modelcontextprotocol/sdk` dev-dep installed.
  // `ts/benchmarks/spec.ts` is a TYPE/data module (zero tests) that jest's `spec` glob mis-matches
  // ("must contain at least one test") — excluded permanently, it will never hold tests.
  testPathIgnorePatterns: [
    '/node_modules/', '/_stat_', '/_ultrastat_', '/\\.claude/', '/__test_helpers__/', '/ts/webgpu/', '/web/',
    '/ts/benchmarks/spec\\.ts$',
    '/benchmarks\\.test\\.ts$',
    '/ledger-sqlite-store\\.test\\.ts$',
    '/ledger-dynamodb-store\\.test\\.ts$',
    '/mcp-server\\.test\\.ts$',
  ],
};
