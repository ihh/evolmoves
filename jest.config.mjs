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
  testPathIgnorePatterns: ['/node_modules/', '/_stat_', '/_ultrastat_', '/\\.claude/', '/__test_helpers__/', '/ts/webgpu/', '/web/'],
};
