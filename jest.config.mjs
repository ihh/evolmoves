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
  },
  // _stat_*.test.ts is the "statistical consistency" suite — long-running
  // MCMC-based tests (DB diagnostics, multi-seed, finite-K stress, etc.)
  // that are too slow for the per-commit `npm test` cycle.  They're
  // excluded by default and run via `npm run test:stat` (nightly / on
  // demand).  See ts/__tests__/STAT_TESTS.md for details.
  testPathIgnorePatterns: ['/node_modules/', '/_stat_', '/\\.claude/'],
};
