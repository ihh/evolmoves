// TIER 1 — the "fast suite", as a CONFIG rather than as a command line nobody can remember.
//
// ⛔ WHY THIS FILE EXISTS, and it is not convenience.  `npm test` is a bare `jest`, so it runs
// EVERYTHING the base config does not ignore — which includes the ~93-minute `engine-logsub-parity`
// backstop and the ~37-minute `native-cli-*` tier, **both of which time out under full jest
// parallelism**.  So "the fast suite" has never been a command: it has been a recipe, carried in prose,
// that every reader had to retype.
//
// ★ AND THE RECIPE WAS A HAND-MAINTAINED LIST.  Passing `--testPathIgnorePatterns` on the CLI
// **REPLACES** the base config's array rather than adding to it, so the recipe had to RE-STATE all
// twelve base patterns plus the two exclusions — and a re-stated list is exactly the drift class this
// repo has paid for repeatedly (T-6).  The easily-missed entry is `ledger-dynamodb-store`: omit it and
// the tier's zero-skip property silently breaks.
//
// ⇒ This config SPREADS the base array and appends.  The twelve patterns are READ, never retyped, so
// adding one to `jest.config.mjs` reaches this tier automatically and no count can go stale.
//
//     npm run test:tier1          # this config
//     npm run test:native-cli     # the native-CLI tier, --runInBand
//     npm run test:backstop       # engine-logsub-parity ALONE (~93 min; never concurrent with jest)
//
// The two appended patterns are the two heavy tiers, named with the reason they are separate:
//   * `engine-logsub-parity` — ONE 21,781-line file expanding to ~1019 cases, ~93 min.  It must also be
//     run detached (`setsid`), because a plain background command is killed at ~65 min wall clock.
//   * `native-cli-` — 73 suites that each spawn BOTH the native binary and `npx tsx ts/cli/evolmoves.ts`;
//     `native-cli-tkfdp` passes in-band and TIMES OUT under full parallelism, hence `--runInBand`.
import base from './jest.config.mjs';

export default {
  ...base,
  testPathIgnorePatterns: [...base.testPathIgnorePatterns, 'engine-logsub-parity', 'native-cli-'],
};
