/**
 * Dump the PLUGIN DESCRIPTOR registry (`allPlugins()`) to a committed JSON the Rust native binary
 * embeds, so `buildManifestOptions` / `validateComposition` (the manifest path) can run descriptor-driven
 * without hand-transcribing ~40 descriptors (the N5 options-spec pattern; import-B1).  `JSON.stringify`
 * drops the non-serializable `build` closure automatically (as N5's dump dropped `parseArg`); every field
 * `buildManifestOptions` reads — name / flagKey / cliFlag / exclusiveGroup / exclusiveGroups /
 * impliesTimeTree / sampledFlagKey / conflictsWith / requiresGroup / requiredOptionKeys / requiresInput /
 * alphabetKinds / priority — is a plain value and round-trips.
 *
 * Usage: `npx tsx ts/experiments/rust-port/dump-plugin-descriptors.ts > rust/src/cli/plugin_descriptors.json`
 * A drift-guard (`ts/__tests__/plugin-descriptors-dump-parity.test.ts`) asserts the committed JSON
 * deep-equals the live `allPlugins()` (through a JSON round-trip), so the dump can't silently drift.
 */
import { allPlugins } from '../../plugin-registry-index';

process.stdout.write(JSON.stringify(allPlugins(), null, 2) + '\n');
