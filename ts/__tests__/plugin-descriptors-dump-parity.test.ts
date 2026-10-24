/**
 * Drift-guard for the committed plugin-descriptor registry dump (import-B1): the Rust native binary
 * embeds `rust/src/cli/plugin_descriptors.json` (dumped by `ts/experiments/rust-port/dump-plugin-descriptors.ts`)
 * so `buildManifestOptions` / the manifest-path `validateComposition` run descriptor-driven without
 * hand-transcription.  This asserts the committed JSON deep-equals the LIVE `allPlugins()` (through a
 * JSON round-trip, which drops the non-serializable `build` closure the same way the dump does) — so a
 * change to any descriptor can't silently diverge the native binary from TS.  Re-run the dump if this fails.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { allPlugins } from '../plugin-registry-index';

describe('plugin_descriptors.json dump == live allPlugins()', () => {
  test('committed JSON deep-equals the live registry (JSON round-trip)', () => {
    const committed = JSON.parse(
      fs.readFileSync(path.resolve(__dirname, '../../rust/src/cli/plugin_descriptors.json'), 'utf-8'),
    );
    const live = JSON.parse(JSON.stringify(allPlugins()));
    expect(committed).toEqual(live);
  });
});
