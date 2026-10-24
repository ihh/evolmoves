/**
 * N5 drift-guard: the committed rust/src/cli/options_spec_data.json (which the native binary embeds via
 * include_str! for parse_options) MUST stay in sync with the live OPTION_SPECS.  If someone adds /
 * edits an option in ts/options-spec.ts without re-running `npx tsx ts/experiments/rust-port/
 * dump-options-spec.ts`, this fails — so the native options-spec can never silently drift from TS.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { serializableSpecs } from '../experiments/rust-port/dump-options-spec';

describe('N5 options-spec dump drift-guard', () => {
  test('committed options_spec_data.json deep-equals the live OPTION_SPECS (minus parseArg)', () => {
    const committedPath = path.resolve(__dirname, '../../rust/src/cli/options_spec_data.json');
    const committed = JSON.parse(fs.readFileSync(committedPath, 'utf-8'));
    expect(committed).toEqual(serializableSpecs());
  });
});
