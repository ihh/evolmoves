/**
 * N5 options-spec dump: serialize OPTION_SPECS (the parseOptions-relevant fields) → a committed
 * JSON the Rust native binary embeds (rust/src/cli/options_spec_data.json), so the ~hundreds of option
 * defaults/kinds/choices are EXTRACTED, not hand-transcribed (a byte-identity hazard).  `parseArg`
 * (a function, non-serializable) is DROPPED — it is a commander argParser at registration, NOT part
 * of `parseOptions`/`coerceOption` (which are kind/choices/default-driven).  The drift-guard test
 * (options-spec-dump-parity.test.ts) asserts this committed JSON still deep-equals the live spec.
 *
 * Run:  npx tsx ts/experiments/rust-port/dump-options-spec.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { OPTION_SPECS } from '../../options-spec';

export function serializableSpecs(): unknown[] {
  // Keep every field parseOptions / buildRunManifest care about; drop the function `parseArg`.
  return OPTION_SPECS.map((s) => {
    const { parseArg: _drop, ...rest } = s as unknown as Record<string, unknown>;
    return rest;
  });
}

// Run the write ONLY when invoked directly (not when the drift-guard test imports serializableSpecs).
if (process.argv[1] && process.argv[1].includes('dump-options-spec')) {
  const out = path.resolve(process.cwd(), 'rust/src/cli/options_spec_data.json');
  fs.writeFileSync(out, JSON.stringify(serializableSpecs(), null, 0) + '\n');
  process.stderr.write(`Wrote ${OPTION_SPECS.length} option specs to ${out}\n`);
}
