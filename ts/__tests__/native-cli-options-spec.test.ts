/**
 * N5 options-spec parity: the native `options_spec::parse_options` (via the hidden
 * `evolmoves __parse-options <raw.json> <command>` debug subcommand) must coerce a raw commander-opts
 * object to the SAME optionValues as TS `parseOptions(raw, command)`, VALUE-for-value, across a matrix
 * of inputs (defaults-absent, overrides, negation booleans, enums, int/Infinity, floats).  This is the
 * foundation launch/import sit on (consuming/producing a run manifest's full ~375-key options object).
 *
 * ⚠ **SCOPE: this gate covers the coercion ALGORITHM, never the spec DATA — and since 2026-11-29 that
 * is structural rather than incidental.** Both legs read the SAME spec: `rust/src/cli/options_spec_table.rs`
 * is authored, and `ts/options-spec.generated.ts` is emitted from it. (It was equally true before the
 * authorship flip, when the Rust side embedded a dump OF the TypeScript spec — the data has never been
 * independently stated on the two sides.) So a wrong `default` or a wrong `kind` is INVISIBLE here: it
 * moves both legs together. What catches a data change is
 * `native-cli-options-spec-generated.test.ts` (the committed TypeScript must be exactly what the
 * authored table projects) and `args.rs`'s `spec_default_tests` (clap's own defaults must equal the
 * spec's — which is how W6.A-7's five live divergences were found).
 *
 * Comparison target = JSON.parse(JSON.stringify(parseOptions(...))) so TS's `undefined` (omitted) +
 * `Infinity`→null serialization matches the native's (which omits undefined keys + emits null for a
 * coerced ±Infinity/NaN).  Order-independent deep-equal (serde_json has no preserve_order; byte key
 * ORDER for the manifest string is a downstream buildRunManifest concern).
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { parseOptions } from '../options-spec';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');

function nativeParse(raw: Record<string, unknown>, command = 'mcmc'): unknown {
  const p = path.join(os.tmpdir(), `optspec-${Date.now()}-${Math.random().toString(36).slice(2)}.json`);
  fs.writeFileSync(p, JSON.stringify(raw));
  try {
    const r = spawnSync(NATIVE, ['--reproducible', '__parse-options', p, command], { encoding: 'utf-8', timeout: 60000 });
    if (r.status !== 0) throw new Error(`native __parse-options exit ${r.status}: ${r.stderr}`);
    return JSON.parse(r.stdout);
  } finally {
    fs.unlinkSync(p);
  }
}
// TS reference through a JSON round-trip (drops undefined, Infinity→null) — matching native's JSON form.
function tsParse(raw: Record<string, unknown>, command: 'mcmc' = 'mcmc'): unknown {
  return JSON.parse(JSON.stringify(parseOptions(raw, command)));
}

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('N5 native parse_options == TS parseOptions (mcmc)', () => {
  const CASES: { label: string; raw: Record<string, unknown> }[] = [
    { label: 'defaults-only (raw={}) — booleans at their defaults, value-flags omitted', raw: {} },
    { label: 'overrides: int/seed/positive-bool/negation-bool/enum/int-Infinity', raw: { gtr: true, iterations: '500', seed: '42', gtrNormalize: false, bandWidth: 'Infinity', reattachAttach: 'uniform' } },
    { label: 'negation booleans flipped off', raw: { gtrNormalize: false, realignOnlyWhenNecessary: false, minimalRealignEnvelope: false } },
    { label: 'enum fallback to default on a bogus value', raw: { reattachAttach: 'bogus', ledgerTier: 'nonsense' } },
    { label: 'floats + ints + string passthrough', raw: { reattachAttachBeta: '0.1', pendantSigma: '1.5', bandWidth: '25', alphabet: 'ACGT', substModel: 'gtr' } },
    { label: 'string "true"/"false" for booleans (defaultOptionSeed path)', raw: { gtr: 'true', gtrNormalize: 'false' } },
    { label: 'a realistic full override set', raw: { input: '/x/in.sto', model: '/x/m.json', iterations: '2000', seed: '7', gtr: true, gamma: '4', invariable: true, timeTree: true, yule: true, replica: true, chains: '4' } },
  ];
  for (const { label, raw } of CASES) {
    test(label, () => {
      expect(nativeParse(raw)).toEqual(tsParse(raw));
    });
  }
});
