/**
 * ★★ **W8-2/W8-3 — `ts/options-spec.generated.ts` is REGENERATE-AND-DIFF clean against the authored
 * Rust table.**
 *
 * # What flipped, and what this replaces
 *
 * Until 2026-11-29 the option spec was authored in `ts/options-spec.ts` and dumped INTO the Rust tree
 * (`rust/src/cli/options_spec_data.json`), guarded by `options-spec-dump-parity.test.ts` asserting
 * `committed == serializableSpecs()`. The owner reversed authorship, so that test asserted the wrong
 * direction and has been deleted along with its generator. This is its successor: the authored source
 * is `rust/src/cli/options_spec_table.rs`, and the committed TypeScript must be exactly what
 * `npm run gen:options-spec` emits from it.
 *
 * # ⚠ Why this lives in the native-cli tier rather than tier-1
 *
 * The check needs the native binary, because the binary is what projects the authored table. Tier-1
 * runs on checkouts where `cargo build --features cli` has not been run, so hosting it there would
 * mean either a false red or — far worse — a silent skip in the tier most people run. The native-cli
 * tier already builds the binary in CI and already self-skips when it is absent, which is the honest
 * place for a binary-dependent assertion.
 *
 * ⛔ The emitted file is COMMITTED on purpose: the web build must not depend on a cargo binary
 * existing. A committed artifact plus this check keeps the web build dependency-free while still
 * making drift a red test rather than a silent divergence.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { execFileSync } from 'child_process';
import { OPTION_SPECS } from '../options-spec';
import { OPTION_SPECS_DATA } from '../options-spec.generated';

const ROOT = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(ROOT, 'rust', 'target', 'release', 'evolmoves');
const GENERATED = path.join(ROOT, 'ts', 'options-spec.generated.ts');
const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

/** Run the REAL generator command and capture what it would write. */
function regenerate(): string {
  return execFileSync('node', [path.join(ROOT, 'scripts', 'gen-options-spec.mjs'), '--stdout'], {
    encoding: 'utf-8',
    cwd: ROOT,
    maxBuffer: 64 * 1024 * 1024,
  });
}

/** The spec as the binary reports it — the authored table's own projection. */
function specsFromBinary(): unknown[] {
  const out = execFileSync(NATIVE, ['capabilities', '--what', 'options'], {
    encoding: 'utf-8',
    maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(out).options;
}

maybe('the generated option spec is what the authored Rust table projects', () => {
  test('regenerating produces the committed file BYTE-FOR-BYTE', () => {
    const rendered = regenerate();
    const committed = fs.readFileSync(GENERATED, 'utf-8');
    if (rendered !== committed) {
      // Report the FIRST differing line rather than dumping 500 lines of diff — the usual cause is
      // "edited the Rust table and forgot to regenerate", and the line names the option.
      const r = rendered.split('\n');
      const c = committed.split('\n');
      const i = r.findIndex((l, j) => l !== c[j]);
      throw new Error(
        `ts/options-spec.generated.ts is STALE (first difference at line ${i + 1}).\n` +
          `  committed: ${JSON.stringify(c[i]?.slice(0, 180))}\n` +
          `  regenerated: ${JSON.stringify(r[i]?.slice(0, 180))}\n` +
          `  Fix: npm run gen:options-spec, and commit the result alongside the Rust table edit.`,
      );
    }
    expect(rendered).toBe(committed);
  });

  test('the committed data matches the binary ENTRY BY ENTRY, both directions', () => {
    // ⛔ A byte compare already implies this, but only while the RENDERER is trusted. A renderer bug
    //    that dropped a field would produce a file that is byte-identical to its own output and
    //    silently wrong — the generator vouching for itself. Comparing the parsed data against the
    //    binary closes that, and it is the shape the sibling registry gate needed too (a key-UNION
    //    comparison there was green over 798 discrepancies).
    const fromBinary = specsFromBinary() as Record<string, unknown>[];
    expect(OPTION_SPECS_DATA.length).toBe(fromBinary.length);

    const problems: string[] = [];
    for (let i = 0; i < fromBinary.length; i++) {
      const b = fromBinary[i];
      const t = OPTION_SPECS_DATA[i] as unknown as Record<string, unknown>;
      for (const k of new Set([...Object.keys(b), ...Object.keys(t)])) {
        if (!(k in t)) problems.push(`${b.command}:${b.key}: '${k}' missing from the committed file`);
        else if (!(k in b)) problems.push(`${b.command}:${b.key}: '${k}' INVENTED by the committed file`);
        else if (JSON.stringify(b[k]) !== JSON.stringify(t[k]))
          problems.push(`${b.command}:${b.key}: '${k}' differs`);
      }
    }
    expect(problems).toEqual([]);
  });

  test('order is preserved — it is the --help listing order on both tiers', () => {
    const fromBinary = specsFromBinary() as { command: string; key: string }[];
    expect(OPTION_SPECS_DATA.map((s) => `${s.command}:${s.key}`)).toEqual(
      fromBinary.map((s) => `${s.command}:${s.key}`),
    );
  });
});

describe('the TypeScript wrapper re-attaches what the generated data cannot carry', () => {
  // ⚠ These need no binary: they are about the wrapper, not the projection.
  test('parseArg survives the flip, on exactly the two specs that had it', () => {
    // ⛔ The function-valued field is the ONE thing a generated data module cannot hold, so it is the
    //    one thing that could silently vanish in this flip. Before: 2 specs carried `parseArg`.
    const withParse = OPTION_SPECS.filter((s) => typeof s.parseArg === 'function');
    expect(withParse.map((s) => `${s.command}:${s.key}`)).toEqual([
      'consensus-alignment:gapFactor',
      'consensus-alignment:matchProbThreshold',
    ]);
    expect(withParse.every((s) => s.parseArg!('1.5') === 1.5)).toBe(true);
  });

  test('every generated spec reaches OPTION_SPECS, in order', () => {
    // Non-vacuity for the test above: if the wrapper dropped entries, "exactly two have parseArg"
    // could still hold over a truncated list.
    expect(OPTION_SPECS.length).toBe(OPTION_SPECS_DATA.length);
    expect(OPTION_SPECS.length).toBeGreaterThanOrEqual(400);
    expect(OPTION_SPECS.map((s) => `${s.command}:${s.key}`)).toEqual(
      OPTION_SPECS_DATA.map((s) => `${s.command}:${s.key}`),
    );
  });

  test('the generated file says it is generated', () => {
    // A human editing it is the likeliest failure mode; the banner is the only thing that tells them.
    const head = fs.readFileSync(GENERATED, 'utf-8').slice(0, 400);
    expect(head).toContain('GENERATED FILE — DO NOT EDIT');
    expect(head).toContain('options_spec_table.rs');
  });
});
