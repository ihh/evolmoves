/**
 * ★★ **W8-4 — `web/public/registry.json` is what the native binary emits, and it still matches the
 * TypeScript generator it replaces.**
 *
 * # What flipped
 *
 * EvolBrew renders every config panel from this document. It was produced by
 * `scripts/emit-registry.ts`, which imports `ts/plugin-registry-index` — so it **cannot outlive the
 * TypeScript retirement**: the day `ts/` moves to the attic, the web build loses the file it cannot
 * start without. `evolmoves registry` replaces that import with the authored Rust registry, and the
 * artifact is now COMMITTED so `npm run build` in `web/` needs no cargo toolchain.
 *
 * # The two assertions, and why both are needed
 *
 * **(1) REGENERATE-AND-DIFF** — the committed file is byte-for-byte what `npm run gen:web-registry`
 * produces. Catches "edited a descriptor, forgot to regenerate".
 *
 * **(2) CROSS-TIER** — the native registry's DETERMINISTIC BODY equals what `emit-registry.ts` builds
 * from the live TypeScript registry. ⚠ This is the half that dies with TypeScript, and it is the only
 * one that can currently catch the native tables having been transcribed WRONG. (1) alone would
 * happily freeze a wrong answer — the generator vouching for itself, T-2.
 *
 * ⛔ **Byte-identity across tiers is NOT available and a byte gate could never pass.** ✔ Measured: the
 * reference's plugin objects carry **32 distinct key orders across 42 plugins** (they follow each TS
 * object literal), and they are not even all subsequences of one canonical order. A fixed Rust struct
 * emits ONE order. So (2) compares semantically, and the committed artifact adopts the uniform Rust
 * order — which is strictly better for a file under version control, since every future regeneration
 * diffs cleanly.
 */
import { describe, test, expect } from '@jest/globals';
import * as fs from 'fs';
import * as path from 'path';
import { execFileSync } from 'child_process';
import { buildRegistry } from '../../scripts/emit-registry';

const ROOT = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(ROOT, 'rust', 'target', 'release', 'evolmoves');
const COMMITTED = path.join(ROOT, 'web', 'public', 'registry.json');
const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

/** Fields that are provenance, not content — compared separately, never in the body diff. */
const PROVENANCE = new Set(['evolmovesVersion', 'gitSha']);

function regenerate(): string {
  return execFileSync('node', [path.join(ROOT, 'scripts', 'gen-web-registry.mjs'), '--stdout'], {
    encoding: 'utf-8',
    cwd: ROOT,
    maxBuffer: 64 * 1024 * 1024,
  });
}

maybe('web/public/registry.json is emitted by the native binary', () => {
  test('regenerating produces the committed file BYTE-FOR-BYTE', () => {
    const rendered = regenerate();
    const committed = fs.readFileSync(COMMITTED, 'utf-8');
    if (rendered !== committed) {
      const r = rendered.split('\n');
      const c = committed.split('\n');
      const i = r.findIndex((l, j) => l !== c[j]);
      throw new Error(
        `web/public/registry.json is STALE (first difference at line ${i + 1}).\n` +
          `  committed:   ${JSON.stringify(c[i]?.slice(0, 160))}\n` +
          `  regenerated: ${JSON.stringify(r[i]?.slice(0, 160))}\n` +
          `  Fix: npm run gen:web-registry, and commit the result with the descriptor change.`,
      );
    }
    expect(rendered).toBe(committed);
  });

  test('the committed registry carries NO churning provenance', () => {
    // ⛔ This is what makes a committed artifact possible at all. `gitSha` must be null: a real sha
    //    would be the commit that last regenerated the file, and `web/src/App.tsx` SHOWS it in the
    //    footer — a stale value names a build you are not running. Absent is honest; wrong is not.
    const reg = JSON.parse(fs.readFileSync(COMMITTED, 'utf-8'));
    expect(reg.gitSha).toBeNull();
    expect(typeof reg.evolmovesVersion).toBe('string');
    // …and the version must match package.json, since App.tsx stamps it into every manifest it builds.
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf-8'));
    expect(reg.evolmovesVersion).toBe(pkg.version);
  });

  test('the native body equals what the TypeScript generator builds, field for field', () => {
    // ⚠ Dies with TypeScript, deliberately kept until then: it is the only check that the three tables
    //    ported into `cli/web_registry.rs` (schemaVersion, outputTypeTable, baseModels) were
    //    transcribed correctly. The byte gate above cannot see a wrong-but-stable transcription.
    const native = JSON.parse(regenerate());
    // ⚠ **JSON round-trip the reference, or this comparison straddles a JS/JSON boundary and lies.**
    //    ✔ Measured: a TS descriptor can carry `outputDocs: undefined` — the key EXISTS on the JS
    //    object (so `Object.keys` reports it) while `JSON.stringify` DROPS it. Comparing the live
    //    object against parsed JSON therefore reported `'outputDocs' missing` for 5 plugins that are
    //    in fact identical. `emit-registry.ts` writes `JSON.stringify(...)`, so the written form is
    //    the thing the native must match — the same family of trap as `10 === 10.0` being true in
    //    JavaScript and false for a typed comparison.
    const ref = JSON.parse(JSON.stringify(buildRegistry('IGNORED', null))) as Record<string, unknown>;

    const problems: string[] = [];
    for (const k of new Set([...Object.keys(ref), ...Object.keys(native)])) {
      if (PROVENANCE.has(k)) continue;
      if (!(k in native)) problems.push(`'${k}' missing from the native registry`);
      else if (!(k in ref)) problems.push(`'${k}' INVENTED by the native registry`);
      else if (k === 'plugins') {
        const a = ref[k] as Record<string, unknown>[];
        const b = native[k] as Record<string, unknown>[];
        if (a.length !== b.length) problems.push(`plugin count ${a.length} vs ${b.length}`);
        for (let i = 0; i < Math.min(a.length, b.length); i++) {
          for (const kk of new Set([...Object.keys(a[i]), ...Object.keys(b[i])])) {
            if (!(kk in b[i])) problems.push(`plugin ${a[i].name}: '${kk}' missing`);
            else if (!(kk in a[i])) problems.push(`plugin ${b[i].name}: '${kk}' INVENTED`);
            else if (JSON.stringify(a[i][kk]) !== JSON.stringify(b[i][kk]))
              problems.push(`plugin ${a[i].name}: '${kk}' differs`);
          }
        }
      } else if (JSON.stringify(ref[k]) !== JSON.stringify(native[k])) {
        problems.push(`'${k}' differs`);
      }
    }
    expect(problems).toEqual([]);
  });

  test('byte-identity ACROSS TIERS is unavailable — stated as a checked fact', () => {
    // ⛔ So nobody writes a byte gate that cannot pass, and so the uniform order of the committed file
    //    is understood as a deliberate improvement rather than an accident.
    const ref = JSON.parse(JSON.stringify(buildRegistry('X', null))) as {
      plugins: Record<string, unknown>[];
    };
    const orders = new Set(ref.plugins.map((p) => Object.keys(p).join(',')));
    expect(orders.size).toBeGreaterThan(1);
    expect(ref.plugins.length).toBeGreaterThanOrEqual(40); // non-vacuity for the line above
  });

  test('the registry is non-vacuous: every table the UI resolves against is populated', () => {
    // A registry that parsed but was empty would render an app with no panels and fail no assertion
    // above except by accident.
    const reg = JSON.parse(fs.readFileSync(COMMITTED, 'utf-8'));
    expect(reg.plugins.length).toBeGreaterThanOrEqual(40);
    expect(Object.keys(reg.outputTypeTable).length).toBe(9);
    expect(Object.keys(reg.baseModels).sort()).toEqual(['indel', 'substitution']);
    expect(reg.schemaVersion).toBe(1);
    // Every plugin's `outputs` must resolve in the table — the contract the table exists for.
    for (const p of reg.plugins) {
      for (const o of (p.outputs ?? []) as string[]) {
        expect(Object.keys(reg.outputTypeTable)).toContain(o);
      }
    }
  });
});
