#!/usr/bin/env node
/**
 * ★★ **Emit `ts/options-spec.generated.ts` from the native binary.**
 *
 * # Why this direction
 *
 * Until 2026-11-29 the flow was `ts/options-spec.ts` → `dump-options-spec.ts` →
 * `rust/src/cli/options_spec_data.json`: TypeScript authored the native binary's own option surface.
 * The owner reversed it ("authorship moved to Rust now"), so the authored source is
 * `rust/src/cli/options_spec_table.rs` and this script emits the TypeScript.
 *
 * ⛔ **The emitted file is COMMITTED, not built on demand.** The web build must not depend on a cargo
 * binary existing — that is the exact coupling W8-4 flags as "breaks the web BUILD". A committed
 * artifact plus a regenerate-and-diff check (`native-cli-options-spec-generated.test.ts`) keeps the web build
 * dependency-free while still making drift a red test.
 *
 * Usage: `npm run gen:options-spec` (requires `cargo build --release --features cli`).
 */
import { execFileSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BIN = path.join(ROOT, 'rust', 'target', 'release', 'evolmoves');
const OUT = path.join(ROOT, 'ts', 'options-spec.generated.ts');

/** The emitted source, as a string — exported so the drift test can compare without shelling out twice. */
export function renderOptionsSpecModule(specs) {
    const q = (s) => JSON.stringify(s);
    const lines = [];
    lines.push('/**');
    lines.push(' * ⛔⛔ **GENERATED FILE — DO NOT EDIT.**');
    lines.push(' *');
    lines.push(' * Emitted from `rust/src/cli/options_spec_table.rs`, the AUTHORED option spec, by');
    lines.push(' * `npm run gen:options-spec`. Edit the Rust table and regenerate; an edit here is');
    lines.push(' * overwritten and is caught by `ts/__tests__/native-cli-options-spec-generated.test.ts`.');
    lines.push(' *');
    lines.push(' * ★ Authorship moved to Rust on 2026-11-29 (owner decision). Before that this data lived in');
    lines.push(' * `ts/options-spec.ts` and was dumped INTO the Rust tree; the arrow now points the other way,');
    lines.push(' * which is what lets `ts/options-spec.ts` survive the TypeScript retirement as a thin typed');
    lines.push(' * wrapper rather than as 479 hand-maintained entries.');
    lines.push(' *');
    lines.push(' * ⚠ `parseArg` is NOT here and cannot be: it is a function, and this file is data. The two');
    lines.push(' * specs that carry one get it reattached by key in `ts/options-spec.ts`.');
    lines.push(' */');
    lines.push("import type { OptionSpec } from './options-spec';");
    lines.push('');
    lines.push('/** Every option, in registration order — which is `--help` listing order on both tiers. */');
    lines.push('export const OPTION_SPECS_DATA: readonly Omit<OptionSpec, \'parseArg\'>[] = [');
    for (const s of specs) {
        const parts = [
            `command: ${q(s.command)}`,
            `key: ${q(s.key)}`,
            `manifestRole: ${q(s.manifestRole)}`,
            `cliFlag: ${q(s.cliFlag)}`,
            `kind: ${q(s.kind)}`,
            `group: ${q(s.group)}`,
        ];
        if (s.mandatory !== undefined) parts.push(`mandatory: ${s.mandatory}`);
        if (s.default !== undefined) parts.push(`default: ${q(s.default)}`);
        if (s.choices !== undefined) parts.push(`choices: [${s.choices.map(q).join(', ')}]`);
        parts.push(`help: ${q(s.help)}`);
        lines.push(`  { ${parts.join(', ')} },`);
    }
    lines.push('];');
    lines.push('');
    return lines.join('\n');
}

/** Read the spec from the native binary. Throws (never returns a partial list) if it cannot. */
export function readSpecsFromBinary(bin = BIN) {
    if (!fs.existsSync(bin)) {
        throw new Error(
            `native binary not found at ${bin}\n` +
                `  Build it first: cargo build --release --features cli --manifest-path rust/Cargo.toml\n` +
                `  (the [[bin]] target requires the 'cli' feature, so a plain cargo build leaves it absent)`,
        );
    }
    const out = execFileSync(bin, ['capabilities', '--what', 'options'], {
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
    });
    const specs = JSON.parse(out).options;
    // ⛔ NON-VACUITY: an empty or truncated list would otherwise be written out as a valid-looking
    //    module, and every consumer would silently see no options at all.
    if (!Array.isArray(specs) || specs.length < 400) {
        throw new Error(`capabilities returned ${specs?.length ?? 'no'} options — refusing to emit`);
    }
    return specs;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const specs = readSpecsFromBinary();
    const text = renderOptionsSpecModule(specs);
    // `--stdout` prints instead of writing, so a drift test can regenerate without touching the tree.
    // ⚠ The test shells out to THIS script rather than importing it: jest transforms TypeScript to
    //    CJS and cannot `import` an `.mjs`, and shelling out has the better property anyway — it
    //    exercises the exact command a human runs, not an importable subset of it.
    if (process.argv.includes('--stdout')) {
        process.stdout.write(text);
    } else {
        fs.writeFileSync(OUT, text);
        console.error(`wrote ${path.relative(ROOT, OUT)} (${specs.length} options)`);
    }
}
