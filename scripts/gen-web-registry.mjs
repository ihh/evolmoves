#!/usr/bin/env node
/**
 * ★★ **W8-4 — emit `web/public/registry.json` from the native binary.**
 *
 * # Why this direction
 *
 * EvolBrew renders every config panel from this document. It used to be produced by
 * `scripts/emit-registry.ts`, which imports `ts/plugin-registry-index` — so it **cannot outlive the
 * TypeScript retirement**: the day `ts/` moves to the attic, the web build loses its only way to
 * produce the file it cannot start without. `evolmoves registry` replaces that import with the
 * authored Rust registry.
 *
 * ⛔ **The emitted file is COMMITTED, and the web build no longer regenerates it.** The alternative —
 * pointing `prebuild` at the binary — would make `npm run build` in `web/` require a cargo toolchain,
 * which is precisely the coupling W8-4 flags as "breaks the web BUILD". A committed artifact plus a
 * drift check keeps the web build dependency-free while still making staleness a red test.
 *
 * ⚠ **`gitSha` is deliberately `null` in the committed file.** A real sha would be the commit that
 * last regenerated the registry, which goes stale immediately — and `web/src/App.tsx` SHOWS it in the
 * footer, so a stale value would name a build you are not running. Absent is honest; wrong is not. A
 * live regeneration can still pass `--git-sha`.
 *
 * Usage: `npm run gen:web-registry` (requires `cargo build --release --features cli`).
 */
import { execFileSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BIN = path.join(ROOT, 'rust', 'target', 'release', 'evolmoves');
const OUT = path.join(ROOT, 'web', 'public', 'registry.json');

/**
 * Render the registry exactly as it should be committed.
 *
 * ⚠ `evolmovesVersion` is read from `package.json` and passed IN rather than taken from the crate.
 * The repo carries two disagreeing version numbers (`Cargo.toml` 0.1.0, `package.json` 1.0.0) and
 * `App.tsx` stamps this field into every manifest it builds, so letting the binary answer would
 * silently change what every web-built manifest records — a reconciliation nobody has made, arriving
 * as a side effect of moving a generator. Reported, not resolved here.
 */
export function renderWebRegistry(bin = BIN) {
    if (!fs.existsSync(bin)) {
        throw new Error(
            `native binary not found at ${bin}\n` +
                `  Build it first: cargo build --release --features cli --manifest-path rust/Cargo.toml`,
        );
    }
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    const version = typeof pkg.version === 'string' ? pkg.version : '0.0.0';
    const text = execFileSync(bin, ['registry', '--pretty', '--evolmoves-version', version], {
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
    });
    // ⛔ NON-VACUITY: a truncated or empty registry would be written out as a valid-looking file and
    //    the app would render an empty UI rather than fail.
    const reg = JSON.parse(text);
    if (!Array.isArray(reg.plugins) || reg.plugins.length < 40) {
        throw new Error(`registry has ${reg.plugins?.length ?? 'no'} plugins — refusing to emit`);
    }
    if (typeof reg.schemaVersion !== 'number' || !reg.outputTypeTable || !reg.baseModels) {
        throw new Error('registry is missing a required top-level field — refusing to emit');
    }
    return text;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    const text = renderWebRegistry();
    if (process.argv.includes('--stdout')) {
        process.stdout.write(text);
    } else {
        fs.mkdirSync(path.dirname(OUT), { recursive: true });
        fs.writeFileSync(OUT, text);
        const n = JSON.parse(text).plugins.length;
        console.error(`wrote ${path.relative(ROOT, OUT)} (${n} plugins)`);
    }
}
