#!/usr/bin/env node
/**
 * `prepublishOnly` guard: refuse to publish a package whose tarball lacks the prebuilt WASM.
 *
 * The compiled WASM is deliberately NOT committed (a build artifact in git is what cost this repo
 * a 906 MB history rewrite).  Instead the release pipeline builds it and the published tarball
 * carries it, so `npm install evolmoves` works with no Rust toolchain.
 *
 * That guarantee only holds if a release can never go out without the artifacts.  This check does
 * not merely test that the files exist on disk — it asks npm for the ACTUAL pack list, because the
 * ways they get silently dropped are subtle and were all hit while building this pipeline:
 *
 *   - a nested `.gitignore` (wasm-pack writes one containing `*` into every output directory, and
 *     `rust/.gitignore` used to carry `/pkg`) overrides package.json's `files` allowlist;
 *   - `files` omitting the directories entirely.
 *
 * Both produce a healthy-looking publish whose installed CLI dies with
 * "WASM-accelerated kernel is unavailable".
 */
import { execFileSync } from 'child_process';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');

/** Paths that MUST be inside the tarball for the published CLI to run out of the box. */
const REQUIRED = [
    'rust/pkg/evolmoves_bg.wasm',
    'rust/pkg/evolmoves.js',
    // The browser (`--target web`) build, used by the in-browser kernel entry point.
    'rust/pkg-web/evolmoves_bg.wasm',
    'rust/pkg-web/evolmoves.js',
];

let packed;
try {
    // `npm pack --dry-run` runs `prepack` (which clears the wasm-pack ignore files) but NOT
    // `prepublishOnly`, so this cannot recurse.
    const out = execFileSync('npm', ['pack', '--dry-run', '--json'], {
        cwd: root, encoding: 'utf-8', stdio: ['ignore', 'pipe', 'ignore'], maxBuffer: 64 * 1024 * 1024,
    });
    packed = new Set(JSON.parse(out)[0].files.map((f) => f.path));
} catch (e) {
    console.error(`Refusing to publish: could not compute the pack list (${e.message}).`);
    process.exit(1);
}

const missing = REQUIRED.filter((f) => !packed.has(f));
if (missing.length > 0) {
    console.error(
        'Refusing to publish: the prebuilt WASM is NOT in the tarball.\n\n' +
        missing.map((f) => `  - ${f}`).join('\n') +
        '\n\nEither the artifacts were never built (run `npm run build:wasm`, which needs the Rust\n' +
        'toolchain + wasm-pack), or something is excluding them from the pack list — check for a\n' +
        'nested .gitignore under rust/pkg* and that package.json "files" still lists those dirs.\n' +
        'Publishing now would ship a package whose CLI cannot run.\n');
    process.exit(1);
}

console.error(`publish check OK — ${REQUIRED.length} WASM artifacts present in the tarball ` +
              `(${packed.size} files total).`);
