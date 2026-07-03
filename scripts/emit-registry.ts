#!/usr/bin/env npx tsx
/**
 * emit-registry — write `registry.json`, the machine-readable plugin-discovery file EvolBrews reads.
 *
 * The frontend renders every config panel FROM this file (execution-plan §0C): the tree-prior /
 * factor radios, the compositional checkboxes, each plugin's parameters (Priors panel), operators
 * (Operators panel), and outputs (Results panels).  It is a pure PROJECTION of the in-repo
 * descriptor registries (`allPlugins()`) + the `OUTPUT_TYPE_TABLE` — no hand-maintained duplicate.
 *
 *   npm run emit-registry            # → ./registry.json
 *   npm run emit-registry -- <path>  # → <path>
 *
 * Determinism: the ONLY non-reproducible fields are `evolmovesVersion` (from package.json) and
 * `gitSha` (from `git rev-parse HEAD`).  `registry.test.ts` snapshots the version-independent body
 * (schema + plugins + outputTypeTable), so a descriptor change is caught in review.
 *
 * ESM-only (`import.meta`) — the repo runs both tsx (script) and jest (test, `@swc/jest` es6) as
 * ES modules, so there is no `require`/`__dirname`/`require.main`.
 */
import * as fs from 'fs';
import * as path from 'path';
import { execSync } from 'child_process';
import { fileURLToPath, pathToFileURL } from 'url';
import { allPlugins, BASE_MODELS, REGISTRY_SCHEMA_VERSION } from '../ts/plugin-registry-index';
import { OUTPUT_TYPE_TABLE, PluginDescriptor } from '../ts/plugin-registry';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_PLUGIN_VERSION = '1.0.0';

export interface RegistryFile {
    /** Schema version of registry.json itself — the frontend refuses a NEWER one than it knows. */
    schemaVersion: number;
    /** evolmoves tool version (package.json). */
    evolmovesVersion: string;
    /** `git rev-parse HEAD`, or null outside a git checkout. */
    gitSha: string | null;
    /** The closed OutputType → (format, renderer, meaning) table (each `outputs` key resolves here). */
    outputTypeTable: typeof OUTPUT_TYPE_TABLE;
    /** The DEFAULT models (substitution / indel) documented for when no plugin claims that factor. */
    baseModels: typeof BASE_MODELS;
    /** Every discoverable plugin, each with a resolved `version` (defaulting to 1.0.0). */
    plugins: (PluginDescriptor & { version: string })[];
}

function readEvolmovesVersion(): string {
    try {
        const pkg = JSON.parse(fs.readFileSync(path.resolve(scriptDir, '..', 'package.json'), 'utf-8'));
        return typeof pkg.version === 'string' ? pkg.version : '0.0.0';
    } catch {
        return '0.0.0';
    }
}

function readGitSha(): string | null {
    try {
        const sha = execSync('git rev-parse HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
        return /^[0-9a-f]{40}$/.test(sha) ? sha : null;
    } catch {
        return null;
    }
}

/** Build the registry object (pure aside from version/gitSha) — exported so the test can assert on
 *  the body without shelling out. */
export function buildRegistry(evolmovesVersion: string, gitSha: string | null): RegistryFile {
    const plugins = allPlugins().map((p) => ({ ...p, version: p.version ?? DEFAULT_PLUGIN_VERSION }));
    return {
        schemaVersion: REGISTRY_SCHEMA_VERSION,
        evolmovesVersion,
        gitSha,
        outputTypeTable: OUTPUT_TYPE_TABLE,
        baseModels: BASE_MODELS,
        plugins,
    };
}

function main(): void {
    const outPath = process.argv[2] ?? path.resolve(scriptDir, '..', 'registry.json');
    const registry = buildRegistry(readEvolmovesVersion(), readGitSha());
    fs.writeFileSync(outPath, JSON.stringify(registry, null, 2) + '\n');
    process.stderr.write(`Wrote ${registry.plugins.length} plugins → ${outPath} (schema v${registry.schemaVersion}, evolmoves ${registry.evolmovesVersion})\n`);
}

// Run main() only when invoked directly as a script (not when imported by the test).
if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
    main();
}
