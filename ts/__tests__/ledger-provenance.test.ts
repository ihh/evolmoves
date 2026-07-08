/**
 * Tests for the build-baked kernel provenance (platform.ts `kernelProvenance`) and the standalone
 * active-plugin provenance helper (plugin-provenance.ts `activePluginProvenance`).
 *
 * The kernel-provenance tests toggle the generated module ON DISK and evaluate `kernelProvenance()` in a
 * CLEAN `tsx` SUBPROCESS each time — jest builds its module-resolver map at startup, so a mid-run write of
 * a `.ts` file is not resolvable in-process; a fresh subprocess resolves the current disk state faithfully.
 * They verify the PRESENT path (baked hash/commit/dirty flow through) and the ABSENT path (fresh checkout →
 * clean fallback to `hash:'unknown'` with no commit/dirty), writing a FIXTURE generated module and
 * regenerating the real one afterwards so the worktree is left consistent.
 */
import * as fs from 'fs';
import * as path from 'path';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';
import type { CodeProvenance } from '../ledger/block';
import { activePluginProvenance } from '../ledger/plugin-provenance';
import { allPlugins } from '../plugin-registry-index';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..', '..');
const GEN = path.resolve(here, '..', 'ledger', 'kernel-provenance.generated.ts');
const BAK = GEN + '.testbak';

/** Evaluate `kernelProvenance()` in a fresh tsx subprocess so it reflects the CURRENT on-disk state of
 *  the generated module (bypassing jest's startup-frozen module resolver). */
function kernelProvenanceFresh(): CodeProvenance {
    const snippet =
        "import('./ts/ledger/platform.ts').then(m => process.stdout.write(JSON.stringify(m.kernelProvenance())))";
    const out = execSync(`npx tsx -e "${snippet}"`, { cwd: repoRoot, stdio: ['ignore', 'pipe', 'ignore'] });
    return JSON.parse(out.toString()) as CodeProvenance;
}

describe('kernelProvenance (build-baked)', () => {
    beforeAll(() => {
        if (fs.existsSync(GEN)) fs.renameSync(GEN, BAK);
    });
    afterAll(() => {
        // Restore/regenerate: prefer the original, else regenerate via the emitter so the worktree is clean.
        if (fs.existsSync(GEN)) fs.rmSync(GEN);
        if (fs.existsSync(BAK)) fs.renameSync(BAK, GEN);
        else execSync('node scripts/emit-kernel-provenance.mjs', { cwd: repoRoot, stdio: 'ignore' });
    });

    it('falls back cleanly to hash:"unknown" (no commit/dirty) when the generated module is absent', () => {
        if (fs.existsSync(GEN)) fs.rmSync(GEN);
        const prov = kernelProvenanceFresh();
        expect(prov.hash).toBe('unknown');
        expect(prov.commit).toBeUndefined();
        expect(prov.dirty).toBeUndefined();
        expect(typeof prov.version).toBe('string');
        expect(prov.version.length).toBeGreaterThan(0);
    });

    it('merges the baked hash/commit/dirty when the generated module is present', () => {
        const hash = 'a'.repeat(64);
        const commit = 'b'.repeat(40);
        fs.writeFileSync(
            GEN,
            `export const KERNEL_PROVENANCE = { "hash": "${hash}", "commit": "${commit}", "dirty": true } as const;\n`,
        );
        const prov = kernelProvenanceFresh();
        expect(prov.hash).toBe(hash);
        expect(prov.commit).toBe(commit);
        expect(prov.dirty).toBe(true);
        expect(typeof prov.version).toBe('string');
    });

    it('omits commit/dirty when the baked module carries only a hash', () => {
        const hash = 'c'.repeat(64);
        fs.writeFileSync(GEN, `export const KERNEL_PROVENANCE = { "hash": "${hash}" } as const;\n`);
        const prov = kernelProvenanceFresh();
        expect(prov.hash).toBe(hash);
        expect(prov.commit).toBeUndefined();
        expect(prov.dirty).toBeUndefined();
    });

    it('the emitter produces a module whose baked fields kernelProvenance surfaces end-to-end', () => {
        const emitted = JSON.parse(
            execSync('node scripts/emit-kernel-provenance.mjs', { cwd: repoRoot, stdio: ['ignore', 'pipe', 'ignore'] })
                .toString().trim().split('\n').pop() as string,
        ) as { hash?: string; commit?: string; dirty?: boolean };
        const prov = kernelProvenanceFresh();
        if (emitted.hash !== undefined) expect(prov.hash).toBe(emitted.hash);
        if (emitted.commit !== undefined) expect(prov.commit).toBe(emitted.commit);
        if (emitted.dirty !== undefined) expect(prov.dirty).toBe(emitted.dirty);
    });
});

describe('activePluginProvenance', () => {
    it('maps a known plugin id to its provenance ({id} + version/hash when present)', () => {
        const known = allPlugins()[0];
        const prov = activePluginProvenance([known.name]);
        expect(prov).toHaveLength(1);
        expect(prov[0].id).toBe(known.name);
        // version/hash are present iff the descriptor carries them
        if (typeof known.version === 'string' && known.version.length > 0) {
            expect(prov[0].version).toBe(known.version);
        } else {
            expect(prov[0].version).toBeUndefined();
        }
    });

    it('skips an unknown id (names no discoverable plugin)', () => {
        expect(activePluginProvenance(['no-such-plugin-xyz'])).toEqual([]);
    });

    it('keeps only the known ids from a mixed list, de-duplicating', () => {
        const known = allPlugins()[0].name;
        const prov = activePluginProvenance([known, 'no-such-plugin-xyz', known]);
        expect(prov).toHaveLength(1);
        expect(prov[0].id).toBe(known);
    });

    it('returns an empty array for no active plugins', () => {
        expect(activePluginProvenance([])).toEqual([]);
    });
});
