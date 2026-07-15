/**
 * Cache-registry lint — no HIDDEN global cache.  Every module-level enumerable (`Map`) cache in the
 * kernel closure must register with the central cache registry (`ts/cache/cache-registry.ts`), so it
 * is FLUSHABLE (`resetAllKernelCaches`) and OBSERVABLE (`kernelCacheStats`).
 *
 * WHY (the checkpoint-resume-safety bug class — [[checkpoint-resume-safety-class]]): a hidden global
 * cache is hidden mutable state; if its key is ever not a pure function of chain-state content it can
 * silently return a stale value and break reproducibility.  The caches themselves are content-keyed
 * (correct by their keys), but "trust the keys" is not enough — a global cache must at minimum be
 * flushable and visible so a resume boundary / test / reused worker can guarantee a clean slate and
 * so its state can be inspected.  This source-scan (house style of `kernel-firewall-guard` /
 * `resume-safety-guard`) fails the build if a kernel file declares a cache-named module-level `Map`
 * without calling `registerKernelCache`.
 *
 * SCOPE — what must register:
 *   - a TOP-LEVEL (module-scope) `Map` whose NAME marks it a cache (`…Cache` / `…[Mm]emo` / `…By…`).
 * What is EXEMPT (and why):
 *   - `WeakMap` — keyed by object IDENTITY (a content object), so it can never return a wrong value
 *     for a different content, and it self-GCs (no unbounded growth, no cross-run staleness).  These
 *     are safe by construction and need no flush; not required to register.
 *   - populated-once REGISTRIES (`SLOT_CODECS`, `OUTPUT_RENDERERS`, the registry's own `_registry`) —
 *     stable plugin/type→handler lookups, not transient computed values; never stale.  Their names do
 *     not match the cache pattern, so they are not flagged.
 *   - function-LOCAL caches (declared inside a function) — per-invocation, GC'd with the call; not a
 *     global singleton.  The scan only matches module-scope (non-indented) declarations.
 */
import * as fs from 'fs';
import * as path from 'path';
import {
    listKernelCaches, resetAllKernelCaches, kernelCacheStats, registerKernelCache,
} from '../cache/cache-registry';
// Importing the cache modules registers them (registration is a module-load side effect).
import '../cache/felsenstein-cache';
import '../cache/column-memo';
import '../substmodels/mixfrag';

const TS_ROOT = path.join(__dirname, '..');

/** Blank out comments (preserving newlines) so a cache name in a doc-comment is not flagged. */
function stripComments(src: string): string {
    let out = '';
    let inBlock = false;
    for (const line of src.split('\n')) {
        let res = '';
        let i = 0;
        while (i < line.length) {
            if (inBlock) {
                const e = line.indexOf('*/', i);
                if (e < 0) { i = line.length; } else { i = e + 2; inBlock = false; }
                continue;
            }
            const lc = line.indexOf('//', i);
            const bc = line.indexOf('/*', i);
            if (lc >= 0 && (bc < 0 || lc < bc)) { res += line.slice(i, lc); i = line.length; }
            else if (bc >= 0) { res += line.slice(i, bc); i = bc + 2; inBlock = true; }
            else { res += line.slice(i); i = line.length; }
        }
        out += res + '\n';
    }
    return out;
}

/** A module-scope (non-indented) `const/let <cacheName> = new Map(` declaration. */
const TOP_LEVEL_MAP_CACHE_RE =
    /^(?:export\s+)?(?:const|let)\s+(\w*(?:[Cc]ache|[Mm]emo)\w*|\w*[Bb]y[A-Z]\w*)\s*(?::[^=]+)?=\s*new\s+Map\b/m;

function isExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.includes('__test__/')
        || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('experiments/')
        || rel.startsWith('benchmarks/')
        || rel.startsWith('webgpu/')       // GPU pipeline caches keyed by GPUDevice (a device handle, not chain state)
        || rel.startsWith('wasm/')
        || rel.startsWith('cli/')
        || rel.startsWith('ledger/')
        || rel === 'cache/cache-registry.ts';   // the registry's own bookkeeping Map
}

function walkTs(dir: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const abs = path.join(dir, entry.name);
        if (entry.isDirectory()) out.push(...walkTs(abs));
        else if (entry.name.endsWith('.ts')) out.push(path.relative(TS_ROOT, abs).split(path.sep).join('/'));
    }
    return out;
}

describe('cache-registry lint — no hidden global cache in the kernel closure', () => {
    test('every module-level Map cache registers with the cache registry', () => {
        const offenders: string[] = [];
        for (const rel of walkTs(TS_ROOT)) {
            if (isExempt(rel)) continue;
            const src = stripComments(fs.readFileSync(path.join(TS_ROOT, rel), 'utf8'));
            if (TOP_LEVEL_MAP_CACHE_RE.test(src) && !/\bregisterKernelCache\s*\(/.test(src)) {
                offenders.push(`  ${rel}  — declares a module-level Map cache but never calls registerKernelCache()`);
            }
        }
        expect(offenders.length === 0 ? '' :
            `Hidden global cache(s): a module-level Map cache that is not registered with the cache\n`
            + `registry (ts/cache/cache-registry.ts) — so it cannot be flushed (resetAllKernelCaches) or\n`
            + `traced (kernelCacheStats).  Register it with registerKernelCache({name, reset, size}), or —\n`
            + `if it is a populated-once REGISTRY (not a transient cache) — rename it off the *Cache/*Memo\n`
            + `/*By* pattern, or add it to isExempt() with a reason:\n${offenders.join('\n')}`,
        ).toBe('');
    });

    test('the known kernel caches are registered, flushable, and traceable', () => {
        const names = listKernelCaches();
        for (const n of ['felsenstein.expByParams', 'columnMemo.byCtx', 'mixfrag.byParamsKey']) {
            expect(names).toContain(n);
        }
        // Trace shape: every entry reports a name + numeric size.
        for (const s of kernelCacheStats()) {
            expect(typeof s.name).toBe('string');
            expect(typeof s.size).toBe('number');
        }
        // Flush must run without error and leave every cache empty (size 0 for enumerable ones).
        expect(() => resetAllKernelCaches()).not.toThrow();
        for (const s of kernelCacheStats()) expect(s.size).toBeLessThanOrEqual(0);
    });

    test('registerKernelCache is idempotent by name (re-import under a module reset is safe)', () => {
        const before = listKernelCaches().length;
        registerKernelCache({ name: 'felsenstein.expByParams', reset: () => {}, size: () => 0 });
        expect(listKernelCaches().length).toBe(before);   // replaced, not duplicated
    });
});
