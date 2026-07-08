/**
 * process.env firewall lint — the static guard that the EvolMoves MCMC kernel reads NO ambient
 * environment, so it runs IDENTICALLY on the web and on the CLI (the kernel is a pure function of
 * (manifest, checkpoint, config), never of `process.env`).
 *
 * WHY: an `process.env.*` read inside the kernel is a hidden input — a value that exists on Node
 * (CLI) but not in the browser, so the same chain can silently take a different path (a different
 * backend, a disabled cache, a diagnostic branch) depending on where it runs.  Backend selection is
 * the ONE legitimate switch and it is a set-once policy (`ts/backend-policy.ts` `getBackend()` +
 * `ts/gpu-policy.ts` `getGpuPolicy()`), chosen at the boundary, NOT an env read.
 *
 * The repo has no eslint, so this jest source-scan IS the lint (house style of the other
 * source-scanning guards, e.g. `detmath-seam-guard.test.ts`).  It fails on ANY `process.env` in the
 * kernel closure.  A `WIDENING_BACKLOG` set tracks any file still awaiting migration; the deliverable
 * of the firewall work is that it is EMPTY (zero kernel env reads).
 *
 * SCOPE (this lint is process.env ONLY).  Date.now / performance.now / Math.random / fs are a
 * SEPARATE follow-up (they are added to this guard after the runner's wall-clock `Date.now` is moved
 * to a caller-supplied stop predicate).  Do not widen this lint to those yet.
 *
 * ALLOW-LIST BOUNDARY (files that legitimately touch the process boundary and so are exempt):
 *   - `__tests__/`, `__test__/`, `*.test.ts`, `*.d.ts`   — tests + type decls, not the kernel
 *   - `cli/`, `io/`, `browser.ts`                        — the process/host entry points
 *   - `experiments/`                                     — one-off diagnostics/benchmarks, not the chain
 *   - `webgpu/`, `wasm/`                                 — the GPU/WASM shims (host-detection boundary)
 *   - `ledger/{server,ledger-handlers,storage,sqlite}*`  — the ledger server/persistence boundary
 * Everything else under `ts/` is the kernel closure and MUST be free of `process.env`.
 */
import * as fs from 'fs';
import * as path from 'path';

const TS_ROOT = path.join(__dirname, '..');

/** Matches a real `process.env` read/write (followed by `.`, `[`, `)`, `}`, whitespace, or EOL). */
const PROCESS_ENV_RE = /\bprocess\s*\.\s*env\b/;

/**
 * The widening backlog: kernel files that STILL read `process.env`, pending migration to the
 * set-once policies.  The firewall deliverable is that this is EMPTY.  A `process.env` in a file that
 * is neither exempt (boundary) nor listed here is a build failure.
 */
const WIDENING_BACKLOG = new Set<string>([]);

/** Directories / files that legitimately touch the process boundary (see the header allow-list). */
function isExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.includes('__test__/')
        || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('cli/')
        || rel.startsWith('io/')
        || rel.startsWith('experiments/')
        || rel.startsWith('webgpu/')
        || rel.startsWith('wasm/')          // the GPU/WASM shims + loader (host-detection boundary)
        || rel === 'browser.ts'
        || rel.startsWith('ledger/server')
        || rel.startsWith('ledger/ledger-handlers')
        || rel.startsWith('ledger/storage')
        || rel.startsWith('ledger/sqlite');
}

/** Scan a source for `process.env` reads.  Returns one hit per offending line. */
function scanForProcessEnv(source: string): { line: number; text: string }[] {
    const lines = source.split('\n');
    const hits: { line: number; text: string }[] = [];
    for (let i = 0; i < lines.length; i++) {
        if (PROCESS_ENV_RE.test(lines[i])) hits.push({ line: i + 1, text: lines[i].trim() });
    }
    return hits;
}

/** Recursively list every `.ts` under `dir`, as repo-relative-to-ts/ paths (posix separators). */
function walkTs(dir: string): string[] {
    const out: string[] = [];
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const abs = path.join(dir, entry.name);
        if (entry.isDirectory()) out.push(...walkTs(abs));
        else if (entry.name.endsWith('.ts')) out.push(path.relative(TS_ROOT, abs).split(path.sep).join('/'));
    }
    return out;
}

describe('kernel firewall lint — the MCMC kernel reads no ambient process.env', () => {
    // 1. No kernel env reads: any non-exempt, non-backlogged file with `process.env` FAILS.
    test('no process.env in the kernel closure (non-exempt, non-backlogged file)', () => {
        const offenders: string[] = [];
        for (const rel of walkTs(TS_ROOT)) {
            if (isExempt(rel) || WIDENING_BACKLOG.has(rel)) continue;
            for (const h of scanForProcessEnv(fs.readFileSync(path.join(TS_ROOT, rel), 'utf8'))) {
                offenders.push(`  ${rel}:${h.line}  ${h.text}`);
            }
        }
        expect(offenders.length === 0 ? '' :
            `process.env read(s) in the kernel closure — route through the set-once backend/GPU policy\n`
            + `(ts/backend-policy.ts getBackend() / ts/gpu-policy.ts getGpuPolicy()), delete a cache/diagnostic\n`
            + `toggle, or (if genuinely a boundary file) add it to the allow-list in isExempt():\n${offenders.join('\n')}`,
        ).toBe('');
    });

    // 2. Deliverable: the backlog is EMPTY (the firewall work removed every kernel env read).
    test('WIDENING_BACKLOG is empty (zero kernel process.env reads remain)', () => {
        expect(Array.from(WIDENING_BACKLOG)).toEqual([]);
    });

    // 3. Backlog hygiene: any listed file still exists and still reads process.env (else prune it).
    test('WIDENING_BACKLOG has no stale entries', () => {
        const stale: string[] = [];
        for (const rel of WIDENING_BACKLOG) {
            const abs = path.join(TS_ROOT, rel);
            if (!fs.existsSync(abs)) { stale.push(`${rel} (deleted)`); continue; }
            if (scanForProcessEnv(fs.readFileSync(abs, 'utf8')).length === 0) stale.push(`${rel} (migrated — remove it)`);
        }
        expect(stale.length === 0 ? '' : `WIDENING_BACKLOG has stale entries (delete these lines):\n  ${stale.join('\n  ')}`).toBe('');
    });

    // 4. Self-tests — the scanner fires on real reads and ignores lookalikes.
    test('the scanner fires correctly (self-test)', () => {
        expect(scanForProcessEnv("const x = process.env.FOO;").length).toBe(1);
        expect(scanForProcessEnv("if (process.env['BAR'] === '1') {}").length).toBe(1);
        expect(scanForProcessEnv("const e = process . env . BAZ;").length).toBe(1);   // whitespace tolerant
        expect(scanForProcessEnv("processData(env);").length).toBe(0);               // not process.env
        expect(scanForProcessEnv("const env = getBackend();").length).toBe(0);       // a bare `env` local
        expect(scanForProcessEnv("// mentions process<dot>env conceptually").length).toBe(0);
    });
});
