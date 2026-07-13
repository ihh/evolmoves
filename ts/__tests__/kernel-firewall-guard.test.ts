/**
 * Kernel firewall lint — the static guard that the EvolMoves MCMC kernel reads NO AMBIENT INPUT,
 * so it runs IDENTICALLY on the web and on the CLI (the kernel is a pure function of
 * (manifest, checkpoint, config), never of the host environment or the wall clock).
 *
 * WHY: a hidden host input inside the kernel makes the SAME chain silently take a different path
 * depending on WHERE it runs, breaking the WASM-everywhere bit-exact reproducibility contract:
 *   - `process.env.*`      — a value that exists on Node (CLI) but not the browser.  Backend/GPU
 *                            selection is the ONE legitimate switch and it is a set-once policy
 *                            (`ts/backend-policy.ts` `getBackend()` / `ts/gpu-policy.ts`
 *                            `getGpuPolicy()`), chosen at the boundary, NOT an env read.
 *   - `Date.now` / `performance.now` / `new Date(` — ambient WALL-CLOCK time.  A chain that reads
 *                            the clock is non-reproducible and machine-speed-dependent.  The
 *                            wall-clock CAP now lives at the boundary as a caller-supplied
 *                            `MCMCConfig.shouldStop` (`ts/run-controls.ts:wallClockShouldStop`);
 *                            the kernel owns no clock.
 *   - `Math.random`        — ambient randomness.  The kernel draws ONLY from the seeded,
 *                            checkpointable RNG (`ts/rng.ts`), never the global PRNG.
 *   - `require('fs')` / `from 'fs'` / `node:fs` — an eager Node builtin.  The in-browser kernel
 *                            entry (`ts/browser.ts`) has ZERO eager node builtins; file IO belongs
 *                            at the host boundary (lazy / dynamic import, or a boundary module).
 *
 * The repo has no eslint, so this jest source-scan IS the lint (house style of the other
 * source-scanning guards, e.g. `detmath-seam-guard.test.ts`).  It fails on ANY banned pattern in a
 * non-exempt, non-backlogged kernel file.  A `WIDENING_BACKLOG` set tracks any file still awaiting
 * migration; the deliverable of the firewall work is that it is EMPTY.
 *
 * ALLOW-LIST BOUNDARY (files that legitimately touch the process/time/IO boundary and so are exempt):
 *   - `__tests__/`, `__test__/`, `*.test.ts`, `*.d.ts`   — tests + type decls, not the kernel
 *   - `cli/`, `io/`, `browser.ts`                        — the process/host entry points
 *   - `experiments/`                                     — one-off diagnostics/benchmarks, not the chain
 *   - `webgpu/`, `wasm/`                                 — the GPU/WASM shims (host-detection boundary)
 *   - `ledger/*`                                          — the ledger server/persistence + AWS-deploy boundary
 *   - `run-controls.ts`                                  — the BOUNDARY wall-clock helper (its `Date.now`
 *                                                          converts a time budget into `shouldStop`; NOT
 *                                                          reachable from `browser.ts`'s kernel closure)
 *   - `mcmc-runner.ts`, `replica-mcmc.ts`, `multichain-mcmc.ts` — the RUN ORCHESTRATION tier.  These
 *                                                          DRIVE the kernel; none is in `browser.ts`'s
 *                                                          in-browser closure.  Their `Date.now` is
 *                                                          run-scoped observability ONLY — per-move
 *                                                          profiling + snapshot timestamps + the
 *                                                          orchestrators' own global wall-clock check —
 *                                                          none of which feeds the chain trajectory.
 *   - `fsa/`                                             — the FSA pipeline (excluded from `browser.ts`);
 *                                                          its `Math.random` is a caller-supplied-rng fallback.
 *   - `checkpoint-store.ts`, `nn-trajectory-logger.ts`  — persistence / trace SINKS (Node fs IO).
 *   - `perf-counters.ts`                                 — a profiling INSTRUMENT: `performance.now` is a
 *                                                          browser-safe Web API, used only for OFF-by-default
 *                                                          timing accumulators that never feed the chain.
 *   - `leaf-annotations.ts`                              — a Node-only `loadLeafAnnotationsTSV` fs entry;
 *                                                          Vite externalises the `fs` import to a stub in the
 *                                                          browser bundle (dead code, mirrors `webgpu/host.ts`).
 * Everything else under `ts/` is the kernel closure and MUST be free of every banned pattern.
 */
import * as fs from 'fs';
import * as path from 'path';

const TS_ROOT = path.join(__dirname, '..');

/** Matches a real `process.env` read/write (followed by `.`, `[`, `)`, `}`, whitespace, or EOL). */
const PROCESS_ENV_RE = /\bprocess\s*\.\s*env\b/;

/** The banned ambient-input patterns.  `process.env` is the original; the rest (wall-clock time,
 *  ambient randomness, eager `fs`) were folded in once the runner's wall-clock cap moved to the
 *  boundary `shouldStop` (`ts/run-controls.ts`). */
const BANNED: { name: string; re: RegExp }[] = [
    { name: 'process.env', re: PROCESS_ENV_RE },
    { name: 'Date.now', re: /\bDate\s*\.\s*now\b/ },
    { name: 'performance.now', re: /\bperformance\s*\.\s*now\b/ },
    { name: 'new Date(', re: /\bnew\s+Date\s*\(/ },
    { name: 'Math.random', re: /\bMath\s*\.\s*random\b/ },
    { name: "require('fs')", re: /\brequire\s*\(\s*['"](?:node:)?fs['"]\s*\)/ },
    { name: "from 'fs'", re: /\bfrom\s+['"](?:node:)?fs['"]/ },
    { name: 'node:fs', re: /['"]node:fs['"]/ },
];

/**
 * The widening backlog: kernel files that STILL contain a banned pattern, pending migration to the
 * boundary (set-once policy / seeded RNG / lazy fs / caller `shouldStop`).  The firewall deliverable
 * is that this is EMPTY.  A banned pattern in a file that is neither exempt (boundary) nor listed
 * here is a build failure.
 */
const WIDENING_BACKLOG = new Set<string>([]);

/**
 * TIGHTER allow-list for `process.env` specifically: ONLY the true boundary tiers may read env directly
 * (the CLI + IO + ledger server + orchestration scripts).  The wasm/ + webgpu/ shims are DELIBERATELY NOT
 * here — env in a kernel shim is a web/CLI discrepancy (the browser has no process.env) and a ledger
 * hazard, and it silently hid the tsx WASM-load failure (2026-07-13).  Debug/behaviour switches route
 * through ts/debug-flags.ts (setDebugFlags/debugFlag) + ts/gpu-policy.ts (setSubgroupsDisabled/…) instead,
 * set ONCE at the CLI boundary from a flag/manifest directive.
 */
function isEnvExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.includes('__test__/')
        || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('cli/')
        || rel.startsWith('io/')
        || rel.startsWith('ledger/')            // the ledger server/persistence boundary (LEDGER_*/PORT/AWS)
        || rel.startsWith('experiments/')
        || rel.startsWith('benchmarks/')
        || rel.startsWith('webgpu/scripts/')    // standalone GPU profiling scripts (boundary, not the kernel)
        || rel === 'run-controls.ts'            // wall-clock budget boundary
        || rel === 'mcp/server.ts';             // the MCP server boundary
}

/** Directories / files that legitimately touch the process/time/IO boundary (see the header allow-list). */
function isExempt(rel: string): boolean {
    return rel.includes('__tests__/') || rel.includes('__test__/')
        || rel.endsWith('.test.ts') || rel.endsWith('.d.ts')
        || rel.startsWith('cli/')
        || rel.startsWith('io/')
        || rel.startsWith('experiments/')
        // Cross-tool benchmark harness (F4.5): orchestration/IO that emits configs, runs external
        // tools, and renders reports — a boundary tier like experiments/, never the kernel closure.
        || rel.startsWith('benchmarks/')
        || rel.startsWith('webgpu/')
        || rel.startsWith('wasm/')          // the GPU/WASM shims + loader (host-detection boundary)
        || rel === 'browser.ts'
        // The whole ledger subsystem is a persistence/server BOUNDARY (the proof-of-computation ledger —
        // server, storage, and the AWS Lambda/DynamoDB/dispatch deployment), not the MCMC kernel: it reads
        // env config + wall-clock timestamps at its boundary by design.
        || rel.startsWith('ledger/')
        // Run-control boundary helper: converts a wall-clock budget into `shouldStop`.
        || rel === 'run-controls.ts'
        // Run-orchestration tier (drives the kernel; excluded from browser.ts's in-browser closure):
        // run-scoped observability `Date.now` only — per-move profiling, snapshot timestamps, and the
        // orchestrators' own global wall-clock check — none of which feeds the chain trajectory.
        || rel === 'mcmc-runner.ts'
        || rel === 'replica-mcmc.ts'
        || rel === 'multichain-mcmc.ts'
        || rel.startsWith('fsa/')            // FSA pipeline (excluded from browser.ts); caller-rng fallback
        // Persistence / trace sinks (Node fs IO) + the OFF-by-default profiling instrument.
        || rel.startsWith('checkpoint-store')
        || rel === 'nn-trajectory-logger.ts'
        || rel === 'perf-counters.ts'
        // Node-only fs entry (loadLeafAnnotationsTSV); Vite externalises `fs` in the browser bundle.
        || rel === 'leaf-annotations.ts';
}

/**
 * Blank out `//` line-comments and `/* … *​/` block comments (preserving line count), so a banned
 * token inside a comment — e.g. a JSDoc `@example` that writes `Math.random()` — is NOT flagged.
 * Block comments are stripped statefully (they span lines: JSDoc examples live in `/** … *​/`).
 */
function stripComments(src: string): string[] {
    const out: string[] = [];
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
        out.push(res);
    }
    return out;
}

/** Scan a source for a pattern (comment-blind).  Returns one hit per offending line. */
function scanForPattern(source: string, re: RegExp): { line: number; text: string }[] {
    const lines = stripComments(source);
    const hits: { line: number; text: string }[] = [];
    for (let i = 0; i < lines.length; i++) {
        if (re.test(lines[i])) hits.push({ line: i + 1, text: lines[i].trim() });
    }
    return hits;
}

/** Back-compat alias used by the self-tests below. */
function scanForProcessEnv(source: string): { line: number; text: string }[] {
    return scanForPattern(source, PROCESS_ENV_RE);
}

/** Scan a source for ANY banned pattern.  Returns `{line, text, pattern}` per offending line. */
function scanForBanned(source: string): { line: number; text: string; pattern: string }[] {
    const out: { line: number; text: string; pattern: string }[] = [];
    for (const { name, re } of BANNED) {
        for (const h of scanForPattern(source, re)) out.push({ ...h, pattern: name });
    }
    return out;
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

describe('kernel firewall lint — the MCMC kernel reads no ambient input (env / time / randomness / fs)', () => {
    // 1. No kernel ambient reads: any non-exempt, non-backlogged file with a banned pattern FAILS.
    test('no banned ambient-input pattern in the kernel closure (non-exempt, non-backlogged file)', () => {
        const offenders: string[] = [];
        for (const rel of walkTs(TS_ROOT)) {
            if (WIDENING_BACKLOG.has(rel)) continue;
            for (const h of scanForBanned(fs.readFileSync(path.join(TS_ROOT, rel), 'utf8'))) {
                // PER-PATTERN exemption: `process.env` gets a TIGHTER allow-list than the fs/time
                // patterns.  The wasm/ + webgpu/ shims are a host-detection/IO boundary (they may load
                // the module via fs) but they must NOT read process.env — env there is a web/CLI
                // discrepancy + ledger hazard, and it silently hid the tsx WASM-load failure.  They
                // route debug/behaviour switches through ts/debug-flags.ts + ts/gpu-policy.ts instead.
                const exempt = h.pattern === 'process.env' ? isEnvExempt(rel) : isExempt(rel);
                if (exempt) continue;
                offenders.push(`  ${rel}:${h.line}  [${h.pattern}]  ${h.text}`);
            }
        }
        expect(offenders.length === 0 ? '' :
            `Ambient-input read(s) in the kernel closure.  Route through the set-once backend/GPU policy\n`
            + `(ts/backend-policy.ts / ts/gpu-policy.ts), the seeded RNG (ts/rng.ts), a caller-supplied\n`
            + `shouldStop (ts/run-controls.ts) instead of the wall clock, or a lazy/boundary fs import —\n`
            + `or (if genuinely a boundary file) add it to the allow-list in isExempt() with a reason:\n${offenders.join('\n')}`,
        ).toBe('');
    });

    // 2. Deliverable: the backlog is EMPTY (the firewall work removed every kernel ambient read).
    test('WIDENING_BACKLOG is empty (zero kernel ambient reads remain)', () => {
        expect(Array.from(WIDENING_BACKLOG)).toEqual([]);
    });

    // 3. Backlog hygiene: any listed file still exists and still has a banned pattern (else prune it).
    test('WIDENING_BACKLOG has no stale entries', () => {
        const stale: string[] = [];
        for (const rel of WIDENING_BACKLOG) {
            const abs = path.join(TS_ROOT, rel);
            if (!fs.existsSync(abs)) { stale.push(`${rel} (deleted)`); continue; }
            if (scanForBanned(fs.readFileSync(abs, 'utf8')).length === 0) stale.push(`${rel} (migrated — remove it)`);
        }
        expect(stale.length === 0 ? '' : `WIDENING_BACKLOG has stale entries (delete these lines):\n  ${stale.join('\n  ')}`).toBe('');
    });

    // 4. Self-tests — the scanner fires on real reads, ignores lookalikes, and ignores comments.
    test('the scanner fires correctly (self-test)', () => {
        // process.env
        expect(scanForProcessEnv("const x = process.env.FOO;").length).toBe(1);
        expect(scanForProcessEnv("if (process.env['BAR'] === '1') {}").length).toBe(1);
        expect(scanForProcessEnv("const e = process . env . BAZ;").length).toBe(1);   // whitespace tolerant
        expect(scanForProcessEnv("processData(env);").length).toBe(0);               // not process.env
        expect(scanForProcessEnv("const env = getBackend();").length).toBe(0);       // a bare `env` local
        expect(scanForProcessEnv("// mentions process<dot>env conceptually").length).toBe(0);

        // time / randomness / fs
        expect(scanForBanned("const t = Date.now();").length).toBe(1);
        expect(scanForBanned("const t = performance.now();").length).toBe(1);
        expect(scanForBanned("const d = new Date();").length).toBe(1);
        expect(scanForBanned("const r = Math.random();").length).toBe(1);
        expect(scanForBanned("import * as fs from 'fs';").length).toBe(1);
        expect(scanForBanned("const fs = require('fs');").length).toBe(1);
        // `node:fs` trips BOTH the `from 'fs'` and the `node:fs` pattern — either way it is flagged.
        expect(scanForBanned("import fs from 'node:fs';").length).toBeGreaterThanOrEqual(1);

        // lookalikes must NOT fire
        expect(scanForBanned("const updated = new DateFormatter();").length).toBe(0);
        expect(scanForBanned("import { readFile } from './fs-helpers';").length).toBe(0);  // not the `fs` builtin
        expect(scanForBanned("const x = randomize(seed);").length).toBe(0);

        // comments (incl. multi-line JSDoc @example) must NOT fire
        expect(scanForBanned("// see Date.now() docs").length).toBe(0);
        expect(scanForBanned("/**\n * const rng = () => Math.random();\n */").length).toBe(0);
        expect(scanForBanned("x(); /* import fs from 'fs' */").length).toBe(0);
    });

    // 5. Per-pattern policy: process.env is FORBIDDEN in the wasm/webgpu shims (the 2026-07-13 fix — env
    //    there silently hid the tsx WASM-load failure), even though fs/require stay exempt (the loader).
    test('process.env is forbidden in the wasm/webgpu shims, but fs/require stay exempt there', () => {
        for (const rel of ['wasm/smide-wasm.ts', 'wasm/felsenstein-wasm.ts', 'webgpu/host.ts', 'webgpu/dispatchers/smide.ts']) {
            expect(isEnvExempt(rel)).toBe(false);   // an env read here now FAILS the lint
            expect(isExempt(rel)).toBe(true);       // ...but the loader's fs/require is still allowed
        }
        // standalone GPU profiling scripts remain a boundary (may read env)
        expect(isEnvExempt('webgpu/scripts/run-profile-forward.ts')).toBe(true);
        // the CLI / IO / ledger boundary may read env
        expect(isEnvExempt('cli/evolmoves.ts')).toBe(true);
        expect(isEnvExempt('ledger/server.ts')).toBe(true);
    });
});
