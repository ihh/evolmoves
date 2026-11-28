/**
 * ★★ **W2-8 — every WebGPU/WGSL parity script is wired into a runner that actually RUNS it.**
 *
 * ## Why this exists
 *
 * ⛔ **MEASURED 2026-11-28: six parity scripts were executed by NOTHING, and the tier reported green.**
 * They sat in `npm run test:webgpu`, which invoked bare `node` — where there is no WebGPU adapter — so
 * each printed `SKIP: no WebGPU adapter` and the whole `&&` chain still **exited 0**. And they were
 * absent from `scripts/test-gpu.sh`, the runner that supplies an adapter through the node-gpu/Dawn
 * wrapper. Over its 13 scripts, `test:webgpu` measured **8 SKIP / 3 PASS, exit 0**, on a machine with
 * two RTX 2080 Tis.
 *
 * ⛔ That was not hypothetical. One of the six, `run-dynfield-parity`, was **FAILING**: the dynfield
 * field-pruning pipeline binds 14 storage buffers, `requestDevice` asked for no raised limits, and
 * WebGPU's default cap is 8 — so the pipeline never validated on ANY adapter and every dispatch
 * returned `0.0`, giving `max |diff| 37.88` against a `1e-3` tolerance. Fixed in `ts/webgpu/host.ts`.
 *
 * ⇒ this test is the RECURRENCE guard: a new `run-*.ts` that nobody wires in fails here, rather than
 * joining a tier that reports success without running.
 *
 * ## ⚠ Why a jest test can assert this at all
 *
 * `ts/webgpu` is excluded from jest by design (the scripts need a GPU). This test does not IMPORT
 * anything from there — it READS the filenames and the runner script as text. That is the only way a
 * CPU-only tier can hold a GPU-only tier accountable, and it is deliberately the weakest possible
 * coupling: it asserts WIRING, never behaviour.
 */
import * as fs from 'fs';
import * as path from 'path';

const ROOT = path.resolve(__dirname, '..', '..');
const SCRIPT_DIR = path.join(ROOT, 'ts', 'webgpu', 'scripts');
const RUNNER = path.join(ROOT, 'scripts', 'test-gpu.sh');

/**
 * Scripts that are deliberately NOT parity checks, each with the reason.
 * ⛔ Adding a row here is a claim about the FILE, not a way to silence the gate.
 */
const NOT_A_PARITY_CHECK: Record<string, string> = {
    'run-profile-forward': 'a PROFILER, not a check — it reports timings and has no pass/fail verdict',
};

/** The native-side wgpu integration tests, which the same runner must also execute. */
const WGPU_TESTS = [
    'wgpu_smide_parity',
    'wgpu_felsenstein_parity',
    'wgpu_triad_prefix_scan_parity',
    'wgpu_dynfield_parity',
    'wgpu_mixdom_parity',
];

describe('W2-8 — the WebGPU parity tier is wired to a runner that runs it', () => {
    const scripts = fs
        .readdirSync(SCRIPT_DIR)
        .filter((f) => f.startsWith('run-') && f.endsWith('.ts'))
        .map((f) => f.slice(0, -3))
        .sort();
    const runner = fs.readFileSync(RUNNER, 'utf8');

    test('the script population is non-empty (a broken glob would pass every check below)', () => {
        expect(scripts.length).toBeGreaterThanOrEqual(20);
    });

    test('every parity script is wired into scripts/test-gpu.sh, or declared not a check', () => {
        const unwired = scripts.filter(
            (s) => !(s in NOT_A_PARITY_CHECK) && !runner.includes(`${s}.ts`),
        );
        expect(unwired).toEqual([]);
    });

    test('every declared exemption still exists — a stale excuse cannot outlive its subject', () => {
        const stale = Object.keys(NOT_A_PARITY_CHECK).filter((s) => !scripts.includes(s));
        expect(stale).toEqual([]);
    });

    test('every native wgpu_*_parity test file is wired in too', () => {
        // ⚠ Two of the five (`wgpu_dynfield_parity`, `wgpu_mixdom_parity`) existed on disk and were
        //    listed NOWHERE until 2026-11-28. Both pass; nothing was running them.
        const dir = path.join(ROOT, 'rust', 'tests');
        const onDisk = fs
            .readdirSync(dir)
            .filter((f) => f.startsWith('wgpu_') && f.endsWith('.rs'))
            .map((f) => f.slice(0, -3))
            .sort();
        expect(onDisk).toEqual([...WGPU_TESTS].sort());
        for (const t of onDisk) expect(runner).toContain(t);
    });

    test('the runner invokes the wgpu tests ONE BINARY AT A TIME', () => {
        // ⛔ A single `cargo test --test A --test B --test C` ABORTS at the first non-zero exit, and
        //    `wgpu_felsenstein_parity` / `wgpu_mixdom_parity` PASS and then SIGSEGV in Dawn teardown —
        //    so the binaries after the first crasher never ran, while the summary still said PASS.
        //    MEASURED: "wgpu_*_parity (1 tests)" where the intent was ten.
        // ⚠ Scan CODE lines only. The comment in `test-gpu.sh` necessarily quotes the old
        //    `--test A --test B --test C` form it warns about, and a whole-file regex matched its own
        //    documentation (it did, first run) — the same self-match that bit the audit-order census.
        const code = runner
            .split('\n')
            .filter((l) => !l.trim().startsWith('#'))
            .join('\n');
        expect(/--test\s+\S+\s+--test\s+\S+/.test(code)).toBe(false);
        // …and the per-binary loop must actually be there, else "no multi-test invocation" is
        // satisfied by having no wgpu invocation at all.
        expect(code).toMatch(/for t in wgpu_/);
    });

    test('`npm run test:webgpu` points at the real runner, not a bare-node chain', () => {
        // ⛔ The bare-node chain was a GREEN report for a tier that ran almost nothing: bare `node` has
        //    no WebGPU adapter, so scripts printed SKIP and `&&` still exited 0.
        const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
        const cmd: string = pkg.scripts['test:webgpu'];
        expect(cmd).toContain('test-gpu.sh');
        expect(cmd).not.toMatch(/node .*run-.*parity\.ts.*&&/);
    });

    test('ts/webgpu is typechecked — it was in no gate at all', () => {
        // ⛔ It was excluded from typecheck, excluded from jest, and absent from CI. Four real type
        //    errors were sitting there, every one a RandomNumberGenerator passed where the BRANDED
        //    ForkedRng is required — a shared master stream handed to an awaited consumer, which is
        //    exactly the hazard that brand exists to make a compile error.
        const tc = fs.readFileSync(path.join(ROOT, 'tsconfig.typecheck.json'), 'utf8');
        const exclude: string[] = JSON.parse(tc.replace(/^\s*\/\/.*$/gm, '')).exclude ?? [];
        expect(exclude).not.toContain('ts/webgpu');
    });
});
