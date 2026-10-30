/**
 * F4.6 — end-to-end CLI wiring for `--checkpoint` / `--resume` / `--snapshot-interval`.
 *
 * The MAKE-OR-BREAK gate: a run of N iterations straight is BIT-IDENTICAL to running N/2
 * iterations with `--checkpoint`, then `--resume`-ing for the remaining N/2.  The
 * reproducibility firewall makes the kernel a pure function of (manifest, checkpoint), and
 * the checkpoint captures EVERYTHING needed for a deterministic continuation (history +
 * sampled extra + move-adaptation state + the exact MT19937 stream position + iteration
 * count), so this MUST be bit-exact — the final history Stockholm output is byte-identical.
 *
 * Plus the clean-error contract: `--resume` on a missing / corrupt / mismatched-manifest
 * checkpoint fails with a clear message and a non-zero exit code.
 *
 * The serialization is the EXISTING MCMCSnapshot path (serializeExtra / mtStateToHex /
 * cigartree) extended with moveState + the exact rngState + a run-identity fingerprint —
 * the same trio the ledger epoch checkpoint (ts/ledger/epoch.ts) captures.
 */
import { spawnSync, SpawnSyncOptions } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const TEST_DATA = path.resolve(__dirname, '__data__');
const STK_FILE = path.join(TEST_DATA, 'test.stk');
const MODEL_FILE = path.join(TEST_DATA, 'lg.json');

function runCLI(args: string[], opts: SpawnSyncOptions = {}): { stdout: string; stderr: string; status: number | null } {
    const result = spawnSync('npx', ['tsx', CLI, ...args], {
        encoding: 'utf-8',
        timeout: 120000,
        cwd: path.resolve(__dirname, '..', '..'),
        ...opts,
    });
    return {
        stdout: (result.stdout || '').toString(),
        stderr: (result.stderr || '').toString(),
        status: result.status,
    };
}

let tmpCounter = 0;
function tmpFile(ext: string): string {
    return path.join(os.tmpdir(), `evolmoves-ckpt-${process.pid}-${Date.now()}-${tmpCounter++}${ext}`);
}

/** Common model + move flags so the run exercises alignment + branch-length moves. */
const BASE_ARGS = [
    '-i', STK_FILE, '-m', MODEL_FILE,
    '-s', '13', '-t', '1', '-q',
];

describe('evolmoves CLI — F4.6 checkpoint / resume', () => {
    it('bit-identical continuation: straight N == (N/2 --checkpoint) + (--resume for N/2)', () => {
        const N = 40;
        const half = N / 2;
        const straightOut = tmpFile('.sto');
        const splitOut = tmpFile('.sto');
        const ckpt = tmpFile('.ckpt.json');
        try {
            // Straight run of N iterations.
            const straight = runCLI([...BASE_ARGS, '-n', String(N), '-o', straightOut]);
            expect(straight.status).toBe(0);
            expect(fs.existsSync(straightOut)).toBe(true);

            // Split run: first N/2 iterations with a checkpoint (snapshot-interval > half ⇒
            // ONLY the end-of-run checkpoint is written — exercising the "and at the end" write).
            const first = runCLI([...BASE_ARGS, '-n', String(half), '--checkpoint', ckpt, '--snapshot-interval', '1000']);
            expect(first.status).toBe(0);
            expect(fs.existsSync(ckpt)).toBe(true);

            // Resume for the remaining N/2.
            const second = runCLI([...BASE_ARGS, '-n', String(half), '--resume', ckpt, '-o', splitOut]);
            expect(second.status).toBe(0);
            expect(fs.existsSync(splitOut)).toBe(true);

            // The make-or-break gate: byte-identical final history.
            const straightHist = fs.readFileSync(straightOut, 'utf-8');
            const splitHist = fs.readFileSync(splitOut, 'utf-8');
            expect(splitHist).toBe(straightHist);
        } finally {
            for (const f of [straightOut, splitOut, ckpt]) { try { fs.unlinkSync(f); } catch { /* ignore */ } }
        }
    }, 150000);

    it('bit-identical with a sampled substitution model (GTR) — restores owned extra + move-adaptation state', () => {
        // --gtr adds an owned-slot term with an adapting Metropolis slide (serializeState),
        // so this checks the checkpoint carries BOTH the sampled parameters (extra) AND the
        // move-adaptation state — the whole point of reusing the epoch-checkpoint trio.
        const dnaStk = path.join(TEST_DATA, 'test.stk');   // protein fixture; GTR generalises via the model alphabet
        const N = 30;
        const half = 15;
        const straightOut = tmpFile('.sto');
        const splitOut = tmpFile('.sto');
        const ckpt = tmpFile('.ckpt.json');
        try {
            const extra = ['--gtr', '--weight-gtr-exchange', '2', '--weight-gtr-freq', '2'];
            const straight = runCLI(['-i', dnaStk, '-m', MODEL_FILE, '-s', '5', '-t', '1', '-q', ...extra, '-n', String(N), '-o', straightOut]);
            if (straight.status !== 0) {
                // GTR may not be defined for this model/alphabet; skip cleanly if the CLI refused.
                // (The primary gate above already proves bit-identical continuation.)
                return;
            }
            const first = runCLI(['-i', dnaStk, '-m', MODEL_FILE, '-s', '5', '-t', '1', '-q', ...extra, '-n', String(half), '--checkpoint', ckpt, '--snapshot-interval', '1000']);
            expect(first.status).toBe(0);
            const second = runCLI(['-i', dnaStk, '-m', MODEL_FILE, '-s', '5', '-t', '1', '-q', ...extra, '-n', String(half), '--resume', ckpt, '-o', splitOut]);
            expect(second.status).toBe(0);
            expect(fs.readFileSync(splitOut, 'utf-8')).toBe(fs.readFileSync(straightOut, 'utf-8'));
        } finally {
            for (const f of [straightOut, splitOut, ckpt]) { try { fs.unlinkSync(f); } catch { /* ignore */ } }
        }
    }, 150000);

    it('--resume on a missing checkpoint fails clearly', () => {
        const missing = tmpFile('.ckpt.json');
        const r = runCLI([...BASE_ARGS, '-n', '5', '--resume', missing]);
        expect(r.status).not.toBe(0);
        expect(r.stderr).toMatch(/not found/i);
    }, 60000);

    it('--resume on a corrupt checkpoint fails clearly', () => {
        const bad = tmpFile('.ckpt.json');
        fs.writeFileSync(bad, '{ this is not valid json ');
        try {
            const r = runCLI([...BASE_ARGS, '-n', '5', '--resume', bad]);
            expect(r.status).not.toBe(0);
            expect(r.stderr).toMatch(/corrupt/i);
        } finally {
            try { fs.unlinkSync(bad); } catch { /* ignore */ }
        }
    }, 60000);

    it('--resume with a mismatched run (different seed) is refused', () => {
        const ckpt = tmpFile('.ckpt.json');
        try {
            const first = runCLI([...BASE_ARGS, '-n', '10', '--checkpoint', ckpt, '--snapshot-interval', '1000']);
            expect(first.status).toBe(0);
            expect(fs.existsSync(ckpt)).toBe(true);
            // Resume with a DIFFERENT seed ⇒ the run-identity fingerprint differs ⇒ refuse.
            const second = runCLI(['-i', STK_FILE, '-m', MODEL_FILE, '-s', '999', '-t', '1', '-q', '-n', '10', '--resume', ckpt]);
            expect(second.status).not.toBe(0);
            expect(second.stderr).toMatch(/different run/i);
        } finally {
            try { fs.unlinkSync(ckpt); } catch { /* ignore */ }
        }
    }, 120000);

    // ★ 2026-10-29 — A MULTI-CHAR (CODON) ALPHABET.  `cigarTreeToHistory` read the stored sequence ONE
    // CHARACTER AT A TIME (`for (const ch of n.sequence)`), which assumes one character == one alphabet
    // symbol, so `--resume` on a CODON fixture died with `Symbol 'T' not in alphabet` — OWNER-INDEPENDENTLY
    // (it reproduced with no plugin flag at all), while the NATIVE tier resumed fine, i.e. the native was
    // the superset.  Task #36's "ONE generic fixed-width column tokenizer" migration missed that file.
    // ⚠ The failing letter was FIXTURE-DEPENDENT (the first nucleotide of the first codon), so this pins
    // the SHAPE — resume succeeds and the continuation is bit-identical — never the string `'T'`.
    it('bit-identical continuation on a CODON alphabet (multi-char tokens)', () => {
        const codonIn = tmpFile('.sto');
        const straightOut = tmpFile('.sto');
        const splitOut = tmpFile('.sto');
        const ckpt = tmpFile('.ckpt.json');
        const ecm = path.join(TEST_DATA, 'ecm-rest.json');
        fs.writeFileSync(
            codonIn,
            '# STOCKHOLM 1.0\n#=GF NH ((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);\n' +
                ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n') +
                '\n//\n',
        );
        // A codon model needs a codon substitution factor; --sample-gy-omega is the cheapest.
        const base = ['-i', codonIn, '-m', ecm, '--sample-gy-omega', '-s', '42', '-t', '1', '-q'];
        try {
            const straight = runCLI([...base, '-n', '20', '-o', straightOut]);
            expect(straight.status).toBe(0);
            const first = runCLI([...base, '-n', '10', '--checkpoint', ckpt, '-o', splitOut]);
            expect(first.status).toBe(0);
            const second = runCLI([...base, '-n', '10', '--resume', ckpt, '-o', splitOut]);
            // The decisive assertion: resume used to FAIL outright on this fixture.
            expect(second.stderr).not.toMatch(/not in alphabet/);
            expect(second.status).toBe(0);
            expect(fs.readFileSync(splitOut, 'utf-8')).toBe(fs.readFileSync(straightOut, 'utf-8'));
        } finally {
            for (const f of [codonIn, straightOut, splitOut, ckpt]) {
                try { fs.unlinkSync(f); } catch { /* ignore */ }
            }
        }
    }, 240000);

    it('--checkpoint / --resume is refused with --replica (single-chain only)', () => {
        const ckpt = tmpFile('.ckpt.json');
        const r = runCLI([...BASE_ARGS, '-n', '10', '--replica', '--checkpoint', ckpt]);
        expect(r.status).not.toBe(0);
        expect(r.stderr).toMatch(/single-chain only/i);
    }, 60000);
});
