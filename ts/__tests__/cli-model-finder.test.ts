/**
 * cli-model-finder.test.ts — end-to-end test of `evolmoves model-finder`.
 *
 * Spawns the CLI (like cli-beast-import.test.ts) against a tiny fixed DNA
 * alignment, asserting the subcommand:
 *   - prints a ranked table + a valid winner and exits 0,
 *   - honours --tsv (machine-readable ranked rows),
 *   - can emit the winner as a JSON model hint via --emit-model,
 *   - refuses cleanly on a missing file / too-few sequences.
 *
 * The menu is restricted (--models JC69,K80 --schemes base) so the sweep is a
 * couple of seconds; the substantive optimizer/IC coverage is in
 * model-finder.test.ts.
 */
import { spawnSync, SpawnSyncOptions } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runCLI(args: string[], opts: SpawnSyncOptions = {}): { stdout: string; stderr: string; status: number | null } {
    const outFile = path.join(os.tmpdir(), `evolmoves-mf-${Date.now()}-${Math.random().toString(36).slice(2)}.out`);
    const errFile = `${outFile}.err`;
    const outFd = fs.openSync(outFile, 'w');
    const errFd = fs.openSync(errFile, 'w');
    try {
        const result = spawnSync('npx', ['tsx', CLI, ...args], {
            timeout: 120000,
            cwd: path.resolve(__dirname, '..', '..'),
            ...opts,
            stdio: ['ignore', outFd, errFd],
        });
        return {
            stdout: fs.readFileSync(outFile, 'utf-8'),
            stderr: fs.readFileSync(errFile, 'utf-8'),
            status: result.status,
        };
    } finally {
        fs.closeSync(outFd); fs.closeSync(errFd);
        try { fs.unlinkSync(outFile); } catch { /* ignore */ }
        try { fs.unlinkSync(errFile); } catch { /* ignore */ }
    }
}

// A tiny transition-biased DNA alignment (equal lengths, a couple of gaps).
const FASTA = [
    '>seqA', 'ACGTACGTACGTTCGAACGTACGTACGTACGTACGTACGTTCGAACGTAC',
    '>seqB', 'ACGTACGTACGCTCGAACGCACGTACGTACGTACGTACGTTCAAACGTAC',
    '>seqC', 'ACGTATGTACGTTCGAACGTACGAACGTGCGTACGTACGTTCGAACGCAC',
    '>seqD', 'ACGTACGTGCGTTCAAACGTACGTACGTACGTAC-TACGTTCGAACGTAT',
    '>seqE', 'ACGTACGTACGTTCGAATGTACGTACGTACGTACGTACGTTCGAACGTAC',
    '',
].join('\n');

function writeFixture(): string {
    const p = path.join(os.tmpdir(), `evolmoves-mf-fixture-${Date.now()}-${Math.random().toString(36).slice(2)}.fasta`);
    fs.writeFileSync(p, FASTA);
    return p;
}

describe('evolmoves model-finder — end to end', () => {
    it('lists the model-finder subcommand in top-level --help', () => {
        const { stdout } = runCLI(['--help']);
        expect(stdout).toContain('model-finder');
    });

    it('prints a ranked table + a valid winner and exits 0', () => {
        const fx = writeFixture();
        try {
            const { stdout, status } = runCLI(['model-finder', '-i', fx, '--ic', 'aic', '--models', 'JC69,K80', '--schemes', 'base']);
            expect(status).toBe(0);
            expect(stdout).toContain('ranked by AIC');
            // Table header + both models present.
            expect(stdout).toMatch(/rank\tmodel\tk\tlnL\tAIC/);
            expect(stdout).toContain('JC69');
            expect(stdout).toContain('K80');
            // A named winner is reported.
            expect(stdout).toMatch(/Best model: (JC69|K80)\b/);
        } finally {
            fs.unlinkSync(fx);
        }
    }, 120000);

    it('honours --tsv and --emit-model', () => {
        const fx = writeFixture();
        const winner = path.join(os.tmpdir(), `evolmoves-mf-winner-${Date.now()}.json`);
        try {
            const { stdout, status } = runCLI(['model-finder', '-i', fx, '--models', 'JC69,K80', '--schemes', 'base', '--tsv', '--emit-model', winner, '-q']);
            expect(status).toBe(0);
            // TSV: header line then one row per candidate (2 models).
            const lines = stdout.trim().split('\n');
            expect(lines[0].split('\t')[0]).toBe('rank');
            expect(lines.length).toBe(3);   // header + JC69 + K80
            // Winner JSON written and well-formed.
            const hint = JSON.parse(fs.readFileSync(winner, 'utf-8'));
            expect(['JC69', 'K80']).toContain(hint.baseModel);
            expect(hint.seqType).toBe('nucleotide');
        } finally {
            fs.unlinkSync(fx);
            try { fs.unlinkSync(winner); } catch { /* ignore */ }
        }
    }, 120000);

    it('--partition prints a per-partition table + winners + a combined score', () => {
        const fx = writeFixture();
        try {
            const { stdout, status } = runCLI(['model-finder', '-i', fx, '--partition', 'codon', '--models', 'JC69,K80', '--schemes', 'base', '-q']);
            expect(status).toBe(0);
            expect(stdout).toContain('Per-partition ModelFinder sweep');
            // Codon ⇒ three partitions each with its own winner.
            expect(stdout).toMatch(/Partition 'pos1'/);
            expect(stdout).toMatch(/Partition 'pos2'/);
            expect(stdout).toMatch(/Partition 'pos3'/);
            expect(stdout).toMatch(/Best for 'pos1': (JC69|K80)\b/);
            expect(stdout).toContain('Combined model:');
            expect(stdout).toMatch(/Combined \w+ =/);
        } finally {
            fs.unlinkSync(fx);
        }
    }, 120000);

    it('--partition honours --tsv (partition column) and --emit-model (per-partition hints)', () => {
        const fx = writeFixture();
        const winner = path.join(os.tmpdir(), `evolmoves-mf-pwinner-${Date.now()}.json`);
        try {
            const { stdout, status } = runCLI(['model-finder', '-i', fx, '--partition', 'codon', '--models', 'JC69', '--schemes', 'base', '--tsv', '--emit-model', winner, '-q']);
            expect(status).toBe(0);
            const lines = stdout.trim().split('\n');
            expect(lines[0].split('\t')[0]).toBe('partition');   // TSV has a leading partition column
            // Per-partition winner JSON: array of hints + a combined block.
            const hint = JSON.parse(fs.readFileSync(winner, 'utf-8'));
            expect(Array.isArray(hint.partitions)).toBe(true);
            expect(hint.partitions.length).toBe(3);
            expect(hint.partitions[0].partition).toBe('pos1');
            expect(hint.partitions[0].baseModel).toBe('JC69');
            expect(typeof hint.combined.ic).toBe('number');
        } finally {
            fs.unlinkSync(fx);
            try { fs.unlinkSync(winner); } catch { /* ignore */ }
        }
    }, 120000);

    it('refuses cleanly on a missing alignment', () => {
        const { stderr, status } = runCLI(['model-finder', '-i', '/no/such/alignment.fasta']);
        expect(status).toBe(1);
        expect(stderr.toLowerCase()).toContain('not found');
    });

    it('refuses cleanly when there are too few sequences', () => {
        const p = path.join(os.tmpdir(), `evolmoves-mf-tiny-${Date.now()}.fasta`);
        fs.writeFileSync(p, '>only\nACGTACGT\n');
        try {
            const { stderr, status } = runCLI(['model-finder', '-i', p]);
            expect(status).toBe(1);
            expect(stderr.toLowerCase()).toContain('at least 3');
        } finally {
            fs.unlinkSync(p);
        }
    });
});
