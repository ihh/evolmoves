/**
 * End-to-end: the trace-averaged OutputType→renderer plumbing writes per-`OutputType` reports FROM
 * THE TRACE.  Spawns the CLI (like cli.test.ts) and asserts the side-report TSVs exist with the
 * right shape:
 *   - `--sample-site-omega`      → `<out>.site-omega.tsv`     (site-quantity: per-site rows)
 *   - `--growth-coalescent-exp`  → `<out>.growth-ne-exp.tsv`  (trajectory: monotone-age (mean,lo,hi))
 * The reports are averaged over the post-burn-in thinned samples (result.sampledExtras), NOT the
 * final state.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ECM_MODEL_FILE = path.resolve(__dirname, '__data__', 'ecm-rest.json');

function runCLI(args: string[]): { stderr: string; status: number | null } {
    const errFile = path.join(os.tmpdir(), `evolmoves-tr-${Date.now()}-${Math.random().toString(36).slice(2)}.err`);
    const errFd = fs.openSync(errFile, 'w');
    try {
        const result = spawnSync('npx', ['tsx', CLI, ...args], {
            timeout: 120000, cwd: path.resolve(__dirname, '..', '..'), stdio: ['ignore', 'ignore', errFd],
        });
        return { stderr: fs.readFileSync(errFile, 'utf-8'), status: result.status };
    } finally {
        fs.closeSync(errFd);
        try { fs.unlinkSync(errFile); } catch { /* best-effort */ }
    }
}

function tmpDir(): string {
    const d = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-tr-'));
    return d;
}

describe('trace-averaged report rendering (end-to-end)', () => {
    it('--sample-site-omega writes a per-site site-quantity TSV from the trace', () => {
        const dir = tmpDir();
        const aln = path.join(dir, 'codon.stk');
        // 4 codon columns × 4 taxa (DNA triplets, tokenised to codons by the ecm model).
        fs.writeFileSync(aln, '# STOCKHOLM 1.0\nA TTTAAAGGGCCC\nB TTCAAAGGGCCA\nC TTGAATGGGCCT\nD TTTAAGGGGCCC\n//\n');
        const out = path.join(dir, 'out');
        const { stderr, status } = runCLI([
            'mcmc', '-i', aln, '-m', ECM_MODEL_FILE, '--sample-site-omega',
            '-n', '100', '--thinning', '10', '-o', out, '--seed', '42',
        ]);
        expect(status).toBe(0);
        const tsvPath = `${out}.site-omega.tsv`;
        expect(fs.existsSync(tsvPath)).toBe(true);
        expect(stderr).toMatch(/trace-averaged site-quantity report/);
        const lines = fs.readFileSync(tsvPath, 'utf-8').trimEnd().split('\n');
        expect(lines[0]).toBe('site\tomega_mean');
        expect(lines.length).toBeGreaterThan(1);                 // at least one per-site row
        // every data row is `site<TAB>value` with a finite non-negative ω mean
        for (const l of lines.slice(1)) {
            const [site, v] = l.split('\t');
            expect(Number.isInteger(Number(site))).toBe(true);
            expect(Number.isFinite(Number(v))).toBe(true);
            expect(Number(v)).toBeGreaterThanOrEqual(0);
        }
        fs.rmSync(dir, { recursive: true, force: true });
    }, 120000);

    it('--growth-coalescent-exp writes a monotone-time trajectory TSV from the trace', () => {
        const dir = tmpDir();
        const aln = path.join(dir, 'dna.stk');
        fs.writeFileSync(aln, '# STOCKHOLM 1.0\nA ACGTACGTACGT\nB ACGTACGAACGT\nC ACGTTCGTACGT\nD ACGAACGTACGT\n//\n');
        const out = path.join(dir, 'gc');
        const { stderr, status } = runCLI([
            'mcmc', '-i', aln, '--growth-coalescent-exp',
            '-n', '150', '--thinning', '10', '-o', out, '--seed', '7',
        ]);
        expect(status).toBe(0);
        const tsvPath = `${out}.growth-ne-exp.tsv`;
        expect(fs.existsSync(tsvPath)).toBe(true);
        expect(stderr).toMatch(/trace-averaged trajectory report/);
        const lines = fs.readFileSync(tsvPath, 'utf-8').trimEnd().split('\n');
        expect(lines[0]).toBe('age\tNe_mean\tNe_lo\tNe_hi');
        const rows = lines.slice(1).map((l) => l.split('\t').map(Number));
        expect(rows.length).toBeGreaterThan(1);
        // time strictly increasing; mean within the [lo,hi] band; all finite
        for (let i = 0; i < rows.length; i++) {
            const [t, mean, lo, hi] = rows[i];
            expect(Number.isFinite(mean)).toBe(true);
            expect(mean).toBeGreaterThanOrEqual(lo - 1e-9);
            expect(mean).toBeLessThanOrEqual(hi + 1e-9);
            if (i > 0) expect(t).toBeGreaterThan(rows[i - 1][0]);
        }
        fs.rmSync(dir, { recursive: true, force: true });
    }, 120000);

    it('--bdmm writes a per-type prevalence trajectory TSV (one series per type) from the trace', () => {
        const dir = tmpDir();
        const aln = path.join(dir, 'dna.stk');
        // 4 taxa with a Newick tree so we start in a valid topology; dated tips (serial).
        fs.writeFileSync(aln, [
            '# STOCKHOLM 1.0',
            '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
            'a ACGTACGTACGT',
            'b ACGTACGAACGT',
            'c ACGTTCGTACGT',
            'd ACGAACGTACGT',
            '//', '',
        ].join('\n'));
        const demeTsv = path.join(dir, 'deme.tsv');
        fs.writeFileSync(demeTsv, 'a\teurope\nb\teurope\nc\tasia\nd\tasia\n');
        const datesTsv = path.join(dir, 'dates.tsv');
        fs.writeFileSync(datesTsv, 'a\t2020.0\nb\t2019.5\nc\t2019.0\nd\t2018.5\n');
        const out = path.join(dir, 'bd');
        const { stderr, status } = runCLI([
            'mcmc', '-i', aln, '--bdmm', '--bdmm-deme-data', demeTsv, '--dates', datesTsv,
            '-n', '120', '--thinning', '10', '-o', out, '--seed', '13',
        ]);
        expect(status).toBe(0);
        const tsvPath = `${out}.bdmm-prevalence.tsv`;
        expect(fs.existsSync(tsvPath)).toBe(true);
        expect(stderr).toMatch(/trace-averaged trajectory report/);
        const lines = fs.readFileSync(tsvPath, 'utf-8').trimEnd().split('\n');
        // header: age + a mean/lo/hi triple per type (europe, asia — sorted observed order)
        expect(lines[0]).toBe('age\tasia_mean\tasia_lo\tasia_hi\teurope_mean\teurope_lo\teurope_hi');
        const rows = lines.slice(1).map((l) => l.split('\t').map(Number));
        expect(rows.length).toBeGreaterThan(1);
        for (let i = 0; i < rows.length; i++) {
            const [t, aMean, , , eMean] = rows[i];
            expect(Number.isFinite(t)).toBe(true);
            // per-type prevalence non-negative + finite
            expect(aMean).toBeGreaterThanOrEqual(0);
            expect(eMean).toBeGreaterThanOrEqual(0);
            if (i > 0) expect(t).toBeGreaterThan(rows[i - 1][0]);
        }
        fs.rmSync(dir, { recursive: true, force: true });
    }, 150000);
});
