/**
 * Issue #54 item 5: `evolmoves mcmc --fbd --fbd-removal-prob 0.5 --weight-fbd-sa 1` used to start the
 * run and then crash at the first move with the runner's dated-tree operator-compatibility error
 * ("operator 'fbd.sampledAncestorToggle' changes topology but does not preserve the Mode-2 time-tree
 * state").  The toggle is exact only on its library DB fixtures (clock rates fixed at 1, no clock
 * prior, single-column alignment); on a real dated-tree run it drops/creates a clock-rate dimension
 * without a proposal density and is not an alignment involution, so the honest outcome is a clear
 * upfront refusal (not declaring a `preserves` capability the move doesn't have).
 *
 * Pins: (1) the pure refusal predicate; (2) the CLI refuses upfront with exit 1 and a clear message
 * (and NOT the mid-run runner crash); (3) `--fbd-removal-prob 0.5` WITHOUT the toggle still runs.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { fbdSampledAncestorUnsupportedReason } from '../timetree/tree-prior-registry';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runCLI(args: string[]): { stderr: string; status: number | null } {
    const errFile = path.join(os.tmpdir(), `evolmoves-fbdsa-${Date.now()}-${Math.random().toString(36).slice(2)}.err`);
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

function datedFixture(): { dir: string; aln: string; dates: string } {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-fbdsa-'));
    const aln = path.join(dir, 'dna.stk');
    fs.writeFileSync(aln, [
        '# STOCKHOLM 1.0',
        '#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;',
        'a ACGTACGTACGT',
        'b ACGTACGAACGT',
        'c ACGTTCGTACGT',
        'd ACGAACGTACGT',
        '//', '',
    ].join('\n'));
    const dates = path.join(dir, 'dates.tsv');
    fs.writeFileSync(dates, 'a\t2020.0\nb\t2019.5\nc\t2019.0\nd\t2018.5\n');
    return { dir, aln, dates };
}

describe('FBD sampled-ancestor toggle from the CLI (issue #54 item 5)', () => {
    it('refusal predicate: only --fbd with --weight-fbd-sa > 0 is refused', () => {
        expect(fbdSampledAncestorUnsupportedReason({})).toBeUndefined();
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true })).toBeUndefined();
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true, weightFbdSa: '0' })).toBeUndefined();
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true, fbdRemovalProb: '0.5', weightFbdSa: '0' })).toBeUndefined();
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true, weightFbdSa: '1' })).toMatch(/--weight-fbd-sa .*not yet supported/);
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true, weightFbdSa: 0.25 })).toMatch(/not yet supported/);
        // Plain-language user text: no internal "Mode 2" jargon.
        expect(fbdSampledAncestorUnsupportedReason({ fbd: true, weightFbdSa: 1 })).not.toMatch(/Mode.?2/i);
    });

    it('CLI refuses --weight-fbd-sa > 0 upfront with exit 1 (not a mid-run operator crash)', () => {
        const { dir, aln, dates } = datedFixture();
        const { stderr, status } = runCLI([
            'mcmc', '-i', aln, '--fbd', '--fbd-removal-prob', '0.5', '--weight-fbd-sa', '1',
            '--dates', dates, '-n', '50', '--seed', '1', '-o', path.join(dir, 'out'),
        ]);
        expect(status).toBe(1);
        expect(stderr).toMatch(/--weight-fbd-sa .*not yet supported from the CLI/);
        expect(stderr).not.toMatch(/Term-operator mode-compatibility/);
        expect(stderr).not.toMatch(/Running \d+ MCMC iterations/);
        fs.rmSync(dir, { recursive: true, force: true });
    }, 120000);

    it('--fbd-removal-prob 0.5 without the toggle still runs', () => {
        const { dir, aln, dates } = datedFixture();
        const out = path.join(dir, 'out');
        const { stderr, status } = runCLI([
            'mcmc', '-i', aln, '--fbd', '--fbd-removal-prob', '0.5',
            '--dates', dates, '-n', '40', '--seed', '1', '-o', out,
        ]);
        expect(stderr).not.toMatch(/Error/);
        expect(status).toBe(0);
        fs.rmSync(dir, { recursive: true, force: true });
    }, 120000);
});
