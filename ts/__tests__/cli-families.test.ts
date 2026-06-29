/**
 * F2.8 Inc 5b — multi-family (`--families`) CLI shell.
 *
 * Spawns the CLI with the primary `-i` input PLUS one `--families` Stockholm
 * file and checks the WIRING (the cross-family engine itself is gated at the API
 * level by gtr-pooled / multifamily-* tests):
 *   - per-family output files <prefix>.fam0.sto / <prefix>.fam1.sto are written;
 *   - with --gtr the shared frequencies are reported + the shared-parameter
 *     moves are proposed (the coupled path);
 *   - without sampling terms the families share the FIXED -m params (uncoupled);
 *   - incompatible combos (--replica) are refused loudly, not silently mis-run.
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
        encoding: 'utf-8', timeout: 120000, cwd: path.resolve(__dirname, '..', '..'), ...opts,
    });
    return { stdout: (result.stdout || '').toString(), stderr: (result.stderr || '').toString(), status: result.status };
}

const tmp = (ext: string): string =>
    path.join(os.tmpdir(), `evolmoves-fam-${process.pid}-${Math.random().toString(36).slice(2)}${ext}`);

// A second protein family (same LG alphabet, its own tree), distinct from test.stk.
const FAMILY2 = `# STOCKHOLM 1.0
#=GF NH ((a:.2,b:.2)x:.2,(c:.2,d:.2)y:.2)z;
a         qrstlv--w
b         qrs-lvaaw
c         qkstl---w
d         qks-ldaaw
x         *********
y         *********
z         *********
//
`;

describe('evolmoves CLI — multi-family (--families)', () => {
    it('writes per-family output and shares GTR frequencies across families (coupled)', () => {
        const fam2 = tmp('.stk');
        const outPrefix = tmp('.sto');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2,
                '-n', '4', '-s', '7', '--gtr', '-o', outPrefix,
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Multi-family: 2 families');
            // shared GTR frequencies are reported + the coupled global sweep ran.
            expect(stderr).toContain('Shared (global) parameters');
            expect(stderr).toContain('gtr.frequencies');
            expect(stderr).toMatch(/Shared-parameter moves: \d+\/\d+ accepted/);
            // two per-family outputs, each valid Stockholm.
            const base = outPrefix.replace(/\.sto$/i, '');
            for (const f of [0, 1]) {
                const p = `${base}.fam${f}.sto`;
                expect(fs.existsSync(p)).toBe(true);
                const c = fs.readFileSync(p, 'utf-8');
                expect(c).toContain('# STOCKHOLM 1.0');
                expect(c).toContain('#=GF NH');
            }
        } finally {
            for (const p of [fam2, `${outPrefix.replace(/\.sto$/i, '')}.fam0.sto`, `${outPrefix.replace(/\.sto$/i, '')}.fam1.sto`]) {
                if (fs.existsSync(p)) fs.unlinkSync(p);
            }
        }
    });

    it('with no sampling terms the families share the FIXED -m params (uncoupled), still 2 outputs', () => {
        const fam2 = tmp('.stk');
        const outPrefix = tmp('.sto');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2,
                '-n', '4', '-s', '7', '-o', outPrefix,
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Multi-family: 2 families');
            expect(stderr).toContain('share the FIXED -m parameters');
            const base = outPrefix.replace(/\.sto$/i, '');
            for (const f of [0, 1]) expect(fs.existsSync(`${base}.fam${f}.sto`)).toBe(true);
        } finally {
            for (const p of [fam2, `${outPrefix.replace(/\.sto$/i, '')}.fam0.sto`, `${outPrefix.replace(/\.sto$/i, '')}.fam1.sto`]) {
                if (fs.existsSync(p)) fs.unlinkSync(p);
            }
        }
    });

    it('refuses --families with --replica (single-chain only)', () => {
        const fam2 = tmp('.stk');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2, '-n', '4', '--replica',
            ]);
            expect(status).not.toBe(0);
            expect(stderr).toMatch(/--families is single-chain only/);
        } finally {
            if (fs.existsSync(fam2)) fs.unlinkSync(fam2);
        }
    });

    it('refuses --families with a factor-override plugin (Seam 1 territory)', () => {
        const fam2 = tmp('.stk');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2, '-n', '4', '--mixfrag',
            ]);
            expect(status).not.toBe(0);
            expect(stderr).toMatch(/does not yet support the factor-override plugin/);
        } finally {
            if (fs.existsSync(fam2)) fs.unlinkSync(fam2);
        }
    });
});
