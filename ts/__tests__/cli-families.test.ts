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

    it('mode-b (--shared-tree): families on ONE shared tree, per-locus rates + topology MTM', () => {
        // A second family carrying the SAME #=GF NH tree as test.stk (identical
        // topology + leaf labels ⇒ shared node-ids), different alignment.
        const SHARED = `# STOCKHOLM 1.0
#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;
a         qrstlvw
b         qrslvaw
c         qkstlqw
d         qksldaw
x         *******
y         *******
z         *******
//
`;
        const TEST_STK_SAME_TREE = `# STOCKHOLM 1.0
#=GF NH ((a:.1,b:.3)x:.2,(c:.4,d:.2)y:.1)z;
a         mlndlqa
b         mlnchaa
c         mthvlqe
d         mtcsfvk
x         *******
y         *******
z         *******
//
`;
        const fam2 = tmp('.stk'); const primary = tmp('.stk'); const outPrefix = tmp('.sto');
        const base = outPrefix.replace(/\.sto$/i, '');
        try {
            fs.writeFileSync(primary, TEST_STK_SAME_TREE);
            fs.writeFileSync(fam2, SHARED);
            const { stderr, status } = runCLI([
                '-i', primary, '-m', MODEL_FILE, '--families', fam2, '--shared-tree',
                '--shared-topology-moves', '2', '--shared-topology-mtm', '2', '--shared-topology-beta', '0.2',
                '-n', '6', '-s', '13', '-o', outPrefix,
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Mode-b shared tree: 2 families on ONE tree');
            expect(stderr).toMatch(/MTM K=2.*data-guided/);
            for (const f of [0, 1]) {
                const p = `${base}.fam${f}.sto`;
                expect(fs.existsSync(p)).toBe(true);
                expect(fs.readFileSync(p, 'utf-8')).toContain('# STOCKHOLM 1.0');
            }
            expect(stderr).toMatch(/rate multiplier r=/);
        } finally {
            for (const p of [fam2, primary, `${base}.fam0.sto`, `${base}.fam1.sto`]) if (fs.existsSync(p)) fs.unlinkSync(p);
        }
    });

    it('mode-b rejects families on DIFFERENT trees', () => {
        // test.stk groups (a,b)|(c,d); this family groups (a,c)|(b,d) — a different
        // topology ⇒ different BranchKey set ⇒ buildSharedTreeCollection throws.
        const DIFF_TOPO = `# STOCKHOLM 1.0
#=GF NH ((a:.2,c:.2)x:.2,(b:.2,d:.2)y:.2)z;
a         qrstlvw
c         qrslvaw
b         qkstlqw
d         qksldaw
x         *******
y         *******
z         *******
//
`;
        const fam2 = tmp('.stk');
        try {
            fs.writeFileSync(fam2, DIFF_TOPO);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2, '--shared-tree', '-n', '4',
            ]);
            expect(status).not.toBe(0);
            expect(stderr).toMatch(/shared tree|differs/i);
        } finally {
            if (fs.existsSync(fam2)) fs.unlinkSync(fam2);
        }
    });

    it('shares the MixFrag mixture across families (Seam 1 — factor-override plugin now supported)', () => {
        const fam2 = tmp('.stk');
        const outPrefix = tmp('.sto');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2,
                '-n', '4', '-s', '7', '--sample-mixfrag', '-o', outPrefix,
            ]);
            expect(status).toBe(0);
            expect(stderr).toContain('Multi-family: 2 families');
            // The shared override-plugin parameter is pooled + the coupled sweep ran.
            expect(stderr).toContain('MixFrag mixture pooled across families');
            expect(stderr).toMatch(/Shared \(global\) parameters:[^\n]*mixfrag\.mixture/);
            expect(stderr).toMatch(/Shared-parameter moves: \d+\/\d+ accepted/);
            const base = outPrefix.replace(/\.sto$/i, '');
            for (const f of [0, 1]) expect(fs.existsSync(`${base}.fam${f}.sto`)).toBe(true);
        } finally {
            for (const p of [fam2, `${outPrefix.replace(/\.sto$/i, '')}.fam0.sto`, `${outPrefix.replace(/\.sto$/i, '')}.fam1.sto`]) {
                if (fs.existsSync(p)) fs.unlinkSync(p);
            }
        }
    });

    it('still refuses --families --sample-cmixture (substitution sub-model, not yet pooled)', () => {
        const fam2 = tmp('.stk');
        // --sample-cmixture needs a profile-mixture model (lg-c10); the cmixture
        // refusal lives in runFamiliesMode, reached only with a valid mixture model.
        const c10 = path.join(TEST_DATA, 'lg-c10.json');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', c10, '--families', fam2, '-n', '4', '--sample-cmixture',
            ]);
            expect(status).not.toBe(0);
            expect(stderr).toMatch(/does not yet support --sample-cmixture/);
        } finally {
            if (fs.existsSync(fam2)) fs.unlinkSync(fam2);
        }
    });

    it('refuses --families --shared-tree with a factor-override plugin (Seam-1 is Mode-a only)', () => {
        const fam2 = tmp('.stk');
        try {
            fs.writeFileSync(fam2, FAMILY2);
            const { stderr, status } = runCLI([
                '-i', STK_FILE, '-m', MODEL_FILE, '--families', fam2, '--shared-tree', '-n', '4', '--sample-mixfrag',
            ]);
            expect(status).not.toBe(0);
            expect(stderr).toMatch(/shared-tree does not support POOLED .* factor-override plugins/);
        } finally {
            if (fs.existsSync(fam2)) fs.unlinkSync(fam2);
        }
    });
});
