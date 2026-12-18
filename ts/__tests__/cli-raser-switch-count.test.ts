/**
 * End-to-end CLI wiring for the F2.13 expected-switch-COUNT `node-quantity` report:
 * `--sample-raser-persite` writes a per-branch expected-number-of-class-switches TSV from the
 * WHOLE post-burn-in trace (the full Nielsen-2002 stochastic-mapping count via Van Loan /
 * Minin-Suchard 2008), alongside the existing endpoint-indicator node-label report.
 *
 * The math (Van Loan integral vs the analytic telegraph formula + the ν=0 reduction) is pinned by
 * `raser-persite.test.ts`; this file is the PLUMBING gate: flag → `<output>.raser-switch-count.tsv`
 * with the `parent<TAB>child<TAB>expected_switch_count` shape, finite non-negative counts.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const REPO = path.resolve(__dirname, '..', '..');

/** A tiny 4-taxon DNA JC69 fixture (leaves + internal `*` rows + a Newick guide tree). */
const DNA_STK = `# STOCKHOLM 1.0
#=GF NH ((a:.15,b:.3)x:.2,(c:.4,d:.2)y:.1)z;
a         ACGTACGT
b         ACCTAGGT
x         ********
c         AGGTTCGA
d         ATGTACGA
y         ********
z         ********
//
`;
const DNA_MODEL = JSON.stringify({
    // ⛔ `delrate` is NOT 0.02.  The 2026-12-15 batch replaced the silent λ≥μ clamp with an
    // UNCONDITIONAL parser REFUSAL (at λ≥μ the TKF equilibrium length law is improper, so the file
    // specifies no target) and rewrote the nine SHIPPED model files to declare what the clamp used
    // to produce.  This INLINE fixture was missed, so the suite has been red since: the CLI exits 1
    // and the test reports it as `res.status` 1 vs 0, three asserts before anything about switch
    // counts.  0.022000000000000002 is the f64 `0.02 * 1.1`, the same rule the shipped files took.
    insrate: 0.02, delrate: 0.022000000000000002, insextprob: 0.4, delextprob: 0.4,
    alphabet: 'ACGT',
    rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
    subrate: {
        A: { C: 0.333, G: 0.333, T: 0.333 }, C: { A: 0.333, G: 0.333, T: 0.333 },
        G: { A: 0.333, C: 0.333, T: 0.333 }, T: { A: 0.333, C: 0.333, G: 0.333 },
    },
});

describe('evolmoves CLI — --sample-raser-persite expected-switch-count node-quantity report', () => {
    it('writes a per-branch expected-switch-count TSV from the trace', () => {
        const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evolmoves-raser-count-'));
        try {
            const stk = path.join(dir, 'dna.stk');
            const model = path.join(dir, 'dna.json');
            const out = path.join(dir, 'out');
            fs.writeFileSync(stk, DNA_STK);
            fs.writeFileSync(model, DNA_MODEL);

            const res = spawnSync('npx', ['tsx', CLI, 'mcmc',
                '-i', stk, '-m', model, '-n', '250', '-s', '3', '-t', '1',
                '--sample-raser-persite', '--raser-persite-grid', '2', '--raser-classes', '2',
                '-o', out, '-q',
            ], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
            expect(res.status).toBe(0);

            const tsvPath = `${out}.raser-switch-count.tsv`;
            expect(fs.existsSync(tsvPath)).toBe(true);
            const lines = fs.readFileSync(tsvPath, 'utf-8').trimEnd().split('\n');
            expect(lines[0]).toBe('parent\tchild\texpected_switch_count');
            expect(lines.length).toBeGreaterThan(1);                    // at least one branch row
            for (const line of lines.slice(1)) {
                const [parent, child, count] = line.split('\t');
                expect(parent.length).toBeGreaterThan(0);
                expect(child.length).toBeGreaterThan(0);
                const c = Number(count);
                expect(Number.isFinite(c)).toBe(true);
                expect(c).toBeGreaterThanOrEqual(0);                    // an expected COUNT ⇒ non-negative
            }
        } finally {
            fs.rmSync(dir, { recursive: true, force: true });
        }
    }, 130000);
});
