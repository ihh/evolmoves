/**
 * CO-5 S38 — native `mcmc --branch-site-omega-moving` flag wiring.
 *
 * The flag co-samples the alignment under branch-site-ω via alignBranch + alignNode (the born-only column
 * repair), matching TS `bsKeepAlign = {alignBranch, alignNode}` (run-analysis.ts:394); alignSubtree + topology
 * stay off.  The ENGINE correctness (the born-only repair) is bit-identical-gated to 0.00e+0 at
 * engine-logsub-parity §A2-BranchSite-Repair; this is the native FLAG-PLUMBING gate.
 *
 * ⚠ The standard native-vs-TS byte-identity LIVE-chain gate is NOT runnable here: the TS reference CLI hits
 * the pre-existing gapped-codon realign crash (AlignSubtreeRewindSplits/rewindIterDeg xOdds OOB,
 * [[codon-alignment-rewind-bug]]) once a realign creates a gap — which is exactly why engine-logsub §A2 INC-3
 * is a direct-value probe, not a live chain.  The native ENGINE does NOT crash (verified below), so this gate
 * is a native SELF-run: (i) moving runs cleanly + emits a finite Stockholm, (ii) non-vacuity — moving differs
 * from the fixed-alignment `--branch-site-omega` run (the flag reaches wire.moving + the move-gating carve-out),
 * (iii) the alignSubtree/topology guard holds (adding --weight-align / a topology weight still runs, zeroed).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const run = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
// Ungapped sense-codon MSA (4 taxa × 5 codons) — the engine-logsub GY94_CASES codon-4 fixture.
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5 S38 — native --branch-site-omega-moving flag wiring', () => {
  let dir: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-bsmoving-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) =>
    ['--input', stoIn, '-m', ECM, '--branch-site-omega', 'A,B', '--seed', '42', '--iterations', '60', '-o', o, ...extra];

  test('moving runs cleanly, differs from fixed-alignment (non-vacuous), topology/subtree stay off', () => {
    const movOut = path.join(dir, 'moving.sto'); const fixOut = path.join(dir, 'fixed.sto');
    const mov = run(base(movOut, ['--branch-site-omega-moving']));
    const fix = run(base(fixOut, []));
    expect(mov.status).toBe(0);                       // engine handles codon moving-realign (no TS crash)
    expect(fix.status).toBe(0);
    const movB = fs.readFileSync(movOut, 'utf-8'); const fixB = fs.readFileSync(fixOut, 'utf-8');
    expect(movB.length).toBeGreaterThan(0);
    expect(movB).toContain('# STOCKHOLM');
    // eslint-disable-next-line no-console
    console.log(`[s38-bsmoving] movBytes=${movB.length} fixBytes=${fixB.length} differ=${movB !== fixB}`);
    expect(movB).not.toBe(fixB);                      // non-vacuity: --branch-site-omega-moving reaches wire.moving
    // The fixed run disables the realigning moves (stderr note); the moving run keeps alignBranch/alignNode.
    expect(fix.stderr).toContain('disables the realigning moves');
    expect(mov.stderr).not.toContain('disables the realigning moves');
  });

  test('moving + --weight-align (alignSubtree) + a topology weight still runs — those stay zeroed (engine guard)', () => {
    const o = path.join(dir, 'guard.sto');
    const r = run(base(o, ['--branch-site-omega-moving', '--weight-align', '3', '--weight-spra', '3']));
    expect(r.status).toBe(0);                          // alignSubtree + topology zeroed under moving ⇒ no crash
    expect(fs.readFileSync(o, 'utf-8')).toContain('# STOCKHOLM');
  });
});
