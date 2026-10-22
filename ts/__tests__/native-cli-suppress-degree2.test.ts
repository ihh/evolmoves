/**
 * I4 capstone (A1): the native `evolmoves mcmc` ingest must collapse degree-2 nodes exactly as TS
 * `build-run.ts assembleInitialHistory` does (`suppressDegree2Nodes`, Mode-1 only) — else the initial
 * history differs (native keeps the rooted-binary degree-2 root; TS suppresses it to the unrooted
 * degree-3 topology) and the whole chain diverges.  This gate spawns BOTH the native binary and
 * `npx tsx ts/cli/evolmoves.ts mcmc` on the SAME rooted Stockholm+tree input (via `-m <dense model.json>`
 * so loadModel matches on both — avoiding the built-in-name / --alphabet divergence) and asserts the `-o`
 * Stockholm is BYTE-IDENTICAL.  Confirmed live BEFORE the fix: native `(…,D)*3;` (rooted) vs TS
 * `(B,(A,D),C)*2;` (unrooted).  Skips cleanly if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync(NATIVE, ['--reproducible', 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function runTS(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}

// A REVERSIBLE dense DNA model (uniform π + symmetric subrate ⇒ reversible, so the engine's §27c
// reversibility release-gate passes), with distinctive indel rates so loadModel is exercised on both tiers.
const MODEL = {
  alphabet: 'ACGT',
  subrate: {
    A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 },
    G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 },
  },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
  insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

const FIXTURES: Array<{ name: string; newick: string; note: string }> = [
  // (a) degree-2 ROOT (rooted-binary) — THE confirmed divergence; suppression merges the two root
  //     children into one edge (length sum), yielding the unrooted degree-3 topology.
  { name: 'degree-2 root (rooted-binary)', newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);', note: 'root degree 2 → suppressed' },
  // (d) NEGATIVE: already-unrooted (root degree 3) — no degree-2 node ⇒ suppression is a no-op, must
  //     stay byte-identical (the port must not mangle a tree with nothing to suppress).
  { name: 'already-unrooted (no-op)', newick: '(A:0.5,B:0.5,(C:0.5,D:0.5):0.5);', note: 'no degree-2 ⇒ no-op' },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`native mcmc ingest == TS CLI (suppressDegree2Nodes) [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  let modelPath: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-supd2-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
  });

  for (const fx of FIXTURES) {
    test(`${fx.name}: native mcmc -o == tsx mcmc -o (byte-for-byte), ${fx.note}`, () => {
      const stoIn = path.join(dir, `in-${fx.name.replace(/\W+/g, '_')}.sto`);
      fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${ROWS}\n//\n`);
      const nOut = path.join(dir, `n-${fx.name.replace(/\W+/g, '_')}.sto`);
      const tOut = path.join(dir, `t-${fx.name.replace(/\W+/g, '_')}.sto`);
      const common = (o: string) => ['--input', stoIn, '-m', modelPath, '--iterations', '20', '--seed', '42', '-o', o];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nBytes = fs.readFileSync(nOut, 'utf-8');
      const tBytes = fs.readFileSync(tOut, 'utf-8');
      // eslint-disable-next-line no-console
      console.log(`[supd2 ${fx.name}] native==ts: ${nBytes === tBytes} | native tree: ${(nBytes.match(/#=GF NH (.*)/) ?? [])[1]?.slice(0, 60)}`);
      expect(nBytes).toBe(tBytes);
      expect(nBytes).toContain('# STOCKHOLM 1.0');
    });
  }

  // LIVE-DEFAULT guard: a no-`-n` run must use the SAME default iteration count on both tiers (native `-n`
  // default was 100, TS mcmc default is 1000 — a divergence for an un-flagged `evolmoves mcmc`).  Degree-2
  // root fixture, default --iterations (omitted), default seed (both 42).
  test('default --iterations (no -n): native mcmc -o == tsx mcmc -o byte-for-byte (the TS default 1000)', () => {
    const stoIn = path.join(dir, 'in-defaultn.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);\n${ROWS}\n//\n`);
    const nOut = path.join(dir, 'n-defaultn.sto');
    const tOut = path.join(dir, 't-defaultn.sto');
    const common = (o: string) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '-o', o];
    const n = runNative(common(nOut));
    const t = runTS(common(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nBytes = fs.readFileSync(nOut, 'utf-8');
    const tBytes = fs.readFileSync(tOut, 'utf-8');
    expect(nBytes).toBe(tBytes);
  });
});
