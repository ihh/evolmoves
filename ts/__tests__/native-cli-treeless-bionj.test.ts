/**
 * B1: the native `mcmc` TREE-LESS input path must byte-match `tsx ts/cli/evolmoves.ts mcmc` — a Stockholm
 * with NO `#=GF NH` tree line + ALIGNED rows BioNJ-warm-starts a starting tree from the alignment-implied
 * distances (port of TS `historyFromTreelessInput` → `bionjHistoryFromAlignedMSA`, seeded with THIS run's
 * model q/π/λ/μ/r — the SAME warm-start the web app + `evolmoves init` use).  Through the full A1 default
 * config (suppressDegree2 + classWeights{topology:3} + reattach-attach likelihood 0.1).  Covers both an
 * explicit `-m <dense.json>` model AND the modelless `--alphabet dna` path, plus the unaligned → clean-error
 * contract (TS `{needs:'tree'}`).  Skips cleanly if the native binary is not built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });

// Reversible dense DNA model (§27c-safe) with distinctive indel rates — so the BioNJ distance step (which
// reads λ/μ/r + Q/π) is exercised with non-default rates.
const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
// ALIGNED rows (all 12 cols, with a gap column so encode_with_gaps/col-assignments are non-trivial), NO tree.
const ALIGNED_ROWS = ['A ACGTA-GTACGT', 'B ACGTA-GTTCGT', 'C AGGTACGTAC-T', 'D ACGTACCTAC-T', 'E AGGTA-GTACGT'].join('\n');
const TREELESS = `# STOCKHOLM 1.0\n${ALIGNED_ROWS}\n//\n`;
const NWK = '(((A:0.1,B:0.2):0.1,E:0.15):0.1,(C:0.3,D:0.4):0.2);'; // a GIVEN tree, for the non-vacuity contrast
const WITH_TREE = `# STOCKHOLM 1.0\n#=GF NH ${NWK}\n${ALIGNED_ROWS}\n//\n`;
// UNALIGNED rows (unequal lengths) ⇒ TS `{needs:'tree'}` — a starting tree cannot be built directly.
const UNALIGNED = `# STOCKHOLM 1.0\nA ACGTACGT\nB ACG\nC ACGTACGTACGT\n//\n`;

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`B1 native mcmc tree-less == TS CLI (BioNJ warm-start) [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let modelPath: string; let treeless: string; let withTree: string; let unaligned: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-b1-'));
    modelPath = path.join(dir, 'model.json');
    fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    treeless = path.join(dir, 'treeless.sto'); fs.writeFileSync(treeless, TREELESS);
    withTree = path.join(dir, 'withtree.sto'); fs.writeFileSync(withTree, WITH_TREE);
    unaligned = path.join(dir, 'unaligned.sto'); fs.writeFileSync(unaligned, UNALIGNED);
  });

  test('-m <dense.json> tree-less: native -o == tsx -o byte-for-byte (BioNJ start)', () => {
    const nOut = path.join(dir, 'n-model.sto');
    const tOut = path.join(dir, 't-model.sto');
    const common = (o: string) => ['--input', treeless, '-m', modelPath, '--iterations', '20', '--seed', '42', '-o', o];
    const n = runNative(common(nOut));
    const t = runTS(common(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nBytes = fs.readFileSync(nOut, 'utf-8');
    const tBytes = fs.readFileSync(tOut, 'utf-8');
    // eslint-disable-next-line no-console
    console.log(`[b1 -m] native==ts: ${nBytes === tBytes}`);
    expect(nBytes).toBe(tBytes);
    expect(nBytes).toContain('# STOCKHOLM 1.0');
    // NON-VACUITY: the BioNJ-built tree differs from the hand-given tree ⇒ the tree-less branch actually ran.
    const wtOut = path.join(dir, 'wt-model.sto');
    runNative(['--input', withTree, '-m', modelPath, '--iterations', '20', '--seed', '42', '-o', wtOut]);
    expect(fs.readFileSync(wtOut, 'utf-8')).not.toBe(nBytes);
  });

  test('--alphabet dna tree-less (modelless): native -o == tsx -o byte-for-byte', () => {
    const nOut = path.join(dir, 'n-alpha.sto');
    const tOut = path.join(dir, 't-alpha.sto');
    const common = (o: string) => ['--input', treeless, '--alphabet', 'dna', '--iterations', '20', '--seed', '7', '-o', o];
    const n = runNative(common(nOut));
    const t = runTS(common(tOut));
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    const nBytes = fs.readFileSync(nOut, 'utf-8');
    const tBytes = fs.readFileSync(tOut, 'utf-8');
    // eslint-disable-next-line no-console
    console.log(`[b1 --alphabet] native==ts: ${nBytes === tBytes}`);
    expect(nBytes).toBe(tBytes);
    expect(nBytes).toContain('# STOCKHOLM 1.0');
  });

  test('tree-less UNALIGNED input: clean error (exit 1), not a panic', () => {
    const r = runNative(['--input', unaligned, '-m', modelPath, '--iterations', '10', '--seed', '1', '-o', path.join(dir, 'x.sto')]);
    expect(r.status).not.toBe(0);
    // TS message is "not aligned … run `evolmoves init`"; native message contains "aligned" + "init".
    const err = (r.stderr ?? '').toLowerCase();
    expect(err).toContain('aligned');
    expect(err).toContain('init');
  });
});
