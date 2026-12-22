/**
 * ★ **`--replica` × `--checkpoint`/`--resume` is a MIRRORED refusal, not a capability gap** —
 * re-classed `port` → `mirrored-refusal` on 2026-12-21, on a measurement rather than a reading.
 *
 * ⛔ The refusal register carried it in the Port class — i.e. counted as a capability THE REFERENCE
 * HAS AND THE PORT LACKS — because the native message said *"C2b v1; deferred-by-name"*, which reads
 * as a native-only limitation.  ✔ MEASURED: the reference refuses the SAME pairing by name, so there
 * is no capability to lose and nothing is owed under D-C.
 *
 * ★ This cell PINS BOTH TIERS' refusals, which is the house rule for a mirrored one: if the reference
 * ever starts supporting it, this goes RED and the row is re-opened deliberately instead of the
 * narrowing sitting there unnoticed.  ⛔ Pinned on the MESSAGE, never the exit code — an exit code
 * cannot say WHICH guard fired, and this binary has several that could.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

(ready ? describe : describe.skip)('--replica x --checkpoint is refused by BOTH tiers', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'repck-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const argv = (ck: string, out: string) => ['-i', FIX, '-m', LG, '-n', '20', '-s', '3',
    '--replica', '--rungs', '3', '--checkpoint', ck, '-o', out];

  test('the native refuses, naming the single-chain restriction', () => {
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', ...argv(path.join(dir, 'n.json'), path.join(dir, 'n.sto'))],
      { encoding: 'utf8', timeout: 300_000 });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain('single-chain only');
    expect(r.stderr).toContain('--replica');
    // ⛔ And it must say the reference agrees — the whole point of the re-class is that the next
    //    reader does not open a port row for work that does not exist.
    expect(r.stderr).toContain('reference refuses the same pairing');
  }, 300_000);

  test('the REFERENCE refuses it too — so the native is not narrowing anything', () => {
    const r = spawnSync('npx', ['tsx', CLI, 'mcmc', ...argv(path.join(dir, 't.json'), path.join(dir, 't.sto'))],
      { encoding: 'utf8', timeout: 900_000, cwd: REPO });
    const all = `${r.stdout}${r.stderr}`;
    expect(all).toContain('single-chain only');
    expect(all).toContain('--replica');
    // NON-VACUITY: no checkpoint file may exist, on either tier — a refusal that still wrote one
    // would be the silent-drop class wearing a refusal's clothes.
    expect(fs.existsSync(path.join(dir, 't.json'))).toBe(false);
    expect(fs.existsSync(path.join(dir, 'n.json'))).toBe(false);
  }, 900_000);

  test('CONTROL: the same run WITHOUT --checkpoint succeeds on both tiers', () => {
    const base = ['-i', FIX, '-m', LG, '-n', '20', '-s', '3', '--replica', '--rungs', '3'];
    const n = spawnSync(NATIVE, ['mcmc', '--reproducible', ...base, '-o', path.join(dir, 'c-n.sto')],
      { encoding: 'utf8', timeout: 300_000 });
    expect(n.status).toBe(0);
    const t = spawnSync('npx', ['tsx', CLI, 'mcmc', ...base, '-o', path.join(dir, 'c-t.sto')],
      { encoding: 'utf8', timeout: 900_000, cwd: REPO });
    expect(t.status).toBe(0);
    // ...and agree, so the refusal above is about --checkpoint and not about --replica itself.
    expect(fs.readFileSync(path.join(dir, 'c-n.sto')).equals(fs.readFileSync(path.join(dir, 'c-t.sto')))).toBe(true);
  }, 900_000);
});
