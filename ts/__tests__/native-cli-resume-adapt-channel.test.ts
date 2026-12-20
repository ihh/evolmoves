/**
 * ★★ THE ADAPTATION CHANNEL — `Snapshot.adapt`, the sibling of `Snapshot.extra`.
 *
 * The slot channel (`extra`) carries every resident's SAMPLED state under the reference's own slot
 * names.  The reference carries ADAPTATION on a SEPARATE channel (`Operator.serializeState()`), and
 * so does the port: `EngineState::capture_adapt_state()` / `restore_adapt_state()`.  Three owners
 * (`--partition`, `--sample-cmixture`, `--sample-tkfdp`) refused `--checkpoint`/`--resume` OUTRIGHT
 * until this existed, each with the same recorded reason — *"a resume would silently restart it from
 * the initial value"*.
 *
 * ⛔⛔ **THE LOAD-BEARING CELL IS THE ONE THAT READS THE CHECKPOINT, NOT `-o`.**  ✔ MEASURED: with
 * the adapt payload stripped, the resumed chain's `-o` history stays BYTE-IDENTICAL while its SAMPLED
 * PARAMETERS diverge.  So a gate that compared only the output file would pass against the exact
 * defect this channel exists to fix — the `out.sto`-is-blind trap, which bit this estate twice before
 * and twice more while this increment was being measured.  The instruments are therefore ORDERED:
 * the checkpoint's `extra` (sampled parameters) is the discriminating one; `-o` is pinned as
 * SAME-under-the-defect so a future reader cannot "simplify" the gate into vacuity.
 *
 * ⚠ Non-vacuity is asserted, not assumed: the checkpoint must show `profile_n_adapt >= 1`, i.e. an
 * adaptation actually fired before the cut.  At `burnIn = 0` the runner fires exactly ONE adapt
 * finalise (iter 99), so a chain shorter than that would make every cell here pass with the channel
 * doing nothing.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const REPO = path.join(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const IN = path.join(__dirname, '__data__', 'test.stk');
const C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const LG = path.join(__dirname, '__data__', 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(C10) && fs.existsSync(LG);
const run = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const readJson = (f: string) => JSON.parse(fs.readFileSync(f, 'utf-8'));

(ready ? describe : describe.skip)(`the adaptation channel [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir!: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'adaptch-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

  const cmix = (extra: string[]) =>
    run(['-i', IN, '-m', C10, '--sample-cmixture', ...extra]);
  const p = (n: string) => path.join(dir, n);

  test('--sample-cmixture: straight == resume on the SAMPLED state, and an adapt actually fired', () => {
    expect(cmix(['-n', '800', '-o', p('s.sto'), '--checkpoint', p('s.json')]).status).toBe(0);
    expect(cmix(['-n', '400', '-o', p('a.sto'), '--checkpoint', p('cut.json')]).status).toBe(0);
    expect(cmix(['-n', '400', '-o', p('r.sto'), '--resume', p('cut.json'), '--checkpoint', p('r.json')]).status).toBe(0);

    // ⛔ NON-VACUITY: an adaptation must have fired before the cut, or the channel carries a template
    //    and every assertion below holds for a reason that has nothing to do with this increment.
    const cut = readJson(p('cut.json'));
    expect(cut.adapt?.cmixture?.profile_n_adapt).toBeGreaterThanOrEqual(1);
    // ⛔ ... and the legs must be real: the cut is a genuinely shorter chain.
    expect(fs.readFileSync(p('a.sto'), 'utf-8')).not.toBe(fs.readFileSync(p('s.sto'), 'utf-8'));

    // THE assertion: the resumed chain reproduces the straight chain's SAMPLED parameters.
    expect(JSON.stringify(readJson(p('r.json')).extra)).toBe(JSON.stringify(readJson(p('s.json')).extra));
    expect(JSON.stringify(readJson(p('r.json')).adapt)).toBe(JSON.stringify(readJson(p('s.json')).adapt));
    expect(fs.readFileSync(p('r.sto'), 'utf-8')).toBe(fs.readFileSync(p('s.sto'), 'utf-8'));
  });

  test('the adapt payload is LOAD-BEARING — and `-o` is blind to its absence', () => {
    // A checkpoint with NO `adapt` key IS a pre-channel snapshot, so this cell doubles as the
    // back-compat proof: an old file must still LOAD and resume (exit 0), just without the carry.
    const stripped = readJson(p('cut.json'));
    delete stripped.adapt;
    fs.writeFileSync(p('noadapt.json'), JSON.stringify(stripped));
    const res = cmix(['-n', '400', '-o', p('rno.sto'), '--resume', p('noadapt.json'), '--checkpoint', p('rno.json')]);
    expect(res.status).toBe(0); // back-compat: an older snapshot still resumes

    // ⛔ The discriminating instrument: WITHOUT the carry the sampled parameters DIVERGE …
    expect(JSON.stringify(readJson(p('rno.json')).extra)).not.toBe(JSON.stringify(readJson(p('s.json')).extra));
    // … while `-o` stays byte-identical.  PINNED deliberately: this is why the gate reads the
    // checkpoint, and a future "simplification" to compare only `-o` would be silently vacuous.
    expect(fs.readFileSync(p('rno.sto'), 'utf-8')).toBe(fs.readFileSync(p('s.sto'), 'utf-8'));
  });

  test.each([
    ['--sample-tkfdp', [C10]],
    ['--partition', [LG]],
  ])('%s: the checkpoint refusal is LIFTED and a resume is byte-identical', (flag, [model]) => {
    const base = ['-i', IN, '-m', model, flag, ...(flag === '--partition' ? ['codon'] : [])];
    // ⚠ Short chains deliberately: these two are here to prove the REFUSAL is gone and the generic
    //    channel round-trips for them.  The adaptation DRIFT is proven by the cmixture cells above,
    //    on the same generic mechanism — `--sample-tkfdp` is far too slow to run past iter 99 here.
    expect(run([...base, '-n', '6', '-o', p(`${flag}-s.sto`)]).status).toBe(0);
    expect(run([...base, '-n', '3', '-o', p(`${flag}-a.sto`), '--checkpoint', p(`${flag}.json`)]).status).toBe(0);
    expect(run([...base, '-n', '3', '-o', p(`${flag}-r.sto`), '--resume', p(`${flag}.json`)]).status).toBe(0);
    expect(fs.readFileSync(p(`${flag}-r.sto`), 'utf-8')).toBe(fs.readFileSync(p(`${flag}-s.sto`), 'utf-8'));
  });
});
