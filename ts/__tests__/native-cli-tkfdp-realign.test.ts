/**
 * ★★★ **`--tkfdp-realign` — the TKF-DP cap-2 PINNED-PAIR REALIGN, PORTED 2026-12-29** (port-debt I-31).
 *
 * Specified by `\secref{tkfdp-column-changing}`'s "Pinned-pair realign" paragraph: realign only the span
 * between two coevolved columns that are MATCHES on the branch, so every interior column is a singleton and
 * the partition is invariant — `C' = C`, no unpair, no repair, no cap-2 decline.
 *
 * ⛔⛔ **THE SCOPE IS `alignBranch` ALONE, AND THAT IS MEASURED FROM THE REFERENCE, NOT CHOSEN.**
 * `ts/run-analysis.ts:286-287` reads `const keepAlignBranch = !!opts.tkfdpRealign;` and filters the disable
 * list with `!(keepAlignBranch && k === 'alignBranch')` — exactly one move comes off. So alignNode and
 * alignSubtree staying barred is FAITHFUL, not a narrowing, and the last cell asserts it.
 *
 * ⚠⚠ **THE FIXTURE CARRIES ANCESTRAL SEQUENCES, AND THAT IS LOAD-BEARING.** ✔ MEASURED: on a leaf-only
 * Stockholm the history has no ancestral rows, `BuildMSA` makes every residue its own single-node column,
 * and a PIN (present at BOTH ends of the realigned branch) is then impossible — the move proposed 184 times
 * and accepted 0, which is indistinguishable from a dead sampler. A fixture without ancestors cannot
 * express this move at all.
 *
 * ⚠ The model is a TINY 2-class DNA mixture (`dna-c2.json`, an 8-state blocky) rather than `lg-c10`
 * (200-state): TKF-DP costs ~15–60 s PER ITERATION on lg-c10 on both tiers, which is why this capability
 * had no affordable gate before.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const DATA = path.join(__dirname, '__data__');
const IN = path.join(DATA, 'dna-anc4.stk');
const C2 = path.join(DATA, 'dna-c2.json');
const ready = [NATIVE, IN, C2].every((f) => fs.existsSync(f));

(ready ? describe : describe.skip)('native --tkfdp-realign: the pinned-pair realign', () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tkr-')); });
  afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });
  jest.setTimeout(1_800_000);

  const run = (tag: string, extra: string[]) => {
    const stats = path.join(dir, `${tag}.stats`);
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '--input', IN, '-m', C2,
      '--sample-tkfdp', '--weight-tkfdp-reassign', '4', '--tkfdp-reassign-subsample', '1',
      '--seed', '3', '--iterations', '150', '-o', path.join(dir, `${tag}.sto`),
      '--move-stats', stats, ...extra], { encoding: 'utf8', timeout: 1_700_000, cwd: REPO });
    const rows: Record<string, { acc: number; prop: number }> = {};
    if (r.status === 0 && fs.existsSync(stats)) {
      for (const l of fs.readFileSync(stats, 'utf8').trim().split('\n').slice(1)) {
        const [n, a, p] = l.split('\t');
        rows[n] = { acc: Number(a), prop: Number(p) };
      }
    }
    return { r, rows };
  };

  test('with the flag: alignBranch PROPOSES and ACCEPTS — not a dead sampler', () => {
    const { r, rows } = run('on', ['--tkfdp-realign', '--weight-align', '3']);
    expect(r.stderr).not.toContain('panicked at');
    expect(r.status).toBe(0);
    // ⛔ BOTH halves. `proposed > 0` alone is satisfied by a move that returns -inf every time, which is
    //    exactly what this port did before the ancestral-sequence fixture and the two guide fixes.
    expect(rows.alignBranch?.prop ?? 0).toBeGreaterThan(0);
    expect(rows.alignBranch?.acc ?? 0).toBeGreaterThan(0);
  });

  test('without the flag: alignBranch is BARRED, so the opt-in is what enables it', () => {
    const { r, rows } = run('off', ['--weight-align', '3']);
    expect(r.status).toBe(0);
    expect(rows.alignBranch).toBeUndefined();
    expect(r.stderr).toContain('disables the realigning moves');
  });

  test('the flag keeps alignBranch ALONE live — alignNode/alignSubtree stay barred, as on the reference', () => {
    const { r, rows } = run('scope', ['--tkfdp-realign', '--weight-align', '3']);
    expect(r.status).toBe(0);
    expect(rows.alignSubtree).toBeUndefined();
    expect(rows.alignNode).toBeUndefined();
    expect(rows.alignBranch?.prop ?? 0).toBeGreaterThan(0);
  });

  test('the refusal is gone from the help text too, not just from the binary', () => {
    const h = spawnSync(NATIVE, ['mcmc', '--help'], { encoding: 'utf8', cwd: REPO });
    expect(h.status).toBe(0);
    // ⚠ `--help` is the tier a user reads INSTEAD of trying the flag; the register census pins this too,
    //    and it CAUGHT this exact string being stale when the refusal was lifted.
    const line = (h.stdout ?? '').split('--tkfdp-realign')[1]?.slice(0, 400) ?? '';
    expect(line).not.toContain('not ported');
    expect(line).not.toContain('refused');
  });
});
