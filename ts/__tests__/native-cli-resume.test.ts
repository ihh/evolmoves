/**
 * §I3 checkpoint/resume (native→native, base TKF92).
 *
 * The native `evolmoves` binary's `--checkpoint`/`--resume` must make a straight run of N iterations
 * BYTE-IDENTICAL (final `-o` Stockholm) to running N/2 with `--checkpoint` then `--resume` for N/2 more
 * (numIterations = startIter + iterations) — the native→native analog of `cli-checkpoint-resume.test.ts`.
 * The resume restores the evolved History + the exact MT stream position (hex codec) + the absolute
 * iteration, so the resumed chain continues the IDENTICAL draw sequence.  This file = the I3a base-TKF92
 * skeleton; the sampled-param / Mode-2 resume families (--sample-indel / --gamma / --gtr / --sample-cat /
 * --time-tree / …) are each proven in their own `native-cli-resume-<family>.test.ts` (I3b).
 *
 * Also the clean-error contract: missing / corrupt / fingerprint-mismatch checkpoint ⇒ exit 1 with a clear
 * message; a genuinely-deferred family (--mixfrag) refused.  Skips cleanly if the native binary isn't built.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');

const CASES: { name: string; model: string; newick: string; rows: [string, string][]; n: number; seed: number }[] = [
  {
    name: 'DNA-4 jc69',
    model: 'jc69',
    newick: '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;',
    rows: [['A', 'ACGTACGT'], ['B', 'ACGTACGA'], ['C', 'AGGTACGT'], ['D', 'ACGTTCGT']],
    n: 60, seed: 7,
  },
  {
    name: 'protein-6 LG',
    model: 'lg',
    newick: '(((A:0.6,B:0.5)P:0.4,C:0.9)U:0.4,((D:0.5,E:0.6)Q:0.4,F:0.8)V:0.4)R;',
    rows: [['A', 'MKLV'], ['B', 'MKLV'], ['C', 'MRLV'], ['D', 'MKLI'], ['E', 'MKLV'], ['F', 'MKLV']],
    n: 50, seed: 13,
  },
];

(existsSync(BIN) ? describe : describe.skip)(`§I3 native checkpoint/resume (bin ${existsSync(BIN) ? 'ok' : 'MISSING'})`, () => {
  const mkdir = (tag: string) => mkdtempSync(join(tmpdir(), `evm-i3-${tag}-`));
  const writeSto = (dir: string, c: (typeof CASES)[number]) => {
    const p = join(dir, 'in.sto');
    writeFileSync(p, `# STOCKHOLM 1.0\n#=GF NH ${c.newick}\n${c.rows.map(([n, s]) => `${n} ${s}`).join('\n')}\n//\n`);
    return p;
  };

  for (const c of CASES) {
    test(`${c.name}: straight N=${c.n} == N/2 --checkpoint then --resume N/2 (byte-for-byte)`, () => {
      const dir = mkdir('rt');
      const stoIn = writeSto(dir, c);
      const half = Math.floor(c.n / 2);
      const straight = join(dir, 'straight.sto');
      const resumed = join(dir, 'resumed.sto');
      const ckpt = join(dir, 'ckpt.json');
      const base = ['mcmc', '--input', stoIn, '-m', c.model, '--seed', String(c.seed)];
      execFileSync(BIN, ['--reproducible', ...base, '-o', straight, '-n', String(c.n)]);
      execFileSync(BIN, ['--reproducible', ...base, '-o', join(dir, 'half.sto'), '-n', String(half), '--checkpoint', ckpt]);
      execFileSync(BIN, ['--reproducible', ...base, '-o', resumed, '-n', String(c.n - half), '--resume', ckpt]);
      expect(readFileSync(resumed, 'utf8')).toBe(readFileSync(straight, 'utf8'));
      expect(readFileSync(straight, 'utf8')).toContain('# STOCKHOLM 1.0');
    });
  }

  // Clean-error contract: each failure exits non-zero with a clear message.
  const expectExit1 = (args: string[], needle: RegExp): void => {
    let failed = false;
    let stderr = '';
    try {
      execFileSync(BIN, ['--reproducible', ...args], { stdio: ['ignore', 'ignore', 'pipe'] });
    } catch (e) {
      failed = true;
      stderr = String((e as { stderr?: Buffer }).stderr ?? '');
    }
    expect(failed).toBe(true);
    expect(stderr).toMatch(needle);
  };

  test('clean-error contract: missing / corrupt / fingerprint-mismatch / non-base', () => {
    const dir = mkdir('err');
    const c = CASES[0];
    const stoIn = writeSto(dir, c);
    const base = ['mcmc', '--input', stoIn, '-m', c.model, '--seed', String(c.seed)];
    // missing checkpoint file
    expectExit1([...base, '-o', join(dir, 'o1.sto'), '-n', '10', '--resume', join(dir, 'nope.json')], /resume.*read|No such file|read/i);
    // corrupt snapshot
    const corrupt = join(dir, 'corrupt.json');
    writeFileSync(corrupt, '{ not valid json');
    expectExit1([...base, '-o', join(dir, 'o2.sto'), '-n', '10', '--resume', corrupt], /corrupt snapshot/i);
    // fingerprint mismatch: checkpoint at seed 7, resume with seed 999
    const ckpt = join(dir, 'ck.json');
    execFileSync(BIN, ['--reproducible', ...base, '-o', join(dir, 'h.sto'), '-n', '10', '--checkpoint', ckpt]);
    expectExit1(['mcmc', '--input', stoIn, '-m', c.model, '--seed', '999', '-o', join(dir, 'o3.sto'), '-n', '10', '--resume', ckpt], /fingerprint mismatch/i);
    // A still-refused family is rejected.  ⚠ This cell must pick one of the GENUINELY-deferred
    // families, and the set keeps shrinking: --gamma/--gtr/--sample-cat/--time-tree were already
    // I3b-resumable, and the 2026-12-26 re-measurement of the model-coverage row ADDED --mixfrag
    // (the FIXED mixture is configuration rebuilt from argv, not sampled state), --trait-ctmc and
    // --electric-monk to that list.  ★ This pin going red was the DESIGNED signal and it is
    // RE-BASELINED STRICTLY STRONGER rather than loosened: it now names the one member that
    // survived, pins its OWN measured reason rather than the generic `deferred-by-name`, and
    // ADDITIONALLY requires the lifted sibling to RUN — so the cell records the lift instead of
    // quietly sliding off it.
    expectExit1([...base, '-o', join(dir, 'o4.sto'), '-n', '10', '--sample-mixfrag', '--checkpoint', join(dir, 'g.json')],
      /--checkpoint\/--resume is refused for --sample-mixfrag[\s\S]*no checkpoint RESIDENT/i);
    execFileSync(BIN, ['--reproducible', ...base, '-o', join(dir, 'o5.sto'), '-n', '10',
      '--mixfrag', '--checkpoint', join(dir, 'mf.json')]);
  });
});
