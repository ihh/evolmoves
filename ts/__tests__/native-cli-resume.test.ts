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
    // families, and the set keeps shrinking — which this comment already warned about, and which
    // has now happened TWICE.  --gamma/--gtr/--sample-cat/--time-tree were already I3b-resumable;
    // the 2026-12-26 model-coverage re-measurement ADDED --mixfrag (the FIXED mixture is
    // configuration rebuilt from argv, not sampled state), --trait-ctmc and --electric-monk; and
    // LATER THE SAME DAY `--sample-mixfrag` — which this cell had just been re-pointed AT — was
    // itself lifted by giving MixFrag a checkpoint resident.
    // ★ Red again, designed again, and RE-BASELINED STRICTLY STRONGER again rather than loosened:
    //   it now names `--summed-out-msa`, the one surviving member reachable from THIS suite's base
    //   config (the three others are structured DATED tree priors needing --dates + a deme map),
    //   pins its OWN measured reason rather than the generic `deferred-by-name`, and ADDITIONALLY
    //   requires BOTH lifted mixfrag forms to RUN — so the cell records the lift instead of
    //   quietly sliding off it.
    expectExit1([...base, '-o', join(dir, 'o4.sto'), '-n', '10', '--summed-out-msa', '--checkpoint', join(dir, 'g.json')],
      /--checkpoint\/--resume is refused for --summed-out-msa[\s\S]*not captured in the checkpoint snapshot/i);
    execFileSync(BIN, ['--reproducible', ...base, '-o', join(dir, 'o5.sto'), '-n', '10',
      '--mixfrag', '--checkpoint', join(dir, 'mf.json')]);
    // ★ THE LIFT, pinned: the SAMPLED mixture now round-trips too.  A bare exit-0 check would pass
    //   against a binary that accepted `--checkpoint` and wrote a snapshot carrying nothing for
    //   MixFrag — which is exactly what it did until the resident landed — so the snapshot's own
    //   `extra` must carry `mixfrag.mixture`.
    execFileSync(BIN, ['--reproducible', ...base, '-o', join(dir, 'o6.sto'), '-n', '10',
      '--sample-mixfrag', '--checkpoint', join(dir, 'smf.json')]);
    // ⚠ The KEY array form, not `toHaveProperty('mixfrag.mixture')` — jest reads a dotted string as a
    //   PATH, so the dotted form looks for `extra.mixfrag.mixture` and fails on a present slot.
    const smfExtra = JSON.parse(readFileSync(join(dir, 'smf.json'), 'utf-8')).extra as
      Record<string, { kind: string; value: number[] }>;
    expect(Object.keys(smfExtra)).toContain('mixfrag.mixture');
    expect(smfExtra['mixfrag.mixture'].kind).toBe('RealArray');
    // [r_1..r_F, w_1..w_F] — even, non-empty, and the weights must sum to 1 (a simplex-preserving slide).
    const v = smfExtra['mixfrag.mixture'].value;
    expect(v.length % 2).toBe(0);
    expect(v.length).toBeGreaterThan(0);
    const w = v.slice(v.length / 2);
    expect(Math.abs(w.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-9);
  });
});
