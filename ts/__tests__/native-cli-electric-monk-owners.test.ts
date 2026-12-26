/**
 * `--electric-monk` × a substitution OWNER — the composition row, MEASURED member by member.
 *
 * ⛔ THE FIXTURE IS THE WHOLE TEST.  `--electric-monk` IS gaps-as-missing, so on a GAPLESS
 * alignment it is a NO-OP and every cross-tier comparison is byte-identical for a reason that has
 * nothing to do with the composition.  ✔ MEASURED: the first sweep of this row ran on
 * `protein-clean4.stk` (four IDENTICAL ungapped sequences) and reported SEVEN "candidate
 * over-refusals"; on a gapped fixture the verdict INVERTS for two of them.  `gapped-protein4.stk`
 * therefore carries real gaps AND no `*` / IUPAC residue, so the monk's wildcard is the ONLY
 * extended observed index in play — which is what the guard under test is about.
 *
 * ⛔ A SINGLE ROW WAS COVERING TWO UNRELATED REFUSALS.  Its stated reason is the m·A /
 * profile-mixture obs-table width, but the four CODON owners never reach that guard at all: they
 * are refused earlier by a DIFFERENT one ("multi-char (codon) fixed alignments are a later
 * increment"), and `--mixdom` is refused earlier still by indel-factor ownership.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const D = join(__dirname, '__data__');
const FIX = join(D, 'gapped-protein4.stk');
const have = existsSync(BIN);
const d = have ? describe : describe.skip;

function run(cmd: 'native' | 'ts', args: string[]): { rc: number; err: string; out: string } {
  const dir = mkdtempSync(join(tmpdir(), 'em-'));
  const o = join(dir, 'out.sto');
  const argv = ['mcmc', '-i', FIX, '-n', '20', '-s', '42', '--electric-monk', ...args, '-o', o];
  try {
    if (cmd === 'native') execFileSync(BIN, ['mcmc', '--reproducible', ...argv.slice(1)], { stdio: 'pipe' });
    else execFileSync('npx', ['tsx', join(__dirname, '..', 'cli', 'evolmoves.ts'), ...argv], { stdio: 'pipe' });
    return { rc: 0, err: '', out: readFileSync(o, 'utf8') };
  } catch (e: any) {
    return { rc: e.status ?? 1, err: String(e.stderr ?? ''), out: existsSync(o) ? readFileSync(o, 'utf8') : '' };
  }
}

d('--electric-monk × owner', () => {
  // ⛔ THE PRECONDITION.  Without gaps the monk is inert and every cell below is vacuous.
  it('the fixture is GAPPED and carries no * / IUPAC residue', () => {
    const rows = readFileSync(FIX, 'utf8').split('\n').filter(l => l && !l.startsWith('#') && !l.startsWith('//'));
    const seqs = rows.map(r => r.split(/\s+/)[1]).filter(Boolean);
    expect(seqs.length).toBeGreaterThanOrEqual(4);
    expect(seqs.filter(s => s.includes('-')).length).toBeGreaterThanOrEqual(3);
    expect(seqs.join('')).not.toMatch(/[*BZJUOX]/);
  });

  it('--electric-monk ALONE is byte-identical cross-tier (the control)', () => {
    const n = run('native', []), t = run('ts', []);
    expect(n.rc).toBe(0); expect(t.rc).toBe(0);
    expect(n.out).toBe(t.out);
  });

  // ★ LIFTED: a PROFILE mixture IS served by the derived obs table (B3 `rederive_blocks`).
  it('--sample-cmixture composes and is byte-identical cross-tier', () => {
    const n = run('native', ['-m', join(D, 'lg-c10.json'), '--sample-cmixture']);
    const t = run('ts', ['-m', join(D, 'lg-c10.json'), '--sample-cmixture']);
    expect(n.rc).toBe(0); expect(t.rc).toBe(0);
    expect(n.out).toBe(t.out);
  });

  // ⛔ NON-VACUITY: byte-identity above means nothing if the flag does not move this chain.
  it('--electric-monk MOVES the cmixture chain (so the cell above is not vacuous)', () => {
    const withMonk = run('native', ['-m', join(D, 'lg-c10.json'), '--sample-cmixture']);
    const dir = mkdtempSync(join(tmpdir(), 'em-')); const o = join(dir, 'o.sto');
    execFileSync(BIN, ['mcmc', '--reproducible', '-i', FIX, '-m', join(D, 'lg-c10.json'),
      '-n', '20', '-s', '42', '--sample-cmixture', '-o', o], { stdio: 'pipe' });
    expect(withMonk.out).not.toBe(readFileSync(o, 'utf8'));
  });

  // ⛔ MIRRORED, not a port gap: BOTH tiers fail and the native fails better.
  for (const owner of ['--sample-raser', '--sample-raser-persite']) {
    it(`${owner} is refused by name, and the REFERENCE crashes on the same input`, () => {
      const n = run('native', ['-m', join(D, 'lg.json'), owner]);
      expect(n.rc).not.toBe(0);
      expect(n.err).toMatch(/m·A COMPOUND alphabet/);
      expect(n.err).not.toMatch(/panicked/);          // a NAMED refusal, never a panic
      const t = run('ts', ['-m', join(D, 'lg.json'), owner]);
      expect(t.rc).not.toBe(0);
      expect(t.err).toMatch(/NaN logAccept/);
    });
  }

  // ⛔ THE CONTROL that makes the crash attributable to the COMPOSITION rather than to the owner.
  it('--sample-raser runs clean WITHOUT --electric-monk on the same fixture', () => {
    const dir = mkdtempSync(join(tmpdir(), 'em-')); const o = join(dir, 'o.sto');
    execFileSync('npx', ['tsx', join(__dirname, '..', 'cli', 'evolmoves.ts'), 'mcmc', '-i', FIX,
      '-m', join(D, 'lg.json'), '-n', '20', '-s', '42', '--sample-raser', '-o', o], { stdio: 'pipe' });
    expect(readFileSync(o, 'utf8').length).toBeGreaterThan(0);
  });
});
