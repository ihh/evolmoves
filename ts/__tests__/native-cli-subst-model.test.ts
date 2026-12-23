/**
 * W6.B `--subst-model <FIXED BUILT-IN MATRIX>` — the second half of that flag, PORTED 2026-12-22.
 * (Branch (a), the eight STRUCTURE FAMILIES, has been ported since the W6.B S-row batch and is gated by
 * `native-cli-front-door-flags`.)  Native → TS-CLI, both spawned.
 *
 * ⛔⛔ THE INSTRUMENT IS THE TRACE, NOT `-o`, AND THAT IS THE WHOLE REASON THIS SUITE EXISTS IN THIS SHAPE.
 *    ✔ MEASURED on the committed fixture at `-n 30 -s 3`: `lg`, `wag` and `dayhoff` write BYTE-IDENTICAL
 *    `-o` files while their traces — and their INITIAL likelihoods (−289.2981 / −290.1962 / −293.1048) —
 *    all differ.  A 30-iteration chain can leave the final alignment untouched under four different
 *    substitution matrices.  So an `-o`-only gate here would pass against a binary that ignored the flag
 *    for three names out of four, which is precisely the reading that nearly got the flag written off as
 *    a silent drop before the trace was compared.
 *
 * ⛔ THE REFUSAL THIS REPLACES CARRIED A FALSE REASON: it said k80/hky85/f81 "need an EMPIRICAL pi from
 *    the input composition".  ✔ MEASURED FALSE — `buildModellessParams` passes `observedFreqs: uniform`
 *    (build-run.ts:324-325), so those three are no harder than the empirical protein matrices.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });

// A protein fixture with enough divergence that the matrices genuinely separate, and a DNA one.
const PROT = ['# STOCKHOLM 1.0', '#=GF NH ((A:0.4,B:0.5)P:0.3,(C:0.45,D:0.55)Q:0.35)R;',
  'A MKWVTFISLLFLFSSAYSRGVFRRDAHKSEV', 'B MKWVTFISLLHLFSSAYSRGVYRRDAHKSEV',
  'C MKWVTLISLLFLFSSAYSRGVFRRDTHKSEV', 'D MKWVTFIELLFLFSSAWSRGVFRRDAHKSEV', '//'].join('\n');
const DNA = ['# STOCKHOLM 1.0', '#=GF NH ((A:0.3,B:0.4)P:0.25,(C:0.35,D:0.3)Q:0.3)R;',
  'A ACGTACGTACGTTAGCATCG', 'B ACGTACGTACGTTAGGATCG',
  'C ACTTACGTACGTTAGCATCG', 'D ACGTACGAACGTTAGCATCG', '//'].join('\n');

const have = fs.existsSync(NATIVE);
const d = have ? describe : describe.skip;

d('--subst-model <fixed built-in matrix>: native == TS', () => {
  let dir: string; let prot: string; let dna: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'substmodel-'));
    prot = path.join(dir, 'prot.stk'); fs.writeFileSync(prot, PROT);
    dna = path.join(dir, 'dna.stk'); fs.writeFileSync(dna, DNA);
  });

  const argv = (input: string, tag: string, extra: string[]) => [
    '--input', input, '--seed', '3', '--iterations', '30', '--thinning', '1',
    '--trace', path.join(dir, `${tag}.tsv`), '-o', path.join(dir, `${tag}.sto`), ...extra];

  /** Run both tiers at the same argv and return the two traces (plus the `-o` bytes). */
  const both = (input: string, tag: string, extra: string[]) => {
    const n = runNative(argv(input, `n-${tag}`, extra));
    const t = runTS(argv(input, `t-${tag}`, extra));
    return {
      n, t,
      nTrace: n.status === 0 ? fs.readFileSync(path.join(dir, `n-${tag}.tsv`), 'utf-8') : '',
      tTrace: t.status === 0 ? fs.readFileSync(path.join(dir, `t-${tag}.tsv`), 'utf-8') : '',
      nOut: n.status === 0 ? fs.readFileSync(path.join(dir, `n-${tag}.sto`), 'utf-8') : '',
    };
  };

  test('the four empirical protein matrices are byte-identical cross-tier, and the name BITES', () => {
    const base = both(prot, 'base', []);
    expect(base.n.status).toBe(0);
    expect(base.nTrace).toBe(base.tTrace);

    let moved = 0; let sameOut = 0;
    for (const m of ['lg', 'wag', 'jtt', 'dayhoff']) {
      const r = both(prot, m, ['--subst-model', m]);
      expect(r.n.status).toBe(0);
      expect(r.t.status).toBe(0);
      expect(r.nTrace).toBe(r.tTrace);
      if (r.nTrace !== base.nTrace) moved += 1;
      if (r.nOut === base.nOut) sameOut += 1;
    }
    // ⛔ Without this a binary that ignored `--subst-model` entirely would pass every line above.
    //    (`lg` IS the protein auto-pick, so at most three of the four can move.)
    expect(moved).toBeGreaterThanOrEqual(3);
    // ⚠ The `-o` blindness, PINNED rather than described: if this ever drops to 0 the note at the top of
    //    the file has stopped being true and the suite may be simplified — but not before.
    expect(sameOut).toBeGreaterThan(0);
  });

  test('the nucleotide + Poisson names are byte-identical cross-tier on DNA', () => {
    for (const m of ['hky85', 'k80', 'jc69', 'f81']) {
      const r = both(dna, `d-${m}`, ['--alphabet', 'dna', '--subst-model', m]);
      expect(r.n.status).toBe(0);
      expect(r.t.status).toBe(0);
      expect(r.nTrace).toBe(r.tTrace);
    }
  });

  test('the reference’s aliases resolve identically (lg08→lg, jc→jc69)', () => {
    const lg = both(prot, 'alias-lg', ['--subst-model', 'lg']);
    const lg08 = both(prot, 'alias-lg08', ['--subst-model', 'lg08']);
    expect(lg08.n.status).toBe(0);
    expect(lg08.nTrace).toBe(lg.nTrace);
    expect(lg08.nTrace).toBe(lg08.tTrace);

    const jc69 = both(dna, 'alias-jc69', ['--alphabet', 'dna', '--subst-model', 'jc69']);
    const jc = both(dna, 'alias-jc', ['--alphabet', 'dna', '--subst-model', 'jc']);
    expect(jc.n.status).toBe(0);
    expect(jc.nTrace).toBe(jc69.nTrace);
    expect(jc.nTrace).toBe(jc.tTrace);
  });

  test('a nucleotide model on a protein alphabet is refused on BOTH tiers, same wording', () => {
    const r = both(prot, 'mismatch-nuc', ['--subst-model', 'hky85']);
    expect(r.n.status).not.toBe(0);
    expect(r.t.status).not.toBe(0);
    // ⛔ The native had RUN this before the port added the guard (ts=1 rs=0) — caught by the cross-tier
    //    sweep, not by reading.  The wording is the reference's own, so one needle pins both tiers.
    const needle = 'expected a 4-symbol nucleotide alphabet';
    expect(r.n.stderr ?? '').toContain(needle);
    expect(r.t.stderr ?? '').toContain(needle);
  });

  test('a protein matrix on a DNA alphabet: a NAMED native refusal, not a panic (declared gap)', () => {
    const r = both(dna, 'mismatch-prot', ['--alphabet', 'dna', '--subst-model', 'lg']);
    // ✔ MEASURED: the reference RUNS it (it scores the 4 tokens positionally against the 20-state
    //   matrix), the native cannot — it derives its observation table from the ALPHABET (B3), so the
    //   pair is unrepresentable.  Before the guard this PANICKED at the obs-table coherence assert.
    expect(r.t.status).toBe(0);
    expect(r.n.status).toBe(1);
    expect(r.n.stderr ?? '').toContain('20-state matrix');
    expect(r.n.stderr ?? '').not.toContain('panicked');
  });

  test('a typo is refused with the reference’s own vocabulary', () => {
    const r = runNative(argv(prot, 'typo', ['--subst-model', 'nosuch']));
    expect(r.status).toBe(1);
    expect(r.stderr ?? '').toContain('is not a known model');
    // ⚠ The message used to end "those are refused for now; see the next message" — the next message
    //   no longer exists, so a reader would be sent to nothing.
    expect(r.stderr ?? '').not.toContain('see the next message');
  });
});
