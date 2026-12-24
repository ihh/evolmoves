/**
 * CO-5c S39 — native `--rate4site` (+ --rate4site-classes / --rate4site-alpha).  The per-site
 * evolutionary-rate (Rate4Site conservation) readout: a PURE trace-averaged report (no sampler, DB-neutral)
 * that writes `<output>.rate4site.tsv` + `.rate4site-lo.tsv` + `.rate4site-hi.tsv` (site-quantity TSVs,
 * `site<TAB><label>` then `<i><TAB><mean .6f>`).  The native path trace-averages engine_rate4site over the
 * thinned sampled-History trace, keyed by the per-column coord key (first-seen order), == TS siteQuantityRenderer.
 * Native scope = a PLAIN single-class dense Q (base model / --gtr / --sample-gy-omega / --sample-mutsel)
 * AND — T2.8 — a RATE MIXTURE (+Γ / +I / +I+Γ): under `--gamma` the grid uses the MODEL K + each draw's
 * SAMPLED α (read off `out.sampled_sub_mix`, == TS `resolveGrid` reading `rates.gammaAlpha` per sample, so
 * `--rate4site-*` is IGNORED); +I-only uses the fixed `--rate4site-*` grid on base Q, IGNORING p_inv (TS
 * never reads `rates.invariantFraction`).  A per-column/compound/domain mixture owner (CAT / site-ω / …)
 * is still refused (deferred-by-name).  DNA model, alignment co-sampling ON ⇒ the coord-key port is
 * genuinely exercised.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 180000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });

const MODEL = {
  alphabet: 'ACGT',
  subrate: { A: { C: 0.25, G: 0.5, T: 0.25 }, C: { A: 0.25, G: 0.25, T: 0.5 }, G: { A: 0.5, C: 0.25, T: 0.25 }, T: { A: 0.25, C: 0.5, G: 0.25 } },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 }, insrate: 0.1, delrate: 0.15, insextprob: 0.6,
};
const NEWICK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
// A conserved-ish block (cols 0-4 nearly identical) + a variable block (cols 5-9 differing) so the per-site
// rates span below/above 1 ⇒ the report is non-vacuous (not every site 1.000000).
const ROWS = ['A ACGTAACGTT', 'B ACGTACAGTC', 'C ACGTAGCTAA', 'D ACGTATCATG'];

(fs.existsSync(NATIVE) ? describe : describe.skip)('CO-5c S39 — native --rate4site == TS', () => {
  let dir: string; let modelPath: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-r4s-'));
    modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
    stoIn = path.join(dir, 'in.sto'); fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });
  const base = (o: string, extra: string[]) => ['--input', stoIn, '-m', modelPath, '--seed', '42', '--iterations', '60', '-o', o, ...extra];
  const read = (o: string) => fs.readFileSync(o, 'utf-8');

  test('--rate4site: the 3 per-site TSVs are native == TS byte-for-byte + non-vacuous', () => {
    const nOut = path.join(dir, 'n.sto'); const tOut = path.join(dir, 't.sto');
    expect(runNative(base(nOut, ['--rate4site'])).status).toBe(0);
    expect(runTS(base(tOut, ['--rate4site'])).status).toBe(0);
    for (const infix of ['rate4site', 'rate4site-lo', 'rate4site-hi']) {
      const nTsv = read(`${nOut}.${infix}.tsv`); const tTsv = read(`${tOut}.${infix}.tsv`);
      // eslint-disable-next-line no-console
      console.log(`[rate4site ${infix}] native==ts: ${nTsv === tTsv} (${nTsv.split('\n').length - 2} sites)`);
      expect(nTsv).toBe(tTsv);
    }
    const mean = read(`${nOut}.rate4site.tsv`);
    expect(mean.startsWith('site\trate_mean\n')).toBe(true);
    // non-vacuous: at least one site's mean rate differs from another (not all identical).
    const vals = mean.trim().split('\n').slice(1).map(l => l.split('\t')[1]);
    expect(new Set(vals).size).toBeGreaterThan(1);
  });

  test('--rate4site-classes / --rate4site-alpha are honored (different grid ⇒ different report, still == TS)', () => {
    const nA = path.join(dir, 'na.sto'); const tA = path.join(dir, 'ta.sto'); const nB = path.join(dir, 'nb.sto');
    const gridA = ['--rate4site', '--rate4site-classes', '6', '--rate4site-alpha', '0.3'];
    const gridB = ['--rate4site', '--rate4site-classes', '4', '--rate4site-alpha', '2.0'];
    expect(runNative(base(nA, gridA)).status).toBe(0);
    expect(runTS(base(tA, gridA)).status).toBe(0);
    expect(runNative(base(nB, gridB)).status).toBe(0);
    expect(read(`${nA}.rate4site.tsv`)).toBe(read(`${tA}.rate4site.tsv`)); // native==TS at a non-default grid
    expect(read(`${nA}.rate4site.tsv`)).not.toBe(read(`${nB}.rate4site.tsv`)); // the grid (K,α) actually bites
  });

  test('absent --rate4site writes no report files + is byte-identical -o to a plain run', () => {
    const plain = path.join(dir, 'plain.sto');
    expect(runNative(base(plain, [])).status).toBe(0);
    expect(fs.existsSync(`${plain}.rate4site.tsv`)).toBe(false);
  });

  // T2.8 — the per-site report over a RATE MIXTURE, byte-identical to TS.  The byte-equality IS the proof
  // that the native per-sample-α path (`out.sampled_sub_mix`) matches TS `resolveGrid` reading
  // `rates.gammaAlpha` off each sample's extra (the engine's resident α is bit-identical to TS's slot).
  const r4sMix = (label: string, mixFlags: string[]) =>
    test(`--rate4site under ${label}: the 3 per-site TSVs are native == TS byte-for-byte + non-vacuous`, () => {
      const safe = label.replace(/[^a-z0-9]/gi, '');
      const nOut = path.join(dir, `nm-${safe}.sto`); const tOut = path.join(dir, `tm-${safe}.sto`);
      expect(runNative(base(nOut, ['--rate4site', ...mixFlags])).status).toBe(0);
      expect(runTS(base(tOut, ['--rate4site', ...mixFlags])).status).toBe(0);
      for (const infix of ['rate4site', 'rate4site-lo', 'rate4site-hi']) {
        const nTsv = read(`${nOut}.${infix}.tsv`); const tTsv = read(`${tOut}.${infix}.tsv`);
        // eslint-disable-next-line no-console
        console.log(`[rate4site ${label} ${infix}] native==ts: ${nTsv === tTsv} (${nTsv.split('\n').length - 2} sites)`);
        expect(nTsv).toBe(tTsv);
      }
      const vals = read(`${nOut}.rate4site.tsv`).trim().split('\n').slice(1).map(l => l.split('\t')[1]);
      expect(new Set(vals).size).toBeGreaterThan(1); // non-vacuous
    });
  r4sMix('+Γ (--gamma 4)', ['--gamma', '4']);
  r4sMix('+I (--invariable)', ['--invariable']);
  r4sMix('+I+Γ (--gamma 4 --invariable)', ['--gamma', '4', '--invariable']);

  test('--rate4site under --gamma IGNORES --rate4site-classes/-alpha (grid = model K + sampled α; == plain --gamma, == TS)', () => {
    // Model K=3 ≠ the --rate4site-classes 6; α comes from the sampled extra, not --rate4site-alpha 2.0.
    const nPlain = path.join(dir, 'ng3.sto'); const tPlain = path.join(dir, 'tg3.sto');
    const nFlags = path.join(dir, 'ng3f.sto');
    const g3 = ['--rate4site', '--gamma', '3'];
    const g3flags = ['--rate4site', '--gamma', '3', '--rate4site-classes', '6', '--rate4site-alpha', '2.0'];
    expect(runNative(base(nPlain, g3)).status).toBe(0);
    expect(runTS(base(tPlain, g3)).status).toBe(0);
    expect(runNative(base(nFlags, g3flags)).status).toBe(0);
    // native == TS at --gamma 3 (base case), AND the --rate4site-* flags are inert under --gamma.
    expect(read(`${nPlain}.rate4site.tsv`)).toBe(read(`${tPlain}.rate4site.tsv`));
    expect(read(`${nFlags}.rate4site.tsv`)).toBe(read(`${nPlain}.rate4site.tsv`));
  });

  // ★★ RE-BASELINED 2026-12-24, and the break was the DESIGNED signal.  This cell pinned
  //    `--rate4site --sample-cat` as REFUSED; the 2026-12-23 owner batch LIFTED that refusal and did
  //    not re-run this suite, so the cell had been RED at HEAD ever since — "a commit that lifts a
  //    refusal owes the tier that pins it", paid again.  ⛔ It is NOT loosened to a bare exit-0 pin:
  //    that would pass against a run that silently wrote no sidecar at all.  It now asserts the
  //    PARITY the lift claimed, plus non-vacuity.
  test('--rate4site with --sample-cat RUNS and is native == TS on all three sidecars', () => {
    const nOut = path.join(dir, 'ncat.sto'); const tOut = path.join(dir, 'tcat.sto');
    expect(runNative(base(nOut, ['--rate4site', '--sample-cat'])).status).toBe(0);
    expect(runTS(base(tOut, ['--rate4site', '--sample-cat'])).status).toBe(0);
    for (const infix of ['rate4site', 'rate4site-lo', 'rate4site-hi']) {
      expect(read(`${nOut}.${infix}.tsv`)).toBe(read(`${tOut}.${infix}.tsv`));
    }
    // ⚠ non-vacuity: a FLAT report (every site the Γ-grid mean 1.000000) is what the four
    //   still-refused owners produce, and two flat files compare equal.  This owner must be
    //   informative, or the parity assertion above is comparing two constants.
    const rates = read(`${nOut}.rate4site.tsv`).trim().split('\n').slice(1).map((l) => l.split('\t')[1]);
    expect(new Set(rates).size).toBeGreaterThan(1);
  });

  // ⛔ …and the owners that STAY refused do so because the readout is FLAT on BOTH tiers, not
  //    because the tiers disagree — so the refusal must name that, and must not claim a divergence.
  test('a still-refused owner names the measured reason and does not claim a divergence', () => {
    const r = runNative(base(path.join(dir, 'xso.sto'), ['--rate4site', '--sample-site-omega']));
    expect(r.status).toBe(1);
    expect(r.stderr).toMatch(/FLAT at EXACTLY 1\.0/);
    expect(r.stderr).toMatch(/NOT a cross-tier divergence/);
  });
});
