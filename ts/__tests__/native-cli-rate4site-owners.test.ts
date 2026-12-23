/**
 * `--rate4site` × a substitution OWNER — the refusal narrowed 12 owners → 6 on 2026-12-23.
 *
 * ⛔ THE OLD REFUSAL'S STATED REASON WAS HALF WRONG, and that is what kept six working
 * compositions refused.  It said the reference "reads a blocky-params representative Q + a
 * COLUMN-KEYED LATENT off the sampled extra".  ✔ The representative-Q half is right
 * (`buildRate4SiteConfig` calls `base.sub.getRepresentativeDense()`); there is NO column-keyed
 * latent — `rate4site.ts resolveGrid` reads ONLY `rates.gammaAlpha` / `rates.gammaK`.  For an owner
 * that installs a factor OVERRIDE (leaving `params.sub` the base model) the readout is therefore the
 * base-Q computation the native already performs.
 *
 * ★ Rate4Site is a trace-averaged READOUT and is chain-INERT, so these cells assert the three
 * SIDECARS (`<out>.rate4site{,-lo,-hi}.tsv`) — the chain's own `-o` would agree whether or not the
 * report were computed at all, which is exactly how an over-broad refusal survives unnoticed.
 */
import { spawnSync } from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
/** ⚠ protein-clean4, NOT test.stk: the latter carries `*` internal-node placeholders, which trip
 *  the EXTENDED-residue guard first and make the probe measure an unrelated refusal. */
const FIX = path.join(__dirname, '__data__', 'protein-clean4.stk');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

const sha = (f: string) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);
const SIDECARS = ['rate4site', 'rate4site-lo', 'rate4site-hi'] as const;

/** The six MEASURED to agree on all three sidecars (seeds 7 and 42, 12 of 12 cuts). */
const SUPPORTED: [string, string[]][] = [
  ['--sample-cat', ['--sample-cat']],
  ['--sample-raser', ['--sample-raser']],
  ['--sample-raser-persite', ['--sample-raser-persite']],
  ['--partition', ['--partition', 'codon']],
  ['--mixdom', ['--mixdom']],
  ['--sample-mixdom', ['--sample-mixdom']],
];

d('--rate4site under a substitution owner', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-r4s-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  const run = (native: boolean, tag: string, extra: string[], model = LG) => {
    const out = path.join(dir, `${native ? 'rs' : 'ts'}_${tag}.sto`);
    const argv = ['mcmc', '-i', FIX, '-m', model, '-n', '60', '-s', '7', '-o', out, '--rate4site', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 300000, cwd: REPO })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 420000, cwd: REPO });
    return { r, out };
  };

  it.each(SUPPORTED)('native == TS on all three sidecars with %s', (label, owner) => {
    const tag = label.replace(/[^0-9a-z]/gi, '_');
    const ts = run(false, tag, owner);
    const rs = run(true, tag, owner);
    expect(ts.r.status).toBe(0);
    expect(rs.r.status).toBe(0);
    for (const sfx of SIDECARS) {
      const a = `${ts.out}.${sfx}.tsv`, b = `${rs.out}.${sfx}.tsv`;
      expect(fs.existsSync(a)).toBe(true);
      expect(fs.existsSync(b)).toBe(true);
      expect(sha(b)).toBe(sha(a));
      // ⚠ NON-VACUITY: a report of all-NaN, or an empty one, would compare equal if both tiers
      //   produced it.  The native emitting NaN is not hypothetical — it is why
      //   `--sample-mutsel-sites` stays refused.
      const body = fs.readFileSync(b, 'utf-8');
      expect(body).not.toMatch(/NaN/);
      expect(body.trim().split('\n').length).toBeGreaterThan(2);
    }
  }, 900000);

  it('the readout is NOT uniformly flat — a constant 1.0 report would compare equal and say nothing', () => {
    const ts = run(false, 'flat', ['--sample-cat']);
    expect(ts.r.status).toBe(0);
    const rates = fs.readFileSync(`${ts.out}.rate4site.tsv`, 'utf-8').trim().split('\n').slice(1)
      .map((l) => Number(l.split('\t')[1])).filter((v) => Number.isFinite(v));
    expect(rates.length).toBeGreaterThan(5);
    // ★ The FLAT-1.0 signature is exactly what `--sample-cmixture` produces natively (its model spec
    //   carries a placeholder ZERO Q ⇒ exp(0·t)=I ⇒ every Γ class scores a column alike), so this
    //   cell is what stops these parity cells passing against a readout that carries no information.
    expect(new Set(rates.map((v) => v.toFixed(6))).size).toBeGreaterThan(1);
  }, 600000);

  it.each([
    ['--sample-cmixture', ['--sample-cmixture'], path.join(__dirname, '__data__', 'lg-c10.json')],
    ['--sample-mutsel-sites', ['--sample-mutsel-sites', '2'], LG],
  ])('%s is still refused, and the message names the measured reason', (label, owner, model) => {
    const rs = run(true, `ref_${label.replace(/[^0-9a-z]/gi, '_')}`, owner, model as string);
    expect(rs.r.status).toBe(1);
    expect(rs.r.stderr).toMatch(/--rate4site/);
    // ★ The message must NOT carry the retired over-broad list: a reader told that --sample-cat is
    //   unsupported would be sent away from a composition that now works.  ⚠ The needle has to be
    //   scoped to the REFUSED clause — `--sample-cat` legitimately appears later, in the SUPPORTED
    //   list, and a blunt whole-message negative matches that and fails for the wrong reason (it
    //   did, on this cell's first run).
    const refusedClause = rs.r.stderr.split('It IS supported with')[0];
    expect(rs.r.stderr).toMatch(/It IS supported with/);
    expect(refusedClause).not.toMatch(/--sample-cat/);
    expect(refusedClause).not.toMatch(/--mixdom/);
    // …and the supported half must actually name what was lifted, or the message is only half a fix.
    const supportedClause = rs.r.stderr.split('It IS supported with')[1] ?? '';
    expect(supportedClause).toMatch(/--sample-cat/);
  }, 300000);
});
