/**
 * `--reattach-attach nn` — the Port row that was a MISCLASSIFICATION, and the measurement that
 * retired it (2026-12-23).
 *
 * ⛔⛔ WHAT THIS FILE EXISTS TO STOP.  Both subcommands used to carry a dedicated
 * `"nn" => die("--reattach-attach nn is not ported (use likelihood or uniform)")` arm, and the
 * refusal register carried BOTH as W6.B **Port** rows — a capability the reference has and the
 * native lacks, i.e. work owed under D-C.  ✔ MEASURED, it is not a capability at all:
 * `ts/cli/evolmoves.ts:3125` (and the identical line in the `marginal-likelihood` action) is
 *
 *     reattachAttach: opts.reattachAttach === 'uniform' ? 'uniform' : 'likelihood'
 *
 * ⚠ but that hand-written ternary is NOT the mechanism, and an earlier draft of this header said it
 * was.  The real coercion is CENTRAL and SPEC-DRIVEN: `ts/options-spec.ts` `coerceOption`'s enum
 * branch is
 *
 *     const sv = String(v); return s.choices && s.choices.includes(sv) ? sv : s.default;
 *
 * i.e. the reference DOES validate every enum flag against the spec's own `choices` — it just FAILS
 * SOFT, silently substituting the default instead of erroring.  Line 3125 is a redundant second copy
 * in the `marginal-likelihood` action.  Because `executeMcmcRun` runs `parseOptions(opts)`, the
 * central coercion covers the MANIFEST path too.
 *
 * ✔ MEASURED on BOTH routes (n=60, seed 7, thinning 1).  Direct flags and `launch` of a hand-edited
 * manifest give the SAME digests: `likelihood` / `nn` / `banana` all `7043af879f7aef38`, `uniform`
 * `446895fab1443955`.  So `launch` honours a policy it understands and coerces one it does not ⇒
 * there is no reattachMtm-with-nn-attachment chain reachable from the reference CLI by ANY route,
 * and refusing `nn` natively loses nothing.
 *
 * ★ THE DECISIVE CELL IS THE GARBAGE CONTROL, not the `nn` cell.  `nn` alone matching `likelihood`
 * is consistent with two different worlds: "the reference coerces it" and "the reference implements
 * nn and nn happens to agree here".  A value that CANNOT have an implementation (`banana`) matching
 * `likelihood` too separates them, and that is what makes the retirement safe rather than convenient.
 *
 * ★★ AND THE GATE PINS THE MEASUREMENT, NOT THE REFUSAL.  If the reference is ever fixed to honour
 * `nn` — or to validate its enum at all — the premise cells below go RED, and the Port row must be
 * RESTORED rather than the assertion loosened.  A gate that only checked "the native exits 1" would
 * keep passing in exactly that world, which is the failure this estate keeps recording.
 *
 * ⚠ The nn POLICY is live natively and always was: it is what `--weight-nni` / `--weight-nnia` use
 * (`propose_nni_point` / `enumerate_nni_moves`).  What never existed on either tier is a WIRE from
 * this flag to it.  The two register rows even disagreed about what the value MEANS — `mcmc` said
 * "symmetric nearest-neighbour, the kernel exists" (size M), `marginal-likelihood` said "the learned
 * attachment residual ... the policy does not [exist]" (size L, i.e. a NEURAL net).  The reference
 * settles it in its own source: `ts/mcmc-runner.ts:2829` documents `'nn'` as "symmetric
 * nearest-neighbour interchange (NNI/NNIA)".
 *
 * Native→TS-CLI, both spawned.  Skips if the native binary is not built.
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
const FIX = path.join(__dirname, '__data__', 'test.stk');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

const sha = (f: string) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex').slice(0, 16);

d('--reattach-attach: the nn vocabulary refusal (a retired Port row)', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-raa-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  /** Run the REFERENCE at one policy value; return the thinned-trace digest. */
  const tsTrace = (policy: string, seed: number): string => {
    const tag = `${policy}-${seed}`;
    const out = path.join(dir, `ts_${tag}.sto`);
    const trc = path.join(dir, `ts_${tag}.tsv`);
    const r = spawnSync('npx', ['tsx', CLI, 'mcmc',
      // ⚠ n=60 is MEASURED, not a round number: at n=40 on this fixture `uniform` and `likelihood`
      // give the SAME trace for seed 7, so the non-vacuity leg below would be asserting something
      // false.  The policies first separate at n=60 (seeds 42 and 7 both).
      '-i', FIX, '-m', LG, '-n', '60', '-s', String(seed),
      '-o', out, '--trace', trc, '--thinning', '1',
      '--reattach-attach', policy], { encoding: 'utf-8', timeout: 420000, cwd: REPO });
    expect(r.status).toBe(0);
    return sha(trc);
  };

  // ── The PREMISE: the reference does not honour `nn`, and the flag is not inert. ──────────────
  it('the reference coerces nn to likelihood — and uniform proves the flag is not inert', () => {
    for (const seed of [42, 7]) {
      const lik = tsTrace('likelihood', seed);
      const nn = tsTrace('nn', seed);
      const uni = tsTrace('uniform', seed);
      // nn is NOT honoured: bit-identical to the default.
      expect(nn).toBe(lik);
      // NON-VACUITY: the flag CAN move the chain, so the equality above is a real measurement
      // and not an artifact of a fixture on which no attachment policy matters.
      expect(uni).not.toBe(lik);
    }
  }, 900000);

  // ── The CONTROL that separates "coerced" from "implemented". ─────────────────────────────────
  it('a value that cannot have an implementation is coerced the same way', () => {
    const seed = 7;
    const lik = tsTrace('likelihood', seed);
    const banana = tsTrace('banana', seed);
    // `banana` has no policy anywhere on either tier, so matching `likelihood` can ONLY be the
    // coercion at ts/cli/evolmoves.ts:3125.  This is what licenses reading the nn cell as coercion.
    expect(banana).toBe(lik);
  }, 600000);

  // ── The NATIVE side: refuse by vocabulary, and NEVER claim a port is owed. ───────────────────
  const nativeStderr = (sub: string, policy: string): { status: number | null; err: string } => {
    const out = path.join(dir, `rs_${sub}_${policy}.sto`);
    const args = sub === 'mcmc'
      ? ['--reproducible', 'mcmc', '-i', FIX, '-m', LG, '-n', '3', '-s', '42', '-o', out,
         '--reattach-attach', policy]
      : ['--reproducible', 'marginal-likelihood', '-i', FIX, '-m', LG, '-s', '42',
         '--bl-prior-rate', '10', '--reattach-attach', policy];
    const r = spawnSync(NATIVE, args, { encoding: 'utf-8', timeout: 300000, cwd: REPO });
    return { status: r.status, err: r.stderr ?? '' };
  };

  it.each(['mcmc', 'marginal-likelihood'])('%s refuses nn on its VOCABULARY, not as a port gap', (sub) => {
    const { status, err } = nativeStderr(sub, 'nn');
    expect(status).toBe(1);
    // The message must name what IS accepted …
    expect(err).toMatch(/--reattach-attach must be likelihood\|uniform/);
    expect(err).toMatch(/got nn/);
    // ⛔ … and must NOT claim the reference has something we lack.  This inverted assertion is the
    // point of the cell: a message reading "is not ported" sends the next reader to a W6.B row that
    // does not exist, and that is exactly what stood here until 2026-12-23.
    expect(err).not.toMatch(/not ported/);
    expect(err).not.toMatch(/deferred-by-name/i);
  }, 300000);

  it.each(['mcmc', 'marginal-likelihood'])('%s refuses an arbitrary value with the same message', (sub) => {
    const { status, err } = nativeStderr(sub, 'banana');
    expect(status).toBe(1);
    expect(err).toMatch(/--reattach-attach must be likelihood\|uniform/);
    expect(err).toMatch(/got banana/);
  }, 300000);

  // ── The two ported values still run, so the refusal is narrow. ───────────────────────────────
  it.each(['likelihood', 'uniform'])('mcmc still runs --reattach-attach %s', (policy) => {
    const { status } = nativeStderr('mcmc', policy);
    expect(status).toBe(0);
  }, 300000);
});
