/**
 * N7 S32 — native `mcmc --sample-tkfdp -m lg-c10.json` (cap-2 TKF-DP pairwise column-coevolution, engine #105)
 * must produce output BYTE-IDENTICAL to `npx tsx ts/cli/evolmoves.ts mcmc --sample-tkfdp -m lg-c10.json`.
 *
 * TKF-DP needs a C-mixture (BlockyRateMatrix) base, so this gate uses `-m lg-c10.json` (20-aa PAML, kDp==20 ⇒
 * the native binary's embedded K_c8 Potts asset IS exercised).  Fixed-alignment + fixed-topology: the chain
 * runs treeScale/branchSlide + the TKF-DP Gibbs ops (column reassign / Potts slide / α_z slice).  The fixture
 * residues are LOWERCASE to match lg-c10's lowercase alphabet (both tiers tokenize identically — the gate asks
 * native==TS, not biological realism).  cap>2 dynfield is a separate, deliberately-unported model.
 *
 * Native→TS-CLI (both spawned).  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const MODEL = path.join(__dirname, '__data__', 'lg-c10.json');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

// A PROPER aligned MSA: NAMED internal nodes (X/Y/Z) + their `*`-placeholder rows aligned to the leaf columns
// — this is how the project threads MSA columns through the tree (cf. test.stk).  Leaf-only rows parse as
// UNALIGNED (one residue per column = a diagonal all-singleton history), which is not a realistic TKF-DP
// coevolution input.  With the `*`-rows every column is same-presence (all 7 nodes present), so the cap-2
// pairwise coupling runs over the joint 400-state PRUNE — the path this gate must exercise.
const NEWICK = '((A:0.3,B:0.4)X:0.2,(C:0.5,D:0.6)Y:0.25)Z;';
// 4 leaves × 10 lowercase (lg-c10 alphabet) columns, varied at a few sites so the Potts coupling has signal.
const ROWS = [
  'A arndcqeghi',
  'B arldcqeghi',
  'C arndcpeghi',
  'D arndcqeqhi',
  'X **********',
  'Y **********',
  'Z **********',
];

// grid of TKF-DP knobs (all FIXED-alignment/topology; vary the Gibbs weights + priors).  A representative
// subset: base chain + the α_z slice.  (During development all 5 knob variants — incl. --weight-tkfdp-potts 2,
// --tkfdp-sigma-h 0.5, and --tkfdp-reassign-subsample 1 [full sweep] — were verified byte-identical; the
// indel-read fix the gate guards is knob-INDEPENDENT.  The full-sweep subsample=1 variant is DROPPED here:
// sweeping all 10 columns' 400-state pair peels every reassign on lg-c10 exceeds the 300s spawn timeout —
// the full reassign sweep is covered byte-identically by the §A1-TkfDp-d engine gate at DNA k=4.)
const VARIANTS: Array<{ tag: string; flags: string[] }> = [
  { tag: 'default', flags: ['--sample-tkfdp'] },
  { tag: 'sample-alphaz', flags: ['--sample-tkfdp', '--sample-tkfdp-alphaz', '--weight-tkfdp-alphaz', '1', '--tkfdp-alphaz', '2'] },
];

const ready = fs.existsSync(NATIVE) && fs.existsSync(MODEL);
(ready ? describe : describe.skip)(`N7 S32 TKF-DP cap-2: native mcmc == tsx mcmc (trace + output byte-for-byte) [bin ${fs.existsSync(NATIVE) ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let stoIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tkfdp-'));
    stoIn = path.join(dir, 'in.sto');
    fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  });

  for (const v of VARIANTS) {
    // Compare the per-iteration --trace TSV (thinning 1) AND the final -o Stockholm.  The TRACE is the
    // sensitive catch: the root-cause C-mixture-model-indel regression (lg-c10 insrate/insextprob ignored ⇒
    // wrong λ/μ/r) shifts the logL from iteration 1, whereas the -o tree only diverges after several accepts
    // — so a short (N=30) trace comparison robustly guards the indel-read fix AND asserts exact (0.00e+0)
    // native⇔TS bit-identity in reproducible mode (the detgemm 400-state peel; see the per-variant note below).
    test(`${v.tag}: native == TS (trace + final output)`, () => {
      const tag = v.tag.replace(/\W+/g, '_');
      const nOut = path.join(dir, `n-${tag}.sto`); const tOut = path.join(dir, `t-${tag}.sto`);
      const nTr = path.join(dir, `n-${tag}.trace`); const tTr = path.join(dir, `t-${tag}.trace`);
      const common = (o: string, tr: string) => ['--input', stoIn, '-m', MODEL, '--seed', '42', '--iterations', '30', '--trace', tr, '--thinning', '1', '-o', o, ...v.flags];
      // LEDGER BIT-IDENTITY (#132/#133): every native spawn here runs with --reproducible (prepended below),
      // i.e. the ledger/Audit ExecMode (detgemm; INC-O2* made the CLI FAST by default, so this is now an
      // explicit opt-in, no longer the default), so the 400-state TKF-DP pair peel's exp(Q·t) is bit-identical
      // to TS (TS routes exp through the SAME detgemm wasm handle).  We therefore assert the per-iteration
      // trace logL matches TS EXACTLY (0.00e+0) — the real native⇔wasm/TS ledger-audit claim — not merely
      // within a tolerance.  (The native fast default / nalgebra path is ~2.5× quicker on this 400-state peel
      // but is the ledger-UNSAFE mode, like the GPU tier: it drifts ~2.84e-14 from the detgemm reference.
      // The reproducible 30-iter native run is ~200 s, inside the 300 s spawn timeout.)
      const n = runNative(common(nOut, nTr));
      const t = runTS(common(tOut, tTr));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      // (A) The FINAL -o Stockholm is byte-for-byte identical — the chain's sampled trajectory matches TS
      // exactly (this is what the C-mixture model-indel-read fix delivers; pre-fix the tree diverged).
      const nB = fs.readFileSync(nOut, 'utf-8'); const tB = fs.readFileSync(tOut, 'utf-8');
      // (B) The per-iteration trace log_likelihood (col 1) is EXACTLY equal native-vs-TS in reproducible mode
      // (detgemm makes the 400-state peel bit-identical; verified maxΔ=0.000e+0 over 30 iters).  This also
      // catches the #135 gross ~0.95-nat C-mixture indel-read regression at iteration 1.  total_tree_length
      // (col 3, native canonical-sum vs TS insertion-order) + wall_clock (col 7) are non-byte-equal
      // diagnostics and are not compared.
      const logLs = (tsv: string) => tsv.split('\n').slice(1).filter((l) => l.trim()).map((l) => parseFloat(l.split('\t')[1]));
      const nLL = logLs(fs.readFileSync(nTr, 'utf-8')); const tLL = logLs(fs.readFileSync(tTr, 'utf-8'));
      let maxLLd = 0; for (let i = 0; i < Math.min(nLL.length, tLL.length); i++) maxLLd = Math.max(maxLLd, Math.abs(nLL[i] - tLL[i]));
      // eslint-disable-next-line no-console
      console.log(`[s32 ${v.tag}] output==${nB === tB} maxLogLΔ=${maxLLd.toExponential(2)} (nIters native=${nLL.length} ts=${tLL.length})`);
      expect(nLL.length).toBe(tLL.length);
      expect(maxLLd).toBe(0);              // reproducible native == TS bit-identical (ledger audit tier)
      expect(nB).toBe(tB);                 // final history byte-for-byte (the sampled trajectory matches TS exactly)
    });
  }

  // Deferred-by-name hooks: refused (exit 1) — cap-2 is FIXED topology; the TOPOLOGY and ANNEAL co-sampling
  // hooks are not ported.
  // ★★ `--tkfdp-realign` WAS THE FIRST ROW OF THIS TABLE AND IS NOW PORTED (2026-12-29, port-debt I-31).
  //    It is NOT deleted silently: the cell below replaces it and asserts the OPPOSITE, so the lift is
  //    visible here as well as in the suite that owns the parity claim
  //    (`native-cli-tkfdp-realign.test.ts`).
  // ⛔⛔ AND THIS SUITE IS WHY CI WENT RED ON THE PORT — the THIRD stale-pin incident of the session, with
  //    the fix already written down after the first: *grep `ts/__tests__/` for the flag before pushing*.
  //    The register census, the help census and the deferral census ALL passed; none of them reads a jest
  //    needle, and a measured negative result (2026-12-28) says an idiom-keyed census over those needles
  //    would be inert on exactly this class.  The working instrument is the grep plus this tier.
  const REFUSE: Array<{ tag: string; flags: string[]; needle: string }> = [
    { tag: '--weight-tkfdp-topology', flags: ['--sample-tkfdp', '--weight-tkfdp-topology', '1'], needle: 'weight-tkfdp-topology' },
    { tag: '--tkfdp-anneal-rungs', flags: ['--sample-tkfdp', '--tkfdp-anneal-rungs', '2'], needle: 'anneal-rungs' },
  ];
  for (const r of REFUSE) {
    test(`${r.tag} refused (exit 1, deferred-by-name)`, () => {
      const res = runNative(['--input', stoIn, '-m', MODEL, '--seed', '42', '--iterations', '10', '-o', path.join(dir, `refuse-${r.tag.replace(/\W+/g, '_')}.sto`), ...r.flags]);
      expect(res.status).toBe(1);
      expect((res.stderr ?? '').toLowerCase()).toContain(r.needle);
    });
  }

  // ★ RE-BASELINED STRICTLY STRONGER, never loosened: the flag now RUNS, and the cell asserts that plus
  //   the absence of the retired wording — not merely `status !== 1`.
  test('--tkfdp-realign: PORTED — runs, and the deferred-by-name wording is gone', () => {
    const out = path.join(dir, 'tkfdp-realign-ported.sto');
    const res = runNative(['--input', stoIn, '-m', MODEL, '--seed', '42', '--iterations', '4',
      '-o', out, '--sample-tkfdp', '--tkfdp-realign']);
    expect(res.stderr ?? '').not.toContain('panicked at');
    expect((res.stderr ?? '').toLowerCase()).not.toContain('deferred-by-name');
    expect(res.status).toBe(0);
    expect(fs.readFileSync(out, 'utf-8')).toContain('# STOCKHOLM 1.0');
    // ⚠ The acceptance claim (alignBranch proposes AND accepts) belongs to
    //   `native-cli-tkfdp-realign.test.ts`, which uses a fixture carrying ANCESTRAL sequences — without
    //   them no column spans both ends of a branch, so no pin exists and the move can only reject.
  });

  test('--sample-tkfdp without a profile-mixture model is refused (exit 1)', () => {
    const res = runNative(['--input', stoIn, '--alphabet', 'protein', '--seed', '42', '--iterations', '10', '--sample-tkfdp', '-o', path.join(dir, 'refuse-nomodel.sto')]);
    expect(res.status).toBe(1);
    expect((res.stderr ?? '').toLowerCase()).toContain('profile-mixture');
  });
});
