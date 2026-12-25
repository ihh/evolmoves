/**
 * ★★ **W6.B `--replica` × READOUTS — a D-C capability gap CLOSED (2026-12-21).**
 *
 * `run_replica_native` returned the cold rung's FINAL HISTORY and nothing else, so every readout flag
 * was refused BY NAME: *"C2b v1 outputs the cold-rung FINAL HISTORY only — run_replica_native does not
 * surface a per-rung thinned trace, so these readouts have no data to render."*
 * ✔ MEASURED against the reference, which HONOURS them under `--replica`: `--trace` writes 20 records
 * at `-n 40 --thinning 2`, `--samples` writes 20.  So this was a real capability LOSS, not a native
 * extension — the class D-C exists to forbid.
 *
 * ★ WHICH RUNG, and why it is not a choice: rung 0 has `tsub[0] = hot^0 = 1.0`, i.e. β = 1, and an
 * accepted swap does `chains.swap(c, c+1)` — so rung 0 always HOLDS the β = 1 chain's current state
 * even though the chain's identity migrates between rungs.  That is the standard MC³ reading and it is
 * what the reference reports.
 *
 * ⛔⛔ THE DEFECT THIS CELL EXISTS FOR, because only ONE of its parameterisations can see it.
 * The reference assembles the cold chain's records at the END (its own words: *"the cold chain's
 * records are only assembled at the end — no live hook, a per-rung hook would mix the ladder"*) and
 * numbers them SEQUENTIALLY, so record `i` is iteration `(i+1)·thinning`.  A driver that accumulates
 * per block and offsets by the block start produces a numbering that looks MORE truthful and is wrong:
 * ✔ MEASURED at `--swap-interval 5 --thinning 2`, the reference writes iterations 2,4,6,…,32 while the
 * offset form gives 2,4,7,9,12,… — with the VALUE columns byte-identical in both.
 * ⇒ the two agree whenever `swap_interval` is a MULTIPLE of `thinning`, which is why the aligned cuts
 * (10/2, 20/2, 40/5) passed while 5/2 did not.  **A gate that only tried aligned intervals would have
 * certified the wrong numbering**, so the misaligned cuts below are the load-bearing ones.
 *
 * ⛔ **STALE AS OF 2026-12-25: `--target-ess` is PORTED** — and the reason recorded here was
 * MEASURABLY FALSE.  The reference does NOT stop mid-flight: it checks AFTER each swap block and
 * stops on a block boundary (its own stderr says *"checked after each swap block"*).  Kept as written
 * because the gap between what a refusal claimed and what the other tier does is the thing worth
 * reading; see `native-cli-replica-target-ess.test.ts`.  `--auto-burn-in` went with it, for the same
 * kind of reason — it was classed NATIVE-ONLY and the reference honours it here.
 *
 * ⚠ WHAT IS STILL REFUSED, and why each is NOT this increment:
 *   · `--target-ess` — ⛔ RETIRED, see above.
 *   · `--sample-histories` / `--move-stats` / `--trajectory-hash` — NATIVE-ONLY flags with no reference
 *     behaviour under `--replica`, so porting them would ADD capability rather than restore it.
 *     `--trajectory-hash` additionally cannot be concatenated: a per-move running digest over N blocks
 *     is not the digest of one N-iteration chain.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

/** `swapInterval` vs `thinning`: ALIGNED cuts agree under either numbering — the misaligned ones are
 *  what discriminate, so both kinds are present and the comment says which is which. */
const CUTS: Array<{ si: number; thin: number; seed: number; aligned: boolean }> = [
  { si: 10, thin: 2, seed: 3, aligned: true },
  { si: 20, thin: 2, seed: 3, aligned: true },
  { si: 40, thin: 5, seed: 3, aligned: true },
  { si: 5, thin: 2, seed: 3, aligned: false },   // ⛔ the discriminating one
  { si: 7, thin: 3, seed: 11, aligned: false },  // ⛔ and a second, different remainder
  { si: 10, thin: 1, seed: 7, aligned: true },
];

function run(tier: 'native' | 'ts', c: { si: number; thin: number; seed: number }, dir: string) {
  const tag = `${tier}-${c.si}-${c.thin}-${c.seed}`;
  const trace = path.join(dir, `${tag}.tsv`);
  const samples = path.join(dir, `${tag}.samples.sto`);
  const out = path.join(dir, `${tag}.sto`);
  const args = ['-i', FIX, '-m', LG, '-n', '40', '-s', String(c.seed), '--replica', '--rungs', '3',
    '--swap-interval', String(c.si), '--thinning', String(c.thin),
    '--trace', trace, '--samples', samples, '-o', out];
  const res = tier === 'native'
    ? spawnSync(NATIVE, ['mcmc', '--reproducible', ...args], { encoding: 'utf8', timeout: 900_000 })
    : spawnSync('npx', ['tsx', CLI, 'mcmc', ...args], { encoding: 'utf8', timeout: 900_000, cwd: REPO });
  if (res.status !== 0) throw new Error(`${tier} ${tag} exited ${res.status}: ${res.stderr}`);
  return {
    trace: fs.readFileSync(trace), samples: fs.readFileSync(samples), out: fs.readFileSync(out),
  };
}

(ready ? describe : describe.skip)('--replica honours --trace and --samples, byte-identically', () => {
  let dir = '';
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'repro-')); });
  afterAll(() => { if (dir) fs.rmSync(dir, { recursive: true, force: true }); });

  for (const c of CUTS) {
    const label = `swap-interval ${c.si} / thinning ${c.thin} (${c.aligned ? 'aligned' : '⛔ MISALIGNED — discriminating'})`;
    test(`${label}: trace, samples and -o all byte-identical to the reference`, () => {
      const n = run('native', c, dir);
      const t = run('ts', c, dir);
      expect(n.trace.equals(t.trace)).toBe(true);
      expect(n.samples.equals(t.samples)).toBe(true);
      expect(n.out.equals(t.out)).toBe(true);

      // NON-VACUITY: a trace with no rows, or a frozen chain, would be byte-identical for a reason
      // that has nothing to do with the readout.
      const rows = n.trace.toString().trim().split('\n').slice(1);
      // ⛔ The record count is NOT `n / thinning` — thinning restarts inside each swap BLOCK, so a
      //    block of `si` iterations yields `floor(si / thinning)` and the remainder is LOST.
      //    ✔ MEASURED: `--swap-interval 5 --thinning 2` gives 8 blocks x 2 = 16, not 20, on BOTH
      //    tiers.  ⚠ My first version of this assertion used `n / thinning` and failed the two
      //    MISALIGNED cuts while their BYTE comparisons passed — i.e. the gate was right about the
      //    port and wrong about its own arithmetic, which is the easier of the two to mistake for a
      //    regression.
      //    ⚠ And the LAST block is SHORT when `si` does not divide `n` — at si=7, n=40 the blocks are
      //    7,7,7,7,7,5, giving 5x2 + 1x1 = 11, not 6x2 = 12.  So the count is the sum over the ACTUAL
      //    block sequence, which is what the driver's `swap_interval.min(num_iterations - total)` does.
      let expected = 0;
      for (let done = 0; done < 40; done += c.si) expected += Math.floor(Math.min(c.si, 40 - done) / c.thin);
      expect(rows.length).toBe(expected);
      expect(new Set(rows.map((r) => r.split('\t')[1])).size).toBeGreaterThan(3);
      // And the records must be the COLD chain's, i.e. as many as the trace has rows.
      expect(n.samples.toString().split('\n').filter((l) => l === '//').length).toBe(rows.length);
    }, 1_800_000);
  }

  // ★★ RE-BASELINED 2026-12-25, which is the DESIGNED SIGNAL.  This cell pinned `--target-ess` as
  //    REFUSED, and the refusal's stated reason — *"the ESS stop has to interrupt a run mid-flight"* —
  //    was MEASURED FALSE (the reference checks AFTER each swap block and stops on a block boundary).
  //    A refusal pin SHOULD fail the day its refusal is deliberately retired, so it is re-based to a
  //    RUNS-CLEAN pin rather than loosened or deleted.  The byte-level cross-tier evidence lives in
  //    `native-cli-replica-target-ess.test.ts`; what this cell keeps is the local guarantee that the
  //    flag no longer dies here.
  test('--target-ess RUNS under --replica (the refusal was retired, not loosened)', () => {
    const o = path.join(dir, 'tess.sto');
    const r = spawnSync(NATIVE, ['mcmc', '--reproducible', '-i', FIX, '-m', LG, '-n', '40', '-s', '3',
      '--replica', '--rungs', '3', '--target-ess', '50', '-o', o], { encoding: 'utf8', timeout: 300_000 });
    expect(r.status).toBe(0);
    // ⛔ And it must not have become a SILENT DROP on the way: the run has to produce an output file.
    expect(fs.existsSync(o)).toBe(true);
    expect(fs.readFileSync(o, 'utf8').length).toBeGreaterThan(0);
  }, 300_000);
});
