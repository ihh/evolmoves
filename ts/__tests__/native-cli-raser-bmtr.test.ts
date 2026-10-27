/**
 * B3 step 2 — `--sample-raser` × **batchReattach** (BMTR, `--weight-batch-reattach`): the refusal lifted by
 * the proposal-space seam.  Native `mcmc` must produce output BYTE-IDENTICAL to
 * `npx tsx ts/cli/evolmoves.ts mcmc`.
 *
 * WHY THIS PAIR WAS REFUSED, AND WHAT CHANGED.  B2-a flipped the cap, hit
 * `carried_clv.rs` "len is 20 but the index is 20", and recorded it as a "further, independent"
 * base-A-vs-m·A gap in the compound plumbing.  It was in fact the SAME obs-table crossing Cluster D's
 * `PeelTables` newtype had already closed elsewhere, at a call site the newtype did not reach:
 * `candidate_logits_for_host` — BMTR's carried-CLV `g`-surrogate scorer — still took a LOOSE
 * `(q, pi, mix, &ObsTable)` four-tuple and was called as `(…, scorer_q, scorer_pi, sub.mix,
 * tables.target())`, i.e. the BASE-A proposal generator paired with RASER's m·A TARGET table.  The index
 * confirms it: `block_a = scorer_pi.len() = 20`, and the m·A table lights state 20 into that 20-wide CLV.
 * B3 step 2 gave the fn a `ProposalSpace`, which makes that call a compile error; the panic is gone.
 *
 * ⚠ THE VACUITY TRAP this gate is built to avoid: at `--weight-batch-reattach 1` BMTR is proposed about
 * once, rejected, and native == TS byte-identically — a pass that proves nothing.  Every case here asserts
 * from the TS acceptance report that BMTR was proposed, ACCEPTED at least once, and changed the topology.
 *
 * Coverage: protein-6 + DNA-4 × seeds 3/7/42 × realigning / `--bmtr-no-realign` / SUBSAMPLED
 * (`--bmtr-candidates 2`, which folds the `Z_g` normaliser into the weights) / `--bmtr-external uniform`
 * × compound classes m = 2/3/7 (m=7 is the class count the original panic report cited).
 * Native spawned with `--reproducible` (the Audit tier).  Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 360000, cwd: REPO });

const FIXTURES = {
  'protein-6': {
    alphabet: 'protein',
    newick: '(((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25):0.1,(E:0.2,F:0.3):0.2);',
    rows: ['A ACDEFGHIKL', 'B ACDEFGAIKL', 'C ADDEFWHIKL', 'D ACDEFGHIKM', 'E ACDEYGHIKL', 'F ACDEFGHVKL'],
  },
  'DNA-4': {
    alphabet: 'dna',
    newick: '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);',
    rows: ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'],
  },
} as const;

type Case = { tag: string; fx: keyof typeof FIXTURES; seed: number; m: number; extra: string[] };
const CASES: Case[] = [
  { tag: 'protein-6 realign m=2', fx: 'protein-6', seed: 42, m: 2, extra: [] },
  { tag: 'protein-6 realign m=2 seed7', fx: 'protein-6', seed: 7, m: 2, extra: [] },
  { tag: 'protein-6 no-realign', fx: 'protein-6', seed: 42, m: 2, extra: ['--bmtr-no-realign'] },
  { tag: 'protein-6 subsampled N=2', fx: 'protein-6', seed: 42, m: 2, extra: ['--bmtr-candidates', '2'] },
  { tag: 'protein-6 external=uniform', fx: 'protein-6', seed: 42, m: 2, extra: ['--bmtr-external', 'uniform'] },
  { tag: 'protein-6 m=3', fx: 'protein-6', seed: 42, m: 3, extra: [] },
  { tag: 'protein-6 m=7', fx: 'protein-6', seed: 42, m: 7, extra: [] },
  { tag: 'DNA-4 realign m=2', fx: 'DNA-4', seed: 42, m: 2, extra: [] },
  { tag: 'DNA-4 realign m=2 seed3', fx: 'DNA-4', seed: 3, m: 2, extra: [] },
];

/** Parse the TS acceptance report's BMTR line: `… <accepted> / <proposed> (…%) … (<k> topo-Δ)`. */
function bmtrStats(stderr: string): { accepted: number; proposed: number; topoDelta: number } | null {
  const line = (stderr ?? '').split('\n').find((l) => l.includes('Batched multi-try reattachment'));
  if (!line) return null;
  const counts = /(\d+)\s*\/\s*(\d+)/.exec(line);
  const topo = /\((\d+)\s*topo-Δ\)/.exec(line);
  if (!counts) return null;
  return { accepted: Number(counts[1]), proposed: Number(counts[2]), topoDelta: topo ? Number(topo[1]) : 0 };
}

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`B3 RASER × batchReattach: native mcmc -o == tsx mcmc -o [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string;
  beforeAll(() => { dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-rbmtr-')); });

  for (const c of CASES) {
    test(`${c.tag}: native == TS byte-for-byte, BMTR fired AND accepted`, () => {
      const fx = FIXTURES[c.fx];
      const tag = c.tag.replace(/\W+/g, '_');
      const stoIn = path.join(dir, `in-${tag}.sto`);
      fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${fx.newick}\n${fx.rows.join('\n')}\n//\n`);
      const nOut = path.join(dir, `n-${tag}.sto`);
      const tOut = path.join(dir, `t-${tag}.sto`);
      const common = (o: string) => ['--input', stoIn, '--alphabet', fx.alphabet, '--seed', String(c.seed),
        '--iterations', '40', '--sample-raser', '--raser-classes', String(c.m),
        '--weight-batch-reattach', '6', '--class-weight-topology', '1', '-o', o, ...c.extra];
      const n = runNative(common(nOut));
      const t = runTS(common(tOut));
      if (n.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[bmtr native ${tag}]`, n.stderr); }
      if (t.status !== 0) { /* eslint-disable-next-line no-console */ console.error(`[bmtr TS ${tag}]`, t.stderr); }
      expect(n.status).toBe(0);
      expect(n.stderr ?? '').not.toContain('panicked at'); // the lifted panic must not come back
      expect(t.status).toBe(0);

      // ── NON-VACUITY, asserted not assumed: the move must have been proposed, ACCEPTED, and have moved
      // the topology.  A rejected-once chain would pass byte-identity while exercising nothing.
      const st = bmtrStats(t.stderr);
      expect(st).not.toBeNull();
      // eslint-disable-next-line no-console
      console.log(`[bmtr ${c.tag}] accepted ${st!.accepted}/${st!.proposed}, ${st!.topoDelta} topo-Δ`);
      expect(st!.proposed).toBeGreaterThan(1);
      expect(st!.accepted).toBeGreaterThan(0);
      expect(st!.topoDelta).toBeGreaterThan(0);

      expect(fs.readFileSync(nOut, 'utf-8')).toBe(fs.readFileSync(tOut, 'utf-8'));
    });
  }
});
