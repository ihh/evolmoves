/**
 * INC-O0d-3 — Rust-direct detailed-balance re-proof (the keystone of the Phase-2 "CPU/throughput
 * wins first" track).  The Rust engine's OWN move loop (`run_mcmc_native` → `engine_move_chain_inner`)
 * drives a reattachMtm+alignBranch+branchSlide chain; the native binary dumps the full thinned
 * sampled-History STREAM via `--sample-histories` (one `//`-terminated Stockholm block per draw).
 * Here we lump each sampled history to its (topology ⊕ alignment) state (the proven
 * `_stat_db_reattach_mtm` methodology) and assert flux-balance: at stationarity, for any pair of
 * lumped states, flux(i→j) ≈ flux(j→i) — which follows from the full chain's detailed balance by
 * summing DB over the sub-blocks of the lumping.
 *
 * WHY this matters for the home stretch: in AUDIT mode (`--reproducible`) the engine is bit-identical
 * to TS, so this is a (valuable, independent) re-derivation of the engine's DB through its own
 * trajectory — not merely inherited from the TS `runMCMC` DB proofs.  The real teeth arrive with the
 * THROUGHPUT build (default / non-`--reproducible`, ExecMode::Throughput): once a numerics-reordering
 * optimisation leaves bit-identity, the TS DB proofs no longer transfer and THIS flux check (a
 * self-contained reversibility test on the sampled stream, no TS dependency) re-establishes that the
 * sampled posterior is unchanged.
 *
 * FINDING (2026-10-23): at every RUNNABLE fixture scale probed (4-taxon DNA, 4-taxon protein LG,
 * 6-taxon×40-col DNA), the throughput build's DISCRETE TRAJECTORY is bit-identical to audit — the
 * shipped throughput opts (INC-O2c `f64x4` reassociated up-down-sweep dot; O2d edge-peel reuse is
 * bit-neutral by design) perturb logHR only sub-ULP, which never flips an MCMC accept decision, so the
 * sampled histories coincide.  The throughput test below therefore currently re-runs the SAME chain as
 * audit; it is kept LIVE (not deferred) so it is already the safety net when a larger-numerical-change
 * optimisation (INC-O3 item 21, the single-numeric-space carried-CLV/align peel) finally flips accepts
 * and `--fast` ≠ `--reproducible` — at which point this becomes the genuine divergence re-proof.
 *
 * Slow (`_stat_`) tier — excluded from `npm test`; run via `npx jest _stat_db_engine_reattach`
 * or `npm run test:stat`.  Iterations/seed are env-tunable (O0D3_DB_ITERS / O0D3_DB_SEED).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { Alphabet } from '../sequence';
import { History, BuildMSA, parseStockholm } from '../history';
import { parseBranch } from '../tree';
import { multiLeafMatchKey } from '../../experiments/oracle/boss-dp';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const alphabet: Alphabet = ['A', 'C', 'G', 'T'];

// A reversible DNA model (symmetric exchangeabilities, uniform π ⇒ unit-rate) + moderate indel —
// enough topology/alignment churn that the lumped state actually mixes (⇒ flux pairs with ≥30 counts).
const MODEL = {
  alphabet: 'ACGT',
  subrate: {
    A: { C: 0.3333333333333333, G: 0.3333333333333333, T: 0.3333333333333333 },
    C: { A: 0.3333333333333333, G: 0.3333333333333333, T: 0.3333333333333333 },
    G: { A: 0.3333333333333333, C: 0.3333333333333333, T: 0.3333333333333333 },
    T: { A: 0.3333333333333333, C: 0.3333333333333333, G: 0.3333333333333333 },
  },
  rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
  insrate: 0.25, delrate: 0.3, insextprob: 0.5,
};
// Divergent, mutually ambiguous short sequences (the DNA analogue of the binary '01010'/'10101'…
// fixture that makes the per-move reattach DB gate mix) ⇒ a SPREAD (topology,alignment) posterior.
const NEWICK = '((A:0.4,B:0.4)P:0.3,(C:0.4,D:0.4)Q:0.3)R;';
const ROWS = ['A ACACA', 'B CACAC', 'C ACCAC', 'D CAACA'];

// ---- lumping (ported verbatim from _stat_db_reattach_mtm.test.ts) ----
function collectLeavesViaDFS(h: History, start: number, blocked: number, leafSet: Set<number>): Set<number> {
  const result = new Set<number>(); const visited = new Set<number>([blocked]); const stack = [start];
  while (stack.length > 0) {
    const node = stack.pop()!; if (visited.has(node)) continue; visited.add(node);
    if (leafSet.has(node)) result.add(node);
    for (const bk of h.tree) { const [a, b] = parseBranch(bk);
      if (a === node && !visited.has(b)) stack.push(b); if (b === node && !visited.has(a)) stack.push(a); }
  }
  return result;
}
function topologyKey(h: History, leafSet: Set<number>): string {
  const bips: string[] = [];
  for (const bk of h.tree) { const [a, b] = parseBranch(bk);
    const la = [...collectLeavesViaDFS(h, a, b, leafSet)].sort((p, q) => p - q).join(',');
    const lb = [...collectLeavesViaDFS(h, b, a, leafSet)].sort((p, q) => p - q).join(',');
    bips.push(la < lb ? `${la}|${lb}` : `${lb}|${la}`); }
  bips.sort(); return bips.join(';');
}
function alignmentKey(h: History, leafMap: Map<string, number>): string {
  const msa = BuildMSA(h); const cursor = new Array(leafMap.size).fill(0);
  const matches: { leaves: number[]; positions: number[] }[] = [];
  for (const col of msa) { const subset: number[] = [];
    for (const [name, idx] of leafMap.entries()) { const node = h.nodeName.nameToNode.get(name);
      if (node !== undefined && col.has(node)) subset.push(idx); }
    subset.sort((a, b) => a - b);
    if (subset.length >= 2) matches.push({ leaves: subset, positions: subset.map(d => cursor[d]) });
    for (const d of subset) cursor[d] += 1; }
  return multiLeafMatchKey(matches);
}
function stateKey(h: History, leafMap: Map<string, number>): string {
  const leafSet = new Set<number>();
  for (const name of leafMap.keys()) { const n = h.nodeName.nameToNode.get(name); if (n !== undefined) leafSet.add(n); }
  return `${topologyKey(h, leafSet)}::${alignmentKey(h, leafMap)}`;
}

/** Split a multi-record Stockholm blob into individual `//`-terminated records. */
function splitStockholmRecords(blob: string): string[] {
  const records: string[] = []; let cur: string[] = [];
  for (const line of blob.split(/\r?\n/)) {
    if (line.startsWith('//')) { if (cur.length) records.push(cur.join('\n')); cur = []; continue; }
    cur.push(line);
  }
  if (cur.some(l => /^#=GF\s+NH/.test(l))) records.push(cur.join('\n'));
  return records.filter(r => /^#=GF\s+NH/m.test(r));
}

const leafMap = new Map([['A', 0], ['B', 1], ['C', 2], ['D', 3]]);

function runFlux(reproducible: boolean, iters: number, seed: number) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-o0d3-'));
  const modelPath = path.join(dir, 'model.json'); fs.writeFileSync(modelPath, JSON.stringify(MODEL));
  const stoIn = path.join(dir, 'in.sto');
  fs.writeFileSync(stoIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${ROWS.join('\n')}\n//\n`);
  const shPath = path.join(dir, 'samples.sto');
  const globals = reproducible ? ['--reproducible'] : [];
  const args = [...globals, 'mcmc', '--input', stoIn, '-m', modelPath,
    '--seed', String(seed), '--iterations', String(iters), '-t', '1',
    '-o', path.join(dir, 'out.sto'), '--sample-histories', shPath,
    // A PROPER target: an Exp(5) per-branch branch-length prior bounds the branch lengths (hence the
    // sequence/alignment lengths), so the chain is stationary and O(1)-per-iter — without it,
    // branchSlide drifts lengths unboundedly (the documented improper-target length runaway, an
    // improper target NOT an engine bug) and the realign cost explodes.
    '--bl-prior-rate', '5',
    // reattachMtm (--weight-spra-pendant-mtm) + alignBranch (--weight-branch) move the lumped key;
    // branchSlide (--weight-slide) mixes the continuous branch lengths.  Everything else off.
    '--weight-scale', '0', '--weight-slide', '1', '--weight-branch', '3', '--weight-node', '0',
    '--weight-align', '0', '--weight-spr', '0', '--weight-spra-pendant-mtm', '4',
    '--weight-nni', '0', '--weight-nnia', '0', '--weight-spra', '0',
    '--weight-slice-branch', '0', '--weight-slide-node', '0', '--weight-slide-node-align', '0'];
  const r = spawnSync(NATIVE, args, { encoding: 'utf-8', timeout: 300000, cwd: REPO, maxBuffer: 1 << 26 });
  if (r.status !== 0) throw new Error(`native exit ${r.status}: ${r.stderr}\n${r.stdout}`);
  const records = splitStockholmRecords(fs.readFileSync(shPath, 'utf-8'));
  const timeInState = new Map<string, number>();
  const trans = new Map<string, number>();
  let prevKey: string | undefined;
  for (const rec of records) {
    const h = parseStockholm(rec, alphabet).history;
    const key = stateKey(h, leafMap);
    timeInState.set(key, (timeInState.get(key) ?? 0) + 1);
    if (prevKey !== undefined && prevKey !== key) trans.set(`${prevKey}→${key}`, (trans.get(`${prevKey}→${key}`) ?? 0) + 1);
    prevKey = key;
  }
  const top = [...timeInState.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([k]) => k);
  const dbRatios: { nij: number; nji: number; ratio: number }[] = [];
  for (let ii = 0; ii < top.length; ii++) for (let jj = ii + 1; jj < top.length; jj++) {
    const nij = trans.get(`${top[ii]}→${top[jj]}`) ?? 0;
    const nji = trans.get(`${top[jj]}→${top[ii]}`) ?? 0;
    if (nij >= 30 && nji >= 30) dbRatios.push({ nij, nji, ratio: nij / Math.max(nji, 1) });
  }
  const maxDev = dbRatios.reduce((m, d) => Math.max(m, Math.abs(Math.log(d.ratio))), 0);
  fs.rmSync(dir, { recursive: true, force: true });
  return { samples: records.length, distinctStates: timeInState.size, dbPairs: dbRatios.length, maxDev };
}

(fs.existsSync(NATIVE) ? describe : describe.skip)('INC-O0d-3 — engine-direct detailed-balance flux (reattachMtm + alignBranch)', () => {
  const iters = Number(process.env.O0D3_DB_ITERS) || 80000;
  const seed = Number(process.env.O0D3_DB_SEED) || 20261023;

  test('AUDIT (--reproducible): the Rust engine chain re-proves DB on (topology ⊕ alignment)', () => {
    const res = runFlux(true, iters, seed);
    console.log(`\n=== O0d-3 AUDIT: samples=${res.samples} states=${res.distinctStates} dbPairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
    expect(res.distinctStates).toBeGreaterThan(1);       // the chain actually moved
    expect(res.dbPairs).toBeGreaterThan(0);              // non-vacuous: ≥1 well-visited reversible pair
    expect(res.maxDev).toBeLessThan(0.5);                // flux balance (the reattach DB methodology)
  }, 600000);

  test('THROUGHPUT (default / --fast): the fast-tier engine chain also satisfies DB', () => {
    // The fast kernels (INC-O2c reassociated dot etc.) run here.  At this fixture scale the resulting
    // trajectory is currently bit-identical to audit (see the FINDING in the header), so this is a
    // consistency re-check of the throughput BUILD today; it becomes the genuine divergence re-proof
    // the moment a larger-numerical-change optimisation (item 21) flips an accept and the two tiers part.
    const res = runFlux(false, iters, seed);
    console.log(`\n=== O0d-3 THROUGHPUT: samples=${res.samples} states=${res.distinctStates} dbPairs=${res.dbPairs} maxDev=${res.maxDev.toFixed(3)} ===`);
    expect(res.distinctStates).toBeGreaterThan(1);
    expect(res.dbPairs).toBeGreaterThan(0);
    expect(res.maxDev).toBeLessThan(0.5);
  }, 600000);
});
