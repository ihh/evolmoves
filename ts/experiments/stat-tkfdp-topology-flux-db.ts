/**
 * DP-6 #230 — TKF-DP TOPOLOGY co-sampling DETAILED-BALANCE gate (flux / reversibility).
 *
 * The exact-oracle gate (DP-6a/b) needs a discrete, revisitable joint state; the `tkfdpTopology`
 * move resamples branch lengths continuously (it routes through PruneGraftAlign), so each accepted
 * state has fresh lengths and is never revisited — no exact-oracle power.  So this validates the
 * topology move by REVERSIBILITY, the same method that DB-validated PG/NNI
 * (`_stat_db_prunegraftalign`): run a TKF-DP chain whose tree is moved by `tkfdpTopology` (+ a
 * reassign sweep + alignBranch), bin the trajectory by a deterministic CANONICAL joint state key
 * (topology bipartitions ⊕ canonical column set ⊕ coevolution partition; branch lengths excluded —
 * a coarsening, valid because detailed balance is preserved under any deterministic lumping), and
 * check per-pair flux balance: for every well-visited ordered pair, `N(i→j) ≈ N(j→i)`.  A wrong
 * topology accept ratio (e.g. a born-only repair that mis-handles the tree-induced coupling change,
 * or a broken cross-topology reverse density) breaks reversibility and shows up as |log(N(i→j)/
 * N(j→i))| ≫ 0 on a reliable pair.  For a symmetric NNI (selection ratio 1) there is no attachment-
 * selection weight, so the flux test's known blindness to a missing selection potential does not
 * apply.  Potts-ON so the coupling-excess (the new physics under a tree change) is exercised.
 *
 * Env: STAT_SEED, STAT_NUM_ITER (default 200000), STAT_BURN_IN (5000), STAT_POTTS=zero, STAT_OUT.
 */
import * as fs from 'fs';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { StateSlot } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { buildClusterContext, partnerOf } from '../cluster/cluster-likelihood';
import { parseBranch } from '../tree';
import { watchParent } from './parent-watchdog';

watchParent();

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]);
  Q.setNegativeDiagonal();
  return Q;
}
const blocky = new BlockyRateMatrix([reversibleBin([0.7, 0.3], 1.2), reversibleBin([0.3, 0.7], 2.5)], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

/** Leaf-name bipartitions induced by internal edges — a branch-length- and node-id-independent
 *  topology signature. */
function topoSig(h: History): string {
  const leafName = h.nodeName?.nodeToName;
  const adj = new Map<number, number[]>();
  for (const bk of h.tree) { const [u, v] = parseBranch(bk); (adj.get(u) ?? adj.set(u, []).get(u)!).push(v); (adj.get(v) ?? adj.set(v, []).get(v)!).push(u); }
  const isLeaf = (n: number) => (adj.get(n)?.length ?? 0) === 1;
  const allLeaves = new Set<string>();
  for (const [n] of adj) if (isLeaf(n)) allLeaves.add(leafName?.get(n) ?? String(n));
  const sides = new Set<string>();
  for (const bk of h.tree) {
    const [u, v] = parseBranch(bk);
    if (isLeaf(u) || isLeaf(v)) continue;
    const seen = new Set<number>([u]); const stack = [v]; const side = new Set<string>();
    while (stack.length) { const w = stack.pop()!; if (seen.has(w)) continue; seen.add(w);
      if (isLeaf(w)) side.add(leafName?.get(w) ?? String(w));
      for (const z of adj.get(w) ?? []) if (!seen.has(z)) stack.push(z); }
    const a = [...side].sort().join(','), b = [...allLeaves].filter(x => !side.has(x)).sort().join(',');
    sides.add(a < b ? `${a}|${b}` : `${b}|${a}`);
  }
  return [...sides].sort().join('  ');
}

/** Deterministic CANONICAL joint state key: topology bipartitions ⊕ canonical column set (the full
 *  alignment, incl internal homology, via columnCoordsKey under the deterministic canonicalisation)
 *  ⊕ the coevolution partition's coupled pairs.  Branch lengths excluded (lumping). */
function canonStateKey(h: History, extra: Map<string, StateSlot>): string {
  const ctx = buildClusterContext(h);
  const cols = ctx.msa.map(c => ctx.colHash.get(c)!).sort();
  const part = (extra.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
  const pairs = new Set<string>();
  for (const [hh, cid] of part) if (cid !== hh) pairs.add(cid);   // cid = sorted(hi:hj)
  // STAT_KEY=coarse: topology ⊕ #columns ⊕ #coupled-pairs (a deterministic LUMPING — DB is preserved
  // under any lumping, so the flux balance still holds, with far fewer states ⇒ higher counts ⇒
  // faster convergence + clearer signal; focuses the test on the topology+partition "new physics").
  if (process.env.STAT_KEY === 'coarse') return `T=${topoSig(h)}||M=${cols.length}||P=${pairs.size}`;
  return `T=${topoSig(h)}||A=${cols.join(',')}||C=${[...pairs].sort().join(';')}`;
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '200000', 10);
  const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260627', 10);
  const OUT = process.env.STAT_OUT;

  // 5-leaf fixture: ≥1 internal NNI edge (P-Q), several reachable topologies, short binary seqs so
  // the (topology, alignment, partition) support is small enough for reliable flux counts.
  const newick = '(((A:0.3,B:0.3)P:0.2,C:0.3)Q:0.2,(D:0.3,E:0.3)R:0.2)S;';
  // STAT_SHORT: 2-char leaves shrink the alignment support so the FINE state key EQUILIBRATES fast
  // (the rigorous fine-resolution closer); default 4-char exercises a larger alignment space.
  const leaves: Record<string, string> = process.env.STAT_SHORT === '1'
    ? { A: '01', B: '10', C: '10', D: '10', E: '01', P: '01', Q: '01', R: '10', S: '01' }
    : { A: '0101', B: '0110', C: '1010', D: '1001', E: '1100', P: '0101', Q: '0101', R: '1010', S: '0101' };
  const h0 = parseTreeAndMSA(newick, new Map(Object.entries(leaves)), bin).history;
  const initH = (process.env.STAT_POTTS === 'zero') ? [[0, 0], [0, 0]] : [[0.9, -0.6], [-0.6, 0.9]];
  const term = columnCRPCap2Prior(base, {
    initH, alphaZ: 0.6, reassignSubsample: 1.0, reassignWeight: 1, pottsSlideWeight: 0, alphaZWeight: 0,
    ...(process.env.STAT_ANNEAL_RUNGS !== undefined ? { annealRungs: parseInt(process.env.STAT_ANNEAL_RUNGS, 10) } : {}),
  });

  // Directed transition counts between distinct canonical states; visit counts per state.
  const trans = new Map<string, number>();              // `${a}→${b}` → count
  const visits = new Map<string, number>();
  let prevKey: string | null = null;
  let samples = 0, accepted = 0, topoAccepted = 0;
  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
    if (acc && mt === 'tkfdpTopology') topoAccepted++;
    if (acc && (mt === 'tkfdpTopology' || mt === 'alignBranch')) accepted++;
    if (iter < BURN_IN) return;
    const key = canonStateKey(h, extra);
    visits.set(key, (visits.get(key) ?? 0) + 1);
    samples++;
    if (prevKey !== null && prevKey !== key) trans.set(`${prevKey}→${key}`, (trans.get(`${prevKey}→${key}`) ?? 0) + 1);
    prevKey = key;
  };

  process.stderr.write(`[topo-flux seed=${SEED}] ${NUM_ITER} iter, burnIn=${BURN_IN}, potts=${process.env.STAT_POTTS ?? 'on'}\n`);
  const startMs = Date.now();
  await runMCMC(h0, {
    seed: SEED, params: base, numIterations: NUM_ITER,
    moveWeights: { tkfdpTopology: 1, alignBranch: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5, strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const totalMs = Date.now() - startMs;

  // Per-pair flux balance over reliable (well-visited-both-ways) ordered pairs.
  // Reliable = both directions seen with enough total mass.  Default 100 so `maxDev` reflects
  // genuinely well-sampled pairs (a low-count pair's |log(n_ab/n_ba)| is dominated by ~sqrt(2/n)
  // noise — a 25-transition pair has a ~0.4-nat noise floor, manufacturing a spurious maxDev).
  const MIN_PAIR = parseInt(process.env.STAT_MIN_PAIR ?? '100', 10);
  const seenPair = new Set<string>();
  let maxDev = 0, reliablePairs = 0, nPairsTested = 0;
  const devs: Array<{ a: string; b: string; nab: number; nba: number; dev: number; noiseSd: number }> = [];
  for (const [k] of trans) {
    const [a, b] = k.split('→');
    const pk = a < b ? `${a}→${b}` : `${b}→${a}`;
    if (seenPair.has(pk)) continue;
    seenPair.add(pk);
    const nab = trans.get(`${a}→${b}`) ?? 0;
    const nba = trans.get(`${b}→${a}`) ?? 0;
    nPairsTested++;
    if (nab + nba < MIN_PAIR || nab === 0 || nba === 0) continue;
    reliablePairs++;
    const dev = Math.abs(Math.log(nab / nba));
    devs.push({ a, b, nab, nba, dev, noiseSd: Math.sqrt(1 / nab + 1 / nba) });   // naive per-pair SD
    maxDev = Math.max(maxDev, dev);
  }
  devs.sort((x, y) => y.dev - x.dev);
  // Worst pair as a multiple of its (naive, autocorr-unadjusted) noise SD — a real fixed bias grows
  // this with N, noise does not.  (Naive SD under-counts autocorrelation, so this OVER-states z.)
  const maxZ = Math.max(0, ...devs.map(d => d.dev / Math.max(d.noiseSd, 1e-9)));

  process.stderr.write(`[topo-flux seed=${SEED}] done ${totalMs}ms, samples=${samples}, |states|=${visits.size}, ` +
    `topoAccept=${(topoAccepted * 100 / NUM_ITER).toFixed(2)}%, reliablePairs=${reliablePairs}, maxDev=${maxDev.toFixed(3)}, maxZ=${maxZ.toFixed(2)}\n`);
  for (const d of devs.slice(0, 12)) process.stderr.write(`  |log| ${d.dev.toFixed(3)} (z=${(d.dev / d.noiseSd).toFixed(2)})  N(i→j)=${d.nab} N(j→i)=${d.nba}\n`);

  const out = JSON.stringify({
    seed: SEED, numIter: NUM_ITER, burnIn: BURN_IN, potts: process.env.STAT_POTTS ?? 'on',
    samples, statesVisited: visits.size, topoAcceptPct: topoAccepted * 100 / NUM_ITER,
    nPairsTested, reliablePairs, minPair: MIN_PAIR, maxDev, maxZ, totalMs,
    topDevs: devs.slice(0, 12),
  });
  if (OUT) fs.writeFileSync(OUT, out);
  else process.stdout.write('---TOPO-FLUX-RESULT--- ' + out + '\n');
}
main().catch((e) => { console.error(e); process.exit(1); });
