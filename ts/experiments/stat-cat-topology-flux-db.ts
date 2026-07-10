/**
 * CAT TOPOLOGY co-sampling DETAILED-BALANCE gate (flux / reversibility) — `\secref{cat-topology}`.
 *
 * The CAT analogue of `stat-tkfdp-topology-flux-db.ts` (the born-only repair, minus coupling).  The
 * `tkfdpTopology` move samples the TREE jointly with the alignment and the per-column CAT class
 * assignment: a symmetric NNI + decoupled realign routed through the CAT born-only column repair
 * (`catColumnChangingRepair`).  Because the move resamples branch lengths continuously (it routes
 * through PruneGraftAlign), each accepted state has fresh lengths and is never revisited, so there is
 * no exact-oracle power (as for TKF-DP topology — decided with IHH); we validate by REVERSIBILITY,
 * the method that DB-validated PG/NNI: bin the trajectory by a deterministic CANONICAL joint state key
 * (topology bipartitions ⊕ canonical column set ⊕ CAT class partition; branch lengths excluded — a
 * lumping, under which detailed balance is preserved) and check per-pair flux balance
 * `N(i→j) ≈ N(j→i)`.  A wrong cross-topology accept ratio (a born-seat that mishandles the re-keying,
 * or a broken reverse density) breaks reversibility and pins a well-sampled pair's |log(N_ij/N_ji)|
 * far from 0.  The exact reverse-density identity (`cat-repair.test.ts`, the topology cases) is the
 * PRIMARY proof; this is the statistical backstop.
 *
 * Env: STAT_SEED, STAT_NUM_ITER (default 200000), STAT_BURN_IN (5000), STAT_MIN_PAIR (100), STAT_OUT.
 */
import * as fs from 'fs';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { StateSlot } from '../priors';
import { catPoissonPrior, readCatClass } from '../cluster/cat';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { parseBranch } from '../tree';
import { watchParent } from './parent-watchdog';

watchParent();

const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
  const map = createDummyAlphabetMapping(dna);
  const eqm = [0.4, 0.3, 0.2, 0.1];
  const Q = new DenseRateMatrix(map, eqm);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
  Q.setNegativeDiagonal();
  return { sub: Q, indel: { lambda: 0.08, mu: 0.11, r: 0.4 } };
}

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

/** Deterministic CANONICAL joint state key: topology bipartitions ⊕ canonical column set ⊕ the CAT
 *  class PARTITION (groups of coord-keys by shared class).  Branch lengths excluded (lumping). */
function canonStateKey(h: History, extra: Map<string, StateSlot>): string {
  const ctx = buildClusterContext(h);
  const cols = ctx.msa.map(c => ctx.colHash.get(c)!).sort();
  const cc = readCatClass(extra);
  // Class labels are arbitrary integers; canonicalise the PARTITION (sorted groups of coord-keys).
  const byClass = new Map<number, string[]>();
  for (const c of cols) { const cid = cc.get(c) ?? 0; (byClass.get(cid) ?? byClass.set(cid, []).get(cid)!).push(c); }
  const groups = [...byClass.values()].map(g => g.sort().join('.')).sort();
  return `T=${topoSig(h)}||A=${cols.join(',')}||Z=${groups.join(';')}`;
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '200000', 10);
  const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
  const SEED = parseInt(process.env.STAT_SEED ?? '20260710', 10);
  const OUT = process.env.STAT_OUT;
  const base = dnaBase();

  // 4-leaf fixture with a real internal NNI edge and a length-varying indel (B is shorter) so both the
  // topology AND the born/destroyed columns exercise the repair.  Short DNA leaves keep the joint
  // (topology, alignment, partition) support small enough for reliable flux counts.
  const newick = '((A:0.4,B:0.5)P:0.3,(C:0.6,D:0.5)Q:0.2)R;';
  const leaves: Record<string, string> = { A: 'acg', B: 'ac', C: 'acg', D: 'agg', P: '***', Q: '***', R: '***' };
  const h0 = parseTreeAndMSA(newick, new Map(Object.entries(leaves)), dna).history;
  // α held FIXED so the (topology⊕alignment⊕partition) lumping is a clean discrete target; the class
  // reassignment + profile moves keep the partition + profiles mixing.
  const term = catPoissonPrior(base, { alphaZ: 0.9, dirichletConc: 1, alphaWeight: 0, profileKappa: 300 });

  const trans = new Map<string, number>();
  const visits = new Map<string, number>();
  let prevKey: string | null = null;
  let samples = 0, topoAccepted = 0;
  const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
    if (acc && mt === 'tkfdpTopology') topoAccepted++;
    if (iter < BURN_IN) return;
    const key = canonStateKey(h, extra);
    visits.set(key, (visits.get(key) ?? 0) + 1);
    samples++;
    if (prevKey !== null && prevKey !== key) trans.set(`${prevKey}→${key}`, (trans.get(`${prevKey}→${key}`) ?? 0) + 1);
    prevKey = key;
  };

  process.stderr.write(`[cat-topo-flux seed=${SEED}] ${NUM_ITER} iter, burnIn=${BURN_IN}\n`);
  const startMs = Date.now();
  await runMCMC(h0, {
    seed: SEED, params: base, numIterations: NUM_ITER,
    // Topology + alignment + partition all co-sampled: tkfdpTopology (the repair-routed NNI) + alignBranch
    // (born-only-repair alignment move) + the CAT class-reassignment operator.
    moveWeights: { tkfdpTopology: 1, alignBranch: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5, strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const totalMs = Date.now() - startMs;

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
    devs.push({ a, b, nab, nba, dev, noiseSd: Math.sqrt(1 / nab + 1 / nba) });
    maxDev = Math.max(maxDev, dev);
  }
  devs.sort((x, y) => y.dev - x.dev);
  const maxZ = Math.max(0, ...devs.map(d => d.dev / Math.max(d.noiseSd, 1e-9)));

  process.stderr.write(`[cat-topo-flux seed=${SEED}] done ${totalMs}ms, samples=${samples}, |states|=${visits.size}, ` +
    `topoAccept=${(topoAccepted * 100 / NUM_ITER).toFixed(2)}%, reliablePairs=${reliablePairs}, maxDev=${maxDev.toFixed(3)}, maxZ=${maxZ.toFixed(2)}\n`);
  for (const d of devs.slice(0, 12)) process.stderr.write(`  |log| ${d.dev.toFixed(3)} (z=${(d.dev / d.noiseSd).toFixed(2)})  N(i→j)=${d.nab} N(j→i)=${d.nba}\n`);

  const out = JSON.stringify({
    seed: SEED, numIter: NUM_ITER, burnIn: BURN_IN,
    samples, statesVisited: visits.size, topoAcceptPct: topoAccepted * 100 / NUM_ITER,
    nPairsTested, reliablePairs, minPair: MIN_PAIR, maxDev, maxZ, totalMs,
    topDevs: devs.slice(0, 12),
  });
  if (OUT) fs.writeFileSync(OUT, out);
  else process.stdout.write('---CAT-TOPO-FLUX-RESULT--- ' + out + '\n');
}
main().catch((e) => { console.error(e); process.exit(1); });
