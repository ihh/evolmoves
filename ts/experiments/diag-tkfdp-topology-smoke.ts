/**
 * #230 smoke — does `tkfdpTopology` fire, accept, and actually change the TREE on a small TKF-DP
 * chain?  Not a DB gate (that is the exact-oracle harness); just a liveness + topology-mobility +
 * no-throw check before the full gate.  Reports accept rate + number of distinct unrooted topologies
 * visited (must be ≥2 for the move to be doing anything).
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { StateSlot } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseBranch } from '../tree';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]);
  Q.setNegativeDiagonal();
  return Q;
}
const blocky = new BlockyRateMatrix([reversibleBin([0.7, 0.3], 1.2), reversibleBin([0.3, 0.7], 2.5)], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

/** Unrooted-topology signature: the set of leaf-name bipartitions induced by internal edges. */
function topoSig(h: History): string {
  const leafName = h.nodeName?.nodeToName;
  const adj = new Map<number, number[]>();
  for (const bk of h.tree) { const [u, v] = parseBranch(bk); (adj.get(u) ?? adj.set(u, []).get(u)!).push(v); (adj.get(v) ?? adj.set(v, []).get(v)!).push(u); }
  const isLeaf = (n: number) => (adj.get(n)?.length ?? 0) === 1;
  const allLeaves = new Set<string>();
  for (const [n] of adj) if (isLeaf(n)) allLeaves.add(leafName?.get(n) ?? String(n));
  const sides: string[] = [];
  for (const bk of h.tree) {
    const [u, v] = parseBranch(bk);
    if (isLeaf(u) || isLeaf(v)) continue;                 // internal edges only
    // leaves reachable from v without crossing (u,v)
    const seen = new Set<number>([u]); const stack = [v]; const side = new Set<string>();
    while (stack.length) { const w = stack.pop()!; if (seen.has(w)) continue; seen.add(w);
      if (isLeaf(w)) side.add(leafName?.get(w) ?? String(w));
      for (const z of adj.get(w) ?? []) if (!seen.has(z)) stack.push(z); }
    const other = [...allLeaves].filter(x => !side.has(x));
    const a = [...side].sort().join(','), b = other.sort().join(',');
    sides.push(a < b ? `${a}|${b}` : `${b}|${a}`);
  }
  return sides.sort().join('  ');
}

async function main() {
  const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '4000', 10);
  const newick = '(((A:0.3,B:0.3)P:0.2,C:0.3)Q:0.2,(D:0.3,E:0.3)R:0.2)S;';
  const h0 = parseTreeAndMSA(newick, new Map([
    ['A', '0101'], ['B', '0110'], ['C', '1010'], ['D', '1001'], ['E', '1100'],
    ['P', '0101'], ['Q', '0101'], ['R', '1010'], ['S', '0101'],
  ]), bin).history;
  const term = columnCRPCap2Prior(base, { initH: [[0.9, -0.6], [-0.6, 0.9]], alphaZ: 0.6, reassignSubsample: 1.0, reassignWeight: 1, pottsSlideWeight: 0, alphaZWeight: 0 });

  const topos = new Map<string, number>();
  let accepted = 0;
  const onSampleState = (h: History, _e: Map<string, StateSlot>, _it: number, mt: MoveType, acc: boolean) => {
    if (mt === 'tkfdpTopology' && acc) accepted++;
    const s = topoSig(h);
    topos.set(s, (topos.get(s) ?? 0) + 1);
  };
  await runMCMC(h0, {
    seed: 12345, params: base, numIterations: NUM_ITER,
    moveWeights: { tkfdpTopology: 1, alignBranch: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5, strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  process.stdout.write(`iters=${NUM_ITER}  tkfdpTopology accepts=${accepted}  distinct topologies=${topos.size}\n`);
  for (const [s, n] of [...topos].sort((a, b) => b[1] - a[1])) process.stdout.write(`  ${n.toString().padStart(6)}  ${s}\n`);
}
main().catch((e) => { console.error(e); process.exit(1); });
