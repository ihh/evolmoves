/** Per-move acceptance + repair-decline rates for the TKF-DP column-changing chain
 *  (the bimodal H≡0 fixture of the DB gate).  Answers "what fraction of each move type
 *  is accepted, and how much of the rejection is the honest cap-2 decline". */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { StateSlot } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';

const bin: Alphabet = ['0', '1'];
function rev(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal(); return Q;
}
const blocky = new BlockyRateMatrix([rev([0.7, 0.3], 1.2), rev([0.3, 0.7], 2.5)], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.10, mu: 0.13, r: 0.4 } };

async function main() {
  const N = parseInt(process.env.N ?? '40000', 10);
  const potts = process.env.HNZ === '1' ? [[0.9, -0.6], [-0.6, 0.9]] : [[0, 0], [0, 0]];
  const h0 = parseTreeAndMSA('((A:0.30,B:0.30)P:0.20,C:0.30)R;',
    new Map([['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****']]), bin).history;
  const alphaZ = parseFloat(process.env.ALPHAZ ?? '0.6');
  const term = columnCRPCap2Prior(base, { initH: potts, alphaZ, reassignSubsample: 1.0, reassignWeight: 1, pottsSlideWeight: 0, alphaZWeight: 0 });

  const prop = new Map<string, number>(), acc = new Map<string, number>();
  const onSampleState = (_h: History, _e: Map<string, StateSlot>, _i: number, mt: MoveType, a: boolean) => {
    prop.set(mt, (prop.get(mt) ?? 0) + 1);
    if (a) acc.set(mt, (acc.get(mt) ?? 0) + 1);
  };
  process.env.TKFDP_DECLINE_COUNT = '1';
  (globalThis as Record<string, unknown>).__decline = 0;
  await runMCMC(h0, {
    seed: 7, params: base, numIterations: N,
    moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1 } as never,
    bandWidth: Infinity, subtreeExpansionProb: 0.5, strictMoves: true, priorTerms: [term],
    onSampleState, skipSampledHistoriesStorage: true,
  });
  const decline = (globalThis as Record<string, unknown>).__decline as number;
  process.stderr.write(`\nH${process.env.HNZ === '1' ? '≠0' : '≡0'}  N=${N}  α_z=${alphaZ}  (full envelope)\n`);
  let totalAlignProp = 0, totalAlignAcc = 0;
  for (const mt of ['alignBranch', 'alignNode', 'alignSubtree', 'cluster.reassignColumns']) {
    const p = prop.get(mt) ?? 0, ac = acc.get(mt) ?? 0;
    if (p === 0) continue;
    process.stderr.write(`  ${mt.padEnd(26)} proposed=${String(p).padStart(6)}  accepted=${String(ac).padStart(6)}  rate=${(100 * ac / p).toFixed(1)}%\n`);
    if (mt !== 'cluster.reassignColumns') { totalAlignProp += p; totalAlignAcc += ac; }
  }
  process.stderr.write(`  ${'ALL align (combined)'.padEnd(26)} proposed=${String(totalAlignProp).padStart(6)}  accepted=${String(totalAlignAcc).padStart(6)}  rate=${(100 * totalAlignAcc / totalAlignProp).toFixed(1)}%\n`);
  process.stderr.write(`  repair cap-2 DECLINES: ${decline}  (= ${(100 * decline / totalAlignProp).toFixed(1)}% of align proposals → forced reject)\n`);
}
main().catch((e) => { console.error(e); process.exit(1); });
