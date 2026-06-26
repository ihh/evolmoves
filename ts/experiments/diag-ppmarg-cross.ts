/** Check the factorable-null reduction pPmarg(i,j) == pSmarg(i)+pSmarg(j) at H≡0 for
 *  EVERY column pair of the bimodal fixture (same- AND cross-presence).  A non-zero
 *  residual on any pair makes the H≡0 target asymmetric across pairings ⇒ the symmetric
 *  reassign sweep mismatches it (the reassign-only H≡0 DB violation). */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { pSmarg, pPmarg } from '../cluster/pair-marginal';
import { ColumnNodes, ColumnResidues, MSAColumn } from '../msa';

const bin: Alphabet = ['0', '1'];
function rev(pi: number[], rho: number): DenseRateMatrix { const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi); Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal(); return Q; }
const blocky = new BlockyRateMatrix([rev([0.7, 0.3], 1.2), rev([0.3, 0.7], 2.5)], [0.5, 0.5]);

const h = parseTreeAndMSA('((A:0.30,B:0.30)P:0.20,C:0.30)R;', new Map([['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****']]), bin).history;
const ctx = buildClusterContext(h);
const H0 = [[0, 0], [0, 0]];
const presKey = (c: MSAColumn) => Array.from(ColumnNodes(c)).sort((a, b) => a - b).join(',');
const cols: MSAColumn[] = ctx.msa;
const pS = cols.map((c) => pSmarg(h, ctx.root, c, blocky));
cols.forEach((c, i) => process.stderr.write(`col${i}: presence=[${presKey(c)}] res={${[...ColumnResidues(c, h.seqs).entries()].map(([n, r]) => `${n}:${r}`).join(',')}} pSmarg=${pS[i].toFixed(6)}\n`));
process.stderr.write('\nfactorable-null residual r = pPmarg(i,j) − pSmarg(i) − pSmarg(j) at H≡0 (should be 0):\n');
let maxDev = 0;
for (let i = 0; i < cols.length; i++) for (let j = i + 1; j < cols.length; j++) {
  const pp = pPmarg(h, ctx.root, cols[i], cols[j], blocky, H0);
  const r = pp - pS[i] - pS[j];
  const cross = presKey(cols[i]) !== presKey(cols[j]);
  maxDev = Math.max(maxDev, Math.abs(r));
  process.stderr.write(`  (col${i},col${j}) ${cross ? 'CROSS' : 'same '}-pres: pPmarg=${pp.toFixed(6)}  r=${r.toExponential(3)} ${Math.abs(r) > 1e-6 ? '*** NONZERO ***' : ''}\n`);
}
process.stdout.write('---STAT-RESULT--- ' + JSON.stringify({ maxDev }) + '\n');
