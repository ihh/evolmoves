/**
 * DP-6a end-to-end (fast smoke) — the column-changing repair PLUMBING
 * (LaTeX `\secref{tkfdp-column-changing}`).
 *
 * A TKF-DP chain with `alignBranch` LIVE realigns the alignment scored DECOUPLED
 * (cluster overrides stripped ⇒ ordinary singleton Felsenstein `ℓ_sing`, so the
 * realign never touches a coupled — possibly transiently orphaned — partition, which
 * would otherwise throw in `clusterFactorDecomposition`), then REPAIRS the partition
 * via `onHistoryProposed` (repairBookkeeping: re-seat the changed columns from the
 * cap-2 CRP conditional) and folds in the repair Hastings term on the patched extra.
 *
 * This gates the PLUMBING: the move runs end to end, fires and accepts, and — under
 * `strictMoves: true` — any invalid repaired partition (orphan / dead reference /
 * cross-presence pair) would throw downstream (in the next realign's
 * `clusterFactorDecomposition`, the reassign sweep, or the prior eval) and fail the
 * test.  The rigorous joint (alignment, partition) detailed-balance gate vs an
 * enumerated/independent reference is a separate increment (DP-6a 4/n).
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}
const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.5, 0.5]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.08, mu: 0.10, r: 0.4 } };

// 3 leaves, 6 gap-free columns to start; alignBranch (full envelope) introduces
// indels during the run, so columns die/are born and the repair fires with possibly
// several presence classes.  '*' internal rows = present-unknown (single class start).
const seqs = new Map<string, string>([
  ['A', 'ACGTAC'], ['B', 'ACGTAA'], ['C', 'AGGTAC'],
  ['X', '******'], ['Y', '******'],
]);
const history = parseTreeAndMSA('((A:0.25,B:0.30)X:0.20,C:0.28)Y;', seqs as never, dna).history;
// Non-zero Potts coupling (k = alphabet size = 4), so coevolving pairs are favoured
// and the repair's coupling-excess correction is actually exercised.
const initH = [[0.6, -0.8, 0.3, 0.0], [-0.8, 0.5, 0.0, 0.7], [0.3, 0.0, 0.4, -0.6], [0.0, 0.7, -0.6, 0.5]];

describe('TKF-DP column-changing repair (DP-6a, end-to-end smoke)', () => {
  test('alignBranch realigns + repairs the partition end-to-end with no orphan throw', async () => {
    const term = columnCRPCap2Prior(base, { initH, alphaZ: 1.4, reassignSubsample: 1.0, reassignWeight: 1 });
    const config: MCMCConfig = {
      seed: 11,
      params: base,
      numIterations: 120,
      subtreeExpansionProb: 0.5,
      bandWidth: Infinity,            // full envelope: the realign can move every column
      strictMoves: true,              // any kernel throw (e.g. orphaned partition) FAILS the test
      priorTerms: [term],
      // Only alignBranch among the built-ins (everything else defaults to 0 ⇒ no
      // topology move fires the reattachMTM repair guard); the term's own operators
      // (reassign / pottsSlide / alphaZ) run at their registered weights.
      moveWeights: { alignBranch: 3 } as MCMCConfig['moveWeights'],
    };
    // strictMoves:true ⇒ any kernel error (e.g. an orphaned/cross-presence repaired
    // partition surfacing in a later realign's clusterFactorDecomposition, the reassign
    // sweep, or the prior eval) RE-THROWS and fails the test, so reaching the assertions
    // means every repaired partition stayed well-typed across all 120 iterations.
    const result = await runMCMC(history, config);
    expect(result.acceptanceCounts.alignBranch.proposed).toBeGreaterThan(0);
    expect(result.acceptanceCounts.alignBranch.accepted).toBeGreaterThan(0);
  });
});
