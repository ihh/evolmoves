/**
 * Regression for the envelope-membership guard in logAlignNodesProb (#229).
 *
 * The reverse alignment density is pathprob(phi)/forwardlikelihood(F) with F summed over a CONFINING
 * envelope (local env-coords OR finite band).  When the matched-reverse OLD path exits that envelope,
 * the bare formula returns weight > Z_box — a POSITIVE log-density (probability > 1), which is
 * mathematically impossible for a normalized proposal and breaks detailed balance.  The guard returns
 * -Infinity (density 0) in that case, per spec main.tex L1775-1777.
 *
 * Model-free invariant tested on the PRODUCTION path: across a real AlignSubtree chain under a
 * confining envelope, NO proposal's forward OR reverse alignment log-density may exceed 0.  Pre-fix,
 * ~4-8% of reverse densities were positive; post-fix, none are.  Checked for BOTH a local envelope
 * (every realign move that uses env-coords) and a finite band (the PGA/PG/reattachMTM path), since one
 * guard in logAlignNodesProb covers all of them.
 */
import { runMCMC, MCMCConfig, MoveType } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { uniformAdmissibleProposeEnvCoords, uniformAdmissibleLogEnvCoordsProposalProb } from '../envelope';

const bin: Alphabet = ['0', '1'];
function reversibleBin(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: reversibleBin([0.55, 0.45], 1.3), indel: { lambda: 0.35, mu: 0.40, r: 0.5 } };
const seqs = new Map<string, string>([['A', '011110'], ['B', '011--0'], ['C', '011--0'], ['P', '******'], ['R', '******']]);
const newick = '((A:0.5,B:0.5)P:0.3,C:0.5)R;';

type Bd = { sumLog_h_1_align?: number; sumLog_h_2_align?: number; sumLog_h_1?: number };

async function countPositive(local: boolean): Promise<{ checked: number; fwdPos: number; revPos: number; maxPos: number }> {
  const history = parseTreeAndMSA(newick, seqs as never, bin).history;
  let checked = 0, fwdPos = 0, revPos = 0, maxPos = -Infinity;
  const config: MCMCConfig = {
    seed: 4242, params: base, numIterations: 8000, subtreeExpansionProb: 0.5,
    bandWidth: local ? Infinity : 3,        // local: confine via env-coords; banded: confine via finite band
    strictMoves: true, priorTerms: [], moveWeights: { alignSubtree: 1 } as MCMCConfig['moveWeights'],
    skipSampledHistoriesStorage: true,
    ...(local ? {
      proposeEnvCoords: uniformAdmissibleProposeEnvCoords,
      logEnvCoordsProposalProb: uniformAdmissibleLogEnvCoordsProposalProb,
    } : {}),
    onProposal: (_a: History, hprop: History | undefined, _it: number, _mt: MoveType, _acc: boolean, bd?: unknown) => {
      if (!hprop || !bd) return;
      const b = bd as Bd; if (b.sumLog_h_1 === undefined) return;
      checked++;
      const h1 = b.sumLog_h_1_align ?? 0, h2 = b.sumLog_h_2_align ?? 0;
      if (h1 > 1e-9) { fwdPos++; maxPos = Math.max(maxPos, h1); }
      if (h2 > 1e-9) { revPos++; maxPos = Math.max(maxPos, h2); }
    },
  };
  await runMCMC(history, config);
  return { checked, fwdPos, revPos, maxPos };
}

describe('logAlignNodesProb envelope-membership guard (#229)', () => {
  it('LOCAL envelope: no proposal has a positive alignment log-density', async () => {
    const r = await countPositive(true);
    expect(r.checked).toBeGreaterThan(500);   // not vacuous
    expect(r.fwdPos).toBe(0);
    expect(r.revPos).toBe(0);                  // pre-fix this was ~4-8%
  });

  it('BANDED envelope (finite band, the PGA/PG/reattachMTM path): no positive alignment log-density', async () => {
    const r = await countPositive(false);
    expect(r.checked).toBeGreaterThan(500);
    expect(r.fwdPos).toBe(0);
    expect(r.revPos).toBe(0);
  });
});
