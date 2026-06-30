/**
 * F1.6 — `leafAnnotations` must survive the History-mutating ops (and thus every topology/alignment
 * move), or a consumer that reads it mid-chain (the trait CTMC, MASCO) breaks the moment a move
 * reconstructs the History.  The ops carry it through `MakeSubtree` (filter) + `AddBranch` (union);
 * `DeleteBranch`/`SplitBranch`/`MergeBranches` compose those.
 */
import { parseTreeAndMSA, DeleteBranch, AddBranch, History } from '../history';
import { Node, makeBranchKey } from '../tree';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { traitCTMCTerm } from '../phylogeo/trait-ctmc';
import { runMCMC } from '../mcmc-runner';

const ALPH = '01'.split('') as Alphabet;
function sub2(): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(ALPH), [0.5, 0.5]);
  Q.setRate(0, 1, 0.5); Q.setRate(1, 0, 0.5); Q.setNegativeDiagonal();
  return Q;
}
const base: TKF92Params = { sub: sub2(), indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };

describe('leafAnnotations persistence through History ops + moves', () => {
  test('DeleteBranch splits + AddBranch re-unions leafAnnotations', () => {
    const { history } = parseTreeAndMSA('((B:0.5,C:0.4)I:0.3,A:0.6)R;', new Map(Object.entries({ A: '0', B: '1', C: '0', I: '*', R: '*' })) as never, ALPH);
    const nm = history.nodeName!.nameToNode;
    const A = nm.get('A')!, B = nm.get('B')!, C = nm.get('C')!, R = nm.get('R')!;
    const h: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', new Map<Node, unknown>([[A, 'dA'], [B, 'dB'], [C, 'dC']])]]) };

    const [hR, hA, len, aln] = DeleteBranch(R, A, h);   // split off leaf A
    const laA = hA.leafAnnotations!.get('phylogeography.deme')!, laR = hR.leafAnnotations!.get('phylogeography.deme')!;
    expect(laA.get(A)).toBe('dA'); expect(laA.has(B)).toBe(false);   // A's half: only A
    expect(laR.get(B)).toBe('dB'); expect(laR.get(C)).toBe('dC'); expect(laR.has(A)).toBe(false);

    const h2 = AddBranch(R, A, hR, hA, len, aln);        // reattach
    const la = h2.leafAnnotations!.get('phylogeography.deme')!;
    expect(la.get(A)).toBe('dA'); expect(la.get(B)).toBe('dB'); expect(la.get(C)).toBe('dC');   // full set restored
  });

  test('a chain with topology + alignment moves keeps leafAnnotations (trait factor never starves)', async () => {
    // 4-leaf, multi-column MSA (so alignment moves are non-trivial) + demes.
    const rows = { A: '0101', B: '01--', C: '0-01', D: '--01', I: '****', J: '****', R: '****' };
    const { history } = parseTreeAndMSA('(((A:0.2,B:0.25)I:0.15,C:0.3)J:0.18,D:0.28)R;', new Map(Object.entries(rows)) as never, ALPH);
    const nm = history.nodeName!.nameToNode;
    const demes = new Map<Node, unknown>([[nm.get('A')!, 'd0'], [nm.get('B')!, 'd1'], [nm.get('C')!, 'd0'], [nm.get('D')!, 'd1']]);
    const h0: History = { ...history, leafAnnotations: new Map([['phylogeography.deme', demes]]) };
    const term = traitCTMCTerm({ states: ['d0', 'd1'] });

    // strictMoves:true ⇒ a starved trait factor (leafAnnotations dropped by a move) THROWS and fails.
    let sawAnnotations = false;
    await runMCMC(h0, {
      seed: 7, params: base, numIterations: 250,
      moveWeights: { alignSubtree: 1, pruneGraftAlign: 1, alignBranch: 1 } as never,
      bandWidth: Infinity, subtreeExpansionProb: 0.5, strictMoves: true, priorTerms: [term],
      skipSampledHistoriesStorage: true,
      onSampleState: (h: History) => { if (h.leafAnnotations?.get('phylogeography.deme')?.size === 4) sawAnnotations = true; },
    } as never);
    expect(sawAnnotations).toBe(true);   // post-move histories still carry all 4 leaves' demes
  }, 60000);
});
