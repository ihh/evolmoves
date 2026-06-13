// Regression: a warm-start (or any Stockholm) in which an internal node is absent
// from every MSA column — a legitimate ZERO-LENGTH ancestral sequence — must parse
// to a *valid* History and yield a *finite* likelihood, NOT crash with a NaN deep
// in the gap-probability hypergeometric.
//
// Context: the FSA `init` warm-start writes Fitch-absent ancestors as all-gap rows.
// `MSALengths` only records nodes present in >=1 column, so those nodes used to get
// no `seqLen` entry; `logPairAlignGapProb` then read `seqLen.get(n)! = undefined`,
// computed `undefined - k = NaN`, and `logHypergeom2F1` threw
// "a and b must be non-positive integers (got ..., b=NaN, ...)".  This bit every
// BAliBASE family with n>=20 (more internal nodes => higher chance >=1 is all-absent)
// at the initial likelihood eval, before any sampling.
//
// Two guarantees pinned here:
//  (1) parseStockholm completes seqLen (absent node -> length 0) and keeps `seqs`
//      to exactly the leaf set, so the parsed history is valid and the likelihood
//      is finite (zero-length sequences take the i===0 / j===0 branch of logGapProb).
//  (2) a genuinely undefined/NaN length throws a CLEAR error well before the
//      hypergeometric (the logGapProb input guard), naming the bad gap counts.

import { parseStockholm, isValidHistory } from '../history';
import { makeTKFLogLikelihood } from '../mcmc';
import { GetTreeNodes, Children } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { TKF92Params } from '../tkf';

const ALPH = ['a', 'c', 'g', 't'];

function dnaParams(): TKF92Params {
  return { sub: new DenseRateMatrix(createDummyAlphabetMapping(ALPH)), indel: { lambda: 0.01, mu: 0.011, r: 0.5 } };
}

// 2 leaves + a root ancestor that is absent in EVERY column (all-gap row) -> length 0.
const STK_ZERO_ANC = `# STOCKHOLM 1.0
#=GF NH (l1:0.2,l2:0.2)anc:0.1;
l1   acgt
l2   acgt
anc  ----
//
`;

describe('zero-length ancestor (Fitch-absent warm-start node)', () => {
  it('parses to a VALID history: seqLen=0 for the absent ancestor, seqs=leaves only', () => {
    const { history } = parseStockholm(STK_ZERO_ANC, ALPH);
    const anc = history.nodeName.nameToNode.get('anc')!;
    const l1 = history.nodeName.nameToNode.get('l1')!;
    const l2 = history.nodeName.nameToNode.get('l2')!;

    // every tree node has a length; the all-absent ancestor is length 0 (not missing)
    for (const n of GetTreeNodes(history.tree)) expect(history.seqLen.has(n)).toBe(true);
    expect(history.seqLen.get(anc)).toBe(0);
    expect(history.seqLen.get(l1)).toBe(4);

    // seqs holds exactly the leaves; the all-gap ancestral row did NOT leak in
    expect(new Set(history.seqs.keys())).toEqual(new Set([l1, l2]));
    expect(Children(anc, history.tree, anc).length).toBe(2); // anc is internal (the root)

    expect(isValidHistory(history)).toBe(true);
  });

  it('yields a FINITE likelihood (no NaN crash in the gap-prob hypergeometric)', async () => {
    const { history } = parseStockholm(STK_ZERO_ANC, ALPH);
    const logL = await makeTKFLogLikelihood(dnaParams())(history);
    expect(Number.isFinite(logL)).toBe(true);
  });

  it('THROWS clearly (well before the hypergeometric) when a length is genuinely undefined', async () => {
    const { history } = parseStockholm(STK_ZERO_ANC, ALPH);
    const anc = history.nodeName.nameToNode.get('anc')!;
    history.seqLen.delete(anc); // simulate the original bug: a missing seqLen entry
    await expect(makeTKFLogLikelihood(dnaParams())(history)).rejects.toThrow(/non-negative integers/);
  });
});
