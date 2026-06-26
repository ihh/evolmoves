/**
 * #222 — TKF-DP (cap-2 coevolution) composes cleanly with MixFrag (fragment-mixture indel).
 *
 * The two plugins override ORTHOGONAL halves of the likelihood:
 *   - TKF-DP (`columnCRPCap2Prior`) owns the `substitution-felsenstein` factor (the per-column
 *     Felsenstein substitution likelihood, with coupled-pair Potts coupling), and `coupling-excess`.
 *   - MixFrag (`mixfragIndelTarget`) owns the `indel-pairhmm` factor (the indel pair-HMM gap score).
 * Distinct factor keys ⇒ the combined target is exactly (TKF-DP's logSub) + (MixFrag's logIndel);
 * neither interferes with the other.  The framework therefore accepts both terms together (no
 * factor-ownership clash, no move-weight clash), and the combined scorer applies both overrides.
 *
 * The CLI USED to forbid `--sample-tkfdp` together with `--mixfrag`/`--sample-mixfrag` (a guard that
 * wrongly listed MixFrag among the substitution-factor owners).  This test pins that they compose;
 * the guard now only excludes the genuine substitution-factor owners (`--gtr`, `--sample-cmixture`).
 */
import { parseTreeAndMSA } from '../history';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { makeTargetLogLikelihoodComponents } from '../mcmc';
import {
  emptyExtraState, collectLikelihoodFactorOverrides,
  validateLikelihoodOverrideOwnership, validateMoveWeightOverrideOwnership,
} from '../priors';
import { seededRNG } from '../rng';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import { mixfragIndelTarget } from '../substmodels/mixfrag';
import { buildClusterContext, pairClusterId } from '../cluster/cluster-likelihood';

const dna: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleDNA(pi: number[], rho: number[][]): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(dna), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho[i][j] * pi[j]);
  Q.setNegativeDiagonal();
  return Q;
}

// 2-class profile mixture (TKF-DP requires a BlockyRateMatrix base) + a gappy-free 4-leaf fixture
// (mirrors column-crp.test.ts — known to make a coupled pair move the substitution override).
const Q0 = reversibleDNA([0.15, 0.30, 0.35, 0.20], [[0, 2.5, 0.6, 0.9], [2.5, 0, 1.1, 4.0], [0.6, 1.1, 0, 0.7], [0.9, 4.0, 0.7, 0]]);
const Q1 = reversibleDNA([0.30, 0.20, 0.25, 0.25], [[0, 1.0, 3.0, 0.5], [1.0, 0, 0.8, 2.2], [3.0, 0.8, 0, 1.4], [0.5, 2.2, 1.4, 0]]);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.4, 0.6]);
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const L = 24;
const seqs = new Map<string, string>([
  ['A', 'ACGTACGTACGTACGTACGTACGT'], ['B', 'ACGTACGTACGTACGAACGTACGT'],
  ['C', 'ACGTTCGTACGTACGTACCTACGT'], ['D', 'ACGTACGAACGTACGTACGTAGGT'],
  ['X', '*'.repeat(L)], ['Y', '*'.repeat(L)], ['Z', '*'.repeat(L)],
]);
const history = parseTreeAndMSA('((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.35)Y:0.2)Z;', seqs as never, dna).history;

// Non-zero Potts H ⇒ a coupled pair genuinely moves the substitution override.
const initH = [[0, -1.5, 0, 0], [-1.5, 0, 0, 0], [0, 0, 0, 0.8], [0, 0, 0.8, 0]];
// F=2 with DISTINCT extensions ⇒ the indel mixture is genuinely ≠ base TKF92 (r=0.3).
const mixture = { exts: [0.20, 0.65], weights: [0.5, 0.5] };

describe('TKF-DP × MixFrag compose cleanly (#222)', () => {
  it('the framework accepts both terms (distinct factor keys, no move-weight clash)', () => {
    const tkfdp = columnCRPCap2Prior(base, { initH });
    const mix = mixfragIndelTarget({ mixture });
    expect(() => validateLikelihoodOverrideOwnership([tkfdp, mix])).not.toThrow();
    expect(() => validateMoveWeightOverrideOwnership([tkfdp, mix])).not.toThrow();
    const reg = collectLikelihoodFactorOverrides([tkfdp, mix])!;
    expect(reg.has('substitution-felsenstein')).toBe(true);   // TKF-DP half
    expect(reg.has('indel-pairhmm')).toBe(true);               // MixFrag half
  });

  it('the combined target = TKF-DP sub half × MixFrag indel half (orthogonal, both engaged)', async () => {
    const tkfdp = columnCRPCap2Prior(base, { initH });
    const mix = mixfragIndelTarget({ mixture });

    // TKF-DP extra with a coupled pair (cols 0 & 5, full-presence) so its sub override actually bites.
    const extra = tkfdp.sampleInitial(seededRNG(1), { history, extra: emptyExtraState() });
    const ctx = buildClusterContext(history);
    const h0 = ctx.colHash.get(ctx.msa[0])!, h5 = ctx.colHash.get(ctx.msa[5])!;
    const cid = pairClusterId(h0, h5);
    extra.set('column.partition', { kind: 'StringMap', value: new Map([[h0, cid], [h5, cid]]) });

    // The components split THREE ways: logIndel (MixFrag's half), logCoup (TKF-DP's cap-2 coupling
    // excess, peeled out of logSub by DP-7), and logSub (the INDEPENDENT substitution, unchanged by
    // either plugin — coupling lives in logCoup, MixFrag only touches indel).
    const base0 = await makeTargetLogLikelihoodComponents(base)(history);
    const tkfdpOnly = await makeTargetLogLikelihoodComponents(
      base, { factorOverrides: collectLikelihoodFactorOverrides([tkfdp])!, boundExtra: extra })(history);
    const mixOnly = await makeTargetLogLikelihoodComponents(
      base, { factorOverrides: collectLikelihoodFactorOverrides([mix])! })(history);
    const both = await makeTargetLogLikelihoodComponents(
      base, { factorOverrides: collectLikelihoodFactorOverrides([tkfdp, mix])!, boundExtra: extra })(history);

    // Each override bites its OWN component and ONLY that one (no cross-talk):
    expect(both.logIndel).toBeCloseTo(mixOnly.logIndel, 12);   // indel == MixFrag's (TKF-DP inert here)
    expect(both.logCoup).toBeCloseTo(tkfdpOnly.logCoup, 12);   // coupling == TKF-DP's (MixFrag inert here)
    expect(both.logSub).toBeCloseTo(base0.logSub, 12);         // independent sub unchanged by both
    // The OTHER plugin leaves a component untouched (genuine orthogonality):
    expect(tkfdpOnly.logIndel).toBeCloseTo(base0.logIndel, 12); // TKF-DP doesn't touch indel
    expect(mixOnly.logCoup).toBe(0);                            // MixFrag doesn't touch coupling
    // Both plugins are genuinely engaged in the combined target (not silently dropped):
    expect(Math.abs(both.logIndel - base0.logIndel)).toBeGreaterThan(1e-6); // MixFrag mixture active
    expect(Math.abs(both.logCoup)).toBeGreaterThan(1e-6);                   // TKF-DP coupling active
    expect(Number.isFinite(both.logIndel + both.logSub + both.logCoup)).toBe(true);
  });
});
