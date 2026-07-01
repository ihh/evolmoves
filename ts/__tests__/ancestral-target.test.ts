/**
 * Tests for the summed-out-MSA seam (ts/ancestral-target.ts `withAncestralSeqs`) and its
 * example consumers (ts/summed-out-examples.ts).
 *
 * The DB correctness of the mirror-of-`withIndelOrdering` construction was proved before
 * implementation; these tests pin the decisive numeric identities:
 *
 *  1. Example-A pair HMM self-check: its single-sequence marginal `P(x)` equals the
 *     brute-force `Σ_y P(x,y)` of its joint Forward (so the "division" in `P_seq` divides
 *     by the true marginal).
 *
 *  2. The IDENTITY GOLDEN (single-class): with `P_seq = P(seqs)_tkf92` (the TKF92
 *     summed-out marginal), both `onHistoryProposed.logHR` and the `resampleAncestral`
 *     accept collapse to 0 — so the chain is, in distribution, the ordinary base-TKF92
 *     chain (the per-branch pairwise factorization is exact for single-class reversible
 *     TKF92).
 *
 *  3. Reconcile-density normalization (single-class AND ≥2-class mixture): the residue-
 *     marginal `log π_Fels(anc|H)` ({@link logAncestralSequencesProb}) is a proper
 *     conditional — `Σ_anc exp(log π_Fels(anc|H)) == 1`.  This is Gotcha-1's real concern
 *     (the density must be class-SUMMED, not a single-augmented-path traceback re-score);
 *     it fails iff the density is computed wrong for a mixture.
 *
 *  4. End-to-end: the fixed-pair-HMM target runs a real chain (finite target, the MH
 *     ancestral op accepts).
 */
import { withAncestralSeqs } from '../ancestral-target';
import {
  makeFixedPairHMM, fixedPairHMMSeqLogLik, tkf92IdentitySeqLogLik, fixedPairHMMAncestralTarget,
} from '../summed-out-examples';
import {
  ANCESTRAL_SEQS_SLOT, ANCESTRAL_SEQS_KIND, drawAncestralSeqs, ancestralSeqsFromExtra,
} from '../ancestral-sampling';
import { logAncestralSequencesProb } from '../ancestral';
import { SimulateHistory } from '../simulator';
import { DenseRateMatrix, BlockyRateMatrix, RateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet, NodeSeqMap } from '../sequence';
import { TKF92Params } from '../tkf';
import { History } from '../history';
import { parseNewick, GetTreeNodes, degree, Node } from '../tree';
import { ChainState, StateSlot } from '../priors';
import { runMCMC } from '../mcmc-runner';
import { mersenneTwisterRNG, seededRNG } from '../rng';
import { logSumExp, Real } from '../mathutil';

const bin: Alphabet = ['A', 'C', 'G', 'T'];

function reversibleQ(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho * pi[j]);
  Q.setNegativeDiagonal();
  Q.setProbs(pi);
  return Q;
}

const NEWICK = '((A:0.3,B:0.4)I:0.2,C:0.5)R:0;';

/** A single simulated history under `params` (independent draws for different `seed`s). */
function simulate(params: TKF92Params, seed: number, maxLen = 40): History {
  const rng = mersenneTwisterRNG(seed);
  const { tree, branchLengths, nodeNames } = parseNewick(NEWICK);
  const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
  nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
  const root = nameToNode.get('R')!;
  return SimulateHistory(rng, tree, branchLengths, root, { nameToNode, nodeToName }, params, maxLen);
}

/** A small simulated history whose internal nodes carry very few residues (enumerable). */
function simulateSmall(params: TKF92Params): { h: History; internal: number[] } {
  const rng = mersenneTwisterRNG(11);
  const { tree, branchLengths, nodeNames } = parseNewick(NEWICK);
  const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
  nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
  const root = nameToNode.get('R')!;
  for (let t = 0; t < 4000; t++) {
    const sim = SimulateHistory(rng, tree, branchLengths, root, { nameToNode, nodeToName }, params, 40);
    const internal = [...GetTreeNodes(sim.tree)].filter((n) => degree(n, sim.tree) > 1);
    const total = internal.reduce((s, n) => s + sim.seqLen.get(n)!, 0);
    if (total >= 1 && total <= 4 && internal.every((n) => sim.seqLen.get(n)! <= 2)) return { h: sim, internal };
  }
  throw new Error('simulateSmall: no small draw found');
}

const DNA_PARAMS: TKF92Params = { sub: reversibleQ([0.1, 0.2, 0.3, 0.4], 1.3), indel: { lambda: 0.03, mu: 0.05, r: 0.4 } };

// ---------------------------------------------------------------------------

describe('summed-out-MSA seam (withAncestralSeqs) + examples', () => {
  // ---- 1. Example-A pair HMM: marginal == Σ_y joint ----
  it('fixed pair HMM: single-seq marginal P(x) == Σ_y P(x,y) (brute force)', () => {
    const pi = [0.4, 0.6];                        // A=2 for a tractable brute-force y-sum
    const hmm = makeFixedPairHMM(pi, { lambda: 0.3, alpha: 0.6, beta: 0.05 });
    const enumerateSeqs = (A: number, L: number): number[][] => {
      if (L === 0) return [[]];
      const rest = enumerateSeqs(A, L - 1);
      const out: number[][] = [];
      for (let a = 0; a < A; a++) for (const r of rest) out.push([a, ...r]);
      return out;
    };
    let maxDev = 0;
    for (const x of [[], [0], [1], [0, 1], [1, 0]]) {
      // β=0.05 ⇒ each extra y-insertion costs ~β, so |y| ≤ |x|+8 truncates to < 1e-9.
      const terms: Real[] = [];
      for (let Ly = 0; Ly <= x.length + 8; Ly++) {
        for (const y of enumerateSeqs(2, Ly)) terms.push(hmm.logJoint(x, y));
      }
      const dev = Math.abs(logSumExp(terms) - hmm.logMarginal(x));
      maxDev = Math.max(maxDev, dev);
    }
    // eslint-disable-next-line no-console
    console.log(`[fixed pair HMM] |Σ_y P(x,y) − P(x)| maxDev = ${maxDev.toExponential(3)}`);
    expect(maxDev).toBeLessThan(1e-6);
  });

  // ---- 2. Identity golden (single-class): logHR ≡ 0 on both firing sites ----
  it('identity golden: onHistoryProposed.logHR ≈ 0 and resampleAncestral accept ≈ 0', async () => {
    const params = DNA_PARAMS;
    const H1 = simulate(params, 1), H2 = simulate(params, 2);
    const term = withAncestralSeqs(params, {
      name: 'golden', seqLogLik: tkf92IdentitySeqLogLik(params), alignAux: 'tkf92',
    });
    const anc1 = drawAncestralSeqs(H1, params.sub, seededRNG(123));
    const oldState: ChainState = {
      history: H1, extra: new Map<string, StateSlot>([[ANCESTRAL_SEQS_SLOT, { kind: ANCESTRAL_SEQS_KIND, value: anc1 }]]),
    } as ChainState;

    // (a) onHistoryProposed reconcile logHR ≈ 0 for arbitrary H1 → H2.
    const { logHR: reconcileHR } = term.onHistoryProposed!(oldState, H2, seededRNG(7), undefined, params);
    // eslint-disable-next-line no-console
    console.log(`[identity golden] onHistoryProposed.logHR = ${reconcileHR.toExponential(3)}`);
    expect(Math.abs(reconcileHR)).toBeLessThan(1e-5);

    // (b) resampleAncestral MH accept = opLogHR + target-ratio ≈ 0 (always-accept).
    const { proposed, logHR: opLogHR } = term.operators![0].propose(oldState, seededRNG(9), params);
    const override = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
    const ellOld = await override(H1, params, oldState.extra);
    const ellNew = await override(H1, params, proposed.extra);
    const accept = opLogHR + (ellNew - ellOld);
    // eslint-disable-next-line no-console
    console.log(`[identity golden] resampleAncestral accept = ${accept.toExponential(3)}`);
    expect(Math.abs(accept)).toBeLessThan(1e-5);
  });

  // ---- 3. Reconcile-density normalization (Gotcha 1): Σ_anc exp(log π_Fels) == 1 ----
  const densityNormalizes = (label: string, sub: RateMatrix): void => {
    it(`reconcile density normalizes over ancestral residues (${label}): Σ_anc exp(log π_Fels(anc|H)) == 1`, () => {
      const params: TKF92Params = { sub, indel: { lambda: 0.03, mu: 0.05, r: 0.4 } };
      const { h, internal } = simulateSmall(params);
      const root = [...GetTreeNodes(h.tree)].reduce((a, b) => (a > b ? a : b));
      // Enumerate every internal residue assignment (residues 0..3, per present column).
      const slots: { node: number; pos: number }[] = [];
      for (const n of internal) for (let p = 0; p < h.seqLen.get(n)!; p++) slots.push({ node: n, pos: p });
      const terms: Real[] = [];
      for (let code = 0; code < Math.pow(4, slots.length); code++) {
        const anc: NodeSeqMap = new Map();
        for (const n of internal) anc.set(n, new Array(h.seqLen.get(n)!).fill(0));
        let c = code;
        for (const s of slots) { (anc.get(s.node) as number[])[s.pos] = c % 4; c = Math.floor(c / 4); }
        terms.push(logAncestralSequencesProb(h, anc, sub, root as Node));
      }
      const total = Math.exp(logSumExp(terms));
      // eslint-disable-next-line no-console
      console.log(`[density norm ${label}] Σ_anc exp = ${total.toFixed(12)} (slots=${slots.length})`);
      expect(Math.abs(total - 1)).toBeLessThan(1e-9);
    });
  };
  densityNormalizes('single-class', reversibleQ([0.1, 0.2, 0.3, 0.4], 1.3));
  densityNormalizes('2-class mixture', new BlockyRateMatrix(
    [reversibleQ([0.1, 0.2, 0.3, 0.4], 1.3), reversibleQ([0.4, 0.3, 0.2, 0.1], 0.6)], [0.5, 0.5],
  ));

  // ---- 4. End-to-end: the fixed-pair-HMM target runs a real chain ----
  it('fixed-pair-HMM summed-out target runs (finite target; ancestral MH op accepts)', async () => {
    const params = DNA_PARAMS;
    const H = simulate(params, 5, 30);
    const term = fixedPairHMMAncestralTarget(params, params.sub.getEqmProbs(), { alignAux: 'tkf92' });
    const result = await runMCMC(H, {
      seed: 3, numIterations: 60, params,
      moveWeights: { alignSubtree: 3, alignBranch: 2, alignNode: 2, treeScale: 1, branchSlide: 1 },
      priorTerms: [term],
    } as never);
    const anc = ancestralSeqsFromExtra(result.finalExtra);
    expect(anc).toBeDefined();
    const ops = result.termOpAcceptanceCounts;
    const rec = ops.get('summedOutFixedPairHMM.resampleAncestral');
    expect((rec?.proposed ?? 0)).toBeGreaterThan(0);
    expect((rec?.accepted ?? 0)).toBeGreaterThan(0);   // MH independence sampler under a non-identity target
  }, 60000);
});
