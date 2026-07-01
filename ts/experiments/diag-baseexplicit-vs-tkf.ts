/**
 * Does Service-B's base_explicit, marginalized over ancestral residues, equal the real TKF92
 * likelihood (makeTKFLogLikelihood)?  The A+B identity only pins base_explicit to A and B (all
 * three share the SAME node-marginal convention); it never checks base_explicit == the model.
 *
 * RESOLVED (2026-06-30): the bug was a MISSING per-node COMPOSITION term.  The joint pair-HMM
 * match emission is `log[π(parent)·P(child|parent)]` (the FULL joint), so every incident branch
 * re-emits an internal node's own π-composition.  The correct per-node normalization subtracts
 * the FULL single-sequence equilibrium probability
 *     P_eqm(x_n) = tkf92MarginalLengthLogProb(L_n) + Σ_res log π(res)         (length AND composition)
 * NOT just the length.  With the composition term, marginalizing the ancestral residues out of
 * base_explicit recovers makeTKFLogLikelihood exactly.
 *
 * NOTE on the fixture: the original version of this diagnostic used a 3-leaf star with all
 * DISTINCT leaf residues, where the internal node R has seqLen 0 (it aligns to nothing) — so
 * forcing R = [r] created an INCONSISTENT history (length 1 seq vs length 0 alignment), which
 * can never match makeTKF (whose Felsenstein marginalizes R at its TRUE length 0).  We now use a
 * SIMULATED history (consistent alignments + internal lengths) and enumerate the ancestral
 * residues at their true positions.  See the permanent gate in
 * `ts/__tests__/alignment-auxiliary.test.ts` ("makeTKF gate").
 */
import { History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params, TKF92JointPairHMM, tkf92MarginalLengthLogProb } from '../tkf';
import { makeTKFLogLikelihood } from '../mcmc';
import { logPairAlignProb } from '../hmm';
import { parseNewick, parseBranch, GetTreeNodes, degree } from '../tree';
import { logSumExp } from '../mathutil';
import { SimulateHistory } from '../simulator';
import { mersenneTwisterRNG } from '../rng';

const bin: Alphabet = ['A', 'C', 'G', 'T'];
function reversibleQ(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, rho * pi[j]);
  Q.setNegativeDiagonal();
  Q.setProbs(pi);
  return Q;
}
const PI = [0.1, 0.2, 0.3, 0.4];
const params: TKF92Params = { sub: reversibleQ(PI, 1.3), indel: { lambda: 0.03, mu: 0.05, r: 0.4 } };

function deltaLogProfile(seq: number[]): number[][] {
  return seq.map((s) => { const row = new Array(4).fill(-Infinity); row[s] = 0; return row; });
}

// base_explicit as in alignment-auxiliary.test.ts, with `withComposition` toggling
// the composition term (the FIX).  Length-only = the old (buggy) normalization.
function baseExplicit(h: History, seqs: Map<number, number[]>, withComposition: boolean): number {
  const logPi = PI.map((p) => Math.log(p));
  let v = 0;
  for (const [branch, alignment] of h.pairwise) {
    const [m, n] = parseBranch(branch);
    const x = seqs.get(m)!, y = seqs.get(n)!;
    const t = h.branchLength.get(branch)!;
    const hmm = new TKF92JointPairHMM(params, t, false);
    v += logPairAlignProb(hmm, alignment, deltaLogProfile(x), deltaLogProfile(y));
  }
  for (const node of GetTreeNodes(h.tree)) {
    const deg = degree(node, h.tree);
    if (deg <= 1) continue;
    const seq = seqs.get(node)!;
    v -= (deg - 1) * tkf92MarginalLengthLogProb(seq.length, params.indel, 1);
    if (withComposition) v -= (deg - 1) * seq.reduce((s, r) => s + logPi[r], 0);
  }
  return v;
}

async function main(): Promise<void> {
  // Consistent SIMULATED history: nested 3-leaf tree, short internal nodes.
  const rng = mersenneTwisterRNG(42);
  const newick = '((A:0.3,B:0.4)I:0.2,C:0.5)R:0;';
  const { tree, branchLengths, nodeNames } = parseNewick(newick);
  const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
  nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
  const rootNode = nameToNode.get('R')!;

  let h: History | undefined, internal: number[] = [];
  for (let tries = 0; tries < 3000 && h === undefined; tries++) {
    const sim = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params, 60);
    const cand = Array.from(GetTreeNodes(sim.tree)).filter((n) => degree(n, sim.tree) > 1);
    const total = cand.reduce((s, n) => s + sim.seqLen.get(n)!, 0);
    if (total <= 4 && cand.every((n) => sim.seqLen.get(n)! <= 2)) { h = sim; internal = cand; }
  }
  if (h === undefined) { console.error('no small draw'); process.exit(1); }

  const tkfLL = await makeTKFLogLikelihood(params);
  const baseTKF = await tkfLL(h);

  const slots: { node: number; pos: number }[] = [];
  for (const n of internal) for (let p = 0; p < h.seqLen.get(n)!; p++) slots.push({ node: n, pos: p });
  const termsLen: number[] = [], termsComp: number[] = [];
  for (let code = 0; code < Math.pow(4, slots.length); code++) {
    const seqs = new Map(h.seqs);
    for (const n of internal) seqs.set(n, new Array(h.seqLen.get(n)!).fill(0));
    let c = code; for (const s of slots) { const r = c % 4; c = Math.floor(c / 4); (seqs.get(s.node) as number[])[s.pos] = r; }
    termsLen.push(baseExplicit(h, seqs, false));
    termsComp.push(baseExplicit(h, seqs, true));
  }
  console.log(`internal nodes (name,len): ${internal.map((n) => `${nodeToName.get(n)}=${h!.seqLen.get(n)}`).join(', ')}`);
  console.log(`makeTKFLogLikelihood (base_TKF92)            = ${baseTKF.toFixed(6)}`);
  console.log(`Σ_anc exp(base_explicit) [length-only, OLD]  = ${logSumExp(termsLen).toFixed(6)}   diff ${(logSumExp(termsLen) - baseTKF).toFixed(6)} nat`);
  console.log(`Σ_anc exp(base_explicit) [+composition, FIX] = ${logSumExp(termsComp).toFixed(6)}   diff ${(logSumExp(termsComp) - baseTKF).toExponential(3)} nat`);
}
main().catch((e) => { console.error(e); process.exit(1); });
