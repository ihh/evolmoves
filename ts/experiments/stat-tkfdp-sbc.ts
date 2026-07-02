/**
 * DP-4b statistical driver — Simulation-Based Calibration (Talts et al. 2018) of
 * the cap-2 TKF-DP fixed-alignment sampler: the joint (partition B, Potts H, CRP
 * concentration α_z) recovers under its own prior.
 *
 * Generative model (fixed tree + fixed gap-free alignment, the host site-class
 * mixture is a `BlockyRateMatrix`):
 *   α_z ~ Gamma(a,b);  B ~ CRP-cap2(α_z);  H_e ~ N(0, σ_H²) iid;
 *   per block, draw site class(es) ~ mixture weights, then simulate the singleton
 *   single-site CTMC Q^(n) (resp. the pair joint k²-CTMC Q_pair(n1,n2,H)) DOWN the
 *   tree (root ~ stationary π, each branch child ~ exp(Q·t)[parent]); record the
 *   leaf residues.  Marginalising the drawn classes reproduces the target's
 *   pSmarg/pPmarg (Rao-Blackwellised), so generative ≡ target ⇒ SBC valid.
 *
 * Each replicate: draw truth, simulate data → History, run a fixed-alignment chain
 * (reassign + pottsSlide + alphaZSlice), collect posterior samples of (α_z, H00,
 * H01, P=#pairs), rank the truth in the pool.  Uniform ranks ⇒ calibrated.
 *
 * MODEL (decided with IHH 2026-06-25): the partition prior is the FULL projective
 * CRP + Gamma(α_z); the cap-2 restriction lives ONLY in the sampler (the move
 * kernel forbids size-3 blocks), so the chain's stationary is the full model
 * CONDITIONED on {B cap-2}.  Renormalising cap-2 INTO the model (the alternative)
 * is non-projective — marginalising a column from the renormalised-cap-2 prior
 * leaves a partition-dependent (α_z + #singletons) factor — so it loses the
 * exchangeable-process / de Finetti footing and doesn't generalise to size-K
 * coevolving groups.  Hence the truth-draw conditions on cap-2 by JOINT rejection
 * (not by holding α_z and resampling B), which is what tilts the sampled α_z
 * marginal: P(cap-2 | α_z) increases with α_z, so cap-2 nudges α_z upward (fewer
 * clusters) — the α_z-side of the cap-2 approximation, invisible when α_z is fixed.
 *
 * Emits `---STAT-RESULT--- {json}` (per-statistic χ² on K-binned ranks) on stdout,
 * progress on stderr.  argv: [R] [chainN] [seed].  STAT_TESTS.md shell-out pattern.
 */
import { parseTreeAndMSA, BuildMSA, History } from '../history';
import { Tree, Node, makeBranchKey, Children, Leaves, GetTreeNodes } from '../tree';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { TKF92Params } from '../tkf';
import { mersenneTwisterRNG } from '../rng';
import { ChainState, StateSlot, Operator } from '../priors';
import { columnCRPCap2Prior } from '../cluster/column-crp';
import {
  buildClusterContext, ClusterContext, clusterAwareSubstitutionLogL,
  partitionSummaryFromSlot, pairClusterId, slotToPotts,
} from '../cluster/cluster-likelihood';
import { makePottsCap2Model } from '../cluster/covariation-model';
import { buildPairRateMatrix } from '../felsenstein-paired';
import { crpCap2LogDensity, sampleFullCRPBlocks } from '../cluster/cap2-crp';
import { sampleGamma, logGammaPdf } from '../substmodels/block-gibbs';

type RNG = () => number;
const LOG_2PI = Math.log(2 * Math.PI);
const normalLogPdf = (x: number, sd: number) => -0.5 * LOG_2PI - Math.log(sd) - 0.5 * (x / sd) * (x / sd);
function sampleNormal(rng: RNG): number { const u1 = Math.max(1e-300, rng()), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }
function sampleCat(probs: number[], rng: RNG): number { let u = rng(); for (let i = 0; i < probs.length; i++) { u -= probs[i]; if (u <= 0) return i; } return probs.length - 1; }

// ---- fixture: 4-leaf tree, k=2 alphabet, C=2 site classes, M=6 gap-free columns ----
const bin: Alphabet = ['0', '1'];
function rev2(pi: number[], rho01: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho01 * pi[1]); Q.setRate(1, 0, rho01 * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const Q0 = rev2([0.35, 0.65], 1.6), Q1 = rev2([0.6, 0.4], 2.4);
const blocky = new BlockyRateMatrix([Q0, Q1], [0.45, 0.55]);   // C=2, k=2
const model = makePottsCap2Model({ sub: blocky });
const base: TKF92Params = { sub: blocky, indel: { lambda: 0.05, mu: 0.06, r: 0.3 } };
const NEWICK = '((A:0.35,B:0.45)X:0.3,(C:0.4,D:0.55)Y:0.25)Z;';
const LEAVES = ['A', 'B', 'C', 'D'];
const M = 6;                          // columns
const SIGMA_H = 1.0, ALPHA_A = 1, ALPHA_B = 1;   // priors: H~N(0,1), α_z~Gamma(1,1)

const C = blocky.getNumClasses();
const wClass = Array.from({ length: C }, (_u, c) => blocky.getClassWeight(c));
const k = 2;

/** Simulate one CTMC column down the tree → residue per node. */
function simColumn(tree: Tree, bl: Map<string, number>, root: Node, Q: DenseRateMatrix, rng: RNG): Map<Node, number> {
  const res = new Map<Node, number>();
  res.set(root, sampleCat(Q.getEqmProbs(), rng));
  const stack = [root];
  while (stack.length) {
    const node = stack.pop()!;
    const pr = res.get(node)!;
    for (const child of Children(node, tree, root)) {
      const P = Q.exp(bl.get(makeBranchKey(node, child))!).toArray() as number[][];
      res.set(child, sampleCat(P[pr], rng));
      stack.push(child);
    }
  }
  return res;
}

/** Simulate the full leaf data given a truth (partition partner[], H), drawing
 *  site classes ~ weights per block.  Returns leaf → length-M residue array. */
function simData(tree: Tree, bl: Map<string, number>, root: Node, leaves: Node[], partner: number[], H: number[][], rng: RNG): Map<Node, number[]> {
  const out = new Map<Node, number[]>(); for (const l of leaves) out.set(l, new Array<number>(M).fill(0));
  for (let i = 0; i < M; i++) {
    const j = partner[i];
    if (j < i) continue;                       // pair already handled at its lower index
    if (j === i) {                             // singleton
      const Q = blocky.getClassDense(sampleCat(wClass, rng));
      const r = simColumn(tree, bl, root, Q, rng);
      for (const l of leaves) out.get(l)![i] = r.get(l)!;
    } else {                                   // pair (i,j)
      const Qpair = buildPairRateMatrix(blocky.getClassDense(sampleCat(wClass, rng)), blocky.getClassDense(sampleCat(wClass, rng)), H);
      const r = simColumn(tree, bl, root, Qpair, rng);
      for (const l of leaves) { const s = r.get(l)!; out.get(l)![i] = Math.floor(s / k); out.get(l)![j] = s % k; }
    }
  }
  return out;
}

/** Build a History from simulated leaf residue arrays (gap-free M-column alignment). */
function buildHistory(leafData: Map<Node, number[]>, nameOf: Map<Node, string>): History {
  const seqs = new Map<string, string>();
  for (const [node, arr] of leafData) seqs.set(nameOf.get(node)!, arr.map((r) => bin[r]).join(''));
  for (const internal of ['X', 'Y', 'Z']) seqs.set(internal, '*'.repeat(M));
  return parseTreeAndMSA(NEWICK, seqs as never, bin).history;
}

const readPartition = (e: Map<string, StateSlot>) => (e.get('column.partition')?.value as Map<string, string> | undefined) ?? new Map();
const readPottsSlot = (e: Map<string, StateSlot>) => e.get('cluster.pottsMatrix')!.value as number[];
const readAlphaZ = (e: Map<string, StateSlot>) => (e.get('cluster.alphaZ')!.value as number[])[0];

/** The fixed-alignment target prior (CRP-cap2 + Potts N(0,σ²) + α_z Gamma), shared ctx. */
function priorLogProb(extra: Map<string, StateSlot>, ctx: ClusterContext): number {
  const alphaZ = readAlphaZ(extra);
  let lp = crpCap2LogDensity(partitionSummaryFromSlot(readPartition(extra), ctx), alphaZ) + logGammaPdf(alphaZ, ALPHA_A, ALPHA_B);
  for (const x of readPottsSlot(extra)) lp += normalLogPdf(x, SIGMA_H);
  return lp;
}

/** One fixed-alignment chain; returns thinned posterior samples of (α_z, H00, H01, P). */
function runChain(simHistory: History, chainN: number, burnIn: number, thin: number, rng: RNG): { alphaZ: number[]; h00: number[]; h01: number[]; p: number[] } {
  // reassignSubsample 1.0 ⇒ a FULL partition sweep each reassign call (the M=6
  // fixture has no `cluster.toReassign` driver, so the default 1% would barely
  // move B and under-mix the P statistic).
  const term = columnCRPCap2Prior(base, { sigmaH: SIGMA_H, alphaZ: 1.0, alphaZWeight: 1, alphaZPriorShape: ALPHA_A, alphaZPriorRate: ALPHA_B, pottsSlideSigma: 0.8, reassignSubsample: 1.0 });
  const ops: Operator[] = term.operators;
  const ctx = buildClusterContext(simHistory);
  const cache = new Map<string, number>();
  const LL = (e: Map<string, StateSlot>) => clusterAwareSubstitutionLogL(simHistory, readPartition(e), model, blocky, slotToPotts(readPottsSlot(e), k), ctx, cache);

  let extra = term.sampleInitial(rng, { history: simHistory, extra: new Map() });
  let curLL = LL(extra), curPrior = priorLogProb(extra, ctx);
  const out = { alphaZ: [] as number[], h00: [] as number[], h01: [] as number[], p: [] as number[] };
  for (let s = 0; s < chainN; s++) {
    const op = ops[Math.min(ops.length - 1, Math.floor(rng() * ops.length))];   // uniform over the 3 moves
    const { proposed, logHR } = op.propose({ history: simHistory, extra }, rng);
    const pe = proposed.extra;
    const newLL = op.name === 'cluster.alphaZSlice' ? curLL : LL(pe);   // α_z doesn't touch the LL
    const newPrior = priorLogProb(pe, ctx);
    const accept = op.kind === 'gibbs' ? true : Math.log(rng()) < logHR + (newLL - curLL) + (newPrior - curPrior);
    if (accept) { extra = pe; curLL = newLL; curPrior = newPrior; }
    if (s >= burnIn && (s - burnIn) % thin === 0) {
      const slot = readPottsSlot(extra);
      out.alphaZ.push(readAlphaZ(extra)); out.h00.push(slot[0]); out.h01.push(slot[1]);
      out.p.push(partitionSummaryFromSlot(readPartition(extra), ctx).P);
    }
  }
  return out;
}

/** Rank of `truth` among `pool` with random tie-break (for discrete stats). */
function rankOf(truth: number, pool: number[], rng: RNG): number {
  let below = 0, ties = 0;
  for (const x of pool) { if (x < truth) below++; else if (x === truth) ties++; }
  return below + Math.floor(rng() * (ties + 1));
}
/** χ² of a rank list against uniform over K bins (ranks ∈ [0, L]). */
function chi2Uniform(ranks: number[], L: number, K: number): number {
  const obs = new Array<number>(K).fill(0);
  for (const r of ranks) obs[Math.min(K - 1, Math.floor((r / (L + 1)) * K))]++;
  const exp = ranks.length / K;
  return obs.reduce((s, o) => s + (o - exp) * (o - exp) / exp, 0);
}

function main(): void {
  const t0 = Date.now();
  const R = Number(process.argv[2] ?? 60);
  const chainN = Number(process.argv[3] ?? 4000);
  const seed = Number(process.argv[4] ?? 20260625);
  const burnIn = Math.floor(chainN * 0.25), thin = Math.max(1, Math.floor((chainN - burnIn) / 150));
  const rng = mersenneTwisterRNG(seed);

  // template tree/leaves/nameOf (structure is identical across replicates).
  const template = parseTreeAndMSA(NEWICK, new Map(LEAVES.map((l) => [l, '0'.repeat(M)]).concat([['X', '*'.repeat(M)], ['Y', '*'.repeat(M)], ['Z', '*'.repeat(M)]])) as never, bin).history;
  const tree = template.tree;
  const nodes = Array.from(GetTreeNodes(tree)); const root = nodes[nodes.length - 1];
  const nameOf = template.nodeName.nodeToName;
  const leafNodes = Array.from(Leaves(root, tree, root)).sort((a, b) => a - b);
  const bl = template.branchLength;

  // simulator self-check: leaf-A marginal under a class-0 singleton ≈ Q0 stationary.
  const selfRng = mersenneTwisterRNG(7); const cnt = [0, 0]; const N0 = 20000;
  const A = leafNodes.find((n) => nameOf.get(n) === 'A')!;
  for (let s = 0; s < N0; s++) cnt[simColumn(tree, bl, root, Q0, selfRng).get(A)!]++;
  const simSelfCheckDev = Math.max(Math.abs(cnt[0] / N0 - 0.35), Math.abs(cnt[1] / N0 - 0.65));

  const ranks = { alphaZ: [] as number[], h00: [] as number[], h01: [] as number[], p: [] as number[] };
  let L = 0, draws = 0;
  for (let r = 0; r < R; r++) {
    // Truth ~ (full CRP + Gamma) CONDITIONED on {B cap-2} (Model B): the model is the
    // full projective CRP, cap-2 is a sampler approximation, so the chain's stationary
    // is the full model RESTRICTED to cap-2.  Draw JOINTLY and reject the whole
    // replicate when B isn't cap-2 — this is what tilts the α_z marginal away from the
    // plain Gamma (toward larger α_z / fewer clusters: P(cap-2|α_z) increases with α_z).
    let alphaZt = 0, partner: number[] = [];
    for (let t = 0; ; t++) {
      if (t > 100000) throw new Error('SBC truth-draw: cap-2 rejection exceeded');
      draws++;
      alphaZt = sampleGamma(ALPHA_A, ALPHA_B, rng);
      const blockId = sampleFullCRPBlocks(M, alphaZt, rng);
      const members = new Map<number, number[]>();
      for (let i = 0; i < M; i++) { const id = blockId[i]; (members.get(id) ?? members.set(id, []).get(id)!).push(i); }
      let cap2 = true; for (const blk of members.values()) if (blk.length > 2) { cap2 = false; break; }
      if (!cap2) continue;
      partner = Array.from({ length: M }, (_u, i) => i);
      for (const blk of members.values()) if (blk.length === 2) { const [x, y] = blk; partner[x] = y; partner[y] = x; }
      break;
    }
    const Hslot = Array.from({ length: 3 }, () => SIGMA_H * sampleNormal(rng));   // [H00,H01,H11]
    const H = slotToPotts(Hslot, k);
    const simHistory = buildHistory(simData(tree, bl, root, leafNodes, partner, H, rng), nameOf);
    const post = runChain(simHistory, chainN, burnIn, thin, rng);
    L = post.alphaZ.length;
    const Pt = partner.reduce((s, j, i) => s + (j > i ? 1 : 0), 0);
    ranks.alphaZ.push(rankOf(alphaZt, post.alphaZ, rng));
    ranks.h00.push(rankOf(Hslot[0], post.h00, rng));
    ranks.h01.push(rankOf(Hslot[1], post.h01, rng));
    ranks.p.push(rankOf(Pt, post.p, rng));
    if ((r + 1) % 10 === 0) process.stderr.write(`  rep ${r + 1}/${R} (L=${L})\n`);
  }

  const K = 6;
  const out = {
    R, chainN, L, K, simSelfCheckDev,
    cap2AcceptFrac: R / draws,   // fraction of full-CRP truth-draws that were cap-2
    chi2: { alphaZ: chi2Uniform(ranks.alphaZ, L, K), h00: chi2Uniform(ranks.h00, L, K), h01: chi2Uniform(ranks.h01, L, K), p: chi2Uniform(ranks.p, L, K) },
    chi2Crit995_df5: 16.75,   // χ²_{K-1=5}(0.995)
    totalMs: Date.now() - t0,
  };
  process.stdout.write('---STAT-RESULT--- ' + JSON.stringify(out) + '\n');
}
main();
