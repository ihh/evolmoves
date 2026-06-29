/**
 * MixDom GENERATIVE simulator — the recon-matching forward model (#240d, LaTeX `\secref{mixdom}`),
 * for parameter SBC of {@link import('./mixdom-train').mixdomTrainTarget}.
 *
 * The MixDom recon is the VANISHING-TOP-LEVEL-INDEL limit: domains are never inserted/deleted along
 * the tree, so the domain COUNT B is fixed at the root and shared by every node.  The TKF91 stationary
 * count depends only on the ratio κ_main=λ_main/μ_main (NOT the absolute rates), so we draw
 *     B ~ shifted-geometric(κ_main):  P(B=b) = κ_main^b (1−κ_main),  b ≥ 0
 * (matching the partition Forward's `(1−κ_main)·κ_main^B` weight, \secref{mixdomtrain}) and require
 * B ≥ 1 for a non-empty alignment.  Each domain d then evolves INDEPENDENTLY as a per-domain TKF92
 * history on the SAME tree (rates λ_d,μ_d, fragment extension r_d, substitution Q_d), and the leaf
 * sequences / MSA are the column-wise CONCATENATION of the per-domain sub-MSAs in domain order.
 *
 * Two consistency points with the recon forward:
 *   • GENERATIVE ψ.  The within-gap insertion/deletion order is part of the model's auxiliary ψ and
 *     the forward is order-sensitive, so the simulator captures each branch's generative SMIDE state
 *     path (not the BuildMSA I-before-D canonicalisation) and assembles each domain's columns in
 *     generative CHAIN ORDER via {@link mixdomColumnOrder}.  The recovered ψ (walking the concatenated
 *     chain-order MSA) is then the generative ψ, so `mixdomForwardLogZForOrdering(H, θ, ψ)` scores the
 *     order the model produced — the property the `mixdom-sim-oracle` JAX cross-check pinned.
 *   • REJECT EMPTY DOMAINS.  A TKF92 domain can produce 0 columns (root length 0 + no insertions);
 *     the partition Forward only sums over ≥1-column blocks, so such a domain has no representation.
 *     We reject-resample any empty domain (the generative model conditioned on every domain present).
 *     The residual `∏(1−P_empty)` mismatch between this conditioned model and the raw-G forward is
 *     O(P_empty); keep it negligible by using a per-domain prior with κ_d not too small (long domains)
 *     — the SBC harness clips κ_d accordingly.
 *
 * Output is the `{leafSeqs, presence, L}` chain-order representation the existing
 * `mixdom-sim-oracle.test.ts` helpers consume, so the SBC reuses that validated History/ψ recovery.
 */
import { RandomNumberGenerator } from '../mathutil';
import { Tree, Node, BranchKey, parseBranch, BranchLengthMap } from '../tree';
import { History } from '../history';
import { Sequence, NodeSeqMap, SeqLenMap } from '../sequence';
import { PairwiseAlignmentMap } from '../pairalign';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { StatePathToPairAlign } from '../hmm';
import { SampleRootLength, SampleEqmSequence, ForwardSampleBranch } from '../simulator';
import { BranchPaths } from '../mcmc';
import { MixDomParams } from './mixdom';
import { mixdomColumnOrder } from './mixdom-colorder';
import { ColumnNodes, ColumnResidues, NodeNameMap } from '../msa';

/** One per-domain simulated sub-history plus its generative within-branch state paths ψ_d. */
interface DomainSim { history: History; psi: BranchPaths; }

/** Simulate ONE per-domain TKF92 history on the tree, CAPTURING the generative SMIDE state path per
 *  branch (which `SimulateHistory` discards).  Mirrors `simulator.ts: simulateHistoryOnce` exactly
 *  (same BFS-from-root anc→desc traversal, same `ForwardSampleBranch`/`StatePathToPairAlign` calls)
 *  but additionally records `bp.set(anc, desc, statePath)`. */
function simulateDomain(
  rng: RandomNumberGenerator, tree: Tree, branchLength: BranchLengthMap, root: Node,
  nodeName: NodeNameMap, params: TKF92Params,
): DomainSim {
  const neighbours = new Map<Node, Array<{ neighbour: Node; branch: BranchKey }>>();
  for (const bk of tree) {
    const [u, v] = parseBranch(bk);
    if (!neighbours.has(u)) neighbours.set(u, []);
    if (!neighbours.has(v)) neighbours.set(v, []);
    neighbours.get(u)!.push({ neighbour: v, branch: bk });
    neighbours.get(v)!.push({ neighbour: u, branch: bk });
  }
  const eqm = params.sub.getEqmProbs();
  const lRoot = SampleRootLength(rng, params);
  const rootSeq = SampleEqmSequence(rng, lRoot, eqm);

  const allSeqs = new Map<Node, Sequence>();
  const seqLen: SeqLenMap = new Map();
  const pairwise = new PairwiseAlignmentMap();
  const psi = new BranchPaths();
  allSeqs.set(root, rootSeq); seqLen.set(root, lRoot);

  const visited = new Set<Node>([root]);
  const queue: Node[] = [root];
  while (queue.length > 0) {
    const anc = queue.shift()!;
    const ancSeq = allSeqs.get(anc)!;
    for (const { neighbour: desc, branch } of neighbours.get(anc) ?? []) {
      if (visited.has(desc)) continue;
      visited.add(desc); queue.push(desc);
      const ell = branchLength.get(branch)!;
      const { statePath, descendant } = ForwardSampleBranch(rng, params, ell, ancSeq);
      const smideHMM = new TKF92JointPairHMM(params, ell);
      pairwise.set(anc, desc, StatePathToPairAlign(smideHMM, statePath));
      psi.set(anc, desc, statePath);   // anc→desc generative path (matches mixdomColumnOrder orientation)
      allSeqs.set(desc, descendant); seqLen.set(desc, descendant.length);
    }
  }
  const leafSeqs: NodeSeqMap = new Map();
  for (const [n, neigh] of neighbours) if (neigh.length === 1) leafSeqs.set(n, allSeqs.get(n)!);
  return { history: { tree, branchLength, nodeName, seqs: leafSeqs, seqLen, pairwise }, psi };
}

/** A simulated MixDom dataset in chain-order `{leafSeqs, presence, L}` form (gaps = −1; presence 0/1
 *  for internal nodes), keyed by node NAME — the representation `historyFromFixture`/`orderingFromFixture`
 *  (mixdom-sim-oracle.test.ts) consume. */
export interface MixDomSimData {
  leafSeqs: Map<string, number[]>;
  presence: Map<string, number[]>;
  L: number;
  nDomains: number;
}

/**
 * Simulate a MixDom dataset under `params` on the given tree (vanishing-top-level limit; reject empty
 * domains).  `maxColsPerDomain` caps each domain's column count via {@link SimulateHistory}-style
 * rejection inside `simulateDomain` is NOT applied here — instead we reject a domain that is empty
 * (0 columns) or that exceeds `maxColsPerDomain` (guards the κ→1 long-sequence tail).
 */
export function simulateMixDom(
  rng: RandomNumberGenerator, tree: Tree, branchLength: BranchLengthMap, root: Node, nodeName: NodeNameMap,
  params: MixDomParams, opts: { maxColsPerDomain?: number; maxDomains?: number; maxAttemptsPerDomain?: number } = {},
): MixDomSimData {
  const maxCols = opts.maxColsPerDomain ?? 200;
  const maxDom = opts.maxDomains ?? 50;
  const maxAtt = opts.maxAttemptsPerDomain ?? 1000;
  const kappaMain = params.kappaMain;
  const ndom = params.domains.length;

  // B ~ shifted-geometric(κ_main): start at 1, extend with prob κ_main (so B≥1, P(B=b)∝κ^{b-1}; the
  // partition Forward's κ^B(1−κ) over b≥0 conditioned on b≥1 gives the same per-extra-domain κ ratio).
  let B = 1;
  while (rng() < kappaMain) { B++; if (B > maxDom) break; }

  const leafNames: string[] = [];
  const internalNames: string[] = [];
  for (const [n, neigh] of degreeMap(tree)) {
    const nm = nodeName.nodeToName.get(n)!;
    if (neigh === 1) leafNames.push(nm); else internalNames.push(nm);
  }
  const leafSeqs = new Map<string, number[]>(leafNames.map((nm) => [nm, []]));
  const presence = new Map<string, number[]>(internalNames.map((nm) => [nm, []]));
  let L = 0;

  for (let d = 0; d < B; d++) {
    // class ~ ν (domain distribution); the per-domain TKF92 params for that class.
    const c = sampleCategorical(rng, params.domDist);
    const dom = params.domains[c];
    const ext = dom.extMatrix[0]?.[0] ?? 0;   // d3f1 F=1: single fragment-extension r_c
    const tkf: TKF92Params = { sub: dom.rateMatrix, indel: { lambda: dom.insRate, mu: dom.delRate, r: ext } } as never;

    let cols: ReturnType<typeof mixdomColumnOrder> | null = null;
    let sim: DomainSim | null = null;
    for (let att = 0; att < maxAtt; att++) {
      sim = simulateDomain(rng, tree, branchLength, root, nodeName, tkf);
      const c2 = mixdomColumnOrder(sim.history, sim.psi);
      if (c2.length >= 1 && c2.length <= maxCols) { cols = c2; break; }   // reject empty / over-long
    }
    if (cols === null || sim === null) throw new Error(`simulateMixDom: domain ${d} (class ${c}) failed to produce 1..${maxCols} columns in ${maxAtt} attempts`);

    for (const col of cols) {
      const present = ColumnNodes(col);
      const residues = ColumnResidues(col, sim.history.seqs);
      for (const nm of leafNames) {
        const node = sim.history.nodeName.nameToNode.get(nm)!;
        leafSeqs.get(nm)!.push(present.has(node) ? (residues.get(node) ?? -1) : -1);
      }
      for (const nm of internalNames) {
        const node = sim.history.nodeName.nameToNode.get(nm)!;
        presence.get(nm)!.push(present.has(node) ? 1 : 0);
      }
      L++;
    }
  }
  return { leafSeqs, presence, L, nDomains: B };
}

/** node → degree, for leaf/internal classification. */
function degreeMap(tree: Tree): Map<Node, number> {
  const deg = new Map<Node, number>();
  for (const bk of tree) { const [u, v] = parseBranch(bk); deg.set(u, (deg.get(u) ?? 0) + 1); deg.set(v, (deg.get(v) ?? 0) + 1); }
  return deg;
}

function sampleCategorical(rng: RandomNumberGenerator, w: number[]): number {
  let r = rng();
  for (let j = 0; j < w.length; j++) { r -= w[j]; if (r < 0) return j; }
  return w.length - 1;
}
