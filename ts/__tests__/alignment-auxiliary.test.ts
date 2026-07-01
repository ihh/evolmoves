/**
 * Acceptance bar for the two DB-critical likelihood services:
 *
 *   Service A — alignment-auxiliary factor q(a | x, y)   (ts/alignment-auxiliary.ts)
 *   Service B — summed-out-MSA target P(seqs, tree)      (ts/mcmc.ts: summedOutMSATarget)
 *
 * The DECISIVE identity (an EXACT log-space decomposition, since
 * P(a | seqs) = P(a, seqs) − P(seqs)):
 *
 *   summedOut_B(h) + tkf92AlignmentAuxTotal(h)  ==  base_explicit(h)
 *
 * to ≤ 1e-8, for ANY history h with EXPLICIT ancestral residues.  `base_explicit`
 * is the explicit-residue history likelihood
 *   base_explicit(h) = Σ_branches logPairAlignProb(jointHMM_b, a_b, δx, δy)
 *                      − Σ_nodes (deg(n)−1) · [ marginalLength(L_n) + Σ_res log π(res) ]
 * computed here INDEPENDENTLY of A and B (directly via the trusted
 * `logPairAlignProb` + `tkf92MarginalLengthLogProb` + `π`), so the identity
 * validates BOTH B and the tkf92 mode of A against the trusted base.  The per-node
 * normalization subtracts the FULL single-sequence equilibrium probability
 * `P_eqm(x_n) = marginalLength(L_n) + Σ_res log π(res)` (length AND composition):
 * the joint pair-HMM match emits `log[π(parent)·P(child|parent)]`, so each node's
 * composition is re-emitted once per incident branch and must be divided out
 * `(deg−1)` times.  This is exactly the tree-MRF factorization of the
 * explicit-residue history, so marginalizing the ancestral residues recovers
 * `makeTKFLogLikelihood` (the `makeTKF gate` test below).
 *
 * THE MODEL-CONSISTENCY GATE (the check the identity alone lacked): on random
 * tiny histories with EXPLICIT ancestral residues, enumerating the internal-node
 * residues gives
 *   Σ_anc exp( base_explicit(h) )  ==  makeTKFLogLikelihood(h_leaves_only)
 * to ≤ 1e-6.  (An earlier version of base_explicit omitted the `Σ_res log π(res)`
 * composition term; that under-counted by `Σ_nodes (deg−1)·Σ_res log π(res)` and
 * broke this gate by ~4.4 nat/branch — the identity stayed green because A, B and
 * base_explicit all shared the same wrong normalization.)
 *
 * Plus:
 *   - uniform-matches mode normalizes: Σ_a exp(log q) = 1 over all alignments of
 *     small (Lx, Ly), to 1e-12.
 *   - flat-sequence-pseudo-target × Service-A factor leaves the sequence marginal
 *     flat (a normalization check on the joint (seqs, a) measure).
 */
import {
  logUniformMatchesAuxForAlignment,
  logTkf92AlignmentAux, tkf92AlignmentAuxTotal, tkf92PairForward,
  deltaLogProfile, AlignmentAuxiliaryForwardCache, logBinom,
} from '../alignment-auxiliary';
import { summedOutMSATarget, makeTargetLogLikelihood, makeTKFLogLikelihood } from '../mcmc';
import { SimulateHistory } from '../simulator';
import { sampleAncestralSequences } from '../ancestral';
import { NodeSeqMap } from '../sequence';
import { parseNewick, GetTreeNodes, degree, parseBranch } from '../tree';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { TKF92Params, TKF92JointPairHMM, tkf92MarginalLengthLogProb } from '../tkf';
import { History } from '../history';
import { PairwiseAlignment } from '../pairalign';
import { logPairAlignProb } from '../hmm';
import { logSumExp, Real } from '../mathutil';

// ---- a random reversible DNA rate matrix (non-uniform π, non-symmetric off-diag) ----
function randomDnaParams(rng: () => number): TKF92Params {
  const alphabet = ['A', 'C', 'G', 'T'];
  const rate = new DenseRateMatrix(createDummyAlphabetMapping(alphabet));
  // Reversible Q = π_j · S_ij with a random symmetric exchangeability S and random π.
  const piRaw = [0.1 + rng(), 0.1 + rng(), 0.1 + rng(), 0.1 + rng()];
  const piSum = piRaw.reduce((a, b) => a + b, 0);
  const pi = piRaw.map((p) => p / piSum);
  const S: number[][] = Array.from({ length: 4 }, () => new Array(4).fill(0));
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) { const s = 0.2 + rng(); S[i][j] = s; S[j][i] = s; }
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) rate.setRate(i, j, pi[j] * S[i][j]);
  rate.setNegativeDiagonal();
  rate.setProbs(pi);
  // indel params: 0 < lambda < mu, 0 <= r < 1
  const mu = 0.04 + 0.06 * rng();
  const lambda = mu * (0.5 + 0.4 * rng());     // kappa in [0.5, 0.9]
  const r = 0.2 + 0.4 * rng();
  return { sub: rate, indel: { lambda, mu, r } };
}

// ---- random binary Newick over `nLeaves` leaves with random branch lengths ----
function randomNewick(nLeaves: number, rng: () => number): string {
  // Build a random binary tree by successive joins of a pool of subtrees.
  if (nLeaves === 1) return `(L0:${(0.1 + 0.6 * rng()).toFixed(4)})R:0;`;
  // pool entries are { newick, isLast } — the LAST join becomes the root `R`.
  let pool: string[] = [];
  for (let i = 0; i < nLeaves; i++) pool.push(`L${i}:${(0.1 + 0.6 * rng()).toFixed(4)}`);
  let internal = 0;
  while (pool.length > 2) {
    const i = Math.floor(rng() * pool.length);
    let j = Math.floor(rng() * (pool.length - 1)); if (j >= i) j++;
    const a = pool[i], b = pool[j];
    const rest = pool.filter((_, k) => k !== i && k !== j);
    rest.push(`(${a},${b})I${internal++}:${(0.1 + 0.6 * rng()).toFixed(4)}`);
    pool = rest;
  }
  // Exactly two subtrees remain ⇒ join them at the root `R` (no branch length).
  return `(${pool[0]},${pool[1]})R:0;`;
}

// ---- assemble a FULL-residue history: populate seqs at EVERY node (the
//      simulator discards internal residues; draw a consistent explicit ancestral
//      assignment via the exact ancestral sampler, then merge with the leaves).
//      The acceptance identity is an EXACT algebraic identity in the residues, so
//      ANY consistent explicit assignment exercises it. ----
function withExplicitAncestors(h: History, params: TKF92Params, root: number, rng: () => number): History {
  const internal = sampleAncestralSequences(h, params.sub, root, rng);
  const fullSeqs: NodeSeqMap = new Map(h.seqs);     // leaves
  for (const [n, s] of internal) fullSeqs.set(n, s); // internal nodes
  // sanity: every node now has a residue sequence whose length matches seqLen.
  for (const [n, L] of h.seqLen) {
    const s = fullSeqs.get(n);
    if (s === undefined || s.length !== L) throw new Error(`explicit-ancestor assembly length mismatch at node ${n}`);
  }
  return { ...h, seqs: fullSeqs };
}

// ---- base_explicit(h): the explicit-residue history likelihood, computed
//      INDEPENDENTLY of A and B (trusted logPairAlignProb + marginalLength + π).
//      The per-node normalization subtracts the FULL single-sequence equilibrium
//      probability `P_eqm(x_n) = marginalLength(L_n) + Σ_res log π(res)` (length
//      AND composition), because the joint pair-HMM match emits the full joint
//      `log[π(parent)·P(child|parent)]` and so re-emits each node's composition
//      once per incident branch. ----
function baseExplicit(h: History, params: TKF92Params): Real {
  const logPi = params.sub.getEqmProbs().map((p) => (p > 0 ? Math.log(p) : -Infinity));
  let v = 0;
  for (const [branch, alignment] of h.pairwise) {
    const [m, n] = parseBranch(branch);
    const x = h.seqs.get(m)!, y = h.seqs.get(n)!;
    const t = h.branchLength.get(branch)!;
    const hmm = new TKF92JointPairHMM(params, t, false);
    const px = deltaLogProfile(x, params), py = deltaLogProfile(y, params);
    v += logPairAlignProb(hmm, alignment, px, py);
  }
  for (const node of GetTreeNodes(h.tree)) {
    const deg = degree(node, h.tree);
    if (deg <= 1) continue;
    const seq = h.seqs.get(node)!;
    let comp = 0;
    for (const res of seq) comp += logPi[res];
    v -= (deg - 1) * (tkf92MarginalLengthLogProb(seq.length, params.indel, 1) + comp);
  }
  return v;
}

describe('alignment-auxiliary services A and B', () => {
  // ----------------------------------------------------------------------
  // THE ACCEPTANCE BAR: B(h) + A_total(h) == base_explicit(h) to 1e-8.
  // ----------------------------------------------------------------------
  it('summedOut_B + tkf92 A_total == base_explicit on random histories (≤ 1e-8)', async () => {
    let maxDev = 0;
    let evaluated = 0;
    const target = summedOutMSATarget();
    for (let trial = 0; trial < 60; trial++) {
      const rng = mersenneTwisterRNG(9000 + trial);
      const nLeaves = 2 + (trial % 5);              // 2..6 leaves
      const params = randomDnaParams(rng);
      const { tree, branchLengths, nodeNames } = parseNewick(randomNewick(nLeaves, rng));
      const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
      nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
      const rootNode = nameToNode.get('R')!;
      // Explicit residues at EVERY node: simulate (leaves + alignments) then
      // draw a consistent explicit ancestral assignment.
      let h: History;
      try {
        const sim = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params, 60);
        h = withExplicitAncestors(sim, params, rootNode, rng);
      } catch { continue; }    // rare: rejection cap (degenerate params); skip

      const B = await makeTargetLogLikelihood(params, { finalTarget: target })(h);
      const A = tkf92AlignmentAuxTotal(h, params);
      const base = baseExplicit(h, params);
      const dev = Math.abs((B + A) - base);
      expect(Number.isFinite(B) && Number.isFinite(A) && Number.isFinite(base)).toBe(true);
      maxDev = Math.max(maxDev, dev);
      evaluated++;
    }
    // eslint-disable-next-line no-console
    console.log(`[acceptance] B+A vs base_explicit: evaluated=${evaluated}, maxDev=${maxDev.toExponential(3)}`);
    expect(evaluated).toBeGreaterThan(20);
    expect(maxDev).toBeLessThanOrEqual(1e-8);
  });

  // ----------------------------------------------------------------------
  // THE MODEL-CONSISTENCY GATE: marginalizing the ancestral residues out of
  // base_explicit MUST recover the standard TKF92 likelihood
  // (makeTKFLogLikelihood, which sums the ancestral residues via Felsenstein):
  //
  //   Σ_anc exp( base_explicit(h) )  ==  makeTKFLogLikelihood(h_leaves_only)   (≤ 1e-6)
  //
  // This is the check the A+B identity structurally CANNOT make (A, B and
  // base_explicit share the same node normalization, so a wrong normalization is
  // invisible to it).  We enumerate every residue assignment to the internal-node
  // positions of a SIMULATED history (which fixes a consistent alignment/length
  // structure); to keep the enumeration tractable we only accept simulations
  // whose internal nodes are short (≤ 6 total residues ⇒ ≤ 4^6 terms).
  // ----------------------------------------------------------------------
  it('Σ_anc exp(base_explicit) == makeTKFLogLikelihood (marginalize ancestral residues) (≤ 1e-6)', async () => {
    // Tiny binary trees (2–4 leaves, 1–3 internal nodes) so the enumeration stays small.
    const trees = [
      '(A:0.3,B:0.5)R:0;',
      '((A:0.3,B:0.4)I:0.2,C:0.5)R:0;',
      '(((A:0.2,B:0.3)I0:0.15,C:0.4)I1:0.2,D:0.35)R:0;',
    ];
    let maxDev = 0, evaluated = 0;
    for (let trial = 0; trial < 30; trial++) {
      const rng = mersenneTwisterRNG(7000 + trial);
      const params = randomDnaParams(rng);
      const { tree, branchLengths, nodeNames } = parseNewick(trees[trial % trees.length]);
      const nameToNode = new Map<string, number>(), nodeToName = new Map<number, string>();
      nodeNames.forEach((nm, i) => { nameToNode.set(nm, i); nodeToName.set(i, nm); });
      const rootNode = nameToNode.get('R')!;
      // A leaf is a degree-1 node.  Simulate until the internal (non-leaf) nodes
      // carry ≤ 6 residues total (each ≤ 3) so Σ_anc is tractable.
      let hSim: History | undefined, internal: number[] = [];
      for (let attempt = 0; attempt < 4000 && hSim === undefined; attempt++) {
        let sim: History;
        try {
          sim = SimulateHistory(rng, tree, branchLengths, rootNode, { nameToNode, nodeToName }, params, 60);
        } catch { continue; }
        const cand = Array.from(GetTreeNodes(sim.tree)).filter((n) => degree(n, sim.tree) > 1);
        const total = cand.reduce((s, n) => s + sim.seqLen.get(n)!, 0);
        if (total <= 6 && cand.every((n) => sim.seqLen.get(n)! <= 3)) { hSim = sim; internal = cand; }
      }
      if (hSim === undefined) continue;   // couldn't find a small-enough draw; skip

      // The leaves-only history (the simulator already discards internal residues,
      // but `hSim.seqs` may carry leaf residues only — that IS what makeTKF wants:
      // it marginalizes the ancestral residues via Felsenstein over the FIXED MSA).
      const tkfLL = await makeTKFLogLikelihood(params);
      const target = await tkfLL(hSim);

      // Enumerate every residue assignment to the internal-node positions and sum
      // exp(base_explicit) over them (all consistent with hSim's fixed lengths).
      const slots: { node: number; pos: number }[] = [];
      for (const n of internal) for (let p = 0; p < hSim.seqLen.get(n)!; p++) slots.push({ node: n, pos: p });
      const alphSize = params.sub.getSize();
      const terms: Real[] = [];
      const totalAssignments = Math.pow(alphSize, slots.length);
      for (let code = 0; code < totalAssignments; code++) {
        const seqs = new Map(hSim.seqs);
        for (const n of internal) seqs.set(n, new Array<number>(hSim.seqLen.get(n)!).fill(0));
        let c = code;
        for (const s of slots) { const r = c % alphSize; c = Math.floor(c / alphSize); (seqs.get(s.node) as number[])[s.pos] = r; }
        terms.push(baseExplicit({ ...hSim, seqs }, params));
      }
      const summed = logSumExp(terms);
      const dev = Math.abs(summed - target);
      expect(Number.isFinite(summed) && Number.isFinite(target)).toBe(true);
      maxDev = Math.max(maxDev, dev);
      evaluated++;
    }
    // eslint-disable-next-line no-console
    console.log(`[makeTKF gate] Σ_anc exp(base_explicit) vs makeTKFLogLikelihood: evaluated=${evaluated}, maxDev=${maxDev.toExponential(3)}`);
    expect(evaluated).toBeGreaterThan(10);
    expect(maxDev).toBeLessThanOrEqual(1e-6);
  });

  // ----------------------------------------------------------------------
  // uniform-matches normalizes: Σ_a exp(log q) = 1 over all alignments.
  // ----------------------------------------------------------------------
  it('uniform-matches q(a|x,y) sums to 1 over all alignments of small (Lx,Ly) (≤ 1e-12)', () => {
    // Enumerate every monotone match set between [0..Lx) and [0..Ly).
    function* enumerateAlignments(Lx: number, Ly: number): Generator<PairwiseAlignment> {
      // A monotone match set = a set of pairs (x0<x1<...) with strictly increasing y.
      // Enumerate by recursion on the next allowed (x,y).
      const pairsAcc: [number, number][] = [];
      function* rec(x: number, y: number): Generator<PairwiseAlignment> {
        yield new PairwiseAlignment(pairsAcc.map((p) => [p[0], p[1]] as [number, number]), Lx, Ly);
        for (let i = x; i < Lx; i++) {
          for (let j = y; j < Ly; j++) {
            pairsAcc.push([i, j]);
            yield* rec(i + 1, j + 1);
            pairsAcc.pop();
          }
        }
      }
      yield* rec(0, 0);
    }
    let worst = 0;
    for (let Lx = 0; Lx <= 5; Lx++) {
      for (let Ly = 0; Ly <= 5; Ly++) {
        const terms: Real[] = [];
        let count = 0;
        for (const a of enumerateAlignments(Lx, Ly)) {
          terms.push(logUniformMatchesAuxForAlignment(a, Lx, Ly));
          count++;
        }
        const Z = Math.exp(logSumExp(terms));
        worst = Math.max(worst, Math.abs(Z - 1));
        // sanity: count of alignments = Σ_m C(Lx,m)·C(Ly,m) = C(Lx+Ly, Lx)
        const expectedCount = Math.round(Math.exp(logBinom(Lx + Ly, Lx)));
        expect(count).toBe(expectedCount);
      }
    }
    // eslint-disable-next-line no-console
    console.log(`[uniform] worst |Σ_a q − 1| = ${worst.toExponential(3)}`);
    expect(worst).toBeLessThanOrEqual(1e-12);
  });

  // ----------------------------------------------------------------------
  // tkf92-conditional mode is itself normalized: Σ_a exp(log q(a|x,y,t)) = 1.
  // (A direct check that A's numerator/denominator are consistent.)
  // ----------------------------------------------------------------------
  it('tkf92-conditional q(a|x,y,t) sums to 1 over all alignments (≤ 1e-9)', () => {
    function* enumerateAlignments(Lx: number, Ly: number): Generator<PairwiseAlignment> {
      const pairsAcc: [number, number][] = [];
      function* rec(x: number, y: number): Generator<PairwiseAlignment> {
        yield new PairwiseAlignment(pairsAcc.map((p) => [p[0], p[1]] as [number, number]), Lx, Ly);
        for (let i = x; i < Lx; i++) for (let j = y; j < Ly; j++) {
          pairsAcc.push([i, j]); yield* rec(i + 1, j + 1); pairsAcc.pop();
        }
      }
      yield* rec(0, 0);
    }
    const rng = mersenneTwisterRNG(123);
    const params = randomDnaParams(rng);
    let worst = 0, worstNeutral = 0;
    for (const [Lx, Ly] of [[2, 3], [3, 3], [4, 2]] as [number, number][]) {
      const x = Array.from({ length: Lx }, () => Math.floor(rng() * 4));
      const y = Array.from({ length: Ly }, () => Math.floor(rng() * 4));
      const t = 0.3 + rng();
      for (const neutral of [false, true]) {
        const terms: Real[] = [];
        for (const a of enumerateAlignments(Lx, Ly))
          terms.push(logTkf92AlignmentAux(a, x, y, t, params, { substitutionNeutral: neutral }));
        const dev = Math.abs(Math.exp(logSumExp(terms)) - 1);
        if (neutral) worstNeutral = Math.max(worstNeutral, dev); else worst = Math.max(worst, dev);
      }
    }
    // eslint-disable-next-line no-console
    console.log(`[tkf92-cond] worst |Σ_a q − 1|: full=${worst.toExponential(3)}, neutral=${worstNeutral.toExponential(3)}`);
    expect(worst).toBeLessThanOrEqual(1e-9);
    expect(worstNeutral).toBeLessThanOrEqual(1e-9);
  });

  // ----------------------------------------------------------------------
  // Flat-sequence-pseudo-target × Service-A factor leaves the sequence marginal
  // flat.  Argument: a normalized q(a|x,y) means Σ_a P_seq(x,y)·q(a|x,y) =
  // P_seq(x,y) for EVERY (x,y).  We verify the conditional normalizes (so the
  // a-marginal of the joint collapses back to the pseudo-target unchanged) on a
  // pseudo-target that is FLAT over sequences.
  // ----------------------------------------------------------------------
  it('flat sequence pseudo-target × A factor: a-marginal collapses to the (flat) seq marginal', () => {
    function* enumerateAlignments(Lx: number, Ly: number): Generator<PairwiseAlignment> {
      const pairsAcc: [number, number][] = [];
      function* rec(x: number, y: number): Generator<PairwiseAlignment> {
        yield new PairwiseAlignment(pairsAcc.map((p) => [p[0], p[1]] as [number, number]), Lx, Ly);
        for (let i = x; i < Lx; i++) for (let j = y; j < Ly; j++) {
          pairsAcc.push([i, j]); yield* rec(i + 1, j + 1); pairsAcc.pop();
        }
      }
      yield* rec(0, 0);
    }
    const rng = mersenneTwisterRNG(777);
    const params = randomDnaParams(rng);
    // Flat sequence pseudo-target: P_seq(x,y) = const (= 0 in log) for the two
    // chosen sequences.  Joint(seqs, a) = P_seq(seqs) + log q(a|seqs).  Summing
    // the joint over a must return P_seq(seqs) EXACTLY (= 0 here) because q
    // normalizes — that is the "carries the alignment as a nuisance without
    // biasing the sequence marginal" property.
    let worst = 0;
    for (const [Lx, Ly] of [[2, 2], [3, 2], [1, 3]] as [number, number][]) {
      const x = Array.from({ length: Lx }, () => Math.floor(rng() * 4));
      const y = Array.from({ length: Ly }, () => Math.floor(rng() * 4));
      const t = 0.5;
      const P_seq_flat = 0;     // log const
      const jointTerms: Real[] = [];
      for (const a of enumerateAlignments(Lx, Ly))
        jointTerms.push(P_seq_flat + logTkf92AlignmentAux(a, x, y, t, params));
      const aMarginal = logSumExp(jointTerms);   // should equal P_seq_flat = 0
      worst = Math.max(worst, Math.abs(aMarginal - P_seq_flat));
    }
    // eslint-disable-next-line no-console
    console.log(`[flat-marginal] worst |a-marginal − seq-marginal| = ${worst.toExponential(3)}`);
    expect(worst).toBeLessThanOrEqual(1e-9);
  });

  // ----------------------------------------------------------------------
  // Cache: an alignment-only re-eval reuses Forwards (hit); a branch-length
  // change misses.
  // ----------------------------------------------------------------------
  it('per-branch Forward cache: alignment-stable re-eval hits; t-change misses', () => {
    const rng = mersenneTwisterRNG(55);
    const params = randomDnaParams(rng);
    const x = [0, 1, 2], y = [1, 2];
    const cache = new AlignmentAuxiliaryForwardCache(params);
    const v1 = cache.forward(x, y, 0.4);
    const v2 = cache.forward(x, y, 0.4);     // same key ⇒ hit
    expect(v2).toBe(v1);
    const v3 = cache.forward(x, y, 0.7);     // different t ⇒ miss, new value
    expect(v3).not.toBe(v1);
    // Direct (uncached) Forward agrees with the cached value.
    expect(Math.abs(cache.forward(x, y, 0.4) - tkf92PairForward(x, y, 0.4, params))).toBeLessThan(1e-12);
    const st = cache.stats();
    expect(st.hits).toBeGreaterThanOrEqual(1);
    expect(st.misses).toBeGreaterThanOrEqual(2);
  });
});
