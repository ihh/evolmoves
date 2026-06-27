/**
 * Partial-presence pair Felsenstein (`pairColumnLogProbPartial`, LaTeX
 * `\secref{tkfdp-pair-ctmc}` "Partial presence"): a cap-2 pair whose two columns have
 * DIFFERENT present-node sets.  The coupling `Q_pair` is applied per branch, gated by
 * matching (both columns present at both endpoints); on any branch where a column is
 * inserted/deleted the present column evolves as a singleton.
 *
 * Validated against three independent references:
 *   (a) same-presence reduction: `P_i = P_j` ⇒ equals the joint-CTMC `pairColumnLogProb`;
 *   (b) factorable null: `H ≡ 0` ⇒ equals `ColumnLogProb(i;Q1) + ColumnLogProb(j;Q2)`
 *       (independent singletons) even for a partial-presence pair;
 *   (c) a DIRECT brute-force enumeration of the latent internal states (a different code
 *       path from the DP) on the bimodal partial pair (col0 all-present × col2 A-only),
 *       at H≠0 — coupling active on the shared spine, factorised on the indel branches.
 */
import { parseTreeAndMSA, History } from '../history';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { ColumnNodes, ColumnResidues, MSAColumn } from '../msa';
import { GetTreeNodes, SubtreeRoot, makeBranchKey, Node } from '../tree';
import { logSumExp } from '../mathutil';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { buildPairRateMatrix, pairColumnLogProb, pairColumnLogProbPartial } from '../felsenstein-paired';

const bin: Alphabet = ['0', '1'];
function rev(pi: number[], rho: number): DenseRateMatrix {
  const Q = new DenseRateMatrix(createDummyAlphabetMapping(bin), pi);
  Q.setRate(0, 1, rho * pi[1]); Q.setRate(1, 0, rho * pi[0]); Q.setNegativeDiagonal();
  return Q;
}
const k = 2;
const Q1 = rev([0.7, 0.3], 1.2);
const Q2 = rev([0.3, 0.7], 2.5);

const history: History = parseTreeAndMSA('((A:0.30,B:0.30)P:0.20,C:0.30)R;',
  new Map([['A', '0101'], ['B', '01--'], ['C', '01--'], ['P', '****'], ['R', '****']]) as never, bin).history;
const nodes = Array.from(GetTreeNodes(history.tree));
const root = nodes[nodes.length - 1];

/** All MSA columns, split by presence. */
import { BuildMSA } from '../history';
const msa = BuildMSA(history);
const presKey = (col: MSAColumn): string => Array.from(ColumnNodes(col)).sort((a, b) => a - b).join(',');
const full = msa.filter((c) => presKey(c) === presKey(msa[0]) && ColumnNodes(c).size === Math.max(...msa.map((m) => ColumnNodes(m).size)));
const gap = msa.filter((c) => ColumnNodes(c).size < ColumnNodes(full[0]).size);

/** Brute-force partial-presence pair log-likelihood by explicit summation over latent
 *  internal states (an independent reference for the DP).  `Q_pair` on doubly-matched
 *  branches; per-column factorised (match `Q`, insert `π`, delete/absent no-op) else. */
function enumeratePartial(colI: MSAColumn, colJ: MSAColumn, H: number[][]): number {
  const Pi = ColumnNodes(colI), Pj = ColumnNodes(colJ);
  const resI = ColumnResidues(colI, history.seqs), resJ = ColumnResidues(colJ, history.seqs);
  const U = [...new Set<Node>([...Pi, ...Pj])];
  const Qpair = buildPairRateMatrix(Q1, Q2, H);
  const pp = precomputeFelsensteinParams(Qpair, history.branchLength, history.tree, root);
  const p1 = precomputeFelsensteinParams(Q1, history.branchLength, history.tree, root);
  const p2 = precomputeFelsensteinParams(Q2, history.branchLength, history.tree, root);
  const logP1 = Q1.getEqmProbs().map((p) => Math.log(p));
  const logP2 = Q2.getEqmProbs().map((p) => Math.log(p));
  const pairRoot = SubtreeRoot(new Set(U), root, history.tree);
  const latent = U.filter((n) => !resI.has(n) && !resJ.has(n));   // internal (unobserved) nodes
  // state of node n under assignment `asg` (latent node → state idx): returns [c0, c2] (−1 absent)
  const stateOf = (n: Node, asg: Map<Node, number>): [number, number] => {
    const bi = Pi.has(n), bj = Pj.has(n);
    if (resI.has(n) || resJ.has(n)) return [resI.get(n) ?? -1, resJ.get(n) ?? -1];
    const s = asg.get(n)!;
    if (bi && bj) return [Math.floor(s / k), s % k];
    return bi ? [s, -1] : [-1, s];
  };
  const dimOf = (n: Node): number => (Pi.has(n) && Pj.has(n)) ? k * k : k;
  const lg = (params: typeof pp, p: Node, c: Node) => params.branchMatrixLogExponentials.get(makeBranchKey(p, c))![0];
  // cartesian product over latent states
  const terms: number[] = [];
  const rec = (idx: number, asg: Map<Node, number>): void => {
    if (idx === latent.length) {
      let lp = 0;
      // root prior
      const [r0, r2] = stateOf(pairRoot, asg);
      if (r0 >= 0 && r2 >= 0) lp += pp.logPi[r0 * k + r2]; else if (r0 >= 0) lp += logP1[r0]; else lp += logP2[r2];
      // branches
      for (const n of U) for (const c of (pp.parentToChildrenMap.get(n) ?? [])) {
        if (!Pi.has(c) && !Pj.has(c)) continue;
        if (!(Pi.has(n) || Pj.has(n))) continue;
        const [n0, n2] = stateOf(n, asg), [c0, c2] = stateOf(c, asg);
        const bothMatched = n0 >= 0 && n2 >= 0 && c0 >= 0 && c2 >= 0;
        if (bothMatched) {
          lp += lg(pp, n, c).get([n0 * k + n2, c0 * k + c2]) as number;
        } else {
          // A1 (main.tex \secref{tkfdp}): a column inserted on a branch where its partner is
          // present at the child draws from the joint's conditional (conditional-Boltzmann), not
          // the bare equilibrium.  pp.logPi is the marginal-consistent joint, so
          // log π_J(c0|c2)=logJ−logP2[c2] and log π_J(c2|c0)=logJ−logP1[c0].
          const i0in = c0 >= 0 && n0 < 0, i2in = c2 >= 0 && n2 < 0;
          if (c0 >= 0 && c2 >= 0) {
            const logJ = pp.logPi[c0 * k + c2];
            if (i0in && i2in) lp += logJ;                                                            // both born
            else if (i0in) lp += (logJ - logP2[c2]) + (lg(p2, n, c).get([n2, c2]) as number);         // col0 born, col2 matched
            else if (i2in) lp += (lg(p1, n, c).get([n0, c0]) as number) + (logJ - logP1[c0]);         // col2 born, col0 matched
            else lp += (lg(p1, n, c).get([n0, c0]) as number) + (lg(p2, n, c).get([n2, c2]) as number); // both matched
          } else if (c0 >= 0) {
            lp += n0 >= 0 ? (lg(p1, n, c).get([n0, c0]) as number) : logP1[c0];                       // col0 alone: matched / inserted (bare)
          } else if (c2 >= 0) {
            lp += n2 >= 0 ? (lg(p2, n, c).get([n2, c2]) as number) : logP2[c2];
          }
        }
      }
      terms.push(lp);
      return;
    }
    const n = latent[idx];
    for (let s = 0; s < dimOf(n); s++) { asg.set(n, s); rec(idx + 1, asg); }
    asg.delete(n);
  };
  rec(0, new Map());
  return logSumExp(terms);
}

describe('pairColumnLogProbPartial (partial-presence pair Felsenstein)', () => {
  const Hnz = [[0.9, -0.6], [-0.6, 0.9]];
  const H0 = [[0, 0], [0, 0]];

  test('reduces to the joint-CTMC pairColumnLogProb when both columns share a present set', () => {
    const ts = pairColumnLogProb(history, root, full[0], full[1], buildPairRateMatrix(Q1, Q2, Hnz));
    const partial = pairColumnLogProbPartial(history, root, full[0], full[1], Q1, Q2, Hnz);
    expect(Math.abs(ts - partial)).toBeLessThan(1e-9);
  });

  test('factorable null: at H≡0 a PARTIAL pair equals the sum of independent singletons', () => {
    const p1 = precomputeFelsensteinParams(Q1, history.branchLength, history.tree, root);
    const p2 = precomputeFelsensteinParams(Q2, history.branchLength, history.tree, root);
    const s0 = ColumnLogProb(ColumnResidues(full[0], history.seqs), full[0], history.tree, p1, root);
    const s2 = ColumnLogProb(ColumnResidues(gap[0], history.seqs), gap[0], history.tree, p2, root);
    const partial = pairColumnLogProbPartial(history, root, full[0], gap[0], Q1, Q2, H0);
    expect(Math.abs(partial - (s0 + s2))).toBeLessThan(1e-9);
  });

  test('matches a direct latent-state enumeration for a partial pair at H≠0 (and H≡0)', () => {
    for (const H of [Hnz, H0]) {
      const partial = pairColumnLogProbPartial(history, root, full[0], gap[0], Q1, Q2, H);
      const enumerated = enumeratePartial(full[0], gap[0], H);
      expect(Math.abs(partial - enumerated)).toBeLessThan(1e-9);
    }
  });

  test('is symmetric in the two columns (a partial pair scores the same either order)', () => {
    const ab = pairColumnLogProbPartial(history, root, full[0], gap[0], Q1, Q2, Hnz);
    const ba = pairColumnLogProbPartial(history, root, gap[0], full[0], Q2, Q1, transpose(Hnz));
    expect(Math.abs(ab - ba)).toBeLessThan(1e-9);
  });
});

function transpose(H: number[][]): number[][] { return H[0].map((_, j) => H.map((row) => row[j])); }
