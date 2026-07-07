/**
 * Forward-generative MixFrag cherry simulator (`\secref{mixfrag}`) — the
 * generative process whose alignment density is exactly the MixFrag indel score
 * ({@link mixfragIndelScore}), used to validate the mixture-sampling moves by SBC
 * (`_stat_sbc_mixfrag`) and detailed balance (`_stat_mixfrag_mixture_db`).
 *
 * Walks the joint `(3F+2)`-state MixFrag pair HMM ({@link mixfragPairTransLog})
 * from S to E, drawing each transition by its (normalised) row — so the latent
 * per-fragment fragtype is sampled along the way — and records the M/I/D column
 * sequence as a `PairwiseAlignment`.  This is a direct port of the reference
 * `simulate_mixfrag_cherries` (tkf-mixdom), minus the residue emissions: the
 * MixFrag indel likelihood is residue-agnostic (it depends only on the gap/length
 * structure), so the SBC of the *mixture* parameters needs only the alignment.
 *
 * For a 2-node cherry (both nodes degree 1) `mixfragIndelScore` has no
 * marginal-length correction, so it reduces to the single branch's pairwise score
 * — exactly the alignment-marginal probability the walk samples from (summing over
 * the fragtype labellings and indel orderings that share an alignment).  Generative
 * model and target therefore match, which is what makes the SBC valid.
 */
import { Integer, Real , Util } from '../mathutil';
import { RandomNumberGenerator } from '../mathutil';
import { TKF92Params, ComputeTKFProbs } from '../tkf';
import { History } from '../history';
import { Tree, makeBranchKey, Node } from '../tree';
import { NodeNameMap } from '../msa';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { MixFragMixture, mixfragPairTransLog, mixfragPairIndex } from './mixfrag';

/** Result of one cherry draw: the 2-node history + summary stats. */
export interface MixFragCherry {
  /** 2-node history (nodes 0=ancestor, 1=descendant; one branch of length t). */
  history: History;
  lenX: Integer;
  lenY: Integer;
  /** column types in alignment order (the true alignment). */
  cols: Array<'M' | 'I' | 'D'>;
  /** the full sampled state path through the (3F+2)-state pair HMM, S..E
   *  inclusive (carries the latent fragtype) — for generative-correctness checks. */
  states: number[];
}

/** Exponentiate + row-normalise a log transition matrix to a stochastic matrix.
 *  An all-`−∞` row (the absorbing E row) maps to all-zeros (never sampled from). */
function rowStochastic(logT: Real[][]): Real[][] {
  return logT.map((row) => {
    let m = -Infinity;
    for (const x of row) if (x > m) m = x;
    if (!Number.isFinite(m)) return new Array(row.length).fill(0);
    const e = row.map((x) => (Number.isFinite(x) ? Util.exp(x - m) : 0));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / s);
  });
}

/**
 * Sample one MixFrag cherry at branch length `t` under the given mixture.
 * `maxLen` guards a runaway draw (κ=λ/μ near 1); the whole cherry is resampled if
 * exceeded, so the draw stays a valid sample from the (length-unbounded) model.
 */
export function simulateMixFragCherry(
  rng: RandomNumberGenerator,
  params: TKF92Params,
  mixture: MixFragMixture,
  t: Real,
  maxLen: Integer = 4000,
): MixFragCherry {
  const F = mixture.exts.length;
  const probs = ComputeTKFProbs(params, t, true);
  const P = rowStochastic(mixfragPairTransLog(probs, mixture));
  const { S, M0, I0, D0, E } = mixfragPairIndex(F);
  const n = 3 * F + 2;
  const stateType = (idx: number): 'M' | 'I' | 'D' | null =>
    idx >= M0 && idx < I0 ? 'M' : idx >= I0 && idx < D0 ? 'I' : idx >= D0 && idx < E ? 'D' : null;

  for (;;) {
    let cur = S, xi = 0, yj = 0;
    const cols: Array<'M' | 'I' | 'D'> = [];
    const pairs: [number, number][] = [];
    const states: number[] = [S];
    let ok = true;
    for (;;) {
      let u = rng(), nxt = n - 1;
      const prow = P[cur];
      for (let k = 0; k < n; k++) { u -= prow[k]; if (u <= 0) { nxt = k; break; } }
      states.push(nxt);
      if (nxt === E) break;
      const ty = stateType(nxt)!;
      if (ty === 'M') { pairs.push([xi, yj]); xi++; yj++; }
      else if (ty === 'I') { yj++; }
      else { xi++; }                                    // 'D'
      cols.push(ty);
      cur = nxt;
      if (cols.length > maxLen) { ok = false; break; }
    }
    if (!ok) continue;                                  // runaway → resample

    const lenX = xi, lenY = yj;
    const align = new PairwiseAlignment(pairs, lenX, lenY);
    const bk = makeBranchKey(0 as Node, 1 as Node);
    const tree: Tree = new Set([bk]);
    const branchLength = new Map([[bk, t]]);
    const seqLen = new Map<Node, Integer>([[0, lenX], [1, lenY]]);
    const pairwise = new PairwiseAlignmentMap();
    pairwise.set(0 as Node, 1 as Node, align);
    const nodeName: NodeNameMap = {
      nodeToName: new Map<Node, string>([[0, 'x'], [1, 'y']]),
      nameToNode: new Map<string, Node>([['x', 0], ['y', 1]]),
    };
    const history: History = {
      tree, branchLength, nodeName, seqs: new Map<Node, never>(), seqLen, pairwise,
    };
    return { history, lenX, lenY, cols, states };
  }
}
