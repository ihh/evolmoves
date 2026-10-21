/**
 * Example consumers of {@link import('./ancestral-target').withAncestralSeqs} — the
 * summed-out-MSA seam.  Each supplies a `seqLogLik = log P_seq(all node seqs)`; the helper
 * carries the explicit MSA as the `P(align|seqs)` nuisance and samples
 * `π(H,anc) ∝ P_seq(seqs)·P(align|seqs)`.
 *
 * ## Example A — a fixed, time-independent, NON-TKF92 pair HMM (`fixedPairHMMSeqLogLik`)
 *
 * The point of this example is to make the term separation concrete: `P_seq` is computed
 * by the **Forward algorithm of a different pair HMM**, one that has nothing to do with
 * TKF92 and does not depend on branch length.  It is a memoryless (single-gap-class)
 * pair HMM: at every step it emits an aligned pair (M), a child-only residue (I), a
 * parent-only residue (D), or ends — with FIXED probabilities `(α, β, β, e=1−α−2β)`.
 * Match emissions use a fixed F81-style REVERSIBLE conditional
 * `P_sub(b|a) = (1−λ)·[a=b] + λ·π(b)`, so the joint emission `π(a)·P_sub(b|a)` is symmetric
 * (the per-branch joint is orientation-independent) and the single-sequence marginal is
 * exactly `π(a)`.  Consequences (both used below):
 *   - the joint `P(x,y)` is a genuine pair-HMM **Forward** (a 2D DP), and
 *   - the single-sequence marginal is the clean closed form
 *         `P(x) = [e/(1−β)]·ρ^{|x|}·Π_i π(x_i)`,   `ρ = (α+β)/(1−β)`
 *     (geometric length × i.i.d. composition), verified against a brute-force
 *     `Σ_y P(x,y)` in the tests.
 * `P_seq(seqs) = Π_branches P(x_pa,x_ch) / Π_nodes P_marg(x_node)^(deg−1)` — the Forward per
 * branch, and the singleton-marginal **division** that de-over-counts each internal node.
 * A real neural seq2seq model (e.g. one that scores sequences without emitting an
 * alignment) drops into the SAME `seqLogLik` slot.
 *
 * ## Example B — the TKF92 identity (`tkf92IdentitySeqLogLik`)
 *
 * `P_seq = P(seqs)_tkf92` (the TKF92 summed-out marginal, {@link
 * import('./mcmc').tkf92SummedOutSeqLogL}).  Plugged in, `withAncestralSeqs` provably
 * reproduces the ordinary base-TKF92 chain (the identity golden) — the sanity anchor that
 * the machinery is a faithful re-expression of the base model.
 */
import { Real, logSumExp , Util } from './mathutil';
import { History } from './history';
import { TKF92Params } from './tkf';
import { LogTargetTerm } from './priors';
import { parseBranch } from './tree';
import { AlignmentAuxiliaryForwardCache } from './alignment-auxiliary';
import { tkf92SummedOutSeqLogL } from './mcmc';
import { withAncestralSeqs, SeqLogLik, AlignAuxMode, nodeMarginalCorrection } from './ancestral-target';

// ---------------------------------------------------------------------------
// Example A: a fixed, time-independent, non-TKF92 pair HMM.
// ---------------------------------------------------------------------------

/** Tunables for the fixed pair HMM (all time-INDEPENDENT).  Defaults are a sensible,
 *  well-normalised set (`e = 1−α−2β > 0`, `ρ < 1`). */
export interface FixedPairHMMOpts {
  /** F81 substitution mixing in [0,1): `P_sub(b|a) = (1−λ)[a=b] + λ·π(b)`. */
  lambda?: number;
  /** Per-step probability of a Match (aligned pair). */
  alpha?: number;
  /** Per-step probability of EACH of Insert / Delete (a single gap-emission). */
  beta?: number;
}

/** A built fixed pair HMM: its joint Forward and its single-sequence marginal. */
export interface FixedPairHMM {
  /** `log P(x, y)` — the pair HMM's joint likelihood (a 2D Forward DP). */
  logJoint(x: number[], y: number[]): Real;
  /** `log P(x)` — the exact single-sequence marginal (closed form; `= Σ_y P(x,y)`). */
  logMarginal(x: number[]): Real;
  readonly lambda: number;
  readonly alpha: number;
  readonly beta: number;
}

/** Build a fixed (time-independent, non-TKF92) pair HMM over an alphabet with equilibrium
 *  `pi`.  See the module doc for the model. */
export function makeFixedPairHMM(pi: number[], opts: FixedPairHMMOpts = {}): FixedPairHMM {
  const lambda = opts.lambda ?? 0.4;
  const alpha = opts.alpha ?? 0.5;
  const beta = opts.beta ?? 0.15;
  const e = 1 - alpha - 2 * beta;
  if (e <= 0) throw new Error(`makeFixedPairHMM: need alpha+2β<1 (got α=${alpha}, β=${beta}, e=${e}).`);
  if (lambda < 0 || lambda >= 1) throw new Error(`makeFixedPairHMM: need λ∈[0,1) (got ${lambda}).`);
  const logPi = pi.map((p) => (p > 0 ? Util.log(p) : -Infinity));
  const logAlpha = Util.log(alpha), logBeta = Util.log(beta), logE = Util.log(e);
  const rho = (alpha + beta) / (1 - beta);          // < 1  ⇒  proper (Σ_L G(L) = 1)
  const logRho = Util.log(rho);
  const logMargConst = Util.log(e / (1 - beta));     // G(L) = [e/(1−β)]·ρ^L  (geometric length)

  // Symmetric joint match emission π(a)·P_sub(b|a) = (1−λ)π(a)[a=b] + λ·π(a)π(b).
  const logEmitM = (a: number, b: number): Real =>
    logPi[a] + Util.log((a === b ? 1 - lambda : 0) + lambda * pi[b]);

  const logJoint = (x: number[], y: number[]): Real => {
    const Lx = x.length, Ly = y.length;
    // T[i][j] = total forward weight of aligning x[0..i) with y[0..j) (over M/I/D).
    const T: Real[][] = Array.from({ length: Lx + 1 }, () => new Array<Real>(Ly + 1).fill(-Infinity));
    T[0][0] = 0;   // Begin
    for (let i = 0; i <= Lx; i++) {
      for (let j = 0; j <= Ly; j++) {
        if (i === 0 && j === 0) continue;
        const terms: Real[] = [];
        if (i > 0 && j > 0) terms.push(logEmitM(x[i - 1], y[j - 1]) + logAlpha + T[i - 1][j - 1]);
        if (j > 0) terms.push(logPi[y[j - 1]] + logBeta + T[i][j - 1]);   // Insert: emit y_j ~ π
        if (i > 0) terms.push(logPi[x[i - 1]] + logBeta + T[i - 1][j]);   // Delete: emit x_i ~ π
        T[i][j] = logSumExp(terms);
      }
    }
    return logE + T[Lx][Ly];   // End
  };

  const logMarginal = (x: number[]): Real => {
    let s = logMargConst + x.length * logRho;
    for (const c of x) s += logPi[c];
    return s;
  };

  return { logJoint, logMarginal, lambda, alpha, beta };
}

/** `log P_seq(all node seqs)` under a fixed pair HMM — `Σ_branches logJoint − Σ_nodes
 *  (deg−1)·logMarginal` (Forward per branch + singleton-marginal division).  Reads
 *  EXPLICIT residues at every node from the full history. */
export function fixedPairHMMSeqLogLik(hmm: FixedPairHMM): SeqLogLik {
  return (full: History): Real => {
    let v = 0;
    // CANONICAL ascending-BranchKey order (ledger reproducibility — f64 sum order; `pairwise.keys()` is
    // build-history-dependent Map-insertion order, matching the `tkf92SummedOutParts`/`tkf92AlignmentAuxTotal` fix).
    for (const branch of [...full.pairwise.keys()].sort((a, b) => a - b)) {
      const [m, n] = parseBranch(branch);
      v += hmm.logJoint(full.seqs.get(m)!, full.seqs.get(n)!);
    }
    v += nodeMarginalCorrection(full.tree, (node) => hmm.logMarginal(full.seqs.get(node)!));
    return v;
  };
}

/** Assemble the summed-out target driven by a fixed (non-TKF92, time-independent) pair
 *  HMM `P_seq` (Example A) — the demonstrator for `--summed-out-msa`.  `pi` is the
 *  equilibrium the pair HMM emits over (typically `params.sub.getEqmProbs()`). */
export function fixedPairHMMAncestralTarget(
  params: TKF92Params, pi: number[],
  opts: { hmm?: FixedPairHMMOpts; alignAux?: AlignAuxMode; resampleWeight?: Real } = {},
): LogTargetTerm {
  const hmm = makeFixedPairHMM(pi, opts.hmm);
  return withAncestralSeqs(params, {
    name: 'summedOutFixedPairHMM',
    seqLogLik: fixedPairHMMSeqLogLik(hmm),
    alignAux: opts.alignAux ?? 'tkf92',
    resampleWeight: opts.resampleWeight,
  });
}

// ---------------------------------------------------------------------------
// Example B: the TKF92 identity (recovers base-TKF92 — the identity golden).
// ---------------------------------------------------------------------------

/** `log P(seqs)_tkf92` as a {@link SeqLogLik} — the TKF92 summed-out marginal (Example B).
 *  Shares one Forward cache across evaluations at the fixed `params.sub`. */
export function tkf92IdentitySeqLogLik(params: TKF92Params): SeqLogLik {
  const cache = new AlignmentAuxiliaryForwardCache(params);
  return (full: History): Real => tkf92SummedOutSeqLogL(full, params, cache);
}

/** Assemble the summed-out target with `P_seq = P(seqs)_tkf92` (Example B) — provably
 *  reproduces the base-TKF92 chain (the identity golden). */
export function tkf92IdentityAncestralTarget(
  params: TKF92Params, opts: { alignAux?: AlignAuxMode; resampleWeight?: Real } = {},
): LogTargetTerm {
  return withAncestralSeqs(params, {
    name: 'summedOutTKF92Identity',
    seqLogLik: tkf92IdentitySeqLogLik(params),
    alignAux: opts.alignAux ?? 'tkf92',
    resampleWeight: opts.resampleWeight,
  });
}
