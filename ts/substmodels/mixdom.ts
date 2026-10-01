/**
 * MixDom generalised Phylo-HMM target likelihood — the O(L^2) partition Forward
 * (`\secref{mixdom}` in `doc/tex/main.tex`; upstream `~/tkf-mixdom/tkf/partition-recon.tex`).
 *
 * MixDom partitions the alignment columns into contiguous DOMAINS, each domain class carrying its own
 * TKF92 indel process and its own substitution model; the target marginalises the domain
 * segmentation by a one-dimensional O(L^2) Forward (the vanishing-top-level-indel limit ⇒ one
 * partition shared across the whole tree).  This module computes
 * `log P(MSA | tree, params) = (1-κ) Σ_d F(L,d)` (\eqref{eq:mixdom-forward}).
 *
 * Faithful to the JAX reference (the numerical oracle): the per-branch TKF state uses LAST-TOUCHED
 * CARRY — a branch is "touched" at a column iff at least one endpoint is present; an untouched column
 * (both endpoints gapped) is SKIPPED and the branch carries its last-touched state.  The per-domain
 * substitution Q is the RAW reversible `Q[a,b]=S[a,b]·π[b]` (no unit-rate normalisation — the caller
 * builds the `DenseRateMatrix` that way).  Ancestral presence is read from the sampled alignment
 * (`BuildMSA` over all nodes); no Fitch.  Validated to f64 against the JAX oracle
 * (`ts/__tests__/__data__/mixdom-oracle.json`).
 *
 * v1 scope: single site class per fragment (the plain-d3f1 case; `E(d,j,f)=U(j,d)`).  The fragment
 * Markov chain is supported for any F; a site-class mixture (`E=Σ_c classdist·U(j,c)`) is a future
 * extension (would thread a per-(column,class) `U`).
 */
import { Real, logSumExp , Util } from '../mathutil';
import { Node, Tree, parseBranch, GetTreeNodes, Parent } from '../tree';
import { History, BuildMSA } from '../history';
import { MSAColumn, ColumnNodes, ColumnResidues } from '../msa';
import { DenseRateMatrix } from '../submat';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { TKF92Params, ComputeTKFProbs, buildTKF91CondMatrixLog, buildGtrRateMatrix } from '../tkf';
import { LogTargetTerm, LikelihoodFactorOverride, factorOverrideTerm, StateSlot } from '../priors';
import { BranchPaths } from '../mcmc';
import { withIndelOrdering } from '../indel-ordering';
import { mixdomColumnOrder } from './mixdom-colorder';

// SMIDE state indices (the `SmideStateIndex` const enum is erased under swc — use literals).
const ST_S = 0, ST_M = 1, ST_I = 2, ST_D = 3, ST_E = 4;
const NEG_INF = -Infinity;
/** Untouched branch-type sentinel (both endpoints gapped at this column). */
const UNTOUCHED = -1;

/** One domain class of a MixDom model. */
export interface MixDomDomain {
  /** Per-domain TKF91 indel rates (used at zero fragment-extension; the fragment chain is separate). */
  insRate: Real;
  delRate: Real;
  /** Per-domain substitution model — a `DenseRateMatrix` the caller builds as the RAW reversible
   *  `Q[a,b]=S[a,b]·π[b]` (NO unit-rate normalisation), matching the JAX `build_Q_from_S_pi`. */
  rateMatrix: DenseRateMatrix;
  /** Fragment-extension matrix `ε^{(d)}` (F×F, row-substochastic).  F=1 for plain d3f1. */
  extMatrix: Real[][];
  /** Initial fragment distribution `φ_{d·}` (length F). */
  fragDist: Real[];
}

/** Structured-clone-safe options for the MixDom term spec (CLI / worker codec).  v1 selects the
 *  bundled model by name (only `'d3f1'` today); the live {@link MixDomParams} is loaded by the term
 *  builder, so the spec carries no class instances. */
export interface MixDomTermOpts {
  /** Bundled MixDom model to load (default `'d3f1'`). */
  model?: 'd3f1';
}

/** A MixDom model: top-level geometric ratio, domain-class weights, and the per-domain models. */
export interface MixDomParams {
  /** `κ_main = λ_main/μ_main` — the top-level geometric domain-count parameter. */
  kappaMain: Real;
  /** Domain-class distribution `ν` (length `ndom`, sums to 1). */
  domDist: Real[];
  domains: MixDomDomain[];
}

/** The virtual above-root edge transition (TKF92 singlet at ext=0): a geometric root-length process.
 *  Only the S and I rows are reachable; `κ=λ/μ`. */
function rootSingletLog(insRate: Real, delRate: Real): Real[][] {
  const kappa = insRate / delRate;
  const m = Array.from({ length: 5 }, () => new Array<Real>(5).fill(NEG_INF));
  m[ST_S][ST_I] = Util.log(kappa);       m[ST_S][ST_E] = Util.log(1 - kappa);
  m[ST_I][ST_I] = Util.log(kappa);       m[ST_I][ST_E] = Util.log(1 - kappa);
  return m;
}

/**
 * The MixDom O(L^2) partition Forward.  Returns `log P(MSA | tree, params)` over the canonical
 * `BuildMSA` column order.  NOTE: MixDom is order-sensitive over columns (the partition Forward is a
 * left-to-right scan), so the result depends on the linear column order; for concurrent insertions
 * (columns unordered in the partial order) `BuildMSA` picks one valid linearisation.  That
 * order-sensitivity is exactly what the indel-ordering plugin's auxiliary ψ resolves for joint
 * alignment sampling (P2).  Use {@link mixdomForwardLogZForColumns} to score a specific column order.
 */
export function mixdomForwardLogZ(history: History, params: MixDomParams): Real {
  return mixdomForwardLogZForColumns(BuildMSA(history), history, params);
}

/** The MixDom O(L^2) partition Forward over an EXPLICIT column order (`columns`), against the
 *  history's tree + sequences + branch lengths.  See {@link mixdomForwardLogZ}. */
export function mixdomForwardLogZForColumns(msa: MSAColumn[], history: History, params: MixDomParams): Real {
  return mixdomForwardDP(mixdomPrecompute(msa, history, params));
}

/**
 * Precomputed inputs to the MixDom O(L^2) Forward DP ({@link mixdomForwardDP}) — the per-domain
 * substitution/indel tables and per-column TKF types, factored out of
 * {@link mixdomForwardLogZForColumns} so the pure DP can be ported (Rust/WASM/WGSL, #239) while
 * sharing EXACTLY ONE precompute with the TS reference (no drift).  Index conventions: domains
 * `d∈[0,ndom)`, real branches `r∈[0,nb)`, columns `l∈[0,L)`, SMIDE states `[S,M,I,D,E]=[0,1,2,3,4]`,
 * per-domain fragtypes `f∈[0,F_d)` where `F_d = logFrag[d].length`.
 */
export interface MixDomDPInputs {
  L: number; ndom: number; nb: number;
  /** `L × ndom` per-column per-domain substitution emission `U(l,d)` (Felsenstein column log-prob). */
  logU: Real[][];
  /** `nb × ndom × 5 × 5` per-branch TKF91 conditional log-matrices (ext=0). */
  logBreal: Real[][][][];
  /** `ndom × 5 × 5` virtual root-edge singlet log-matrices. */
  logBroot: Real[][][];
  /** `ndom × F_d × F_d` log fragment-extension matrices. */
  logExt: Real[][][];
  /** `ndom × F_d` log no-extension (block-close) probabilities. */
  logNotext: Real[][];
  /** `ndom × F_d` log initial fragment distribution. */
  logFrag: Real[][];
  /** `nb × L` per-(branch,column) TKF type (`ST_M`/`ST_I`/`ST_D` or `UNTOUCHED`). */
  typeReal: number[][];
  /** `L` per-column root-edge type (`ST_I` where root present, else `UNTOUCHED`). */
  typeRoot: number[];
  /** `L` dense per-column presence-profile id (equal iff identical presence profile — the fragment
   *  same-profile test `profileId[l] === profileId[l-1]`, a dense-int form of the original
   *  `profileKey(l) === profileKey(l-1)` string compare). */
  profileId: number[];
  /** `ndom` log domain-class distribution. */
  logV: Real[];
  logKappa: Real; log1mKappa: Real;
}

/** Build the per-domain tables + per-column TKF types for the MixDom Forward (see
 *  {@link MixDomDPInputs}).  Reuses the already-ported Felsenstein column likelihood and TKF91
 *  conditional matrices; the pure DP that consumes this is {@link mixdomForwardDP}. */
export function mixdomPrecompute(msa: MSAColumn[], history: History, params: MixDomParams): MixDomDPInputs {
  const tree: Tree = history.tree;
  const nodes = Array.from(GetTreeNodes(tree));
  const root = Math.max(...nodes);
  const L = msa.length;
  const ndom = params.domains.length;
  const logKappa = Util.log(params.kappaMain);
  const log1mKappa = Util.log(1 - params.kappaMain);
  const logV = params.domDist.map((x) => Util.log(x));

  // Real branches oriented parent→child (the virtual root edge is handled separately).  Iterated in
  // CANONICAL ascending-BranchKey order so the per-column branch-increment / block-close SUMS
  // (`logBranchInc`, `logTend` in mixdomBlockG) are reproducible and match the Rust engine's
  // `mixdom_forward_logz` (which sorts the tree's BranchKeys) bit-for-bit.  Set-iteration order is
  // build-history-dependent (non-canonical); sorting only relabels the float sum (DB-neutral, within
  // the JAX-oracle 1e-8 tolerance).  See the child-order-determinism precedent.
  const branches = [...tree].sort((a, b) => a - b).map((key) => {
    const [a, b] = parseBranch(key);
    const parent = Parent(a, tree, root) === b ? b : a;
    const child = parent === a ? b : a;
    return { key, parent, child };
  });
  const nb = branches.length;

  // Per-column presence + a presence-profile key (for fragment same-profile detection); the key is
  // mapped to a dense per-column int `profileId` so the DP (and its native ports) compare ints.
  const present: Set<Node>[] = msa.map((col) => ColumnNodes(col));
  const sortedNodes = [...nodes].sort((x, y) => x - y);
  const profileKey = (j: number) => sortedNodes.map((n) => (present[j].has(n) ? '1' : '0')).join('');
  const profileIdMap = new Map<string, number>();
  const profileId: number[] = msa.map((_c, j) => {
    const key = profileKey(j);
    let id = profileIdMap.get(key);
    if (id === undefined) { id = profileIdMap.size; profileIdMap.set(key, id); }
    return id;
  });

  // Per-(branch, column) TKF type (M/D/I or UNTOUCHED), and the root edge type (I where root present).
  const typeReal: number[][] = branches.map(({ parent, child }) =>
    msa.map((_c, j) => {
      const ap = present[j].has(parent), cp = present[j].has(child);
      if (ap && cp) return ST_M;
      if (ap && !cp) return ST_D;
      if (!ap && cp) return ST_I;
      return UNTOUCHED;
    }));
  const typeRoot: number[] = msa.map((_c, j) => (present[j].has(root) ? ST_I : UNTOUCHED));

  // Per-domain precompute: U(j,d), per-branch TKF91 cond log-matrices (ext=0), fragment logs.
  const logU: Real[][] = Array.from({ length: L }, () => new Array<Real>(ndom).fill(NEG_INF));
  const logBreal: Real[][][][] = Array.from({ length: nb }, () => new Array(ndom));
  const logBroot: Real[][][] = new Array(ndom);
  const logExt: Real[][][] = new Array(ndom);
  const logNotext: Real[][] = new Array(ndom);
  const logFrag: Real[][] = new Array(ndom);
  for (let d = 0; d < ndom; d++) {
    const dom = params.domains[d];
    const prefels = precomputeFelsensteinParams(dom.rateMatrix, history.branchLength, tree, root);
    for (let j = 0; j < L; j++) {
      logU[j][d] = ColumnLogProb(ColumnResidues(msa[j], history.seqs), msa[j], tree, prefels, root);
    }
    const tkfParams: TKF92Params = { sub: dom.rateMatrix, indel: { lambda: dom.insRate, mu: dom.delRate, r: 0 } };
    for (let r = 0; r < nb; r++) {
      const t = history.branchLength.get(branches[r].key)!;
      logBreal[r][d] = buildTKF91CondMatrixLog(ComputeTKFProbs(tkfParams, t));
    }
    logBroot[d] = rootSingletLog(dom.insRate, dom.delRate);
    logFrag[d] = dom.fragDist.map((x) => Util.log(x));
    logExt[d] = dom.extMatrix.map((row) => row.map((x) => Util.log(x)));
    logNotext[d] = dom.extMatrix.map((row) => Util.log(1 - row.reduce((a, b) => a + b, 0)));
  }

  return { L, ndom, nb, logU, logBreal, logBroot, logExt, logNotext, logFrag, typeReal, typeRoot, profileId, logV, logKappa, log1mKappa };
}

/** The pure MixDom O(L^2) partition Forward DP over precomputed tables ({@link MixDomDPInputs}): the
 *  block-likelihood sweep `G[k][l][d]` (last-touched-carry TKF + fragment Markov chain) and the
 *  inter-block Forward `F(l,d) = κ ν_d Σ_{k<l} Fbar(k) G(k+1,l,d)`, returning `(1-κ) Σ_d F(L,d)` in
 *  log space.  This is the unit ported to Rust/WASM/WGSL (#239); the TS body here is the definitive
 *  reference. */
/** The block-likelihood sweep `G[k][l][d]` (flat 3-D; `NEG_INF` for `l<k`): the heavy O(L²) part of
 *  the MixDom Forward (last-touched-carry TKF + fragment Markov chain per block).  Extracted so the
 *  forward {@link mixdomForwardDP} AND the segmentation forward-backward {@link mixdomSegmentPosteriors}
 *  (#240) share one block-DP. */
export function mixdomBlockG(inp: MixDomDPInputs): Real[][][] {
  const { L, ndom, nb, logU, logBreal, logBroot, logExt, logNotext, logFrag, typeReal, typeRoot, profileId } = inp;
  // Block likelihoods G[k][l][d] (0-indexed columns; block = columns k..l inclusive).
  const G: Real[][][] = Array.from({ length: L }, () =>
    Array.from({ length: L }, () => new Array<Real>(ndom).fill(NEG_INF)));
  for (let d = 0; d < ndom; d++) {
    const F = logFrag[d].length;
    for (let k = 0; k < L; k++) {
      const lastReal = new Array<number>(nb).fill(ST_S);
      let lastRoot = ST_S;
      let Fintra = new Array<Real>(F).fill(NEG_INF);
      let prevProfile = -1;
      for (let l = k; l < L; l++) {
        // Per-column TKF increment over TOUCHED branches (carry last state across untouched).
        let logBranchInc = 0;
        for (let r = 0; r < nb; r++) {
          const t = typeReal[r][l];
          if (t !== UNTOUCHED) { logBranchInc += logBreal[r][d][lastReal[r]][t]; lastReal[r] = t; }
        }
        if (typeRoot[l] !== UNTOUCHED) { logBranchInc += logBroot[d][lastRoot][typeRoot[l]]; lastRoot = typeRoot[l]; }

        const logE = logU[l][d];   // single-class emission: E(d,l,f) = U(l,d) for every f
        if (l === k) {
          for (let g = 0; g < F; g++) Fintra[g] = logBranchInc + logFrag[d][g] + logE;
        } else {
          const same = profileId[l] === prevProfile;
          const nf = new Array<Real>(F).fill(NEG_INF);
          for (let g = 0; g < F; g++) {
            const terms: Real[] = [];
            for (let f = 0; f < F; f++) {
              const tNot = logNotext[d][f] + logBranchInc + logFrag[d][g];
              const tcol = same ? logSumExp([logExt[d][f][g], tNot]) : tNot;
              terms.push(Fintra[f] + tcol);
            }
            nf[g] = logSumExp(terms) + logE;
          }
          Fintra = nf;
        }
        prevProfile = profileId[l];

        // Block close: every branch (incl root edge) closes from its last-touched state to End.
        let logTend = 0;
        for (let r = 0; r < nb; r++) logTend += logBreal[r][d][lastReal[r]][ST_E];
        logTend += logBroot[d][lastRoot][ST_E];
        const closeTerms: Real[] = [];
        for (let f = 0; f < F; f++) closeTerms.push(Fintra[f] + logNotext[d][f]);
        G[k][l][d] = logSumExp(closeTerms) + logTend;
      }
    }
  }
  return G;
}

/** The pure MixDom O(L^2) partition Forward DP over precomputed tables ({@link MixDomDPInputs}): the
 *  block-DP {@link mixdomBlockG} plus the inter-block Forward `F(l,d) = κ ν_d Σ_{k<l} Fbar(k)
 *  G(k+1,l,d)`, returning `(1-κ) Σ_d F(L,d)` in log space.  This is the unit ported to Rust/WASM/WGSL
 *  (#239); the TS body here is the definitive reference. */
export function mixdomForwardDP(inp: MixDomDPInputs): Real {
  const { L, ndom, logV, logKappa, log1mKappa } = inp;
  if (L === 0) return log1mKappa;   // empty alignment: zero domains
  const G = mixdomBlockG(inp);

  // Inter-block Forward: F(l,d) = κ ν_d Σ_{k<l} Fbar(k) G(k+1,l,d); total = (1-κ) Σ_d F(L,d).
  const barF = new Array<Real>(L + 1).fill(NEG_INF);
  barF[0] = 0;                                            // Fbar(0) = 1
  const Farr: Real[][] = Array.from({ length: L + 1 }, () => new Array<Real>(ndom).fill(NEG_INF));
  for (let l = 1; l <= L; l++) {
    for (let d = 0; d < ndom; d++) {
      const terms: Real[] = [];
      for (let k = 0; k < l; k++) terms.push(barF[k] + G[k][l - 1][d]);   // block columns k..l-1
      Farr[l][d] = logKappa + logV[d] + logSumExp(terms);
    }
    barF[l] = logSumExp(Farr[l]);
  }
  return log1mKappa + logSumExp(Farr[L]);
}

/** Output of the MixDom segmentation forward-backward ({@link mixdomSegmentPosteriors}) — the
 *  responsibilities + segment-count statistics that the parameter-training E-step (LaTeX
 *  `\secref{mixdomtrain}`, #240) weights its per-domain sufficient statistics by. */
export interface MixDomSegmentPosteriors {
  /** `L × ndom` per-column-per-class responsibility `γ_d(j)` (PROBABILITIES, not log; `Σ_d γ_d(j)=1`). */
  gamma: Real[][];
  /** `E[D]` — expected number of domains (`≥1` for `L>0`). */
  eD: Real;
  /** `ndom` expected per-class domain count `E[n^dom_d]` (`Σ_d = E[D]`). */
  enDom: Real[];
  /** `log P(MSA | tree)` (the forward total; equals the backward total `β̄(0)` — a self-check). */
  logZ: Real;
}

/** The MixDom segmentation forward-backward (LaTeX `\secref{mixdomtrain}`, `\eqref{eq:mixdom-backward}`,
 *  `\eqref{eq:mixdom-resp}`): forward `F(l,d)`/`Fbar`, backward `β̄(l)` (β̄(L)=1-κ), then the block
 *  posteriors reduced to the per-column-per-class responsibility `γ_d(j)` (via a difference-array column
 *  scatter, O(L²·ndom)), the expected domain count `E[D]`, and the per-class counts `E[n^dom_d]`.  The
 *  shared {@link mixdomBlockG} table is reused; added cost is the O(L²·ndom) backward + reductions. */
export function mixdomSegmentPosteriors(inp: MixDomDPInputs): MixDomSegmentPosteriors {
  const { L, ndom, logV, logKappa, log1mKappa } = inp;
  if (L === 0) return { gamma: [], eD: 0, enDom: new Array<Real>(ndom).fill(0), logZ: log1mKappa };
  const G = mixdomBlockG(inp);

  // Forward (as mixdomForwardDP), retaining the F(l,d)/Fbar tables.
  const barF = new Array<Real>(L + 1).fill(NEG_INF);
  barF[0] = 0;
  const Farr: Real[][] = Array.from({ length: L + 1 }, () => new Array<Real>(ndom).fill(NEG_INF));
  for (let l = 1; l <= L; l++) {
    for (let d = 0; d < ndom; d++) {
      const terms: Real[] = [];
      for (let k = 0; k < l; k++) terms.push(barF[k] + G[k][l - 1][d]);
      Farr[l][d] = logKappa + logV[d] + logSumExp(terms);
    }
    barF[l] = logSumExp(Farr[l]);
  }
  const logZ = log1mKappa + logSumExp(Farr[L]);

  // Backward β̄(l): β̄(L)=log(1-κ); β̄(l)=logSumExp_{m>l, e}[logκ + logV_e + Ĝ(l+1..m) + β̄(m)],
  // where block columns l+1..m (1-indexed) = G[l][m-1][e] (0-indexed).
  const beta = new Array<Real>(L + 1).fill(NEG_INF);
  beta[L] = log1mKappa;
  for (let l = L - 1; l >= 0; l--) {
    const terms: Real[] = [];
    for (let m = l + 1; m <= L; m++) for (let e = 0; e < ndom; e++) terms.push(logKappa + logV[e] + G[l][m - 1][e] + beta[m]);
    beta[l] = logSumExp(terms);
  }
  // Forward-backward consistency: β̄(0) must equal the forward total log Z (\secref{mixdomtrain}).
  if (Number.isFinite(logZ) && Math.abs(beta[0] - logZ) > 1e-6 * (1 + Math.abs(logZ))) {
    throw new Error(`mixdomSegmentPosteriors: forward-backward mismatch β̄(0)=${beta[0]} vs logZ=${logZ}`);
  }

  // Per-column-per-class responsibility γ_d(c): block (k,l,d) (left boundary k∈[0,L), right boundary
  // l∈(k,L]) covers 0-indexed columns k..l-1 with mass exp(barF[k]+logκ+logV_d+G[k][l-1][d]+β̄(l)-logZ);
  // scatter each block's mass over its column span with a +/- difference array, then prefix-sum.
  const gamma: Real[][] = Array.from({ length: L }, () => new Array<Real>(ndom).fill(0));
  for (let d = 0; d < ndom; d++) {
    const diff = new Array<Real>(L + 1).fill(0);
    for (let k = 0; k < L; k++) {
      for (let l = k + 1; l <= L; l++) {
        const lm = barF[k] + logKappa + logV[d] + G[k][l - 1][d] + beta[l] - logZ;
        if (lm > NEG_INF) { const m = Util.exp(lm); diff[k] += m; diff[l] -= m; }
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) { run += diff[c]; gamma[c][d] = run; }
  }

  // E[D] = Σ_l π_bd(l) = Σ_l Fbar(l)β̄(l)/Z; E[n^dom_d] = Σ_l F(l,d)β̄(l)/Z (Σ_d = E[D]).
  let eD = 0;
  const enDom = new Array<Real>(ndom).fill(0);
  for (let l = 1; l <= L; l++) {
    eD += Util.exp(barF[l] + beta[l] - logZ);
    for (let d = 0; d < ndom; d++) enDom[d] += Util.exp(Farr[l][d] + beta[l] - logZ);
  }
  return { gamma, eD, enDom, logZ };
}

/**
 * The MixDom fixed-parameter target as an EvolMoves `LogTargetTerm` (P1: the fixed-alignment target).
 *
 * MixDom couples substitution and indel inside the partition sum, so it owns BOTH likelihood
 * factors: it returns the joint `log P(MSA|tree)` on the `'substitution-felsenstein'` factor and 0 on
 * `'indel-pairhmm'`.  Claiming both makes it mutually exclusive with the TKF-DP and MixFrag overrides
 * ({@link import('../priors').validateLikelihoodOverrideOwnership} enforces single-ownership per
 * factor).  No own sampled state in v1 (fixed `params`) ⇒ the no-own-state
 * {@link factorOverrideTerm} shape.
 *
 * TEMPERING (v1): the joint sits on the substitution factor and is therefore tempered on the
 * `T_sub` axis (`makeTargetLogLikelihood` tempers per factor name).  At the cold rung (T=1) this is
 * exact, and for a single chain it is the full target; a DEDICATED `'mixdom'` replica-tempering axis
 * (the chosen design) is a small framework follow-up — the per-factor tempering would need to read a
 * factor-declared axis name rather than the hardcoded `T_sub`/`T_indel`.  Set `T_indel = 1` on a
 * MixDom chain (the indel factor returns 0, so it is inert regardless).
 *
 * ORDERING: the forward scores the `BuildMSA` column order; for a FIXED alignment that order is
 * fixed, so the target is a pure evaluation.  Joint alignment sampling (P2) wraps this in the
 * indel-ordering plugin (`withIndelOrdering`) to carry/marginalise the column/within-gap ordering ψ.
 */
export function mixdomTarget(params: MixDomParams): LogTargetTerm {
  const jointOnSub: LikelihoodFactorOverride = async (history) => mixdomForwardLogZ(history as History, params);
  return factorOverrideTerm({
    name: 'mixdom',
    overrides: new Map<string, LikelihoodFactorOverride>([
      ['substitution-felsenstein', jointOnSub],
      ['indel-pairhmm', async () => 0],
    ]),
  });
}

/**
 * `log P(MSA|tree)` over the MixDom canonical column order (`\secref{mixdom-colorder}`) implied by the
 * within-gap ordering ψ (`ordering`): orders the columns by {@link mixdomColumnOrder} (chain order;
 * ψ within-gap, leaf-label cross-branch) and runs the partition Forward on them.  This is the
 * order-sensitive scorer the joint (H,ψ) sampler uses, distinct from {@link mixdomForwardLogZ} which
 * scores the (ψ-agnostic) `BuildMSA` order.
 */
export function mixdomForwardLogZForOrdering(history: History, params: MixDomParams, ordering: BranchPaths): Real {
  return mixdomForwardLogZForColumns(mixdomColumnOrder(history, ordering), history, params);
}

/**
 * The MixDom JOINT (H, ψ) target (P2): the fixed-parameter MixDom likelihood scored on the ψ-ordered
 * columns, composed with the indel-ordering plugin so the within-gap ordering ψ is carried/resampled
 * as auxiliary state and marginalised.  Returns a single {@link LogTargetTerm} that owns BOTH
 * likelihood factors (the joint on `'substitution-felsenstein'`, 0 on `'indel-pairhmm'`), seeds and
 * samples the `'indel.ordering'` slot, and re-scores the order-sensitive likelihood on alignment moves.
 *
 * `baseParams` is the base TKF92 model used to define the ψ path proposal (the standard order-marginal
 * TKF path posterior) and the decoupled realign — the `withIndelOrdering` correction subtracts the base
 * TKF92 of the owned factors so the joint steady state is `exp(mixdom)` exactly (the #237 fix).  In
 * practice set `baseParams.indel` to the dominant domain's indel rates (any proper TKF92 works; it only
 * shapes the ψ proposal and the decoupled-realign acceptance, not the target).
 */
export function mixdomOrderedTarget(params: MixDomParams, baseParams: TKF92Params): LogTargetTerm {
  return withIndelOrdering(baseParams, {
    name: 'mixdom',
    orderedFactorKey: 'substitution-felsenstein',
    ownedZeroFactors: ['indel-pairhmm'],
    // Fold any resampled MixDom parameters from the `extra` slots (#240, mixdom.* slots) before
    // scoring, so the parameter-training operators actually move the likelihood; with no slots set
    // this returns `params` unchanged (bit-identical to the fixed-parameter target).
    orderedLogLik: (history, ordering, extra) =>
      mixdomForwardLogZForOrdering(history as History, mixDomParamsFromSlots(params, extra), ordering),
  });
}

/** Canonical `extra`-slot names holding resampled MixDom parameters (#240, LaTeX `\secref{mixdomtrain}`).
 *  All are flat `RealArray`s; absent ⇒ the corresponding base value is kept. */
export const MIXDOM_SLOT_FREQ = 'mixdom.sub.frequencies';        // ndom×A per-domain equilibria π^(d)
export const MIXDOM_SLOT_EXCH = 'mixdom.sub.exchangeabilities';  // ndom×(A(A-1)/2) per-domain upper-tri S^(d)
export const MIXDOM_SLOT_INDEL = 'mixdom.indel';                 // ndom×2 per-domain [λ_d, μ_d]
export const MIXDOM_SLOT_KAPPA = 'mixdom.top.kappa';            // [κ_main]
export const MIXDOM_SLOT_NU = 'mixdom.top.nu';                   // ndom domain-class distribution ν

/** Upper-triangular exchangeabilities (lexicographic `a<b`) of a reversible `Q[a][b]=S[a][b]·π[b]`. */
function extractExchFlat(dense: DenseRateMatrix): Real[] {
  const A = dense.getSize(), M = dense.getMatrix(), pi = dense.getEqmProbs();
  const out: Real[] = [];
  for (let a = 0; a < A; a++) for (let b = a + 1; b < A; b++) out.push((M.get([a, b]) as number) / pi[b]);
  return out;
}

/** Rebuild {@link MixDomParams} folding any resampled MixDom parameter slots (see the `MIXDOM_SLOT_*`
 *  names) over `base`.  Each absent slot keeps the base value; per-domain `Q^(d)` is rebuilt RAW
 *  (`buildGtrRateMatrix(S,π, …, normalize=false)`) when its frequencies and/or exchangeabilities are
 *  resampled.  Returns `base` unchanged (same object) when no `mixdom.*` slot is present, so the
 *  fixed-parameter target is bit-identical. */
export function mixDomParamsFromSlots(base: MixDomParams, extra?: Map<string, StateSlot>): MixDomParams {
  if (!extra) return base;
  const fr = extra.get(MIXDOM_SLOT_FREQ)?.value as Real[] | undefined;
  const ex = extra.get(MIXDOM_SLOT_EXCH)?.value as Real[] | undefined;
  const ind = extra.get(MIXDOM_SLOT_INDEL)?.value as Real[] | undefined;
  const kap = extra.get(MIXDOM_SLOT_KAPPA)?.value as Real[] | undefined;
  const nu = extra.get(MIXDOM_SLOT_NU)?.value as Real[] | undefined;
  if (!fr && !ex && !ind && !kap && !nu) return base;
  const A = base.domains[0].rateMatrix.getSize();
  const nExch = (A * (A - 1)) / 2;
  const domains: MixDomDomain[] = base.domains.map((dom, d) => {
    let rateMatrix = dom.rateMatrix;
    if (fr || ex) {
      const pi = fr ? fr.slice(d * A, (d + 1) * A) : dom.rateMatrix.getEqmProbs();
      const S = ex ? ex.slice(d * nExch, (d + 1) * nExch) : extractExchFlat(dom.rateMatrix);
      rateMatrix = buildGtrRateMatrix(S, pi, dom.rateMatrix, false);   // RAW Q = S·π (no unit-rate norm)
    }
    return {
      insRate: ind ? ind[d * 2] : dom.insRate,
      delRate: ind ? ind[d * 2 + 1] : dom.delRate,
      rateMatrix,
      extMatrix: dom.extMatrix,
      fragDist: dom.fragDist,
    };
  });
  return { kappaMain: kap ? kap[0] : base.kappaMain, domDist: nu ? [...nu] : base.domDist, domains };
}

/** Per-domain `[λ_d, μ_d]` count in the {@link MIXDOM_SLOT_INDEL} slot (v1 d3f1 ⇒ no fragment-r). */
export const MIXDOM_INDEL_PER_DOMAIN = 2;

/** The inverse of {@link mixDomParamsFromSlots}: extract the flat `MIXDOM_SLOT_*` values from a
 *  {@link MixDomParams} (per-domain π and upper-tri exchangeabilities S, `[λ_d, μ_d]`, `[κ_main]`,
 *  domain distribution ν).  Used to SEED a parameter-training chain at the supplied model (so a chain
 *  starts at the configured MixDom model, not a uniform draw) and by the worker codec.  Round-trips
 *  through {@link mixDomParamsFromSlots} bit-for-bit on a RAW reversible `Q=S·π` (the slot-fold test
 *  pins the identity). */
export function mixDomSlotsFromParams(base: MixDomParams): {
  frequencies: Real[]; exchangeabilities: Real[]; indel: Real[]; kappaMain: Real[]; nu: Real[];
} {
  const frequencies: Real[] = [], exchangeabilities: Real[] = [], indel: Real[] = [];
  for (const dom of base.domains) {
    for (const p of dom.rateMatrix.getEqmProbs()) frequencies.push(p);
    for (const s of extractExchFlat(dom.rateMatrix)) exchangeabilities.push(s);
    indel.push(dom.insRate, dom.delRate);
  }
  return { frequencies, exchangeabilities, indel, kappaMain: [base.kappaMain], nu: [...base.domDist] };
}
