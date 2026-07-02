/**
 * F3.6(b) — MASCO / MASCOT structured-coalescent tree prior
 * (Müller, Rasmussen, Stadler 2017, "The structured coalescent and its approximations").
 *
 * A Mode-2 `LogTargetTerm`: a genealogy prior on the timed tree in which lineages carry a discrete
 * DEME (geographic location, from F1.6 `leafAnnotations['phylogeography.deme']`), the demes coalesce
 * within-deme at rate `1/Ne_k` and migrate between demes at rate `M_{kl}`.  The exact structured
 * coalescent marginalises the per-lineage deme states by an intractable sum; MASCOT is the standard
 * first-order approximation that propagates, backward in time, a per-lineage deme-PROBABILITY vector
 * `p` (the point of the approximation):
 *
 *   - at the present each leaf-lineage is a one-hot at its observed deme;
 *   - over an interval of width `w` each lineage's `p` migrates, `p ← \exp(w\,G^\top)\,p`
 *     (`G` the backward migration generator), and the log-density accrues the no-coalescence
 *     penalty `-\int \sum_k (1/Ne_k)\sum_{a<b} p_{a,k}p_{b,k}\,dt`;
 *   - at a coalescence of lineages `a,b` it accrues `+\log \sum_k (1/Ne_k) p_{a,k}p_{b,k}` and the
 *     merged lineage gets `p_k \propto (1/Ne_k) p_{a,k} p_{b,k}`.
 *
 * At `K = 1` (one deme, or migration → the same single deme) every `p` is `[1]`, the migration is
 * trivial, and the density collapses EXACTLY to the Kingman coalescent
 * (`coalescentLogDensity`) — the load-bearing reduction the DB gate pins.
 *
 * Ownership: reads `tree.nodeTimes`; OWNS `mascot.Ne` (length K) + `mascot.migration` (the K(K−1)
 * off-diagonal backward rates).  `ownsTreePrior` ⇒ single-ownership vs the coalescent / Yule / …
 * (`validateTreePriorOwnership`).  v1: contemporaneous tips (all leaves at age 0), constant Ne + M.
 */
import * as math from 'mathjs';
import { Tree, Node, degree, GetTreeNodes, Children } from '../tree';
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { nodeTimesFromState } from '../tree-state';
import { Real, RandomNumberGenerator } from '../mathutil';

export const MASCOT_NE_SLOT = 'mascot.Ne';            // (K,) per-deme effective sizes
export const MASCOT_MIG_SLOT = 'mascot.migration';    // (K(K−1),) off-diagonal backward rates, row-major (k≠l)

/** Build the K×K backward migration generator `G` (rows sum 0) from the `K(K−1)` off-diagonal rates
 *  (row-major over `k`, skipping `k=l`). */
export function migrationGenerator(migOffdiag: number[], K: number): number[][] {
  const G = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  let idx = 0;
  for (let k = 0; k < K; k++) { let row = 0; for (let l = 0; l < K; l++) if (l !== k) { const r = migOffdiag[idx++]; G[k][l] = r; row += r; } G[k][k] = -row; }
  return G;
}

/** The MASCOT structured-coalescent log-density (the data part, without the Ne / migration priors).
 *  `demeOf` maps each LEAF node to its deme index in `[0,K)`; `Ne` length K; `migOffdiag` length
 *  K(K−1); `nSub` sub-steps per interval for the no-coalescence integral (K=1 is exact at any nSub). */
export function mascotLogDensity(
  tree: Tree, nodeTimes: Map<Node, Real>, demeOf: Map<Node, number>, Ne: number[], migOffdiag: number[], nSub = 16,
): Real {
  const K = Ne.length;
  for (const ne of Ne) if (!(ne > 0) || !Number.isFinite(ne)) return -Infinity;
  const invNe = Ne.map((ne) => 1 / ne);
  const G = migrationGenerator(migOffdiag, K);
  const Gt = math.transpose(math.matrix(G)) as math.Matrix;   // p evolves as dp/dt = Gᵀ p

  // Lineages: leaves at age 0 (one-hot), internal nodes formed at their age by merging children.
  const p = new Map<Node, number[]>();       // node → deme-prob vector
  const extant = new Set<Node>();
  const internal: { node: Node; age: number }[] = [];
  for (const n of GetTreeNodes(tree)) {
    if (degree(n, tree) <= 1) {               // leaf
      const d = demeOf.get(n);
      if (d === undefined || d < 0 || d >= K) throw new Error(`mascotLogDensity: leaf ${n} has no valid deme (got ${d}, K=${K})`);
      const v = new Array<number>(K).fill(0); v[d] = 1;
      p.set(n, v); extant.add(n);
    } else {
      const t = nodeTimes.get(n);
      if (t === undefined) throw new Error(`mascotLogDensity: missing age for internal node ${n}`);
      internal.push({ node: n, age: t });
    }
  }
  internal.sort((a, b) => a.age - b.age);
  if (internal.length === 0) return 0;          // a single leaf (no coalescences)
  const root = internal[internal.length - 1].node;   // the coalescent root = the oldest (max-age) node

  let logD = 0, prevAge = 0;
  for (const { node: v, age: tv } of internal) {
    const w = tv - prevAge;
    if (w < 0) return -Infinity;              // time-order violation
    if (w > 0 && extant.size >= 2) {
      // Sub-stepped migration + left-point no-coalescence penalty over [prevAge, tv].
      const dt = w / nSub;
      const Pstep = math.expm(math.multiply(Gt, dt) as math.Matrix) as math.Matrix;   // one expm per interval
      const ext = [...extant];
      for (let s = 0; s < nSub; s++) {
        // penalty = Σ_{a<b} Σ_k invNe_k p_a,k p_b,k, with the CURRENT p (left point).
        let rate = 0;
        for (let i = 0; i < ext.length; i++) for (let j = i + 1; j < ext.length; j++) {
          const pa = p.get(ext[i])!, pb = p.get(ext[j])!;
          let r = 0; for (let k = 0; k < K; k++) r += invNe[k] * pa[k] * pb[k];
          rate += r;
        }
        logD -= rate * dt;
        for (const n of ext) p.set(n, (math.multiply(Pstep, p.get(n)!).valueOf() as number[]));
      }
    }
    // Coalescence at tv: the two children of v merge.
    const kids = Children(v, tree, root);
    if (kids.length !== 2) throw new Error(`mascotLogDensity: internal node ${v} has ${kids.length} children (need a binary node)`);
    const [c1, c2] = kids;
    const pa = p.get(c1)!, pb = p.get(c2)!;
    let lambda = 0; const merged = new Array<number>(K).fill(0);
    for (let k = 0; k < K; k++) { const m = invNe[k] * pa[k] * pb[k]; merged[k] = m; lambda += m; }
    if (!(lambda > 0)) return -Infinity;       // the two lineages share no deme support
    logD += Math.log(lambda);
    for (let k = 0; k < K; k++) merged[k] /= lambda;
    extant.delete(c1); extant.delete(c2);
    p.set(v, merged); extant.add(v);
    prevAge = tv;
  }
  return logD;
}

/** log prior on the per-deme `Ne`: `1/Ne_k ~ Exp(neHyperRate)` iid (Jacobian 1/Ne_k²). */
function neLogPrior(Ne: number[], neHyperRate: number): Real {
  let lp = 0;
  for (const ne of Ne) { if (!(ne > 0) || !Number.isFinite(ne)) return -Infinity; lp += Math.log(neHyperRate) - neHyperRate / ne - 2 * Math.log(ne); }
  return lp;
}
/** log prior on the migration rates: `M_{kl} ~ Exp(migPriorRate)` iid. */
function migLogPrior(migOffdiag: number[], migPriorRate: number): Real {
  let lp = 0;
  for (const m of migOffdiag) { if (m < 0 || !Number.isFinite(m)) return -Infinity; lp += Math.log(migPriorRate) - migPriorRate * m; }
  return lp;
}

function sampleNormal(rng: RandomNumberGenerator): Real { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2); }

/** log-scale random-walk MH on one entry of a positive-vector slot (`x' = x·e^{σz}`, logHR = σz). */
class PositiveVectorSlide implements Operator {
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  constructor(readonly name: string, private slot: string, private sigma: Real, readonly weight: Real) {}
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(this.slot)?.value as number[] | undefined;
    if (!cur || cur.length === 0) return { proposed: state, logHR: 0 };
    const i = Math.min(cur.length - 1, Math.floor(rng() * cur.length));
    const z = this.sigma * sampleNormal(rng);
    const next = cur.slice(); next[i] = cur[i] * Math.exp(z);
    const extra = new Map(state.extra); extra.set(this.slot, { kind: 'RealArray', value: next });
    return { proposed: { history: state.history, extra }, logHR: z };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = Math.min(10, Math.max(1e-3, this.sigma * Math.exp(a.acceptanceRate - 0.44))); }
}

/** Read the per-leaf deme index from `history.leafAnnotations[kind]` mapped through `demes`. */
export function leafDemes(history: History, kind: string, demes: string[]): Map<Node, number> {
  const ann = history.leafAnnotations?.get(kind);
  if (!ann) throw new Error(`mascotTerm: no '${kind}' leaf annotations on this history`);
  const index = new Map(demes.map((d, i) => [d, i] as const));
  const out = new Map<Node, number>();
  for (const [node, value] of ann) {
    const d = index.get(String(value));
    if (d === undefined) throw new Error(`mascotTerm: leaf deme '${String(value)}' not in demes [${demes.join(',')}]`);
    out.set(node, d);
  }
  return out;
}

/** Options for {@link mascotTerm}. */
export interface MascotOpts {
  /** Deme labels (the K locations), in the order Ne / migration index them. */
  demes: string[];
  /** Leaf-annotation kind holding the deme (default `'phylogeography.deme'`). */
  annotationKind?: string;
  /** Initial per-deme Ne (default 1 each) + off-diagonal migration rates (default 0.1 each). */
  initNe?: number[]; initMig?: number[];
  /** `1/Ne_k ~ Exp(neHyperRate)` (default 1); `M_{kl} ~ Exp(migPriorRate)` (default 1). */
  neHyperRate?: Real; migPriorRate?: Real;
  /** Move weights + step + integration sub-steps. */
  neWeight?: Real; migWeight?: Real; neSigma?: Real; migSigma?: Real; nSub?: number;
}

/** The MASCOT structured-coalescent tree-prior term. */
export function mascotTerm(opts: MascotOpts): LogTargetTerm {
  const kind = opts.annotationKind ?? 'phylogeography.deme';
  const demes = opts.demes;
  const K = demes.length;
  if (K < 1) throw new Error(`mascotTerm: need ≥1 deme, got ${K}`);
  const nOff = K * (K - 1);
  const neHyperRate = opts.neHyperRate ?? 1, migPriorRate = opts.migPriorRate ?? 1;
  const nSub = opts.nSub ?? 16;
  const ne0 = opts.initNe ?? new Array<number>(K).fill(1);
  const mig0 = opts.initMig ?? new Array<number>(nOff).fill(0.1);

  const logProb = (state: ChainState): Real => {
    const nodeTimes = nodeTimesFromState(state.extra);
    if (nodeTimes === undefined) throw new Error('mascotTerm requires Mode 2 (tree.nodeTimes)');
    const Ne = state.extra.get(MASCOT_NE_SLOT)!.value as number[];
    const mig = state.extra.get(MASCOT_MIG_SLOT)!.value as number[];
    const prior = neLogPrior(Ne, neHyperRate) + migLogPrior(mig, migPriorRate);
    if (prior === -Infinity) return -Infinity;
    const demeOf = leafDemes(state.history, kind, demes);
    return prior + mascotLogDensity(state.history.tree, nodeTimes, demeOf, Ne, mig, nSub);
  };

  const operators: Operator[] = [new PositiveVectorSlide('mascot.NeSlide', MASCOT_NE_SLOT, opts.neSigma ?? 0.4, opts.neWeight ?? 1)];
  if (nOff > 0) operators.push(new PositiveVectorSlide('mascot.migSlide', MASCOT_MIG_SLOT, opts.migSigma ?? 0.4, opts.migWeight ?? 1));

  return {
    name: `mascot[${kind}]`,
    stateSchema: [
      { slotName: MASCOT_NE_SLOT, kind: 'RealArray' },
      { slotName: MASCOT_MIG_SLOT, kind: 'RealArray' },
    ],
    requiredConstraints: {},
    providesTimeCalibration: true,    // the 1/Ne coalescent term fixes the time scale (\secref{calibration})
    ownsTreePrior: true,              // F3.6: single genealogy-prior ownership (vs coalescent / Yule / …)
    logProb,
    logProbDecomposed: (state: ChainState) => new Map<string, Real>([['tree-prior', logProb(state)]]),
    operators,
    sampleInitial: (_rng: RandomNumberGenerator): Map<string, StateSlot> => new Map<string, StateSlot>([
      [MASCOT_NE_SLOT, { kind: 'RealArray', value: [...ne0] }],
      [MASCOT_MIG_SLOT, { kind: 'RealArray', value: [...mig0] }],
    ]),
  };
}
