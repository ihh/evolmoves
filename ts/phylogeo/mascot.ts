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
 * (`validateTreePriorOwnership`).  Serially-sampled (dated) OR contemporaneous tips; constant M, and
 * a per-deme effective size that is either constant OR a piecewise-constant skyline `Ne_i(t)` over
 * time intervals (`\secref{mascoskyline}`, the structured-coalescent analog of BDSKY's `R_e(t)`).
 */
import * as math from 'mathjs';
import { Tree, Node, degree, GetTreeNodes, Children } from '../tree';
import { History } from '../history';
import { ChainState, StateSlot, LogTargetTerm, Operator, EffectClass } from '../priors';
import { nodeTimesFromState } from '../tree-state';
import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { type Move } from '../moves/move';
import { paramSlideDescriptor, type MoveDescriptor } from '../moves/move-descriptor';
import { intervalOf, equidistantChangeTimes } from '../timetree/bdsky';

export const MASCOT_NE_SLOT = 'mascot.Ne';            // (K,) per-deme sizes, or (L·K,) skyline [interval][deme]
export const MASCOT_MIG_SLOT = 'mascot.migration';    // (K(K−1),) off-diagonal backward rates, row-major (k≠l)

/** Build the K×K backward migration generator `G` (rows sum 0) from the `K(K−1)` off-diagonal rates
 *  (row-major over `k`, skipping `k=l`). */
export function migrationGenerator(migOffdiag: number[], K: number): number[][] {
  const G = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  let idx = 0;
  for (let k = 0; k < K; k++) { let row = 0; for (let l = 0; l < K; l++) if (l !== k) { const r = migOffdiag[idx++]; G[k][l] = r; row += r; } G[k][k] = -row; }
  return G;
}

/** A piecewise-constant skyline `Ne_i(t)` for MASCO (`\secref{mascoskyline}`): the structured-
 *  coalescent analog of BDSKY's `R_e(t)`.  Backward time is split into `L` intervals by the `L−1`
 *  interior change-times (ages, ascending, present→past), each interval carrying its own per-deme
 *  effective sizes.  `neByInterval[l][k]` = Ne of deme `k` in interval `l` (interval 0 = present-day). */
export interface MascoSkyline {
  changeTimesAsc: number[];     // L−1 interior change-times (ages, ascending); [] for L=1
  neByInterval: number[][];     // [L][K] per-interval per-deme effective sizes Ne (present→past)
}

/** The MASCOT structured-coalescent log-density (the data part, without the Ne / migration priors).
 *  `demeOf` maps each LEAF node to its deme index in `[0,K)`; `Ne` length K; `migOffdiag` length
 *  K(K−1); `nSub` sub-steps per interval for the no-coalescence integral (K=1 is exact at any nSub).
 *
 *  With `skyline` supplied the per-deme size becomes piecewise-constant in time (`\secref{mascoskyline}`):
 *  the coalescence + no-coalescence contributions read `1/Ne_i(t)` at the event's / sub-step's age (the
 *  migration is untouched).  Absent `skyline` (the default) there is a single interval reusing the constant
 *  `Ne`, BIT-IDENTICAL to the pre-skyline path — and a single-interval `skyline` reduces to it too. */
export function mascotLogDensity(
  tree: Tree, nodeTimes: Map<Node, Real>, demeOf: Map<Node, number>, Ne: number[], migOffdiag: number[], nSub = 16,
  skyline?: MascoSkyline,
): Real {
  const K = Ne.length;
  // Per-interval per-deme sizes: no skyline ⇒ ONE interval reusing `Ne` (bit-identical to the
  // pre-skyline path); a skyline supplies the change-times + per-interval sizes.
  const changeTimesAsc = skyline ? skyline.changeTimesAsc : [];
  const neByInterval = skyline ? skyline.neByInterval : [Ne];
  for (const row of neByInterval) {
    if (row.length !== K) return -Infinity;
    for (const ne of row) if (!(ne > 0) || !Number.isFinite(ne)) return -Infinity;
  }
  const invNeByInterval = neByInterval.map((row) => row.map((ne) => 1 / ne));
  // `1/Ne` for the deme vector active at `age`; the single-interval / no-skyline case returns the
  // same array for every age (⇒ the arithmetic below is identical to the constant-Ne code).
  const invNeAt = (age: number): number[] => invNeByInterval[intervalOf(age, changeTimesAsc)];
  const G = migrationGenerator(migOffdiag, K);
  const Gt = math.transpose(math.matrix(G)) as math.Matrix;   // p evolves as dp/dt = Gᵀ p

  // Lineages walk the MERGED sampling+coalescence timeline (\secref{masco} serial walk): a leaf
  // enters as a one-hot p in its deme at its (possibly dated) sampling age; internal nodes merge
  // their children at their age.  For contemporaneous data every leaf is sampled at 0, so all
  // enter at time 0 with zero-width intervals and only coalescences remain — BIT-IDENTICAL to
  // the old all-leaves-extant-at-0 walk.
  const p = new Map<Node, number[]>();       // node → deme-prob vector
  const extant = new Set<Node>();
  type Ev = { node: Node; age: number; sample: boolean };
  const events: Ev[] = [];
  let root: Node | undefined; let rootAge = -Infinity;
  for (const n of GetTreeNodes(tree)) {
    const t = nodeTimes.get(n);
    if (t === undefined) throw new Error(`mascotLogDensity: missing age for node ${n}`);
    if (degree(n, tree) <= 1) {               // leaf = sampling event
      const d = demeOf.get(n);
      if (d === undefined || d < 0 || d >= K) throw new Error(`mascotLogDensity: leaf ${n} has no valid deme (got ${d}, K=${K})`);
      events.push({ node: n, age: t, sample: true });
    } else {                                   // internal = coalescence event
      events.push({ node: n, age: t, sample: false });
      if (t > rootAge) { rootAge = t; root = n; }   // root = oldest internal node (for orientation)
    }
  }
  if (root === undefined) return 0;             // a single leaf (no coalescences)
  // Sort by age; at ties a sampling precedes a coalescence (a lineage must exist to coalesce).
  events.sort((a, b) => (a.age - b.age) || (a.sample === b.sample ? 0 : a.sample ? -1 : 1));

  let logD = 0, prevAge = events[0].age;
  for (const ev of events) {
    const w = ev.age - prevAge;
    if (w < 0) return -Infinity;              // time-order violation
    if (w > 0 && extant.size >= 1) {
      // Migrate every extant lineage over [prevAge, ev.age]; when ≥2 lineages coexist also accrue
      // the sub-stepped left-point no-coalescence penalty (a lone lineage just migrates).
      const substep = extant.size >= 2;
      const steps = substep ? nSub : 1;
      const dt = w / steps;
      const Pstep = math.expm(math.multiply(Gt, dt) as math.Matrix) as math.Matrix;
      const ext = [...extant];
      for (let s = 0; s < steps; s++) {
        if (substep) {
          const invNe = invNeAt(prevAge + s * dt);   // left-point interval Ne(t) (skyline; else constant)
          let rate = 0;   // penalty = Σ_{a<b} Σ_k invNe_k p_a,k p_b,k (current, left-point).
          for (let i = 0; i < ext.length; i++) for (let j = i + 1; j < ext.length; j++) {
            const pa = p.get(ext[i])!, pb = p.get(ext[j])!;
            let r = 0; for (let k = 0; k < K; k++) r += invNe[k] * pa[k] * pb[k];
            rate += r;
          }
          logD -= rate * dt;
        }
        for (const n of ext) p.set(n, (math.multiply(Pstep, p.get(n)!).valueOf() as number[]));
      }
    }
    if (ev.sample) {                           // a leaf-lineage enters as a one-hot in its deme
      const d = demeOf.get(ev.node)!;
      const v = new Array<number>(K).fill(0); v[d] = 1;
      p.set(ev.node, v); extant.add(ev.node);
    } else {                                   // coalescence: the two children of ev.node merge
      const kids = Children(ev.node, tree, root);
      // Non-binary coalescence: out-of-support ⇒ clean −∞ reject (Layer-2 backstop). The
      // pairwise structured coalescent is only defined on ROOTED-BINARY trees; the descriptor's
      // `requiresBinaryTree` flag normalises the warm-start (root insertion) so this never fires
      // on a well-formed run — it guards a stray proposal instead of crashing the chain.
      if (kids.length !== 2) return -Infinity;
      const [c1, c2] = kids;
      const pa = p.get(c1)!, pb = p.get(c2)!;
      const invNe = invNeAt(ev.age);   // interval Ne(t) at the coalescence age (skyline; else constant)
      let lambda = 0; const merged = new Array<number>(K).fill(0);
      for (let k = 0; k < K; k++) { const m = invNe[k] * pa[k] * pb[k]; merged[k] = m; lambda += m; }
      if (!(lambda > 0)) return -Infinity;     // the two lineages share no deme support
      logD += Util.log(lambda);
      for (let k = 0; k < K; k++) merged[k] /= lambda;
      extant.delete(c1); extant.delete(c2);
      p.set(ev.node, merged); extant.add(ev.node);
    }
    prevAge = ev.age;
  }
  return logD;
}

/** log prior on the per-deme `Ne`: `1/Ne_k ~ Exp(neHyperRate)` iid (Jacobian 1/Ne_k²). */
function neLogPrior(Ne: number[], neHyperRate: number): Real {
  let lp = 0;
  for (const ne of Ne) { if (!(ne > 0) || !Number.isFinite(ne)) return -Infinity; lp += Util.log(neHyperRate) - neHyperRate / ne - 2 * Util.log(ne); }
  return lp;
}
/** log prior on the migration rates: `M_{kl} ~ Exp(migPriorRate)` iid. */
function migLogPrior(migOffdiag: number[], migPriorRate: number): Real {
  let lp = 0;
  for (const m of migOffdiag) { if (m < 0 || !Number.isFinite(m)) return -Infinity; lp += Util.log(migPriorRate) - migPriorRate * m; }
  return lp;
}

function sampleNormal(rng: RandomNumberGenerator): Real { const u1 = Math.max(rng(), 1e-300), u2 = rng(); return Math.sqrt(-2 * Util.log(u1)) * Util.cos(2 * Math.PI * u2); }

/** log-scale random-walk MH on one entry of a positive-vector slot (`x' = x·e^{σz}`, logHR = σz).
 *  Exported so sibling structured tree-prior terms (e.g. BDMM's migration-rate slide,
 *  `ts/timetree/bdmm.ts`) reuse the SAME move rather than copy it. */
export class PositiveVectorSlide implements Move {
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor;
  constructor(readonly name: string, private slot: string, private sigma: Real, readonly weight: Real) {
    this.descriptor = paramSlideDescriptor({
      name, cliFlag: `--weight-${name}`, weightKey: `weight_${name}`, label: name,
      summary: `Multiplicative log-space random-walk Metropolis slide on one entry of the positive-vector slot '${slot}'.`,
    });
  }
  /** Explicit adaptation state (the `sigma` step size) — serialized so it survives a checkpoint/resume
   *  instead of silently escaping (the Move contract; `adapt` mutates it). */
  serializeState(): { sigma: number } { return { sigma: this.sigma }; }
  restoreState(state: unknown): void { this.sigma = (state as { sigma: number }).sigma; }
  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const cur = state.extra.get(this.slot)?.value as number[] | undefined;
    if (!cur || cur.length === 0) return { proposed: state, logHR: 0 };
    const i = Math.min(cur.length - 1, Math.floor(rng() * cur.length));
    const z = this.sigma * sampleNormal(rng);
    const next = cur.slice(); next[i] = cur[i] * Util.exp(z);
    const extra = new Map(state.extra); extra.set(this.slot, { kind: 'RealArray', value: next });
    return { proposed: { history: state.history, extra }, logHR: z };
  }
  adapt(a: { acceptanceRate: number }): void { this.sigma = Math.min(10, Math.max(1e-3, this.sigma * Util.exp(a.acceptanceRate - 0.44))); }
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
  /** Initial per-deme Ne (default 1 each) + off-diagonal migration rates (default 0.1 each).  Under
   *  a skyline (`neIntervals`>1) `initNe` may be length K (tiled across intervals) or length L·K. */
  initNe?: number[]; initMig?: number[];
  /** `1/Ne_k ~ Exp(neHyperRate)` (default 1); `M_{kl} ~ Exp(migPriorRate)` (default 1). */
  neHyperRate?: Real; migPriorRate?: Real;
  /** Skyline Ne(t) (`\secref{mascoskyline}`): number of piecewise-constant time intervals `L` for
   *  the per-deme Ne (default 1 = constant Ne, bit-identical to the pre-skyline behaviour).  The Ne
   *  slot then holds `L·K` entries, laid out `[interval][deme]` (interval 0 = present-day). */
  neIntervals?: number;
  /** Explicit interior change-times (ages, length `L−1`, ascending) for the skyline; overrides the
   *  equidistant-over-rootAge scheme (`L = neChangeTimes.length + 1`). */
  neChangeTimes?: number[];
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
  // Skyline Ne(t): L intervals (L=1 = constant Ne, the pre-skyline path).  Explicit change-times
  // (if given) fix L; else `neIntervals` (equidistant over the live root age, resolved per logProb).
  const explicitCT = opts.neChangeTimes && opts.neChangeTimes.length > 0 ? opts.neChangeTimes : undefined;
  const L = explicitCT ? explicitCT.length + 1 : (opts.neIntervals ?? 1);
  if (!(L >= 1)) throw new Error(`mascotTerm: neIntervals must be >= 1, got ${L}`);
  if (explicitCT) for (let i = 1; i < explicitCT.length; i++) if (!(explicitCT[i] > explicitCT[i - 1])) throw new Error('mascotTerm: neChangeTimes must be strictly ascending positive');
  // ne0 has L·K entries.  A length-K `initNe` is TILED across intervals; length L·K is used as-is.
  let ne0: number[];
  if (opts.initNe) {
    if (opts.initNe.length === L * K) ne0 = [...opts.initNe];
    else if (opts.initNe.length === K) { ne0 = []; for (let l = 0; l < L; l++) ne0.push(...opts.initNe); }
    else throw new Error(`mascotTerm: initNe must be length K=${K} or L·K=${L * K}, got ${opts.initNe.length}`);
  } else ne0 = new Array<number>(L * K).fill(1);
  const mig0 = opts.initMig ?? new Array<number>(nOff).fill(0.1);

  const logProb = (state: ChainState): Real => {
    const nodeTimes = nodeTimesFromState(state.extra);
    if (nodeTimes === undefined) throw new Error('mascotTerm requires Mode 2 (tree.nodeTimes)');
    const Ne = state.extra.get(MASCOT_NE_SLOT)!.value as number[];
    const mig = state.extra.get(MASCOT_MIG_SLOT)!.value as number[];
    const prior = neLogPrior(Ne, neHyperRate) + migLogPrior(mig, migPriorRate);
    if (prior === -Infinity) return -Infinity;
    const demeOf = leafDemes(state.history, kind, demes);
    if (L === 1) {   // constant Ne — the pre-skyline path (bit-identical)
      return prior + mascotLogDensity(state.history.tree, nodeTimes, demeOf, Ne, mig, nSub);
    }
    if (Ne.length !== L * K) return -Infinity;
    // Skyline: equidistant change-times over the LIVE root age (recomputed every call — a stale grid
    // would break detailed balance under time moves), or the explicit boundaries.
    let rootAge = -Infinity;
    for (const t of nodeTimes.values()) if (t > rootAge) rootAge = t;
    const changeTimesAsc = explicitCT ?? equidistantChangeTimes(rootAge, L);
    const neByInterval: number[][] = [];
    for (let l = 0; l < L; l++) neByInterval.push(Ne.slice(l * K, (l + 1) * K));
    return prior + mascotLogDensity(state.history.tree, nodeTimes, demeOf, neByInterval[0], mig, nSub, { changeTimesAsc, neByInterval });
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
