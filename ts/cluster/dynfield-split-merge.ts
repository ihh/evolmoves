/**
 * Dynfield archetype SPLIT↔MERGE MCMC move — the full, detailed-balance-correct Jain–Neal (2004)
 * reversible split/merge over the archetype assignment (`\secref{tkfdp-dynfield}` Increment A,
 * `\eqref{eq:archsplitmerge}`; \cite{jainneal2004}).
 *
 * The counts-based single-cell archetype reassignment ({@link import('./dynfield-field-moves').archReassignGibbsOperator})
 * moves ONE `(c,θ)` cell at a time and, under the sparse base concentration `α_prior=½` that keeps
 * archetypes distinct, cannot SPLIT a collapsed archetype: once two well-supported clusters share a
 * slot, no single-cell move lowers the target.  This move adds a reversible `SPLIT`↔`MERGE` pair over
 * the assignment `archAssign` and the ≤3 affected stationary rows `piArch[k]`, exact against the TRUE
 * dynfield posterior (the compound field×residue block Felsenstein likelihood — NOT the multinomial
 * sufficient-statistic surrogate).
 *
 * DESIGN (adversarially verified; see `/tmp/design-splitmerge.json` + the mixing refinement
 * `/tmp/design-splitmerge-mixing.json`, recommendedSet (A)+(B)):
 *
 *  - Random-pair Jain–Neal: draw an unordered pair `{i,j}` of distinct LIVE `(c,θ)` cells, SORTED i<j.
 *    `arch[i]==arch[j]` ⇒ SPLIT; else ⇒ MERGE.  With uniform selection the pair-select factor
 *    `1/C(M_live,2)` cancels EXACTLY; the OPT-IN (default-off) targeted selection (`pairSelectWeights`,
 *    ε-floor mixture) reshapes the STEP-0 pair weights, entering q in BOTH directions (`logSelFwd` tied
 *    to the split source, `logSelRev` to the merge source, scored INSIDE {@link scoreSplitMerge}).
 *  - DEAD-SLOT is RANDOMISED (design (A), the move-graph-hole fix): `k_dead` is drawn UNIFORMLY among
 *    ALL free slots of the MERGED endpoint (F = {@link freeSlots}).  Split self-rejects iff F=0.  With
 *    CELL-ORDER anchoring (i=parent slot k1=arch(i); j=child slot k2=k_dead for splits / k2=arch(j) for
 *    merges) the split↔merge bijection is GUARD-FREE — NO min/max, NO lowest-empty-above self-rejects
 *    (v1's guards created a label-asymmetric hole: splits fired only when the free slot sat ABOVE the
 *    parent).  The one net-new acceptance term is `+log F_split(x)`: the forward split's uniform k_dead
 *    contributes `−log F` (F at the MERGED endpoint) and the reverse merge frees cell-j's slot
 *    DETERMINISTICALLY ⇒ 0.  THE FIREWALL: F is evaluated at the MERGED endpoint in BOTH directions
 *    (derived inside {@link scoreSplitMerge} from `xMergedArch`); using F(x') breaks the bit-check by
 *    log(F/(F−1)).
 *  - `π_arch` rows are PROPOSED from the augmented-conjugate `Dir(α_prior+N^(k))` with the reverse-E-
 *    step FIREWALL (the shipped {@link import('./dynfield-field-moves').PiArchBlockGibbsOperator}
 *    discipline) — NOT marginalised.  `π_arch` enters ONLY q; the TRUE block-Felsenstein target enters
 *    via the runner.  A freed slot's row is redrawn from and scored against `Dir(α_prior)` (NEVER a
 *    Dirac ⇒ mutual absolute continuity).
 *  - The child rows are drawn at the A'-FIREWALL counts (`Dir(α_prior + N^(k)(A'))` at the POST-SCAN
 *    split assignment A') ⇒ each child sees ONLY its assigned cells ⇒ DISTINCT, membership-informed
 *    rows (a good split step; NOT two near-identical pooled draws).  The restricted-Gibbs scan
 *    (the bipartition of `S∖{i,j}`) is driven+scored by `g_t(k) ∝ ρ_arch[k]·∏_a (seed[a])^{N_t[a]}`
 *    against a DETERMINISTIC seed = the pooled-parent posterior MEAN — the SAME seed for both children
 *    ⇒ the residue-likelihood term cancels ⇒ `g_t ∝ ρ_arch` (a ρ-weighted, data-independent scan).
 *    The deterministic seed is a fixed function of the merged state ⇒ reproducible both directions ⇒
 *    the split↔merge q-densities are EXACTLY reciprocal (the mandatory `log A_split = −log A_merge`
 *    bit-check is machine-precision).  The DATA-INFORMED scan of full Jain–Neal (distinct informed
 *    seeds requiring the auxiliary launch-state bookkeeping) is the named multi-sweep deferral.
 *  - FIXED DIMENSION (K_a fixed; every slot's row is always prior-scored) ⇒ no Jacobian, no RJ.
 *  - kind:'mh', returns ONLY the q-ratio `log q_rev − log q_fwd` (the CLAUDE.md double-counting
 *    footgun: NEVER return the full acceptance A).
 *
 * THE FOUR-COUNT-STATE FIREWALL TABLE (the central pin):
 *   fwd-child-1, fwd-child-2 → counts at the POST-SCAN split assignment A'    (`Dir(α_prior+N^(k)(A'))`)
 *   rev-survivor              → counts at the MERGED assignment A              (`Dir(α_prior+N^(k1)(A))`)
 *   freed                     → prior / none (unoccupied ⇒ N=0)               (`Dir(α_prior)`)
 *
 * `archReassignGibbs` MUST be off while this move runs (it is only F81-exact; co-running it on a
 * non-F81 model biases the composite chain) — enforced by the caller's wiring (out of scope here).
 */
import { Real, RandomNumberGenerator , Util } from './../mathutil';
import { ChainState, EffectClass } from '../priors';
import { type Move } from '../moves/move';
import { type MoveDescriptor } from '../moves/move-descriptor';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import {
  accumArchStateEntryCounts, accumPerCthCounts, materialiseArchAssign,
} from './dynfield-field-moves';
import { readArchState, readDynfieldParams, DYNFIELD_ARCHASSIGN_SLOT, DYNFIELD_PIARCH_SLOT } from './dynfield-moves';
import { archRow } from './dynfield-archetype';

// ── Occupancy / dead-slot helpers (exported for the gate's unit checks) ──────────────────────────

/** Per-archetype occupancy count `occ[k] = #{(c,θ): archAssign = k}` (length K_a). */
export function occupancy(archAssignFlat: Real[], Ka: number): number[] {
  const occ = new Array<number>(Ka).fill(0);
  for (const k of archAssignFlat) { const kk = Math.round(k); if (kk >= 0 && kk < Ka) occ[kk]++; }
  return occ;
}

/** The lowest-index EMPTY slot strictly ABOVE `parent`, or `-1` if none exists.  Deterministic
 *  both directions ⇒ the split's `k_dead` and the merge's freed-slot bijection agree.
 *  (RETAINED only for the legacy helper unit test; the live move now uses {@link freeSlots}.) */
export function lowestEmptySlotAbove(archAssignFlat: Real[], Ka: number, parent: number): number {
  const occ = occupancy(archAssignFlat, Ka);
  for (let k = parent + 1; k < Ka; k++) if (occ[k] === 0) return k;
  return -1;
}

/** All EMPTY slot indices `{k : occupancy[k] == 0}` (ascending) — the free slots a split may revive.
 *  The randomised-k_dead fix (design (A)) draws `k_dead` UNIFORMLY from these; the `−log F` forward
 *  density (F = this length at the MERGED endpoint) has an exactly-reciprocal 0 reverse (a merge frees
 *  cell-j's slot deterministically).  Order-independent and deterministic ⇒ bit-reproducible. */
export function freeSlots(archAssignFlat: Real[], Ka: number): number[] {
  const occ = occupancy(archAssignFlat, Ka);
  const out: number[] = [];
  for (let k = 0; k < Ka; k++) if (occ[k] === 0) out.push(k);
  return out;
}

/** `#{k : occupancy[k] == 0}` — the number of free slots (= `freeSlots(...).length`). */
export function freeSlotCount(archAssignFlat: Real[], Ka: number): number {
  return freeSlots(archAssignFlat, Ka).length;
}

// ── Internal density helpers ─────────────────────────────────────────────────────────────────────

/** log g_t weight that cell `t` (per-(c,θ) counts `Nt`) sits at a row `row` given `log ρ_arch`.
 *  `g_t(k) ∝ ρ_arch[k]·∏_a row[a]^{Nt[a]}`. */
function scanLogWeight(logRho: Real, row: Real[], Nt: Real[]): Real {
  let ll = logRho;
  for (let a = 0; a < row.length; a++) ll += Nt[a] * Util.log(Math.max(row[a], 1e-300));
  return ll;
}

/** The (log) probability the restricted-Gibbs scan assigns label `k1` vs `k2` to cell `t`, scored
 *  against the two child rows.  Returns log P(chosen = the state's label). */
function scanLogProbForLabel(
  label: number, k1: number, _k2: number, logRhoK1: Real, logRhoK2: Real,
  rowK1: Real[], rowK2: Real[], Nt: Real[],
): Real {
  const lwK1 = scanLogWeight(logRhoK1, rowK1, Nt);
  const lwK2 = scanLogWeight(logRhoK2, rowK2, Nt);
  const mx = Math.max(lwK1, lwK2);
  const w1 = Util.exp(lwK1 - mx), w2 = Util.exp(lwK2 - mx);
  const p1 = w1 / (w1 + w2);
  return label === k1 ? Util.log(Math.max(p1, 1e-300)) : Util.log(Math.max(1 - p1, 1e-300));
}

/** Draw the scan label for cell `t` and return the choice + its log probability. */
function scanDraw(
  k1: number, k2: number, logRhoK1: Real, logRhoK2: Real, rowK1: Real[], rowK2: Real[], Nt: Real[],
  rng: RandomNumberGenerator,
): { label: number; logP: Real } {
  const lwK1 = scanLogWeight(logRhoK1, rowK1, Nt);
  const lwK2 = scanLogWeight(logRhoK2, rowK2, Nt);
  const mx = Math.max(lwK1, lwK2);
  const w1 = Util.exp(lwK1 - mx), w2 = Util.exp(lwK2 - mx);
  const p1 = w1 / (w1 + w2);
  if (rng() < p1) return { label: k1, logP: Util.log(Math.max(p1, 1e-300)) };
  return { label: k2, logP: Util.log(Math.max(1 - p1, 1e-300)) };
}

/** Per-archetype augmented counts `N^(k)` at a given archAssign, on the given history.  Builds the
 *  intermediate state carrying `archAssignFlat` and calls `accumArchStateEntryCounts` (the firewall
 *  count recomputation at the DESTINATION assignment). */
function countsAtAssignment(state: ChainState, archAssignFlat: Real[]): Real[][] {
  const extra = new Map(state.extra);
  extra.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: archAssignFlat });
  const p = readDynfieldParams(extra)!;
  return accumArchStateEntryCounts({ history: state.history, extra }, p);
}

// ── (B) Targeted pair-selection weights (design step 6; default-off via eps=1) ───────────────────

/** Shannon entropy of a simplex row (nats). */
function rowEntropy(row: Real[]): Real {
  let h = 0;
  for (const p of row) if (p > 0) h -= p * Util.log(p);
  return h;
}

/** Total-variation distance between two simplex rows `½·Σ|p−q|`. */
function rowTVD(a: Real[], b: Real[]): Real {
  let s = 0;
  for (let x = 0; x < a.length; x++) s += Math.abs(a[x] - b[x]);
  return 0.5 * s;
}

/** Logistic σ(z) = 1/(1+e^{−z}). */
function logistic(z: Real): Real { return 1 / (1 + Util.exp(-z)); }

/**
 * Targeted STEP-0 pair-select weights (design (B), `pairSelectWeights`) — the ε-floor mixture
 * `w({i,j}) = eps + (1−eps)·h` over all `C(|live|,2)` unordered pairs, with heuristic
 *   `h = σ( β·ρ_arch[k]·entropy(row_k) )`        for a SAME-slot pair (a split candidate: bias toward
 *                                                overloaded / high-entropy archetypes), and
 *   `h = σ( −β·TVD(row_ka, row_kb) )`            for a DIFF-slot pair (a merge candidate: bias toward
 *                                                similar archetypes).
 * Reads ONLY assignment + piArch + ρ_arch (NEVER ℓ_block).  `eps=1 ⇒ w≡1 ⇒ uniform` (bit-identical
 * to (A)-only).  Diff-slot pairs are between two LIVE cells ⇒ both slots occupied — asserted so a
 * future live-cell filter change fails loudly rather than silently reading a dead-slot row.
 *
 * Returns `{ logP:(i,j)=>log(w({i,j})/Z), Z }`; `i,j` are cell indices (order-independent).
 */
export function pairSelectWeights(
  archAssignFlat: Real[], piArchFlat: Real[], rhoArch: Real[], A: number, live: number[],
  opts: { eps: Real; beta: Real },
): { logP: (i: number, j: number) => Real; Z: Real } {
  const { eps, beta } = opts;
  const key = (i: number, j: number): number => {
    const lo = Math.min(i, j), hi = Math.max(i, j);
    return lo * archAssignFlat.length + hi;
  };
  const w = new Map<number, Real>();
  let Z = 0;
  for (let a = 0; a < live.length; a++) {
    for (let b = a + 1; b < live.length; b++) {
      const ci = live[a], cj = live[b];
      const ki = Math.round(archAssignFlat[ci]), kj = Math.round(archAssignFlat[cj]);
      let h: Real;
      if (ki === kj) {
        // SAME-slot (split candidate): ρ-weighted entropy of the shared archetype row.
        const row = archRow(piArchFlat, ki, A);
        h = logistic(beta * rhoArch[ki] * rowEntropy(row));
      } else {
        // DIFF-slot (merge candidate): both slots must be occupied (live cells) — assert loudly.
        const occ = occupancy(archAssignFlat, Math.round(piArchFlat.length / A));
        if (occ[ki] === 0 || occ[kj] === 0) {
          throw new Error('pairSelectWeights: diff-slot pair touches an unoccupied archetype row (live-cell invariant broken)');
        }
        const rowA = archRow(piArchFlat, ki, A), rowB = archRow(piArchFlat, kj, A);
        h = logistic(-beta * rowTVD(rowA, rowB));
      }
      const wij = eps + (1 - eps) * h;
      w.set(key(ci, cj), wij);
      Z += wij;
    }
  }
  const logZ = Util.log(Z);
  return {
    Z,
    logP: (i: number, j: number): Real => {
      const wij = w.get(key(i, j));
      if (wij === undefined) throw new Error(`pairSelectWeights: pair (${i},${j}) not in the enumerated live pair-set`);
      return Util.log(wij) - logZ;
    },
  };
}

// ── The pure split/merge proposal + q machinery (exported for the gate's bit-check) ──────────────

/** A materialised split/merge proposal result.  `proposedArchAssign`/`proposedPiArchFlat` are the new
 *  slot values; `logQfwd`/`logQrev` are the (log) proposal densities so the gate can bit-check
 *  `log A_split = −log A_merge`.  `selfReject` ⇒ the guards fired (logHR = −∞, state unchanged). */
export interface SplitMergeProposal {
  proposedArchAssign: Real[];
  proposedPiArchFlat: Real[];
  logQfwd: Real;
  logQrev: Real;
  selfReject: boolean;
  /** The oriented pair of slots involved (k1 = survivor/parent, k2 = revived/freed). */
  k1: number;
  k2: number;
  /** 'split' | 'merge' — which direction this proposal realises. */
  direction: 'split' | 'merge';
}

/**
 * Score the split↔merge densities for a FIXED pair of endpoint states `(xMerged, xSplit)` at anchors
 * `(i,j)`, deterministically (no rng): returns `logQfwd` = the SPLIT density `xMerged→xSplit` and
 * `logQrev` = the reverse MERGE density `xSplit→xMerged`.  This is the reciprocity kernel the bit-check
 * exercises; both `proposeArchSplit` and `proposeArchMerge` route through it after drawing their rows.
 *
 * Densities (VERBATIM from acceptanceFormula):
 *   logQ_split = Σ_{t∈S∖{i,j}} log g_t(label_t^split | rowK1', rowK2') [scan at the SPLIT rows]
 *              + logDir(rowK1' | α_prior + N^{k1}(A'))                 [child-1, firewall at A']
 *              + logDir(rowK2' | α_prior + N^{k2}(A'))                 [child-2, firewall at A']
 *   logQ_merge = logDir(rowK1_merged | α_prior + N^{k1}(A_merged))     [survivor, firewall at A]
 *              + logDir(rowK2_old     | α_prior)                       [freed, reference Dir]
 * (the merge's scan density is 1 — all S deterministically → k1.)
 */
export function scoreSplitMerge(
  state: ChainState, xSplitArch: Real[], xSplitPiArchFlat: Real[], xMergedArch: Real[], xMergedPiArchFlat: Real[],
  i: number, j: number, k1: number, k2: number, A: number, L: number, alphaPrior: Real, rowTemper: Real,
  selectOpts: { selectEps: Real; selectBeta: Real } = { selectEps: 1, selectBeta: 1 },
): { logQfwd: Real; logQrev: Real } {
  const arch = readArchState(state.extra)!;
  const logRhoK1 = Util.log(Math.max(arch.rhoArch[k1], 1e-300));
  const logRhoK2 = Util.log(Math.max(arch.rhoArch[k2], 1e-300));
  const rowK1split = archRow(xSplitPiArchFlat, k1, A);
  const rowK2split = archRow(xSplitPiArchFlat, k2, A);
  const rowK1merged = archRow(xMergedPiArchFlat, k1, A);
  const rowK2old = archRow(xMergedPiArchFlat, k2, A);   // the pre-split (empty) k2 row

  // Support set S = cells at {k1,k2} in the SPLIT state (= all cells at k1 in the merged state).
  const S: number[] = [];
  for (let t = 0; t < xSplitArch.length; t++) { const kk = Math.round(xSplitArch[t]); if (kk === k1 || kk === k2) S.push(t); }

  // Per-(c,θ) counts for the scan weights — computed at the MERGED assignment + MERGED piArch (the
  // exact state the forward split's scan is DRAWN against).  Deterministic in both directions.
  const extraMerged = new Map(state.extra);
  extraMerged.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: xMergedArch });
  extraMerged.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: xMergedPiArchFlat });
  const Ncth = accumPerCthCounts({ history: state.history, extra: extraMerged }, readDynfieldParams(extraMerged)!);
  const cellCth = (t: number): [number, number] => [Math.floor(t / L), t % L];

  // The scan seed is the DETERMINISTIC pooled-parent posterior MEAN `m = (α_prior + N^{k1}(merged))/Σ`
  // — SAME for both children ⇒ the residue-likelihood term cancels between k1/k2 ⇒ `g_t(k) ∝ ρ_arch[k]`
  // (a ρ-weighted, data-independent restricted-Gibbs scan).  A deterministic function of the merged
  // state ⇒ reproducible both directions ⇒ exactly reciprocal (bit-check).  This is a launch device,
  // NOT the proposed rows; the CHILDREN are drawn at the A'-firewall counts below (distinct + informed).
  const NmergedAll = countsAtAssignment(state, xMergedArch);
  const alphaMerged = NmergedAll[k1].map((n) => rowTemper * (alphaPrior + n));
  const seedSum = alphaMerged.reduce((s, v) => s + v, 0);
  const seedMean = alphaMerged.map((v) => v / (seedSum || 1));

  // logQ_split scan: score each non-anchor cell's SPLIT label under `g_t(·|seedMean, seedMean)` (= ρ-only).
  let logQscan = 0;
  for (const t of S) {
    if (t === i || t === j) continue;
    const [c, th] = cellCth(t);
    const label = Math.round(xSplitArch[t]);
    logQscan += scanLogProbForLabel(label, k1, k2, logRhoK1, logRhoK2, seedMean, seedMean, Ncth[c][th]);
  }

  // FOUR-COUNT-STATE FIREWALL (VERBATIM design table):
  //   fwd-child-1, fwd-child-2 → counts at the POST-SCAN split assignment A' (xSplitArch)
  //   rev-survivor             → counts at the MERGED assignment A (xMergedArch)
  //   freed                    → prior / none (Dir(α_prior))
  // The children are drawn at their OWN post-scan counts ⇒ DISTINCT, membership-informed rows.
  const NprimeAll = countsAtAssignment(state, xSplitArch);
  const alphaChild1 = NprimeAll[k1].map((n) => rowTemper * (alphaPrior + n));
  const alphaChild2 = NprimeAll[k2].map((n) => rowTemper * (alphaPrior + n));
  const alphaSurvivor = alphaMerged;                               // rev-survivor at the MERGED counts
  const alphaFreed = new Array<Real>(A).fill(rowTemper * alphaPrior);

  // (A) SLOT-CHOICE density.  The forward SPLIT draws k_dead UNIFORMLY among the F free slots of the
  // MERGED endpoint ⇒ −log F into logQfwd.  The reverse MERGE frees cell-j's slot DETERMINISTICALLY
  // (cell-order pins k2) ⇒ prob 1 ⇒ 0 into logQrev.  THE FIREWALL: F is the SAME integer at the SAME
  // merged endpoint in BOTH directions — derived INTERNALLY from xMergedArch (using F(x') would break
  // the bit-check by log(F/(F−1))≈0.693).  Ka recovered from the passed merged piArch length.
  const KaMerged = Math.round(xMergedPiArchFlat.length / A);
  const F = freeSlotCount(xMergedArch, KaMerged);
  const logSlotFwd = -Util.log(F);                                 // uniform k_dead among F free slots
  const logSlotRev = 0;                                            // deterministic freed slot

  // (B) TARGETED SELECTION density (default-off: selectEps=1 ⇒ both terms = log(1/C(M,2)) ⇒ cancel).
  // logSelFwd is tied to the SPLIT SOURCE (xMerged→xSplit): p_select at the MERGED state.
  // logSelRev is tied to the MERGE SOURCE (xSplit→xMerged): p_select at the SPLIT state.
  // Placed HERE, inside scoreSplitMerge, so both directions inherit correctly THROUGH the merge-path
  // role-swap (proposeArchMerge flips logQfwd↔logQrev) — a naive current-state select in the operator
  // would misplace it on the merge path and silently break DB.
  const live: number[] = [];
  for (let t = 0; t < xMergedArch.length; t++) live.push(t);       // all (c,θ) cells are live (state-independent)
  const selMerged = pairSelectWeights(xMergedArch, xMergedPiArchFlat, arch.rhoArch, A, live, { eps: selectOpts.selectEps, beta: selectOpts.selectBeta });
  const selSplit = pairSelectWeights(xSplitArch, xSplitPiArchFlat, arch.rhoArch, A, live, { eps: selectOpts.selectEps, beta: selectOpts.selectBeta });
  const logSelFwd = selMerged.logP(i, j);                          // split source
  const logSelRev = selSplit.logP(i, j);                           // merge source

  const logQfwd = logQscan
    + logSlotFwd + logSelFwd
    + logDirichletDensity(rowK1split, alphaChild1)
    + logDirichletDensity(rowK2split, alphaChild2);
  const logQrev = logSlotRev + logSelRev
    + logDirichletDensity(rowK1merged, alphaSurvivor)
    + logDirichletDensity(rowK2old, alphaFreed);
  return { logQfwd, logQrev };
}

/**
 * SPLIT proposal (STEP 1) — draws the child rows + the restricted-Gibbs scan, builds `x'`, and scores
 * the forward split + reverse merge densities.  `rng` drives the two child-row draws + the scan.
 * `logHR = logQrev − logQfwd`.
 */
export function proposeArchSplit(
  state: ChainState, i: number, j: number, rng: RandomNumberGenerator, rowTemper: Real = 1,
  selectOpts: { selectEps: Real; selectBeta: Real } = { selectEps: 1, selectBeta: 1 },
): SplitMergeProposal {
  const arch = readArchState(state.extra)!;
  const p = readDynfieldParams(state.extra)!;
  const A = p.S.length;
  const Ka = Math.round(arch.piArchFlat.length / A);
  const L = p.rho.length;
  const kParent = Math.round(arch.archAssignFlat[i]);
  const k1 = kParent;
  const reject = (): SplitMergeProposal => ({
    proposedArchAssign: arch.archAssignFlat.slice(), proposedPiArchFlat: arch.piArchFlat.slice(),
    logQfwd: 0, logQrev: 0, selfReject: true, k1, k2: -1, direction: 'split',
  });

  // STEP 0 dead-slot (design (A)): draw k_dead UNIFORMLY among ALL free slots of the current (merged)
  // state.  Self-reject if there is no free slot (F_split == 0).  RNG CONSUMPTION ORDER: this uniform
  // draw is the FIRST rng call, consumed BEFORE the scan + child-row draws below (the matched-rng
  // involution test's reverse merge consumes NONE — the test bookkeeping must skip this one call).
  const free = freeSlots(arch.archAssignFlat, Ka);
  if (free.length === 0) return reject();
  const k2 = free[Math.min(free.length - 1, Math.floor(rng() * free.length))];

  // Support set S (all cells at k1 in the merged state).
  const S: number[] = [];
  for (let t = 0; t < arch.archAssignFlat.length; t++) if (Math.round(arch.archAssignFlat[t]) === k1) S.push(t);

  // (1a) Anchors + (1c) SCAN under the DETERMINISTIC pooled-parent-mean seed (⇒ `g_t ∝ ρ_arch`), → A'.
  const NcurAll = accumArchStateEntryCounts(state, p);
  const alphaMerged = NcurAll[kParent].map((n) => rowTemper * (arch.alphaPrior + n));
  const seedSum = alphaMerged.reduce((s, v) => s + v, 0);
  const seedMean = alphaMerged.map((v) => v / (seedSum || 1));
  const Ncth = accumPerCthCounts(state, p);
  const logRhoK1 = Util.log(Math.max(arch.rhoArch[k1], 1e-300));
  const logRhoK2 = Util.log(Math.max(arch.rhoArch[k2], 1e-300));
  const cellCth = (t: number): [number, number] => [Math.floor(t / L), t % L];
  const Aprime = arch.archAssignFlat.slice();
  Aprime[i] = k1; Aprime[j] = k2;
  for (const t of S) {
    if (t === i || t === j) continue;
    const [c, th] = cellCth(t);
    const drawn = scanDraw(k1, k2, logRhoK1, logRhoK2, seedMean, seedMean, Ncth[c][th], rng);
    Aprime[t] = drawn.label;
  }

  // (1d) DRAW the FINAL child rows from the augmented-conjugate posterior at the POST-SCAN A' (the
  // A'-firewall): each child sees ONLY its assigned cells' counts ⇒ DISTINCT, membership-informed rows.
  const NprimeAll = countsAtAssignment(state, Aprime);
  const alphaChild1 = NprimeAll[k1].map((n) => rowTemper * (arch.alphaPrior + n));
  const alphaChild2 = NprimeAll[k2].map((n) => rowTemper * (arch.alphaPrior + n));
  const rowK1 = sampleDirichlet(alphaChild1, rng);
  const rowK2 = sampleDirichlet(alphaChild2, rng);
  const piArchNew = arch.piArchFlat.slice();
  for (let a = 0; a < A; a++) { piArchNew[k1 * A + a] = rowK1[a]; piArchNew[k2 * A + a] = rowK2[a]; }

  const { logQfwd, logQrev } = scoreSplitMerge(
    state, Aprime, piArchNew, arch.archAssignFlat, arch.piArchFlat,
    i, j, k1, k2, A, L, arch.alphaPrior, rowTemper, selectOpts,
  );
  return { proposedArchAssign: Aprime, proposedPiArchFlat: piArchNew, logQfwd, logQrev, selfReject: false, k1, k2, direction: 'split' };
}

/**
 * MERGE proposal (STEP 2) — draws the survivor + freed rows, builds `x'`, and scores the forward merge
 * + reverse split densities.  `rng` drives the survivor + freed row draws.  `logHR = logQrev − logQfwd`.
 */
export function proposeArchMerge(
  state: ChainState, i: number, j: number, rng: RandomNumberGenerator, rowTemper: Real = 1,
  selectOpts: { selectEps: Real; selectBeta: Real } = { selectEps: 1, selectBeta: 1 },
): SplitMergeProposal {
  const arch = readArchState(state.extra)!;
  const p = readDynfieldParams(state.extra)!;
  const A = p.S.length;
  const L = p.rho.length;
  // CELL-ORDER anchoring (design (A)): the caller passes the sorted pair i<j, so k1 = arch(i) is the
  // survivor slot and k2 = arch(j) is the freed slot.  NO min/max reassignment, NO lowest-empty-above
  // guard — the split↔merge bijection is guard-free (uniform-k_dead ⇒ the freed slot is arbitrary).
  const k1 = Math.round(arch.archAssignFlat[i]), k2 = Math.round(arch.archAssignFlat[j]);

  // Support set S (cells at {k1,k2} in the split state).
  const S: number[] = [];
  for (let t = 0; t < arch.archAssignFlat.length; t++) { const kk = Math.round(arch.archAssignFlat[t]); if (kk === k1 || kk === k2) S.push(t); }

  // (2a) Redirect all S → k1, free k2.
  const Amerged = arch.archAssignFlat.slice();
  for (const t of S) Amerged[t] = k1;

  // (2b) survivor row @ N^{k1}(A_merged); (2c) freed row @ Dir(α_prior).
  const NmergedAll = countsAtAssignment(state, Amerged);
  const alphaSurvivor = NmergedAll[k1].map((n) => rowTemper * (arch.alphaPrior + n));
  const rowK1 = sampleDirichlet(alphaSurvivor, rng);
  const alphaFreed = new Array<Real>(A).fill(rowTemper * arch.alphaPrior);
  const rowK2free = sampleDirichlet(alphaFreed, rng);
  const piArchNew = arch.piArchFlat.slice();
  for (let a = 0; a < A; a++) { piArchNew[k1 * A + a] = rowK1[a]; piArchNew[k2 * A + a] = rowK2free[a]; }

  // Score with the ROLES swapped: for a merge, x = SPLIT, x' = MERGED.  logQfwd = merge density
  // (x→x'), logQrev = split density (x'→x).  scoreSplitMerge computes (split-of-merged, merge-of-split);
  // pass (xSplit = current x, xMerged = proposed x') so its logQfwd is the split density and logQrev the
  // merge density — then FLIP for our merge direction.
  const scored = scoreSplitMerge(
    state, arch.archAssignFlat, arch.piArchFlat, Amerged, piArchNew,
    i, j, k1, k2, A, L, arch.alphaPrior, rowTemper, selectOpts,
  );
  // scored.logQfwd = P(split: merged→split) ; scored.logQrev = P(merge: split→merged).
  // For OUR forward MERGE (split→merged) the forward density is scored.logQrev, and the reverse SPLIT
  // (merged→split) density is scored.logQfwd.
  return {
    proposedArchAssign: Amerged, proposedPiArchFlat: piArchNew,
    logQfwd: scored.logQrev, logQrev: scored.logQfwd, selfReject: false, k1, k2, direction: 'merge',
  };
}

/** `logHR = logQrev − logQfwd` for a proposal (−∞ on self-reject / non-finite). */
export function splitMergeLogQ(prop: SplitMergeProposal): Real {
  if (prop.selfReject) return -Infinity;
  const hr = prop.logQrev - prop.logQfwd;
  return Number.isFinite(hr) ? hr : -Infinity;
}

/** Count LIVE `(c,θ)` cells (all K_c·L cells are live in the gate/identity fixtures). */
function liveCells(Kc: number, L: number): number[] {
  const out: number[] = [];
  for (let t = 0; t < Kc * L; t++) out.push(t);
  return out;
}

/**
 * `dynfield.archSplitMerge` (`kind:'mh'`) — the reversible Jain–Neal archetype split/merge move.
 * Returns ONLY the q-ratio `logHR = log q_rev − log q_fwd`; the runner adds `(ΔLL + Δprior)`.
 */
export class ArchSplitMergeOperator implements Move {
  readonly name = 'dynfield.archSplitMerge';
  readonly constraints = { preserves: [] };
  readonly effectClass: EffectClass[] = ['param'];
  readonly kind = 'mh' as const;
  readonly descriptor: MoveDescriptor = {
    name: 'dynfield.archSplitMerge', cliFlag: '--weight-dynfield-split-merge', weightKey: 'weightDynfieldSplitMerge',
    label: 'dynfield archetype split-merge', tier: 'plugin', owner: 'sampleDynfield',
    summary: 'Reversible Jain-Neal split/merge over the dynfield archetype assignment — the escape from a collapsed-archetype mode single-cell reassignment cannot reach.',
    samples: ['param'], preserves: [], kind: 'mh',
    policy: 'reversible Jain-Neal archetype split/merge (Metropolis-Hastings)',
    cost: { total: 'N·L·A', span: 'log N', memory: 'N·L', class: 'expensive' },
    gpuKernel: false, batchable: false,
    db: 'db-validated', adapts: false, specRef: '\\secref{tkfdp-dynfield}', citations: ['JainNeal2004'],
    modes: ['free-branch-lengths', 'dated-time-tree'],
    chainTypes: ['single', 'replica', 'multi-family'], compat: [],
    whenToEnable: 'auto-enabled with --sample-dynfield when the archetype vocabulary collapses under a sparse prior',
    fixes: 'splits a collapsed latent-field archetype into two clusters (or merges two similar ones)',
    defaultOn: false, defaultWeight: 0,
  };
  private readonly rowTemper: Real;
  private readonly selectEps: Real;
  private readonly selectBeta: Real;
  constructor(
    private readonly A: number, private readonly alphaPrior: Real, readonly weight: Real,
    opts?: { rowTemper?: Real; selectEps?: Real; selectBeta?: Real },
  ) {
    this.rowTemper = opts?.rowTemper ?? 1;
    this.selectEps = opts?.selectEps ?? 1;    // 1 ⇒ uniform pair-select ⇒ bit-identical to (A)-only
    this.selectBeta = opts?.selectBeta ?? 1;
    void this.A; void this.alphaPrior;   // A/alphaPrior are read from the live state slots (authoritative)
  }

  propose(state: ChainState, rng: RandomNumberGenerator): { proposed: ChainState; logHR: Real } {
    const arch = readArchState(state.extra);
    if (!arch) throw new Error('dynfield.archSplitMerge: dynfield.piArch slot absent');
    const p = readDynfieldParams(state.extra)!;
    const Kc = p.piClass.length, L = p.rho.length;
    const cells = liveCells(Kc, L);
    const M = cells.length;
    if (M < 2) return { proposed: state, logHR: 0 };   // no pair to select ⇒ inert

    const selectOpts = { selectEps: this.selectEps, selectBeta: this.selectBeta };

    // STEP 0 — draw an unordered pair {i,j} of distinct cells via inverse-CDF over the (default-uniform)
    // pairSelectWeights of the CURRENT state.  The p_select factor is scored INSIDE scoreSplitMerge (tied
    // to the split/merge source, so it survives the merge-path role-swap); at selectEps=1 the weights are
    // uniform ⇒ 1/C(M,2) ⇒ cancels ⇒ (A)-only behaviour.  ONE rng call.
    const sel = pairSelectWeights(arch.archAssignFlat, arch.piArchFlat, arch.rhoArch, this.A, cells, { eps: this.selectEps, beta: this.selectBeta });
    // Enumerate the unordered pairs in the SAME order pairSelectWeights walks them; inverse-CDF via w/Z.
    const u = rng() * sel.Z;
    let acc = 0, ci = cells[0], cj = cells[1];
    outer:
    for (let a = 0; a < cells.length; a++) {
      for (let b = a + 1; b < cells.length; b++) {
        acc += Util.exp(sel.logP(cells[a], cells[b])) * sel.Z;   // = w({a,b})
        if (u < acc) { ci = cells[a]; cj = cells[b]; break outer; }
      }
    }
    if (ci > cj) { const tmp = ci; ci = cj; cj = tmp; }   // caller guarantees i<j for cell-order anchoring
    const kI = Math.round(arch.archAssignFlat[ci]), kJ = Math.round(arch.archAssignFlat[cj]);

    const prop = kI === kJ
      ? proposeArchSplit(state, ci, cj, rng, this.rowTemper, selectOpts)
      : proposeArchMerge(state, ci, cj, rng, this.rowTemper, selectOpts);
    if (prop.selfReject) return { proposed: state, logHR: -Infinity };

    const extra = new Map(state.extra);
    extra.set(DYNFIELD_ARCHASSIGN_SLOT, { kind: 'RealArray', value: prop.proposedArchAssign });
    extra.set(DYNFIELD_PIARCH_SLOT, { kind: 'RealArray', value: prop.proposedPiArchFlat });
    const logHR = splitMergeLogQ(prop);
    return { proposed: { history: state.history, extra }, logHR: Number.isFinite(logHR) ? logHR : -Infinity };
  }
}

export { materialiseArchAssign };
