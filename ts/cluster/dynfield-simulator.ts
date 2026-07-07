/**
 * Dynfield (cap>2 latent-dynamic-field) GENERATIVE simulator — the recon-matching forward model for
 * parameter SBC of the field-parameter moves (`dynfield-field-moves.ts`, `column-dynfield.ts`),
 * mirroring `ts/substmodels/mixdom-simulator.ts`.
 *
 * It is the EXACT generative process the model assumes (`\secref{tkfdp-dynfield}`, Interp-2 F81-on-DP):
 *
 *   1. Per column `s` of the block, draw a SITE-CLASS `c_s ~ Categorical(piClass)`.
 *   2. Draw the ROOT field `θ_root ~ Categorical(ρ)` (the field CTMC stationary, `eq:dynfield-transition`
 *      stationary), then each column's root residue `r_s ~ π^{c_s, θ_root}`.
 *   3. Propagate down each tree branch `(parent → child)` of length `t` by the augmented `(θ, r_1..r_m)`
 *      kernel that the EXACT oracle `dynfieldTreeBlockLogLik` marginalises:
 *        • NO JUMP — w.p. `β_full(θ_p) = exp(−ρ_chain·(1−ρ_{θ_p})·t)`: the field stays `θ_p` and every
 *          column residue evolves under `exp(Q^{c_s,θ_p}·t·η)` from the parent residue
 *          (`eq:dynfield-sigma`'s half-edge GTR, here the full-branch tree form).
 *        • ≥1 JUMP — w.p. `1 − β_full(θ_p)`: the field jumps to `θ_c` drawn from the post-jump
 *          distribution `[P_F(θ_p→θ_c) − β_full·δ] / (1 − β_full)` (`eq:dynfield-transition` minus the
 *          no-jump atom), and every column residue RE-EQUILIBRATES to `π^{c_s, θ_c}` (independent of
 *          the parent residue — the no-self-jump reset of the equilibrium).
 *
 * Composing this kernel down the tree and marginalising `(θ, residues)` at every node is exactly the
 * exact-oracle `dynfieldTreeBlockLogLik`/`dynfieldHistoryBlockLogLik`; on a DEPTH-1 cherry the
 * production moment-matching scorer (`dynfieldHistoryBlockLogLikMM`) equals that oracle to ~1e-15 nat
 * (the SBC harness verifies this on its own fixture), so simulating with this kernel and inferring with
 * the MM scorer is a CLEAN parameter SBC (no model-approximation / sampler-bias conflation).
 *
 * SUBSTITUTION-SIDE only: the block alignment STRUCTURE is fixed (every column present at every leaf —
 * a gapless cherry block), so there is no indel simulation and hence no κ→1 infinite-length gotcha
 * (`measure-heap-dont-wait-for-oom`).  We resample any degenerate field draw the way mixdom-simulator
 * rejects empty domains is unnecessary here (the structure is fixed) — but we DO require the drawn
 * params in-support (the caller draws them from the same priors the inference `logProb` scores).
 */
import * as math from 'mathjs';
import { Real, RandomNumberGenerator , Util } from '../mathutil';
import { perClassFieldQ } from './dynfield-emission';

/** A simulated dynfield block: per leaf, the `m` observed residues (one per block column), the per-column
 *  site-classes `c_s` (the generative truth), and the column count `m`.  Keyed by leaf node NAME. */
export interface DynfieldSimData {
  /** leaf-name → length-`m` residue row (every column present ⇒ no gaps). */
  leafResidues: Map<string, number[]>;
  /** length-`m` per-column site-class (the generative `c_s`). */
  classes: number[];
  /** column count `m`. */
  m: number;
}

/** A minimal rooted tree for the simulator: the root field is drawn from ρ, then each branch is a
 *  `(parent, child, length)` edge.  `leafName` ⇒ the node is observed (a leaf). */
export interface DynfieldSimTree {
  root: number;
  /** parent → list of `{child, t}` edges. */
  edges: Map<number, { child: number; t: Real }[]>;
  /** node → leaf name (present ⇒ observed leaf). */
  leafName: Map<number, string>;
}

/** Field params the simulator draws under (the moment-matching scorer reads the same shapes). */
export interface DynfieldSimParams {
  rho: Real[];           // (L,) field-selector stationary
  piField: Real[][][];   // (K_c, L, A)
  S: Real[][];           // (A, A) exchangeabilities
  piClass: Real[];       // (K_c,)
  eta?: Real;
  rhoChain?: Real;
}

function sampleCategorical(rng: RandomNumberGenerator, w: Real[]): number {
  let r = rng();
  for (let j = 0; j < w.length; j++) { r -= w[j]; if (r < 0) return j; }
  return w.length - 1;
}

/** exp(Q^{(c,θ)}·t·η) for one (class, field) — the per-branch residue transition (matches the scorer's
 *  `branchTransition`: full branch length here, η multiplier). */
function branchTransition(Qcf: Real[][][][], c: number, th: number, t: Real, eta: Real): Real[][] {
  const scaled = Qcf[c][th].map((row) => row.map((q) => q * t * eta));
  return math.expm(math.matrix(scaled)).toArray() as number[][];
}

/** F81-on-DP field transition row `P_F(θ_from→·; t) = ρ + (δ−ρ)·e^{−ρ_chain·t}` (`eq:dynfield-transition`). */
function fieldTransitionRow(rho: Real[], thFrom: number, t: Real, rhoChain: Real): Real[] {
  const decay = Util.exp(-rhoChain * t);
  return rho.map((rp, thp) => rp + ((thFrom === thp ? 1 : 0) - rp) * decay);
}

/**
 * Simulate one dynfield block of `m` columns on the given tree under `params` (the EXACT generative
 * process above).  Returns the leaf residues + the generative site-classes.  `m` is the number of
 * coupled columns in the block.
 */
export function simulateDynfieldBlock(
  rng: RandomNumberGenerator, tree: DynfieldSimTree, params: DynfieldSimParams, m: number,
): DynfieldSimData {
  const { rho, piField, S, piClass, eta = 1, rhoChain = 1 } = params;
  const Qcf = perClassFieldQ(piField, S);

  // 1) per-column site-class.
  const classes = Array.from({ length: m }, () => sampleCategorical(rng, piClass));

  // 2) root field + root residues.
  const fieldAt = new Map<number, number>();
  const residAt = new Map<number, number[]>();   // node → (m,) residues
  const thRoot = sampleCategorical(rng, rho);
  fieldAt.set(tree.root, thRoot);
  residAt.set(tree.root, classes.map((c) => sampleCategorical(rng, piField[c][thRoot])));

  // 3) BFS down the tree applying the augmented (θ, residue) kernel.
  const queue: number[] = [tree.root];
  while (queue.length > 0) {
    const parent = queue.shift()!;
    const thP = fieldAt.get(parent)!;
    const rP = residAt.get(parent)!;
    for (const { child, t } of tree.edges.get(parent) ?? []) {
      const betaFull = Util.exp(-rhoChain * (1 - rho[thP]) * t);
      let thC: number;
      const rC = new Array<number>(m);
      if (rng() < betaFull) {
        // NO JUMP: field stays, residues evolve under the per-(c,θ_P) GTR.
        thC = thP;
        for (let s = 0; s < m; s++) {
          const P = branchTransition(Qcf, classes[s], thP, t, eta);
          rC[s] = sampleCategorical(rng, P[rP[s]]);
        }
      } else {
        // ≥1 JUMP: field jumps to the post-jump distribution; residues re-equilibrate to π^{c,θ_C}.
        const pf = fieldTransitionRow(rho, thP, t, rhoChain);
        const post = pf.map((p, thc) => p - (thc === thP ? betaFull : 0));   // remove the no-jump atom
        const Z = post.reduce((a, b) => a + b, 0);                            // = 1 − β_full
        const postNorm = post.map((p) => p / Z);
        thC = sampleCategorical(rng, postNorm);
        for (let s = 0; s < m; s++) rC[s] = sampleCategorical(rng, piField[classes[s]][thC]);
      }
      fieldAt.set(child, thC);
      residAt.set(child, rC);
      if (tree.edges.has(child)) queue.push(child);   // internal child ⇒ keep descending
    }
  }

  // 4) collect leaf residues.
  const leafResidues = new Map<string, number[]>();
  for (const [node, nm] of tree.leafName) leafResidues.set(nm, residAt.get(node)!);
  return { leafResidues, classes, m };
}
