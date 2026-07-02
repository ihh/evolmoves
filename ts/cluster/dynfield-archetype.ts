/**
 * Dynfield archetype-DP reparameterisation (INCREMENT A, `\secref{tkfdp-dynfield}`).
 *
 * The flat dynfield model stored a free `(K_c, L_max, A)` stationary tensor `piField`: one
 * independent Dirichlet simplex per `(class, field)` pair.  That gives θ no structural incentive
 * to act as a coupling mediator — the model can pick each per-(c,θ) distribution independently, so
 * a "field flip" often produces a near-identical emission and no covariation ever emerges
 * (`~/tkf-dp/src/tkfdp/coupling/dynfield/archetypes.py`).
 *
 * The hierarchical extension shares a small ARCHETYPE VOCABULARY `piArch: (K_a, A)` across all
 * `(c, θ)` pairs.  A per-(c,θ) integer map `archAssign[c][θ] ∈ {0..K_a−1}` selects one archetype:
 *
 *     piField[c][θ][:] = piArch[archAssign[c][θ]][:]                               (materialisation)
 *
 * Each archetype keeps the full A-simplex mass (substitution physics stays intact); `arch(c,θ) ~
 * Cat(ρ_arch)` with `ρ_arch` a truncated-stick-breaking prior at concentration `α_arch`, and each
 * `piArch[k] ~ Dir(α_prior)`.
 *
 * The per-(field-rate, site-rate) ELBO / cherry emission is STRUCTURALLY UNCHANGED — the kernel
 * (`dynfield-kernel.ts`, `dynfield-emission.ts`) reads a materialised `(K_c, L, A)` `piField`, so
 * every consumer reads through {@link materialisePiField} at the codec boundary and never sees the
 * archetypes.  Only the PRIOR over the (c,θ)→stationary map and which params the moves touch change.
 *
 * MASTER REDUCTION (bit-identical-when-off): with `K_a = K_c·L_max` and `archAssign = identity`
 * (each (c,θ) its own archetype), `materialisePiField` returns EXACTLY the free tensor, so the term
 * reduces to today's dynfield to machine precision.  {@link identityArchState} builds that state
 * from a free `piField` (used by `writeDynfieldParamSlots` and every fixed-param driver/test).
 */
import { Real } from '../mathutil';

/** Flattened archetype state carried in the `dynfield.*` slots (all `RealArray`; `archAssign`
 *  stores integers as doubles so no new codec kind is needed).  Shapes are recovered from lengths:
 *  `K_a = |piArch| / A`, `K_c·L = |archAssign|`, `K_a = |rhoArch|`. */
export interface ArchetypeState {
  /** `(K_a·A,)` flat archetype simplices `piArch[k*A + a]`. */
  piArchFlat: Real[];
  /** `(K_c·L,)` integer archetype index per (class, field) `archAssign[c*L + θ]`. */
  archAssignFlat: Real[];
  /** `(K_a,)` TSB archetype-selector weights ρ_arch. */
  rhoArch: Real[];
  /** DP concentration α_arch (scalar, in a length-1 array). */
  alphaArch: Real;
  /** Dirichlet base-measure concentration α_prior on each `piArch[k]` (scalar). */
  alphaPrior: Real;
}

/** Truncated stick-breaking `ρ[i] = β_i ∏_{j<i}(1−β_j)`, last atom = remaining mass.
 *  `betas` has length `K_a−1`; returns length `K_a`.  Mirrors `archetypes.py:_stick_breaking`. */
export function archStickBreakingToRho(betas: Real[]): Real[] {
  const Ka = betas.length + 1;
  const rho = new Array<Real>(Ka).fill(0);
  let remaining = 1;
  for (let i = 0; i < Ka - 1; i++) { rho[i] = remaining * betas[i]; remaining *= (1 - betas[i]); }
  rho[Ka - 1] = remaining;
  return rho;
}

/** Build the IDENTITY archetype state from a free `(K_c, L, A)` `piField`: `K_a = K_c·L`, each
 *  `(c,θ)` its OWN archetype `archAssign[c][θ] = c·L + θ`, and `piArch[c·L+θ] = piField[c][θ]`.
 *  This is the master-reduction seed — {@link materialisePiField} of the result is bit-identical to
 *  the input `piField`.  `ρ_arch` and `α_arch` are irrelevant to the materialised likelihood at the
 *  identity mapping (they only shape the archetype PRIOR / reassign move), so they default to a flat
 *  TSB (uniform-ish) and 1. */
export function identityArchState(piField: Real[][][], alphaArch = 1, alphaPrior = 0.5): ArchetypeState {
  const Kc = piField.length, L = piField[0].length, A = piField[0][0].length;
  const Ka = Kc * L;
  const piArchFlat: Real[] = [];
  for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) for (let a = 0; a < A; a++) piArchFlat.push(piField[c][th][a]);
  const archAssignFlat: Real[] = [];
  for (let c = 0; c < Kc; c++) for (let th = 0; th < L; th++) archAssignFlat.push(c * L + th);
  // Flat TSB betas at the Beta(1,α_arch) prior mean 1/(1+α_arch) (archetypes.py:init_archetype_state).
  const betas = new Array<Real>(Math.max(0, Ka - 1)).fill(1 / (1 + alphaArch));
  const rhoArch = archStickBreakingToRho(betas);
  return { piArchFlat, archAssignFlat, rhoArch, alphaArch, alphaPrior };
}

/**
 * Materialise the free `(K_c, L, A)` stationary tensor from an archetype state:
 * `piField[c][θ][a] = piArch[archAssign[c][θ]][a]`.  `Kc` and `L` fix the shape of the
 * `(K_c·L)` `archAssign`; `A = |piArch| / K_a`.  THE read boundary — every consumer of `piField`
 * (kernel scorer, repair singleton-difference, SBC simulator) goes through here, so the archetype
 * indirection is transparent to the emission math.
 */
export function materialisePiField(st: { piArchFlat: Real[]; archAssignFlat: Real[] }, Kc: number, L: number, A: number): Real[][][] {
  const { piArchFlat, archAssignFlat } = st;
  const Ka = Math.round(piArchFlat.length / A);
  const piField: Real[][][] = [];
  for (let c = 0; c < Kc; c++) {
    piField.push([]);
    for (let th = 0; th < L; th++) {
      const k = Math.round(archAssignFlat[c * L + th]);
      if (k < 0 || k >= Ka) throw new Error(`materialisePiField: archAssign[${c}][${th}]=${k} out of range [0,${Ka})`);
      const row = new Array<Real>(A);
      for (let a = 0; a < A; a++) row[a] = piArchFlat[k * A + a];
      piField[c].push(row);
    }
  }
  return piField;
}

/** Read `piArch[k]` (length-A row) out of the flat array. */
export function archRow(piArchFlat: Real[], k: number, A: number): Real[] {
  const row = new Array<Real>(A);
  for (let a = 0; a < A; a++) row[a] = piArchFlat[k * A + a];
  return row;
}
