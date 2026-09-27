/**
 * CAT (F2.5) moving-alignment column repair — the born-only column-changing bookkeeping
 * (LaTeX `\secref{cat-moving-align}`, `\eqref{eq:catrepairhr}`).  The CAT specialisation of the
 * TKF-DP born-only repair (`\secref{tkfdp-column-changing}`, `ts/cluster/reassign.ts`
 * {@link import('./reassign').repairBookkeeping}), simplified by the fact that CAT has no
 * coupling: its classes are independent single-column profiles, not coupled blocks.
 *
 * When an alignment/topology move creates or destroys columns, this is the term's
 * `onHistoryProposed` hook.  The realign is scored DECOUPLED (the CAT
 * `'substitution-felsenstein'` override stripped ⇒ ordinary base-model Felsenstein
 * `ℓ_base`, valid on the transiently-unclassified proposed history); the repair then
 *
 *   - carries PERSISTING columns' classes unchanged (same lossless coord key ⇒ same class),
 *   - re-keys the assignment onto the proposed history's columns (the coord-key accounting),
 *   - seats BORN columns (in H', not H) from the CRP PRIOR predictive (join class c ∝ n_c, or
 *     open a fresh class ∝ α_c, drawing its profile from G_0 = Dir(a_π·1)),
 *   - returns the Hastings correction `\eqref{eq:catrepairhr}`:
 *       [L_CAT(H',z') − ℓ_base(H')] − [L_CAT(H,z) − ℓ_base(H)]   (class-aware likelihood correction)
 *       + [crp(z) − crp(z')]                                     (CRP projectivity ratio; cancels the
 *                                                                 runner's Ewens priorDelta)
 *       + [R_G0 − F_G0]                                          (born-seat profile draws; cancel the
 *                                                                 runner's Dirichlet priorDelta).
 *
 * The runner takes the prior delta on the REPAIRED extra, so the crp and G_0 terms cancel and the
 * net accept is the true joint ratio `\eqref{eq:catmovingaccept}` = align-H-R + ΔL_CAT.  When the
 * move changes no columns the correction is 0 (bit-identical to fixed-alignment CAT).
 *
 * ## The born-seat reverse-density subtlety ([[feedback_pin_coordinate_accounting_trap]])
 * Born columns MUST be seated from the CRP PRIOR predictive (NOT the likelihood-informed Neal
 * Alg-8 conditional the `cat.reassignGibbs` sweep uses): only then does the sequential seating
 * density telescope to the full Ewens ratio `crp(z')/crp(z_red)` (CRP projectivity), so the
 * reverse un-birth density is `crp(z)/crp(z_red)` and their ratio is the closed-form
 * `crp(z)−crp(z')` regardless of the drawn assignment.  A new-class profile drawn from G_0 is
 * cancelled EXACTLY by the target's own G_0 profile prior (the auxiliary-variable trick), which is
 * why `F_G0`/`R_G0` appear with the opposite sign to the runner's Dirichlet prior delta.
 */
import { Real, RandomNumberGenerator } from '../mathutil';
import { History } from '../history';
import { TKF92Params } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from './cluster-likelihood';
import { crpLogDensity } from './cap2-crp';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
import {
    buildCatClassQ, readCatClass, readProfiles, writeProfiles, readRho,
    CAT_CLASS_SLOT, CAT_PROFILES_SLOT, CAT_ALPHA_SLOT,
} from './cat';

/** Σ_col ColumnLogProb of `history` scoring each column under the F81/Poisson generator of the
 *  class `classOf(coordKey)` assigns it (missing ⇒ class 0), with `profileOf(classId)` the class
 *  equilibrium.  One prefels per occupied class (the MixDom/subOverride amortisation). */
function catSubLogL(
    history: History, ctx: ClusterContext,
    classOf: (h: string) => number, profileOf: (c: number) => Real[],
    base: TKF92Params, rho?: Real[],
): Real {
    const prefelsByClass = new Map<number, PrecomputedFelsensteinParams>();
    let sum = 0;
    for (const col of ctx.msa) {
        const cid = classOf(ctx.colHash.get(col)!);
        let pf = prefelsByClass.get(cid);
        if (pf === undefined) {
            const Qc = buildCatClassQ(profileOf(cid), rho, base.sub);
            pf = precomputeFelsensteinParams(Qc, history.branchLength, history.tree, ctx.root);
            prefelsByClass.set(cid, pf);
        }
        sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
    }
    return sum;
}

/** Σ_col ColumnLogProb under the BASE single-Q model (the decoupled/stripped Felsenstein the
 *  realign kernel scores with) — one prefels for the whole MSA. */
function baseSubLogL(history: History, ctx: ClusterContext, base: TKF92Params): Real {
    const pf = precomputeFelsensteinParams(base.sub, history.branchLength, history.tree, ctx.root);
    let sum = 0;
    for (const col of ctx.msa) {
        sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
    }
    return sum;
}

/** Draw an index i ∝ (linear) weight `w[i]` (subtractive cumulative). */
function drawByWeights(w: number[], rng: RandomNumberGenerator): number {
    let Z = 0;
    for (const x of w) Z += x;
    let u = rng() * Z;
    for (let i = 0; i < w.length; i++) { u -= w[i]; if (u <= 0) return i; }
    return w.length - 1;
}

export interface CatRepairOpts {
    base: TKF92Params;
    /** Symmetric Dirichlet base-measure concentration a_π (the CAT `dirichletConc`). */
    aPi: Real;
    /** DP concentration α_c fallback (read live from the state's `cat.alphaZ` when present). */
    alphaZ: Real;
}

/**
 * The CAT born-only column-changing repair (`\secref{cat-moving-align}`) — the term's
 * `onHistoryProposed`.  Diffs the old/new histories by lossless coord key, carries persisting
 * columns' classes, seats born columns from the CRP prior predictive, and returns the repaired
 * `column.catClass` / `cat.profiles` patch plus the Hastings correction `\eqref{eq:catrepairhr}`.
 * `region` is only a presence gate (its node contents are unused — the diff recovers the changed
 * columns from the histories); a no-column-change diff yields a 0 correction (bit-identical).
 */
export function catColumnChangingRepair(
    oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator, opts: CatRepairOpts,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
    const { base, aPi } = opts;
    const A = base.sub.getRepresentativeDense().getSize();
    const baseEqm = base.sub.getRepresentativeDense().getEqmProbs();
    const aVec = new Array(A).fill(aPi);
    const alphaZ = (oldState.extra.get(CAT_ALPHA_SLOT)?.value as number[] | undefined)?.[0] ?? opts.alphaZ;
    // CAT-GTR (\secref{cat-gtr}): the shared ρ is a GLOBAL vector, unchanged by a column-changing move
    // (births/deaths don't touch it), so the SAME ρ scores both histories — the class matrices in
    // \eqref{eq:catrepairhr} simply use the shared ρ; the born-seat cancellations are otherwise identical.
    const rho = readRho(oldState.extra);

    const ctxOld = buildClusterContext(oldState.history);
    const ctxNew = buildClusterContext(proposedHistory);
    const z = readCatClass(oldState.extra);          // coord-key → class-id (missing ⇒ 0)
    const profiles = readProfiles(oldState.extra);   // index = class-id; [] ⇒ single base class
    const profileOfOld = (c: number): Real[] => profiles[c] ?? baseEqm;

    // Column diff by the lossless coord key (injective per history ⇒ set membership is exact).
    const oldKeys = ctxOld.hashToCol;
    const newKeys = ctxNew.hashToCol;
    const persisting: string[] = [];
    const born: string[] = [];
    for (const h of newKeys.keys()) { if (oldKeys.has(h)) persisting.push(h); else born.push(h); }
    born.sort();   // deterministic seat order (RNG-replay determinism)

    // Working assignment over the NEW columns.  Class-ids are the old ids for persisting columns;
    // fresh classes take a monotonic counter (renumbered contiguous 0..K-1 at serialization).
    const zPrime = new Map<string, number>();
    const workProfiles = new Map<number, Real[]>();
    profiles.forEach((p, c) => workProfiles.set(c, p));
    if (workProfiles.size === 0) workProfiles.set(0, [...baseEqm]);
    const occ = new Map<number, number>();
    for (const h of persisting) {
        const c = z.get(h) ?? 0;
        zPrime.set(h, c); occ.set(c, (occ.get(c) ?? 0) + 1);
    }
    let nextId = Math.max(0, ...workProfiles.keys()) + 1;
    let fwdProfileDraws = 0;
    for (const b of born) {
        // CRP PRIOR predictive over the currently-seated NEW columns: ∝ n_c (join) or α_c (open).
        const cand: (number | null)[] = [];
        const w: number[] = [];
        // CANONICAL ascending class-id order (ledger reproducibility): rng-selected candidate list ⇒
        // content-derived order, not `occ` insertion order.
        for (const c of [...occ.keys()].sort((a, b) => a - b)) { const n = occ.get(c)!; if (n <= 0) continue; cand.push(c); w.push(n); }
        cand.push(null); w.push(alphaZ);
        const chosen = cand[drawByWeights(w, rng)];
        if (chosen !== null) {
            zPrime.set(b, chosen); occ.set(chosen, occ.get(chosen)! + 1);
        } else {
            const id = nextId++;
            const piNew = sampleDirichlet(aVec, rng);
            workProfiles.set(id, piNew);
            fwdProfileDraws += logDirichletDensity(piNew, aVec);
            zPrime.set(b, id); occ.set(id, 1);
        }
    }

    // Closed classes (occupied in z over the OLD columns, not occupied in z' over the NEW columns):
    // the reverse born-seat re-opens them with their ORIGINAL profiles ⇒ their G_0 density.
    const occOld = new Map<number, number>();
    for (const col of ctxOld.msa) {
        const c = z.get(ctxOld.colHash.get(col)!) ?? 0;
        occOld.set(c, (occOld.get(c) ?? 0) + 1);
    }
    let revProfileDraws = 0;
    for (const [c, n] of occOld) {
        if (n > 0 && (occ.get(c) ?? 0) === 0) revProfileDraws += logDirichletDensity(profileOfOld(c), aVec);
    }

    // Class-aware likelihood correction (CAT − base, both histories).
    const lCatNew = catSubLogL(proposedHistory, ctxNew, (h) => zPrime.get(h) ?? 0, (c) => workProfiles.get(c) ?? baseEqm, base, rho);
    const lBaseNew = baseSubLogL(proposedHistory, ctxNew, base);
    const lCatOld = catSubLogL(oldState.history, ctxOld, (h) => z.get(h) ?? 0, profileOfOld, base, rho);
    const lBaseOld = baseSubLogL(oldState.history, ctxOld, base);

    // CRP projectivity ratio: crp(z over old) − crp(z' over new) (cancels the runner's Ewens priorDelta).
    // CANONICAL ascending-count order (ledger reproducibility): the CRP density is a symmetric function
    // of the count multiset, so sorting the counts fixes the f64 summation order content-derivedly.
    const crpOld = crpLogDensity([...occOld.values()].filter((n) => n > 0).sort((a, b) => a - b), alphaZ);
    const crpNew = crpLogDensity([...occ.values()].filter((n) => n > 0).sort((a, b) => a - b), alphaZ);
    const repairRatio = crpOld - crpNew;

    const logHR = (lCatNew - lBaseNew) - (lCatOld - lBaseOld)
                + repairRatio
                + (revProfileDraws - fwdProfileDraws);

    // Serialize z': renumber occupied classes to contiguous 0..K-1 (label-invariant).
    const occupied = [...occ.entries()].filter(([, n]) => n > 0).map(([c]) => c);
    const relabel = new Map<number, number>();
    occupied.forEach((c, i) => relabel.set(c, i));
    const newAssign = new Map<string, string>();
    for (const col of ctxNew.msa) {
        const h = ctxNew.colHash.get(col)!;
        newAssign.set(h, String(relabel.get(zPrime.get(h) ?? 0)!));
    }
    const newProfiles: Real[][] = occupied.map((c) => workProfiles.get(c)!);

    const extraPatch = new Map<string, StateSlot>();
    extraPatch.set(CAT_CLASS_SLOT, { kind: 'StringMap', value: newAssign });
    extraPatch.set(CAT_PROFILES_SLOT, writeProfiles(newProfiles));
    return { extraPatch, logHR };
}

/** Exposed for the born-seat symmetry unit test: the per-column CAT / base substitution
 *  log-likelihoods {@link catColumnChangingRepair} uses in its correction. */
export const __catRepairInternals__ = { catSubLogL, baseSubLogL };
