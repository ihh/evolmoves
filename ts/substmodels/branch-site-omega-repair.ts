/**
 * Branch-site ω (F2.12, Yang-Nielsen model A) moving-alignment column repair — the born-only
 * column-changing bookkeeping (LaTeX `\secref{branchsite-moving-align}`,
 * `\eqref{eq:branchsiterepairhr}`).  The branch-site specialisation of the CAT born-only repair
 * (`\secref{cat-moving-align}`, {@link import('../cluster/cat-repair').catColumnChangingRepair}),
 * SIMPLER than CAT because the mixture is FINITE (4 fixed site-classes) with an EXPLICIT weight
 * vector `w` — not a Dirichlet-process CRP with a continuous per-class profile born from `G_0`.
 *
 * When an alignment move creates or destroys columns, this is the term's `onHistoryProposed` hook.
 * The realign is scored DECOUPLED (the branch-site `'substitution-felsenstein'` override stripped ⇒
 * ordinary base-model Felsenstein `ℓ_base`, valid on the transiently-unclassified proposed history);
 * the repair then
 *
 *   - carries PERSISTING columns' site-classes unchanged (same lossless coord key ⇒ same class),
 *   - re-keys the assignment onto the proposed history's columns,
 *   - seats BORN columns (in H', not H) from the CATEGORICAL PRIOR predictive `z_born ~ Cat(w)`
 *     (the finite-mixture analogue of CAT's CRP predictive — but there is no `G_0` profile to draw,
 *     the 4 generators are fixed by the current (ω0, ω2)),
 *   - returns the Hastings correction `\eqref{eq:branchsiterepairhr}`:
 *       [L_bs(H',z') − ℓ_base(H')] − [L_bs(H,z) − ℓ_base(H)]     (class-aware likelihood correction)
 *       + [Σ_destroyed log w_{z}   − Σ_born log w_{z'}]          (born-seat Hastings; cancels the
 *                                                                 runner's multinomial priorDelta).
 *
 * The runner takes the prior delta on the REPAIRED extra.  The branch-site prior's multinomial
 * allocation term `Σ_k n_k log w_k` changes across the move by exactly `Σ_born log w_{z'} −
 * Σ_destroyed log w_{z}` (`w` is unchanged by a column move; the Dirichlet + Gamma factors are
 * column-independent), which the born-seat Hastings term cancels — so the net accept is the true
 * joint ratio `\eqref{eq:branchsitemovingaccept}` = align-H-R + ΔL_bs.  When the move changes no
 * columns the correction is 0 (bit-identical to fixed-alignment branch-site).
 *
 * ## Born-seat reverse-density discipline ([[feedback_pin_coordinate_accounting_trap]])
 * Born columns MUST be seated from the PRIOR predictive `Cat(w)` (NOT the likelihood-informed
 * `branchSite.reassignGibbs` conditional): only then is the reverse un-birth density the same
 * `Cat(w)` product, so their ratio is the closed-form `Σ_destroyed log w − Σ_born log w`
 * regardless of the drawn assignment — the algebraic statement that makes the identity hold for ANY
 * drawn z' (`branch-site-omega-repair.test.ts`).  Unlike CAT there is NO profile-draw cancellation
 * (the 4 generators are shared/fixed), so the correction is purely the likelihood + the seat ratio.
 */
import { Real, RandomNumberGenerator, Util } from '../mathutil';
import { History } from '../history';
import { TKF92Params } from '../tkf';
import { StateSlot, ChainState } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import {
    BranchSiteOmegaConfig, BranchSiteColumnLLCache,
    readSiteClass, readWeights, readOmegas,
    BRANCH_SITE_OMEGA_CLASS_SLOT,
} from './branch-site-omega';

/** Σ_col ColumnLogProb under the BASE single-Q codon model (the decoupled Felsenstein the realign
 *  kernel scores with when the branch-site override is stripped) — one prefels for the whole MSA. */
function baseSubLogL(history: History, ctx: ClusterContext, base: TKF92Params): Real {
    const pf = precomputeFelsensteinParams(base.sub, history.branchLength, history.tree, ctx.root);
    let sum = 0;
    for (const col of ctx.msa) {
        sum += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, pf, ctx.root);
    }
    return sum;
}

/** Σ_col f_col(z_col) — the ASSIGNED-class branch-masked substitution factor (the value the
 *  branch-site `'substitution-felsenstein'` override returns), via a fresh ω-keyed cache. */
function branchSiteSubLogL(
    history: History, ctx: ClusterContext, cfg: BranchSiteOmegaConfig,
    z: Map<string, number>, omega0: Real, omega2: Real,
): Real {
    const table = new BranchSiteColumnLLCache(cfg.kappa, cfg.codonFreqs, cfg.normalize, cfg.foregroundOf)
        .get(history, ctx, omega0, omega2);
    let sum = 0;
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        sum += table.get(key)![z.get(key) ?? 0];
    }
    return sum;
}

/** Draw a class index `k` ∝ (linear) weight `w[k]` (subtractive cumulative). */
function drawByWeights(w: Real[], rng: RandomNumberGenerator): number {
    let Z = 0;
    for (const x of w) Z += x;
    let u = rng() * Z;
    for (let k = 0; k < w.length; k++) { u -= w[k]; if (u <= 0) return k; }
    return w.length - 1;
}

export interface BranchSiteRepairOpts {
    /** The branch-site config (κ, codon freqs, foreground resolver, ω priors). */
    cfg: BranchSiteOmegaConfig;
    /** The base TKF92 params — the SAME `params.sub` the decoupled realign kernel scores with. */
    base: TKF92Params;
}

/**
 * The branch-site ω born-only column-changing repair (`\secref{branchsite-moving-align}`) — the
 * term's `onHistoryProposed`.  Diffs the old/new histories by lossless coord key, carries persisting
 * columns' site-classes, seats born columns from the categorical prior predictive `Cat(w)`, and
 * returns the repaired `branchSite.siteClass` patch plus the Hastings correction
 * `\eqref{eq:branchsiterepairhr}`.  A no-column-change diff yields a 0 correction (bit-identical).
 */
export function branchSiteColumnChangingRepair(
    oldState: ChainState, proposedHistory: History, rng: RandomNumberGenerator, opts: BranchSiteRepairOpts,
): { extraPatch: Map<string, StateSlot>; logHR: Real } {
    const { cfg, base } = opts;
    const [omega0, omega2] = readOmegas(oldState.extra, cfg.initialOmegas);
    const w = readWeights(oldState.extra);   // length-4 weights; UNCHANGED by a column-changing move
    const logW = w.map((x) => Util.log(Math.max(x, 1e-300)));

    const ctxOld = buildClusterContext(oldState.history);
    const ctxNew = buildClusterContext(proposedHistory);
    const z = readSiteClass(oldState.extra);   // coord-key → class 0..3 (missing ⇒ 0)

    // Column diff by the lossless coord key (injective per history ⇒ set membership is exact).
    const oldKeys = ctxOld.hashToCol;
    const newKeys = ctxNew.hashToCol;
    const born: string[] = [];
    for (const h of newKeys.keys()) if (!oldKeys.has(h)) born.push(h);
    born.sort();   // deterministic seat order (RNG-replay determinism)

    // z' over the NEW columns: carry persisting classes, seat born columns from Cat(w).
    const zPrime = new Map<string, number>();
    for (const h of newKeys.keys()) if (oldKeys.has(h)) zPrime.set(h, z.get(h) ?? 0);
    let fwdSeat = 0;
    for (const b of born) {
        const k = drawByWeights(w, rng);
        zPrime.set(b, k);
        fwdSeat += logW[k];   // forward born-seat density Σ_born log w_{z'}
    }

    // Reverse born-seat: destroyed columns (in OLD, not in NEW) would be re-seated from Cat(w) on
    // the reverse move ⇒ Σ_destroyed log w_{z}.
    let revSeat = 0;
    for (const h of oldKeys.keys()) if (!newKeys.has(h)) revSeat += logW[z.get(h) ?? 0];

    // Class-aware likelihood correction (branch-site − base, both histories).
    const lBsNew = branchSiteSubLogL(proposedHistory, ctxNew, cfg, zPrime, omega0, omega2);
    const lBaseNew = baseSubLogL(proposedHistory, ctxNew, base);
    const lBsOld = branchSiteSubLogL(oldState.history, ctxOld, cfg, z, omega0, omega2);
    const lBaseOld = baseSubLogL(oldState.history, ctxOld, base);

    // The born-seat Hastings term (revSeat − fwdSeat) cancels the runner's multinomial priorDelta
    // (fwdSeat − revSeat) exactly, leaving the net accept = align-H-R + ΔL_bs.
    const logHR = (lBsNew - lBaseNew) - (lBsOld - lBaseOld) + (revSeat - fwdSeat);

    // Serialize z' onto the NEW columns (a StringMap keyed by coord-key; absent ⇒ class 0).
    const strMap = new Map<string, string>();
    for (const col of ctxNew.msa) {
        const key = ctxNew.colHash.get(col)!;
        strMap.set(key, String(zPrime.get(key) ?? 0));
    }
    const extraPatch = new Map<string, StateSlot>();
    extraPatch.set(BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: strMap });
    return { extraPatch, logHR };
}

/** Exposed for the born-seat symmetry unit test: the per-column branch-site / base substitution
 *  log-likelihoods {@link branchSiteColumnChangingRepair} uses in its correction. */
export const __branchSiteRepairInternals__ = { baseSubLogL, branchSiteSubLogL };
