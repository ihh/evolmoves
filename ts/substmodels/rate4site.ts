/**
 * Rate4Site — per-site evolutionary-rate estimation (`\secref{rate4site}`), the classic per-column
 * conservation score of Pupko et al. (2002) / Mayrose et al. (2004).  Under the discretised-$\Gamma$
 * rate mixture (`ts/substmodels/gamma.ts`, `yangGammaRates`), each alignment COLUMN carries a hidden
 * rate multiplier $r_c$ drawn from the mean-one $\Gamma(\alpha,1/\alpha)$ discretised to $K$ equal-
 * area categories $\{r_1,\dots,r_K\}$ with uniform prior weights $w_k=1/K$.  Rate4Site reports the
 * per-site EMPIRICAL-BAYES posterior over those categories,
 *
 *     p(k | column c) ∝ w_k · f_c(k),   f_c(k) = ColumnLogProb(c | Q·r_k),
 *
 * and its posterior-MEAN rate $\bar r_c = \sum_k r_k\,p(k|c)$ (Rate4Site's default Bayesian score) plus
 * a discrete credibility band (the central-95% rate interval over the category posterior).  Conserved
 * columns (few substitutions) concentrate mass on the low-rate categories ⇒ $\bar r_c<1$; variable
 * columns ⇒ $\bar r_c>1$.  The grid mean is 1, so the score is a per-site RELATIVE rate.
 *
 * This is a PURE READOUT — NOT a sampler.  It owns no state slot and no operator: it reads the base
 * substitution model + the (fixed or sampled) $\Gamma$ shape $\alpha$ off each recorded trace sample
 * and computes the per-site posterior.  DB-neutral: adding `--rate4site` never touches the MCMC
 * kernel (it renders the `site-quantity` OutputType through `ts/plugin-reports.ts`, trace-averaged).
 * Rate-scaling is applied to the BRANCH LENGTHS ($t\mapsto t\,r_k$), exactly equivalent to scaling the
 * generator $Q\mapsto Q\,r_k$ for the Felsenstein transition probabilities $e^{Qt}$.
 *
 * FIXED-ALIGNMENT in spirit (the per-site posterior is keyed by column); a moving alignment is still
 * safe — the renderer unions the columns it sees — but the per-site index then tracks born/destroyed
 * columns.  When `--sample-gamma` is active the readout uses the sampled $\alpha$ per trace sample
 * (integrating the shape uncertainty out); otherwise it uses the fixed CLI $\alpha$.
 */
import { Real, RandomNumberGenerator, logSumExp, Util } from '../mathutil';
import { StateSlot } from '../priors';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { buildClusterContext, ClusterContext } from '../cluster/cluster-likelihood';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { History } from '../history';
import { yangGammaRates } from './gamma';

/** The $\Gamma$-shape slot the +$\Gamma$ term (`gammaIidRateMixture`) writes when `--sample-gamma`
 *  is active; Rate4Site reads it per sample if present (else uses the fixed CLI $\alpha$). */
const GAMMA_ALPHA_SLOT = 'rates.gammaAlpha';
/** The number-of-categories slot the +$\Gamma$ term writes (fixed for the chain's life). */
const GAMMA_K_SLOT = 'rates.gammaK';

export interface Rate4SiteOpts {
    /** Number of discretised-$\Gamma$ rate categories $K$ (default 4). */
    gammaK?: number;
    /** $\Gamma$ shape $\alpha$ (default 1); the mean is fixed to 1 for every $\alpha$. */
    gammaAlpha?: Real;
}

/**
 * The shared Rate4Site configuration: the base single-class generator, the default $(K,\alpha)$, and
 * a per-$(\alpha,K,\text{branch lengths})$ column-likelihood cache.  Built once; the readout resolves
 * the effective $\alpha$ off each sample.
 */
export interface Rate4SiteConfig {
    /** Base single-class substitution generator $Q$ (the +$\Gamma$ scales it per category). */
    baseQ: DenseRateMatrix;
    /** Default number of rate categories $K$ (used when a sample carries no `rates.gammaK`). */
    K: number;
    /** Default $\Gamma$ shape $\alpha$ (used when a sample carries no `rates.gammaAlpha`). */
    alpha: Real;
    /** Cache of per-(column, category) column log-likelihoods, keyed by $(\alpha,K,\text{branchSig})$. */
    cache: Rate4SiteLLCache;
}

/** Build the shared Rate4Site config from the base substitution model params. */
export function buildRate4SiteConfig(base: TKF92Params, opts: Rate4SiteOpts = {}): Rate4SiteConfig {
    const K = opts.gammaK ?? 4;
    const alpha = opts.gammaAlpha ?? 1;
    if (!(K >= 1) || !Number.isInteger(K)) throw new Error(`buildRate4SiteConfig: gammaK must be an integer ≥ 1, got ${K}`);
    if (!(alpha > 0) || !Number.isFinite(alpha)) throw new Error(`buildRate4SiteConfig: gammaAlpha must be positive finite, got ${alpha}`);
    const baseQ = base.sub.getRepresentativeDense();   // SINGLE-class base expected (the K categories are the Γ grid)
    return { baseQ, K, alpha, cache: new Rate4SiteLLCache(baseQ) };
}

/** A cheap fingerprint of the branch lengths (keys ARE the branches ⇒ implicitly the topology). */
function branchLengthSignature(branchLength: Map<number, number>): string {
    return [...branchLength.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => `${k}:${v}`).join(',');
}

/** Rate-scale a branch-length map by `r` (⇔ scaling the generator $Q\mapsto Q\,r$ for $e^{Qt}$).
 *  Generic over the (branded `BranchKey`) key type so the scaled map still types as a `BranchLengthMap`. */
function scaleBranchLengths<K>(branchLength: Map<K, number>, r: Real): Map<K, number> {
    const out = new Map<K, number>();
    for (const [bk, t] of branchLength) out.set(bk, t * r);
    return out;
}

/**
 * Caches the per-(column, rate-category) column log-likelihood `f_c(k) = ColumnLogProb(c | Q·r_k)`,
 * computed by scaling the branch lengths by `r_k` and running the base Felsenstein once per category.
 * CONSTANT given $(\alpha, K, \text{branch lengths})$, so a per-sample readout that reuses this config
 * only recomputes the $K$ Felsenstein passes when the shape or the branch lengths change.
 */
export class Rate4SiteLLCache {
    private sig: string | null = null;
    private rateGrid: Real[] = [];
    private table = new Map<string, number[]>();   // coord-key → [f_c(k) for k in 0..K-1]
    private prefels: PrecomputedFelsensteinParams[] = [];
    constructor(private readonly baseQ: DenseRateMatrix) {}
    /**
     * The per-column LL table for the given rate grid + history.  Rebuilds the prefels on a
     * `(branchSig, rateGrid)` miss; on a HIT, any column key not yet in the table is filled lazily
     * from the retained prefels.
     *
     * ★ THE LAZY FILL IS THE ISSUE-#43 FIX, APPLIED TO ITS SECOND INSTANCE (2026-11-01).  The
     * signature covers the rate grid, the branch LENGTHS and — because `branchLengthSignature` emits
     * `${branchKey}:${len}` pairs — the TOPOLOGY, but NOT the ALIGNMENT.  An accepted alignment move
     * changes the COLUMN SET while leaving every branch length untouched, so the signature matched, the
     * stale table was returned, and `table.get(key)` for a BORN column was `undefined` ⇒
     * `TypeError: Cannot read properties of undefined (reading 'map')` at `rate4SitePosterior`.
     * MEASURED: `--rate4site --thinning 1` (also 2, 3 and 5) crashed the TS CLI outright; the default
     * `--thinning 10` survived only because consecutive thinned samples almost never share a
     * branch-length signature.  `--rate4site` does NOT fix the alignment — its run reports "Subtree
     * realignment 4/10, Branch realignment 7/7, Node realignment 9/10" — so this was always reachable.
     *
     * Reusing an existing entry is EXACT, by the same argument `branch-site-omega.ts` records for #43:
     * a coordinate key pins every node's residue position in the column, and the topology + branch
     * lengths are in the signature, so an identical key has an identical `f_c(k)`.  Hence the fix is
     * byte-neutral for every run that did not crash, and the only new outputs are the ones that used to
     * be a stack trace.
     */
    get(history: History, ctx: ClusterContext, rateGrid: Real[]): Map<string, number[]> {
        const s = `${branchLengthSignature(history.branchLength)}|${rateGrid.join(',')}`;
        if (s !== this.sig) {
            this.prefels = rateGrid.map(r =>
                precomputeFelsensteinParams(this.baseQ, scaleBranchLengths(history.branchLength, r), history.tree, ctx.root));
            this.table = new Map();
            this.sig = s;
            this.rateGrid = rateGrid.slice();
        }
        for (const col of ctx.msa) {
            const key = ctx.colHash.get(col)!;
            if (this.table.has(key)) continue;
            const res = ColumnResidues(col, history.seqs);
            this.table.set(key, this.prefels.map(pf => ColumnLogProb(res, col, history.tree, pf, ctx.root)));
        }
        return this.table;
    }
    /** The rate grid the currently-cached table was built with (for the caller's band computation). */
    currentGrid(): Real[] { return this.rateGrid; }
}

/** Resolve the effective $(K,\alpha)$ + rate grid for one sample: read the sampled `rates.gammaAlpha`
 *  / `rates.gammaK` if present (integrating the +$\Gamma$ posterior), else the fixed config values. */
function resolveGrid(cfg: Rate4SiteConfig, extra: Map<string, StateSlot>): { K: number; alpha: Real; rateGrid: Real[] } {
    const aSlot = extra.get(GAMMA_ALPHA_SLOT)?.value as number[] | undefined;
    const kSlot = extra.get(GAMMA_K_SLOT)?.value as number[] | undefined;
    const alpha = (aSlot && aSlot.length > 0 && aSlot[0] > 0 && Number.isFinite(aSlot[0])) ? aSlot[0] : cfg.alpha;
    const K = (kSlot && kSlot.length > 0 && Number.isInteger(kSlot[0]) && kSlot[0] >= 1) ? kSlot[0] : cfg.K;
    return { K, alpha, rateGrid: yangGammaRates(K, alpha) };
}

/** The discrete central-$(1-2q)$ credibility band of a category posterior `p` over ascending `rateGrid`:
 *  `lo` = the smallest rate whose cumulative posterior mass ≥ `q`, `hi` = the smallest ≥ `1−q`.  At
 *  `K=1` (a single rate) both collapse to that rate. */
function rateBand(rateGrid: Real[], p: Real[], q: Real): { lo: Real; hi: Real } {
    const qHi = 1 - q;
    let cum = 0, lo = rateGrid[0], hi = rateGrid[rateGrid.length - 1], loSet = false, hiSet = false;
    for (let k = 0; k < rateGrid.length; k++) {
        cum += p[k];
        if (!loSet && cum >= q) { lo = rateGrid[k]; loSet = true; }
        if (!hiSet && cum >= qHi) { hi = rateGrid[k]; hiSet = true; }
    }
    return { lo, hi };
}

/** Per-site Rate4Site posterior readout: per coord-key, the posterior-mean relative rate + its central
 *  95% credibility band, computed from the category posterior `p(k|c) ∝ w_k f_c(k)`, `w_k = 1/K`. */
export interface Rate4SitePosterior {
    /** coord-key → posterior-mean relative rate $\bar r_c$ (the Rate4Site conservation score). */
    rateMean: Map<string, number>;
    /** coord-key → lower 2.5% credibility rate. */
    rateLo: Map<string, number>;
    /** coord-key → upper 97.5% credibility rate. */
    rateHi: Map<string, number>;
}

/**
 * Compute the per-site Rate4Site posterior for one history + sample state.  Uses the config's shared
 * cache (so a per-sample trace readout recomputes the $K$ Felsenstein passes only on a $(\alpha,K,$
 * branch-length$)$ change).  Uniform category weights $w_k=1/K$ (equal-area $\Gamma$ bins); if
 * `rates.gammaAlpha` is in `extra` (i.e. `--sample-gamma`) its value drives the grid, else the fixed
 * config $\alpha$.
 */
export function rate4SitePosterior(
    cfg: Rate4SiteConfig, history: History, extra: Map<string, StateSlot>,
): Rate4SitePosterior {
    const ctx = buildClusterContext(history);
    const { K, rateGrid } = resolveGrid(cfg, extra);
    const table = cfg.cache.get(history, ctx, rateGrid);
    const logW0 = Util.log(1 / K);   // uniform equal-area weights: log w_k = -log K for every k
    const rateMean = new Map<string, number>(), rateLo = new Map<string, number>(), rateHi = new Map<string, number>();
    for (const col of ctx.msa) {
        const key = ctx.colHash.get(col)!;
        const f = table.get(key)!;                        // f_c(k), length K
        const lp = f.map(fc => logW0 + fc);               // log( w_k f_c(k) )
        const Z = logSumExp(lp);
        const p = lp.map(l => Util.exp(l - Z));           // posterior over categories
        let mean = 0;
        for (let k = 0; k < K; k++) mean += rateGrid[k] * p[k];
        const { lo, hi } = rateBand(rateGrid, p, 0.025);
        rateMean.set(key, mean); rateLo.set(key, lo); rateHi.set(key, hi);
    }
    return { rateMean, rateLo, rateHi };
}

/** Convenience: the per-site posterior-mean relative rate only (the scalar Rate4Site score), for the
 *  `site-quantity` renderer.  `_rng` is accepted for signature parity with the other readouts (unused —
 *  Rate4Site is deterministic given the state). */
export function rate4SiteMeanRate(
    cfg: Rate4SiteConfig, history: History, extra: Map<string, StateSlot>, _rng?: RandomNumberGenerator,
): Map<string, number> {
    return rate4SitePosterior(cfg, history, extra).rateMean;
}
