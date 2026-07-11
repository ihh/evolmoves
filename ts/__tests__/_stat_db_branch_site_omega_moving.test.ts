/**
 * Branch-site ω moving-alignment DETAILED-BALANCE gate (`\secref{branchsite-moving-align}`): the
 * born-only column repair, composed with the branch-site Gibbs operators, must sample the correct
 * JOINT posterior over (alignment ⊕ site-class assignment).
 *
 * ## Why a SELF-CONTAINED synthetic move (not the real alignment kernel)
 * The branch-site model is inherently CODON (61-state GY94), and the whole-subtree / single-branch
 * realignment kernels have a PRE-EXISTING codon-alphabet index bug in their rewind
 * (`AlignSubtreeRewindSplits`/`rewindIterDeg`, unrelated to this plugin — plain codon `alignBranch`
 * crashes the same way).  So we drive the repair with a SYNTHETIC reversible column add/remove: a
 * deterministic toggle between a 2-column history H₂ and a 3-column history H₃ (H₃ appends one born
 * codon column; columns 0,1 persist by coordinate key).  The toggle's acceptance is assembled EXACTLY
 * as the runner assembles a real column-changing move — the DECOUPLED base-model target ratio
 * (indel + single-Q Felsenstein), plus the repair's Hastings correction, plus the branch-site prior
 * delta on the repaired state.  This is a genuine DB-correct move iff the repair is correct, and it
 * avoids the buggy codon kernel entirely.
 *
 * ## The exact reference (closed form — no importance sampling, unlike CAT)
 * The branch-site mixture is FINITE with 4 fixed generators, so with the two ω's HELD FIXED and the
 * weight vector `w` MARGINALISED (`w ~ Dir(δ·1_4)`), the (history ⊕ labelled class-assignment) target
 * is EXACT:
 *   logπ(H, z) = logIndel(H) + logDirichletMultinomial(n(z); δ·1_4) + Σ_col table_H[col][z_col].
 * The chain samples (z, w); projecting to (H, z) integrates w out ⇒ its stationary marginal IS this.
 *
 * The born-seat reverse-density identity (`branch-site-omega-repair.test.ts`) is the PRIMARY DB
 * proof; this is the statistical backstop.  Env: STAT_NUM_ITER (default 200000), STAT_TV_MAX (0.05).
 */
import { parseTreeAndMSA, History } from '../history';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import {
    branchSiteOmegaPrior, buildBranchSiteOmegaConfig, readSiteClass, siteClassBlockSizes,
    BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
    N_SITE_CLASSES,
} from '../substmodels/branch-site-omega';
import { branchSiteColumnChangingRepair } from '../substmodels/branch-site-omega-repair';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { TKF92Params } from '../tkf';
import { ChainState, StateSlot } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2, O0 = 0.35, O2 = 2.6, DELTA = 1;
const NEWICK = '((A:0.5,B:0.5)P:0.3,C:0.6)R;';

function codonBase(): TKF92Params {
    return { sub: buildGY94RateMatrix(1, KAPPA, uniform(), true), indel: { lambda: 0.05, mu: 0.055, r: 0.5 } };
}
function codonH(rows: [string, string][]): History {
    return parseTreeAndMSA(NEWICK, new Map(rows), codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
}

/** Lanczos log-Γ + log Dirichlet-multinomial (the exact w-marginalised class-assignment prior). */
function lgamma(x: number): number {
    const g = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    let y = x, tmp = x + 5.5; tmp -= (x + 0.5) * Math.log(tmp);
    let ser = 1.000000000190015;
    for (let j = 0; j < 6; j++) ser += g[j] / ++y;
    return -tmp + Math.log(2.5066282746310005 * ser / x);
}
function logDirMult(n: number[], delta: number): number {
    const G = n.length, C = n.reduce((a, b) => a + b, 0);
    let s = lgamma(G * delta) - lgamma(G * delta + C);
    for (let k = 0; k < G; k++) s += lgamma(delta + n[k]) - lgamma(delta);
    return s;
}

describe('branch-site ω moving-alignment repair is detailed-balance-correct (synthetic column toggle)', () => {
    jest.setTimeout(3_600_000);

    it('the born-only repair + Gibbs sample the exact w-marginalised (H ⊕ class) posterior', async () => {
        const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '200000', 10);
        const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '10000', 10);
        const TV_MAX = parseFloat(process.env.STAT_TV_MAX ?? '0.05');
        const base = codonBase();
        const comp = makeTKFLogLikelihoodComponents(base);

        // H₂ (2 codon columns) ↔ H₃ (3 codon columns, one appended BORN column).  Both gapless ⇒
        // columns 0,1 share coordinate keys (persist); H₃'s column 2 is born.  Nonsynonymous variation
        // ⇒ the site-classes are distinguishable.
        const H3 = codonH([['A', 'GATTGGAAA'], ['B', 'AAAACCAAA'], ['C', 'AAAACGAAT'], ['P', '*********'], ['R', '*********']]);
        const H2 = codonH([['A', 'GATTGG'], ['B', 'AAAACC'], ['C', 'AAAACG'], ['P', '******'], ['R', '******']]);

        const term = branchSiteOmegaPrior({
            codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem',
            initialOmegas: [O0, O2], dirichletConc: DELTA, base, omega0Weight: 0, omega2Weight: 0,
        });
        const cfg = buildBranchSiteOmegaConfig({ codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem', initialOmegas: [O0, O2], dirichletConc: DELTA });
        const subOverride = term.likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const weightGibbs = term.operators.find((o) => o.name === 'branchSite.weightGibbs')!;
        const reassign = term.operators.find((o) => o.name === 'branchSite.reassignGibbs')!;

        // Decoupled base target logL = logIndel + single-Q Felsenstein (comp.logSub) — cached per history.
        const decoupledBase = new Map<History, number>([[H2, comp(H2).logIndel + comp(H2).logSub], [H3, comp(H3).logIndel + comp(H3).logSub]]);

        // --- Manual chain: alternate the branch-site Gibbs + the synthetic column toggle. ---
        const rng = mersenneTwisterRNG(20260710);
        let cur: History = H2;
        let extra: Map<string, StateSlot> = new Map<string, StateSlot>([
            [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map<string, string>() }],
            [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES) }],
            [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [O0, O2] }],
        ]);

        const pooled = new Map<string, number>();
        const snap = new Map<string, { h: History; extra: Map<string, StateSlot> }>();
        let toggleAccepts = 0, toggleProposed = 0;
        const keyOf = (h: History, ex: Map<string, StateSlot>): string => {
            const ctx = buildClusterContext(h);
            const cc = readSiteClass(ex);
            const labels = ctx.msa.map((col) => cc.get(ctx.colHash.get(col)!) ?? 0).join('.');
            return `H${ctx.msa.length}|Z=${labels}`;
        };

        for (let it = 0; it < NUM_ITER; it++) {
            // Gibbs on the current history (w | z, then z | w).
            let st: ChainState = { history: cur, extra };
            st = weightGibbs.propose(st, rng).proposed;
            st = reassign.propose(st, rng).proposed;
            extra = st.extra;

            // Synthetic reversible column toggle: cur ↔ other (deterministic proposal ⇒ symmetric).
            const other = cur === H2 ? H3 : H2;
            const { extraPatch, logHR } = branchSiteColumnChangingRepair({ history: cur, extra }, other, rng, { cfg, base });
            const patched = new Map(extra);
            for (const [k, v] of extraPatch) patched.set(k, v);
            const decoupledRatio = decoupledBase.get(other)! - decoupledBase.get(cur)!;
            const priorDelta = term.logProb!({ history: other, extra: patched }) - term.logProb!({ history: cur, extra });
            const logA = decoupledRatio + logHR + priorDelta;
            toggleProposed++;
            if (Math.log(rng()) < logA) { cur = other; extra = patched; toggleAccepts++; }

            if (it >= BURN_IN) {
                const key = keyOf(cur, extra);
                pooled.set(key, (pooled.get(key) ?? 0) + 1);
                if (!snap.has(key)) snap.set(key, { h: cur, extra: new Map(extra) });
            }
        }

        // --- Exact w-marginalised logπ per visited state. ---
        const logPi = new Map<string, number>();
        for (const [key, s] of snap) {
            const ctx = buildClusterContext(s.h);
            const n = siteClassBlockSizes(readSiteClass(s.extra), ctx);
            const lBs = await subOverride(s.h, {} as never, s.extra);
            logPi.set(key, comp(s.h).logIndel + logDirMult(n, DELTA) + lBs);
        }
        const keys = [...snap.keys()];
        const maxLp = Math.max(...keys.map((k) => logPi.get(k)!));
        let Zsum = 0; for (const k of keys) Zsum += Math.exp(logPi.get(k)! - maxLp);
        const piHat = new Map(keys.map((k) => [k, Math.exp(logPi.get(k)! - maxLp) / Zsum]));
        const total = [...pooled.values()].reduce((a, b) => a + b, 0);
        let tv = 0;
        for (const k of keys) tv += Math.abs((pooled.get(k) ?? 0) / total - piHat.get(k)!);
        tv *= 0.5;

        // eslint-disable-next-line no-console
        console.log(`DB(branch-site moving-align, synthetic toggle): support=${keys.length}, samples=${total}, ` +
            `TV=${tv.toFixed(4)}, toggleAccept=${(100 * toggleAccepts / Math.max(1, toggleProposed)).toFixed(1)}%`);

        // Non-vacuity: BOTH histories are visited (the toggle genuinely moves).
        const visits2 = [...pooled.entries()].filter(([k]) => k.startsWith('H2')).reduce((a, [, v]) => a + v, 0);
        const visits3 = total - visits2;
        expect(visits2).toBeGreaterThan(0);
        expect(visits3).toBeGreaterThan(0);
        expect(keys.length).toBeGreaterThan(3);
        expect(tv).toBeLessThan(TV_MAX);
    });
});
