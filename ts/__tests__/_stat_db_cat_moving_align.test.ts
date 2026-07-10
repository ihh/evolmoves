/**
 * CAT moving-alignment DETAILED-BALANCE gate (`\secref{cat-moving-align}`): the CAT term co-sampling
 * the ALIGNMENT (alignSubtree/alignBranch/alignNode + the born-only column repair) must sample the
 * correct JOINT posterior over (alignment ⊕ site-class partition).
 *
 * Exact-oracle across-chain gate, PROFILE-MARGINALISED (the `_stat_cat_db` MC-integrated-G_0
 * methodology, extended to a moving alignment).  The chain samples the continuous per-class profiles
 * and the class LABELS; we project every visited state to (alignment ⊕ class PARTITION) and compare
 * its pooled empirical frequency to the EXACT profile-marginalised log-target
 *
 *   logπ(H, partition) = logIndel(H)                                  [TKF92 indel factor]
 *                      + crpLogDensity(blockSizes, α)                 [Ewens partition prior]
 *                      + Σ_block log E_{π~G_0}[ ∏_{col∈block} ColumnProb(col | Q_F81(π)) ]
 *
 * with the per-block G_0 integral estimated by a LARGE Monte-Carlo average over π~Dir(a_π·1), the
 * SAME fixed sample set (and the SAME fixed F81 prefels — branch lengths + tree are fixed) for every
 * state, so the reference is a deterministic zero-noise oracle.  A correct joint sampler's
 * (alignment ⊕ partition) marginal must match it; MC error is sized from the spread across
 * independent chains.  α is held fixed (`--weight-cat-alpha 0`) so the reference's Ewens factor is
 * exact.
 *
 * Env knobs: STAT_NUM_ITER (default 200000), STAT_CHAINS (6), STAT_MC (3000 profile samples),
 *            STAT_BURN_IN (5000), STAT_TV_MAX (0.05).  SMOKE with low STAT_NUM_ITER + STAT_MC.
 */
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { catPoissonPrior, buildF81PoissonQ, readCatClass, CAT_ALPHA_SLOT } from '../cluster/cat';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { crpLogDensity } from '../cluster/cap2-crp';
import { precomputeFelsensteinParams, ColumnLogProb, PrecomputedFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { sampleDirichlet } from '../substmodels/gtr';
import { createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { StateSlot } from '../priors';
import { parseBranch } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { logSumExp as lse } from '../mathutil';

const dna = ['a', 'c', 'g', 't'];
function dnaBase(): TKF92Params {
    const map = createDummyAlphabetMapping(dna);
    const eqm = [0.4, 0.3, 0.2, 0.1];
    const Q = new DenseRateMatrix(map, eqm);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, eqm[j]);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
}

const A_PI = 1.0, ALPHA = 0.8;

// A tiny fixture with an indel (B is one residue shorter) so alignment moves create/destroy a column.
function fixture(): History {
    return parseTreeAndMSA('((A:0.4,B:0.5)P:0.3,C:0.6)R;', new Map([
        ['A', 'acgt'], ['B', 'ac-t'], ['C', 'acgt'], ['P', '****'], ['R', '****'],
    ]), dna).history;
}

/** Joint-state key: pairwise alignments ⊕ seq lengths ⊕ the class PARTITION (column-index groups). */
function stateKey(h: History, extra: Map<string, StateSlot>): string {
    const pw: string[] = [];
    for (const bk of [...h.tree].sort()) {
        const [a, b] = parseBranch(bk);
        const p = h.pairwise.get(a, b);
        if (!p) continue;
        pw.push(`${bk}:${p.getPairs().map((pp) => `${pp[0]}-${pp[1]}`).join(';')}`);
    }
    const lens = [...h.seqLen.entries()].sort((x, y) => x[0] - y[0]).map(([n, l]) => `${n}=${l}`).join(',');
    const ctx = buildClusterContext(h);
    const cc = readCatClass(extra);
    const byClass = new Map<number, number[]>();
    ctx.msa.forEach((col, i) => {
        const c = cc.get(ctx.colHash.get(col)!) ?? 0;
        (byClass.get(c) ?? byClass.set(c, []).get(c)!).push(i);
    });
    const groups = [...byClass.values()].map((g) => g.sort((a, b) => a - b).join('.')).sort();
    return 'PW=' + pw.join('|') + '||L=' + lens + '||Z=' + groups.join(',');
}

describe('CAT moving-alignment repair is detailed-balance-correct on the joint (alignment ⊕ partition) posterior', () => {
    jest.setTimeout(3_600_000);

    it('matches the exact profile-marginalised π̂ across independent chains (TV at floor)', async () => {
        const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '200000', 10);
        const CHAINS = parseInt(process.env.STAT_CHAINS ?? '6', 10);
        const MC = parseInt(process.env.STAT_MC ?? '3000', 10);
        const BURN_IN = parseInt(process.env.STAT_BURN_IN ?? '5000', 10);
        const TV_MAX = parseFloat(process.env.STAT_TV_MAX ?? '0.05');
        const base = dnaBase();
        const h0 = fixture();

        // --- Run K independent chains, pool per-state visits, snapshot one {h,extra} per state. ---
        const pooled = new Map<string, number>();
        const perChain: Array<Map<string, number>> = [];
        const snap = new Map<string, { h: History; extra: Map<string, StateSlot> }>();
        let acceptAlign = 0, alignProposed = 0;

        for (let c = 0; c < CHAINS; c++) {
            // α held FIXED (alphaWeight 0) so the reference's Ewens factor at α=ALPHA is exact.
            const term = catPoissonPrior(base, { alphaZ: ALPHA, dirichletConc: A_PI, profileKappa: 300, alphaWeight: 0 });
            const chainVisits = new Map<string, number>();
            const onSampleState = (h: History, extra: Map<string, StateSlot>, iter: number, mt: MoveType, acc: boolean) => {
                if (mt === 'alignSubtree' || mt === 'alignBranch' || mt === 'alignNode') { alignProposed++; if (acc) acceptAlign++; }
                if (iter < BURN_IN) return;
                // Hold α fixed so the reference Ewens factor is exact.
                extra.set(CAT_ALPHA_SLOT, { kind: 'RealArray', value: [ALPHA] });
                const key = stateKey(h, extra);
                chainVisits.set(key, (chainVisits.get(key) ?? 0) + 1);
                pooled.set(key, (pooled.get(key) ?? 0) + 1);
                if (!snap.has(key)) snap.set(key, { h, extra: new Map(extra) });
            };
            await runMCMC(h0, {
                seed: 20260710 + c * 101, params: base, numIterations: NUM_ITER,
                moveWeights: { alignSubtree: 1, alignBranch: 1, alignNode: 1 } as never,
                bandWidth: Infinity, subtreeExpansionProb: 0.5,
                strictMoves: true, priorTerms: [term],
                onSampleState, skipSampledHistoriesStorage: true,
            });
            perChain.push(chainVisits);
        }

        // --- Fixed F81 prefels for the MC profile samples (branch lengths + tree are FIXED). ---
        const mcRng = mersenneTwisterRNG(999983);
        const aVec = new Array(dna.length).fill(A_PI);
        const prefels: PrecomputedFelsensteinParams[] = [];
        for (let n = 0; n < MC; n++) {
            const pi = sampleDirichlet(aVec, mcRng);
            prefels.push(precomputeFelsensteinParams(buildF81PoissonQ(pi, base.sub), h0.branchLength, h0.tree, buildClusterContext(h0).root));
        }
        const indelOf = makeTKFLogLikelihoodComponents(base);

        // --- Exact profile-marginalised logπ per visited state (deterministic reference). ---
        const logPi = new Map<string, number>();
        for (const [key, s] of snap) {
            const ctx = buildClusterContext(s.h);
            const cc = readCatClass(s.extra);
            const byClass = new Map<number, typeof ctx.msa>();
            for (const col of ctx.msa) {
                const cid = cc.get(ctx.colHash.get(col)!) ?? 0;
                (byClass.get(cid) ?? byClass.set(cid, []).get(cid)!).push(col);
            }
            const blockSizes: number[] = [];
            let blockSum = 0;
            for (const cols of byClass.values()) {
                blockSizes.push(cols.length);
                // log E_{π~G0}[∏_{col} ColumnProb(col|π)] via the shared fixed MC prefels.
                const logs: number[] = [];
                for (let n = 0; n < MC; n++) {
                    let p = 0;
                    for (const col of cols) p += ColumnLogProb(ColumnResidues(col, s.h.seqs), col, s.h.tree, prefels[n], ctx.root);
                    logs.push(p);
                }
                blockSum += lse(logs) - Math.log(MC);
            }
            logPi.set(key, indelOf(s.h).logIndel + crpLogDensity(blockSizes, ALPHA) + blockSum);
        }

        // --- Normalise π̂ over the visited union; TV vs pooled empirical; across-chain spread. ---
        const keys = [...snap.keys()];
        const Z = lse(keys.map((k) => logPi.get(k)!));
        const piHat = new Map(keys.map((k) => [k, Math.exp(logPi.get(k)! - Z)]));
        const total = [...pooled.values()].reduce((a, b) => a + b, 0);
        let tv = 0;
        for (const k of keys) tv += Math.abs((pooled.get(k) ?? 0) / total - piHat.get(k)!);
        tv *= 0.5;

        // Per-chain TV spread (each chain is one i.i.d. realisation of the whole distribution).
        const chainTVs = perChain.map((cv) => {
            const t = cv.size ? [...cv.values()].reduce((a, b) => a + b, 0) : 1;
            let d = 0;
            for (const k of keys) d += Math.abs((cv.get(k) ?? 0) / t - piHat.get(k)!);
            return 0.5 * d;
        });
        const meanChainTV = chainTVs.reduce((a, b) => a + b, 0) / chainTVs.length;

        // eslint-disable-next-line no-console
        console.log(`DB(cat moving-align): support=${keys.length}, samples=${total}, TV(pooled)=${tv.toFixed(4)}, ` +
            `meanChainTV=${meanChainTV.toFixed(4)}, accept(align)=${(100 * acceptAlign / Math.max(1, alignProposed)).toFixed(1)}%`);

        // Non-vacuity: the alignment genuinely moves (born/destroyed columns exercise the repair).
        expect(keys.length).toBeGreaterThan(3);
        expect(acceptAlign).toBeGreaterThan(0);
        // Aggregate DB: the pooled empirical matches the exact profile-marginalised π̂.
        expect(tv).toBeLessThan(TV_MAX);
    });
});
