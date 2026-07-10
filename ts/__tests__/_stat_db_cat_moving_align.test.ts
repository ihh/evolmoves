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
 * with the per-block G_0 integral  M_block = ∫ Dir(π|a_π) ∏_{col} ColumnProb(col|Q_F81(π)) dπ  estimated
 * by DEFENSIVE-MIXTURE IMPORTANCE SAMPLING (proposal q = ½ Dir(a_π) + ½ Dir(a_π+κ·n_block), block-signature
 * cached), NOT a plain π~Dir(a_π) average.  This matters: a plain-G_0 average is severely DOWNWARD-biased
 * in log-space for likelihood-peaked (conserved) blocks — a bias that VARIES ACROSS ALIGNMENTS (as columns
 * are born/destroyed) and so re-weights the ALIGNMENT marginal, inflating TV to ≈0.63 against a chain that
 * is in fact DB-correct (proven by `cat-repair.test.ts` + the DB-validated align kernels).  The IS oracle
 * covers both peaked and diffuse blocks ⇒ near-unbiased.  See
 * `doc/findings/cat-moving-align-oracle-blocksum-is-2026-07-10.md`.  A correct joint sampler's
 * (alignment ⊕ partition) marginal must match it; MC error is sized from the spread across independent
 * chains.  α is held fixed (`--weight-cat-alpha 0`) so the reference's Ewens factor is exact.
 *
 * The exact reverse-density identity (`cat-repair.test.ts`) is the PRIMARY DB proof; this gate is the
 * statistical backstop.  The reference oracle is O(distinct-states × STAT_MC) — the per-state per-block
 * G_0 importance-sampling integral — so iters/chains are sized so the pooled TV already sits at the
 * finite-sample floor (< STAT_TV_MAX) while staying runnable in the stat suite (a 200k×6 default would
 * take hours: ~1.2M distinct states each costing an IS integral).  Raise the env knobs for a stricter run.
 *
 * Env knobs: STAT_NUM_ITER (default 40000), STAT_CHAINS (4), STAT_MC (4000 IS profile samples/block),
 *            STAT_KAPPA (4, IS proposal data-concentration), STAT_BURN_IN (5000), STAT_TV_MAX (0.05).
 *            SMOKE with low STAT_NUM_ITER + STAT_MC.
 */
import { parseTreeAndMSA, History } from '../history';
import { runMCMC, MoveType } from '../mcmc-runner';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { catPoissonPrior, buildF81PoissonQ, readCatClass, CAT_ALPHA_SLOT } from '../cluster/cat';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { crpLogDensity } from '../cluster/cap2-crp';
import { precomputeFelsensteinParams, ColumnLogProb } from '../felsenstein';
import { ColumnResidues } from '../msa';
import { sampleDirichlet, logDirichletDensity } from '../substmodels/gtr';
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
        const NUM_ITER = parseInt(process.env.STAT_NUM_ITER ?? '40000', 10);
        const CHAINS = parseInt(process.env.STAT_CHAINS ?? '4', 10);
        const MC = parseInt(process.env.STAT_MC ?? '4000', 10);           // IS profile samples per distinct block
        const KAPPA = parseFloat(process.env.STAT_KAPPA ?? '4');          // IS proposal data-concentration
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

        // --- Per-block G_0 marginal via DEFENSIVE-MIXTURE IMPORTANCE SAMPLING (deterministic oracle). ---
        // The reference's ONLY approximation is the per-block base-measure integral
        //   M_block = ∫ Dir(π|a_π) ∏_{col∈block} ColumnProb(col|Q_F81(π)) dπ.
        // A PLAIN π~Dir(a_π) Monte-Carlo average of this integrand is severely DOWNWARD-biased in
        // log-space (Jensen) for any block whose likelihood peaks AWAY from the uniform profile
        // (conserved / low-diversity columns): Dir(a_π) rarely samples near the peak, so `lse(logs)`
        // is dominated by a few lucky draws and UNDER-estimates log M_block by several nats.  Because
        // that bias grows with the block's likelihood-peakedness — which VARIES ACROSS ALIGNMENTS as
        // columns are born/destroyed — it systematically re-weights the ALIGNMENT marginal while each
        // fixed-alignment partition sub-marginal stays right (why the crude plain-MC oracle passed the
        // 2-column `_stat_cat_db` fixed-alignment gate yet failed the moving gate at TV≈0.63; the
        // chain, proven DB-exact by `cat-repair.test.ts` + the DB-validated align kernels, was correct,
        // the ORACLE was biased — see `doc/findings/cat-moving-align-oracle-blocksum-is-2026-07-10.md`).
        // Fix: an IMPORTANCE proposal  q = ½·Dir(a_π) + ½·Dir(a_π + κ·n_block)  (n_block = the block's
        // pooled residue counts) that covers BOTH peaked (concentrated component) AND diffuse
        // (G_0 component) blocks, giving a low-variance ⇒ near-unbiased log-estimate.  The estimate is
        // cached by the block's residue signature (tree + branch lengths are FIXED across states, so a
        // block's marginal depends only on its columns' residue patterns) — cheap despite many states.
        const isRng = mersenneTwisterRNG(999983);
        const aVec = new Array(dna.length).fill(A_PI);
        const root = buildClusterContext(h0).root;
        const indelOf = makeTKFLogLikelihoodComponents(base);
        type Cols = ReturnType<typeof buildClusterContext>['msa'];
        const blockMarginalCache = new Map<string, number>();
        const logBlockMarginalIS = (cols: Cols, h: History): number => {
            const sig = cols.map((col) => {
                const res = ColumnResidues(col, h.seqs);
                return [...res.entries()].sort((a, b) => a[0] - b[0]).map(([n, r]) => `${n}:${r}`).join(',');
            }).sort().join('|');
            const hit = blockMarginalCache.get(sig);
            if (hit !== undefined) return hit;
            const cnt = new Array(dna.length).fill(0);
            for (const col of cols) for (const r of ColumnResidues(col, h.seqs).values()) if (r >= 0 && r < dna.length) cnt[r] += 1;
            const alphaQ = aVec.map((a, i) => a + KAPPA * cnt[i]);
            const logMix = (pi: number[]): number =>
                lse([Math.log(0.5) + logDirichletDensity(pi, aVec), Math.log(0.5) + logDirichletDensity(pi, alphaQ)]);
            const logs: number[] = [];
            for (let n = 0; n < MC; n++) {
                const pi = isRng() < 0.5 ? sampleDirichlet(aVec, isRng) : sampleDirichlet(alphaQ, isRng);
                const pf = precomputeFelsensteinParams(buildF81PoissonQ(pi, base.sub), h.branchLength, h.tree, root);
                let p = 0;
                for (const col of cols) p += ColumnLogProb(ColumnResidues(col, h.seqs), col, h.tree, pf, root);
                logs.push(p + logDirichletDensity(pi, aVec) - logMix(pi));   // IS weight Dir(π|a)/q(π)
            }
            const v = lse(logs) - Math.log(MC);
            blockMarginalCache.set(sig, v);
            return v;
        };

        // --- Profile-marginalised logπ per visited state (deterministic reference). ---
        const logPi = new Map<string, number>();
        for (const [key, s] of snap) {
            const ctx = buildClusterContext(s.h);
            const cc = readCatClass(s.extra);
            const byClass = new Map<number, Cols>();
            for (const col of ctx.msa) {
                const cid = cc.get(ctx.colHash.get(col)!) ?? 0;
                (byClass.get(cid) ?? byClass.set(cid, []).get(cid)!).push(col);
            }
            const blockSizes: number[] = [];
            let blockSum = 0;
            for (const cols of byClass.values()) { blockSizes.push(cols.length); blockSum += logBlockMarginalIS(cols, s.h); }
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
