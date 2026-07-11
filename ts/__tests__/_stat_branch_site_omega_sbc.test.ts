/**
 * Simulation-based calibration (SBC, Talts et al. 2018) for the branch-site ω model
 * (Yang-Nielsen 2002 / Zhang-Nielsen-Yang 2005 model A, `\secref{branchsite}`) — the joint check
 * that the term's moves (per-site reassignment Gibbs, conjugate weight Gibbs, ω0/ω2 RW slides)
 * sample the correct posterior over the sampled params (ω0, ω2, the 4 site-class weights).
 *
 * Per replicate: draw a truth (ω0*, ω2*, w*) ~ prior — ω0* ~ Gamma, ω2* ~ Gamma truncated to
 * [1,∞) (the branch-site-test constraint), w* ~ Dir(δ·1_4) — draw a per-column class z_c ~ Cat(w*),
 * SIMULATE each codon column forward on a FIXED tree using the branch-masked generator for its
 * site-class (foreground/background dispatch), then run an MCMC that resamples ONLY the branch-site
 * term params (fixed alignment) and rank each truth param among the posterior draws.  Under correct
 * sampling the normalised ranks pool to Uniform[0,1] → small χ².  A wrong ω Jacobian / weight
 * conjugacy / class-routing would pile ranks at an end → large χ².  `_stat_` ⇒ excluded from fast.
 *
 * This is the codon-plugin sibling of `_stat_sbc_indel` (indel-param SBC) — same rank-uniformity
 * harness, a forward SUBSTITUTION simulator instead of the TKF92 indel simulator.
 */
import { runMCMC, MCMCConfig } from '../mcmc-runner';
import { parseTreeAndMSA, History } from '../history';
import {
    branchSiteOmegaPrior, SITE_CLASS_OF,
    BRANCH_SITE_OMEGA_PARAMS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, N_SITE_CLASSES,
} from '../substmodels/branch-site-omega';
import { foregroundBranchSet } from '../substmodels/branch-omega';
import { buildGY94RateMatrix, GammaPrior, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { codonAlphabet, tokenizeCodonRow, STANDARD_CODON_ORDER } from '../substmodels/codon';
import { sampleDirichlet } from '../substmodels/gtr';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { Children, makeBranchKey, BranchKey, Node } from '../tree';
import { DenseRateMatrix } from '../submat';
import { TKF92Params } from '../tkf';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { resetFelsensteinCaches } from '../cache/felsenstein-cache';
import { resetColumnMemo } from '../cache/column-memo';
import { mersenneTwisterRNG } from '../rng';
import { Real, RandomNumberGenerator } from '../mathutil';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2;
const OMEGA_PRIOR: GammaPrior = { shape: 2, rate: 2 };   // mean 1 (integer shape ⇒ Erlang draw)

/** Gamma(2, rate) = sum of two Exp(rate) via inverse-CDF (integer shape 2). */
function gamma2(rate: number, rng: RandomNumberGenerator): number {
    return (-Math.log(Math.max(rng(), 1e-300)) - Math.log(Math.max(rng(), 1e-300))) / rate;
}
/** Draw a class index ∝ w[k]. */
function drawCat(w: number[], rng: RandomNumberGenerator): number {
    let u = rng();
    for (let k = 0; k < w.length; k++) { u -= w[k]; if (u <= 0) return k; }
    return w.length - 1;
}
const normRank = (x: Real, xs: Real[]): Real => (xs.length ? xs.filter((s) => s < x).length / xs.length : 0.5);

describe('_stat_ SBC: branch-site ω param resampling recovers the prior posterior', () => {
    it('normalised ranks of ω0, ω2, and the site-class weights pool to uniform (χ² small)', async () => {
        const R = 30;
        const L = 24;             // codon columns
        const NITER = 1600;
        const BURN = 500;
        const THIN = 2;
        const K = 4;              // rank-histogram bins
        const CHI2_CRIT = 16.3;   // χ²_{3,0.999}
        const DELTA = 1;          // symmetric Dirichlet concentration on the 4 weights

        // Fixed 4-taxon tree; foreground = terminal branch A.  Structural history (dummy 1-codon rows)
        // gives the tree / branch lengths / node map used by the forward simulator + the chain fixture.
        const newick = '((A:0.6,B:0.4)P:0.2,(C:0.4,D:0.4)Q:0.2)R;';
        const structRows = new Map<string, string>([
            ['A', 'AAA'], ['B', 'AAA'], ['C', 'AAA'], ['D', 'AAA'], ['P', '***'], ['Q', '***'], ['R', '***'],
        ]);
        const hStruct = parseTreeAndMSA(newick, structRows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;
        const ctxS = buildClusterContext(hStruct);
        const root = ctxS.root;
        const leafNames = ['A', 'B', 'C', 'D'];
        const nodeOf = (nm: string) => hStruct.nodeName!.nameToNode!.get(nm)!;
        const fg = foregroundBranchSet(new Set([nodeOf('A')]), hStruct.tree, root, 'stem');
        // Preorder (parent, child, branchKey) list.
        const preorder: Array<{ parent: Node; child: Node; bk: BranchKey }> = [];
        (function walk(n: Node) {
            for (const c of Children(n, hStruct.tree, root)) { preorder.push({ parent: n, child: c, bk: makeBranchKey(n, c) }); walk(c); }
        })(root);

        const ranks: Record<string, Real[]> = { omega0: [], omega2: [], w0: [], w1: [], w2: [], w3: [] };

        for (let rep = 0; rep < R; rep++) {
            const rng = mersenneTwisterRNG(52_000 + rep);
            // --- Draw truth params from the prior. ---
            const omega0 = gamma2(OMEGA_PRIOR.rate, rng);
            let omega2 = gamma2(OMEGA_PRIOR.rate, rng);
            while (omega2 < 1) omega2 = gamma2(OMEGA_PRIOR.rate, rng);   // ω2 ≥ 1 truncation
            const weights = sampleDirichlet(new Array(N_SITE_CLASSES).fill(DELTA), rng);

            // Three generators + their exp(Q·t) per branch; simulate L columns forward.
            const gridQ: DenseRateMatrix[] = [
                buildGY94RateMatrix(omega0, KAPPA, uniform(), true),
                buildGY94RateMatrix(1, KAPPA, uniform(), true),
                buildGY94RateMatrix(omega2, KAPPA, uniform(), true),
            ];
            const P = gridQ.map((Q) => new Map<BranchKey, math_Matrix>());
            const bl = hStruct.branchLength;
            const transRow = (cls: number, bk: BranchKey, from: number): number[] => {
                let m = P[cls].get(bk);
                if (!m) { m = gridQ[cls].exp(bl.get(bk)!) as unknown as math_Matrix; P[cls].set(bk, m); }
                const out = new Array<number>(N_SENSE_CODONS);
                for (let j = 0; j < N_SENSE_CODONS; j++) out[j] = m.get([from, j]) as number;
                return out;
            };
            const leafCodons = new Map<string, number[]>(leafNames.map((n) => [n, []]));
            for (let col = 0; col < L; col++) {
                const z = drawCat(weights, rng);
                const classOf = SITE_CLASS_OF[z](fg);   // branch → gridQ index
                const codonAt = new Map<Node, number>();
                codonAt.set(root, Math.floor(rng() * N_SENSE_CODONS));   // π uniform
                for (const { parent, child, bk } of preorder) {
                    const row = transRow(classOf(bk), bk, codonAt.get(parent)!);
                    let u = rng(), pick = N_SENSE_CODONS - 1;
                    for (let j = 0; j < N_SENSE_CODONS; j++) { u -= row[j]; if (u <= 0) { pick = j; break; } }
                    codonAt.set(child, pick);
                }
                for (const nm of leafNames) leafCodons.get(nm)!.push(codonAt.get(nodeOf(nm))!);
            }

            // Build the simulated (gapless) history: leaf DNA = concatenated codon triplets.
            const rows = new Map<string, string>();
            for (const nm of leafNames) rows.set(nm, leafCodons.get(nm)!.map((i) => STANDARD_CODON_ORDER[i]).join(''));
            for (const nm of ['P', 'Q', 'R']) rows.set(nm, '*'.repeat(3 * L));
            const hTrue = parseTreeAndMSA(newick, rows, codonAlphabet(), '-', undefined, (r) => tokenizeCodonRow(r)).history;

            const base: TKF92Params = { sub: buildGY94RateMatrix(1, KAPPA, uniform(), true), indel: { lambda: 0.02, mu: 0.025, r: 0.5 } };
            // Chain: resample ONLY the branch-site params (fixed alignment), seeded at truth ω's.
            const chainTerm = branchSiteOmegaPrior({
                codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem',
                initialOmegas: [omega0, omega2], dirichletConc: DELTA,
                omega0Prior: OMEGA_PRIOR, omega2Prior: OMEGA_PRIOR,
            });
            const samplesO: number[][] = [], samplesW: number[][] = [];
            const cfg: MCMCConfig = {
                seed: 71_000 + rep, numIterations: NITER, thinning: 1, burnIn: BURN,
                params: base,
                moveWeights: { alignSubtree: 0, alignBranch: 0, alignNode: 0, pruneGraftAlign: 0, pruneGraft: 0, treeScale: 0, branchSlide: 0 } as never,
                subtreeExpansionProb: 0.5, bandWidth: Infinity,
                priorTerms: [chainTerm], recordSampledHistories: false,
                onSampleState: (_cur: History, extra, iter: number) => {
                    if (iter >= BURN && iter % THIN === 0) {
                        samplesO.push([...(extra.get(BRANCH_SITE_OMEGA_PARAMS_SLOT)!.value as number[])]);
                        samplesW.push([...(extra.get(BRANCH_SITE_OMEGA_WEIGHT_SLOT)!.value as number[])]);
                    }
                },
            } as MCMCConfig;
            await runMCMC(hTrue, cfg);

            ranks.omega0.push(normRank(omega0, samplesO.map((s) => s[0])));
            ranks.omega2.push(normRank(omega2, samplesO.map((s) => s[1])));
            for (let k = 0; k < N_SITE_CLASSES; k++) ranks[`w${k}`].push(normRank(weights[k], samplesW.map((s) => s[k])));

            resetFelsensteinCaches();
            resetColumnMemo();
            (globalThis as { gc?: () => void }).gc?.();
        }

        const names = ['omega0', 'omega2', 'w0', 'w1', 'w2', 'w3'];
        const summary: string[] = [];
        let worst = 0;
        for (const name of names) {
            const counts = histogramRanks(ranks[name], K);
            const chi2 = chiSquaredUniformity(counts);
            worst = Math.max(worst, chi2);
            summary.push(`${name}: n=${ranks[name].length} counts=[${counts.join(',')}] χ²=${chi2.toFixed(2)}`);
        }
        // eslint-disable-next-line no-console
        console.log('branch-site-ω SBC ranks (K=4):\n  ' + summary.join('\n  '));
        for (const name of names) {
            expect(ranks[name].length).toBeGreaterThanOrEqual(R - 2);
            expect(chiSquaredUniformity(histogramRanks(ranks[name], K))).toBeLessThan(CHI2_CRIT);
        }
        expect(worst).toBeLessThan(CHI2_CRIT);
    }, 1_200_000);
});

// A minimal structural type for the mathjs matrix returned by DenseRateMatrix.exp (avoid importing mathjs).
interface math_Matrix { get(idx: [number, number]): unknown; }
