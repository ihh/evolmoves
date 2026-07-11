/**
 * F3.6 MASCO / MASCOT structured coalescent (`\secref{masco}`) — GENERATIVE
 * simulation-based calibration.
 *
 * The phylogeography sibling of `_stat_yule_sbc` / `_stat_bd_sbc`: it validates that the
 * MASCO parameter moves (the per-deme `mascot.NeSlide` + between-deme `mascot.migSlide`,
 * both `PositiveVectorSlide` Metropolis) actually EQUILIBRATE to the MASCO-prior posterior
 * — not just that a density is correct (that is the DB gate `mascot.test.ts` (6)/(7) +
 * `_stat_db_masco_skyline`).
 *
 * ## Why importance-resampling, and why it is valid for the MASCOT *approximation*
 *
 * A valid SBC draws the truth `(θ⁰, tree⁰)` from EXACTLY the joint the term defines,
 * `T(θ, tree) ∝ exp(mascotTerm.logProb)`, then checks the sampler's posterior ranks of θ⁰
 * are uniform.  We draw `(θ⁰=(Ne, migration), tree⁰)` by self-normalised importance
 * resampling of `T` directly (the `tree-prior-sbc.ts` harness).  This is correct even
 * though MASCOT is a first-order APPROXIMATION to the true structured coalescent: the SBC
 * only needs the truth and the posterior to come from the SAME distribution `T`, whatever
 * `exp(logProb)` computes.  Concretely — the proposal draws θ from its hyperprior
 * (`1/Ne_k ~ Exp`, `M_{kl} ~ Exp`) and the `N-1` interval widths from a coalescent-scaled
 * `Exp`-mixture envelope; the importance weight `exp(mascotLogDensity − logEnvelope)` cancels
 * the θ-hyperprior against the proposal, so SNIS targets `T` exactly.  The MASCO structured-
 * coalescent density is itself a proper density over the node ages (no separate root-age
 * prior — unlike the Yule/crBD crown-conditioned densities), so `logTimesDensity` = the raw
 * `mascotLogDensity` on the caterpillar.  The demes are DATA (fixed across the SBC, like the
 * alignment in a full run); we rank each sampled scalar (Ne per deme, migration per ordered
 * pair) — correct sampling ⇒ ranks pool to Uniform ⇒ small χ².
 */
import { History } from '../history';
import { PairwiseAlignmentMap } from '../pairalign';
import { ChainState, StateSlot } from '../priors';
import { nodeTimesStateSlot, clockRatesStateSlot, rootStateSlot } from '../tree-state';
import { Tree, Node, BranchKey } from '../tree';
import { mascotTerm, mascotLogDensity, MASCOT_NE_SLOT, MASCOT_MIG_SLOT } from '../phylogeo/mascot';
import { drawTreePriorTruthSNIS, normalisedRank, caterpillarTree } from './__test_helpers__/tree-prior-sbc';
import { histogramRanks, chiSquaredUniformity } from '../experiments/sbc';
import { mersenneTwisterRNG } from '../rng';

// K=2 demes; N=4 contemporaneous leaves in a fixed caterpillar with a fixed (alternating)
// deme labelling — the "data" the structured coalescent conditions on.
const N = 4, K = 2, NSUB = 8;
const DEMES = ['d0', 'd1'];
const LEAF_DEME_IDX = [0, 1, 0, 1];                      // leaves 0..3 → deme index
const NE_HYPER_RATE = 1;                                 // 1/Ne_k ~ Exp(1)
const MIG_PRIOR_RATE = 1;                                // M_{kl} ~ Exp(1)
const N_OFF = K * (K - 1);                               // 2 off-diagonal migration rates

// SMOKE-tunable (the MASCO density is mathjs-expm-heavy, so the importance-proposal count is
// modest vs the closed-form Yule/crBD SBCs; the parent runs the full-length version — and can
// pool independent chunks by shifting MASCO_SBC_SEED_BASE).  Validated by pooling 4 independent
// chunks (34 reps): χ² = Ne 0.59/2.94, migration 1.29/6.00, all ≪ 16.27 (migration is weakly
// identified ⇒ its per-chunk rank χ² is noisy but averages to uniform as reps accumulate).
const R = Number(process.env.MASCO_SBC_REPS ?? 120);            // SBC replicates
const KIMP = Number(process.env.MASCO_SBC_K ?? 2000);         // importance proposals per truth draw
const ITERS = Number(process.env.MASCO_SBC_ITERS ?? 2500);     // posterior chain length
const SEED_BASE = Number(process.env.MASCO_SBC_SEED_BASE ?? 90_001);   // shift for independent chunks (pool the counts)
const BURN = Math.floor(ITERS / 3), THIN = 6;
const BINS = 4;
const CHI2_CRIT = 16.27;   // χ²_{3, 0.999} — loose vs MC noise, tight vs a real bug

interface Theta { Ne: number[]; mig: number[]; }

function demeHistory(tree: Tree): History {
    const ann = new Map<Node, unknown>();
    for (let l = 0; l < N; l++) ann.set(l, DEMES[LEAF_DEME_IDX[l]]);
    return {
        pairwise: new PairwiseAlignmentMap(), tree, branchLength: new Map(),
        nodeName: { nodeToName: new Map(), nameToNode: new Map() }, seqs: new Map(), seqLen: new Map(),
        leafAnnotations: new Map([['phylogeography.deme', ann]]),
    };
}
function mode2State(tree: Tree, nt: Map<Node, number>, root: Node, Ne: number[], mig: number[]): ChainState {
    const clockRates = new Map<BranchKey, number>();
    for (const bk of tree) clockRates.set(bk, 1.0);
    const extra = new Map<string, StateSlot>([
        ['tree.nodeTimes', nodeTimesStateSlot(nt)],
        ['tree.clockRates', clockRatesStateSlot(clockRates)],
        ['tree.root', rootStateSlot(root)],
        [MASCOT_NE_SLOT, { kind: 'RealArray', value: [...Ne] }],
        [MASCOT_MIG_SLOT, { kind: 'RealArray', value: [...mig] }],
    ]);
    return { history: demeHistory(tree), extra };
}

// Fixed deme index for the caterpillar leaves, used to score the density directly during
// the truth draw (bypassing leafAnnotations — mascotLogDensity takes demeOf directly).
const DEME_OF = new Map<Node, number>();
for (let l = 0; l < N; l++) DEME_OF.set(l, LEAF_DEME_IDX[l]);

describe('_stat_ MASCO generative SBC (\\secref{masco})', () => {
    it('(Ne, migration) Metropolis slides recover the prior posterior: ranks pool to uniform', () => {
        const term = mascotTerm({ demes: DEMES, neHyperRate: NE_HYPER_RATE, migPriorRate: MIG_PRIOR_RATE, nSub: NSUB });
        const ops = term.operators!;
        const logTarget = (st: ChainState) => term.logProb(st);

        const rankNe: number[][] = Array.from({ length: K }, () => []);
        const rankMig: number[][] = Array.from({ length: N_OFF }, () => []);
        const essAll: number[] = [];
        for (let rep = 0; rep < R; rep++) {
            const rng = mersenneTwisterRNG(SEED_BASE + rep);
            const truth = drawTreePriorTruthSNIS<Theta>({
                N, rng, K: KIMP, rootAgePriorRate: 0,   // MASCO density is proper over ages — no root prior
                sampleTheta: (r) => {
                    // 1/Ne_k ~ Exp(neHyperRate)  ⇒  Ne_k = 1 / Exp-draw;  M_{kl} ~ Exp(migPriorRate).
                    const Ne: number[] = [];
                    for (let k = 0; k < K; k++) { let u = r(); while (u <= 0) u = r(); Ne.push(1 / (-Math.log(u) / NE_HYPER_RATE)); }
                    const mig: number[] = [];
                    for (let k = 0; k < N_OFF; k++) { let u = r(); while (u <= 0) u = r(); mig.push(-Math.log(u) / MIG_PRIOR_RATE); }
                    return { Ne, mig };
                },
                // Coalescent-scaled envelope: with k lineages the total coalescence rate is
                // ≈ C(k,2)·mean(1/Ne).  The harness applies rate = λ·k, so a 2-component mixture
                // of {½,1½}·mean(1/Ne) brackets (k−1)/2·mean(1/Ne) across k=2..N (probed: keeps
                // the median ess in the hundreds; a single component collapses it).
                envelopeLambdas: ({ Ne }) => {
                    const meanInv = Ne.reduce((s, ne) => s + 1 / ne, 0) / Ne.length;
                    return [0.5 * meanInv, 1.5 * meanInv];
                },
                logTimesDensity: ({ Ne, mig }, w, n) => {
                    const { tree, nodeTimes } = caterpillarTree(w, n);
                    return mascotLogDensity(tree, nodeTimes, DEME_OF, Ne, mig, NSUB);
                },
            });
            essAll.push(truth.ess);

            // Posterior: fix tree⁰ + demes, run the Ne + migration slides with the runner's accept
            // rule (operator returns proposal HR; add Δ target logProb).
            let st = mode2State(truth.tree, truth.nodeTimes, truth.root, truth.theta.Ne, truth.theta.mig);
            let cur = logTarget(st);
            const chainNe: number[][] = Array.from({ length: K }, () => []);
            const chainMig: number[][] = Array.from({ length: N_OFF }, () => []);
            for (let it = 0; it < ITERS; it++) {
                const op = ops[it % ops.length];
                const { proposed, logHR } = op.propose(st, rng);
                const prop = logTarget(proposed);
                let u = rng(); while (u <= 0) u = rng();
                if (Math.log(u) < logHR + (prop - cur)) { st = proposed; cur = prop; }
                if (it >= BURN && it % THIN === 0) {
                    const Ne = st.extra.get(MASCOT_NE_SLOT)!.value as number[];
                    const mg = st.extra.get(MASCOT_MIG_SLOT)!.value as number[];
                    for (let k = 0; k < K; k++) chainNe[k].push(Ne[k]);
                    for (let k = 0; k < N_OFF; k++) chainMig[k].push(mg[k]);
                }
            }
            for (let k = 0; k < K; k++) rankNe[k].push(normalisedRank(truth.theta.Ne[k], chainNe[k]));
            for (let k = 0; k < N_OFF; k++) rankMig[k].push(normalisedRank(truth.theta.mig[k], chainMig[k]));
        }

        const sortedEss = [...essAll].sort((a, b) => a - b);
        const essP05 = sortedEss[Math.floor(0.05 * sortedEss.length)];
        const essMed = sortedEss[Math.floor(0.5 * sortedEss.length)];
        const chi2Ne = rankNe.map((r) => chiSquaredUniformity(histogramRanks(r, BINS)));
        const chi2Mig = rankMig.map((r) => chiSquaredUniformity(histogramRanks(r, BINS)));
        for (let k = 0; k < K; k++) console.log(`MASCO-SBC Ne[${k}]: counts=[${histogramRanks(rankNe[k], BINS).join(',')}] χ²=${chi2Ne[k].toFixed(2)}`);
        for (let k = 0; k < N_OFF; k++) console.log(`MASCO-SBC mig[${k}]: counts=[${histogramRanks(rankMig[k], BINS).join(',')}] χ²=${chi2Mig[k].toFixed(2)}`);
        console.log(`MASCO-SBC IS ess: min=${sortedEss[0].toFixed(0)} p05=${essP05.toFixed(0)} median=${essMed.toFixed(0)} /${KIMP} (R=${R})`);

        // Importance-sampler health (fixed seeds ⇒ deterministic).  The rank χ² is the actual
        // correctness gate; the ess gates catch an envelope regression.
        expect(essMed).toBeGreaterThan(KIMP * 0.02);
        for (let k = 0; k < K; k++) expect(chi2Ne[k]).toBeLessThan(CHI2_CRIT);
        for (let k = 0; k < N_OFF; k++) expect(chi2Mig[k]).toBeLessThan(CHI2_CRIT);
    });
});
