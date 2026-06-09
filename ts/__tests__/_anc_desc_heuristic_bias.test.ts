/**
 * Quantify the bias from the anc/desc heuristic in logSampledPathsProb.
 *
 * LaTeX `\samplepaths` / `\sampledpathsprob` (doc/tex/main.tex:2362-2388) say:
 *   (m, n) ← (anc(m, n), desc(m, n))
 * i.e. orient each branch so the true evolutionary ancestor (per tree rooted
 * at rootNode) comes first.
 *
 * TS heuristic in mcmc.ts:275-276 and 318-319 says:
 *   ancestor = m === rootNode ? m : n
 * For internal branches not incident to rootNode, this picks the
 * larger-index node as "ancestor" regardless of tree topology.
 *
 * With λ ≠ μ in TKF92, the joint pair HMM has asymmetric I/D transitions,
 * so logPathTransProb is direction-sensitive: scoring the same state path
 * with anc=larger vs anc=true-parent gives different log probabilities.
 *
 * This test quantifies how much the heuristic distorts Q on bimodal-fixture-
 * style configurations and checks whether the distortion is consistent with
 * the observed marginal-chain DB violation.
 */
import {
    TKF92JointPairHMM, TKF92Params,
} from '../tkf';
// `const enum SmideStateIndex` doesn't survive ts-jest's isolated module compilation —
// use numeric literals matching the declaration in smide.ts:
// S=0, M=1, I=2, D=3, E=4.
const S = 0, M = 1, I = 2, D = 3, E = 4;
type SmideStateIndex = number;
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { logPathTransProb, logPairAlignGapProb } from '../hmm';

function makeParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

/**
 * Compute log Q-density per LaTeX `\sampledpathsprob` for a single branch
 * with EXPLICITLY-SPECIFIED ancestor and descendant identification.
 */
function logPathDensityForBranch(
    params: TKF92Params, t: number,
    statePath: SmideStateIndex[], pair: PairwiseAlignment,
    seqLenAnc: number, seqLenDesc: number,
): number {
    const joint = new TKF92JointPairHMM(params, t);
    return logPathTransProb(joint, statePath) - logPairAlignGapProb(joint, pair, seqLenAnc, seqLenDesc);
}

describe('Anc/desc heuristic vs true tree topology on bimodal-style branches', () => {
    const params = makeParams(0.08, 0.11, 0.37, ['0', '1']);

    /**
     * Bimodal fixture topology: ((A=0, B=1)P=2, C=3)R=4 with branches:
     *   (A,P), (B,P), (P,R), (C,R)
     *
     * The tree's true root is R (node 4).  True parents per tree:
     *   A→P, B→P, P→R, C→R.
     *
     * TS heuristic picks "anc = larger-index" for non-root-incident branches.
     * For internal branch (P, R) = (2, 4): heuristic picks anc=4 (R).
     *   That HAPPENS to be correct for THIS branch.
     *
     * For (A, P) = (0, 2): heuristic picks anc=2 (P).  CORRECT.
     * For (B, P) = (1, 2): heuristic picks anc=2 (P).  CORRECT.
     * For (C, R) = (3, 4): heuristic picks anc=4 (R).  CORRECT.
     *
     * So on this 3-leaf fixture with R as true root, the heuristic happens
     * to give correct anc/desc *only when* rootNode = R.
     *
     * What if rootNode is a leaf, say A (0)?
     *   (A, P) = (0, 2): heuristic: m=0=rootNode → anc=0 (A), desc=2 (P). WRONG.
     *   (B, P) = (1, 2): m=1, n=2, neither rootNode → anc=2 (P), desc=1. CORRECT.
     *   (P, R) = (2, 4): m=2, n=4, neither → anc=4 (R), desc=2 (P). CORRECT.
     *   (C, R) = (3, 4): m=3, n=4, neither → anc=4 (R), desc=3 (C). CORRECT.
     * So one branch (A-P) gets WRONG direction when rootNode=A.
     */

    it('logPathTransProb differs under anc/desc swap on asymmetric I-only vs D-only paths', async () => {
        // Take a hypothetical (A, P) branch with t=0.25 and a state path having 2 matches + 2 inserts.
        // This is the (A=0101, P with 2 unaligned residues) configuration from the bimodal fixture.
        const t = 0.25;
        const seqLenLong = 4, seqLenShort = 2;
        // Path with anc=long, desc=short: 2 M, 2 D (delete long's extra residues).
        const path_long_anc: SmideStateIndex[] = [
            S,
            M, M,
            D, D,
            E,
        ];
        // Same alignment but with anc=short, desc=long: 2 M, 2 I.
        const path_short_anc: SmideStateIndex[] = [
            S,
            M, M,
            I, I,
            E,
        ];

        // Pair alignment with X=long, Y=short (canonical).  (0,0), (1,1) matched; X positions 2 and 3 are unaligned.
        const pair_long_x = new PairwiseAlignment([[0, 0], [1, 1]], seqLenLong, seqLenShort);
        // Pair with X=short, Y=long: transpose.
        const pair_short_x = new PairwiseAlignment([[0, 0], [1, 1]], seqLenShort, seqLenLong);

        const lp_long_anc = logPathDensityForBranch(params, t, path_long_anc, pair_long_x, seqLenLong, seqLenShort);
        const lp_short_anc = logPathDensityForBranch(params, t, path_short_anc, pair_short_x, seqLenShort, seqLenLong);

        console.log(`  Path with anc=long (2M, 2D), Q = ${lp_long_anc.toFixed(6)}`);
        console.log(`  Path with anc=short (2M, 2I), Q = ${lp_short_anc.toFixed(6)}`);
        console.log(`  Δ = ${(lp_long_anc - lp_short_anc).toFixed(6)} nats`);
        console.log(`  ratio Q_long / Q_short = ${Math.exp(lp_long_anc - lp_short_anc).toFixed(3)}×`);

        // Just assert finite — the value of Δ is the diagnostic itself.
        expect(Number.isFinite(lp_long_anc)).toBe(true);
        expect(Number.isFinite(lp_short_anc)).toBe(true);
    });

    it('logPairAlignGapProb is direction-invariant (sanity, by TKF reversibility)', async () => {
        const t = 0.25;
        const pair_long_x = new PairwiseAlignment([[0, 0], [1, 1]], 4, 2);
        const pair_short_x = new PairwiseAlignment([[0, 0], [1, 1]], 2, 4);
        const joint = new TKF92JointPairHMM(params, t);
        const lp_long = logPairAlignGapProb(joint, pair_long_x, 4, 2);
        const lp_short = logPairAlignGapProb(joint, pair_short_x, 2, 4);
        console.log(`  GapProb anc=long: ${lp_long.toFixed(6)}, anc=short: ${lp_short.toFixed(6)}, Δ=${(lp_long-lp_short).toExponential(3)}`);
        expect(lp_long).toBeCloseTo(lp_short, 10);
    });

    it('quantify heuristic bias on bimodal-A-P branch: rootNode=A vs rootNode=R', async () => {
        // Branch (A=0, P=2), t=0.25.  Tree root is R (4); true parent of A is P.
        // CASE 1: rootNode = R (4).  Heuristic: m=0, n=2, neither rootNode → anc=n=2=P. CORRECT.
        // CASE 2: rootNode = A (0).  Heuristic: m=0===rootNode → anc=0=A. WRONG.
        //
        // We compute logSampledPathsProb's per-branch contribution under both
        // CASE 1 and CASE 2, with a state path drawn from AlignTraceback as a
        // realistic sample.
        const t = 0.25;
        const seqLenA = 4, seqLenP = 2;

        // Suppose the alignment is: A=0101, P=01.  A[0]↔P[0], A[1]↔P[1], A[2] and A[3] unaligned.
        // History.pairwise.get(A=0, P=2) returns alignment with X=A, Y=P (canonical 0<2 → no transpose).
        // So the canonical pair is [[0,0],[1,1]] with X_len=4 (A), Y_len=2 (P).
        const pairwise_canonical = new PairwiseAlignment([[0, 0], [1, 1]], seqLenA, seqLenP);

        // For SamplePaths/logSampledPathsProb internals:
        // CASE 1 (rootNode=R): anc=P, desc=A.  Pair returned by .get(P, A) is the TRANSPOSE.
        //   joint HMM is parameterized with anc-length seqLen_P=2, desc-length seqLen_A=4.
        //   But the alignment is "anc with 2 residues, desc with 4 residues" → 2M + 2I (descendant has extras).
        const pair_anc_P_desc_A = pairwise_canonical.transpose();
        // CASE 2 (rootNode=A): anc=A, desc=P.  Pair returned by .get(A, P) is canonical (no transpose).
        //   joint HMM with anc=A (4 residues), desc=P (2 residues) → 2M + 2D (ancestor has extras).
        const pair_anc_A_desc_P = pairwise_canonical;

        // Construct a state path for each case (sampled deterministically: the "obvious" path).
        // CASE 1: 2M, 2I
        const path_anc_P: SmideStateIndex[] = [
            S,
            M, M,
            I, I,
            E,
        ];
        // CASE 2: 2M, 2D
        const path_anc_A: SmideStateIndex[] = [
            S,
            M, M,
            D, D,
            E,
        ];

        // Case 1: rootNode=R, anc=P, desc=A. seqLenAnc=2, seqLenDesc=4.
        const Q1 = logPathDensityForBranch(params, t, path_anc_P, pair_anc_P_desc_A, seqLenP, seqLenA);
        // Case 2: rootNode=A, anc=A, desc=P. seqLenAnc=4, seqLenDesc=2.
        const Q2 = logPathDensityForBranch(params, t, path_anc_A, pair_anc_A_desc_P, seqLenA, seqLenP);

        console.log(`  Branch (A,P) with bimodal alignment A=0101 ↔ P=01:`);
        console.log(`  CASE 1 (rootNode=R, correct anc=P): logQ_branch = ${Q1.toFixed(6)}`);
        console.log(`  CASE 2 (rootNode=A, WRONG anc=A):   logQ_branch = ${Q2.toFixed(6)}`);
        console.log(`  Δ = ${(Q1 - Q2).toFixed(6)} nats`);
        console.log(`  Q_correct / Q_wrong = ${Math.exp(Q1 - Q2).toFixed(3)}×`);

        // The bimodal alignment in question is exactly this pattern: 2 extra A-residues.
        // The forward AS at h (high-π state) samples a rootNode; with prob ~4/total it samples a
        // configuration where A is part of the peripheral set chosen as root.
        // Quantify the magnitude — if |Δ| is several nats per branch, this explains the 4× bias.
    });

    it('NON-UNIQUE PATH: interleaved I and D between matches reveals direction-sensitivity', async () => {
        // Branch with t=0.25.  Alignment with interior gaps: X=4, Y=4 with
        // X[0]↔Y[0], X[3]↔Y[3], and X[1], X[2], Y[1], Y[2] all unaligned.
        // There are 6 paths through this alignment (orderings of 2 D and 2 I).
        const t = 0.25;
        const pair = new PairwiseAlignment([[0, 0], [3, 3]], 4, 4);

        const joint = new TKF92JointPairHMM(params, t);
        const gapProb = logPairAlignGapProb(joint, pair, 4, 4);
        console.log(`  Alignment X=4, Y=4, matches at (0,0) and (3,3): logPairAlignGapProb=${gapProb.toFixed(6)}`);

        // Score each of the 6 path orderings.
        const paths = {
            'M DD II M': [S, M, D, D, I, I, M, E],
            'M DI DI M': [S, M, D, I, D, I, M, E],
            'M DI ID M': [S, M, D, I, I, D, M, E],
            'M ID DI M': [S, M, I, D, D, I, M, E],
            'M ID ID M': [S, M, I, D, I, D, M, E],
            'M II DD M': [S, M, I, I, D, D, M, E],
        };
        const logProbs: Record<string, number> = {};
        for (const [name, p] of Object.entries(paths)) {
            const lp = logPathTransProb(joint, p);
            logProbs[name] = lp;
            const Q = lp - gapProb;
            console.log(`  Path '${name}': logPathTransProb=${lp.toFixed(6)}, Q=${Q.toFixed(6)}`);
        }

        // Direction swap: if we treat anc=Y, desc=X (swap), every I becomes D and vice versa.
        // 'M DD II M' under anc-swap → 'M II DD M' (different path).
        // Compare Q for 'M DD II M' (under correct direction) vs Q for 'M II DD M' (under wrong direction).
        const Q_DD_II = logProbs['M DD II M'] - gapProb;
        const Q_II_DD = logProbs['M II DD M'] - gapProb;
        console.log(`\n  Δ_Q('M DD II' vs 'M II DD') = ${(Q_DD_II - Q_II_DD).toFixed(6)} nats`);
        console.log(`  ratio = ${Math.exp(Q_DD_II - Q_II_DD).toFixed(4)}×`);

        const Q_DI_DI = logProbs['M DI DI M'] - gapProb;
        const Q_ID_ID = logProbs['M ID ID M'] - gapProb;
        console.log(`  Δ_Q('M DI DI' vs 'M ID ID') = ${(Q_DI_DI - Q_ID_ID).toFixed(6)} nats`);

        // Note: under TKF reversibility, the SUM of all 6 paths' probabilities equals the same
        // sum under direction swap.  But individual paths can have different probabilities.
        const totalProb = paths['M DD II M'] && Object.values(logProbs).reduce((s, lp) => s + Math.exp(lp), 0);
        console.log(`  exp(logPairAlignGapProb) = ${Math.exp(gapProb).toExponential(4)}`);
        console.log(`  sum exp(logPathTransProb) over 6 paths = ${totalProb.toExponential(4)}`);
        console.log(`  match? ${Math.abs(totalProb - Math.exp(gapProb)) / Math.exp(gapProb) < 1e-10 ? 'YES' : 'NO'}`);
    });

    it('quantify heuristic bias on bimodal-P-R internal branch', async () => {
        // Branch (P=2, R=4) is internal.  True parent of P is R.
        // For most rootNode choices, the heuristic picks anc=4=R (CORRECT).
        // The heuristic FAILS only when rootNode=P=2:
        //   (P, R) = (2, 4): m=2===rootNode → anc=2=P. WRONG.
        const t = 0.12;
        const seqLenP = 2, seqLenR = 4;
        // R is the true root with 4 residues, P with 2.  Alignment: 2 deletes in R→P direction.
        const pairwise_canonical = new PairwiseAlignment([[0, 2], [1, 3]], seqLenP, seqLenR);
        const pair_anc_R_desc_P = pairwise_canonical.transpose();
        const pair_anc_P_desc_R = pairwise_canonical;

        const path_anc_R: SmideStateIndex[] = [
            S,
            D, D,
            M, M,
            E,
        ];
        const path_anc_P: SmideStateIndex[] = [
            S,
            I, I,
            M, M,
            E,
        ];

        const Q1 = logPathDensityForBranch(params, t, path_anc_R, pair_anc_R_desc_P, seqLenR, seqLenP);
        const Q2 = logPathDensityForBranch(params, t, path_anc_P, pair_anc_P_desc_R, seqLenP, seqLenR);

        console.log(`  Branch (P,R) bimodal: P=01 ↔ R=0101 (gaps at R[0,1]):`);
        console.log(`  CASE 1 (correct anc=R, 2D+2M): logQ_branch = ${Q1.toFixed(6)}`);
        console.log(`  CASE 2 (WRONG anc=P, 2I+2M):   logQ_branch = ${Q2.toFixed(6)}`);
        console.log(`  Δ = ${(Q1 - Q2).toFixed(6)} nats`);
        console.log(`  Q_correct / Q_wrong = ${Math.exp(Q1 - Q2).toFixed(3)}×`);
    });
});
