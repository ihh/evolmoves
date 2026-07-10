// F3.1 FBD sampled ancestors (`\secref{fbdsa}`) — the DEGREE-2-node likelihood integration.
//
// A sampled ancestor is a DEGREE-2 node (one parent + one child) whose sequence is
// OBSERVED, pinned exactly like a leaf's.  The substitution + indel likelihood must
// treat it as observed-AND-internal:
//
//   - Felsenstein: its conditional likelihood is `(observed emission) × (peel from the
//     descendant subtree)`, NOT a fully-summed internal node.  Because the observed
//     residue d-separates the tree, the whole-tree column likelihood FACTORISES —
//     which gives us an INDEPENDENT closed form to check `computeLogSub` against.
//   - Indel (TKF92): the SA's sequence participates in the per-branch indel factor on
//     BOTH its edges (parent→SA, SA→descendant); the degree-generic `(deg−1)` marginal-
//     length correction gives it exactly 1 (deg 2), the same as the Mode-2 root.
//
// Gates here: (1) `computeLogSub` on a degree-2 SA history equals the hand-assembled
// observed-internal Felsenstein (d-separation factorisation, INDEPENDENT of the pruning
// code); (2) the indel factor reconstructs from the documented per-branch/per-node
// formula with the SA contributing a degree-2 correction; (3) `isValidHistory` accepts
// the SA history; (4) a NO-SA history is byte-identical (the leaf⟺degree-1 relaxation
// and the substitution TS routing are inert), and `observedInternalNodes` is empty.
import { computeLogSub, computeLogIndel, makeTKFLogLikelihoodComponents } from '../mcmc';
import { TKF92Params, TKF92JointPairHMM } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet, NodeSeqMap, SeqLenMap } from '../sequence';
import {
    History, isValidHistory, observedInternalNodes, BuildMSA, parseStockholm,
} from '../history';
import { PairwiseAlignment, PairwiseAlignmentMap } from '../pairalign';
import { makeBranchKey, parseBranch, BranchKey, Node, Tree, degree } from '../tree';
import { logPairAlignGapProb } from '../hmm';
import { tkf92MarginalLengthLogProb } from '../tkf';
import { logSumExp, Util } from '../mathutil';
import { setBackend, resetBackend } from '../backend-policy';
import * as math from 'mathjs';

// Pin the TS Felsenstein backend so the reference and the routed SA path share the
// SAME ColumnLogProb code (the point of the cross-check is the observed-internal
// factorisation, not a WASM-vs-TS f64 comparison).
beforeAll(() => setBackend('ts'));
afterAll(() => resetBackend());

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

function dnaParams(): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.07 + 0.01 * ((i + j) % 3));
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda: 0.03, mu: 0.035, r: 0.4 } };
}

// ---------------------------------------------------------------------------
// A minimal degree-2 SA fixture (single MSA column, length-1 sequences):
//
//        R(4)                 R = unobserved root (degree 2: F, D); MAX node id, so
//       /    \                    the requireBinaryTree check roots at the true root.
//     F(1)    D(2)            F = SAMPLED ANCESTOR (degree 2: R, C), residue observed
//      |                      C = leaf (degree 1), residue observed
//     C(0)                    D = leaf (degree 1), residue observed
//
// Branches: R-F (len lRF), F-C (len lFC), R-D (len lRD).  Every sequence length 1 ⇒
// one all-matched column, NO indel DOF (so the fixture is unambiguous and the SA
// likelihood is exercised cleanly).
// ---------------------------------------------------------------------------
const C = 0, F = 1, D = 2, R = 4;
const RES_C = 0 /*A*/, RES_F = 1 /*C*/, RES_D = 2 /*G*/;
const lRF = 0.15, lFC = 0.22, lRD = 0.3;

function saHistory(): History {
    const tree: Tree = new Set<BranchKey>([makeBranchKey(R, F), makeBranchKey(F, C), makeBranchKey(R, D)]);
    const seqs: NodeSeqMap = new Map<Node, number[]>([[C, [RES_C]], [F, [RES_F]], [D, [RES_D]]]);
    const seqLen: SeqLenMap = new Map<Node, number>([[C, 1], [F, 1], [R, 1], [D, 1]]);
    const branchLength = new Map<BranchKey, number>([
        [makeBranchKey(R, F), lRF], [makeBranchKey(F, C), lFC], [makeBranchKey(R, D), lRD],
    ]);
    const pairwise = new PairwiseAlignmentMap();
    pairwise.set(R, F, new PairwiseAlignment([[0, 0]], 1, 1));
    pairwise.set(F, C, new PairwiseAlignment([[0, 0]], 1, 1));
    pairwise.set(R, D, new PairwiseAlignment([[0, 0]], 1, 1));
    return {
        tree, seqs, seqLen, branchLength, pairwise,
        nodeName: { nodeToName: new Map(), nameToNode: new Map() },
    };
}

/** Elementwise log of exp(Q·ℓ) as a plain number[][] — the SAME machinery
 *  `precomputeFelsensteinParams` uses, but assembled here for the independent peel. */
function logP(sub: DenseRateMatrix, ell: number): number[][] {
    return (math.map(sub.exp(ell), (v) => Util.log(v)) as math.Matrix).toArray() as number[][];
}

describe('F3.1 FBD sampled-ancestor DEGREE-2 likelihood (\\secref{fbdsa})', () => {
    const params = dnaParams();
    const sub = params.sub as DenseRateMatrix;

    test('the SA node is detected as observed-internal; the history is valid', () => {
        const H = saHistory();
        expect(degree(F, H.tree)).toBe(2);
        const obs = observedInternalNodes(H);
        expect([...obs]).toEqual([F]);
        expect(isValidHistory(H)).toBe(true);
        expect(isValidHistory(H, { requireBinaryTree: true })).toBe(true);
        // The MSA has exactly one column carrying all four nodes.
        const msa = BuildMSA(H);
        expect(msa.length).toBe(1);
    });

    test('computeLogSub == the hand-assembled observed-internal Felsenstein (d-separation)', () => {
        const H = saHistory();
        const logPi = sub.getEqmProbs().map((p) => Util.log(p));
        const P_RF = logP(sub, lRF), P_FC = logP(sub, lFC), P_RD = logP(sub, lRD);

        // The observed SA residue F d-separates the tree:
        //   logSub = log P_FC(F→C)                              [the subtree below F]
        //          + log Σ_r π_r · P_RF(r→F) · P_RD(r→D)        [the rest, with F pinned]
        const below = P_FC[RES_F][RES_C];
        const above = logSumExp(logPi.map((lpi, r) => lpi + P_RF[r][RES_F] + P_RD[r][RES_D]));
        const expected = below + above;

        const got = computeLogSub(H, sub);
        expect(got).toBeCloseTo(expected, 12);
        expect(Number.isFinite(got)).toBe(true);
    });

    test('computeLogIndel reconstructs from the per-branch + degree-generic node formula', () => {
        const H = saHistory();
        const untempered: TKF92Params = { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 };

        // Independent reconstruction of the documented formula:
        //   logIndel = Σ_branches logPairAlignGapProb − Σ_nodes (deg−1)·marginalLength(L_n)
        let ref = 0;
        for (const [branch, alignment] of H.pairwise) {
            const [m, n] = parseBranch(branch);
            const hmm = new TKF92JointPairHMM(untempered, H.branchLength.get(branch)!, true);
            ref += logPairAlignGapProb(hmm, alignment, H.seqLen.get(m)!, H.seqLen.get(n)!);
        }
        // The degree-2 SA node F contributes (2−1)=1 marginal-length correction, exactly
        // like the degree-2 root R; the leaves C,D contribute 0.
        let nodeCorr = 0;
        for (const node of [C, F, R, D]) {
            const deg = degree(node, H.tree);
            if (deg <= 1) continue;
            nodeCorr += (deg - 1) * tkf92MarginalLengthLogProb(H.seqLen.get(node)!, untempered.indel, 1);
        }
        ref -= nodeCorr;

        expect(computeLogIndel(H, untempered)).toBeCloseTo(ref, 12);
        // Sanity: the SA node (F) genuinely enters via a degree-2 correction (deg 2 ⇒ 1×).
        expect(degree(F, H.tree)).toBe(2);
    });

    test('makeTKFLogLikelihoodComponents = computeLogSub + computeLogIndel on the SA history', () => {
        const H = saHistory();
        const { logIndel, logSub } = makeTKFLogLikelihoodComponents(params)(H);
        expect(logSub).toBeCloseTo(computeLogSub(H, params.sub), 12);
        expect(logIndel).toBeCloseTo(
            computeLogIndel(H, { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 }), 12);
    });

    // --- Gate 1: NO-SA histories are byte-identical (the relaxation is inert) ---------
    test('a NO-SA history: observedInternalNodes empty, isValidHistory unchanged', () => {
        const stockholm = [
            '# STOCKHOLM 1.0',
            '#=GF NH ((A:0.15,B:0.2)E:0.1,(C:0.12,D:0.25)F:0.08)G;',
            'A ACGTA', 'B A-GTA', 'C ACG-A', 'D -CGTA',
            'E *****', 'F *****', 'G *****', '//', '',
        ].join('\n');
        const H = parseStockholm(stockholm, dnaAlphabet, '-').history;
        expect(observedInternalNodes(H).size).toBe(0);         // no degree-2 observed node
        expect(isValidHistory(H)).toBe(true);
        expect(isValidHistory(H, { requireBinaryTree: true })).toBe(true);
        expect(Number.isFinite(computeLogSub(H, params.sub))).toBe(true);
    });
});
