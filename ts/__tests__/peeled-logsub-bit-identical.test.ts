/**
 * Bit-identical gate for the peeled three-branch substitution likelihood
 * (`makePeeledLogSub`, `\secref{timevalidreattach}`).
 *
 * `tryTimeValidSlideReattachMTM` re-scores K reattachment candidates that differ
 * ONLY in the three branch lengths incident to the regraft node `m`.  The peeled
 * factorisation precomputes the m-neighbour conditional-likelihood vectors once
 * and redoes only m's combine per candidate (`O(M_dyn·A²)` vs a full
 * `O(M·N·A²)` re-score).  For detailed balance to be inherited unchanged from
 * the DB-validated full-rescore kernel, the peeled `logSub` MUST equal
 * `makeTKFLogLikelihoodComponents(hk).logSub` to f64 round-off for EVERY
 * candidate (the only admissible difference is the reversible-model
 * root-invariance round-off, ~1e-13 per dynamic column).
 *
 * The fixtures are simulated TKF92 histories (ancestral residues + indels), so
 * the test exercises all three column kinds the peel must get right: m-absent
 * (static, summed once), m-present with marginalised internal `m`, and m-present
 * with an OBSERVED ancestral residue at `m`.  Scoring is run over both a
 * single-block dense DNA matrix and an 8-state +Γ block-diagonal matrix, so the
 * block-restricted combine is checked too.  (The history is always simulated
 * with the dense matrix — its observed residues are valid input to either
 * scoring matrix, and both the full re-score and the peel use the SAME scoring
 * matrix, so the comparison is exact.)
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, BuildMSA } from '../history';
import { ColumnNodes } from '../msa';
import { GetTreeNodes, degree, parseBranch, makeBranchKey, Node, BranchLengthMap } from '../tree';
import { SimulateHistory } from '../simulator';
import { makeTKFLogLikelihoodComponents, makeTKFLogIndel, makePeeledLogIndel } from '../mcmc';
import { makePeeledLogSub } from '../felsenstein';
import { mersenneTwisterRNG } from '../rng';

const DNA_ALPH: Alphabet = ['a', 'c', 'g', 't'];
// 8-leaf balanced tree → several internal degree-3 nodes and (with indels) both
// m-present and m-absent columns.
const NEWICK =
    '(((A:0.3,B:0.3)E:0.2,(C:0.3,D:0.3)F:0.2)I:0.2,((G:0.3,H:0.3)J:0.2,(K:0.3,L:0.3)M:0.2)N:0.2)R;';
const LEAVES = ['A', 'B', 'C', 'D', 'G', 'H', 'K', 'L'];

// λ near μ → equilibrium length ≈ λ/(μ−λ) ≈ 13, long enough that some internal
// nodes are deleted in some columns (static columns) but present in others.
const INDEL = { lambda: 0.4, mu: 0.43, r: 0.5 };

function denseDNA(): TKF92Params {
    const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA_ALPH));
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) Q.setRate(a, b, 0.25 + 0.03 * ((a + b) % 3));
    Q.setNegativeDiagonal();
    return { sub: Q, indel: INDEL };
}

/** 4-state DNA × 2 rate categories as a block-diagonal (8 augmented states). */
function gammaDNA(): TKF92Params {
    const mk = (rate: number): DenseRateMatrix => {
        const Q = new DenseRateMatrix(createDummyAlphabetMapping(DNA_ALPH));
        for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) Q.setRate(a, b, rate);
        Q.setNegativeDiagonal();
        return Q;
    };
    return { sub: new BlockyRateMatrix([mk(0.15), mk(0.55)], [0.5, 0.5]), indel: INDEL };
}

interface Fixture { h0: History; m: Node; l: Node; n: Node; x: Node; rootNode: Node; }

function buildFixture(seed: number): Fixture {
    // Parse the Newick (one dummy column) → tree/branchLength/nodeName; then
    // simulate a real TKF92 history on it (ancestral seqs + indels), dense matrix.
    const dummyMsa = new Map(LEAVES.map((nm) => [nm, 'a'] as [string, string]));
    const parsed = parseTreeAndMSA(NEWICK, dummyMsa, DNA_ALPH).history;
    const treeNodes = Array.from(GetTreeNodes(parsed.tree));
    const simRoot = parsed.nodeName.nameToNode.get('R')!;
    const h0 = SimulateHistory(mersenneTwisterRNG(seed), parsed.tree, parsed.branchLength, simRoot, parsed.nodeName, denseDNA(), 120);

    // Likelihood root = nodes[last] (exactly what makeTKFLogLikelihoodComponents uses).
    const rootNode = treeNodes[treeNodes.length - 1];
    const neighboursOf = (v: Node): Node[] => {
        const out: Node[] = [];
        for (const bk of h0.tree) { const [a, b] = parseBranch(bk); if (a === v) out.push(b); if (b === v) out.push(a); }
        return out;
    };
    // Choose an internal degree-3 node m ≠ root that is present in SOME but not
    // ALL columns, so both the static (m-absent) and dynamic (m-present) peel
    // paths are exercised.  Fall back to any degree-3 node if none qualifies.
    const msa = BuildMSA(h0);
    const presentCount = (v: Node): number => msa.reduce((s, col) => s + (ColumnNodes(col).has(v) ? 1 : 0), 0);
    let m = -1;
    for (const v of treeNodes) {
        if (v === rootNode || degree(v, h0.tree) !== 3) continue;
        const pc = presentCount(v);
        if (pc > 0 && pc < msa.length) { m = v; break; }
    }
    if (m < 0) for (const v of treeNodes) if (v !== rootNode && degree(v, h0.tree) === 3) { m = v; break; }
    if (m < 0) throw new Error('no internal degree-3 node ≠ root');
    const [l, n, x] = neighboursOf(m);
    return { h0, m, l, n, x, rootNode };
}

function checkBitIdentical(scoreParams: TKF92Params, fix: Fixture, tag: string): void {
    const { h0, m, l, n, x, rootNode } = fix;
    const components = makeTKFLogLikelihoodComponents(scoreParams);
    const lmKey = makeBranchKey(m, l), mnKey = makeBranchKey(m, n), mxKey = makeBranchKey(m, x);
    const baseLm = h0.branchLength.get(lmKey)!, baseMn = h0.branchLength.get(mnKey)!, baseMx = h0.branchLength.get(mxKey)!;

    const peel = makePeeledLogSub(h0, scoreParams.sub, m, l, n, x, rootNode);
    const peelIndel = makePeeledLogIndel(h0, scoreParams, m, l, n, x);
    const fullIndel = makeTKFLogIndel(scoreParams);
    const msaLen = BuildMSA(h0).length;
    // Both column kinds must be exercised, and they must partition the MSA.
    expect(peel.dynamicColumns + peel.staticColumns).toBe(msaLen);
    expect(peel.dynamicColumns).toBeGreaterThan(0);
    expect(peel.staticColumns).toBeGreaterThan(0);

    const rng = mersenneTwisterRNG(20260618);
    const candidates: Array<[number, number, number]> = [
        [baseLm, baseMn, baseMx],                       // baseline reproduces h0
        [baseLm * 0.1, baseMn * 3.0, baseMx * 0.5],
        [baseLm * 5.0, baseMn * 0.2, baseMx * 2.0],
        [0.02, 1.5, 0.7],
        [1.2, 0.03, 0.9],
    ];
    for (let i = 0; i < 8; i++) candidates.push([0.02 + 2 * rng(), 0.02 + 2 * rng(), 0.02 + 2 * rng()]);

    let maxDiff = 0, maxDiffIndel = 0;
    for (const [lm, mn, mx] of candidates) {
        const bl: BranchLengthMap = new Map(h0.branchLength);
        bl.set(lmKey, lm); bl.set(mnKey, mn); bl.set(mxKey, mx);
        const hk: History = { ...h0, branchLength: bl };
        const full = components(hk).logSub;
        const peeled = peel.evaluate(lm, mn, mx);
        expect(Number.isFinite(full)).toBe(true);
        expect(Number.isFinite(peeled)).toBe(true);
        maxDiff = Math.max(maxDiff, Math.abs(full - peeled));
        // indel side: transition-count peel vs full per-branch re-walk
        const fIndel = fullIndel(hk), pIndel = peelIndel.evaluate(lm, mn, mx);
        expect(Number.isFinite(fIndel)).toBe(true);
        maxDiffIndel = Math.max(maxDiffIndel, Math.abs(fIndel - pIndel));
    }
    // eslint-disable-next-line no-console
    console.log(`[peeled logSub: ${tag}] m=${m} nbrs=(${l},${n},${x}) static=${peel.staticColumns} dyn=${peel.dynamicColumns} ` +
        `candidates=${candidates.length} maxDiff=${maxDiff.toExponential(3)} maxDiffIndel=${maxDiffIndel.toExponential(3)}`);
    expect(maxDiff).toBeLessThan(1e-9);
    expect(maxDiffIndel).toBeLessThan(1e-9);
}

describe('peeled three-branch logSub — bit-identical to full re-score', () => {
    it('matches makeTKFLogLikelihoodComponents.logSub (dense DNA, several seeds)', () => {
        for (const seed of [20260618, 20260701, 20260815]) checkBitIdentical(denseDNA(), buildFixture(seed), `DNA s=${seed}`);
    });

    it('matches under a block-diagonal +Γ matrix (block-restricted combine)', () => {
        for (const seed of [20260618, 20260902]) checkBitIdentical(gammaDNA(), buildFixture(seed), `+Γ s=${seed}`);
    });
});
