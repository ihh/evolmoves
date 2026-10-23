/**
 * Bit-identical gate for the peeled SINGLE-branch substitution likelihood
 * (`makePeeledLogSub`, `\secref{slicesample}`).
 *
 * `\slicebranch` slice-samples one branch length `ℓ_b` for a branch `b = (u,v)`,
 * evaluating the substitution likelihood at many trial lengths per step with the
 * topology and MSA held fixed.  The peeled factorisation precomputes the two
 * endpoint conditional-likelihood profiles once and redoes only the across-branch
 * combine per length (`O(M_dyn·A²)` vs a full `O(M·N·A²)` re-score).  For the
 * slice move to sample the exact full conditional, the peeled `logSub` MUST equal
 * `makeTKFLogLikelihoodComponents(h_b).logSub` to f64 round-off at EVERY length
 * (the only admissible difference is the reversible-model root-invariance
 * round-off, ~1e-13 per dynamic column).
 *
 * The fixtures are simulated TKF92 histories (ancestral residues + indels), and
 * the branch is chosen to be present in SOME but not ALL columns, so both column
 * kinds are exercised: endpoint-absent (static, summed once) and both-present
 * (dynamic, the peeled across-branch combine, including columns with an OBSERVED
 * ancestral residue at an endpoint).  Scoring runs over both a single-block dense
 * DNA matrix and an 8-state +Γ block-diagonal matrix, so the block-restricted
 * combine is checked too.  (The history is always simulated with the dense
 * matrix — its observed residues are valid input to either scoring matrix, and
 * both the full re-score and the peel use the SAME scoring matrix, so the
 * comparison is exact.)
 *
 * The indel side of `\slicebranch` is NOT peeled here: it calls the existing
 * `logPairAlignGapProb` (the hypergeometric ₂F₁ form) on the single varying
 * branch — already covered by the pair-HMM tests — whose O(L)→O(1) saving is
 * negligible against this O(cols·A²) substitution cost.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { History, parseTreeAndMSA, BuildMSA } from '../history';
import { ColumnNodes } from '../msa';
import { GetTreeNodes, parseBranch, makeBranchKey, Node, BranchLengthMap } from '../tree';
import { SimulateHistory } from '../simulator';
import { makeTKFLogLikelihoodComponents } from '../mcmc';
import { makePeeledLogSub } from '../felsenstein';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import { mersenneTwisterRNG } from '../rng';

const DNA_ALPH: Alphabet = ['a', 'c', 'g', 't'];
// 8-leaf balanced tree → several internal branches and (with indels) both
// both-endpoints-present and endpoint-absent columns.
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

interface Fixture { h0: History; u: Node; v: Node; rootNode: Node; }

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
    const msa = BuildMSA(h0);
    const bothPresent = (a: Node, b: Node): number =>
        msa.reduce((s, col) => { const cn = ColumnNodes(col); return s + (cn.has(a) && cn.has(b) ? 1 : 0); }, 0);
    // Choose a branch (u,v) present in SOME but not ALL columns, so both the
    // static (endpoint-absent) and dynamic (both-present) peel paths are
    // exercised.  Fall back to any branch with both endpoints present somewhere.
    let u = -1, v = -1, fallbackU = -1, fallbackV = -1;
    for (const bk of h0.tree) {
        const [a, b] = parseBranch(bk);
        const both = bothPresent(a, b);
        if (both > 0 && fallbackU < 0) { fallbackU = a; fallbackV = b; }
        if (both > 0 && both < msa.length) { u = a; v = b; break; }
    }
    if (u < 0) { u = fallbackU; v = fallbackV; }
    if (u < 0) throw new Error('no branch with both endpoints present in any column');
    return { h0, u, v, rootNode };
}

function checkBitIdentical(scoreParams: TKF92Params, fix: Fixture, tag: string): void {
    const { h0, u, v, rootNode } = fix;
    const components = makeTKFLogLikelihoodComponents(scoreParams);
    const uvKey = makeBranchKey(u, v);
    const baseLen = h0.branchLength.get(uvKey)!;

    const peel = makePeeledLogSub(h0, scoreParams.sub, u, v, rootNode);
    const msaLen = BuildMSA(h0).length;
    // Both column kinds must be exercised, and they must partition the MSA.
    expect(peel.dynamicColumns + peel.staticColumns).toBe(msaLen);
    expect(peel.dynamicColumns).toBeGreaterThan(0);
    expect(peel.staticColumns).toBeGreaterThan(0);

    const rng = mersenneTwisterRNG(20260618);
    const lengths: number[] = [baseLen, baseLen * 0.1, baseLen * 5.0, 0.02, 1.2, 0.5, 3.0];
    for (let i = 0; i < 8; i++) lengths.push(0.02 + 3 * rng());

    let maxDiff = 0;
    for (const len of lengths) {
        const bl: BranchLengthMap = new Map(h0.branchLength);
        bl.set(uvKey, len);
        const hk: History = { ...h0, branchLength: bl };
        const full = components(hk).logSub;
        const peeled = peel.evaluate(len);
        expect(Number.isFinite(full)).toBe(true);
        expect(Number.isFinite(peeled)).toBe(true);
        maxDiff = Math.max(maxDiff, Math.abs(full - peeled));
    }
    // eslint-disable-next-line no-console
    console.log(`[peeled branch logSub: ${tag}] b=(${u},${v}) static=${peel.staticColumns} dyn=${peel.dynamicColumns} ` +
        `lengths=${lengths.length} maxDiff=${maxDiff.toExponential(3)}`);
    expect(maxDiff).toBeLessThan(1e-9);
}

describe('peeled single-branch logSub — bit-identical to full re-score', () => {
    it('matches makeTKFLogLikelihoodComponents.logSub (dense DNA, several seeds)', () => {
        for (const seed of [20260618, 20260701, 20260815]) checkBitIdentical(denseDNA(), buildFixture(seed), `DNA s=${seed}`);
    });

    it('matches under a block-diagonal +Γ matrix (block-restricted combine)', () => {
        for (const seed of [20260618, 20260902]) checkBitIdentical(gammaDNA(), buildFixture(seed), `+Γ s=${seed}`);
    });

    // Guard-audit #5 regression: a 61-codon GY94 reversible-eigensolve exp(Q·t) at a TINY branch length
    // rounds ~744 off-diagonals slightly negative (t~1e-5), and the per-length combine's `logExpArr`
    // used a bare `Util.log(val)` → NaN (the slice sampler step-outs/shrinks to exactly these tiny ℓ_b).
    // The `Util.log(Math.max(val,0))` clamp (mirroring carried-clv.ts) keeps the result FINITE (log(0)=−∞
    // for the rounding artifacts) and bit-identical to the full re-score.  Pre-fix this `it` hit NaN at the
    // tiny lengths; post-fix it is finite and matches makeTKFLogLikelihoodComponents.logSub.
    it('codon GY94 at tiny branch lengths: PeeledLogSub stays finite (no log-of-negative NaN)', () => {
        // non-uniform codon freqs (deterministic)
        const freqs: number[] = [];
        for (let i = 0; i < N_SENSE_CODONS; i++) freqs.push(1 + ((i * 37) % 13));
        const z = freqs.reduce((a, b) => a + b, 0);
        for (let i = 0; i < N_SENSE_CODONS; i++) freqs[i] /= z;
        const codonParams: TKF92Params = { sub: buildGY94RateMatrix(0.3, 2.5, freqs, true), indel: INDEL };
        // Reuse the 8-leaf tree scaffold (topology/lengths/names are alphabet-independent), but SIMULATE
        // a real codon history on it so some branches carry both-endpoints-present ("dynamic") columns.
        const dummyMsa = new Map(LEAVES.map((nm) => [nm, 'a'] as [string, string]));
        const parsed = parseTreeAndMSA(NEWICK, dummyMsa, DNA_ALPH).history;
        const treeNodes = Array.from(GetTreeNodes(parsed.tree));
        const simRoot = parsed.nodeName.nameToNode.get('R')!;
        const h0 = SimulateHistory(mersenneTwisterRNG(20260123), parsed.tree, parsed.branchLength, simRoot, parsed.nodeName, codonParams, 40);
        const rootNode = treeNodes[treeNodes.length - 1];
        const msa = BuildMSA(h0);
        // Pick a branch with at least one both-endpoints-present column (so logExpArr feeds a used column).
        let u = -1, v = -1;
        for (const bk of h0.tree) {
            const [a, b] = parseBranch(bk);
            const both = msa.reduce((s, col) => { const cn = ColumnNodes(col); return s + (cn.has(a) && cn.has(b) ? 1 : 0); }, 0);
            if (both > 0) { u = a; v = b; break; }
        }
        expect(u).toBeGreaterThanOrEqual(0);
        const peel = makePeeledLogSub(h0, codonParams.sub, u, v, rootNode);
        expect(peel.dynamicColumns).toBeGreaterThan(0); // the tiny-length combine must actually matter
        const components = makeTKFLogLikelihoodComponents(codonParams);
        const uvKey = makeBranchKey(u, v);
        // TINY lengths are where exp(Q·t) rounds negative — the regression lives here — plus a normal length.
        for (const len of [1e-5, 1e-4, 1e-3, 0.01, h0.branchLength.get(uvKey)!]) {
            const bl: BranchLengthMap = new Map(h0.branchLength);
            bl.set(uvKey, len);
            const full = components({ ...h0, branchLength: bl }).logSub;
            const peeled = peel.evaluate(len);
            expect(Number.isNaN(peeled)).toBe(false);
            expect(Number.isFinite(peeled)).toBe(true);
            expect(Number.isFinite(full)).toBe(true);
            expect(Math.abs(full - peeled)).toBeLessThan(1e-9);
        }
    });
});
