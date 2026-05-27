/**
 * Brute-force triad-path enumeration vs logSampledMidpointAlignProb.
 *
 * Suspect: TriadGapBlockProb / sumGapBlockProbs may have an indexing or
 * anchor-set bug that gives Q_fwd a systematic under-estimate on bimodal
 * direct-repeat alignments.  See multi-seed report bimodal 0101v01v01:
 * 4× over-visit on state 1, asymmetric flux ~30% into bottleneck states.
 *
 * Strategy: build a small 3-leaf history with specific (l, m, n) sequence
 * lengths and an explicit pairwise alignment.  Enumerate ALL triad paths
 * consistent with that alignment (limit by max path length).  Compute by
 * hand:
 *   N = sum of triad-path probabilities matching the full (l, m, n) MSA
 *   D = sum of triad-path probabilities matching just the (l, n) projection
 *   expected = log(N) - log(D)
 * and compare against logSampledMidpointAlignProb's return value.
 */
import {
    TKF92JointPairHMM, TKF92CondPairHMM, TriadHMM, TriadStateIndex,
    TriadStateToYZ, SmideStateIndex, CondPairStateIndex,
    TKF92Params, MidAlphabetSymIndex,
} from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { History } from '../history';
import { makeBranchKey } from '../tree';
import { logSampledMidpointAlignProb } from '../mcmc';

function makeParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) if (i !== j) Q.setRate(i, j, 1 / k);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

// Triad emissions per state: how many (l, m, n) residues each state emits.
function triadEmits(s: TriadStateIndex): [number, number, number] {  // (Δl, Δm, Δn)
    switch (s) {
        case TriadStateIndex.SS:
        case TriadStateIndex.EE:
            return [0, 0, 0];
        case TriadStateIndex.MM: return [1, 1, 1];
        case TriadStateIndex.MD: return [1, 1, 0];
        case TriadStateIndex.IM: return [0, 1, 1];
        case TriadStateIndex.ID: return [0, 1, 0];
        case TriadStateIndex.Ds:
        case TriadStateIndex.Dj:
        case TriadStateIndex.Dm:
        case TriadStateIndex.Di:
        case TriadStateIndex.Dd:
            return [1, 0, 0];
        case TriadStateIndex.sJ:
        case TriadStateIndex.mI:
        case TriadStateIndex.iI:
            return [0, 0, 1];
        default:
            throw new Error(`Unknown triad state ${s}`);
    }
}

/**
 * Enumerate all triad paths starting at SS, ending at EE, with exactly
 * (Lₗ, Lₘ, Lₙ) emissions matching the given sequence lengths.  Returns
 * each path's log probability under the supplied triad HMM transition
 * matrix.
 *
 * For DOWNSTREAM filtering by (l-m, m-n) pair alignment, we also walk the
 * path and record the per-m-position anchor type, then compare with the
 * target alignment.
 */
type TriadPath = TriadStateIndex[];

function enumeratePaths(
    triadT: number[][], Ll: number, Lm: number, Ln: number,
): { path: TriadPath; logp: number }[] {
    const out: { path: TriadPath; logp: number }[] = [];
    const stack: { path: TriadPath; cursor: [number, number, number]; logp: number }[] = [
        { path: [TriadStateIndex.SS], cursor: [0, 0, 0], logp: 0 },
    ];
    while (stack.length > 0) {
        const cur = stack.pop()!;
        const last = cur.path[cur.path.length - 1];
        if (last === TriadStateIndex.EE) {
            const [l, m, n] = cur.cursor;
            if (l === Ll && m === Lm && n === Ln) out.push({ path: cur.path, logp: cur.logp });
            continue;
        }
        for (let next = 0; next < TriadHMM.NUM_STATES; next++) {
            const t = triadT[last][next];
            if (t <= 0) continue;
            const [dl, dm, dn] = triadEmits(next as TriadStateIndex);
            const nl = cur.cursor[0] + dl;
            const nm = cur.cursor[1] + dm;
            const nn = cur.cursor[2] + dn;
            if (nl > Ll || nm > Lm || nn > Ln) continue;
            // For EE: only allow if at full lengths.
            if (next === TriadStateIndex.EE && (nl !== Ll || nm !== Lm || nn !== Ln)) continue;
            stack.push({
                path: [...cur.path, next as TriadStateIndex],
                cursor: [nl, nm, nn],
                logp: cur.logp + Math.log(t),
            });
        }
    }
    return out;
}

/**
 * Filter enumerated paths to only those that produce a specific pairwise
 * alignment between l↔m and m↔n.
 *
 * Each path walks the m-residue positions.  At m-position k, the next
 * "anchor" triad state (Y=M/I, Z=M/D) determines which l-position (if any)
 * aligns to m=k and which n-position (if any) aligns to m=k.  Between
 * consecutive m-anchors, Y=D states emit l-only and Z=insert states emit n-only.
 *
 * pair_lm: array of (l_pos, m_pos) tuples
 * pair_mn: array of (m_pos, n_pos) tuples
 */
function pathMatchesAlignment(
    path: TriadPath, pair_lm: [number, number][], pair_mn: [number, number][]
): boolean {
    const lmMap = new Map<number, number>();  // m_pos -> l_pos
    const mnMap = new Map<number, number>();  // m_pos -> n_pos
    for (const [l, m] of pair_lm) lmMap.set(m, l);
    for (const [m, n] of pair_mn) mnMap.set(m, n);
    let l_cursor = 0, m_cursor = 0, n_cursor = 0;
    for (const s of path) {
        if (s === TriadStateIndex.SS || s === TriadStateIndex.EE) continue;
        const [dl, dm, dn] = triadEmits(s);
        if (dm > 0) {
            // m-residue position is m_cursor (0-indexed)
            const expectL = lmMap.get(m_cursor);  // l-position matched to this m, or undefined = insert
            const expectN = mnMap.get(m_cursor);  // n-position matched to this m, or undefined = delete
            if (dl > 0) {
                // Y emits l at this position l_cursor.
                if (expectL !== l_cursor) return false;
            } else {
                // Y doesn't emit l; this m should NOT match any l.
                if (expectL !== undefined) return false;
            }
            if (dn > 0) {
                if (expectN !== n_cursor) return false;
            } else {
                if (expectN !== undefined) return false;
            }
        } else {
            // Y-emits-only-l or Z-emits-only-n state.
            // Y=D (l-only): l_cursor must NOT be in lmMap values.  In other
            // words, this l-position must be an l-gap in the l-m alignment.
            if (dl > 0) {
                // This l-residue is at position l_cursor; it must be UNALIGNED in lm.
                for (const [l, _] of pair_lm) if (l === l_cursor) return false;
            }
            if (dn > 0) {
                // n-residue at n_cursor must be unaligned in mn.
                for (const [_, n] of pair_mn) if (n === n_cursor) return false;
            }
        }
        l_cursor += dl;
        m_cursor += dm;
        n_cursor += dn;
    }
    return true;
}

/**
 * Filter enumerated paths to only those producing a specific l-n alignment.
 * The m component is unobserved (marginalized).
 */
function pathMatchesLNAlignment(
    path: TriadPath, pair_ln: [number, number][], Ll: number, Ln: number
): boolean {
    // Reconstruct the path's induced l-n alignment by walking.  l-residue is
    // emitted at l_cursor by states with dl=1; n-residue at n_cursor by
    // states with dn=1.  An l-n pair (l, n) is formed when an MM emits both
    // l and n in the same step (l_cursor and n_cursor align via MM through m).
    //
    // Actually that's not quite right.  In the triad, an l-residue and an n-
    // residue are aligned via the (l-n) pairwise iff they pass through the
    // SAME m-residue via MM at m's position.
    const lnMap = new Map<number, number>();
    for (const [l, n] of pair_ln) lnMap.set(l, n);
    let l_cursor = 0, m_cursor = 0, n_cursor = 0;
    const inducedLNMatches: [number, number][] = [];
    for (const s of path) {
        if (s === TriadStateIndex.SS || s === TriadStateIndex.EE) continue;
        if (s === TriadStateIndex.MM) {
            // MM at m=m_cursor pairs l_cursor with n_cursor in the l-n alignment.
            inducedLNMatches.push([l_cursor, n_cursor]);
        }
        // l-only emits (Y=D variants): l_cursor is l-unaligned (no l-n match for this l).
        // n-only emits: n_cursor is n-unaligned.
        // For path to match target l-n: induced LN matches must equal target lnMap.
        const [dl, dm, dn] = triadEmits(s);
        l_cursor += dl;
        m_cursor += dm;
        n_cursor += dn;
    }
    if (inducedLNMatches.length !== pair_ln.length) return false;
    for (let i = 0; i < pair_ln.length; i++) {
        if (inducedLNMatches[i][0] !== pair_ln[i][0] || inducedLNMatches[i][1] !== pair_ln[i][1]) return false;
    }
    return true;
}

function logSumExp(xs: number[]): number {
    if (xs.length === 0) return -Infinity;
    const m = Math.max(...xs);
    if (m === -Infinity) return -Infinity;
    return m + Math.log(xs.reduce((s, x) => s + Math.exp(x - m), 0));
}

describe('Brute-force vs logSampledMidpointAlignProb (suspect: TriadGapBlockProb on bimodal)', () => {
    const params = makeParams(0.08, 0.11, 0.37, ['0', '1']);

    function buildTriadMatrix(t_lm: number, t_mn: number): number[][] {
        const joint = new TKF92JointPairHMM(params, t_lm);
        const cond = new TKF92CondPairHMM(params, t_mn);
        const triad = new TriadHMM(joint, cond);
        return triad.getTransitionMatrix();
    }

    /**
     * Build a 3-leaf history with parent-of-leaves m, then l and n as leaves
     * connected to m by branches.  This isn't a real phylogeny since l and n
     * are NOT siblings of m's parent — but for testing logSampledMidpointAlignProb
     * we only need m to be the midpoint of branch (l, n) so SplitBranch
     * topology applies.  Use 2-leaf tree (l, n) with intermediate m.
     */
    function buildHistory(
        Ll: number, Lm: number, Ln: number, t_lm: number, t_mn: number,
        pair_lm_pairs: [number, number][], pair_mn_pairs: [number, number][],
    ): { h: History; l: number; m: number; n: number } {
        // Tree (l, n) with midpoint m: branches l-m and m-n.
        // Use node indices: l=0, m=1, n=2.
        const tree = new Set<string>([makeBranchKey(0, 1), makeBranchKey(1, 2)]);
        const branchLength = new Map<string, number>([
            [makeBranchKey(0, 1), t_lm], [makeBranchKey(1, 2), t_mn],
        ]);
        const seqLen = new Map<number, number>([[0, Ll], [1, Lm], [2, Ln]]);
        const pair_lm = new PairwiseAlignment(pair_lm_pairs, Ll, Lm);
        const pair_mn = new PairwiseAlignment(pair_mn_pairs, Lm, Ln);
        // Use the PairwiseAlignmentMap structure used by History.
        const PairwiseAlignmentMap = require('../pairalign').PairwiseAlignmentMap;
        const pairwise = new PairwiseAlignmentMap();
        pairwise.set(0, 1, pair_lm);
        pairwise.set(1, 2, pair_mn);
        const nodeNameMap = { nodeToName: new Map([[0, 'l'], [1, 'm'], [2, 'n']]), nameToNode: new Map([['l', 0], ['m', 1], ['n', 2]]) };
        const seqs = new Map<number, string>([[0, '0'.repeat(Ll)], [1, '0'.repeat(Lm)], [2, '0'.repeat(Ln)]]);
        const h: History = {
            tree, branchLength, seqLen, pairwise,
            nodeName: nodeNameMap, seqs,
            alphabet: ['0', '1'],
        } as any;
        return { h, l: 0, m: 1, n: 2 };
    }

    // Compute D = sum over triad paths producing the given (Ll, Ln) l-n
    // alignment, with ANY m-length (m unobserved).  Enumerates over Lm =
    // 0..LM_MAX.
    function computeLogDenominator(
        triadT: number[][], Ll: number, Ln: number, pair_ln: [number, number][], LM_MAX: number,
    ): number {
        const all: number[] = [];
        for (let Lm = 0; Lm <= LM_MAX; Lm++) {
            const paths = enumeratePaths(triadT, Ll, Lm, Ln);
            const matching = paths.filter(p => pathMatchesLNAlignment(p.path, pair_ln, Ll, Ln));
            for (const p of matching) all.push(p.logp);
        }
        return logSumExp(all);
    }

    it('simple 1-1-1 with full match alignment: brute-force matches kernel', () => {
        const Ll = 1, Lm = 1, Ln = 1;
        const t_lm = 0.25, t_mn = 0.12;
        const triadT = buildTriadMatrix(t_lm, t_mn);

        // Target alignment: l[0] ↔ m[0] ↔ n[0] (all matched).
        const pair_lm: [number, number][] = [[0, 0]];
        const pair_mn: [number, number][] = [[0, 0]];
        const pair_ln: [number, number][] = [[0, 0]];

        // Numerator: enumerate at fixed Lm, filter by full alignment.
        const matching = enumeratePaths(triadT, Ll, Lm, Ln)
            .filter(p => pathMatchesAlignment(p.path, pair_lm, pair_mn));
        const logN = logSumExp(matching.map(p => p.logp));
        // Denominator: marginalize over Lm.
        const logD = computeLogDenominator(triadT, Ll, Ln, pair_ln, 10);
        const expected = logN - logD;
        console.log(`  numerator-matching: ${matching.length}, logN=${logN.toFixed(6)}, logD=${logD.toFixed(6)}, expected=${expected.toFixed(6)}`);

        const { h, l, m, n } = buildHistory(Ll, Lm, Ln, t_lm, t_mn, pair_lm, pair_mn);
        const kernel = logSampledMidpointAlignProb(l, m, n, h, params);
        console.log(`  kernel returned: ${kernel.toFixed(6)}`);

        expect(kernel).toBeCloseTo(expected, 8);
    });

    it('bimodal direct-repeat 2-1-1 (l=AB, m=0, n=0): exposes multiplicity', () => {
        const Ll = 2, Lm = 1, Ln = 1;
        const t_lm = 0.25, t_mn = 0.12;
        const triadT = buildTriadMatrix(t_lm, t_mn);

        // Target alignment: l[0]↔m[0], m[0]↔n[0].  l[1] is an unaligned l-only emission.
        const pair_lm: [number, number][] = [[0, 0]];
        const pair_mn: [number, number][] = [[0, 0]];
        const pair_ln: [number, number][] = [[0, 0]];

        const matching = enumeratePaths(triadT, Ll, Lm, Ln)
            .filter(p => pathMatchesAlignment(p.path, pair_lm, pair_mn));
        const logN = logSumExp(matching.map(p => p.logp));
        const logD = computeLogDenominator(triadT, Ll, Ln, pair_ln, 10);
        const expected = logN - logD;
        console.log(`  numerator-matching: ${matching.length}, logN=${logN.toFixed(6)}, logD=${logD.toFixed(6)}, expected=${expected.toFixed(6)}`);

        const { h, l, m, n } = buildHistory(Ll, Lm, Ln, t_lm, t_mn, pair_lm, pair_mn);
        const kernel = logSampledMidpointAlignProb(l, m, n, h, params);
        console.log(`  kernel returned: ${kernel.toFixed(6)}`);

        expect(kernel).toBeCloseTo(expected, 8);
    });

    it('two-anchor 2-2-2 case for richer multiplicity (l=AB, m=CD, n=EF): all match', () => {
        const Ll = 2, Lm = 2, Ln = 2;
        const t_lm = 0.25, t_mn = 0.12;
        const triadT = buildTriadMatrix(t_lm, t_mn);

        // Full match alignment: l[0]↔m[0]↔n[0], l[1]↔m[1]↔n[1].
        const pair_lm: [number, number][] = [[0, 0], [1, 1]];
        const pair_mn: [number, number][] = [[0, 0], [1, 1]];
        const pair_ln: [number, number][] = [[0, 0], [1, 1]];

        const matching = enumeratePaths(triadT, Ll, Lm, Ln)
            .filter(p => pathMatchesAlignment(p.path, pair_lm, pair_mn));
        const logN = logSumExp(matching.map(p => p.logp));
        const logD = computeLogDenominator(triadT, Ll, Ln, pair_ln, 10);
        const expected = logN - logD;
        console.log(`  numerator-matching: ${matching.length}, logN=${logN.toFixed(6)}, logD=${logD.toFixed(6)}, expected=${expected.toFixed(6)}`);

        const { h, l, m, n } = buildHistory(Ll, Lm, Ln, t_lm, t_mn, pair_lm, pair_mn);
        const kernel = logSampledMidpointAlignProb(l, m, n, h, params);
        console.log(`  kernel returned: ${kernel.toFixed(6)}`);

        expect(kernel).toBeCloseTo(expected, 8);
    });
});
