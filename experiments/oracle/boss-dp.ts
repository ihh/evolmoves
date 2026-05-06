/**
 * Constrained Forward DP on a boss-emitted phylo HMM.
 *
 * Given:
 *   - a boss machine JSON (e.g. `tree_AB_binary_jc.json`),
 *   - numerical model parameters (insRate, delRate, r, t[A], t[B], …),
 *   - leaf sequences seq_A and seq_B,
 *   - a partial-order alignment specified as a set of (i, j) match
 *     coordinates,
 *
 * compute the Forward log-likelihood `log P(seq_A, seq_B,
 * alignment_AB has these match coordinates and no others |
 * tree, params)` by filling only DP cells whose cursor is consistent
 * with the partial-order constraint:
 *
 *   - "match-emit" transitions (column-token of the form `<a>:<b>`)
 *     are allowed only when the cursor `(i, j)` is in the match set,
 *     and advance to `(i+1, j+1)`.
 *   - "A-only" transitions (`<a>:`) are allowed only when `(i, j)` is
 *     NOT in the match set and `i < lenA`, advancing to `(i+1, j)`.
 *   - "B-only" transitions (`:<b>`) similarly require non-match and
 *     `j < lenB`, advancing to `(i, j+1)`.
 *   - silent transitions (no `out` field) are always allowed and
 *     leave `(i, j)` unchanged (they correspond to root-only
 *     deletions or epsilon "wait" transitions in the composed
 *     phylo machine).
 *
 * In all emitting cases the column-token's residue characters must
 * match the corresponding leaf-sequence characters at `(i, j)`.
 *
 * This is the proper algorithm for computing the constrained
 * marginal: as leaf sequences grow, the number of column-token
 * sequences consistent with a partial-order grows combinatorially,
 * but the (state × i × j) DP grid scales polynomially.  For the
 * small fixtures in the oracle harness this gives the same answer
 * as bucketing pre-baked `boss --loglike` values; for larger
 * problems it's the only tractable route.
 */
import {
    BossExpr, BossDefs, makeContext, evalBoss, BossEvalContext,
} from './boss-eval';

interface BossStateRaw {
    n: number;
    id?: unknown;
    trans?: Array<{
        to: number;
        weight?: BossExpr;
        in?: string;
        out?: string;
    }>;
}

interface BossMachineRaw {
    state: BossStateRaw[];
    defs?: BossDefs;
    cons?: Record<string, unknown>;
}

interface ParsedTransition {
    to: number;
    /** log of the (numerical) transition weight; epsilon transitions
     *  have weight 1 (log 0) by boss convention. */
    logWeight: number;
    /** Column-token output, or empty string for a silent transition. */
    out: string;
}

interface BossMachine {
    numStates: number;
    transitions: ParsedTransition[][];
    startState: number;
    stopState: number;
}

/**
 * Parse a boss machine JSON, evaluate every transition weight
 * numerically against the supplied params/defs, and identify the
 * start (state 0 by convention) and stop (state with id of the form
 * `["stop", …]`) states.
 */
export function parseBossMachine(
    json: BossMachineRaw, params: Record<string, number>,
): BossMachine {
    const defs = json.defs ?? {};
    const ctx = makeContext(params, defs);
    const numStates = json.state.length;
    const transitions: ParsedTransition[][] = new Array(numStates);
    let startState = 0;
    let stopState = -1;

    for (const s of json.state) {
        if (Array.isArray(s.id) && s.id.length > 0 && s.id[0] === 'stop') {
            stopState = s.n;
        }
        const ts: ParsedTransition[] = [];
        for (const t of (s.trans ?? [])) {
            const w = t.weight === undefined
                ? 1
                : evalBoss(t.weight, ctx);
            if (!(w > 0)) continue;  // skip zero-weight transitions
            ts.push({
                to: t.to,
                logWeight: Math.log(w),
                out: t.out ?? '',
            });
        }
        transitions[s.n] = ts;
    }

    if (stopState < 0) {
        throw new Error('parseBossMachine: no "stop" state found');
    }
    return { numStates, transitions, startState, stopState };
}

function logSumExp2(a: number, b: number): number {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}

/**
 * Run the constrained Forward DP on a parsed boss machine.  Returns
 * the log probability of `(seq_A, seq_B, alignment_AB has match-set
 * == matchSet)` under the supplied params (which were already folded
 * into the machine at parse time).
 *
 * `matchSet` is a set of `"i,j"` strings.  The path must take a
 * match-emit transition at each cell in `matchSet`, in lex order,
 * and must NOT take a match-emit at any other cell.  This is
 * enforced via a counter `k` ∈ [0, |matchSet|] tracking how many
 * matches have been consumed: the cursor `(i, j)` passes through
 * `matches[0]`, `matches[1]`, … `matches[K-1]` in order, with a
 * match-emit at each.  At every other cell only non-match-emit /
 * silent transitions are allowed.  Without the `k` counter the
 * naïve "match emit allowed only at match cells" rule under-
 * constrains: paths that bypass a match cell entirely satisfy the
 * local rule vacuously, but are not consistent with the partial-
 * order alignment.
 *
 * The DP iterates `(i, j)` in lexicographic order and within each
 * cell iterates `k` then states; silent transitions go from lower-
 * indexed to higher-indexed states for our composed phylo machines
 * (boss null-state-elimination produces a topologically-sorted
 * state graph), and emitting transitions advance `(i, j)` so they
 * always go to a strictly later lex-order cell.
 */
export function constrainedForward(
    machine: BossMachine,
    seqA: string, seqB: string,
    matchSet: Set<string>,
): number {
    const lenA = seqA.length;
    const lenB = seqB.length;
    const matchList: Array<[number, number]> = Array.from(matchSet)
        .map(s => {
            const [a, b] = s.split(',').map(Number);
            return [a, b] as [number, number];
        })
        .sort((u, v) => u[0] - v[0] || u[1] - v[1]);
    const K = matchList.length;

    // F[state][i][j][k]: log forward prob, k = matches consumed so far.
    const F: number[][][][] = Array.from(
        { length: machine.numStates }, () =>
        Array.from({ length: lenA + 1 }, () =>
        Array.from({ length: lenB + 1 }, () =>
            new Array(K + 1).fill(-Infinity))));
    F[machine.startState][0][0][0] = 0;

    for (let i = 0; i <= lenA; i++) {
        for (let j = 0; j <= lenB; j++) {
            for (let k = 0; k <= K; k++) {
                // (i, j, k) is at the "next required match" iff k < K
                // and matchList[k] is exactly (i, j).
                const atNextMatch = k < K
                    && matchList[k][0] === i
                    && matchList[k][1] === j;
                for (let s = 0; s < machine.numStates; s++) {
                    const cur = F[s][i][j][k];
                    if (cur === -Infinity) continue;
                    for (const t of machine.transitions[s]) {
                        const out = t.out;
                        let aEmit = '', bEmit = '';
                        if (out !== '') {
                            const ci = out.indexOf(':');
                            if (ci < 0) continue;
                            aEmit = out.substring(0, ci);
                            bEmit = out.substring(ci + 1);
                        }
                        let newI = i, newJ = j, newK = k;
                        if (aEmit !== '' && bEmit !== '') {
                            // Match-emit: required iff at next match.
                            if (!atNextMatch) continue;
                            if (i >= lenA || j >= lenB) continue;
                            if (aEmit !== seqA[i] || bEmit !== seqB[j]) continue;
                            newI = i + 1; newJ = j + 1; newK = k + 1;
                        } else if (aEmit !== '') {
                            if (atNextMatch) continue;
                            if (i >= lenA) continue;
                            if (aEmit !== seqA[i]) continue;
                            newI = i + 1;
                        } else if (bEmit !== '') {
                            if (atNextMatch) continue;
                            if (j >= lenB) continue;
                            if (bEmit !== seqB[j]) continue;
                            newJ = j + 1;
                        }
                        // silent: aEmit='' and bEmit=''.  Allowed at
                        // any cell.  k unchanged.

                        const value = cur + t.logWeight;
                        F[t.to][newI][newJ][newK] = logSumExp2(
                            F[t.to][newI][newJ][newK], value,
                        );
                    }
                }
            }
        }
    }

    return F[machine.stopState][lenA][lenB][K];
}
