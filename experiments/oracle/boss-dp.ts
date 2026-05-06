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
 * `matchSet` is a set of `"i,j"` strings.  The path must fire a
 * match-emit transition at each cell in `matchSet` (in lex order)
 * and must NOT fire match-emit at any other cell.
 *
 * **Block-pruned form.**  Sort `matchList` lex-ascending into K
 * matches.  The cursor's `(i, j)` is monotone non-decreasing, so any
 * path satisfying the constraint visits the matches in order, and
 * between consecutive matches the cursor lives entirely inside the
 * sub-rectangle bounded by the previous match's "after" position
 * and the next match's "at" position:
 *
 *      segment k:   [i_{k−1} + 1, i_k]  ×  [j_{k−1} + 1, j_k]
 *
 * with sentinels `(i_{−1}, j_{−1}) = (−1, −1)` and `(i_K, j_K) =
 * (lenA, lenB)`.  All cells outside the K+1 sub-rectangles are dead.
 * Within a segment, only non-match-emit / silent transitions fire;
 * match-emits happen *between* segments as a single transition step
 * applied at the boundary cell `(i_k, j_k)`.  The counter `k` is
 * implicit — it equals the segment index — so the DP table is
 * 3D `(state × i × j)` rather than 4D `(state × i × j × k)`.
 *
 * Naïve cell count is `O(S · lenA · lenB · K)`; the block-pruned
 * cell count is `O(S · Σₖ Δi_k · Δj_k)`, smaller by ≈ K when matches
 * are evenly distributed, much smaller when they cluster near the
 * cursor's path.  The same prune rule generalises to N-leaf phylo
 * trees (cursor in N-dim lattice; per-axis prune at each match) —
 * this is the gold-standard reference shape for testing only, not
 * meant to live in any MCMC kernel.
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
    // Reject crossing or non-monotone matchSets up front: any valid
    // pairwise alignment has strictly increasing (i, j).
    for (let k = 1; k < K; k++) {
        if (matchList[k][0] <= matchList[k - 1][0]
            || matchList[k][1] <= matchList[k - 1][1]) {
            return -Infinity;
        }
    }
    for (const [mi, mj] of matchList) {
        if (mi < 0 || mi >= lenA || mj < 0 || mj >= lenB) return -Infinity;
    }

    // F[i][j][state]: 3D, indexed in absolute (i, j) coordinates.
    // Cells outside any segment's sub-rectangle stay -Infinity by
    // construction (they're never written).
    const F: number[][][] = Array.from(
        { length: lenA + 1 }, () =>
        Array.from({ length: lenB + 1 }, () =>
            new Array(machine.numStates).fill(-Infinity)));
    F[0][0][machine.startState] = 0;

    for (let k = 0; k <= K; k++) {
        const lowI = k === 0 ? 0 : matchList[k - 1][0] + 1;
        const lowJ = k === 0 ? 0 : matchList[k - 1][1] + 1;
        const highI = k === K ? lenA : matchList[k][0];
        const highJ = k === K ? lenB : matchList[k][1];

        // Segment-k DP: lex-iterate over [lowI, highI] × [lowJ, highJ],
        // propagating non-match-emit and silent transitions only.
        for (let i = lowI; i <= highI; i++) {
            for (let j = lowJ; j <= highJ; j++) {
                for (let s = 0; s < machine.numStates; s++) {
                    const cur = F[i][j][s];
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
                        let newI = i, newJ = j;
                        if (aEmit !== '' && bEmit !== '') {
                            // Match-emits never fire within a segment;
                            // they happen at segment boundaries below.
                            continue;
                        } else if (aEmit !== '') {
                            if (i >= highI) continue;  // can't leave segment
                            if (aEmit !== seqA[i]) continue;
                            newI = i + 1;
                        } else if (bEmit !== '') {
                            if (j >= highJ) continue;
                            if (bEmit !== seqB[j]) continue;
                            newJ = j + 1;
                        }
                        // silent: stays at (i, j); always allowed.

                        const value = cur + t.logWeight;
                        F[newI][newJ][t.to] = logSumExp2(
                            F[newI][newJ][t.to], value,
                        );
                    }
                }
            }
        }

        // Boundary handoff: at the match cell (highI, highJ) =
        // matchList[k], fire each match-emit transition that emits
        // (seqA[mi], seqB[mj]) and advance to (mi+1, mj+1) — the
        // top-left cell of segment k+1.
        if (k < K) {
            const mi = matchList[k][0];
            const mj = matchList[k][1];
            const Fmatch = F[mi][mj];
            for (let s = 0; s < machine.numStates; s++) {
                const cur = Fmatch[s];
                if (cur === -Infinity) continue;
                for (const t of machine.transitions[s]) {
                    const out = t.out;
                    if (out === '') continue;
                    const ci = out.indexOf(':');
                    if (ci < 0) continue;
                    const aEmit = out.substring(0, ci);
                    const bEmit = out.substring(ci + 1);
                    if (aEmit === '' || bEmit === '') continue;
                    if (aEmit !== seqA[mi] || bEmit !== seqB[mj]) continue;
                    const value = cur + t.logWeight;
                    F[mi + 1][mj + 1][t.to] = logSumExp2(
                        F[mi + 1][mj + 1][t.to], value,
                    );
                }
            }
        }
    }

    return F[lenA][lenB][machine.stopState];
}
