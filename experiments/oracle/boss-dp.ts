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

// =====================================================================
// Multi-leaf constrained Forward DP
// =====================================================================

/**
 * Tree shape used to parse boss column-tokens for an N-leaf phylo
 * tree.  A `leaf` node carries a leaf index in [0, N); a `pair` node
 * has left and right subtrees (which can themselves be leaves or
 * pairs).
 *
 * Boss's leaf-tape encoding mirrors the tree shape: a top-level pair
 * is rendered `<left>:<right>`, and any nested pair is wrapped in
 * `{...}`.  Leaf children render as just their residue (or empty if
 * the leaf is absent from the column).  See `parseColumnToken` below.
 */
export type TreeShape =
    | { kind: 'leaf'; leaf: number }
    | { kind: 'pair'; left: TreeShape; right: TreeShape };

export function countLeaves(shape: TreeShape): number {
    if (shape.kind === 'leaf') return 1;
    return countLeaves(shape.left) + countLeaves(shape.right);
}

function findTopColon(s: string): number {
    let depth = 0;
    for (let i = 0; i < s.length; i++) {
        const c = s[i];
        if (c === '{') depth++;
        else if (c === '}') depth--;
        else if (c === ':' && depth === 0) return i;
    }
    return -1;
}

function parseChild(
    text: string, shape: TreeShape, out: Map<number, string>,
): void {
    if (shape.kind === 'leaf') {
        if (text !== '') out.set(shape.leaf, text);
        return;
    }
    if (text === '') return;  // whole pair is absent
    if (!text.startsWith('{') || !text.endsWith('}')) {
        throw new Error(`malformed pair text: ${JSON.stringify(text)}`);
    }
    const inner = text.substring(1, text.length - 1);
    parseTopPair(inner, shape, out);
}

function parseTopPair(
    token: string,
    shape: TreeShape & { kind: 'pair' },
    out: Map<number, string>,
): void {
    const colonIdx = findTopColon(token);
    if (colonIdx < 0) {
        throw new Error(`malformed pair token: ${JSON.stringify(token)}`);
    }
    parseChild(token.substring(0, colonIdx), shape.left, out);
    parseChild(token.substring(colonIdx + 1), shape.right, out);
}

/**
 * Parse a boss leaf-tape column-token into a map from leaf index to
 * residue character.  Leaves not in the map are absent from this
 * column.  The `shape` argument must mirror the tree the boss machine
 * was built from (otherwise the nested-pair decoding will go wrong).
 */
export function parseColumnToken(
    token: string, shape: TreeShape,
): Map<number, string> {
    const out = new Map<number, string>();
    if (shape.kind === 'leaf') {
        if (token !== '') out.set(shape.leaf, token);
        return out;
    }
    parseTopPair(token, shape, out);
    return out;
}

/**
 * One match in a multi-leaf partial-order alignment.  `leaves` is a
 * sorted (ascending) array of leaf indices co-aligned at this match;
 * `positions[i]` is the per-leaf position of `leaves[i]`'s residue.
 */
export interface MultiLeafMatch {
    leaves: number[];
    positions: number[];
}

/**
 * Project a column-token sequence to its multi-leaf partial-order
 * alignment.  Single-leaf columns (inserts) and silent (no-leaf)
 * columns are dropped; only multi-leaf-subset matches (|subset| ≥ 2)
 * are recorded, with their per-leaf cursor positions at the time the
 * match fired.
 */
export function tokensToMultiLeafPartialOrder(
    tokens: string[], shape: TreeShape,
): MultiLeafMatch[] {
    const N = countLeaves(shape);
    const cursor = new Array(N).fill(0);
    const matches: MultiLeafMatch[] = [];
    for (const tok of tokens) {
        const res = parseColumnToken(tok, shape);
        const subset = Array.from(res.keys()).sort((a, b) => a - b);
        if (subset.length >= 2) {
            matches.push({
                leaves: subset,
                positions: subset.map(d => cursor[d]),
            });
        }
        for (const d of subset) cursor[d] += 1;
    }
    return matches;
}

/** Canonical key for a multi-leaf partial-order alignment. */
export function multiLeafMatchKey(matches: MultiLeafMatch[]): string {
    return matches.map(m =>
        m.leaves.map((d, i) => `${d}@${m.positions[i]}`).join(','),
    ).join('|');
}

/**
 * Constrained Forward DP on a parsed boss machine for a multi-leaf
 * phylo tree.  Returns the log probability of `(seqs, alignment_AB...
 * has match-list == matches)` under the params already folded into
 * the machine.
 *
 * The N-axis cursor `(i_0, …, i_{N−1})` is monotone non-decreasing on
 * every axis; per-axis match-list is `dMatchList[d]`, sorted by
 * d-position.  At each cell, axis `d` is "stuck" iff the cursor is
 * exactly at the next d-match's d-position; the cursor can only
 * advance via firing that match (jointly with the other axes the
 * match involves).  An axis NOT in any partial-order match has no
 * stuck constraint.
 *
 * Transition rules:
 *   - Match-emit (column subset S, |S| ≥ 2): the cursor must be
 *     stuck on every axis in S, and the per-axis next-d-match for
 *     all d ∈ S must be the SAME match m, with `m.leaves == S`.
 *     Residues at every d ∈ S must equal `seq_d[i_d]`.
 *   - Single-leaf insert (subset {d}): allowed iff cursor not stuck
 *     on axis d.  Residue must equal `seq_d[i_d]`.
 *   - Silent (no out): always allowed.
 *
 * The implementation hard-codes N = 3 for our 3-leaf fixture; the
 * algorithm generalises trivially to N-dim by replacing the nested
 * `(iA, iB, iC)` loop with a recursive multi-axis sweep, but for
 * tests-only use we keep the explicit loop for readability.
 */
export function constrainedForwardMultiLeaf(
    machine: BossMachine,
    shape: TreeShape,
    sequences: string[],
    matches: MultiLeafMatch[],
): number {
    const N = sequences.length;
    if (N !== 3) {
        throw new Error(
            'constrainedForwardMultiLeaf currently supports N=3 only',
        );
    }
    const lengths = sequences.map(s => s.length);

    // Per-axis match list, sorted by position on that axis.
    const dMatchList: Array<Array<{ matchIdx: number; pos: number }>> =
        Array.from({ length: N }, () => []);
    for (let m = 0; m < matches.length; m++) {
        for (let i = 0; i < matches[m].leaves.length; i++) {
            const d = matches[m].leaves[i];
            const pos = matches[m].positions[i];
            dMatchList[d].push({ matchIdx: m, pos });
        }
    }
    for (let d = 0; d < N; d++) {
        dMatchList[d].sort((a, b) => a.pos - b.pos);
        for (let k = 1; k < dMatchList[d].length; k++) {
            if (dMatchList[d][k].pos <= dMatchList[d][k - 1].pos) {
                return -Infinity;  // crossing on axis d
            }
        }
        for (const e of dMatchList[d]) {
            if (e.pos < 0 || e.pos >= lengths[d]) return -Infinity;
        }
    }

    function stuckOnAxis(
        d: number, iD: number,
    ): { stuck: boolean; nextMatchIdx: number } {
        // k = number of d-matches strictly before i_d.
        let k = 0;
        for (const e of dMatchList[d]) {
            if (e.pos < iD) k++;
            else break;
        }
        if (k >= dMatchList[d].length) {
            return { stuck: false, nextMatchIdx: -1 };
        }
        const next = dMatchList[d][k];
        if (next.pos === iD) {
            return { stuck: true, nextMatchIdx: next.matchIdx };
        }
        return { stuck: false, nextMatchIdx: -1 };
    }

    const [lenA, lenB, lenC] = lengths;
    // F[iA][iB][iC][state]
    const F: number[][][][] = Array.from(
        { length: lenA + 1 }, () =>
        Array.from({ length: lenB + 1 }, () =>
        Array.from({ length: lenC + 1 }, () =>
            new Array(machine.numStates).fill(-Infinity))));
    F[0][0][0][machine.startState] = 0;

    for (let iA = 0; iA <= lenA; iA++) {
        for (let iB = 0; iB <= lenB; iB++) {
            for (let iC = 0; iC <= lenC; iC++) {
                const stuck = [
                    stuckOnAxis(0, iA),
                    stuckOnAxis(1, iB),
                    stuckOnAxis(2, iC),
                ];
                const cursor = [iA, iB, iC];
                for (let s = 0; s < machine.numStates; s++) {
                    const cur = F[iA][iB][iC][s];
                    if (cur === -Infinity) continue;
                    for (const t of machine.transitions[s]) {
                        const out = t.out;
                        let res: Map<number, string>;
                        if (!out) {
                            res = new Map();  // silent
                        } else {
                            try {
                                res = parseColumnToken(out, shape);
                            } catch {
                                continue;
                            }
                        }
                        // Check residues against sequences.
                        const subset = Array.from(res.keys())
                            .sort((a, b) => a - b);
                        let ok = true;
                        for (const d of subset) {
                            if (cursor[d] >= lengths[d]) { ok = false; break; }
                            if (res.get(d)! !== sequences[d][cursor[d]]) {
                                ok = false; break;
                            }
                        }
                        if (!ok) continue;

                        if (subset.length === 0) {
                            // Silent.
                            const value = cur + t.logWeight;
                            F[iA][iB][iC][t.to] = logSumExp2(
                                F[iA][iB][iC][t.to], value,
                            );
                            continue;
                        }
                        if (subset.length === 1) {
                            const d = subset[0];
                            if (stuck[d].stuck) continue;
                            const next = [...cursor];
                            next[d] += 1;
                            const value = cur + t.logWeight;
                            F[next[0]][next[1]][next[2]][t.to] = logSumExp2(
                                F[next[0]][next[1]][next[2]][t.to], value,
                            );
                            continue;
                        }
                        // Match-emit (|subset| ≥ 2).
                        let matchIdx = -1;
                        let allStuck = true;
                        for (const d of subset) {
                            if (!stuck[d].stuck) { allStuck = false; break; }
                            if (matchIdx < 0) {
                                matchIdx = stuck[d].nextMatchIdx;
                            } else if (stuck[d].nextMatchIdx !== matchIdx) {
                                allStuck = false; break;
                            }
                        }
                        if (!allStuck) continue;
                        const m = matches[matchIdx];
                        if (m.leaves.length !== subset.length) continue;
                        let subsetEqual = true;
                        for (let i = 0; i < subset.length; i++) {
                            if (m.leaves[i] !== subset[i]) {
                                subsetEqual = false; break;
                            }
                        }
                        if (!subsetEqual) continue;

                        const next = [...cursor];
                        for (const d of subset) next[d] += 1;
                        const value = cur + t.logWeight;
                        F[next[0]][next[1]][next[2]][t.to] = logSumExp2(
                            F[next[0]][next[1]][next[2]][t.to], value,
                        );
                    }
                }
            }
        }
    }

    return F[lenA][lenB][lenC][machine.stopState];
}
