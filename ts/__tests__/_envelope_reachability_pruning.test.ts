/**
 * INVESTIGATION TEST (underscore-prefixed; excluded from the default suite).
 *
 * Claim under test: pruning a banded SMIDE envelope to its BACKWARD-REACHABLE
 * cells (cells from which (Lx,Ly,E) is reachable within the envelope) is
 * VALUE-PRESERVING for the Forward likelihood — the dropped cells (the
 * D-extension trailing-delete staircase) contribute exactly 0 to the S→E path
 * sum, because no complete path passes through them.
 *
 * Empirically the staircase is ~69% of a banded envelope's visited cells and
 * ~1% of it is backward-reachable, so confirming value-preservation here is the
 * prerequisite for a ~3×-fewer-cells optimization across TS/WASM/GPU (it would
 * touch the spec-defined envelope, so this evidence precedes any proposal).
 *
 * This test does NOT change production code; it builds a pruned envelope as a
 * local wrapper and checks getLogForward() equality vs the full envelope.
 */
import { TKF92JointPairHMM, TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { PairwiseAlignment } from '../pairalign';
import { MakeEnvelope } from '../history';
import { AlignmentEnvelope } from '../envelope';
import { SmideForwardMatrix, SmideStateIndex } from '../smide';
import { LogProfile } from '../hmm';
import { seededRNG } from '../rng';

const M = SmideStateIndex.SmideStateM, I = SmideStateIndex.SmideStateI, D = SmideStateIndex.SmideStateD;

function makeParams(A: number): TKF92Params {
    const alphabet = Array.from({ length: A }, (_, i) => String.fromCharCode(65 + i));
    const mapping = createDummyAlphabetMapping(alphabet);
    const rate = new DenseRateMatrix(mapping);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) if (i !== j) rate.setRate(i, j, 1 / A);
    rate.setNegativeDiagonal();
    return { sub: rate, indel: { lambda: 0.05, mu: 0.07, r: 0.4 } };
}
function deltaPSWM(symbols: number[], A: number): LogProfile {
    return symbols.map((s) => { const r = new Array(A).fill(-Infinity); r[s] = 0; return r; });
}

/** Build the backward-reachable-pruned envelope: visits(i,j,s) = base.visits
 *  AND (Lx,Ly,E) reachable from (i,j,s) within `base`.  Plus report counts. */
function pruneToReachable(base: AlignmentEnvelope, Lx: number, Ly: number): {
    env: AlignmentEnvelope; visited: number; reachable: number;
} {
    // State→slot: SmideStateM=1→0, I=2→1, D=3→2 (the reach array has 3 slots/cell).
    const idx = (i: number, j: number, s: number) => ((i * (Ly + 1) + j) * 3) + (s - 1);
    const reach = new Uint8Array((Lx + 1) * (Ly + 1) * 3);
    const vis = (i: number, j: number, s: number) => base.visits(i, j, s);
    let visited = 0, reachable = 0;
    for (let i = Lx; i >= 0; i--) {
        for (let j = Ly; j >= 0; j--) {
            for (const s of [M, I, D]) {
                if (!vis(i, j, s)) continue;
                let r = (i === Lx && j === Ly);
                if (!r && i + 1 <= Lx && j + 1 <= Ly && vis(i + 1, j + 1, M) && reach[idx(i + 1, j + 1, M)]) r = true;
                if (!r && j + 1 <= Ly && vis(i, j + 1, I) && reach[idx(i, j + 1, I)]) r = true;
                if (!r && i + 1 <= Lx && vis(i + 1, j, D) && reach[idx(i + 1, j, D)]) r = true;
                reach[idx(i, j, s)] = r ? 1 : 0;
            }
        }
    }
    for (let i = 0; i <= Lx; i++) for (let j = 0; j <= Ly; j++) for (const s of [M, I, D]) {
        if (vis(i, j, s)) { visited++; if (reach[idx(i, j, s)]) reachable++; }
    }
    const env: AlignmentEnvelope = {
        visits: (i, j, s) => {
            if (i < 0 || i > Lx || j < 0 || j > Ly || s < 0) return false;
            // S(0,0) and E(Lx,Ly) handled by the forward as boundaries; gate M/I/D.
            if (s !== M && s !== I && s !== D) return base.visits(i, j, s);
            return base.visits(i, j, s) && reach[idx(i, j, s)] === 1;
        },
    };
    return { env, visited, reachable };
}

describe('_envelope reachability pruning is value-preserving', () => {
    const cases: Array<[number, number, number, number]> = [
        // [Lx, Ly, K, seed]
        [40, 38, 4, 11], [40, 38, 8, 13], [60, 55, 6, 17],
        [50, 50, 10, 19], [30, 44, 5, 23], [80, 72, 12, 29],
        [150, 150, 20, 31], [300, 300, 20, 37], // protein scale (bench sizes)
    ];
    test.each(cases)('Lx=%i Ly=%i K=%i: pruned Forward == full Forward', (Lx, Ly, K, seed) => {
        const A = 4;
        const hmm = new TKF92JointPairHMM(makeParams(A), 0.35);
        const rng = seededRNG(seed);
        const xs: number[] = [], ys: number[] = [];
        for (let i = 0; i < Lx; i++) xs.push(Math.floor(rng() * A));
        for (let j = 0; j < Ly; j++) ys.push(Math.floor(rng() * A));
        const x = deltaPSWM(xs, A), y = deltaPSWM(ys, A);
        // Near-diagonal guide with a couple of indels so the band is nontrivial.
        const pairs: [number, number][] = [];
        for (let k = 0; k < Math.min(Lx, Ly); k++) pairs.push([k, k]);
        const guide = new PairwiseAlignment(pairs, Lx, Ly);

        const full = MakeEnvelope(Lx, Ly, hmm, guide, K, null);
        const { env: pruned, visited, reachable } = pruneToReachable(full, Lx, Ly);

        const lzFull = new SmideForwardMatrix(hmm, x, y, full).getLogForward();
        const lzPruned = new SmideForwardMatrix(hmm, x, y, pruned).getLogForward();

        // Value-preserving: identical to floating tolerance.
        expect(Number.isFinite(lzFull)).toBe(true);
        expect(Math.abs(lzFull - lzPruned)).toBeLessThan(1e-9);
        // And it actually pruned a lot (sanity: the staircase is real).
        // (not an assertion on the ratio, just visibility)
        // eslint-disable-next-line no-console
        console.log(`Lx=${Lx} Ly=${Ly} K=${K}: visited=${visited} reachable=${reachable} (${(100 * reachable / visited).toFixed(0)}%) lzFull=${lzFull.toFixed(6)} lzPruned=${lzPruned.toFixed(6)}`);
    });
});
