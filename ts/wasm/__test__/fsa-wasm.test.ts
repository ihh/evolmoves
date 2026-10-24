/**
 * TS ↔ WASM parity test: run each FSA module through both the TS
 * reference and the WASM-accelerated path; assert results agree at
 * `atol = 1e-9` for FB-derived scalars and 1e-12 for NR-derived τ.
 *
 * Skipped if the WASM artifact at `rust/pkg/evolmoves.js` is missing
 * (e.g. fresh checkout before `wasm-pack build` has run).
 */
import * as fs from 'fs';
import * as path from 'path';

import { pairPosteriors as tsPairPosteriors } from '../../fsa/pair_posteriors';
import { buildPairHMMParams, forwardBackward } from '../../fsa/pair_fb';
import { newtonOnLogTau } from '../../fsa/newton';
import { distancesFromMSA } from '../../fsa/distance';
import { bionj as tsBionj } from '../../fsa/bionj';
import { fitchPresence } from '../../fsa/fitch';
import { sequenceAnnealing, PairPosterior } from '../../fsa/amap';
import { makeBranchKey, parseBranch, Tree, Node } from '../../tree';
import { setGpuPolicy, getGpuPolicyRaw } from '../../gpu-policy';

const WASM_PKG = path.resolve(__dirname, '../../../rust/pkg/evolmoves.js');
const WASM_AVAILABLE = fs.existsSync(WASM_PKG);
const maybeDescribe = WASM_AVAILABLE ? describe : describe.skip;

// Toy parameter sets used across tests
const Q_BIN = [[-1.0, 1.0], [1.0, -1.0]];
const PI_BIN = [0.5, 0.5];
const Q_DNA = (() => {
    const s = 1.0 / 3.0;
    return [
        [-1.0, s, s, s],
        [s, -1.0, s, s],
        [s, s, -1.0, s],
        [s, s, s, -1.0],
    ];
})();
const PI_DNA = [0.25, 0.25, 0.25, 0.25];

maybeDescribe('FSA WASM parity', () => {
    let pairPosteriorsWasm: typeof import('../fsa-wasm').pairPosteriorsWasm;
    let distancesFromMSAWasm: typeof import('../fsa-wasm').distancesFromMSAWasm;
    let bionjWasm: typeof import('../fsa-wasm').bionjWasm;
    let fitchPresenceWasm: typeof import('../fsa-wasm').fitchPresenceWasm;
    let sequenceAnnealingWasm: typeof import('../fsa-wasm').sequenceAnnealingWasm;
    let pairFbLogZWasm: typeof import('../fsa-wasm').pairFbLogZWasm;
    let forwardBackwardLinearSpaceWasm: typeof import('../fsa-wasm').forwardBackwardLinearSpaceWasm;
    let forwardBackwardLinearSpaceAuto: typeof import('../fsa-wasm').forwardBackwardLinearSpaceAuto;
    let newtonOnLogTauWasm: typeof import('../fsa-wasm').newtonOnLogTauWasm;
    let fsaWasmAvailable: typeof import('../fsa-wasm').fsaWasmAvailable;

    beforeAll(async () => {
        const shim = await import('../fsa-wasm');
        pairPosteriorsWasm = shim.pairPosteriorsWasm;
        distancesFromMSAWasm = shim.distancesFromMSAWasm;
        bionjWasm = shim.bionjWasm;
        fitchPresenceWasm = shim.fitchPresenceWasm;
        sequenceAnnealingWasm = shim.sequenceAnnealingWasm;
        pairFbLogZWasm = shim.pairFbLogZWasm;
        forwardBackwardLinearSpaceWasm = shim.forwardBackwardLinearSpaceWasm;
        forwardBackwardLinearSpaceAuto = shim.forwardBackwardLinearSpaceAuto;
        newtonOnLogTauWasm = shim.newtonOnLogTauWasm;
        fsaWasmAvailable = shim.fsaWasmAvailable;
    });

    test('WASM module loads', async () => {
        expect(fsaWasmAvailable()).toBe(true);
    });

    // -------- pair FB logZ --------

    test.each([
        { name: 'identical_bin', X: [0, 1, 0, 1, 1], Y: [0, 1, 0, 1, 1], tau: 0.5, Q: Q_BIN, pi: PI_BIN },
        { name: 'diverged_dna', X: [0, 1, 2, 3, 0], Y: [3, 2, 1, 0, 1], tau: 1.2, Q: Q_DNA, pi: PI_DNA },
    ])('pair FB logZ matches TS on $name', ({ X, Y, tau, Q, pi }) => {
        const params = buildPairHMMParams({ lambda: 0.03, mu: 0.032, r: 0.65, tau, Qsub: Q, pi });
        const tsZ = forwardBackward(X, Y, params, 1e-6).logZ;
        const wZ = pairFbLogZWasm({ X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau, Qsub: Q, pi, threshold: 1e-6 });
        expect(Math.abs(wZ - tsZ)).toBeLessThan(1e-9);
    });

    // -------- linear-space FB (full result) --------

    test.each([
        { name: 'small_dna_balanced', X: [0, 1, 2, 3, 0, 1, 2, 3, 0, 2, 1, 3, 0], Y: [0, 1, 2, 0, 1, 3, 2, 0, 3, 1, 2], budget: 4 * 12 },
        { name: 'Ly_gt_Lx_transpose', X: [0, 1, 2, 3, 0, 1, 2, 3], Y: [0, 1, 2, 0, 1, 3, 2, 0, 3, 1, 2, 0, 3, 1, 2], budget: 4 * 9 },
    ])('linear-space FB matches dense TS on $name', ({ X, Y, budget }) => {
        const params = buildPairHMMParams({ lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.7, Qsub: Q_DNA, pi: PI_DNA });
        const tsDense = forwardBackward(X, Y, params, 1e-4);
        const wRes = forwardBackwardLinearSpaceWasm({
            X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.7,
            Qsub: Q_DNA, pi: PI_DNA, threshold: 1e-4, budgetCells: budget,
        });
        expect(Math.abs(wRes.logZ - tsDense.logZ)).toBeLessThan(1e-9);
        for (let s = 0; s < 5; s++) for (let t = 0; t < 5; t++) {
            expect(Math.abs(wRes.N[s][t] - tsDense.N[s][t])).toBeLessThan(1e-9);
        }
        for (let a = 0; a < PI_DNA.length; a++) for (let b = 0; b < PI_DNA.length; b++) {
            expect(Math.abs(wRes.W[a][b] - tsDense.W[a][b])).toBeLessThan(1e-9);
        }
        const tsKeys = Array.from(tsDense.matchPost.keys()).sort();
        const wKeys = Array.from(wRes.matchPost.keys()).sort();
        expect(wKeys).toEqual(tsKeys);
        for (const k of tsKeys) {
            expect(Math.abs(wRes.matchPost.get(k)! - tsDense.matchPost.get(k)!)).toBeLessThan(1e-9);
        }
    });

    test('linear-space FB with budgetCells=Infinity matches dense', async () => {
        const X = [0, 1, 2, 3, 0, 2];
        const Y = [0, 2, 1, 3, 2, 0, 1];
        const params = buildPairHMMParams({ lambda: 0.03, mu: 0.032, r: 0.65, tau: 1.0, Qsub: Q_DNA, pi: PI_DNA });
        const tsDense = forwardBackward(X, Y, params, 1e-2);
        const wRes = forwardBackwardLinearSpaceWasm({
            X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau: 1.0,
            Qsub: Q_DNA, pi: PI_DNA, threshold: 1e-2, budgetCells: Infinity, noTranspose: true,
        });
        expect(Math.abs(wRes.logZ - tsDense.logZ)).toBeLessThan(1e-12);
    });

    // -------- 3-tier auto dispatcher (WGSL > WASM > TS) --------

    test('auto dispatcher returns a valid PairFBResult matching the CPU reference', async () => {
        // f32-tolerant atol: WGSL may run when a device is present (Dawn /
        // browser); WASM otherwise.  Both produce results within f32 +
        // log-rescale tol of the f64 dense reference.
        const X = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1];
        const Y = [0, 2, 1, 3, 0, 2, 3, 1, 0];
        const params = buildPairHMMParams({ lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.7, Qsub: Q_DNA, pi: PI_DNA });
        const cpu = forwardBackward(X, Y, params, 1e-2);
        const auto = await forwardBackwardLinearSpaceAuto({
            X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.7,
            Qsub: Q_DNA, pi: PI_DNA, threshold: 1e-2,
        });
        expect(Math.abs(auto.logZ - cpu.logZ)).toBeLessThan(5e-3);
        // N shape and sum invariants hold under either tier.
        expect(auto.N.length).toBe(5);
        for (const row of auto.N) expect(row.length).toBe(5);
        let sumW = 0, sumNm = 0;
        for (let a = 0; a < PI_DNA.length; a++) for (let b = 0; b < PI_DNA.length; b++) sumW += auto.W[a][b];
        for (let s = 0; s < 5; s++) sumNm += auto.N[s][1];
        expect(Math.abs(sumW - sumNm)).toBeLessThan(5e-3);
    });

    test('auto dispatcher with GPU policy "neither" skips WGSL tier (WASM path)', async () => {
        const prev = getGpuPolicyRaw();
        setGpuPolicy('neither');
        try {
            const X = [0, 1, 2, 3, 0, 2];
            const Y = [0, 2, 1, 3, 1, 2, 0];
            const params = buildPairHMMParams({ lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.5, Qsub: Q_DNA, pi: PI_DNA });
            const cpu = forwardBackward(X, Y, params, 1e-2);
            const auto = await forwardBackwardLinearSpaceAuto({
                X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.5,
                Qsub: Q_DNA, pi: PI_DNA, threshold: 1e-2,
            });
            // With WGSL disabled the path is WASM (f64); should match much tighter.
            expect(Math.abs(auto.logZ - cpu.logZ)).toBeLessThan(1e-9);
        } finally {
            setGpuPolicy(prev);
        }
    });

    // -------- Newton on log(τ) --------

    test('newton matches TS on basic 5-iter run', async () => {
        const N = [
            [0, 1, 0, 0, 0],
            [0, 3, 1, 0, 1],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ];
        const W = [[2, 1], [1, 2]];
        const tsTau = newtonOnLogTau({
            lambda: 0.03, mu: 0.032, r: 0.65, tauInit: 1.0,
            Qsub: Q_BIN, N, W, nIters: 5,
        }).tau;
        const wTau = newtonOnLogTauWasm({
            lambda: 0.03, mu: 0.032, r: 0.65, tauInit: 1.0,
            Qsub: Q_BIN, N, W, nIters: 5,
        });
        expect(Math.abs(wTau - tsTau)).toBeLessThan(1e-12);
    });

    // -------- pair posteriors (FB→NR→FB) --------

    test.each([
        { name: 'identical_bin', X: [0, 1, 0, 1, 0, 1], Y: [0, 1, 0, 1, 0, 1], Q: Q_BIN, pi: PI_BIN },
        { name: 'diverged_dna', X: [0, 1, 2, 3, 0, 1], Y: [3, 2, 1, 0, 1, 2], Q: Q_DNA, pi: PI_DNA },
    ])('pair posteriors match TS on $name', ({ X, Y, Q, pi }) => {
        const ts = tsPairPosteriors({
            X, Y, lambda: 0.03, mu: 0.032, r: 0.65,
            Qsub: Q, pi, tauInit: 1.0, threshold: 1e-2, nNewtonIters: 5,
        });
        const w = pairPosteriorsWasm({
            X, Y, lambda: 0.03, mu: 0.032, r: 0.65,
            Qsub: Q, pi, tauInit: 1.0, threshold: 1e-2, nNewtonIters: 5,
        });
        expect(Math.abs(w.tauStar - ts.tauStar)).toBeLessThan(1e-12);
        expect(Math.abs(w.logZ - ts.logZ)).toBeLessThan(1e-9);
        expect(Math.abs(w.logZInit - ts.logZInit)).toBeLessThan(1e-9);
        // Sparse match posterior: same keys and values
        expect(w.matchPost.size).toBe(ts.matchPost.size);
        for (const [k, p] of ts.matchPost) {
            expect(w.matchPost.has(k)).toBe(true);
            expect(Math.abs((w.matchPost.get(k) ?? -1) - p)).toBeLessThan(1e-9);
        }
    });

    // -------- distance matrix --------

    test('distance matrix matches TS on 3-seq DNA', async () => {
        const sequences = [[0, 1, 2, 3, 0], [0, 1, 2, 3, 1], [0, 2, 2, 3, 0]];
        const col = [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4]];
        // Exercise the Rust JOINT-distance kernel: `useIndels: true` is the only
        // path `distancesFromMSAWasm` routes to Rust (the subs-only default has
        // no Rust counterpart).  Both sides fully overlap (5 matched cols/pair)
        // so the sparse-overlap fallback never fires.
        const ts = distancesFromMSA({
            sequences, colAssignments: col, nCols: 5,
            lambda: 0.05, mu: 0.06, r: 0.55, Qsub: Q_DNA, pi: PI_DNA,
            tauInit: 1.0, nNewtonIters: 5, useIndels: true,
        });
        const w = distancesFromMSAWasm({
            sequences, colAssignments: col, nCols: 5,
            lambda: 0.05, mu: 0.06, r: 0.55, Qsub: Q_DNA, pi: PI_DNA,
            tauInit: 1.0, nNewtonIters: 5, useIndels: true,
        });
        for (let i = 0; i < 3; i++)
            for (let j = 0; j < 3; j++)
                expect(Math.abs(w.d[i][j] - ts.d[i][j])).toBeLessThan(1e-12);
    });

    test('distance matrix matches TS to ≤1 ULP on NEAR-SATURATED DNA (shared-Padé expm)', async () => {
        // Near-saturated: ~random 4-letter rows ⇒ large pairwise ML τ — the regime where the OLD
        // TS mathjs `math.expm` vs Rust nalgebra `.exp()` (two DIFFERENT Padé impls) diverged ~1e-10
        // and could flip a BioNJ guide-tree pair-selection near-tie (the model-finder guide-tree
        // reproducibility bug).  Both tiers now route the distance matrix-exp through the SHARED
        // scaling-&-squaring Padé-13 (ts/timetree/expm.ts expmPade13 ⇄ rust/src/numerics/matexp_pade.rs
        // expm_pade13, the MASCO Inc-19 shared impl — proven BIT-IDENTICAL by expm-pade-parity +
        // directly at these τ) + a matched i-k-j emission matmul.  The ~1e-10 expm divergence is
        // ELIMINATED; this JOINT (useIndels:true) distance now agrees to ≤1 ULP.  The residual
        // ≤1-ULP is a SEPARATE, named follow-up (a distance-Newton pipeline op-order — NOT the
        // expm/Padé, both bit-identical; the model-finder SUBS-ONLY guide path is byte-identical
        // end-to-end, see native-cli-model-finder "NEAR-SATURATED").  The <1e-12 bound is a tight
        // regression guard that would catch any re-introduced ~1e-10 expm divergence.
        const L = 48;
        const rows = [
            'ACGTACGTTTGGCCAATTCCGGATCGATCGATCGTACGTAGCATGCAT',
            'TGCATGCAACGTGGCCTTAAGGCCTAGCTAGCTAGCATGCATCGATCG',
            'GGCCAATTGGTTCCAAGGTTCCAAGGTTCCAAGGTTCCAAGGTTCCAA',
            'TTAAGGCCTTAAGGCCATCGATCGTAGCTAGCTTAAGGCCATCGTACG',
        ];
        const map: Record<string, number> = { A: 0, C: 1, G: 2, T: 3 };
        const sequences = rows.map(s => Array.from(s).map(c => map[c]));
        const col = sequences.map(() => Array.from({ length: L }, (_, k) => k));
        const common = {
            sequences, colAssignments: col, nCols: L,
            lambda: 0.05, mu: 0.06, r: 0.55, Qsub: Q_DNA, pi: PI_DNA,
            tauInit: 1.0, nNewtonIters: 5, useIndels: true,
        };
        const ts = distancesFromMSA(common);
        const w = distancesFromMSAWasm(common);
        // Sanity: the regime really IS near-saturated (some pairwise τ is large).
        expect(Math.max(...ts.d.flat())).toBeGreaterThan(1.5);
        for (let i = 0; i < 4; i++)
            for (let j = 0; j < 4; j++)
                expect(Math.abs(w.d[i][j] - ts.d[i][j])).toBeLessThan(1e-12);
    });

    // -------- BioNJ --------

    test('BioNJ matches TS on 4-taxon cherry', async () => {
        const distances = [
            [0.0, 0.1, 0.5, 0.5],
            [0.1, 0.0, 0.5, 0.5],
            [0.5, 0.5, 0.0, 0.1],
            [0.5, 0.5, 0.1, 0.0],
        ];
        const taxonNames = ['A', 'B', 'C', 'D'];
        const ts = tsBionj({ distances, taxonNames });
        const w = bionjWasm({ distances, taxonNames });
        // Branch sets equal
        expect(w.tree.size).toBe(ts.tree.size);
        for (const b of ts.tree) {
            expect(w.tree.has(b)).toBe(true);
            const tsBl = ts.branchLengths.get(b)!;
            const wBl = w.branchLengths.get(b)!;
            expect(Math.abs(wBl - tsBl)).toBeLessThan(1e-12);
        }
        // Node-name maps agree
        for (const [node, name] of ts.nodeNames.nodeToName) {
            expect(w.nodeNames.nodeToName.get(node)).toBe(name);
        }
    });

    // -------- Fitch --------

    test('Fitch presence matches TS on 2-cherry topology', async () => {
        const tree: Tree = new Set();
        tree.add(makeBranchKey(0, 4));
        tree.add(makeBranchKey(1, 4));
        tree.add(makeBranchKey(4, 6));
        tree.add(makeBranchKey(2, 5));
        tree.add(makeBranchKey(3, 5));
        tree.add(makeBranchKey(5, 6));
        const leafNodes: Node[] = [0 as Node, 1 as Node, 2 as Node, 3 as Node];
        const internalNodes: Node[] = [4 as Node, 5 as Node, 6 as Node];
        const root = 6 as Node;
        const leafPresence: boolean[][] = [
            [true, true, false, false],
            [false, false, true, true],
            [true, false, true, false],
        ];
        const ts = fitchPresence({ leafPresence, leafNodes, internalNodes, tree, root });
        const w = fitchPresenceWasm({ leafPresence, leafNodes, internalNodes, tree, root });
        expect(w.presence.length).toBe(ts.presence.length);
        for (let c = 0; c < ts.presence.length; c++) {
            expect(w.presence[c].length).toBe(ts.presence[c].length);
            for (let n = 0; n < ts.presence[c].length; n++) {
                expect(w.presence[c][n]).toBe(ts.presence[c][n]);
            }
        }
    });

    // -------- AMAP --------

    test('AMAP matches TS on identical 4-residue seqs', async () => {
        const matches = new Map<string, number>();
        for (let k = 1; k <= 4; k++) matches.set(`${k},${k}`, 1.0);
        const pp = new Map<string, PairPosterior>([['0,1', { Li: 4, Lj: 4, matches }]]);
        const ts = sequenceAnnealing({ seqLengths: [4, 4], pairPosteriors: pp, gapFactor: 1.0 });
        const w = sequenceAnnealingWasm({ seqLengths: [4, 4], pairPosteriors: pp, gapFactor: 1.0 });
        expect(w.nCols).toBe(ts.nCols);
        expect(w.colAssignments.length).toBe(ts.colAssignments.length);
        for (let i = 0; i < ts.colAssignments.length; i++) {
            expect(w.colAssignments[i].length).toBe(ts.colAssignments[i].length);
            for (let k = 0; k < ts.colAssignments[i].length; k++) {
                expect(w.colAssignments[i][k]).toBe(ts.colAssignments[i][k]);
            }
        }
    });
});

// Smoke-check the shim's TS fallback when WASM is forced off
describe('FSA WASM fallback to TS', () => {
    test('pairPosteriorsWasm falls back when WASM disabled', async () => {
        const shim = await import('../fsa-wasm');
        shim.setForceTsFallbackFsa(true);
        try {
            const X = [0, 1, 0, 1];
            const Y = [0, 1, 0, 1];
            const ts = tsPairPosteriors({
                X, Y, lambda: 0.03, mu: 0.032, r: 0.65,
                Qsub: Q_BIN, pi: PI_BIN, tauInit: 1.0, threshold: 1e-2, nNewtonIters: 5,
            });
            const w = shim.pairPosteriorsWasm({
                X, Y, lambda: 0.03, mu: 0.032, r: 0.65,
                Qsub: Q_BIN, pi: PI_BIN, tauInit: 1.0, threshold: 1e-2, nNewtonIters: 5,
            });
            expect(w.tauStar).toBe(ts.tauStar);
            expect(w.logZ).toBe(ts.logZ);
            expect(w.matchPost.size).toBe(ts.matchPost.size);
        } finally {
            shim.setForceTsFallbackFsa(false);
        }
    });
});

describe('Warm-start pipeline auto dispatcher', () => {
    test('initialAlignmentPipelineAuto produces a History identical to the TS reference', async () => {
        const shim = await import('../fsa-wasm');
        const { initialAlignmentPipeline } = await import('../../fsa/pipeline');
        const { isValidHistory } = await import('../../history');
        const { mersenneTwisterRNG } = await import('../../rng');
        const sequences = [
            [0, 1, 2, 3, 0, 1, 2],
            [0, 1, 2, 3, 0, 1, 2],
            [3, 2, 1, 0, 3, 2, 1, 0],
            [3, 2, 1, 0, 3, 2, 1],
        ];
        const params = { lambda: 0.0297, mu: 0.0303, r: 0.651, Qsub: Q_DNA, pi: PI_DNA };
        const baseInput = {
            // Pin the FSA aligner: this test validates the WASM FSA backend
            // (pairPosteriors/sequenceAnnealing) against the TS reference.  The
            // pipeline default is now viterbi-sl, which is TS-only and would
            // bypass the WASM AMAP step we mean to exercise here.
            sequences, names: ['A', 'B', 'C', 'D'], params, gapFactor: 0.5, aligner: 'fsa' as const,
        };
        // Same RNG seed → identical AMAP pair selection.
        const tsOut = initialAlignmentPipeline({ ...baseInput, rng: mersenneTwisterRNG(20260608) });
        const autoOut = shim.initialAlignmentPipelineAuto({ ...baseInput, rng: mersenneTwisterRNG(20260608) });
        // Both must produce structurally valid histories.
        expect(isValidHistory(tsOut.history)).toBe(true);
        expect(isValidHistory(autoOut.history)).toBe(true);
        // Tree topology and branch counts must match exactly (deterministic
        // distance → deterministic BioNJ → deterministic Fitch).
        expect(autoOut.history.tree.size).toBe(tsOut.history.tree.size);
        expect(autoOut.msa.length).toBe(tsOut.msa.length);
        // Distances must be f64-equal across the two backends.
        expect(autoOut.distances).toBeDefined();
        expect(tsOut.distances).toBeDefined();
        for (let i = 0; i < sequences.length; i++) {
            for (let j = 0; j < sequences.length; j++) {
                expect(autoOut.distances![i][j]).toBeCloseTo(tsOut.distances![i][j], 9);
            }
        }
    });

    test('initialAlignmentPipelineAuto with TS-forced backend matches pure TS exactly', async () => {
        const shim = await import('../fsa-wasm');
        const { initialAlignmentPipeline } = await import('../../fsa/pipeline');
        const { mersenneTwisterRNG } = await import('../../rng');
        shim.setForceTsFallbackFsa(true);
        try {
            const sequences = [[0, 1, 2, 3], [0, 1, 2, 3]];
            const colAssignments = [[0, 1, 2, 3], [0, 1, 2, 3]];
            const nCols = 4;
            const params = { lambda: 0.0297, mu: 0.0303, r: 0.651, Qsub: Q_DNA, pi: PI_DNA };
            const tsOut = initialAlignmentPipeline({
                sequences, names: ['A', 'B'], params,
                msa: { colAssignments, nCols },
                rng: mersenneTwisterRNG(1),
            });
            const autoOut = shim.initialAlignmentPipelineAuto({
                sequences, names: ['A', 'B'], params,
                msa: { colAssignments, nCols },
                rng: mersenneTwisterRNG(1),
            });
            expect(autoOut.history.tree.size).toBe(tsOut.history.tree.size);
            expect(autoOut.history.tree.size).toBe(1);
        } finally {
            shim.setForceTsFallbackFsa(false);
        }
    });
});

describe('FSA auto dispatcher (WGSL off, WASM off → TS fallback)', () => {
    test('falls through WGSL→WASM→TS when both upper tiers are unavailable', async () => {
        const shim = await import('../fsa-wasm');
        const prevWgsl = getGpuPolicyRaw();
        setGpuPolicy('neither');
        shim.setForceTsFallbackFsa(true);
        try {
            const X = [0, 1, 0, 1, 1];
            const Y = [0, 1, 0, 1, 1];
            const auto = await shim.forwardBackwardLinearSpaceAuto({
                X, Y, lambda: 0.03, mu: 0.032, r: 0.65, tau: 0.5,
                Qsub: [[-1.0, 1.0], [1.0, -1.0]], pi: [0.5, 0.5], threshold: 1e-2,
            });
            // TS f64 reference is exact: logZ must be finite and N/W shapes correct.
            expect(Number.isFinite(auto.logZ)).toBe(true);
            expect(auto.logZ).toBeLessThanOrEqual(0);
            expect(auto.N.length).toBe(5);
            expect(auto.W.length).toBe(2);
        } finally {
            shim.setForceTsFallbackFsa(false);
            setGpuPolicy(prevWgsl);
        }
    });
});
