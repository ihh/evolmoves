/**
 * LF-6 Job 1 — the PRODUCTION dynfield scorer routed through the kernel equals the pure-TS reference.
 *
 * `dynfieldHistoryBlockLogLikMMWired` (`ts/cluster/dynfield-kernel.ts`) builds the same Steiner-tree /
 * partial-presence prune as `dynfieldHistoryBlockLogLikMM` (`ts/cluster/dynfield-emission.ts`, the TS
 * REFERENCE) as a flat `DynfieldKernelInputs`, then runs it through the Rust/WASM f64 kernel (default)
 * with the pure-TS `dynfieldMMKernel` as the bit-faithful fallback.  This test pins the wired path to
 * the reference to ≤1e-9 over a spread of HISTORIES (varied m, site-classes, trees, partial-presence)
 * — the DB-critical faithfulness contract — AND confirms the WASM tier was actually exercised (not a
 * silent TS fallback).
 *
 * Histories are real `History` objects (`parseTreeAndMSA`) with gapped MSAs (so columns are absent at
 * some leaves ⇒ the partial-presence all-ones axes the adapter must reproduce), varied tree shapes,
 * and alphabet A=4.  Blocks span singleton / pair / triple with assorted site-class tuples.
 */
import { parseTreeAndMSA } from '../history';
import { buildClusterContext } from '../cluster/cluster-likelihood';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { mersenneTwisterRNG } from '../rng';
import { dynfieldHistoryBlockLogLikMM, dynfieldHistoryToKernelInputs } from '../cluster/dynfield-emission';
import {
    dynfieldHistoryBlockLogLikMMWired,
    setDynfieldForceTsFallback,
} from '../cluster/dynfield-kernel';
import { dynfieldMMKernelWasmOrNull, dynfieldWasmAvailable } from '../wasm/dynfield-wasm';

const ALPH4: Alphabet = ['0', '1', '2', '3'];
createDummyAlphabetMapping(ALPH4); // ensure the dummy mapping is registered

function mkPiField(Kc: number, L: number, A: number, rng: () => number): number[][][] {
    const pi: number[][][] = [];
    for (let c = 0; c < Kc; c++) {
        pi.push([]);
        for (let th = 0; th < L; th++) {
            const raw = Array.from({ length: A }, () => rng() + 0.05);
            const s = raw.reduce((a, b) => a + b, 0);
            pi[c].push(raw.map((v) => v / s));
        }
    }
    return pi;
}
function mkS(A: number, rng: () => number): number[][] {
    const S = Array.from({ length: A }, () => new Array<number>(A).fill(0));
    for (let i = 0; i < A; i++) for (let j = i + 1; j < A; j++) { const v = rng() * 2 + 0.1; S[i][j] = v; S[j][i] = v; }
    return S;
}
function mkRho(L: number, rng: () => number): number[] {
    const raw = Array.from({ length: L }, () => rng() + 0.05);
    const s = raw.reduce((a, b) => a + b, 0);
    return raw.map((v) => v / s);
}

/** Histories chosen to exercise: balanced/caterpillar shapes, internal nodes, and PARTIAL PRESENCE
 *  (gap `-` columns ⇒ some leaves absent ⇒ all-ones axes; MRCA sometimes deep, sometimes at a leaf). */
const FIXTURES: { newick: string; rows: Record<string, string> }[] = [
    // 3-leaf, fully present.
    { newick: '((B:0.22,C:0.30)I:0.18,A:0.25)R;', rows: { A: '013', B: '123', C: '203', I: '***', R: '***' } },
    // 4-leaf balanced, partial presence (gaps push some columns to subsets of leaves).
    { newick: '((A:0.2,B:0.3)X:0.15,(C:0.25,D:0.18)Y:0.22)R;', rows: { A: '01-2', B: '1-30', C: '2013', D: '-120', X: '****', Y: '****', R: '****' } },
    // 5-leaf caterpillar, partial presence.
    { newick: '((((A:0.2,B:0.25)P:0.1,C:0.3)Q:0.12,D:0.28)S:0.14,E:0.33)R;', rows: { A: '0-1-23', B: '12-3-0', C: '2-013-', D: '-1-203', E: '01-2-3', P: '******', Q: '******', S: '******', R: '******' } },
    // 6-leaf, heavier partial presence (a column present at only 2 leaves ⇒ shallow MRCA / leaf root).
    { newick: '(((A:0.2,B:0.2)U:0.1,(C:0.2,D:0.2)V:0.1)W:0.1,(E:0.2,F:0.2)Z:0.1)R;', rows: { A: '0--1-2', B: '-1-0-3', C: '--20-1', D: '0-1--2', E: '1--3-0', F: '-2-1-3', U: '******', V: '******', W: '******', Z: '******', R: '******' } },
];

const maybe = dynfieldWasmAvailable() ? describe : describe.skip;

maybe('dynfield production scorer via WASM ≡ pure-TS reference (LF-6 Job 1)', () => {
    test('wired-via-WASM == reference to ≤1e-9 over varied histories/blocks/classes/partial-presence', () => {
        // Make sure we are NOT in forced-TS mode (other tests may have set it).
        setDynfieldForceTsFallback(false);
        const rng = mersenneTwisterRNG(0xD7F1);
        let maxDev = 0, nChecked = 0, nWasmConfirmed = 0;

        for (const fx of FIXTURES) {
            const { history } = parseTreeAndMSA(fx.newick, new Map(Object.entries(fx.rows)) as never, ALPH4);
            const ctx = buildClusterContext(history);
            const cols = ctx.msa;
            const ncol = cols.length;

            // A few random model draws per history.
            for (let draw = 0; draw < 6; draw++) {
                const Kc = 1 + Math.floor(rng() * 3);
                const L = 2 + Math.floor(rng() * 3);
                const A = 4;
                const eta = rng() * 1.5 + 0.3, rhoChain = rng() * 1.5 + 0.1;
                const piField = mkPiField(Kc, L, A, rng);
                const S = mkS(A, rng);
                const rho = mkRho(L, rng);

                // Blocks: every singleton, plus a handful of pairs/triples of adjacent columns.
                const blocks: number[][] = [];
                for (let i = 0; i < ncol; i++) blocks.push([i]);
                for (let i = 0; i + 1 < ncol; i++) blocks.push([i, i + 1]);
                for (let i = 0; i + 2 < ncol; i++) blocks.push([i, i + 1, i + 2]);

                for (const idxs of blocks) {
                    const blockCols = idxs.map((i) => cols[i]);
                    const classes = idxs.map(() => Math.floor(rng() * Kc));

                    const ref = dynfieldHistoryBlockLogLikMM(history, ctx.root, blockCols, classes, rho, piField, S, eta, rhoChain);
                    const wired = dynfieldHistoryBlockLogLikMMWired(history, ctx.root, blockCols, classes, rho, piField, S, eta, rhoChain);

                    // Empty blocks (no observed residues) both return 0; skip the dev check but count.
                    expect(Number.isFinite(ref)).toBe(true);
                    expect(Number.isFinite(wired)).toBe(true);
                    maxDev = Math.max(maxDev, Math.abs(wired - ref));
                    nChecked++;

                    // Confirm the WASM tier really ran for this block (adapter built a non-null input
                    // and the WASM kernel returned a finite number == the wired result).
                    const inp = dynfieldHistoryToKernelInputs(history, ctx.root, blockCols, classes, rho, piField, S, eta, rhoChain);
                    if (inp !== null) {
                        const w = dynfieldMMKernelWasmOrNull(inp);
                        expect(w).not.toBeNull();
                        expect(Math.abs((w as number) - wired)).toBeLessThan(1e-12);
                        nWasmConfirmed++;
                    }
                }
            }
        }

        expect(maxDev).toBeLessThan(1e-9);
        expect(nChecked).toBeGreaterThan(200);
        expect(nWasmConfirmed).toBeGreaterThan(200);
        // eslint-disable-next-line no-console
        console.log(`[dynfield History WASM parity] maxDev=${maxDev.toExponential(3)} over ${nChecked} blocks (${nWasmConfirmed} WASM-confirmed)`);
    });

    test('forceTsFallback routes to the TS kernel and still equals the reference', () => {
        setDynfieldForceTsFallback(true);
        try {
            const rng = mersenneTwisterRNG(99);
            const fx = FIXTURES[1];
            const { history } = parseTreeAndMSA(fx.newick, new Map(Object.entries(fx.rows)) as never, ALPH4);
            const ctx = buildClusterContext(history);
            const Kc = 2, L = 3, A = 4;
            const piField = mkPiField(Kc, L, A, rng), S = mkS(A, rng), rho = mkRho(L, rng);
            const cols = [ctx.msa[0], ctx.msa[1]];
            const classes = [1, 0];
            const ref = dynfieldHistoryBlockLogLikMM(history, ctx.root, cols, classes, rho, piField, S, 1, 0.6);
            const wired = dynfieldHistoryBlockLogLikMMWired(history, ctx.root, cols, classes, rho, piField, S, 1, 0.6);
            expect(Math.abs(wired - ref)).toBeLessThan(1e-9);
        } finally {
            setDynfieldForceTsFallback(false);
        }
    });

    test('empty block (no observed residues) returns 0 on both paths', () => {
        setDynfieldForceTsFallback(false);
        const rng = mersenneTwisterRNG(3);
        const fx = FIXTURES[0];
        const { history } = parseTreeAndMSA(fx.newick, new Map(Object.entries(fx.rows)) as never, ALPH4);
        const ctx = buildClusterContext(history);
        // An all-gap column (present nowhere) — build one synthetically: a Map with no leaf entries.
        const emptyCol = new Map();
        const piField = mkPiField(1, 2, 4, rng), S = mkS(4, rng), rho = mkRho(2, rng);
        const ref = dynfieldHistoryBlockLogLikMM(history, ctx.root, [emptyCol as never], [0], rho, piField, S);
        const wired = dynfieldHistoryBlockLogLikMMWired(history, ctx.root, [emptyCol as never], [0], rho, piField, S);
        expect(ref).toBe(0);
        expect(wired).toBe(0);
    });
});
