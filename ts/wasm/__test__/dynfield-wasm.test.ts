/**
 * TS ↔ WASM parity for the dynfield moment-matching field-pruning kernel (LF-6).
 *
 * The production scorer `dynfieldTreeBlockLogLikMM` (`ts/cluster/dynfield-emission.ts`) is split into
 * `dynfieldTreePrecompute` (the shared host-side mathjs-`expm` precompute) + the pure `dynfieldMMKernel`
 * (the port unit).  This test feeds the SAME precompute to the TS reference (`dynfieldMMKernel`) and the
 * Rust/WASM kernel (`dynfieldMMKernelWasmOrNull`), so any disagreement is purely the DP arithmetic —
 * isolating the port from the (unported) `expm`.  f64 both sides; tolerance 1e-9 (the repo TS↔WASM
 * convention; `exp`/`ln` differ by ≤1 ULP between JS `Math` and Rust `std`).
 *
 * Also pins the kernel itself to the live reference `dynfieldTreeBlockLogLikMM` (bit-identical), so a
 * future drift in either the kernel or the reference is caught.
 *
 * Fixtures: random latent-field models + random cherry/tree shapes spanning block size m∈{2,3,4},
 * site-classes Kc∈{1,2,3}, field size L∈{2,3,4}, alphabet A∈{2..5}, leaf counts 2..5, and varying
 * eta/rhoChain.  Skips if the WASM artifact is absent (fresh checkout without `npm run build:wasm`).
 */
import { mersenneTwisterRNG } from '../../rng';
import { dynfieldTreeBlockLogLikMM, DynfieldTreeNode } from '../../cluster/dynfield-emission';
import { dynfieldMMKernel, dynfieldTreePrecompute } from '../../cluster/dynfield-kernel';
import { dynfieldMMKernelWasmOrNull, dynfieldWasmAvailable } from '../dynfield-wasm';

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
/** Random rooted tree of `nLeaves` leaves, m residues per leaf, alphabet A. */
function mkTree(nLeaves: number, m: number, A: number, rng: () => number): DynfieldTreeNode {
    const stack: DynfieldTreeNode[] = [];
    for (let i = 0; i < nLeaves; i++) stack.push({ residues: Array.from({ length: m }, () => Math.floor(rng() * A)) });
    while (stack.length > 1) {
        const a = stack.shift()!, b = stack.shift()!;
        stack.push({ children: [{ child: a, t: rng() * 0.8 + 0.05 }, { child: b, t: rng() * 0.8 + 0.05 }] });
        if (rng() < 0.3 && stack.length > 1) stack.push(stack.shift()!);  // vary shapes (caterpillar vs balanced)
    }
    return stack[0];
}

const maybe = dynfieldWasmAvailable() ? describe : describe.skip;

maybe('dynfield MM field-pruning: TS ≡ WASM (f64 parity)', () => {
    test('200 random fixtures (m=2,3,4; Kc/L/A/tree-shape varied): WASM == TS kernel, both == reference', () => {
        const rng = mersenneTwisterRNG(0xC0FFEE);
        let maxWasmDev = 0, maxRefDev = 0, nFinite = 0;
        for (let trial = 0; trial < 200; trial++) {
            const Kc = 1 + Math.floor(rng() * 3);
            const L = 2 + Math.floor(rng() * 3);
            const A = 2 + Math.floor(rng() * 4);
            const m = 2 + Math.floor(rng() * 3);
            const nLeaves = 2 + Math.floor(rng() * 4);
            const eta = rng() * 1.5 + 0.3, rhoChain = rng() * 1.5 + 0.1;
            const piField = mkPiField(Kc, L, A, rng);
            const S = mkS(A, rng);
            const rho = mkRho(L, rng);
            const classes = Array.from({ length: m }, () => Math.floor(rng() * Kc));
            const tree = mkTree(nLeaves, m, A, rng);

            const ref = dynfieldTreeBlockLogLikMM(tree, classes, rho, piField, S, eta, rhoChain);
            const inp = dynfieldTreePrecompute(tree, classes, rho, piField, S, eta, rhoChain);
            const tsKer = dynfieldMMKernel(inp);
            const wasm = dynfieldMMKernelWasmOrNull(inp);
            expect(wasm).not.toBeNull();
            expect(Number.isFinite(ref)).toBe(true);
            expect(Number.isFinite(tsKer)).toBe(true);
            expect(Number.isFinite(wasm as number)).toBe(true);
            nFinite++;
            maxRefDev = Math.max(maxRefDev, Math.abs(tsKer - ref));
            maxWasmDev = Math.max(maxWasmDev, Math.abs((wasm as number) - tsKer));
        }
        // Kernel is bit-identical to the live reference; WASM matches the kernel to f64 round-off.
        expect(maxRefDev).toBeLessThan(1e-9);
        expect(maxWasmDev).toBeLessThan(1e-9);
        expect(nFinite).toBe(200);
        // eslint-disable-next-line no-console
        console.log(`[dynfield WASM parity] maxRefDev=${maxRefDev.toExponential(3)} maxWasmDev=${maxWasmDev.toExponential(3)} over ${nFinite} fixtures`);
    });

    test('partial-presence (absent leaf columns ⇒ all-ones axis): TS kernel == WASM', () => {
        // The TREE scorer reference (`dynfieldTreeBlockLogLikMM`) assumes fully-present leaves; the
        // `-1` (absent ⇒ marginalised all-ones axis) path is the `dynfieldHistoryBlockLogLikMM`
        // Steiner-tree semantics that the kernel also implements.  So here we pin TS-kernel ↔ WASM
        // directly (both must agree and be finite), not against the tree reference.
        const rng = mersenneTwisterRNG(7);
        const Kc = 2, L = 3, A = 4, m = 3;
        const piField = mkPiField(Kc, L, A, rng), S = mkS(A, rng), rho = mkRho(L, rng);
        const classes = [0, 1, 0];
        // 3-leaf tree; one leaf has a column absent (residue -1).
        const leaf0: DynfieldTreeNode = { residues: [1, -1, 2] };  // column 1 absent
        const leaf1: DynfieldTreeNode = { residues: [0, 3, 1] };
        const leaf2: DynfieldTreeNode = { residues: [-1, 2, 0] };  // column 0 absent
        const tree: DynfieldTreeNode = {
            children: [
                { child: { children: [{ child: leaf0, t: 0.3 }, { child: leaf1, t: 0.4 }] }, t: 0.2 },
                { child: leaf2, t: 0.5 },
            ],
        };
        const inp = dynfieldTreePrecompute(tree, classes, rho, piField, S, 1, 0.6);
        const tsKer = dynfieldMMKernel(inp);
        const wasm = dynfieldMMKernelWasmOrNull(inp);
        expect(Number.isFinite(tsKer)).toBe(true);
        expect(Number.isFinite(wasm as number)).toBe(true);
        expect(Math.abs((wasm as number) - tsKer)).toBeLessThan(1e-9);
    });

    test('single-node (ZERO-edge) prune: a column present at exactly one node — WASM == TS (not NaN)', () => {
        // The `dynfieldHistoryBlockLogLikMM` Steiner prune of a column observed at ONE node only is a
        // single-node tree (nEdges=0): the kernel takes the `mmMassOne(leafClv)` branch.  beta/pf_row/
        // branch_p are then legitimately EMPTY.  Regression for the wasm_api shape guard that used to
        // reject `beta.len()==0` and return NaN (caught by the column-changing DB driver).
        const rng = mersenneTwisterRNG(424242);
        const Kc = 2, L = 2, A = 3, m = 1;
        const piField = mkPiField(Kc, L, A, rng), S = mkS(A, rng), rho = mkRho(L, rng);
        const classes = [1];
        const tree: DynfieldTreeNode = { residues: [0] };   // a lone observed leaf, no children
        const inp = dynfieldTreePrecompute(tree, classes, rho, piField, S, 1, 0.7);
        expect(inp.nEdges).toBe(0);
        expect(inp.beta.length).toBe(0);
        const tsKer = dynfieldMMKernel(inp);
        const wasm = dynfieldMMKernelWasmOrNull(inp);
        expect(Number.isFinite(tsKer)).toBe(true);
        expect(Number.isFinite(wasm as number)).toBe(true);   // was NaN before the guard fix
        expect(Math.abs((wasm as number) - tsKer)).toBeLessThan(1e-9);
    });
});
