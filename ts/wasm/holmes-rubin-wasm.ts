/**
 * WASM-accelerated Holmes-Rubin E-step, with a bit-faithful TS fallback.
 *
 * `holmesRubinEStepAuto(history, sub)` returns the same {@link HolmesRubinStats}
 * as the TS reference {@link holmesRubinEStep} (`ts/substmodels/holmes-rubin.ts`,
 * LaTeX `\secref{subparamgibbs}`) — posterior-expected substitution counts /
 * dwell times / root occupancy / substitution logL — but runs the eigendecomp +
 * partial-order inside-outside + eigenbasis accumulation in Rust (f64) when the
 * WASM artifact is present.  Detection is at import time; a missing artifact
 * (fresh checkout, `rust/pkg` gitignored) transparently falls back to TS.
 *
 * The marshalling MUST reproduce the TS setup exactly — same `chooseRoot`, same
 * `parentOf` DFS, same per-column present-node / leaf-residue lists — so the two
 * tiers walk an identical numerical path.  The E-step is sign/order-invariant in
 * the eigenbasis (see `rust/src/kernels/holmes_rubin.rs`), so nalgebra-vs-math.js eig
 * differences do not perturb the result.  f64 throughout: parity ~1e-9.
 */
import { getWasmModuleSync } from './wasm-loader';
import { History, BuildMSA, serializeHistoryData } from '../history';
import { ColumnNodes, ColumnResidues } from '../msa';
import { Node, Children, makeBranchKey, GetTreeNodes } from '../tree';
import { DenseRateMatrix, BlockyRateMatrix } from '../submat';
import { holmesRubinEStep, holmesRubinGtrMixtureEStep, HolmesRubinStats, chooseRoot } from '../substmodels/holmes-rubin';
import { recordTier } from '../tier-usage';

interface WasmModule {
    holmes_rubin_estep(
        q: Float64Array,
        pi: Float64Array,
        parent_of: Int32Array,
        branch_len: Float64Array,
        col_offsets: Uint32Array,
        col_nodes_flat: Uint32Array,
        col_res_offsets: Uint32Array,
        col_res_nodes_flat: Uint32Array,
        col_res_obs_flat: Int32Array,
        alphabet_size: number,
        n_nodes: number,
        n_columns: number,
    ): Float64Array;
}

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm() (throws if called pre-init — see wasm-loader). */
function tryLoadWasm(): WasmModule | null {
    const mod = getWasmModuleSync() as unknown as Partial<WasmModule> | null;
    return mod && typeof mod.holmes_rubin_estep === 'function' ? (mod as WasmModule) : null;
}

/** Test-only escape hatch: force the TS fallback even when WASM is available. */
let forceTsFallback = false;
export function setForceTsFallbackHR(v: boolean): void { forceTsFallback = v; }
export function holmesRubinWasmAvailable(): boolean {
    return !forceTsFallback && tryLoadWasm() !== null;
}

/**
 * Holmes-Rubin E-step, WASM-accelerated when available, else the TS reference.
 * Result is identical (to f64 round-off) to {@link holmesRubinEStep}.
 */
export function holmesRubinEStepAuto(history: History, sub: DenseRateMatrix): HolmesRubinStats {
    const mod = holmesRubinWasmAvailable() ? tryLoadWasm() : null;
    if (!mod) {
        recordTier('felsenstein', 'ts');
        return holmesRubinEStep(history, sub);
    }
    recordTier('felsenstein', 'wasm');

    const A = sub.getSize();
    const pi = sub.getEqmProbs();
    const Mq = sub.getMatrix();
    const q = new Float64Array(A * A);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = Mq.get([i, j]) as number;
    const piArr = Float64Array.from(pi);

    // node-id extent (arrays are indexed directly by node id; gaps stay -1)
    let maxNode = 0;
    for (const n of GetTreeNodes(history.tree)) if (n > maxNode) maxNode = n;
    const nNodes = maxNode + 1;

    // root + parentOf via the SAME DFS as holmesRubinEStep (orientation matters
    // for the numerical scaling path, hence for bit-parity).
    const root = chooseRoot(history);
    const parentOf = new Int32Array(nNodes).fill(-1);
    {
        const seen = new Set<Node>([root]); const stack = [root];
        while (stack.length) {
            const n = stack.pop()!;
            for (const c of Children(n, history.tree, root)) if (!seen.has(c)) { seen.add(c); parentOf[c] = n; stack.push(c); }
        }
    }
    const branchLen = new Float64Array(nNodes);
    for (let c = 0; c < nNodes; c++) {
        if (parentOf[c] < 0) continue;
        branchLen[c] = history.branchLength.get(makeBranchKey(parentOf[c], c))!;
    }

    // per-column present nodes + leaf residues (CSR), mirroring the TS loop
    const msa = BuildMSA(history);
    const colOffsets: number[] = [0];
    const colNodes: number[] = [];
    const resOffsets: number[] = [0];
    const resNodes: number[] = [];
    const resObs: number[] = [];
    for (const col of msa) {
        const present = ColumnNodes(col);
        for (const n of present) colNodes.push(n);
        colOffsets.push(colNodes.length);
        const residues = ColumnResidues(col, history.seqs);   // leaves only
        for (const [n, r] of residues) { resNodes.push(n); resObs.push(r); }
        resOffsets.push(resNodes.length);
    }
    const nColumns = msa.length;

    const out = mod.holmes_rubin_estep(
        q,
        piArr,
        parentOf,
        branchLen,
        Uint32Array.from(colOffsets),
        Uint32Array.from(colNodes),
        Uint32Array.from(resOffsets),
        Uint32Array.from(resNodes),
        Int32Array.from(resObs),
        A,
        nNodes,
        nColumns,
    );

    // unpack [logL, Ti(A), rootOcc(A), Nij(A*A row-major)]
    let p = 0;
    const logL = out[p++];
    const Ti = Array.from({ length: A }, () => out[p++]);
    const rootOcc = Array.from({ length: A }, () => out[p++]);
    const Nij = Array.from({ length: A }, () => Array.from({ length: A }, () => out[p++]));
    return { logL, Nij, Ti, rootOcc };
}

interface WasmMixModule {
    engine_holmes_rubin_estep_gtrmix(j: string, q: Float64Array, pi: Float64Array, alpha: number, k: number, p_inv: number): Float64Array;
}
function tryLoadWasmMix(): WasmMixModule | null {
    const mod = getWasmModuleSync() as unknown as Partial<WasmMixModule> | null;
    return mod && typeof mod.engine_holmes_rubin_estep_gtrmix === 'function' ? (mod as WasmMixModule) : null;
}

/**
 * MIXTURE (+Γ / +I) Holmes-Rubin E-step, WASM-accelerated when available, else the TS reference
 * {@link holmesRubinGtrMixtureEStep}.  Routes the WHOLE pooled E-step (per-class eigenbasis peel +
 * responsibility-weighted accumulation + pooling) into the SAME Rust kernel the engine's move-time E-step
 * uses — so `gtr-blockgibbs.ts foldedStats` (and thus the freqBlockGibbs proposal) is BIT-IDENTICAL to the
 * engine.  The TS-JS orchestration (`columnEigContribs`) and the Rust one differ by f64 round-off (~1e-14)
 * even with an identical eigenbasis (mathjs eig / accumulation order), which surfaced as the gtr-mix
 * freqBlockGibbs residual (task #42 Class C: rootOcc → alpha_fwd → pi_new → new_ll).  The single-class
 * E-step already routes to WASM; this closes the mixture gap.  `baseDense` = the BASE (unscaled) GTR
 * generator; `(alpha, k, pInv)` = the rate-mixture params (from the `rates.*` slots).
 */
export function holmesRubinGtrMixtureEStepAuto(
    history: History, blocky: BlockyRateMatrix, baseDense: DenseRateMatrix, alpha: number, k: number, pInv: number,
): HolmesRubinStats {
    const mod = forceTsFallback ? null : tryLoadWasmMix();
    if (!mod) {
        recordTier('felsenstein', 'ts');
        return holmesRubinGtrMixtureEStep(history, blocky, baseDense);
    }
    recordTier('felsenstein', 'wasm');
    const A = baseDense.getSize();
    const pi = baseDense.getEqmProbs();
    const Mq = baseDense.getMatrix();
    const q = new Float64Array(A * A);
    for (let i = 0; i < A; i++) for (let j = 0; j < A; j++) q[i * A + j] = Mq.get([i, j]) as number;
    const out = mod.engine_holmes_rubin_estep_gtrmix(serializeHistoryData(history), q, Float64Array.from(pi), alpha, k, pInv);
    if (!out || out.length < A * (A + 2)) {   // malformed ⇒ fall back to the TS reference
        return holmesRubinGtrMixtureEStep(history, blocky, baseDense);
    }
    // unpack [Ti(A), rootOcc(A), Nij(A*A row-major)] (no logL — the pooled stats don't need it here)
    let p = 0;
    const Ti = Array.from({ length: A }, () => out[p++]);
    const rootOcc = Array.from({ length: A }, () => out[p++]);
    const Nij = Array.from({ length: A }, () => Array.from({ length: A }, () => out[p++]));
    return { logL: 0, Nij, Ti, rootOcc };
}
