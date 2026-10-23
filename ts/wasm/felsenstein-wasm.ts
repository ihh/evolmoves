/**
 * WASM-accelerated Felsenstein column log-likelihood, with TS fallback.
 *
 * `felsensteinMSALogLikelihood(history, params)` computes the
 * substitution side of `makeTKFLogLikelihood` — the sum of per-column
 * log-probs across the history's MSA.  When the WASM module is
 * available it batches all columns in a single call; otherwise it
 * falls back to the per-column TS loop bit-for-bit.
 *
 * Detection is at module-import time: the require fails silently in
 * environments where the WASM artifact is missing (browser without
 * an init() call, fresh checkout without `wasm-pack build`), and the
 * `wasmAvailable` flag stays `false` → callers transparently get the
 * TS path.
 *
 * f64 throughout.  No precision loss vs. the TS reference.
 */
import { getWasmModuleSync } from './wasm-loader';
import { debugFlag, DEBUG_CHANNELS } from '../debug-flags';
import { History } from '../history';
import {
    PrecomputedFelsensteinParams,
    ColumnLogProb,
    buildObservationMap,
    setFelsWasmShim,
    type FelsWasmShim,
} from '../felsenstein';
import { Node, makeBranchKey, SubtreeRoot } from '../tree';
import { ColumnNodes } from '../msa';
import { recordTier } from '../tier-usage';
import { RateMatrix } from '../submat';
import { MSAColumn, ColumnResidues } from '../msa';
import { Real } from '../mathutil';
import { felsensteinGpuEnabled } from '../gpu-policy';
import { timedAsync } from '../perf-counters';

interface WasmModule {
    felsenstein_batch_columns_log_prob(
        log_pi: Float64Array,
        log_branch_matrices: Float64Array,
        postorder: Uint32Array,
        n_children: Uint32Array,
        children_flat: Uint32Array,
        column_offsets: Uint32Array,
        column_nodes_flat: Uint32Array,
        column_leaf_obs_offsets: Uint32Array,
        column_leaf_residue_nodes_flat: Uint32Array,
        column_leaf_residue_obs_flat: Uint8Array,
        column_subtree_roots: Uint32Array,
        obs_to_aug_offsets: Uint32Array,
        obs_to_aug_flat: Uint32Array,
        alphabet_size: number,
        block_size: number,
        n_nodes: number,
        n_columns: number,
    ): Float64Array;
    felsenstein_batch_columns_log_profile(
        log_pi: Float64Array,
        log_branch_matrices: Float64Array,
        postorder: Uint32Array,
        n_children: Uint32Array,
        children_flat: Uint32Array,
        column_offsets: Uint32Array,
        column_nodes_flat: Uint32Array,
        column_leaf_obs_offsets: Uint32Array,
        column_leaf_residue_nodes_flat: Uint32Array,
        column_leaf_residue_obs_flat: Uint8Array,
        column_subtree_roots: Uint32Array,
        obs_to_aug_offsets: Uint32Array,
        obs_to_aug_flat: Uint32Array,
        alphabet_size: number,
        block_size: number,
        n_nodes: number,
        n_columns: number,
    ): Float64Array;
    felsenstein_batch_updown(
        log_pi: Float64Array,
        log_branch_matrices: Float64Array,
        postorder: Uint32Array,
        n_children: Uint32Array,
        children_flat: Uint32Array,
        column_offsets: Uint32Array,
        column_nodes_flat: Uint32Array,
        column_leaf_obs_offsets: Uint32Array,
        column_leaf_residue_nodes_flat: Uint32Array,
        column_leaf_residue_obs_flat: Uint8Array,
        obs_to_aug_offsets: Uint32Array,
        obs_to_aug_flat: Uint32Array,
        alphabet_size: number,
        block_size: number,
        n_nodes: number,
        n_columns: number,
        root: number,
    ): Float64Array;
}

/** The shared loader, narrowed to this shim's kernel surface.  Node: lazily
 *  requires rust/pkg on first call.  Browser: returns the module initialised by
 *  initBrowserWasm() (throws if called pre-init — see wasm-loader). */
function tryLoadWasm(): WasmModule | null {
    return getWasmModuleSync() as unknown as WasmModule | null;
}

/** Test-only escape hatch: force the TS fallback path even when
 *  WASM is available.  Used by parity tests. */
let forceTsFallback = false;
export function setForceTsFallback(v: boolean): void {
    forceTsFallback = v;
}

/** Test-only escape hatch: disable the cross-eval column memo (the former
 *  `EVOLMOVES_DISABLE_COLUMN_MEMO` env gate).  The memo is validated pure
 *  memoization (byte-identical to memo-off), so it is always on in production;
 *  the byte-identicality test flips this in a try/finally to compare. */
let columnMemoDisabledForTest = false;
export function setColumnMemoDisabledForTest(v: boolean): void {
    columnMemoDisabledForTest = v;
}

export function wasmAvailable(): boolean {
    return !forceTsFallback && tryLoadWasm() !== null;
}

/** Test-only escape hatch: force the TS probspace up-down sweep even when the Rust/WASM kernel
 *  (`felsenstein_batch_updown`) is available.  Used by the A/B parity tests to prove the Rust sweep is
 *  byte-identical to the TS sweep across BOTH consumers (`contentKeyedWholeTreePeel` + the carried-CLV
 *  scorer).  Default: use Rust when WASM is present. */
let rustUpDownDisabled = false;
export function setRustUpDownDisabled(v: boolean): void { rustUpDownDisabled = v; }
/** True when the Rust/WASM up-down sweep should be used (WASM present and not forced off). */
export function rustUpDownEnabled(): boolean { return !rustUpDownDisabled && wasmAvailable(); }

/** Build the IUPAC observation-expansion table (CSR) for the WASM Felsenstein
 *  kernels from the SAME `buildObservationMap` the TS reference uses, so all
 *  three tiers share one source of truth.  For observed symbol `o`,
 *  `flat[offsets[o]..offsets[o+1]]` is the set of augmented states it lights up
 *  (site-class replicates + IUPAC degeneracy).  Empty would mean "legacy block
 *  replication"; we always pass the real table (it equals the legacy expansion
 *  for canonical residues, so non-degenerate runs stay bit-identical). */
export function obsExpansionTableCSR(rateMatrix: RateMatrix): { offsets: Uint32Array; flat: Uint32Array } {
    const map = buildObservationMap(rateMatrix.getAlphabetMapping());
    let maxObs = 0;
    for (const k of map.keys()) if (k > maxObs) maxObs = k;
    const offsets = new Uint32Array(maxObs + 2);
    const flatArr: number[] = [];
    for (let o = 0; o <= maxObs; o++) {
        offsets[o] = flatArr.length;
        const augs = map.get(o);
        if (augs) for (const a of augs) flatArr.push(a);
    }
    offsets[maxObs + 1] = flatArr.length;
    return { offsets, flat: Uint32Array.from(flatArr) };
}

/**
 * Compute Σ_columns ColumnLogProb across the history's MSA.
 *
 * Mirrors the loop in `makeTKFLogLikelihood`:
 *   for (const col of msa)
 *     logL += invT_sub * ColumnLogProb(...)
 *
 * `invT_sub` should be applied by the caller (so this shim stays
 * pure and matches the TS code's tempering layer).
 */
export function felsensteinMSALogLikelihood(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
    columnMultipliers?: number[],
    // #35 cross-eval column memo.  When provided, `repKeys[c]` is the residue
    // key of `msa[c]`: a column already present in `memoInner` skips the kernel
    // and reuses the stored (untempered) value; newly-computed values are
    // written back.  When omitted, this is byte-identical to before.
    memoInner?: Map<string, number>,
    repKeys?: string[],
): Real {
    const useMemo = memoInner !== undefined && repKeys !== undefined;
    if (!wasmAvailable()) {
        recordTier('felsenstein', 'ts');
        // TS fallback path: bit-identical to makeTKFLogLikelihood.
        let logL = 0;
        for (let i = 0; i < msa.length; i++) {
            const col = msa[i];
            const m = columnMultipliers ? columnMultipliers[i] : 1;
            let v: number;
            if (useMemo) {
                const cached = memoInner!.get(repKeys![i]);
                if (cached !== undefined) v = cached;
                else { v = ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, fels, root); memoInner!.set(repKeys![i], v); }
            } else {
                v = ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, fels, root);
            }
            logL += m * v;
        }
        return logL;
    }
    recordTier('felsenstein', 'wasm');
    const mod = tryLoadWasm()!;

    const alphabetSize = rateMatrix.getSize();
    // Site-class block size: augmented alphabet = C equal contiguous blocks.
    // C=1 (single class) ⇒ blockSize = alphabetSize (the kernel's inner loop
    // then covers the whole alphabet, identical to the dense path).
    const blockSize = alphabetSize / rateMatrix.getConnectedComponents().length;
    const nNodes = fels.maxNode + 1;

    // log_pi
    const logPi = new Float64Array(fels.logPi);

    // log_branch_matrices: per-child node, A × A row-major.  For the
    // root entry (no parent), zeros suffice (the postorder traversal
    // never reads root's branch matrix).  Explicit fill(0) defends
    // against the V8 quirk where new Float64Array can recycle a buffer
    // that's still holding the previous call's data — observed on
    // back-to-back makeTKFLogLikelihood calls in Node 20.
    // Block-packed: per child, the block-DIAGONAL of exp(Q·ℓ) as `numBlocks`
    // contiguous blockSize×blockSize blocks (row-major) — O(C·A²), never the
    // dense O((C·A)²) augmented matrix.  Single-class (numBlocks=1,
    // blockSize=alphabetSize) reproduces the old per-node A² layout byte-for-byte.
    const numBlocks = alphabetSize / blockSize;
    const perNode = numBlocks * blockSize * blockSize;
    const logBranchMatrices = new Float64Array(nNodes * perNode);
    logBranchMatrices.fill(0);
    // We need parent-of-child to look up the right BranchKey.  Compute
    // from postorder + parentToChildrenMap inversion.
    const parentOf = new Array<number>(nNodes).fill(-1);
    for (const [parent, children] of fels.parentToChildrenMap) {
        for (const child of children) {
            parentOf[child] = parent;
        }
    }
    for (let c = 0; c < nNodes; c++) {
        if (parentOf[c] < 0) continue; // root or absent
        const branchKey = makeBranchKey(parentOf[c], c);
        const blocks = fels.branchMatrixLogExponentials.get(branchKey);
        if (!blocks) {
            if (debugFlag(DEBUG_CHANNELS.fels)) {
                console.error(`FELS WASM: missing branch matrix for child ${c} (parent ${parentOf[c]}, branchKey ${branchKey})`);
            }
            continue;
        }
        const base = c * perNode;
        for (let b = 0; b < numBlocks; b++) {
            const bm = blocks[b];
            const bb = base + b * blockSize * blockSize;
            for (let i = 0; i < blockSize; i++) {
                for (let j = 0; j < blockSize; j++) {
                    logBranchMatrices[bb + i * blockSize + j] = (bm.get([i, j]) as number);
                }
            }
        }
    }

    // postorder + per-node children
    const postorder = new Uint32Array(fels.postorderNodes);
    const nChildren = new Uint32Array(nNodes);
    nChildren.fill(0);
    let childrenTotal = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        nChildren[n] = ch.length;
        childrenTotal += ch.length;
    }
    const childrenFlat = new Uint32Array(childrenTotal);
    childrenFlat.fill(0);
    let cur = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        for (const c of ch) childrenFlat[cur++] = c;
    }

    // Per-column data.  `selCols` are the columns the kernel must actually
    // compute: with a memo, only the columns whose residueKey is NOT already
    // stored; without a memo, every column (identity → byte-identical path).
    const nCols = msa.length;
    let selCols: number[];
    if (useMemo) {
        selCols = [];
        for (let c = 0; c < nCols; c++) if (!memoInner!.has(repKeys![c])) selCols.push(c);
    } else {
        selCols = new Array(nCols);
        for (let c = 0; c < nCols; c++) selCols[c] = c;
    }
    const nSel = selCols.length;

    // MSAColumn = Map<Node, SeqPos>; we only want the node keys (matches
    // ts/msa.ts:ColumnNodes(col)).
    const colNodesPerCol: number[][] = selCols.map((c) => Array.from(msa[c].keys()));
    const colResiduesPerCol: Array<Array<[Node, number]>> = selCols.map((c) => {
        const r = ColumnResidues(msa[c], history.seqs);
        return Array.from(r.entries());
    });
    const columnOffsets = new Uint32Array(nSel + 1);
    const leafObsOffsets = new Uint32Array(nSel + 1);
    let nodesTotal = 0;
    let leafObsTotal = 0;
    for (let i = 0; i < nSel; i++) {
        columnOffsets[i] = nodesTotal;
        leafObsOffsets[i] = leafObsTotal;
        nodesTotal += colNodesPerCol[i].length;
        leafObsTotal += colResiduesPerCol[i].length;
    }
    columnOffsets[nSel] = nodesTotal;
    leafObsOffsets[nSel] = leafObsTotal;

    const colNodesFlat = new Uint32Array(nodesTotal);
    colNodesFlat.fill(0);
    const leafNodesFlat = new Uint32Array(leafObsTotal);
    leafNodesFlat.fill(0);
    const leafObsFlat = new Uint8Array(leafObsTotal);
    leafObsFlat.fill(0);
    const colSubtreeRoots = new Uint32Array(nSel);
    colSubtreeRoots.fill(0);
    let np = 0, lp = 0;
    for (let i = 0; i < nSel; i++) {
        for (const n of colNodesPerCol[i]) colNodesFlat[np++] = n;
        for (const [n, s] of colResiduesPerCol[i]) {
            leafNodesFlat[lp] = n;
            leafObsFlat[lp] = s;
            lp++;
        }
        // The TS reference reads the column log-profile at SubtreeRoot,
        // not at the chain's nominal root — necessary when an MSA
        // column doesn't include the root (see SubtreeRoot in
        // ts/tree.ts and ColumnLogProfile in ts/felsenstein.ts).
        colSubtreeRoots[i] = SubtreeRoot(ColumnNodes(msa[selCols[i]]), root, history.tree);
    }


    const obsTable = obsExpansionTableCSR(rateMatrix);
    // Skip the kernel call entirely when every column is a memo hit (nSel===0).
    const out: Float64Array | number[] = nSel > 0
        ? mod.felsenstein_batch_columns_log_prob(
            logPi,
            logBranchMatrices,
            postorder,
            nChildren,
            childrenFlat,
            columnOffsets,
            colNodesFlat,
            leafObsOffsets,
            leafNodesFlat,
            leafObsFlat,
            colSubtreeRoots,
            obsTable.offsets,
            obsTable.flat,
            alphabetSize,
            blockSize,
            nNodes,
            nSel,
        )
        : [];

    let logL = 0;
    if (useMemo) {
        // Scatter kernel results back to their columns + store in the memo, then
        // fill the rest from the memo, then reduce in column order.  The value
        // for a memo HIT equals the f64 the kernel would have returned (stored
        // verbatim, deterministic kernel), so this is byte-identical to the
        // all-miss (no-memo) reduction.
        const value = new Float64Array(nCols);
        const computed = new Uint8Array(nCols);
        for (let i = 0; i < nSel; i++) {
            const c = selCols[i];
            value[c] = out[i];
            computed[c] = 1;
            memoInner!.set(repKeys![c], out[i]);
        }
        for (let c = 0; c < nCols; c++) {
            if (!computed[c]) value[c] = memoInner!.get(repKeys![c])!;
        }
        if (columnMultipliers) {
            for (let c = 0; c < nCols; c++) logL += columnMultipliers[c] * value[c];
        } else {
            for (let c = 0; c < nCols; c++) logL += value[c];
        }
    } else {
        if (columnMultipliers) {
            for (let c = 0; c < nCols; c++) logL += columnMultipliers[c] * out[c];
        } else {
            for (let c = 0; c < nCols; c++) logL += out[c];
        }
    }
    return logL;
}

/**
 * Compute the per-column root-node log-profile (the position-specific
 * weight matrix) across an MSA.  WASM-accelerated batch when
 * available; bit-identical TS fallback (mirrors
 * `ts/felsenstein.ts:logRootProfile`).
 *
 * Returns one entry per column where `ColumnNodes(col).has(root)`, in
 * MSA order.  Columns without the root are skipped (matching the TS
 * reference).
 */
export function felsensteinMSALogProfile(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
): Array<Real[]> {
    if (!wasmAvailable()) {
        const logProf: Array<Real[]> = [];
        for (const col of msa) {
            if (!ColumnNodes(col).has(root)) continue;
            const colResidues = ColumnResidues(col, history.seqs);
            const { ColumnLogProfile } = require('../felsenstein');
            logProf.push(ColumnLogProfile(colResidues, col, history.tree, fels, root));
        }
        return logProf;
    }
    const mod = tryLoadWasm()!;

    const alphabetSize = rateMatrix.getSize();
    // Site-class block size: augmented alphabet = C equal contiguous blocks.
    // C=1 (single class) ⇒ blockSize = alphabetSize (the kernel's inner loop
    // then covers the whole alphabet, identical to the dense path).
    const blockSize = alphabetSize / rateMatrix.getConnectedComponents().length;
    const nNodes = fels.maxNode + 1;

    // Filter to columns that include the root.
    const filteredMsa: MSAColumn[] = [];
    for (const col of msa) {
        if (ColumnNodes(col).has(root)) filteredMsa.push(col);
    }

    const logPi = new Float64Array(fels.logPi);
    // Block-packed per-child branch log-exponentials (see the batch path above):
    // O(C·A²), single-class reproduces the dense A² layout byte-for-byte.
    const numBlocks = alphabetSize / blockSize;
    const perNode = numBlocks * blockSize * blockSize;
    const logBranchMatrices = new Float64Array(nNodes * perNode);
    logBranchMatrices.fill(0);
    const parentOf = new Array<number>(nNodes).fill(-1);
    for (const [parent, children] of fels.parentToChildrenMap) {
        for (const child of children) parentOf[child] = parent;
    }
    for (let c = 0; c < nNodes; c++) {
        if (parentOf[c] < 0) continue;
        const branchKey = makeBranchKey(parentOf[c], c);
        const blocks = fels.branchMatrixLogExponentials.get(branchKey);
        if (!blocks) continue;
        const base = c * perNode;
        for (let b = 0; b < numBlocks; b++) {
            const bm = blocks[b];
            const bb = base + b * blockSize * blockSize;
            for (let i = 0; i < blockSize; i++) {
                for (let j = 0; j < blockSize; j++) {
                    logBranchMatrices[bb + i * blockSize + j] = (bm.get([i, j]) as number);
                }
            }
        }
    }

    const postorder = new Uint32Array(fels.postorderNodes);
    const nChildren = new Uint32Array(nNodes);
    nChildren.fill(0);
    let childrenTotal = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        nChildren[n] = ch.length;
        childrenTotal += ch.length;
    }
    const childrenFlat = new Uint32Array(childrenTotal);
    childrenFlat.fill(0);
    {
        let cur = 0;
        for (let n = 0; n < nNodes; n++) {
            const ch = fels.parentToChildrenMap.get(n) ?? [];
            for (const c of ch) childrenFlat[cur++] = c;
        }
    }

    const nCols = filteredMsa.length;
    const colNodesPerCol: number[][] = filteredMsa.map((col) => Array.from(col.keys()));
    const colResiduesPerCol: Array<Array<[Node, number]>> = filteredMsa.map((col) => {
        const r = ColumnResidues(col, history.seqs);
        return Array.from(r.entries());
    });
    const columnOffsets = new Uint32Array(nCols + 1);
    const leafObsOffsets = new Uint32Array(nCols + 1);
    let nodesTotal = 0, leafObsTotal = 0;
    for (let c = 0; c < nCols; c++) {
        columnOffsets[c] = nodesTotal;
        leafObsOffsets[c] = leafObsTotal;
        nodesTotal += colNodesPerCol[c].length;
        leafObsTotal += colResiduesPerCol[c].length;
    }
    columnOffsets[nCols] = nodesTotal;
    leafObsOffsets[nCols] = leafObsTotal;
    const colNodesFlat = new Uint32Array(nodesTotal);
    colNodesFlat.fill(0);
    const leafNodesFlat = new Uint32Array(leafObsTotal);
    leafNodesFlat.fill(0);
    const leafObsFlat = new Uint8Array(leafObsTotal);
    leafObsFlat.fill(0);
    const colSubtreeRoots = new Uint32Array(nCols);
    colSubtreeRoots.fill(0);
    let np = 0, lp = 0;
    for (let c = 0; c < nCols; c++) {
        for (const n of colNodesPerCol[c]) colNodesFlat[np++] = n;
        for (const [n, s] of colResiduesPerCol[c]) {
            leafNodesFlat[lp] = n;
            leafObsFlat[lp] = s;
            lp++;
        }
        // For columns that include the root, SubtreeRoot returns the
        // chain root.  (We filtered to those columns above, so this is
        // always `root`.  The Rust kernel still accepts a generic
        // per-column subtree root.)
        colSubtreeRoots[c] = root;
    }

    const obsTable = obsExpansionTableCSR(rateMatrix);
    const out = mod.felsenstein_batch_columns_log_profile(
        logPi,
        logBranchMatrices,
        postorder,
        nChildren,
        childrenFlat,
        columnOffsets,
        colNodesFlat,
        leafObsOffsets,
        leafNodesFlat,
        leafObsFlat,
        colSubtreeRoots,
        obsTable.offsets,
        obsTable.flat,
        alphabetSize,
        blockSize,
        nNodes,
        nCols,
    );

    const result: Array<Real[]> = [];
    for (let c = 0; c < nCols; c++) {
        const row = new Array<Real>(alphabetSize);
        for (let s = 0; s < alphabetSize; s++) row[s] = out[c * alphabetSize + s];
        result.push(row);
    }
    return result;
}

/** Result of {@link felsensteinBatchUpDown}: per-column, per-node directional messages, flat.
 *  INC-O3b-2: RESCALED PROB (max entry 1) + per-node SCALE, NOT ln(prob)+scale — the consumer
 *  (`pullUpScaledVec`) takes prob as vecProb and scale as vmax directly (no log read-out / re-exp).
 *  `downProbFlat[c*nNodes*A + v*A + s]` = inside CLV prob at node `v`; `downScaleFlat[c*nNodes + v]` =
 *  its logScale.  `restProbFlat`/`restScaleFlat` = the outside `restAtP`.  Columns are in the SAME
 *  order as the input `columns`.  (Reconstruct a {@link ScaledVec} as
 *  `{ prob: downProbFlat.subarray(c*nNodes*A+v*A, +A), logScale: downScaleFlat[c*nNodes+v] }`.) */
export interface BatchUpDownResult {
    downProbFlat: Float64Array;
    downScaleFlat: Float64Array;
    restProbFlat: Float64Array;
    restScaleFlat: Float64Array;
    nNodes: number;
    A: number;           // alphabetSize
    nCols: number;
}

/**
 * Rust/WASM inside+OUTSIDE (up-down) sweep — the batched port of the TS
 * `reattach-peel-probspace.ts` sweep (`insideProbspace` + `outsideProbspaceRestAtP`),
 * rooted at `root` with the `contentKeyedWholeTreePeel` all-ones root-mask
 * convention.  ONE WASM call for ALL `columns`; returns per-column per-node
 * `down`/`restAtP` in LOG space (see {@link BatchUpDownResult}).  Returns `null`
 * when WASM is unavailable (caller falls back to the TS sweep).  Bit-parity
 * ~1e-12 with the TS sweep (same exp'd transitions, same rescale order).
 *
 * `columns` are the pre-extracted `{ nodes, residues }` for each MSA column (the
 * caller already iterates `BuildMSA`), so this shim is decoupled from `MSAColumn`.
 */
export function felsensteinBatchUpDown(
    fels: PrecomputedFelsensteinParams,
    rateMatrix: RateMatrix,
    root: Node,
    columns: Array<{ nodes: Node[]; residues: Array<[Node, number]> }>,
): BatchUpDownResult | null {
    if (!rustUpDownEnabled()) return null;
    const mod = tryLoadWasm()!;

    const alphabetSize = rateMatrix.getSize();
    const blockSize = alphabetSize / rateMatrix.getConnectedComponents().length;
    const nNodes = fels.maxNode + 1;

    const logPi = new Float64Array(fels.logPi);
    const numBlocks = alphabetSize / blockSize;
    const perNode = numBlocks * blockSize * blockSize;
    const logBranchMatrices = new Float64Array(nNodes * perNode);
    const parentOf = new Array<number>(nNodes).fill(-1);
    for (const [parent, children] of fels.parentToChildrenMap) {
        for (const child of children) parentOf[child] = parent;
    }
    for (let c = 0; c < nNodes; c++) {
        if (parentOf[c] < 0) continue;
        const blocks = fels.branchMatrixLogExponentials.get(makeBranchKey(parentOf[c], c));
        if (!blocks) continue;
        const base = c * perNode;
        for (let b = 0; b < numBlocks; b++) {
            const bm = blocks[b];
            const bb = base + b * blockSize * blockSize;
            for (let i = 0; i < blockSize; i++) {
                for (let j = 0; j < blockSize; j++) {
                    logBranchMatrices[bb + i * blockSize + j] = (bm.get([i, j]) as number);
                }
            }
        }
    }

    const postorder = new Uint32Array(fels.postorderNodes);
    const nChildren = new Uint32Array(nNodes);
    let childrenTotal = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        nChildren[n] = ch.length;
        childrenTotal += ch.length;
    }
    const childrenFlat = new Uint32Array(childrenTotal);
    {
        let cur = 0;
        for (let n = 0; n < nNodes; n++) {
            for (const c of (fels.parentToChildrenMap.get(n) ?? [])) childrenFlat[cur++] = c;
        }
    }

    const nCols = columns.length;
    const columnOffsets = new Uint32Array(nCols + 1);
    const leafObsOffsets = new Uint32Array(nCols + 1);
    let nodesTotal = 0, leafObsTotal = 0;
    for (let c = 0; c < nCols; c++) {
        columnOffsets[c] = nodesTotal;
        leafObsOffsets[c] = leafObsTotal;
        nodesTotal += columns[c].nodes.length;
        leafObsTotal += columns[c].residues.length;
    }
    columnOffsets[nCols] = nodesTotal;
    leafObsOffsets[nCols] = leafObsTotal;
    const colNodesFlat = new Uint32Array(nodesTotal);
    const leafNodesFlat = new Uint32Array(leafObsTotal);
    const leafObsFlat = new Uint8Array(leafObsTotal);
    let np = 0, lp = 0;
    for (let c = 0; c < nCols; c++) {
        for (const n of columns[c].nodes) colNodesFlat[np++] = n;
        for (const [n, s] of columns[c].residues) { leafNodesFlat[lp] = n; leafObsFlat[lp] = s; lp++; }
    }

    const obsTable = obsExpansionTableCSR(rateMatrix);
    const out = mod.felsenstein_batch_updown(
        logPi, logBranchMatrices, postorder, nChildren, childrenFlat,
        columnOffsets, colNodesFlat, leafObsOffsets, leafNodesFlat, leafObsFlat,
        obsTable.offsets, obsTable.flat,
        alphabetSize, blockSize, nNodes, nCols, root,
    );
    // INC-O3b-2 layout: [down_prob (nCols·perCol), restatp_prob (nCols·perCol),
    //                    down_scale (nCols·nNodes), restatp_scale (nCols·nNodes)].
    const perCol = nNodes * alphabetSize;
    const probTotal = 2 * nCols * perCol;
    const downProbFlat = out.subarray(0, nCols * perCol);
    const restProbFlat = out.subarray(nCols * perCol, probTotal);
    const downScaleFlat = out.subarray(probTotal, probTotal + nCols * nNodes);
    const restScaleFlat = out.subarray(probTotal + nCols * nNodes, probTotal + 2 * nCols * nNodes);
    return { downProbFlat, downScaleFlat, restProbFlat, restScaleFlat, nNodes, A: alphabetSize, nCols };
}

// ============================================================
// Async wrappers (#157)
// ============================================================

/**
 * Async variant of `felsensteinMSALogLikelihood`.  Tries WGSL > WASM
 * > TS.  WGSL fires only when the program-wide GPU policy enables Felsenstein
 * (`felsensteinGpuEnabled()`, i.e. `'felsenstein'` or `'both'`); the per-call
 * `gpuWorthwhile` + `SubtreeRoot === chain root` gate then lives in the
 * dispatcher.  `EVOLMOVES_DISABLE_WGSL=1` is the global kill (see gpu-policy).
 *
 * F5.10 v2 column dedup: group identical MSA columns, run the (WASM)
 * Felsenstein kernel once per unique column, re-weight by multiplicity.
 * The grouping is keyed by {@link columnLeafKeyPacked} — a cheap lossless
 * byte-packed leaf-residue key (#98).
 *
 * The dedup originally gated to block ≥ 16 (protein/codon only) because the
 * OLD key (per-column FNV-1a hash of a sorted {id,sym} list + tree
 * canonicalisation, ~3–6μs/col) exceeded the per-column kernel work for small
 * alphabets — a 3.2× slowdown at DNA k=4 was measured.  The packed key is ~6×
 * cheaper (~0.4–1.0μs/col), far below the per-column kernel + marshalling cost
 * even for DNA, so dedup is now a win wherever columns repeat.  Measured net
 * eval speedups (`ts/experiments/benchmarks/column-key-bench.ts`, LG/F-holdout):
 * protein 12–20 leaf +13…+31%; DNA 12–20 leaf +32…+58% (DNA repeats far more,
 * being a 4-letter alphabet).  All bit-identical (`logL match`).
 *
 * So dedup now auto-fires for any non-degenerate alphabet (largest rate-matrix
 * block ≥ {@link DEDUP_MIN_BLOCK_SIZE}): protein, codon, DNA, and their +Γ
 * mixtures.  The `groups.size < msa.length` guard skips the kernel-side rewrite
 * when no columns repeat (the only residual cost then is the cheap key build).
 * Override via `EVOLMOVES_DISABLE_WASM_DEDUP=1` / force via
 * `EVOLMOVES_FORCE_WASM_DEDUP=1`.
 */
const DEDUP_MIN_BLOCK_SIZE = 2;

/** WASM column-dedup override — set-once at the CLI/host boundary (was the EVOLMOVES_DISABLE_WASM_DEDUP /
 *  EVOLMOVES_FORCE_WASM_DEDUP env vars; library code must not read process.env — firewall-enforced).
 *  'auto' (default) = the maxBlock ≥ DEDUP_MIN_BLOCK_SIZE heuristic. */
let wasmDedupOverride: 'auto' | 'on' | 'off' = 'auto';
export function setWasmDedupOverride(v: 'auto' | 'on' | 'off'): void { wasmDedupOverride = v; }

export async function felsensteinMSALogLikelihoodAsync(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
): Promise<Real> {
    return timedAsync('fels-primary', () => felsensteinMSALogLikelihoodAsyncImpl(history, rateMatrix, root, msa, fels));
}
async function felsensteinMSALogLikelihoodAsyncImpl(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
): Promise<Real> {
    let kernelMsa: MSAColumn[] = msa;
    let kernelMultipliers: number[] | undefined = undefined;
    // #35 cross-eval column memo: residue keys of the kernel columns + the
    // context's value memo.  Resolved only on the (default) WASM/TS path; the
    // WGSL path reduces on-device and is left untouched.
    let kernelRepKeys: string[] | undefined = undefined;
    let memoInner: Map<string, number> | undefined = undefined;
    // Per-ORIGINAL-column key (MSA order) — lets the final reduction sum Σ value per column in MSA
    // order (bit-identical to computeLogSub + the Rust engine's log_sub_history) instead of the
    // deduped Σ(multiplier·value) over reps, whose f64 association differs (~1e-14 on fixtures with
    // duplicate columns, e.g. DNA-4).  Set only when dedup+memo is active.
    let origColKeys: string[] | undefined = undefined;
    let dedupEnabled = false;
    if (wasmDedupOverride === 'on') {
        dedupEnabled = true;
    } else if (wasmDedupOverride === 'auto') {
        // Largest connected component = largest substitution block
        // = inner-loop length in the WASM Felsenstein kernel.
        let maxBlock = 0;
        for (const comp of rateMatrix.getConnectedComponents()) {
            if (comp.length > maxBlock) maxBlock = comp.length;
        }
        dedupEnabled = maxBlock >= DEDUP_MIN_BLOCK_SIZE;
    }   // 'off' ⇒ stays false
    // The memo rides on the dedup grouping (it needs the per-rep residue keys),
    // so it is active only when dedup is.  Always ON in production (validated pure
    // memoization); a test can flip it off via setColumnMemoDisabledForTest.
    const memoActive = dedupEnabled && !columnMemoDisabledForTest;
    if (dedupEnabled && msa.length > 1) {
        const { columnLeafKeyPacked } = await import('../cache/canonical-hash');
        // Cheap lossless within-eval key (#98): a byte vector packed by raw Node
        // id, reused across columns.  No canonicalizeTree, no FNV, no hex digest
        // — ~6× cheaper than the old columnDataHash key, which is what had eaten
        // most of the dedup saving (and excluded DNA entirely; see
        // DEDUP_MIN_BLOCK_SIZE).  fels.maxNode is the largest node id.
        const scratch = new Uint8Array(fels.maxNode + 1);
        const groups = new Map<string, { rep: MSAColumn; count: number }>();
        const keysInOrder: string[] = [];   // key per column, in MSA order (for the MSA-order reduction)
        for (const col of msa) {
            const key = columnLeafKeyPacked(col, history.seqs, scratch);
            keysInOrder.push(key);
            const g = groups.get(key);
            if (g) { g.count++; }
            else { groups.set(key, { rep: col, count: 1 }); }
        }
        // Use the grouped reps when the memo is on (cross-eval reuse needs the
        // per-rep keys even with NO within-eval duplicates) OR when there ARE
        // within-eval duplicates (the original dedup win).
        if (memoActive || groups.size < msa.length) {
            const reps: MSAColumn[] = [];
            const mults: number[] = [];
            const keys: string[] = [];
            for (const [key, g] of groups) { reps.push(g.rep); mults.push(g.count); keys.push(key); }
            kernelMsa = reps;
            kernelMultipliers = mults;
            // ALWAYS provide a per-key value map + rep-keys + the MSA-order key list, whenever we collapse
            // to reps — so the FINAL reduction sums Σ value per column in MSA order (bit-identical to
            // computeLogSub + the Rust engine's log_sub_history), using the dedup ONLY as a value cache.
            // Cross-eval memo when active; else a per-eval LOCAL map (the persistent memo is toggled off
            // by a test) so BOTH paths reduce identically (the memo-ON == memo-OFF invariant).
            kernelRepKeys = keys;
            origColKeys = keysInOrder;
            if (memoActive) {
                const { columnMemoInner, columnMemoContextHashFor, recordColumnMemoHit, recordColumnMemoMiss } = await import('../cache/column-memo');
                memoInner = columnMemoInner(columnMemoContextHashFor(rateMatrix, history.tree, history.branchLength, root));
                // Telemetry (tests/benchmarks): count hits/misses at lookup time,
                // before the kernel call populates the memo.  Accurate on the
                // WASM/TS path (the only place the memo is consulted); WGSL, if it
                // fires, bypasses the memo and these counts over-report — but tests
                // force WGSL off.
                let h = 0;
                for (const k of keys) if (memoInner.has(k)) h += 1;
                recordColumnMemoHit(h);
                recordColumnMemoMiss(keys.length - h);
            } else {
                memoInner = new Map<string, number>();   // per-eval value cache (not bound cross-eval)
            }
        }
    }

    if (felsensteinGpuEnabled()) {
        try {
            const { felsensteinMSALogLikelihoodWebGPU } = await import('../webgpu/dispatchers/felsenstein');
            const wgslResult = await felsensteinMSALogLikelihoodWebGPU(history, rateMatrix, root, kernelMsa, fels, kernelMultipliers);
            if (wgslResult !== null) { recordTier('felsenstein', 'gpu'); return wgslResult; }
        } catch (e) {
            if (debugFlag(DEBUG_CHANNELS.wgsl)) {
                console.error('[felsenstein async] WGSL dispatch failed, falling through:', e);
            }
        }
    }
    const result = felsensteinMSALogLikelihood(history, rateMatrix, root, kernelMsa, fels, kernelMultipliers, memoInner, kernelRepKeys);
    // BIT-IDENTITY (2026-09-26): when we deduped, `felsensteinMSALogLikelihood` populated `memoInner`
    // (real cross-eval memo OR a per-eval local map) with each unique column's value — compute-reuse
    // preserved.  Return the sum in ORIGINAL MSA order (Σ value once per column) rather than its
    // Σ(multiplier·value) over deduped reps: the two are equal in exact arithmetic, but the deduped
    // multiplier reduction has a different f64 summation order/association than the definitive
    // `computeLogSub` (ts/mcmc.ts) and the Rust engine's `log_sub_history`, surfacing (~1e-14) on
    // fixtures with duplicate columns (e.g. DNA-4).  Per-column values are bit-identical, so this ==
    // computeLogSub exactly; on fixtures with no duplicate columns (protein) reps == msa in MSA order so
    // it is byte-identical to `result`.  Applies to BOTH the memo-ON and memo-OFF(local-map) dedup paths,
    // preserving the memo-ON == memo-OFF invariant.
    if (origColKeys !== undefined && memoInner !== undefined) {
        if (memoActive) {
            const { boundColumnMemo } = await import('../cache/column-memo');
            boundColumnMemo(memoInner);   // bind ONLY the persistent cross-eval memo, not the local map
        }
        let logL = 0;
        for (const k of origColKeys) logL += memoInner.get(k)!;
        return logL;
    }
    return result;
}

/** Async variant of `felsensteinMSALogProfile`. */
export async function felsensteinMSALogProfileAsync(
    history: History,
    rateMatrix: RateMatrix,
    root: Node,
    msa: MSAColumn[],
    fels: PrecomputedFelsensteinParams,
): Promise<Array<Real[]>> {
    // TODO #160: WGSL felsenstein_root_pswm path.
    return felsensteinMSALogProfile(history, rateMatrix, root, msa, fels);
}

// Register this WASM shim with felsenstein.ts at load, so its SECONDARY Felsenstein sites (logRootProfile,
// run by every alignment move) go through WASM in BOTH hosts — in particular the browser, which cannot
// createRequire this module and previously fell back to the TS mathjs pruning (measured at ~35% of the
// browser run).  Same module singleton ⇒ registering here is idempotent; `wasmAvailable()` still gates
// each call, so a host without the kernel transparently keeps the TS fallback.
setFelsWasmShim({ felsensteinMSALogProfile, felsensteinMSALogLikelihood, wasmAvailable } as unknown as FelsWasmShim);
