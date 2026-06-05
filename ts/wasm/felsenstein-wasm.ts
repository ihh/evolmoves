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
import { createRequire } from 'module';
import * as path from 'path';
import * as fs from 'fs';
import * as math from 'mathjs';

import { History, BuildMSA } from '../history';
import {
    PrecomputedFelsensteinParams,
    precomputeFelsensteinParams,
    ColumnLogProb,
} from '../felsenstein';
import { Tree, BranchLengthMap, Node, makeBranchKey, SubtreeRoot } from '../tree';
import { ColumnNodes } from '../msa';
import { RateMatrix } from '../submat';
import { MSAColumn, ColumnResidues } from '../msa';
import { Real } from '../mathutil';

const nodeRequire = createRequire(import.meta.url);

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
        alphabet_size: number,
        n_nodes: number,
        n_columns: number,
    ): Float64Array;
}

let wasmModule: WasmModule | null = null;
let wasmTriedLoad = false;

function tryLoadWasm(): WasmModule | null {
    if (wasmTriedLoad) return wasmModule;
    wasmTriedLoad = true;
    try {
        // Resolve relative to THIS file (so it works whether jest sets
        // cwd to repo root or to a subdir).
        const here = path.dirname(new URL(import.meta.url).pathname);
        const pkg = path.resolve(here, '../../rust/pkg/evolmoves.js');
        if (!fs.existsSync(pkg)) return null;
        wasmModule = nodeRequire(pkg) as WasmModule;
    } catch {
        wasmModule = null;
    }
    return wasmModule;
}

/** Test-only escape hatch: force the TS fallback path even when
 *  WASM is available.  Used by parity tests. */
let forceTsFallback = false;
export function setForceTsFallback(v: boolean): void {
    forceTsFallback = v;
}

export function wasmAvailable(): boolean {
    return !forceTsFallback && tryLoadWasm() !== null;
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
): Real {
    if (!wasmAvailable()) {
        // TS fallback path: bit-identical to makeTKFLogLikelihood.
        let logL = 0;
        for (const col of msa) {
            logL += ColumnLogProb(ColumnResidues(col, history.seqs), col, history.tree, fels, root);
        }
        return logL;
    }
    const mod = tryLoadWasm()!;

    const alphabetSize = rateMatrix.getSize();
    const nNodes = fels.maxNode + 1;

    // log_pi
    const logPi = new Float64Array(fels.logPi);

    // log_branch_matrices: per-child node, A × A row-major.  For the
    // root entry (no parent), zeros suffice (the postorder traversal
    // never reads root's branch matrix).
    const logBranchMatrices = new Float64Array(nNodes * alphabetSize * alphabetSize);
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
        const m = fels.branchMatrixLogExponentials.get(branchKey);
        if (!m) {
            if (typeof process !== 'undefined' && process.env.EVOLMOVES_FELS_DEBUG === '1') {
                console.error(`FELS WASM: missing branch matrix for child ${c} (parent ${parentOf[c]}, branchKey ${branchKey})`);
            }
            continue;
        }
        const base = c * alphabetSize * alphabetSize;
        for (let s = 0; s < alphabetSize; s++) {
            for (let t = 0; t < alphabetSize; t++) {
                logBranchMatrices[base + s * alphabetSize + t] = (m.get([s, t]) as number);
            }
        }
    }

    // postorder + per-node children
    const postorder = new Uint32Array(fels.postorderNodes);
    const nChildren = new Uint32Array(nNodes);
    let childrenTotal = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        nChildren[n] = ch.length;
        childrenTotal += ch.length;
    }
    const childrenFlat = new Uint32Array(childrenTotal);
    let cur = 0;
    for (let n = 0; n < nNodes; n++) {
        const ch = fels.parentToChildrenMap.get(n) ?? [];
        for (const c of ch) childrenFlat[cur++] = c;
    }

    // Per-column data
    const nCols = msa.length;
    // MSAColumn = Map<Node, SeqPos>; we only want the node keys (matches
    // ts/msa.ts:ColumnNodes(col)).
    const colNodesPerCol: number[][] = msa.map((col) => Array.from(col.keys()));
    const colResiduesPerCol: Array<Array<[Node, number]>> = msa.map((col) => {
        const r = ColumnResidues(col, history.seqs);
        return Array.from(r.entries());
    });
    const columnOffsets = new Uint32Array(nCols + 1);
    const leafObsOffsets = new Uint32Array(nCols + 1);
    let nodesTotal = 0;
    let leafObsTotal = 0;
    for (let c = 0; c < nCols; c++) {
        columnOffsets[c] = nodesTotal;
        leafObsOffsets[c] = leafObsTotal;
        nodesTotal += colNodesPerCol[c].length;
        leafObsTotal += colResiduesPerCol[c].length;
    }
    columnOffsets[nCols] = nodesTotal;
    leafObsOffsets[nCols] = leafObsTotal;

    const colNodesFlat = new Uint32Array(nodesTotal);
    const leafNodesFlat = new Uint32Array(leafObsTotal);
    const leafObsFlat = new Uint8Array(leafObsTotal);
    const colSubtreeRoots = new Uint32Array(nCols);
    let np = 0, lp = 0;
    for (let c = 0; c < nCols; c++) {
        for (const n of colNodesPerCol[c]) colNodesFlat[np++] = n;
        for (const [n, s] of colResiduesPerCol[c]) {
            leafNodesFlat[lp] = n;
            leafObsFlat[lp] = s;
            lp++;
        }
        // The TS reference reads the column log-profile at SubtreeRoot,
        // not at the chain's nominal root — necessary when an MSA
        // column doesn't include the root (see SubtreeRoot in
        // ts/tree.ts and ColumnLogProfile in ts/felsenstein.ts).
        colSubtreeRoots[c] = SubtreeRoot(ColumnNodes(msa[c]), root, history.tree);
    }

    const out = mod.felsenstein_batch_columns_log_prob(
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
        alphabetSize,
        nNodes,
        nCols,
    );

    let logL = 0;
    for (let c = 0; c < nCols; c++) logL += out[c];
    return logL;
}
