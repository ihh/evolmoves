/**
 * Generate JSON fixtures for the Rust-port parity tests.
 *
 * For each kernel we want to validate (SMIDE Forward, Felsenstein
 * column log-prob), we construct a small test case in the TS
 * reference and dump:
 *   - All flat input buffers in the EXACT shape the Rust API
 *     expects (so the Rust integration test can read them verbatim).
 *   - The TS reference's output (to compare against Rust at
 *     atol=1e-9).
 *
 * Writes one JSON file per kernel under
 *   rust/tests/fixtures/<kernel>_<case>.json
 *
 * Run from the repo root:
 *   npx tsx ts/experiments/rust-port/gen-fixtures.ts
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
import { TKF92JointPairHMM, ComputeTKFProbs } from '../../tkf';
import { DenseRateMatrix } from '../../submat';
import { createDummyAlphabetMapping, Alphabet, Sequence, SymIndex } from '../../sequence';
import { FullEnvelope } from '../../envelope';
import { SmideForwardMatrix, SmideStateIndex } from '../../smide';

const OUT_DIR = path.resolve(__dirname, '../../../rust/tests/fixtures');
fs.mkdirSync(OUT_DIR, { recursive: true });

// --- Helpers ----------------------------------------------------------

function makeDnaParams(lambda: number, mu: number, r: number, subRate: number, t: number) {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(dna);
    const sub = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) {
        for (let j = 0; j < 4; j++) {
            if (i !== j) sub.setRate(i, j, subRate);
        }
    }
    sub.setNegativeDiagonal();
    return { sub, indel: { lambda, mu, r }, t };
}

function logProfileForSeq(seq: Sequence, alphabetSize: number): number[][] {
    return seq.map((s) => {
        const row = Array(alphabetSize).fill(-Infinity);
        row[s] = 0;
        return row;
    });
}

// --- Case 1: SMIDE Forward, 4-leaf-ish small fixture -----------------

function smideFixture(caseName: string, xSeq: Sequence, ySeq: Sequence, t: number): void {
    const alphabetSize = 4;
    const params = makeDnaParams(0.1, 0.105, 0.5, 0.1, t);
    const hmm = new TKF92JointPairHMM(
        { sub: params.sub, indel: params.indel },
        params.t,
    );

    const xProf = logProfileForSeq(xSeq, alphabetSize);
    const yProf = logProfileForSeq(ySeq, alphabetSize);
    const env = FullEnvelope(xSeq.length, ySeq.length, 5);
    const fwd = new SmideForwardMatrix(hmm, xProf, yProf, env);
    const logForward = fwd.getLogForward();

    // Pull out the precomputed log-form arrays so Rust gets the SAME inputs.
    // The TS SmidePairHMM exposes a log-form transition matrix and a log-
    // emission function.  We materialise both as flat row-major arrays.
    const logTrans: number[] = [];
    const t_log = hmm.getLogTransitionMatrix();
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) logTrans.push(t_log[i][j]);

    const logEmit = hmm.getLogEmissionFunction();
    const logSub: number[] = [];
    for (let i = 0; i < alphabetSize; i++)
        for (let j = 0; j < alphabetSize; j++)
            logSub.push(logEmit(SmideStateIndex.SmideStateM, i, j));
    const logIns: number[] = [];
    for (let j = 0; j < alphabetSize; j++)
        logIns.push(logEmit(SmideStateIndex.SmideStateI, null, j));
    const logDel: number[] = [];
    for (let i = 0; i < alphabetSize; i++)
        logDel.push(logEmit(SmideStateIndex.SmideStateD, i, null));

    const xFlat: number[] = [];
    for (const row of xProf) for (const v of row) xFlat.push(v);
    const yFlat: number[] = [];
    for (const row of yProf) for (const v of row) yFlat.push(v);

    const fixture = {
        kernel: 'smide_forward_full',
        case: caseName,
        params: {
            lambda: 0.1,
            mu: 0.105,
            r: 0.5,
            subRate: 0.1,
            t,
            alphabetSize,
            lx: xSeq.length,
            ly: ySeq.length,
        },
        inputs: {
            logTrans,
            logSub,
            logIns,
            logDel,
            xLogProfile: xFlat,
            yLogProfile: yFlat,
        },
        outputs: {
            logForward,
        },
    };
    const out = path.join(OUT_DIR, `smide_forward_full__${caseName}.json`);
    // JSON.stringify maps -Infinity / Infinity / NaN to `null`.  Encode
    // them as sentinel strings the Rust side recognises.
    const replacer = (_k: string, v: unknown): unknown => {
        if (typeof v !== 'number') return v;
        if (v === -Infinity) return '-Infinity';
        if (v === Infinity) return 'Infinity';
        if (Number.isNaN(v)) return 'NaN';
        return v;
    };
    fs.writeFileSync(out, JSON.stringify(fixture, replacer, 2));
    console.log(`wrote ${out}  (logForward = ${logForward.toFixed(6)})`);
}

// Tiny cases
smideFixture('empty', [], [], 1.0);
smideFixture('1x1_match', [0], [0], 1.0);
smideFixture('3x3_dna', [0, 1, 2], [0, 1, 3], 0.5);
smideFixture('5x4_dna', [0, 1, 2, 3, 0], [0, 1, 3, 2], 1.0);

// Heavier (still tractable)
smideFixture(
    '20x18_random',
    Array.from({ length: 20 }, (_, i) => (i * 7 + 3) % 4),
    Array.from({ length: 18 }, (_, i) => (i * 13 + 5) % 4),
    0.3,
);

console.log('done.');

// --- Case 2: Felsenstein column log-prob, 4-leaf JC model ---------

import { precomputeFelsensteinParams, ColumnLogProb } from '../../felsenstein';
import { makeBranchKey, Tree, BranchLengthMap, parseBranch } from '../../tree';

function felsensteinFixture(caseName: string, observations: number[]) {
    // Simple 4-leaf binary tree: leaves 0..3, internal 4, 5, root 6.
    // Topology: ((0, 1)4, (2, 3)5)6
    const tree: Tree = new Set();
    tree.add(makeBranchKey(0, 4));
    tree.add(makeBranchKey(1, 4));
    tree.add(makeBranchKey(2, 5));
    tree.add(makeBranchKey(3, 5));
    tree.add(makeBranchKey(4, 6));
    tree.add(makeBranchKey(5, 6));
    const branchLengths: BranchLengthMap = new Map();
    for (const b of tree) branchLengths.set(b, 0.3);

    // Jukes-Cantor on 4-letter alphabet
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(dna);
    const sub = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++)
            if (i !== j) sub.setRate(i, j, 1.0 / 3.0);
    sub.setNegativeDiagonal();

    const root = 6;
    const params = precomputeFelsensteinParams(sub, branchLengths, tree, root);

    // MSA column: all 4 leaves + 2 internals + root present
    const msaColumn = new Set<number>([0, 1, 2, 3, 4, 5, 6]);
    // colResidues: leaf observations
    const colResidues = new Map<number, number>();
    for (let leaf = 0; leaf < 4; leaf++) colResidues.set(leaf, observations[leaf]);

    const logProb = ColumnLogProb(colResidues, msaColumn, tree, params, root);

    // Marshal for Rust: per-child log-transition matrices in postorder.
    // We need: postorder, children_of (per node), log_branch_matrices flat.
    const alphabetSize = 4;
    const nNodes = 7;
    const postorder = [0, 1, 4, 2, 3, 5, 6];
    // children_of[parent] = list of children (= neighbours OTHER than parent's parent)
    const childrenOf: number[][] = [[], [], [], [], [0, 1], [2, 3], [4, 5]];
    // log_branch_matrix_per_child: indexed by child node id.
    // For each child c, log P(child = t | parent = s, branch_length(c-parent)) — log of exp(Q · ℓ).
    // For leaves and the root (which has no parent), entry is empty (a×a of zeros, ignored).
    const logBranchMatrices: number[] = [];
    for (let c = 0; c < nNodes; c++) {
        let block: number[];
        if (c === root) {
            block = new Array(alphabetSize * alphabetSize).fill(0);
        } else {
            // Find parent of c: the other end of the unique branch involving c going toward root.
            // For this fixed topology, parents are: 0→4, 1→4, 2→5, 3→5, 4→6, 5→6.
            const parentOf: Record<number, number> = { 0: 4, 1: 4, 2: 5, 3: 5, 4: 6, 5: 6 };
            const parent = parentOf[c];
            const branchKey = makeBranchKey(parent, c);
            const length = branchLengths.get(branchKey)!;
            const expMatrix = sub.exp(length);
            block = new Array(alphabetSize * alphabetSize).fill(-Infinity);
            for (let s = 0; s < alphabetSize; s++) {
                for (let t = 0; t < alphabetSize; t++) {
                    const p = (expMatrix.get([s, t]) as number) ?? 0;
                    block[s * alphabetSize + t] = Math.log(p);
                }
            }
        }
        logBranchMatrices.push(...block);
    }
    const logPi = sub.getEqmProbs().map((p) => Math.log(p));
    const fixture = {
        kernel: 'felsenstein_column_log_prob',
        case: caseName,
        params: { alphabetSize, nNodes, root, branchLength: 0.3 },
        inputs: {
            logPi,
            logBranchMatrices,
            postorder,
            nChildren: childrenOf.map((c) => c.length),
            childrenFlat: childrenOf.flat(),
            columnNodes: [0, 1, 2, 3, 4, 5, 6],
            leafResidueNodes: [0, 1, 2, 3],
            leafResidueObs: observations,
        },
        outputs: { logProb },
    };
    const replacer = (_k: string, v: unknown): unknown => {
        if (typeof v !== 'number') return v;
        if (v === -Infinity) return '-Infinity';
        if (v === Infinity) return 'Infinity';
        if (Number.isNaN(v)) return 'NaN';
        return v;
    };
    const out = path.join(OUT_DIR, `felsenstein_column__${caseName}.json`);
    fs.writeFileSync(out, JSON.stringify(fixture, replacer, 2));
    console.log(`wrote ${out}  (logProb = ${logProb.toFixed(6)})`);
}

felsensteinFixture('all_A', [0, 0, 0, 0]);
felsensteinFixture('all_T', [3, 3, 3, 3]);
felsensteinFixture('mixed', [0, 1, 2, 3]);
felsensteinFixture('two_pairs', [0, 0, 2, 2]);

// --- Case 3: Triad gap-block 2D Forward -------------------------------

import { TKF92Params, TriadHMM, TriadStateIndex, buildTriadGapHMM, TriadGapBlockMatrix } from '../../tkf';
import { PairHMMStateType } from '../../hmm';

function gapBlockFixture(caseName: string, lambda: number, mu: number, r: number, ellY: number, ellZ: number, anchorSet: Set<TriadStateIndex>, X: TriadStateIndex, Y: TriadStateIndex, dMax: number, sMax: number) {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(dna);
    const sub = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++)
            if (i !== j) sub.setRate(i, j, 0.1);
    sub.setNegativeDiagonal();
    const params: TKF92Params = { sub, indel: { lambda, mu, r } };
    const triadHMM = new TriadHMM(params, ellY, ellZ);
    const gapHMM = buildTriadGapHMM(triadHMM, anchorSet, X, Y);
    const dpMat = new TriadGapBlockMatrix(gapHMM, dMax, sMax);

    // Collect per-(d, s) log-probs to compare against Rust.
    const queries: Array<{ d: number; s: number; logProb: number }> = [];
    for (let d = 0; d <= dMax; d++)
        for (let s = 0; s <= sMax; s++)
            queries.push({ d, s, logProb: dpMat.getLogProb(d, s) });

    // Flatten the input log-trans matrix + per-state types.
    const N = gapHMM.numStates;
    const logT: number[] = [];
    for (let i = 0; i < N; i++)
        for (let j = 0; j < N; j++)
            logT.push(gapHMM.tLog[i][j]);
    // State types: 0 = Start, N-1 = End; middle ones D / I / M / N.
    const stateTypes: string[] = gapHMM.stateTypes.map((t, idx) => {
        if (idx === 0) return 'Start';
        if (idx === N - 1) return 'End';
        switch (t) {
            case PairHMMStateType.StateTypeM: return 'M';
            case PairHMMStateType.StateTypeI: return 'I';
            case PairHMMStateType.StateTypeD: return 'D';
            case PairHMMStateType.StateTypeN: return 'N';
            default: return 'M';
        }
    });

    const fixture = {
        kernel: 'triad_gap_block',
        case: caseName,
        params: { lambda, mu, r, ellY, ellZ, anchorSet: Array.from(anchorSet), X, Y, dMax, sMax, numStates: N },
        inputs: { logT, stateTypes },
        outputs: { queries },
    };
    const replacer = (_k: string, v: unknown): unknown => {
        if (typeof v !== 'number') return v;
        if (v === -Infinity) return '-Infinity';
        if (v === Infinity) return 'Infinity';
        if (Number.isNaN(v)) return 'NaN';
        return v;
    };
    const out = path.join(OUT_DIR, `triad_gap_block__${caseName}.json`);
    fs.writeFileSync(out, JSON.stringify(fixture, replacer, 2));
    console.log(`wrote ${out}  (N=${N}, queries=${queries.length}, sample logProb(0,0)=${queries[0].logProb.toFixed(4)})`);
}

// Numerator anchor set used by logSampledMidpointAlignProb (per CLAUDE.md):
//   {MM, MD, IM, ID}.  X = SS (virtual entry), Y = MM.
const numeratorAnchors = new Set<TriadStateIndex>([TriadStateIndex.MM, TriadStateIndex.MD, TriadStateIndex.IM, TriadStateIndex.ID]);
gapBlockFixture('numerator_5x5', 0.1, 0.105, 0.5, 0.4, 0.5, numeratorAnchors, TriadStateIndex.SS, TriadStateIndex.MM, 5, 5);
gapBlockFixture('numerator_8x8', 0.2, 0.21, 0.6, 0.3, 0.4, numeratorAnchors, TriadStateIndex.SS, TriadStateIndex.MM, 8, 8);

// Denominator anchor set {MM} (ID Schur-eliminated by TriadElim).
const denominatorAnchors = new Set<TriadStateIndex>([TriadStateIndex.MM]);
gapBlockFixture('denominator_5x5', 0.1, 0.105, 0.5, 0.4, 0.5, denominatorAnchors, TriadStateIndex.SS, TriadStateIndex.MM, 5, 5);

// --- TKF92 triad transition matrix (#175) ----------------------------
// The full 13×13 log-transition matrix of `new TriadHMM(params, ellY, ellZ)`,
// the f64 reference for the Rust port (rust/src/tkf92.rs) + #162 WGSL kernel.
function triadTransitionFixture(
    caseName: string, lambda: number, mu: number, r: number,
    ellY: number, ellZ: number, tempIndel?: number,
) {
    const dna: Alphabet = ['A', 'C', 'G', 'T'];
    const mapping = createDummyAlphabetMapping(dna);
    const sub = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++)
            if (i !== j) sub.setRate(i, j, 0.1);
    sub.setNegativeDiagonal();
    const params = { sub, indel: { lambda, mu, r }, temperatureIndel: tempIndel } as TKF92Params;
    const triad = new TriadHMM(params, ellY, ellZ);
    const N = 13;
    const tLog: number[] = [];
    for (let i = 0; i < N; i++)
        for (let j = 0; j < N; j++)
            tLog.push(triad.tLog[i][j]);
    const fixture = {
        kernel: 'tkf92_triad',
        case: caseName,
        params: { lambda, mu, r, ellY, ellZ, tempIndel: tempIndel ?? 1, numStates: N },
        outputs: { tLog },
    };
    const replacer = (_k: string, v: unknown): unknown => {
        if (typeof v !== 'number') return v;
        if (v === -Infinity) return '-Infinity';
        if (v === Infinity) return 'Infinity';
        if (Number.isNaN(v)) return 'NaN';
        return v;
    };
    const out = path.join(OUT_DIR, `tkf92_triad__${caseName}.json`);
    fs.writeFileSync(out, JSON.stringify(fixture, replacer, 2));
    console.log(`wrote ${out}  (tLog[MM][MM]=${triad.tLog[2][2].toFixed(4)})`);
}

triadTransitionFixture('basic', 0.1, 0.105, 0.5, 0.4, 0.5);
triadTransitionFixture('r0', 0.1, 0.105, 0.0, 0.3, 0.7);
triadTransitionFixture('highr', 0.2, 0.25, 0.8, 0.6, 0.2);
triadTransitionFixture('tempered', 0.1, 0.12, 0.4, 0.5, 0.5, 1.5);
triadTransitionFixture('tiny_t', 0.1, 0.105, 0.5, 1e-7, 1e-7);
triadTransitionFixture('asymmetric', 0.15, 0.3, 0.3, 0.1, 2.0);
