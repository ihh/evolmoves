/**
 * Column-dedup key microbenchmark (#98, reviving #63).
 *
 * The column-dedup in `felsensteinMSALogLikelihoodAsync` groups MSA
 * columns by a content key, runs the (WASM) Felsenstein kernel only on
 * unique representatives, and re-weights by multiplicity.  It ships ON
 * for protein/codon (block ≥ DEDUP_MIN_BLOCK_SIZE) but the per-column
 * key cost — `columnDataHash`: allocate {id,sym} objects, sort, FNV-1a
 * (~8 imul+xor / leaf), hex-digest to a 16-char string — eats much of
 * the saving and excludes DNA entirely.
 *
 * This bench quantifies, at protein scale (LG, F-holdout params):
 *   1. dedup rate  (nUnique / nCols) — the saving ceiling
 *   2. per-column key-build cost: columnDataHash (V0) vs cheap packed
 *      lossless keys (V1 fromCharCode, V2 TextDecoder, V3 raw-id, no canon)
 *   3. grouping correctness: every cheap key reproduces V0's partition
 *   4. end-to-end eval time (WASM): dedup-off vs dedup-V0 vs dedup-cheap,
 *      with a bit-identical logL check.
 *
 * Usage: node-gpu --import tsx ts/experiments/benchmarks/column-key-bench.ts
 *    or: npx tsx ts/experiments/benchmarks/column-key-bench.ts
 */
import { BuildMSA, History } from '../../history';
import { MSAColumn, ColumnResidues } from '../../msa';
import { precomputeFelsensteinParams } from '../../felsenstein';
import { felsensteinMSALogLikelihood } from '../../wasm/felsenstein-wasm';
import { canonicalizeTree, columnDataHash } from '../../cache/canonical-hash';
import { SimulateHistory } from '../../simulator';
import { seededRNG } from '../../rng';
import { sampleUniformSimplex } from '../../mathutil';
import { BranchLengthMap, Node, Tree, parseBranch } from '../../tree';
import { NodeSeqMap } from '../../sequence';
import { TKF92Params } from '../../tkf';
import { buildProteinTkfParams, buildDnaTkfParams, randomBifurcatingTree } from './recovery';

// ---------------------------------------------------------------------------
// Cheap candidate key builders.  Each takes (col, seqs, scratch[, idOf]) and
// returns a lossless string encoding of the present leaf residues.  Reusable
// scratch is zeroed by the caller per column.
// ---------------------------------------------------------------------------

/** V1: pack leaf residues into a byte string via String.fromCharCode.apply.
 *  idOf maps a Node to its canonical id 1..numLeaves; scratch length = numLeaves+1. */
function keyPackedFromCharCode(
    col: MSAColumn, seqs: NodeSeqMap, scratch: Uint8Array, idOf: Int32Array,
): string {
    scratch.fill(0);
    for (const [node, pos] of col) {
        const s = seqs.get(node);
        if (s !== undefined && pos < s.length) scratch[idOf[node]] = s[pos] + 1;
    }
    return String.fromCharCode.apply(null, scratch as unknown as number[]);
}

const LATIN1 = new TextDecoder('latin1');
/** V2: same packing, but byte→string via a (native) latin1 TextDecoder. */
function keyPackedTextDecoder(
    col: MSAColumn, seqs: NodeSeqMap, scratch: Uint8Array, idOf: Int32Array,
): string {
    scratch.fill(0);
    for (const [node, pos] of col) {
        const s = seqs.get(node);
        if (s !== undefined && pos < s.length) scratch[idOf[node]] = s[pos] + 1;
    }
    return LATIN1.decode(scratch);
}

/** V3: pack by RAW node id (no canonicalisation — within a single eval the node
 *  ids are fixed and distinct, which is all the dedup grouping needs).  scratch
 *  length = maxNode+1. */
function keyPackedRawId(
    col: MSAColumn, seqs: NodeSeqMap, scratch: Uint8Array,
): string {
    scratch.fill(0);
    for (const [node, pos] of col) {
        const s = seqs.get(node);
        if (s !== undefined && pos < s.length) scratch[node] = s[pos] + 1;
    }
    return String.fromCharCode.apply(null, scratch as unknown as number[]);
}

// ---------------------------------------------------------------------------
// Fixture builder: a representative protein history + MSA at F-holdout params.
// ---------------------------------------------------------------------------
function buildFixture(nLeaves: number, treeHeight: number, seed: number, alphabet: 'protein' | 'dna' = 'protein'): {
    history: History; msa: MSAColumn[]; params: TKF92Params; rootNode: Node; tree: Tree;
    maxNode: number; numLeaves: number;
} {
    const params = alphabet === 'dna'
        ? buildDnaTkfParams(0.475, 0.5, 0.90)
        : buildProteinTkfParams(0.475, 0.5, 0.90); // F-holdout indel
    const rng = seededRNG(seed);
    const { tree, nodeName, rootNode } = randomBifurcatingTree(rng, nLeaves);
    const branchKeys = Array.from(tree);
    const blDraw = sampleUniformSimplex(rng, branchKeys.length, treeHeight);
    const branchLength: BranchLengthMap = new Map();
    for (let i = 0; i < branchKeys.length; i++) branchLength.set(branchKeys[i], blDraw[i]);
    const history = SimulateHistory(rng, tree, branchLength, rootNode, nodeName, params);
    const msa = BuildMSA(history);
    let maxNode = 0;
    for (const n of history.seqs.keys()) if (n > maxNode) maxNode = n;
    for (const bk of tree) { const [u, v] = parseBranch(bk); maxNode = Math.max(maxNode, u, v); }
    return { history, msa, params, rootNode, tree, maxNode, numLeaves: nLeaves };
}

function partitionSignature(keys: string[]): string {
    // Canonical signature of the induced partition: map each key to the index
    // of its first occurrence, so two key-functions that group identically
    // produce identical signatures regardless of the string values themselves.
    const firstSeen = new Map<string, number>();
    const sig: number[] = [];
    for (const k of keys) {
        let id = firstSeen.get(k);
        if (id === undefined) { id = firstSeen.size; firstSeen.set(k, id); }
        sig.push(id);
    }
    return sig.join(',');
}

function timeIt(label: string, reps: number, fn: () => void): number {
    // warmup
    for (let i = 0; i < 3; i++) fn();
    const t0 = process.hrtime.bigint();
    for (let i = 0; i < reps; i++) fn();
    const t1 = process.hrtime.bigint();
    const ms = Number(t1 - t0) / 1e6 / reps;
    return ms;
}

(async () => {
    console.log('# column-dedup key microbenchmark (#98) — LG protein, F-holdout indel\n');
    const scales: { nLeaves: number; treeHeight: number; seed: number; alphabet: 'protein' | 'dna' }[] = [
        { nLeaves: 12, treeHeight: 1.0, seed: 20260617, alphabet: 'protein' },
        { nLeaves: 16, treeHeight: 1.0, seed: 20260618, alphabet: 'protein' },
        { nLeaves: 20, treeHeight: 1.0, seed: 20260619, alphabet: 'protein' },
        { nLeaves: 12, treeHeight: 0.5, seed: 20260620, alphabet: 'protein' }, // shorter branches => more conserved => higher dedup
        // DNA: block 4, currently EXCLUDED from dedup (DEDUP_MIN_BLOCK_SIZE=16).
        // Does the cheap key flip it net-positive?  DNA's tiny alphabet means
        // MANY duplicate columns but a very cheap per-column DP to skip.
        { nLeaves: 12, treeHeight: 1.0, seed: 20260617, alphabet: 'dna' },
        { nLeaves: 20, treeHeight: 1.0, seed: 20260619, alphabet: 'dna' },
        { nLeaves: 12, treeHeight: 0.5, seed: 20260620, alphabet: 'dna' },
    ];

    for (const sc of scales) {
        const { history, msa, params, rootNode, tree, maxNode, numLeaves } = buildFixture(sc.nLeaves, sc.treeHeight, sc.seed, sc.alphabet);
        const prefels = precomputeFelsensteinParams(params.sub, history.branchLength, tree, rootNode);
        const canon = canonicalizeTree(history.tree, rootNode, history.nodeName?.nodeToName);
        const idOf = new Int32Array(maxNode + 1);
        for (const [node, cid] of canon) idOf[node] = cid;
        const scratchCanon = new Uint8Array(numLeaves + 1);
        const scratchRaw = new Uint8Array(maxNode + 1);

        // --- grouping + dedup rate ---
        const keysV0 = msa.map(c => columnDataHash(ColumnResidues(c, history.seqs), canon));
        const keysV1 = msa.map(c => keyPackedFromCharCode(c, history.seqs, scratchCanon, idOf));
        const keysV2 = msa.map(c => keyPackedTextDecoder(c, history.seqs, scratchCanon, idOf));
        const keysV3 = msa.map(c => keyPackedRawId(c, history.seqs, scratchRaw));
        const nUnique = new Set(keysV0).size;
        const sig0 = partitionSignature(keysV0);
        const ok1 = partitionSignature(keysV1) === sig0;
        const ok2 = partitionSignature(keysV2) === sig0;
        const ok3 = partitionSignature(keysV3) === sig0;

        console.log(`## ${sc.alphabet} n=${sc.nLeaves} treeHeight=${sc.treeHeight}  cols=${msa.length} unique=${nUnique} ` +
            `(dedup ${(100 * (1 - nUnique / msa.length)).toFixed(0)}% redundant)`);
        console.log(`   grouping matches V0:  V1(fromCharCode)=${ok1}  V2(TextDecoder)=${ok2}  V3(raw-id)=${ok3}`);

        // --- per-column key-build cost (whole-MSA pass, reported per column) ---
        const reps = 2000;
        const nc = msa.length;
        const tV0 = timeIt('V0', reps, () => { for (const c of msa) columnDataHash(ColumnResidues(c, history.seqs), canon); }) / nc * 1e3;
        const tV1 = timeIt('V1', reps, () => { for (const c of msa) keyPackedFromCharCode(c, history.seqs, scratchCanon, idOf); }) / nc * 1e3;
        const tV2 = timeIt('V2', reps, () => { for (const c of msa) keyPackedTextDecoder(c, history.seqs, scratchCanon, idOf); }) / nc * 1e3;
        const tV3 = timeIt('V3', reps, () => { for (const c of msa) keyPackedRawId(c, history.seqs, scratchRaw); }) / nc * 1e3;
        console.log(`   key build (µs/col):   V0=${tV0.toFixed(3)}  V1=${tV1.toFixed(3)}  V2=${tV2.toFixed(3)}  V3=${tV3.toFixed(3)}` +
            `   (V0/V3 = ${(tV0 / tV3).toFixed(1)}×)`);

        // --- end-to-end eval (WASM kernel): dedup-off vs dedup-V0 vs dedup-V3 ---
        const dedupWith = (keyFn: (c: MSAColumn) => string): { reps: MSAColumn[]; mults: number[] } => {
            const groups = new Map<string, { rep: MSAColumn; count: number }>();
            for (const c of msa) {
                const k = keyFn(c);
                const g = groups.get(k);
                if (g) g.count++; else groups.set(k, { rep: c, count: 1 });
            }
            const reps: MSAColumn[] = []; const mults: number[] = [];
            for (const g of groups.values()) { reps.push(g.rep); mults.push(g.count); }
            return { reps, mults };
        };
        const evalReps = 200;
        // baseline: no dedup, whole MSA through the kernel
        let llOff = 0;
        const tOff = timeIt('off', evalReps, () => { llOff = felsensteinMSALogLikelihood(history, params.sub, rootNode, msa, prefels); });
        // dedup V0 (current production key)
        let llV0 = 0;
        const tDV0 = timeIt('dedupV0', evalReps, () => {
            const { reps, mults } = dedupWith(c => columnDataHash(ColumnResidues(c, history.seqs), canon));
            llV0 = felsensteinMSALogLikelihood(history, params.sub, rootNode, reps, prefels, mults);
        });
        // dedup V3 (cheap raw-id key)
        let llV3 = 0;
        const tDV3 = timeIt('dedupV3', evalReps, () => {
            const { reps, mults } = dedupWith(c => keyPackedRawId(c, history.seqs, scratchRaw));
            llV3 = felsensteinMSALogLikelihood(history, params.sub, rootNode, reps, prefels, mults);
        });
        const same = Math.abs(llOff - llV0) < 1e-9 && Math.abs(llOff - llV3) < 1e-9;
        console.log(`   eval (ms, WASM):      off=${tOff.toFixed(3)}  dedupV0=${tDV0.toFixed(3)}  dedupV3=${tDV3.toFixed(3)}` +
            `   logL match=${same}  (off→V0 ${(100 * (1 - tDV0 / tOff)).toFixed(0)}%, off→V3 ${(100 * (1 - tDV3 / tOff)).toFixed(0)}%)`);
        console.log('');
    }
    console.log('# DONE');
})().catch(e => { console.error('BENCH ERROR:', e); process.exit(2); });
