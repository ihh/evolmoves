/**
 * Per-bucket numerical agreement test: boss-emitted phylo machine vs
 * chain's makeTKFLogLikelihood, on the brute-force-able 3-leaf fixture.
 *
 * Boss claims: ∏_b P_cond_pair_HMM × P_singlet_at_root.  We verify
 * this directly by:
 *
 *   1. Enumerate all histories h consistent with leaves A=01, B=10, C=1
 *      (and tree shape ((A:.25,B:.55)P:.12,C:.80)R) up to maxTotalCols.
 *   2. Bucket each by its leaf-MSA topology, encoded as the boss-style
 *      column-token sequence: tokens of the form '{a:b}:c' (empty
 *      residue = empty string).
 *   3. Sum exp(makeTKFLogLikelihood(h)) within each bucket.
 *   4. Compare to boss's per-alignment log_p from the baked fixture.
 *
 * If boss is implementing the same target distribution as the chain's
 * likelihood spec (LaTeX), cell-by-cell agreement should hold to
 * floating-point precision (modulo summation-order rounding).
 */
import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
    TKF92Params, TKF92JointPairHMM,
    tkf92MarginalLengthLogProb,
} from '../tkf';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { DenseRateMatrix } from '../submat';
import { parseTreeAndMSA, isValidHistory, BuildMSA, History } from '../history';
import { GetTreeNodes, degree, parseBranch } from '../tree';
import { logPairAlignGapProb } from '../hmm';
import { ColumnLogProb, precomputeFelsensteinParams } from '../felsenstein';
import { ColumnResidues } from '../msa';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function dnaParams(lambda: number, mu: number, r: number, alphabet: Alphabet): TKF92Params {
    const mapping = createDummyAlphabetMapping(alphabet);
    const k = alphabet.length;
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) {
        if (i !== j) Q.setRate(i, j, 1 / k);
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function* kSubsets(n: number, k: number): Generator<number[]> {
    if (k === 0) { yield []; return; }
    if (k > n) return;
    function* recurse(start: number, picked: number[]): Generator<number[]> {
        if (picked.length === k) { yield picked.slice(); return; }
        for (let i = start; i <= n - (k - picked.length); i++) {
            picked.push(i);
            yield* recurse(i + 1, picked);
            picked.pop();
        }
    }
    yield* recurse(0, []);
}

function buildRow(totalCols: number, positions: number[], residues: string): string {
    const out = new Array(totalCols).fill('-');
    for (let k = 0; k < positions.length; k++) out[positions[k]] = residues[k];
    return out.join('');
}
function buildInternalRow(totalCols: number, pat: number): string {
    let s = '';
    for (let k = 0; k < totalCols; k++) s += (pat & (1 << k)) ? '*' : '-';
    return s;
}
function allColumnsNonEmpty(totalCols: number, rows: string[]): boolean {
    for (let k = 0; k < totalCols; k++) {
        let any = false;
        for (const r of rows) if (r[k] !== '-') { any = true; break; }
        if (!any) return false;
    }
    return true;
}

function historyHash(history: History): string {
    const parts: string[] = [];
    const seqLenEntries: [number, number][] = [];
    for (const [node, len] of history.seqLen) seqLenEntries.push([node, len]);
    seqLenEntries.sort((a, b) => a[0] - b[0]);
    parts.push('seqLen=' + seqLenEntries.map(([n, l]) => `${n}:${l}`).join(','));
    const branchEntries: string[] = [];
    for (const [branch, alignment] of history.pairwise) {
        const pairs = alignment.getPairs()
            .map(([i, j]) => `${i}-${j}`).sort().join(',');
        branchEntries.push(`${branch}:${pairs}`);
    }
    branchEntries.sort();
    parts.push('pairwise=[' + branchEntries.join(';') + ']');
    return parts.join('|');
}

function makeTarget(params: TKF92Params): (h: History) => number {
    return (history: History): number => {
        let logL = 0;
        for (const [branch, alignment] of history.pairwise) {
            const [m, n] = parseBranch(branch);
            const jHMM = new TKF92JointPairHMM(params, history.branchLength.get(branch)!);
            logL += logPairAlignGapProb(jHMM, alignment, history.seqLen.get(m)!, history.seqLen.get(n)!);
        }
        for (const node of GetTreeNodes(history.tree)) {
            const d = degree(node, history.tree);
            if (d <= 1) continue;
            logL -= (d - 1) * tkf92MarginalLengthLogProb(history.seqLen.get(node)!, params.indel);
        }
        const msa = BuildMSA(history);
        const nodes = Array.from(GetTreeNodes(history.tree));
        const rootNode = nodes[nodes.length - 1];
        const prefels = precomputeFelsensteinParams(
            params.sub, history.branchLength, history.tree, rootNode,
        );
        for (const col of msa) {
            logL += ColumnLogProb(
                ColumnResidues(col, history.seqs), col, history.tree, prefels, rootNode,
            );
        }
        return logL;
    };
}

/**
 * Encode a history's leaf-MSA in boss's column-token format for the
 * tree ((A,B)P, C)R.  Tokens are '{a:b}:c' (empty residue = empty
 * string).  Columns where all THREE LEAVES are gapped are dropped
 * (internal-only columns don't show up in leaf-MSA).
 */
function leafMSAToken(history: History): string[] {
    const msa = BuildMSA(history);
    const A = history.nodeName.nameToNode.get('A')!;
    const B = history.nodeName.nameToNode.get('B')!;
    const C = history.nodeName.nameToNode.get('C')!;
    const tokens: string[] = [];
    for (const col of msa) {
        const residues = ColumnResidues(col, history.seqs);
        const a = residues.get(A) ?? '';
        const b = residues.get(B) ?? '';
        const c = residues.get(C) ?? '';
        if (a === '' && b === '' && c === '') continue;  // internal-only column
        // Boss format: '{a:b}:c' if inner pair has any content, else ':c'
        const tok = (a === '' && b === '')
            ? `:${c}`
            : `{${a}:${b}}:${c}`;
        tokens.push(tok);
    }
    return tokens;
}

function logsumexp(values: number[]): number {
    const finite = values.filter(v => Number.isFinite(v));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((acc, v) => acc + Math.exp(v - m), 0));
}

const alphabet: Alphabet = ['0', '1'];
const params = dnaParams(0.08, 0.11, 0.37, alphabet);
const newick = '((A:0.25,B:0.55)P:0.12,C:0.80)R;';
const A_seq = '01', B_seq = '10', C_seq = '1';

// Load boss fixture (the BAKED log_p values, per-alignment).
const fixturePath = path.join(__dirname, '../../experiments/oracle/fixtures/cases/marginal_3leaf_lam008_mu011_r037_tA025_tB055_tP012_tC080_01v10v1.json');
const bossFixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
console.log(`Boss fixture: ${bossFixture.per_alignment.length} alignments, log_z=${bossFixture.log_z.toFixed(6)}`);

// Build a key → log_p map from boss's per-alignment entries.
const bossByKey = new Map<string, number>();
for (const entry of bossFixture.per_alignment) {
    const key = entry.alignment.join('|');
    bossByKey.set(key, entry.log_p);
}

const target = makeTarget(params);

// Brute-force enumerate histories, bucket by leaf-MSA.
const maxTotalCols = 6;  // larger than the existing test (4) to capture more buckets
const minCols = Math.max(A_seq.length, B_seq.length, C_seq.length);

const buckets = new Map<string, { logLs: number[]; nMSAs: number }>();
const uniqueHistories = new Map<string, { ll: number; bucketKey: string }>();

let enumerated = 0, invalid = 0;
for (let totalCols = minCols; totalCols <= maxTotalCols; totalCols++) {
    for (const A_cols of kSubsets(totalCols, A_seq.length)) {
        for (const B_cols of kSubsets(totalCols, B_seq.length)) {
            for (const C_cols of kSubsets(totalCols, C_seq.length)) {
                for (let P_pat = 0; P_pat < (1 << totalCols); P_pat++) {
                    for (let R_pat = 0; R_pat < (1 << totalCols); R_pat++) {
                        enumerated++;
                        const A_str = buildRow(totalCols, A_cols, A_seq);
                        const B_str = buildRow(totalCols, B_cols, B_seq);
                        const C_str = buildRow(totalCols, C_cols, C_seq);
                        const P_str = buildInternalRow(totalCols, P_pat);
                        const R_str = buildInternalRow(totalCols, R_pat);
                        if (!allColumnsNonEmpty(totalCols, [A_str, B_str, C_str, P_str, R_str])) {
                            invalid++; continue;
                        }
                        let parsed;
                        try {
                            parsed = parseTreeAndMSA(newick, new Map([
                                ['A', A_str], ['B', B_str], ['C', C_str],
                                ['P', P_str], ['R', R_str],
                            ]), alphabet);
                        } catch { invalid++; continue; }
                        if (!isValidHistory(parsed.history)) { invalid++; continue; }
                        const hh = historyHash(parsed.history);
                        if (uniqueHistories.has(hh)) continue;
                        const ll = target(parsed.history);
                        if (!Number.isFinite(ll)) continue;
                        const tokens = leafMSAToken(parsed.history);
                        const bucketKey = tokens.join('|');
                        uniqueHistories.set(hh, { ll, bucketKey });
                        if (!buckets.has(bucketKey)) buckets.set(bucketKey, { logLs: [], nMSAs: 0 });
                        const b = buckets.get(bucketKey)!;
                        b.logLs.push(ll);
                        b.nMSAs++;
                    }
                }
            }
        }
    }
}

console.log(`\nEnumerated: ${enumerated}.  Invalid: ${invalid}.`);
console.log(`Unique histories: ${uniqueHistories.size}.`);
console.log(`Distinct buckets (leaf-MSAs): ${buckets.size}.`);

// Compare per-bucket totals to boss's per-alignment log_p.
let nMatch = 0, nMissingFromChain = 0, nMissingFromBoss = 0;
let maxDelta = 0;
const bucketRows: Array<{ key: string; chainLogZ: number; bossLogP: number; nHist: number; delta: number }> = [];

for (const [key, { logLs, nMSAs }] of buckets) {
    const chainLogZ = logsumexp(logLs);
    const bossLogP = bossByKey.get(key);
    if (bossLogP === undefined) {
        nMissingFromBoss++;
        bucketRows.push({ key, chainLogZ, bossLogP: NaN, nHist: logLs.length, delta: NaN });
        continue;
    }
    nMatch++;
    const delta = chainLogZ - bossLogP;
    if (Math.abs(delta) > Math.abs(maxDelta)) maxDelta = delta;
    bucketRows.push({ key, chainLogZ, bossLogP, nHist: logLs.length, delta });
}
for (const bossKey of bossByKey.keys()) {
    if (!buckets.has(bossKey)) nMissingFromChain++;
}

console.log(`\nMatched buckets: ${nMatch}`);
console.log(`Buckets in chain but not in boss: ${nMissingFromBoss}`);
console.log(`Buckets in boss but not in chain: ${nMissingFromChain}  (may indicate maxTotalCols=${maxTotalCols} truncation)`);
console.log(`Max |Δ| = chain.logZ - boss.logP across matched buckets: ${maxDelta.toFixed(6)}`);

// Show top 10 buckets by chain mass
bucketRows.sort((a, b) => b.chainLogZ - a.chainLogZ);
console.log('\nTop 15 buckets by chain mass:');
console.log('     chain.logZ    boss.log_p       Δ   #h  key');
for (const r of bucketRows.slice(0, 15)) {
    const dStr = Number.isFinite(r.delta) ? r.delta.toFixed(6) : '(no boss)';
    const bStr = Number.isFinite(r.bossLogP) ? r.bossLogP.toFixed(6) : '(no boss)';
    console.log(`  ${r.chainLogZ.toFixed(6).padStart(9)}  ${bStr.padStart(9)}  ${dStr.padStart(9)}  ${r.nHist.toString().padStart(3)}  ${r.key.slice(0, 70)}`);
}

// Print sum-of-bucket chain log_z and boss log_z
const allChainLLs: number[] = [];
for (const { logLs } of buckets.values()) for (const ll of logLs) allChainLLs.push(ll);
const chainTotalLogZ = logsumexp(allChainLLs);
console.log(`\nTotal log_z (sum over all buckets): chain=${chainTotalLogZ.toFixed(6)}, boss=${bossFixture.log_z.toFixed(6)}, Δ=${(chainTotalLogZ - bossFixture.log_z).toFixed(6)}`);
