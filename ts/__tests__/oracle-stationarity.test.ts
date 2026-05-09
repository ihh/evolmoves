/**
 * Tier 1.3 alignment-posterior stationarity test.
 *
 * The TKF92 likelihood factors per branch; independent I-state
 * insertions on different branches don't share state, so different
 * orderings of independent inserts in the leaf-tape column-token
 * sequence are NOT distinguishable model-level events — they are
 * the same physical alignment.  We compare boss's per-alignment
 * posteriors against the chain's empirical frequencies after
 * projecting both to evolmoves' canonical alignment representation:
 *
 *     a leaf-leaf alignment ≡ a list of (i, j) match coordinates
 *     (indel order unspecified)
 *
 * The boss reference for each match-coordinate set is the sum of
 * boss's per-alignment log-probs over every column-token sequence
 * whose match-coordinate projection is the same set — that sum is
 * the constrained Forward likelihood on the boss-emitted phylo HMM
 * restricted to paths consistent with the match-coordinate
 * representation.  For the small enumerable fixtures here we get it
 * by bucketing the already-baked `per_alignment` entries; for larger
 * problems where enumeration is intractable, a constrained DP on the
 * boss HMM would be the proper algorithm.
 *
 * Pass criteria (per fixture):
 *   - total-variation distance ≤ 0.02 between the empirical and
 *     reference distributions over partial-order alignments;
 *   - per-cell normal-approximation Z-score ≤ a Bonferroni-corrected
 *     two-sided 0.01 cutoff;
 *   - dominant partial-order alignment is the same.
 *
 * See `doc/plans/experimental-plan.md §2.3` for the broader plan.
 */
import * as fs from 'fs';
import * as path from 'path';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import {
    Alphabet, createDummyAlphabetMapping,
} from '../sequence';
import {
    preparePhyloSampleState,
    sampleAlignmentFromState,
    tkf91RootLengthDist,
} from '../marginal';
import { mersenneTwisterRNG } from '../rng';
import { parseBossMachine, constrainedForward } from
    '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures', 'cases',
);

const ALPHABETS: Record<string, Alphabet> = {
    binary: ['0', '1'],
    dna:    ['A', 'C', 'G', 'T'],
};

const RESIDUE_INDEX: Record<string, Record<string, number>> = {
    binary: { '0': 0, '1': 1 },
    dna:    { 'A': 0, 'C': 1, 'G': 2, 'T': 3 },
};

interface MarginalCase {
    name: string;
    newick: string;
    params: Record<string, number>;
    leaf_lengths: { A: number; B: number };
    leaf_alphabet: 'unary' | 'binary' | 'dna';
    seq_A: string;
    seq_B: string;
    log_z: number;
    log_z_exact?: number;
    per_alignment: Array<{ alignment: string[]; log_p: number }>;
}

function paramsFor(
    alphabet: 'binary' | 'dna',
    lambda: number, mu: number, r: number,
): TKF92Params {
    const alph = ALPHABETS[alphabet];
    const k = alph.length;
    const mapping = createDummyAlphabetMapping(alph);
    const eqm = new Array(k).fill(1 / k);
    const Q = new DenseRateMatrix(mapping, eqm);
    const off = 1 / k;
    for (let i = 0; i < k; i++) {
        for (let j = 0; j < k; j++) {
            if (i !== j) Q.setRate(i, j, off);
        }
    }
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function seqIdx(s: string, alph: 'binary' | 'dna'): number[] {
    const tab = RESIDUE_INDEX[alph];
    return Array.from(s).map(c => tab[c]);
}

/**
 * Project a column-token sequence (boss leaf-tape encoding) to the
 * evolmoves canonical alignment representation: list of (i, j) match
 * coordinates between seqA and seqB, with indel order suppressed.
 *
 * Two column-token sequences that differ only in the order of
 * independent A-only and B-only inserts produce the same key; this is
 * the equivalence class the TKF92 likelihood is invariant under.
 */
function partialOrderKey(tokens: string[]): string {
    const matches: string[] = [];
    let i = 0, j = 0;
    for (const tok of tokens) {
        const colonIdx = tok.indexOf(':');
        const aRes = tok.substring(0, colonIdx);
        const bRes = tok.substring(colonIdx + 1);
        if (aRes !== '' && bRes !== '') {
            matches.push(`${i},${j}`);
            i++; j++;
        } else if (aRes !== '') {
            i++;
        } else if (bRes !== '') {
            j++;
        }
    }
    return matches.join('|');
}

/** Approximate inverse erf (Winitzki 2008) for the Bonferroni cutoff. */
function inverseErf(x: number): number {
    const a = 0.147;
    const ln = Math.log(1 - x * x);
    const t1 = 2 / (Math.PI * a) + ln / 2;
    const t2 = ln / a;
    return Math.sign(x) * Math.sqrt(Math.sqrt(t1 * t1 - t2) - t1);
}

describe('Tier 1.3 stationarity: empirical alignment marginals match boss', () => {
    // Length-2 binary fixtures stress the *correctness* of the
    // alignment posterior under tight enumeration (the partial-order
    // lattice has ~5-10 cells, all with non-trivial mass).  The
    // length-4 fixtures test the same thing under a much wider
    // posterior (hundreds of partial orders).  With log_z_exact in
    // place we have an exact-LSE reference for any partial order,
    // not just enumerated boss --loglike sums; this matters for
    // longer sequences where the per-cell mass shrinks below the
    // ~5e-5 lookup-table-LSE noise floor.
    const fixtures = [
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v01.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_00v00.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v10.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0011v0011.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0011v1100.json',
    ];
    // Length-4 fixtures have ~70 partial-order cells with smaller
    // per-cell mass; the Bonferroni-corrected Z-test cutoff tightens
    // (more cells → smaller α/cell), and the per-cell SE grows
    // (smaller p → larger √(p(1-p)/N)).  N=20000 keeps maxZ well
    // under the cutoff for all fixtures including the divergent
    // 0011v1100 case (leaves are reverses of each other, posterior
    // spread across many partial orders).
    const N_SAMPLES = 20000;

    test.each(fixtures)('fixture %s', (fixtureName: string) => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, fixtureName), 'utf8',
        )) as MarginalCase;

        const alphName = c.leaf_alphabet as 'binary' | 'dna';
        const alph = ALPHABETS[alphName];
        const lambda = c.params['insRate'];
        const mu = c.params['delRate'];
        const r = c.params['r'];
        const tA = c.params['t[A]'];
        const tB = c.params['t[B]'];
        const params = paramsFor(alphName, lambda, mu, r);
        const eqm = new Array(alph.length).fill(1 / alph.length);
        const rootDist = tkf91RootLengthDist(lambda, mu);

        const seqA = seqIdx(c.seq_A, alphName);
        const seqB = seqIdx(c.seq_B, alphName);

        // Reference posterior keyed by partial-order alignment.
        // For each partial-order key (list of (i, j) match
        // coordinates), the boss reference is the constrained
        // Forward likelihood on the boss-emitted phylo HMM
        // restricted to paths whose match-emit transitions occur
        // exactly at the cells in `matchSet` (in order).  This is
        // the proper algorithm for non-enumerable problems and
        // closed-form for our small fixtures here.
        //
        // We enumerate the partial-order keys that boss's
        // pre-baked `per_alignment` covers (so we don't run the DP
        // for every theoretically-possible match-set), but the
        // numerical posterior comes from the constrained DP rather
        // than from logSumExp-bucketing the per-alignment values.
        const machineJson = JSON.parse(fs.readFileSync(
            path.join(
                FIXTURE_ROOT.replace(/cases$/, 'raw'),
                'tree_AB_binary_jc.json',
            ),
            'utf8',
        ));
        const bossMachine = parseBossMachine(machineJson, c.params);
        const partialOrderKeys = new Set<string>();
        for (const entry of c.per_alignment) {
            partialOrderKeys.add(partialOrderKey(entry.alignment));
        }
        // Normalise by the exact-LSE codegen marginal when available
        // (avoids the lookup-table-LSE noise of `boss --loglike`'s
        // log_z, which would shift each reference probability by ~4e-5).
        const logZNorm = c.log_z_exact ?? c.log_z;
        const reference = new Map<string, number>();
        for (const key of partialOrderKeys) {
            const matchSet = new Set<string>(
                key === '' ? [] : key.split('|'),
            );
            const logP = constrainedForward(
                bossMachine, c.seq_A, c.seq_B, matchSet,
            );
            reference.set(key, Math.exp(logP - logZNorm));
        }
        const refSum = Array.from(reference.values())
            .reduce((a, b) => a + b, 0);
        // With log_z_exact (exact-LSE oracle), refSum should be 1 to
        // ~1e-9; without it, ~5e-5.  Test holds to 4 decimals either way.
        expect(refSum).toBeCloseTo(1, 4);

        // mersenneTwisterRNG (better statistical properties than the
        // default seededRNG LCG) is used here because the test sums
        // hundreds of nested-categorical draws per sample, where the
        // LCG's low-order-bit correlations can bias rare-event
        // frequencies enough to matter at the σ level.
        const seed = 20260506
            + fixtureName.split('').reduce(
                (s, ch) => (s * 31 + ch.charCodeAt(0)) | 0, 1);
        const rng = mersenneTwisterRNG(seed);
        const state = preparePhyloSampleState(
            params, tA, tB, seqA, seqB,
            alph as string[], eqm, rootDist, 30,
        );
        const empirical = new Map<string, number>();
        for (let n = 0; n < N_SAMPLES; n++) {
            const { alignment } = sampleAlignmentFromState(rng, state);
            const key = partialOrderKey(alignment);
            empirical.set(key, (empirical.get(key) ?? 0) + 1);
        }
        for (const k of empirical.keys()) {
            empirical.set(k, empirical.get(k)! / N_SAMPLES);
        }

        // Total-variation distance.
        const allKeys = new Set<string>();
        for (const k of reference.keys()) allKeys.add(k);
        for (const k of empirical.keys()) allKeys.add(k);
        let l1 = 0;
        for (const k of allKeys) {
            l1 += Math.abs(
                (reference.get(k) ?? 0) - (empirical.get(k) ?? 0),
            );
        }
        const tv = l1 / 2;

        // Per-cell Z-scores.
        const zScores: number[] = [];
        for (const k of allKeys) {
            const p = reference.get(k) ?? 0;
            const phat = empirical.get(k) ?? 0;
            if (p === 0 && phat === 0) continue;
            const se = Math.sqrt((p * (1 - p)) / N_SAMPLES);
            if (se > 0) zScores.push(Math.abs(phat - p) / se);
        }
        const numCells = zScores.length;
        const bonferroniCutoff = numCells > 0
            ? Math.sqrt(2) * inverseErf(1 - 0.01 / numCells)
            : 4;
        const maxZ = Math.max(...zScores);

        // Top-3 ranking sanity.
        const rankRef = Array.from(reference.entries())
            .sort((a, b) => b[1] - a[1])
            .slice(0, 3).map(e => e[0]);
        const rankEmp = Array.from(empirical.entries())
            .sort((a, b) => b[1] - a[1])
            .slice(0, 3).map(e => e[0]);

        expect(tv).toBeLessThan(0.02);
        expect(maxZ).toBeLessThan(bonferroniCutoff);
        expect(rankEmp[0]).toBe(rankRef[0]); // dominant alignment matches

        if (process.env.STATIONARITY_VERBOSE === '1') {
            console.log(
                `${fixtureName}: cells=${numCells}, ` +
                `maxZ=${maxZ.toFixed(2)} (cutoff ${bonferroniCutoff.toFixed(2)}), ` +
                `tv=${tv.toFixed(4)}`,
            );
        }
    }, 120000);
});
