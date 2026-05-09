/**
 * Tests for `experiments/oracle/boss-dp.ts:constrainedForward`.
 *
 * For each binary boss fixture, we have:
 *   (a) a per-alignment list of `(column-token-sequence, log_p)` entries
 *       baked from `boss --loglike`, summing-over which gives the
 *       marginal log Z;
 *   (b) the boss-emitted phylo HMM JSON (`tree_AB_binary_jc.json`).
 *
 * The constrained-Forward DP on (b) restricted to paths whose match-
 * coordinates form a particular set should give the same numerical
 * answer as bucketing (a) by partial-order key.  This test verifies
 * that equivalence to ~1e-5 precision (set by boss's full-precision
 * fixture output and our DP's order-of-summation noise).
 */
import * as fs from 'fs';
import * as path from 'path';
import { parseBossMachine, constrainedForward } from
    '../../experiments/oracle/boss-dp';

const FIXTURE_ROOT = path.join(
    __dirname, '..', '..', 'experiments', 'oracle', 'fixtures',
);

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

function partialOrderKey(tokens: string[]): string {
    const matches: string[] = [];
    let i = 0, j = 0;
    for (const tok of tokens) {
        const ci = tok.indexOf(':');
        const a = tok.substring(0, ci);
        const b = tok.substring(ci + 1);
        if (a !== '' && b !== '') {
            matches.push(`${i},${j}`);
            i++; j++;
        } else if (a !== '') {
            i++;
        } else if (b !== '') {
            j++;
        }
    }
    return matches.join('|');
}

function logSumExp(xs: number[]): number {
    const finite = xs.filter(x => Number.isFinite(x));
    if (finite.length === 0) return -Infinity;
    const m = Math.max(...finite);
    return m + Math.log(finite.reduce((s, x) => s + Math.exp(x - m), 0));
}

describe('constrained Forward DP on boss phylo HMM', () => {
    const fixtures = [
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v01.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_00v00.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_01v10.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0v0.json',
        // Length-4 binary stress fixtures (D(4,4) = 321 alignments
        // each, with non-trivial gap orderings flanked by matches and
        // multi-match partial-orders).
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0011v0011.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0011v1100.json',
        'marginal_binary_lam010_mu012_r050_tA030_tB040_0101v0101.json',
        // Length-4 DNA stress fixtures (4-letter alphabet exercises
        // the per-match Felsenstein sum over root residues).
        'marginal_dna_lam005_mu006_r050_tA020_tB030_ACGTvACGT.json',
        'marginal_dna_lam005_mu006_r050_tA020_tB030_ACGTvTGCA.json',
        'marginal_dna_lam005_mu006_r050_tA020_tB030_ACCTvAGGT.json',
        // Asymmetric-r companions (r=0.37, t[A] ≠ t[B], distinct
        // leaves) — symmetric params can mask per-axis bugs.
        'marginal_binary_lam008_mu013_r037_tA025_tB055_0011v1010.json',
        'marginal_dna_lam008_mu013_r037_tA025_tB055_ACGTvGTAC.json',
    ];

    const TREE_MACHINE_PER_ALPHABET: Record<string, string> = {
        binary: 'tree_AB_binary_jc.json',
        dna:    'tree_AB_dna_jc.json',
        unary:  'tree_AB_unary_id.json',
    };

    test.each(fixtures)('matches partial-order bucketing for %s', (
        fixtureName: string,
    ) => {
        const c = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'cases', fixtureName), 'utf8',
        )) as MarginalCase;
        const treeFile = TREE_MACHINE_PER_ALPHABET[c.leaf_alphabet];
        if (!treeFile) {
            throw new Error(`no tree machine for alphabet ${c.leaf_alphabet}`);
        }
        const machineJson = JSON.parse(fs.readFileSync(
            path.join(FIXTURE_ROOT, 'raw', treeFile),
            'utf8',
        ));
        const machine = parseBossMachine(machineJson, c.params);

        // Bucket the per_alignment log-probs by partial-order key:
        // this is the brute-force enumeration form of the same sum
        // we want the constrained DP to compute in closed form.
        const buckets = new Map<string, number[]>();
        for (const entry of c.per_alignment) {
            const key = partialOrderKey(entry.alignment);
            if (!buckets.has(key)) buckets.set(key, []);
            buckets.get(key)!.push(entry.log_p);
        }

        // Build the match-set for each partial-order key.
        for (const [key, logPs] of buckets) {
            const matchSet = new Set<string>(
                key === '' ? [] : key.split('|'),
            );
            const dpLogP = constrainedForward(
                machine, c.seq_A, c.seq_B, matchSet,
            );
            const bucketLogP = logSumExp(logPs);
            // Floor is set by accumulated double-rounding, not boss
            // precision: boss ran a Forward per total-order alignment
            // and we logSumExp across; our DP runs one constrained
            // Forward over the partial-order; the two summation orders
            // differ in low bits.  Worst observed difference (length-4
            // DNA fixtures) is ~4e-5; tolerance of 5e-5 holds.
            expect(dpLogP).toBeCloseTo(bucketLogP, 4);
        }

        // Sanity: sum of all constrained-DP results equals the marginal log Z.
        const allDpLogPs: number[] = [];
        for (const key of buckets.keys()) {
            const matchSet = new Set<string>(
                key === '' ? [] : key.split('|'),
            );
            allDpLogPs.push(constrainedForward(
                machine, c.seq_A, c.seq_B, matchSet,
            ));
        }
        const totalDpLogZ = logSumExp(allDpLogPs);
        // Compare against the exact-LSE Rust-codegen oracle when
        // available — bypasses the boss --loglike lookup-table-LSE
        // noise that bottlenecks the per-bucket comparison above.
        // The DP-vs-codegen agreement floor here is set by TS Forward
        // summation-order rounding; ~1e-9 in practice.
        if (c.log_z_exact !== undefined) {
            expect(totalDpLogZ).toBeCloseTo(c.log_z_exact, 7);
        } else {
            expect(totalDpLogZ).toBeCloseTo(c.log_z, 4);
        }
    });
});
