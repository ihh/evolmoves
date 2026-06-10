/**
 * σ-invariance / phi_ln-invariance test for SampleMidpoint.
 *
 * A prior hypothesis (since refuted; the doc was deleted) posited a
 * "σ-mismatch" between forward and reverse direction in the rewind:
 *   σ_fwd_k = strip(ComposeSmideStatePaths(ψ_lm, ψ_mn))
 *   σ_rev_k = strip(ComposeSmideStatePaths(phi_lm_new, phi_mn_new))
 * with the claim that these can differ.
 *
 * The user's pushback: σ is computed from phi_ln, which SampleMidpoint
 * preserves (it conditions on the StripPath of phi_ln).  So
 * ComposeSmideStatePaths(phi_lm_new, phi_mn_new) should equal phi_ln
 * for any (phi_lm_new, phi_mn_new) the sampler can produce, since by
 * construction the sampler conditions on the same σ.
 *
 * This test verifies that empirically:
 *   1.  Pick a specific (ψ_lm, ψ_mn).
 *   2.  Compose them via ComposeSmideStatePaths → phi_ln_orig.
 *   3.  Run SampleMidpoint(phi_ln_orig) many times → (phi_lm_new,
 *       phi_mn_new) outputs.
 *   4.  For each output, compose via ComposeSmideStatePaths
 *       → phi_ln_check.  Assert phi_ln_check === phi_ln_orig.
 *
 * If this fails on ANY draw, the σ-invariance is broken and the
 * σ-mismatch hypothesis would be supported.
 *
 * If it passes for all N draws, the user's intuition is correct: the
 * σ-mismatch hypothesis is wrong, and the 0.227-nat residual bias on
 * the 3-leaf 01v10v1 fixture must come from a DIFFERENT source.
 *
 * Diagnostic-only test (prefix `_`); never hard-fails on numerical
 * variation, just reports.  Hard-fails only on the σ-invariance
 * structural claim.
 */
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { Alphabet, createDummyAlphabetMapping } from '../sequence';
import { parseTreeAndMSA } from '../history';
import { makeBranchKey, BranchKey } from '../tree';
import { mersenneTwisterRNG } from '../rng';
import { SmideStateIndex, ComposeSmideStatePaths, SmideStatePath } from '../smide';
import { SamplePaths, SampleMidpoint } from '../mcmc';

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];
function dnaParams(lambda: number, mu: number, r: number): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const Q = new DenseRateMatrix(mapping);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) Q.setRate(i, j, 0.1);
    Q.setNegativeDiagonal();
    return { sub: Q, indel: { lambda, mu, r } };
}

function pathKey(p: SmideStatePath): string {
    return p.join(',');
}

function decodePath(p: SmideStatePath): string {
    const sym: Record<number, string> = {
        [SmideStateIndex.SmideStateS]: 'S',
        [SmideStateIndex.SmideStateM]: 'M',
        [SmideStateIndex.SmideStateI]: 'I',
        [SmideStateIndex.SmideStateD]: 'D',
        [SmideStateIndex.SmideStateE]: 'E',
    };
    return p.map(s => sym[s] ?? '?').join('');
}

describe('σ-invariance: phi_ln preserved by SampleMidpoint+Compose', () => {

    it('a specific 2-leaf history: SampleMidpoint output recomposes to original phi_ln', async () => {
        // Set up a 2-leaf history that admits multiple non-trivial state
        // paths between root r and leaf a (so phi_ln has a non-trivial
        // M/I/D structure — i.e. at least one gap block that can be
        // resampled differently each midpoint draw).
        const params = dnaParams(0.3, 0.4, 0.5);
        const h = parseTreeAndMSA(
            '(a:1.0,b:1.0)r;',
            new Map([
                ['r', '-AC-GT-A'],
                ['a', 'AAC-GTCA'],
                ['b', '-ACGGT--'],
            ]),
            dnaAlphabet,
        ).history;
        const r = h.nodeName.nameToNode.get('r')!;
        const a = h.nodeName.nameToNode.get('a')!;

        // Sample a phi_ln on (r, a) — this is the "fixed input" to
        // SampleMidpoint, analogous to phi_ln stored in splits[i].
        const branchKey = makeBranchKey(r, a);
        const subtree = new Set<BranchKey>([branchKey]);
        const sampleRng = mersenneTwisterRNG(12345);
        const [paths] = SamplePaths(sampleRng, subtree, r, h, params);
        const phi_ln_orig = paths.get(r, a)!;

        // eslint-disable-next-line no-console
        console.log(`\n=== σ-invariance test ===`);
        // eslint-disable-next-line no-console
        console.log(`phi_ln_orig (length ${phi_ln_orig.length}): ${decodePath(phi_ln_orig)}`);

        // Run SampleMidpoint N times with this phi_ln.  Verify each
        // output (phi_lm_new, phi_mn_new) composes back to phi_ln_orig.
        const t_ln = h.branchLength.get(branchKey)!;
        const t_lm = t_ln * 0.5;
        let m_node = 100;
        while (h.seqLen.has(m_node)) m_node++;

        const N = 5000;
        const distinctOutputs = new Map<string, number>();
        const mismatches: { phi_lm: SmideStatePath; phi_mn: SmideStatePath; phi_ln_check: SmideStatePath }[] = [];
        const phi_ln_orig_key = pathKey(phi_ln_orig);

        for (let i = 0; i < N; i++) {
            const rng = mersenneTwisterRNG(700000 + i);
            const [phi_lm_new, phi_mn_new] = SampleMidpoint(
                rng, r, m_node, a, h, phi_ln_orig, t_lm, params,
            );
            const phi_ln_check = ComposeSmideStatePaths(phi_lm_new, phi_mn_new);
            const ck = pathKey(phi_ln_check);
            const outKey = `${pathKey(phi_lm_new)}||${pathKey(phi_mn_new)}`;
            distinctOutputs.set(outKey, (distinctOutputs.get(outKey) ?? 0) + 1);
            if (ck !== phi_ln_orig_key) {
                if (mismatches.length < 5) {
                    mismatches.push({ phi_lm: phi_lm_new, phi_mn: phi_mn_new, phi_ln_check });
                }
            }
        }

        // eslint-disable-next-line no-console
        console.log(`Distinct (phi_lm_new, phi_mn_new) outputs across N=${N} draws: ${distinctOutputs.size}`);
        // eslint-disable-next-line no-console
        console.log(`Mismatches (phi_ln_check !== phi_ln_orig): ${mismatches.length}`);
        if (mismatches.length > 0) {
            // eslint-disable-next-line no-console
            console.log(`First mismatch examples:`);
            for (const mm of mismatches.slice(0, 3)) {
                // eslint-disable-next-line no-console
                console.log(`  phi_lm_new: ${decodePath(mm.phi_lm)}`);
                // eslint-disable-next-line no-console
                console.log(`  phi_mn_new: ${decodePath(mm.phi_mn)}`);
                // eslint-disable-next-line no-console
                console.log(`  phi_ln_chk: ${decodePath(mm.phi_ln_check)}`);
                // eslint-disable-next-line no-console
                console.log(`  phi_ln_orig: ${decodePath(phi_ln_orig)}`);
                // eslint-disable-next-line no-console
                console.log(`  ---`);
            }
        }

        // HARD ASSERTION: σ-invariance must hold for ALL draws if the
        // user's intuition is correct.  If this fails, the σ-mismatch
        // hypothesis is supported and we have a real bug.
        expect(mismatches.length).toBe(0);
    }, 600000);
});
