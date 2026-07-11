// F1.7 Electric Monk (fixed-alignment profile; formerly "BEAST fast mode") —
// the make-or-break Felsenstein-only reference gate.
//
// A `--electric-monk` run must:
//   (1) score ONLY the substitution (Felsenstein) factor — the TKF92 indel factor
//       is dropped by the plugin's `indel-pairhmm` override returning a CONSTANT 0
//       (`electricMonkIndelTarget`), so the base TKF92 pair-HMM is never even built;
//   (2) treat gaps as MISSING DATA (a fully-ambiguous wildcard leaf, summed out to
//       likelihood 1) rather than as indel events / absences;
//   (3) equal, BIT-EXACTLY, an INDEPENDENT pure-Felsenstein computation over the
//       fixed alignment.
//
// This file pins all three at the library level (no CLI), plus the default-off
// byte-identicality of the seam (no override ⇒ base TKF92 unchanged).
import {
    makeTargetLogLikelihood, makeTKFLogLikelihoodComponents,
    computeLogSub, computeLogIndel, TargetConfig,
} from '../mcmc';
import { electricMonkIndelTarget } from '../substmodels/electric-monk';
import { TKF92Params } from '../tkf';
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping, Alphabet } from '../sequence';
import { parseStockholm, BuildMSA, History } from '../history';
import { GetTreeNodes, degree } from '../tree';
import { extendedObservedAlphabet, decodeResidue } from '../iupac';
import { setBackend, resetBackend } from '../backend-policy';

// Pin the pure-TS Felsenstein backend so `makeTargetLogLikelihood`'s substitution
// block and the independent `computeLogSub` reference use the SAME ColumnLogProb
// path — the bit-exactness gate is then genuine `Object.is`, not cross-backend
// (WASM-vs-TS) f64 rounding.  (The WASM tier's own agreement is covered elsewhere.)
beforeAll(() => setBackend('ts'));
afterAll(() => resetBackend());

const dnaAlphabet: Alphabet = ['A', 'C', 'G', 'T'];

// The Electric Monk profile's target config: the plugin's `indel-pairhmm` override → 0.
// (The exact seam the CLI installs via `electricMonkIndelTarget()` in the prior terms.)
const electricMonkConfig = (): TargetConfig => ({
    factorOverrides: electricMonkIndelTarget().likelihoodFactorOverrides!,
});

function dnaParams(lambda = 0.03, mu = 0.035, r = 0.4): TKF92Params {
    const mapping = createDummyAlphabetMapping(dnaAlphabet);
    const matrix = new DenseRateMatrix(mapping);
    // Non-symmetric-ish off-diagonals so the substitution likelihood is not trivial.
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) if (i !== j) matrix.setRate(i, j, 0.07 + 0.01 * ((i + j) % 3));
    matrix.setNegativeDiagonal();
    return { sub: matrix, indel: { lambda, mu, r } };
}

// A rooted 4-taxon fixed alignment with internal-node placeholder rows (E/F/G) that
// anchor the column homology — the same shape parseStockholm gets from a real fixed
// alignment.  Width 5; several leaf gaps.
const N_COLS = 5;
const stockholm = [
    '# STOCKHOLM 1.0',
    '#=GF NH ((A:0.15,B:0.2)E:0.1,(C:0.12,D:0.25)F:0.08)G;',
    'A ACGTA',
    'B A-GTA',
    'C ACG-A',
    'D -CGTA',
    'E *****',
    'F *****',
    'G *****',
    '//',
    '',
].join('\n');

const ext = extendedObservedAlphabet(dnaAlphabet);
// Plain decode: gap → -1 (absence, the statistical-alignment path).
const plainDecode = (c: string): number => decodeResidue(c, ext, 'lenient', false);
// Gaps-as-missing decode: gap → the wildcard index (all-ones leaf observation).
const missingDecode = (c: string): number => decodeResidue(c, ext, 'lenient', true);

function buildHistory(decode: (c: string) => number): History {
    return parseStockholm(stockholm, dnaAlphabet, '-', decode).history;
}

describe('F1.7 Electric Monk — indel-off override seam', () => {
    const params = dnaParams();

    test('the indel override drops the indel factor: target === pure substitution (bit-exact)', async () => {
        const H = buildHistory(plainDecode);
        const L = await makeTargetLogLikelihood(params, electricMonkConfig())(H);
        const { logIndel, logSub } = makeTKFLogLikelihoodComponents(params)(H);
        // The indel factor is genuinely present/non-trivial on this gapped history...
        expect(logIndel).not.toBe(0);
        expect(Number.isFinite(logIndel)).toBe(true);
        // ...and the override removes it exactly: the target is the substitution factor alone.
        expect(Object.is(L, logSub)).toBe(true);
    });

    test('indel contribution is provably removed (L_off = L_full − logIndel)', async () => {
        const H = buildHistory(plainDecode);
        const Lfull = await makeTargetLogLikelihood(params)(H);          // indel ON (base TKF92)
        const Loff = await makeTargetLogLikelihood(params, electricMonkConfig())(H);
        const logIndel = computeLogIndel(H, { ...params, temperature: 1, temperatureSub: 1, temperatureIndel: 1 });
        // Full = substitution + indel; Electric Monk = substitution only ⇒ difference is exactly logIndel.
        expect(Loff - Lfull).toBeCloseTo(-logIndel, 12);
        // The indel logprob is negative here, so dropping it strictly raises the target.
        expect(Loff).toBeGreaterThan(Lfull);
    });
});

describe('F1.7 Electric Monk — gaps as missing data', () => {
    const params = dnaParams();

    test('a gap is ingested as an all-ones wildcard leaf ⇒ gap-free rectangular history', () => {
        const H = buildHistory(missingDecode);
        // Every leaf is now present in every column (no gaps dropped) ⇒ full-length sequences.
        const leaves = [...GetTreeNodes(H.tree)].filter((n) => degree(n, H.tree) === 1);
        for (const leaf of leaves) expect(H.seqs.get(leaf)!.length).toBe(N_COLS);
        // BuildMSA yields exactly N_COLS full columns (all 4 leaves present in each).
        const msa = BuildMSA(H);
        expect(msa.length).toBe(N_COLS);
        for (const col of msa) {
            for (const leaf of leaves) expect(col.has(leaf)).toBe(true);
        }
    });

    test('missing-data remap leaves the substitution likelihood unchanged (wildcard = summed out)', () => {
        // A summed-out (all-ones) tip contributes a factor of 1, so the substitution
        // likelihood of the rectangular missing-data history equals that of the gapped
        // (contracted-subtree) history — the semantics differ only in the (now-off) indel factor.
        const Hmissing = buildHistory(missingDecode);
        const Habsence = buildHistory(plainDecode);
        expect(computeLogSub(Hmissing, params.sub)).toBeCloseTo(computeLogSub(Habsence, params.sub), 9);
    });
});

describe('F1.7 Electric Monk — ★ Felsenstein-only reference (bit-exact)', () => {
    const params = dnaParams();

    test('electric-monk target === independent pure-Felsenstein over the fixed alignment (bit-exact)', async () => {
        const H = buildHistory(missingDecode);
        const Ltarget = await makeTargetLogLikelihood(params, electricMonkConfig())(H);
        // computeLogSub is the independent Σ_columns ColumnLogProb reference (a separate
        // code path from makeTargetLogLikelihood's internal substitution block).
        const Lfels = computeLogSub(H, params.sub);
        expect(Object.is(Ltarget, Lfels)).toBe(true);
    });
});

describe('F1.7 Electric Monk — default-off is byte-identical', () => {
    const params = dnaParams();

    test('no override (undefined / empty config) reproduces base TKF92 bit-exactly', async () => {
        const H = buildHistory(plainDecode);
        const Lbare = await makeTargetLogLikelihood(params)(H);
        const Lempty = await makeTargetLogLikelihood(params, {})(H);
        expect(Object.is(Lempty, Lbare)).toBe(true);
    });

    test('plain decode still drops gaps to -1 (statistical-alignment path unchanged)', () => {
        // The gaps-as-missing remap is strictly opt-in: with the plain decoder a gap is
        // an absence, so a gapped leaf has FEWER residues than the alignment width.
        const H = buildHistory(plainDecode);
        const bLeaf = [...GetTreeNodes(H.tree)].find((n) => H.nodeName?.nodeToName.get(n) === 'B')!;
        expect(H.seqs.get(bLeaf)!.length).toBe(4);   // 'A-GTA' → 4 residues (one gap dropped)
    });
});
