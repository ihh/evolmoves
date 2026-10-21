/**
 * Issue #43 regression: the branch-site ω per-(column, site-class) likelihood cache must cover the
 * column set of the history being scored.  Under `--branch-site-omega-moving` a realign can BIRTH a
 * column without changing ω0/ω2 or the branch lengths (the cache signature); the cache used to keep
 * the previous alignment's table and dereference `undefined` for the born coordinate key — in BOTH
 * the target override and the `reassignGibbs` operator's private cache.
 *
 * Fixture = the H2/H3 pair from `_stat_db_branch_site_omega_moving` (same tree + branch lengths,
 * H3 = H2 plus one born column).  A warm cache (primed on H2) must return exactly what a cold cache
 * returns on H3, and the Gibbs sweep must not crash.
 */
import { parseTreeAndMSA, History } from '../history';
import { codonAlphabet, tokenizeCodonRow } from '../substmodels/codon';
import { buildGY94RateMatrix, N_SENSE_CODONS } from '../substmodels/goldman-yang';
import {
    branchSiteOmegaPrior,
    BRANCH_SITE_OMEGA_CLASS_SLOT, BRANCH_SITE_OMEGA_WEIGHT_SLOT, BRANCH_SITE_OMEGA_PARAMS_SLOT,
    N_SITE_CLASSES,
} from '../substmodels/branch-site-omega';
import { StateSlot, ChainState } from '../priors';
import { mersenneTwisterRNG } from '../rng';

const uniform = () => new Array(N_SENSE_CODONS).fill(1 / N_SENSE_CODONS);
const KAPPA = 2, O0 = 0.35, O2 = 2.6;
const NEWICK = '((A:0.5,B:0.5)P:0.3,C:0.6)R;';
const codonH = (rows: [string, string][]): History => parseTreeAndMSA(
    NEWICK, new Map(rows), codonAlphabet(), '-', undefined, row => tokenizeCodonRow(row),
).history;

const H2 = () => codonH([['A', 'GATTGG'], ['B', 'AAAACC'], ['C', 'AAAACG'], ['P', '******'], ['R', '******']]);
const H3 = () => codonH([['A', 'GATTGGAAA'], ['B', 'AAAACCAAA'], ['C', 'AAAACGAAT'], ['P', '*********'], ['R', '*********']]);

function makeTerm() {
    const base = { sub: buildGY94RateMatrix(1, KAPPA, uniform(), true), indel: { lambda: 0.05, mu: 0.055, r: 0.5 } };
    return branchSiteOmegaPrior({
        codonFreqs: uniform(), kappa: KAPPA, foregroundTaxa: ['A'], mode: 'stem',
        initialOmegas: [O0, O2], dirichletConc: 1, base, omega0Weight: 0, omega2Weight: 0,
    });
}
function makeExtra(): Map<string, StateSlot> {
    return new Map<string, StateSlot>([
        [BRANCH_SITE_OMEGA_CLASS_SLOT, { kind: 'StringMap', value: new Map() }],
        [BRANCH_SITE_OMEGA_WEIGHT_SLOT, { kind: 'RealArray', value: new Array(N_SITE_CLASSES).fill(1 / N_SITE_CLASSES) }],
        [BRANCH_SITE_OMEGA_PARAMS_SLOT, { kind: 'RealArray', value: [O0, O2] }],
    ]);
}

describe('branch-site ω column cache follows the column set (issue #43)', () => {
    it('override: a warm cache primed on H2 scores born-column H3 exactly like a cold cache', async () => {
        const warm = makeTerm().likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const cold = makeTerm().likelihoodFactorOverrides!.get('substitution-felsenstein')!;
        const l2 = await warm(H2(), {} as any, makeExtra());
        expect(Number.isFinite(l2)).toBe(true);
        const l3warm = await warm(H3(), {} as any, makeExtra());
        const l3cold = await cold(H3(), {} as any, makeExtra());
        expect(Number.isFinite(l3cold)).toBe(true);
        expect(Object.is(l3warm, l3cold)).toBe(true);
        // and back to H2 (a destroyed column): unchanged value.
        expect(Object.is(await warm(H2(), {} as any, makeExtra()), l2)).toBe(true);
    });

    it('reassignGibbs: the operator cache primed on H2 sweeps H3 without a missing entry', () => {
        const op = makeTerm().operators!.find(o => o.name.endsWith('reassignGibbs'))!;
        const rng = mersenneTwisterRNG(7);
        const s2: ChainState = { history: H2(), extra: makeExtra() };
        op.propose(s2, rng);
        const s3: ChainState = { history: H3(), extra: makeExtra() };
        const { proposed } = op.propose(s3, rng) as { proposed: ChainState };
        const cls = proposed.extra.get(BRANCH_SITE_OMEGA_CLASS_SLOT)!;
        expect(cls.kind).toBe('StringMap');
        expect((cls.value as Map<string, string>).size).toBe(3);
    });
});
