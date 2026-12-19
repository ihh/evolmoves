/**
 * ★★ PHASE 4 (option (a)) — the CROSS-TIER transcription check for the prior-term fold order.
 *
 * The Rust engine folds its prior in ONE place (`PriorTerms::fold_to_bl` + `full_prior_from_param`),
 * and the ORDER of that fold is not a design choice: TS `sumPrior` is a flat left-associative reduce
 * over `priorTerms`, f64 `+` is not associative, so the engine agrees bit-for-bit only if it
 * accumulates the same terms in the same order.  That order is established by the sequence of
 * `pushTerm` calls in `ts/run-analysis.ts`.
 *
 * ⛔ This is the half that DIES WITH THE REFERENCE, which is why it is written now: after retirement
 * the Rust slot list IS the definition and nothing can certify it.  Until then, this compares the
 * engine's slot order against the live `pushTerm` sequence, both directions, with every TS term
 * explicitly dispositioned.
 *
 * ⚠ It reads both files as TEXT on purpose: the Rust side has no JS binding for its slot order, and
 * the TS side's `pushTerm` calls are spread across ~40 `if (opts.x)` blocks with no exported list.
 * A text scrape depends on how the data happens to be written, so each extractor carries a
 * non-vacuity floor that fails loudly rather than reporting "0 discrepancies" (the
 * `native-cli-flag-surface` lesson).
 */
import { readFileSync } from 'fs';
import { join } from 'path';

const ROOT = join(__dirname, '..', '..');

/** The live `pushTerm({ type: 'X' })` sequence from the CLI, in registration order. */
function tsRegistrationOrder(): string[] {
    const src = readFileSync(join(ROOT, 'ts', 'run-analysis.ts'), 'utf8');
    const out: string[] = [];
    // `pushTerm({ type: 'x'`, allowing a line break + leading whitespace before `type:`.
    for (const m of src.matchAll(/pushTerm\(\{\s*type:\s*'([A-Za-z0-9_]+)'/g)) out.push(m[1]);
    return out;
}

/** The engine's fold order, read off the ONE expression that writes it. */
function rustSlotOrder(): string[] {
    const src = readFileSync(join(ROOT, 'rust', 'src', 'engine', 'target.rs'), 'utf8');
    const m = src.match(/fn fold_to_bl\(&self\) -> f64 \{\s*\n\s*(self\.[^\n]*)\n/);
    if (!m) throw new Error('could not find PriorTerms::fold_to_bl — has the fold moved or been renamed?');
    return [...m[1].matchAll(/self\.([a-z0-9_]+)/g)].map((x) => x[1]);
}

/**
 * Every TS prior term, mapped to the engine slot that carries it.  `null` = the term registers NO
 * parameter prior (so it occupies no slot and its position cannot be observed); `'DROPPED'` = omitted
 * from the port by standing owner directive.
 *
 * ⛔ The substitution OWNERS all map to `sub_owner` (and GY94 to its own adjacent slot): they are
 * MUTUALLY EXCLUSIVE by the substitution-owner census, so at most one is ever non-zero and their
 * order among themselves is unobservable.
 */
const TERM_TO_SLOT: Record<string, string | null> = {
    gtrBlockGibbs: 'gtr',
    gammaIidRateMixture: 'gamma_alpha',
    invariableSites: 'invariable',
    indelRates: 'indel_rates',
    electricMonk: null, // the indel factor is a constant 0; registers no param prior
    mixfrag: null, // the FIXED mixture registers no param prior (only --sample-mixfrag does)
    mixfragSampling: 'mixfrag',
    cMixtureBlockGibbs: 'sub_owner',
    goldmanYangKaKs: 'gy94',
    codonSiteOmega: 'sub_owner',
    mutSel: 'sub_owner',
    mutSelSites: 'sub_owner',
    partitionRate: 'sub_owner',
    raser: 'sub_owner',
    raserPerSite: 'sub_owner',
    branchOmega: 'sub_owner',
    branchSiteOmega: 'sub_owner',
    mixdomTrain: 'mixdom',
    mixdom: 'mixdom',
    columnCRPCap2: 'sub_owner',
    columnDynfield: 'DROPPED', // cap>2 dynfield is omitted from the port by standing owner directive
    catPoisson: 'sub_owner',
    exponentialBranchLength: 'BRANCH_LENGTH', // not a slot: computed from the history inside the fold
    tabulatedLikelihood: null,
    traitCTMC: 'TRAIT', // a slot, but folded AFTER the branch-length position
    // ── the Mode-2 block: folded onto the running total by `mode2_log_prior_onto`, after everything above
    constantCoalescentFixedNe: 'MODE2',
    timeTreeMoves: 'MODE2',
    timeTreeRateMoves: 'MODE2',
    monophylyConstraint: 'MODE2',
    tipDatePrior: 'MODE2',
    nodeAgeCalibration: 'MODE2',
};

describe('prior-term registration order (cross-tier)', () => {
    it('every term the CLI registers is dispositioned against an engine slot', () => {
        const ts = tsRegistrationOrder();
        expect(ts.length).toBeGreaterThan(20); // non-vacuity: the scrape found the pushTerm block
        const undispositioned = [...new Set(ts)].filter((t) => !(t in TERM_TO_SLOT));
        expect(undispositioned).toEqual([]);
        // STALE guard: a mapping entry for a term the CLI no longer registers.
        const stale = Object.keys(TERM_TO_SLOT).filter((t) => !ts.includes(t));
        expect(stale).toEqual([]);
    });

    it('the engine folds its slots in the CLI registration order', () => {
        const ts = tsRegistrationOrder();
        const rust = rustSlotOrder();
        expect(rust.length).toBeGreaterThan(5); // non-vacuity: the fold expression was found and parsed
        // Project the TS order onto slots, dropping the non-slot dispositions and collapsing the
        // mutually-exclusive substitution-owner block to its first appearance.
        const seen = new Set<string>();
        const expected: string[] = [];
        for (const t of ts) {
            const slot = TERM_TO_SLOT[t];
            if (!slot || slot === 'DROPPED' || slot === 'MODE2' || slot === 'BRANCH_LENGTH' || slot === 'TRAIT') continue;
            if (seen.has(slot)) continue;
            seen.add(slot);
            expected.push(slot);
        }
        expect(rust).toEqual(expected);
    });

    it('the branch-length and trait slots are folded after the registry, in that order', () => {
        // `exponentialBranchLength` (a function of the history) then `traitCTMC` — the two the registry
        // cannot hold as plain fields, folded by `full_prior_from_param` in this order.
        const ts = tsRegistrationOrder();
        expect(ts.indexOf('exponentialBranchLength')).toBeGreaterThan(ts.indexOf('mixfragSampling'));
        expect(ts.indexOf('traitCTMC')).toBeGreaterThan(ts.indexOf('exponentialBranchLength'));
        const dispatch = readFileSync(join(ROOT, 'rust', 'src', 'engine', 'timetree', 'dispatch.rs'), 'utf8');
        const m = dispatch.match(/let p = t\.fold_to_bl\(\) \+ ([^\n;]+);/);
        expect(m).not.toBeNull();
        expect(m![1]).toBe('log_bl_prior(h, bl_rate) + t.trait_ctmc');
    });

    it('the Mode-2 dated block is registered after every parameter term', () => {
        const ts = tsRegistrationOrder();
        const lastParam = Math.max(...Object.entries(TERM_TO_SLOT)
            .filter(([, s]) => s !== null && s !== 'MODE2' && s !== 'DROPPED')
            .map(([t]) => ts.lastIndexOf(t)));
        const firstMode2 = Math.min(...Object.entries(TERM_TO_SLOT)
            .filter(([, s]) => s === 'MODE2')
            .map(([t]) => ts.indexOf(t)).filter((i) => i >= 0));
        expect(firstMode2).toBeGreaterThan(lastParam);
    });
});
