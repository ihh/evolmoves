/**
 * Sampler-intent-redesign increment 1 (pure data + derived visibility).  Pins the new `MoveDescriptor`
 * data — `policyDeps` (which global policies a move reads, optionally conditional on its own settings) and
 * `canPreserveAlignment` (the DB-safe non-realigning variant, for the "preserve alignments when safe"
 * intent) — plus the `GLOBAL_POLICIES` registry and the `visibleGlobalPolicies` derivation (a policy
 * surfaces IFF some ACTIVE move depends on it — the union, honouring `activeWhen`).  No behaviour change:
 * these are read-only descriptors + a pure selector.  Design record: `doc/archive/proposals/sampler-intent-redesign.md`.
 */
import {
    moveRegistry, GLOBAL_POLICIES, visibleGlobalPolicies, movePolicyKeys,
} from '../moves/move-registry';
import { movePolicyDeps, moveCanPreserveAlignment, type GlobalPolicyKey } from '../moves/move-descriptor';
import { OPTION_SPECS } from '../options-spec';

const MCMC_KEYS = new Set(OPTION_SPECS.filter((s) => s.command === 'mcmc').map((s) => s.key));

describe('MoveDescriptor policy-dep + preserve-alignment data', () => {
    it('every declared policyDep references a real GLOBAL_POLICIES key', () => {
        const known = new Set(Object.keys(GLOBAL_POLICIES) as GlobalPolicyKey[]);
        for (const d of Object.values(moveRegistry)) {
            for (const dep of movePolicyDeps(d)) {
                expect(known.has(dep.policy)).toBe(true);
            }
        }
    });

    it('every GLOBAL_POLICIES entry binds an existing mcmc option key + a stable self-consistent key', () => {
        for (const [k, p] of Object.entries(GLOBAL_POLICIES)) {
            expect(p.key).toBe(k);                         // registry keyed by its own key
            expect(MCMC_KEYS.has(p.optionKey)).toBe(true); // the control/manifest binding exists
            expect(typeof p.label).toBe('string');
            expect(p.label.length).toBeGreaterThan(0);
        }
    });

    it('the accessors default cleanly on a descriptor that omits the new fields', () => {
        expect(movePolicyDeps({})).toEqual([]);
        expect(moveCanPreserveAlignment({})).toBe('never');
    });

    it('canPreserveAlignment is honest per move: SPRA conditional, pure-align never, pure-SPR always', () => {
        expect(moveCanPreserveAlignment(moveRegistry.pruneGraftAlign)).toBe('conditional');
        expect(moveCanPreserveAlignment(moveRegistry.nniAlign)).toBe('conditional');
        expect(moveCanPreserveAlignment(moveRegistry.alignSubtree)).toBe('never');   // exists to realign
        expect(moveCanPreserveAlignment(moveRegistry.alignBranch)).toBe('never');
        expect(moveCanPreserveAlignment(moveRegistry.pruneGraft)).toBe('always');    // never realigns
    });

    it('a full-envelope realign move does NOT depend on the band-width policy', () => {
        expect(movePolicyKeys('alignBranchFull')).not.toContain('bandWidth');
        expect(movePolicyKeys('alignBranch')).toContain('bandWidth');   // …but the banded sibling does
    });
});

describe('visibleGlobalPolicies — derived surfacing (the union over active moves)', () => {
    it('an alignment move surfaces band width only; a regraft adds the attachment + preserve policies', () => {
        expect(visibleGlobalPolicies(['alignSubtree'])).toEqual(['bandWidth']);
        const spra = visibleGlobalPolicies(['pruneGraftAlign']);
        expect(spra).toEqual(expect.arrayContaining(['preserveAlignmentsWhenSafe', 'bandWidth', 'reattachAttach', 'reattachAttachBeta']));
    });

    it('honours activeWhen: the attachment-β knob is hidden under uniform edge selection', () => {
        const likelihood = visibleGlobalPolicies(['pruneGraft'], () => ({ reattachAttach: 'likelihood' }));
        expect(likelihood).toContain('reattachAttachBeta');
        const uniform = visibleGlobalPolicies(['pruneGraft'], () => ({ reattachAttach: 'uniform' }));
        expect(uniform).toContain('reattachAttach');
        expect(uniform).not.toContain('reattachAttachBeta');
    });

    it('BMTR β surfaces only under the carried external proposal, not uniform trials', () => {
        expect(visibleGlobalPolicies(['batchReattach'], () => ({ bmtrExternal: 'carried' }))).toContain('reattachAttachBeta');
        expect(visibleGlobalPolicies(['batchReattach'], () => ({ bmtrExternal: 'uniform' }))).not.toContain('reattachAttachBeta');
    });

    it('returns the union in the stable GLOBAL_POLICIES declaration order, and empty for no active moves', () => {
        const keys = visibleGlobalPolicies(['pruneGraftAlign', 'alignSubtree']);
        const order = Object.keys(GLOBAL_POLICIES);
        expect(keys).toEqual([...keys].sort((a, b) => order.indexOf(a) - order.indexOf(b)));
        expect(visibleGlobalPolicies([])).toEqual([]);
    });
});
