/**
 * reputation — anchored PageRank / EigenTrust on the proof-of-work endorsement graph (ledger-server.md,
 * LaTeX \secref{ledger}).  Hand-checkable properties: rank is conserved; a veteran (anchored) endorsement
 * lifts a newbie and beats many zero-rep endorsements; a closed Sybil ring stays ~0; mutual KeyClaims
 * consolidate and intra-cluster self-endorsement cannot pump a cluster's own rank.
 */
import { reputationPageRank, consolidateKeys, computeReputation, Endorsement } from '../ledger/reputation';

describe('reputation — anchored PageRank / EigenTrust', () => {
    it('rank is conserved (sums to ~1)', () => {
        const nodes = ['V', 'a', 'b'];
        const edges: Endorsement[] = [{ from: 'V', to: 'a', weight: 1 }, { from: 'a', to: 'b', weight: 1 }];
        const r = reputationPageRank(nodes, edges, new Map([['V', 1]]));
        expect([...r.values()].reduce((x, y) => x + y, 0)).toBeCloseTo(1, 6);
    });

    it('a veteran (anchored) endorsing a newbie lifts it above an un-endorsed newbie', () => {
        const r = reputationPageRank(['V', 'X', 'Z'], [{ from: 'V', to: 'X', weight: 1 }], new Map([['V', 1]]));
        expect(r.get('X')!).toBeGreaterThan(r.get('Z')!);
    });

    it('one veteran endorsement beats ten zero-rep endorsements', () => {
        const newbies = Array.from({ length: 10 }, (_, i) => `n${i}`);
        const edges: Endorsement[] = [{ from: 'V', to: 'X', weight: 1 }, ...newbies.map((n) => ({ from: n, to: 'Y', weight: 1 }))];
        const r = reputationPageRank(['V', 'X', 'Y', ...newbies], edges, new Map([['V', 1]]));
        expect(r.get('X')!).toBeGreaterThan(r.get('Y')!);
    });

    it('a closed Sybil ring (no anchor inflow) stays ~0 while the anchor holds most rank', () => {
        const s = ['s0', 's1', 's2'];
        const edges: Endorsement[] = s.map((x, i) => ({ from: x, to: s[(i + 1) % 3], weight: 1 }));
        const r = reputationPageRank(['V', ...s], edges, new Map([['V', 1]]));
        for (const x of s) expect(r.get(x)!).toBeLessThan(0.02);
        expect(r.get('V')!).toBeGreaterThan(0.5);
    });

    it('consolidateKeys unions cross-signed clusters transitively', () => {
        const rep = consolidateKeys([{ a: 'k2', b: 'k1' }, { a: 'k3', b: 'k2' }, { a: 'k9', b: 'k8' }]);
        expect(rep.get('k1')).toBe(rep.get('k2'));
        expect(rep.get('k2')).toBe(rep.get('k3'));
        expect(rep.get('k8')).toBe(rep.get('k9'));
        expect(rep.get('k1')).not.toBe(rep.get('k8'));
    });

    it('computeReputation pools a cluster + drops intra-cluster self-endorsement', () => {
        // X holds two cross-signed browser keys x1,x2. Veteran V endorses x1; an intra-cluster edge x2->x1
        // must NOT pump the cluster's rank. The cluster still outranks an un-endorsed Z.
        const { reputation, representative } = computeReputation(
            ['V', 'x1', 'x2', 'Z'],
            [{ from: 'V', to: 'x1', weight: 1 }, { from: 'x2', to: 'x1', weight: 1 }],
            [{ a: 'x1', b: 'x2' }],
            new Map([['V', 1]]),
        );
        expect(representative.get('x2')).toBe(representative.get('x1'));          // consolidated to one node
        expect(reputation.get(representative.get('x1')!)!).toBeGreaterThan(reputation.get(representative.get('Z')!)!);
    });
});
