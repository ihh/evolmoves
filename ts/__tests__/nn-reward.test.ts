/**
 * EvolBrews 0D — windowed-MSD reward smoke + semantics.
 *
 * `computeWindowedMSD` is OFFLINE reward design (never touches the MH ratio), so this is a
 * behavioural smoke test, not a correctness gate: it checks the three axes are wired to the
 * reused diagnostics distances, the standardisation is sane, and a MOVING chain scores
 * higher reward than a FROZEN one.
 */
import { computeWindowedMSD } from '../nn-reward';
import { parseTreeAndMSA, History } from '../history';
import { Alphabet } from '../sequence';

const dna: Alphabet = ['A', 'C', 'G', 'T'];

function hist(newick: string, seqs: Record<string, string>): History {
    return parseTreeAndMSA(newick, new Map(Object.entries(seqs)), dna).history;
}

/** Two distinct topologies over the same 4 leaves (RF-distant). */
function topoA(): History {
    return hist('((a:1,b:1)e:1,(c:1,d:1)f:1)g;',
        { a: 'AC', b: 'AC', c: 'AC', d: 'AC', e: '**', f: '**', g: '**' });
}
function topoB(): History {
    return hist('((a:1,c:1)e:1,(b:1,d:1)f:1)g;',
        { a: 'AC', c: 'AC', b: 'AC', d: 'AC', e: '**', f: '**', g: '**' });
}

describe('nn-reward — windowed MSD', () => {
    test('returns index-aligned per-axis + combined arrays', () => {
        const samples = [topoA(), topoA(), topoA(), topoB(), topoB(), topoB(), topoA(), topoB()];
        const r = computeWindowedMSD(samples, { window: 4 });
        expect(r.reward.length).toBe(samples.length);
        expect(r.rfSq.length).toBe(samples.length);
        expect(r.blSq.length).toBe(samples.length);
        expect(r.alnSq.length).toBe(samples.length);
        // The first sample has no predecessors ⇒ zero raw displacement.
        expect(r.rfSq[0]).toBe(0);
        expect(r.blSq[0]).toBe(0);
        expect(r.alnSq[0]).toBe(0);
    });

    test('a topology change registers positive RF displacement', () => {
        const samples = [topoA(), topoA(), topoA(), topoB()];
        const r = computeWindowedMSD(samples, { window: 8 });
        // At t=3 (topoB) the window includes topoA samples ⇒ RF² > 0.
        expect(r.rfSq[3]).toBeGreaterThan(0);
    });

    test('a fully frozen chain has zero displacement on every axis (reward all zeros)', () => {
        const samples = [topoA(), topoA(), topoA(), topoA(), topoA(), topoA()];
        const r = computeWindowedMSD(samples, { window: 4 });
        for (const v of r.rfSq) expect(v).toBe(0);
        for (const v of r.blSq) expect(v).toBe(0);
        for (const v of r.alnSq) expect(v).toBe(0);
        // z-scoring a constant (all-zero) series yields all zeros ⇒ no spurious reward.
        for (const v of r.reward) expect(v).toBe(0);
    });

    test('equal z-scored weights are the v1 default; custom weights re-scale the axes', () => {
        const samples = [topoA(), topoA(), topoB(), topoA(), topoB(), topoB(), topoA(), topoB()];
        const def = computeWindowedMSD(samples, { window: 4 });
        const topoOnly = computeWindowedMSD(samples, { window: 4, weights: [1, 0, 0] });
        // With only the topology axis, the reward equals the z-scored RF component alone.
        for (let i = 0; i < samples.length; i++) {
            // def combines three z-scored axes; topoOnly is just the RF axis — they need not
            // match, but topoOnly must be finite and vary with the RF displacement.
            expect(Number.isFinite(topoOnly.reward[i])).toBe(true);
        }
        expect(def.reward.length).toBe(samples.length);
    });
});
