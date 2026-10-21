import { visitRatioIntervals } from './__test_helpers__/visit-ratio';
import { seededRNG } from '../rng';

function uniformTrajectory(length: number, block = 1): string[] {
    const rng = seededRNG(8171);
    const out: string[] = [];
    while (out.length < length) {
        const state = ['a', 'b', 'c'][Math.floor(rng() * 3)];
        for (let i = 0; i < block && out.length < length; i++) out.push(state);
    }
    return out;
}
const uniform = new Map([['a', 0], ['b', 0], ['c', 0]]);

test('visit-ratio intervals accept a uniform draw and reject a materially wrong target', () => {
    const trajectory = uniformTrajectory(30000);
    const rows = visitRatioIntervals(trajectory, uniform);
    expect(rows).toHaveLength(2);
    expect(rows.every(r => r.ciLo < 0 && r.ciHi > 0)).toBe(true);
    const wrong = visitRatioIntervals(trajectory, new Map([['a', Math.log(2)], ['b', 0], ['c', 0]]));
    expect(wrong.some(r => r.ciLo > 0 || r.ciHi < 0)).toBe(true);
});

test('serial persistence increases uncertainty and degenerate coverage fails closed', () => {
    const iid = visitRatioIntervals(uniformTrajectory(30000), uniform);
    const persistent = visitRatioIntervals(uniformTrajectory(30000, 20), uniform);
    expect(Math.min(...persistent.map(r => r.se))).toBeGreaterThan(2 * Math.max(...iid.map(r => r.se)));
    expect(() => visitRatioIntervals(Array(1000).fill('a'), uniform)).toThrow('at least two');
    expect(() => visitRatioIntervals(['a', 'b', 'c'], uniform)).toThrow('insufficient reference');
});
