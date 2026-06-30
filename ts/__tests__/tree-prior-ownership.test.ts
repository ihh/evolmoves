/**
 * F3.6: single-ownership of the tree (genealogy) prior — `validateTreePriorOwnership` prevents two
 * genealogy priors (e.g. a coalescent + MASCO) silently double-counting the tree prior.
 */
import { validateTreePriorOwnership, LogTargetTerm } from '../priors';
import { constantCoalescentTerm } from '../timetree/coalescent';

const dummy = (name: string, owns: boolean): LogTargetTerm => ({
  name, stateSchema: [], requiredConstraints: {}, operators: [],
  logProb: () => 0, sampleInitial: () => new Map(), ...(owns ? { ownsTreePrior: true } : {}),
});

describe('validateTreePriorOwnership', () => {
  test('one genealogy prior is fine; a non-owning term alongside it is fine', () => {
    expect(() => validateTreePriorOwnership([constantCoalescentTerm()])).not.toThrow();
    expect(() => validateTreePriorOwnership([constantCoalescentTerm(), dummy('subParams', false)])).not.toThrow();
    expect(() => validateTreePriorOwnership([])).not.toThrow();
  });

  test('two genealogy priors throw (no silent double-count)', () => {
    expect(() => validateTreePriorOwnership([constantCoalescentTerm(), constantCoalescentTerm()]))
      .toThrow(/multiple terms own the tree prior/);
    expect(() => validateTreePriorOwnership([constantCoalescentTerm(), dummy('masco', true)]))
      .toThrow(/constantCoalescent.*masco|masco.*constantCoalescent/);
  });

  test('constantCoalescentTerm declares ownsTreePrior', () => {
    expect(constantCoalescentTerm().ownsTreePrior).toBe(true);
  });
});
