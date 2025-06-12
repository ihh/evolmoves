
import { LatentAlphabetMapping } from './sequence';

describe('LatentAlphabetMapping', () => {
  it('should create the correct augmented alphabet with latent states', () => {
    const alphabet = ['A', 'C', 'G', 'T'];
    const latentStates = 3;
    const mapping = new LatentAlphabetMapping(alphabet, latentStates);

    const expectedAugmentedAlphabet = [
      'A_L1', 'A_L2', 'A_L3',
      'C_L1', 'C_L2', 'C_L3',
      'G_L1', 'G_L2', 'G_L3',
      'T_L1', 'T_L2', 'T_L3',
    ];

    expect(mapping.observedAlph).toEqual(alphabet);
    expect(mapping.augmentedAlph).toEqual(expectedAugmentedAlphabet);
    expect(mapping.observedSym(0)).toBe(0); // Identity function test
  });
});