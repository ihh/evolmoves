import { Integer, Real } from './mathutil';
import { Node } from './tree';

// An AlphSym is an alphabet symbol
export type AlphSym = string;

// An Alphabet is an array of string labels (e.g., ['A', 'C', 'G', 'T'])
export type Alphabet = AlphSym[];

// A SymIndex is a nonnegative (0-based) integer representing a symbol in the Alphabet
export type SymIndex = Integer; // should satisfy 0 <= SymIndex < Alphabet.length

// A SymDistribution is a SymIndex-indexed array of numbers representing a probability distribution over an Alphabet
export type SymDistribution = Real[];

// A SymLogDistribution is a SymIndex-indexed array of numbers representing log-likelihoods for each symbol in an Alphabet
export type SymLogDistribution = Real[];

// A Sequence is an array of AlphSym values
export type Sequence = SymIndex[];

// A SeqPos is a nonnegative integer representing a 0-based position in a Sequence
export type SeqPos = Integer;

// A SeqLen is a nonnegative integer representing the length of a sequence
export type SeqLen = Integer;

// A NodeSeqMap maps integer Nodes to their associated Sequence
export type NodeSeqMap = Map<Node, Sequence>;

// A NodeSymMap maps integer Nodes to associated SymIndex values
export type NodeSymMap = Map<Node, SymIndex>;

// A SeqLenMap maps Nodes to their sequence lengths
export type SeqLenMap = Map<Node, SeqLen>;

// ObservedFunction is a function that maps symbols from an augmented alphabet to an observed alphabet
export type ObservedFunction = (sym: SymIndex) => SymIndex;

// A data structure to hold two Alphabets and an ObservedFunction
export interface AlphabetMapping {
  observedAlph: Alphabet;
  augmentedAlph: Alphabet;
  observedSym: ObservedFunction;
}

// Lookup the index of a symbol in an alphabet, or null if not found
export function lookupSymIndex(alphabet: Alphabet, sym: AlphSym): SymIndex | null {
  const idx = alphabet.indexOf(sym);
  return idx === -1 ? null : idx;
}

// Convert an array of symbols to a Sequence (array of SymIndex), or null if any symbol is not found
export function symbolsToSequence(alphabet: Alphabet, syms: AlphSym[]): Sequence | null {
  const seq: Sequence = [];
  for (const sym of syms) {
    const idx = lookupSymIndex(alphabet, sym);
    if (idx === null) return null;
    seq.push(idx);
  }
  return seq;
}

// Create a dummy AlphabetMapping for a fully observed Alphabet
export function createDummyAlphabetMapping(alphabet: Alphabet): AlphabetMapping {
  return {
    observedAlph: alphabet,
    augmentedAlph: alphabet,
    observedSym: (sym: SymIndex) => sym, // Identity function
  };
}

export type AugmentedSymMap = Map<SymIndex, SymIndex[]>;

export function invertObservedSym(observedSym: ObservedFunction, augmentedAlphSize: Integer): AugmentedSymMap {
  const invertedMap: AugmentedSymMap = new Map();
  for (let j = 0; j < augmentedAlphSize; j++) {
    const i = observedSym(j);
    if (!invertedMap.has(i)) {
      invertedMap.set(i, []);
    }
    invertedMap.get(i)!.push(j);
  }
  return invertedMap;
}

export class LatentAlphabetMapping implements AlphabetMapping {
  observedAlph: Alphabet;
  augmentedAlph: Alphabet;
  observedSym: ObservedFunction;

  constructor(alphabet: Alphabet, latentStates: Integer) {
    this.observedAlph = alphabet;
    this.augmentedAlph = this.generateAugmentedAlphabet(alphabet, latentStates);
    this.observedSym = (sym: SymIndex) => (sym % alphabet.length);
  }

  private generateAugmentedAlphabet(alphabet: Alphabet, latentStates: Integer): Alphabet {
    const augmentedAlph: Alphabet = [];
    for (let i = 0; i < latentStates; i++) {
      for (const sym of alphabet) {
        augmentedAlph.push(`${sym}${i+1}`);
      }
    }
    return augmentedAlph;
  }
}
