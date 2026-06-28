/**
 * Loader for the bundled MixDom d3f1 model (`mixdom-d3f1.data.ts`, offline-converted from the
 * tkf-mixdom checkpoint by `scripts/mixdom-d3f1-export.py`).  Builds a {@link MixDomParams} with one
 * per-domain reversible substitution matrix `Q[a,b]=S[a,b]·π[b]` (RAW — NO unit-rate normalisation,
 * matching the JAX `build_Q_from_S_pi`).
 *
 * The bundled arrays are already in EvolMoves/PAML amino-acid order
 * (`ARNDCQEGHILKMFPSTWYV` = {@link MIXDOM_D3F1_ALPHABET}), so the per-domain `DenseRateMatrix`
 * composes directly with a protein `History` loaded under EvolMoves' standard protein alphabet —
 * no runtime npz dependency.
 */
import { DenseRateMatrix } from '../submat';
import { createDummyAlphabetMapping } from '../sequence';
import { MixDomParams, MixDomDomain } from '../substmodels/mixdom';
import { MIXDOM_D3F1_RAW } from './mixdom-d3f1.data';

/** The amino-acid order the bundled d3f1 substitution arrays are indexed in (EvolMoves/PAML). */
export const MIXDOM_D3F1_ALPHABET: string = MIXDOM_D3F1_RAW.alphabet;

/** Shape of the auto-generated `MIXDOM_D3F1_RAW` (and any compatible MixDom model export). */
export interface MixDomRawData {
  alphabet: string;
  nDom: number;
  nFrag: number;
  kappaMain: number;
  domWeights: readonly number[];
  domIns: readonly number[];
  domDel: readonly number[];
  domR: readonly number[];
  extMatrix: readonly (readonly (readonly number[])[])[];
  fragWeights: readonly (readonly number[])[];
  pi: readonly (readonly number[])[];
  sExch: readonly (readonly (readonly number[])[])[];
}

/** Build {@link MixDomParams} from a raw model export (PAML-ordered substitution arrays). */
export function mixDomParamsFromRaw(raw: MixDomRawData): MixDomParams {
  const alpha = raw.alphabet.split('');
  const mapping = createDummyAlphabetMapping(alpha);
  const A = alpha.length;
  const domains: MixDomDomain[] = [];
  for (let d = 0; d < raw.nDom; d++) {
    const pi = raw.pi[d], S = raw.sExch[d];
    const Q = new DenseRateMatrix(mapping, [...pi]);
    for (let a = 0; a < A; a++) for (let b = 0; b < A; b++) if (a !== b) Q.setRate(a, b, S[a][b] * pi[b]);
    Q.setNegativeDiagonal();
    domains.push({
      insRate: raw.domIns[d],
      delRate: raw.domDel[d],
      rateMatrix: Q,
      extMatrix: raw.extMatrix[d].map((row) => [...row]),
      fragDist: [...raw.fragWeights[d]],
    });
  }
  return { kappaMain: raw.kappaMain, domDist: [...raw.domWeights], domains };
}

/** Load the bundled plain-d3f1 MixDom model (`ndom=3, nfrag=1`). */
export function loadMixDomD3f1(): MixDomParams {
  return mixDomParamsFromRaw(MIXDOM_D3F1_RAW as unknown as MixDomRawData);
}
