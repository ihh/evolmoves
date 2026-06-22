/**
 * Serializable codec for {@link TKF92Params} — used to transport model
 * parameters across a `worker_threads` / process boundary (the rung-parallel
 * replica ladder, #21; see `ts/replica-worker-pool.ts`).
 *
 * Why a codec is needed: `TKF92Params.sub` is a {@link RateMatrix} **class
 * instance** whose `AlphabetMapping.observedSym` is a *function*.  Functions
 * are not structured-cloneable (`postMessage` throws `DataCloneError`) and are
 * dropped by `JSON.stringify`, so the live object cannot cross a thread/process
 * boundary.  This module reduces a `RateMatrix` to a plain JSON-safe spec and
 * rebuilds an equivalent live instance on the far side.
 *
 * Supported matrix kinds: {@link DenseRateMatrix} and {@link BlockyRateMatrix}
 * (site-class mixtures).  Both are reconstructed purely from the public
 * `RateMatrix` interface (`getMatrix`/`getEqmProbs`/`getConnectedComponents`/
 * `getAlphabetMapping`) plus the constructors, so no private state is touched.
 *
 * Round-trip guarantee (validated in `ts/__tests__/tkf-params-codec.test.ts`):
 * `deserialize(serialize(p))` produces a matrix with bit-identical `getMatrix()`
 * and `getEqmProbs()`, hence identical `exp(t)` for every `t`.  The diagonal is
 * recomputed via `setNegativeDiagonal()` on rebuild rather than trusted from the
 * wire, so a generator is always valid.
 */
import { Real } from './mathutil';
import * as math from 'mathjs';
import { Alphabet, createDummyAlphabetMapping } from './sequence';
import {
    RateMatrix, DenseRateMatrix, BlockyRateMatrix,
} from './submat';
import { TKF92Params, TKF92IndelParams } from './tkf';

/** Plain-data spec for a {@link DenseRateMatrix}: the off-diagonal rates plus
 *  the equilibrium distribution, over an identity (observed = augmented)
 *  alphabet.  The diagonal is recomputed on rebuild. */
export interface DenseRateMatrixSpec {
    kind: 'dense';
    /** The observed alphabet (single-character symbols). */
    alphabet: string[];
    /** Full rate matrix (size × size); the diagonal is ignored on rebuild
     *  and recomputed as the negative off-diagonal row sum. */
    matrix: Real[][];
    /** Equilibrium probabilities (length = alphabet.length). */
    eqmProbs: Real[];
}

/** Plain-data spec for a {@link BlockyRateMatrix}: one Dense spec per mixture
 *  component plus the component weights. */
export interface BlockyRateMatrixSpec {
    kind: 'blocky';
    blocks: DenseRateMatrixSpec[];
    weights: Real[];
}

export type RateMatrixSpec = DenseRateMatrixSpec | BlockyRateMatrixSpec;

/** Plain-data spec for a full {@link TKF92Params}: the indel block and the
 *  temperatures are already JSON-safe; only `sub` needs the matrix codec. */
export interface TKF92ParamsSpec {
    sub: RateMatrixSpec;
    indel: TKF92IndelParams;
    temperatureSub?: Real;
    temperatureIndel?: Real;
    temperature?: Real;
}

/** Convert a `math.Matrix` to a plain `number[][]` (densifies sparse). */
function matrixToArray(m: math.Matrix): Real[][] {
    return m.toArray() as Real[][];
}

/** Serialize a standalone {@link DenseRateMatrix} to a {@link DenseRateMatrixSpec}.
 *  Requires an identity alphabet mapping (observed = augmented), which is the
 *  case for every Dense built by `denseRateMatrixFromJSON` and for the per-block
 *  Dense inside a Blocky.  Throws on a non-identity mapping (unsupported). */
function serializeDense(m: DenseRateMatrix): DenseRateMatrixSpec {
    const mapping = m.getAlphabetMapping();
    if (mapping.observedAlph.length !== mapping.augmentedAlph.length) {
        throw new Error(
            'serializeRateMatrix: Dense matrix with a non-identity alphabet '
            + 'mapping (|observed| != |augmented|) is not supported by the codec');
    }
    return {
        kind: 'dense',
        alphabet: [...mapping.observedAlph],
        matrix: matrixToArray(m.getMatrix()),
        eqmProbs: m.getEqmProbs(),
    };
}

/** Rebuild a {@link DenseRateMatrix} from a {@link DenseRateMatrixSpec}. */
function deserializeDense(spec: DenseRateMatrixSpec): DenseRateMatrix {
    const alphabet: Alphabet = [...spec.alphabet];
    const mapping = createDummyAlphabetMapping(alphabet);
    const dense = new DenseRateMatrix(mapping, spec.eqmProbs);
    const size = alphabet.length;
    for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
            if (i !== j) dense.setRate(i, j, spec.matrix[i][j]);
        }
    }
    // Recompute the diagonal from the off-diagonal rates rather than trusting
    // the wire value — guarantees a valid generator (rows sum to 0).
    dense.setNegativeDiagonal();
    return dense;
}

/** Serialize a {@link BlockyRateMatrix} to a {@link BlockyRateMatrixSpec}.
 *  Reconstructs each block + its weight from the public interface, working
 *  CLASS BY CLASS: each diagonal A×A block comes straight from
 *  `getBlocks()` (the sparse-preserving per-block view — never the dense
 *  augmented (C·A)² matrix), and each component's weight is the sum of its
 *  slice of the (weighted) equilibrium vector. */
function serializeBlocky(m: BlockyRateMatrix): BlockyRateMatrixSpec {
    const components = m.getConnectedComponents();
    const blockMatrices = m.getBlocks().map(matrixToArray); // per-block A×A, no (C·A)² assembly
    const fullEqm = m.getEqmProbs();
    const alphabet = [...m.getAlphabetMapping().observedAlph];
    const blocks: DenseRateMatrixSpec[] = [];
    const weights: Real[] = [];
    // getConnectedComponents() lists the blocks in block order, so component b
    // corresponds to block matrix b.
    for (let b = 0; b < components.length; b++) {
        const comp = components[b];
        const bs = comp.length;
        // The combined eqm stores weight_b * blockEqm[i]; a block's eqm sums
        // to 1, so the slice sum recovers the weight.
        let weight = 0;
        for (const g of comp) weight += fullEqm[g];
        weights.push(weight);
        const blockEqm: Real[] = new Array(bs);
        for (let i = 0; i < bs; i++) {
            blockEqm[i] = weight > 0 ? fullEqm[comp[i]] / weight : 1 / bs;
        }
        blocks.push({ kind: 'dense', alphabet, matrix: blockMatrices[b], eqmProbs: blockEqm });
    }
    return { kind: 'blocky', blocks, weights };
}

/** Serialize any supported {@link RateMatrix} to a plain {@link RateMatrixSpec}. */
export function serializeRateMatrix(m: RateMatrix): RateMatrixSpec {
    if (m instanceof DenseRateMatrix) return serializeDense(m);
    if (m instanceof BlockyRateMatrix) return serializeBlocky(m);
    throw new Error(
        `serializeRateMatrix: unsupported RateMatrix subtype `
        + `(${(m as object)?.constructor?.name ?? typeof m}); only DenseRateMatrix `
        + `and BlockyRateMatrix can cross a worker boundary`);
}

/** Rebuild a live {@link RateMatrix} from a {@link RateMatrixSpec}. */
export function deserializeRateMatrix(spec: RateMatrixSpec): RateMatrix {
    if (spec.kind === 'dense') return deserializeDense(spec);
    if (spec.kind === 'blocky') {
        return new BlockyRateMatrix(spec.blocks.map(deserializeDense), spec.weights);
    }
    throw new Error(`deserializeRateMatrix: unknown spec kind ${(spec as { kind: string }).kind}`);
}

/** Serialize a full {@link TKF92Params} (indel + temperatures pass through;
 *  the substitution matrix uses the codec). */
export function serializeTKF92Params(p: TKF92Params): TKF92ParamsSpec {
    return {
        sub: serializeRateMatrix(p.sub),
        indel: { ...p.indel },
        temperatureSub: p.temperatureSub,
        temperatureIndel: p.temperatureIndel,
        temperature: p.temperature,
    };
}

/** Rebuild a live {@link TKF92Params} from a {@link TKF92ParamsSpec}. */
export function deserializeTKF92Params(spec: TKF92ParamsSpec): TKF92Params {
    return {
        sub: deserializeRateMatrix(spec.sub),
        indel: { ...spec.indel },
        temperatureSub: spec.temperatureSub,
        temperatureIndel: spec.temperatureIndel,
        temperature: spec.temperature,
    };
}
