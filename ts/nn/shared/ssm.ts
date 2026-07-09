/**
 * Bidirectional selective state-space (Mamba) row encoder for the neural attachment proposal
 * (`\secref{nnssm}`, v-next, Ian 2026-07-04: "a mamba selectssm (bidirectional) on each alignment row").
 *
 * Each LEAF's UNGAPPED one-hot residue sequence (`history.seqs`, `SymIndex[]`) is encoded by a bidirectional
 * selective SSM (Gu & Dao 2023) into a fixed-dim embedding; a subtree's embedding is the ORDER-FREE mean over
 * its leaf set.  The pruned-subtree (x) embedding augments the attention QUERY; the candidate-region embedding
 * augments the KEY (`ts/nn-features.ts`).  The residual it feeds rides the MTM selection, so it is DB-safe for
 * ANY parameters by the Extension-I firewall — PROVIDED it is a canonical function of the history:
 *
 *   - the per-leaf embedding reads ONLY that leaf's residue array (no node id, no child order, no branch key);
 *   - the subtree aggregation is a MEAN over a SET, made bit-stable by sorting per-leaf embeddings by the
 *     RESIDUE STRING (a relabel-invariant key) before Float64 accumulation.
 *
 * That canonicality is the SOLE correctness gate (`nn-ssm-invariance.test.ts`); flux/DB is blind to a
 * selection-weight bug (memory `flux-db-blind-to-selection-potential`).
 *
 * v1: the projections are FIXED at a deterministic seed — a nonlinear SELECTIVE (input-dependent Δ,B,C)
 * random-feature encoder; only the attention read-out (W_Q,W_K) is trained.  End-to-end training of the
 * projections is a named deferral.  Everything is real-space CPU TS; A<0 ⇒ Ā∈(0,1] contraction ⇒ bounded
 * state, no log-space needed.
 *
 * THE WILDCARD LANDMINE (adversarial-verified): `history.seqs` can carry ambiguity indices `sym >= Din`
 * (the observed-symbol convention `observedSym = sym % A`, `ts/sequence.ts`; `ts/msa.ts` wildcards; the RASER
 * leaf-broadcast landmine).  A RAW `sym` index into the projections would read out of bounds (`undefined →
 * NaN`) or a wrong row.  Every projection read folds `sym % Din` (the observedSym convention) FIRST.
 */
import { Real, RandomNumberGenerator, softplus, Util } from '../../mathutil';
import { seededRNG } from '../../rng';
import { stdNormal } from '../../timetree/birth-death';
import { SymIndex } from '../../sequence';
import { History } from '../../history';
import { Node } from '../../tree';

/** Master seed for the fixed random-feature projections (frozen source constant). */
export const SSM_SEED = 0x5A11;
/** Model width. */ export const SSM_DM = 4;
/** State dimension. */ export const SSM_N = 4;
/** Per-row embedding dim = 4·Dm = [yMeanF | yEndF | yMeanB | yEndB]. */ export const SSM_DE = 4 * SSM_DM;
/** Finite backstop for a state entry (never fires under the A<0 contraction). */ const H_MAX = 1e30;

/** One direction's fixed projections (row-major Float64Array).  `A = -exp(logA) < 0` by construction. */
export interface SSMParams {
    Win: Float64Array; WDelta: Float64Array; WB: Float64Array; WC: Float64Array;
    bDelta: Float64Array; logA: Float64Array; D: Float64Array;
    Dm: number; N: number; Din: number;
}
/** Forward + backward params + the input/embedding dims. */
export interface BiSSMParams { fwd: SSMParams; bwd: SSMParams; Din: number; De: number; }

/** Deterministic per-direction projections.  Draws consume `rng` in a FIXED order (Win, WΔ, WB, WC — the rest
 *  are rng-free) so the byte layout is reproducible.  Glorot `1/Din` scaling keeps u,B,C unit-variance
 *  regardless of alphabet.  `bΔ = log(e-1)` (softplus(bΔ)≈1, Mamba dt-bias); `logA[c,n]=log(n+1)` (S4D-real
 *  A=−(n+1)); `D=1` (unit skip).  Throws (init-time only — a bad param is a generation bug) if any A is
 *  non-finite or ≥0, or any projection entry is non-finite. */
export function initSSMParams(rng: RandomNumberGenerator, Din: number): SSMParams {
    if (!Number.isInteger(Din) || Din < 1) throw new Error(`initSSMParams: Din must be a positive integer, got ${Din}`);
    const Dm = SSM_DM, N = SSM_N;
    const draw = (len: number, v: number): Float64Array => {
        const a = new Float64Array(len); const sd = Math.sqrt(v);
        for (let i = 0; i < len; i++) a[i] = stdNormal(rng) * sd;
        return a;
    };
    const Win = draw(Dm * Din, 1 / Din);
    const WDelta = draw(Dm * Din, 1 / Din);
    const WB = draw(N * Din, 1 / Din);
    const WC = draw(N * Din, 1 / Din);
    const bDelta = new Float64Array(Dm).fill(Util.log(Util.expm1(1)));   // log(e-1) ⇒ softplus ≈ 1
    const logA = new Float64Array(Dm * N);
    for (let c = 0; c < Dm; c++) for (let n = 0; n < N; n++) logA[c * N + n] = Util.log(n + 1);
    const D = new Float64Array(Dm).fill(1);
    // Init asserts: A<0 finite (guarantees Ā∈(0,1] contraction); all projections finite.
    for (let c = 0; c < Dm; c++) for (let n = 0; n < N; n++) {
        const A = -Util.exp(logA[c * N + n]);
        if (!Number.isFinite(A) || A >= 0) throw new Error(`initSSMParams: A[${c},${n}]=${A} must be finite and <0`);
    }
    for (const [name, arr] of [['Win', Win], ['WDelta', WDelta], ['WB', WB], ['WC', WC], ['bDelta', bDelta], ['D', D]] as [string, Float64Array][])
        for (const v of arr) if (!Number.isFinite(v)) throw new Error(`initSSMParams: non-finite ${name} entry`);
    return { Win, WDelta, WB, WC, bDelta, logA, D, Dm, N, Din };
}

// Module-scope memo: the projections are frozen for the chain's life; never re-seed per call/candidate.
const biCache = new Map<string, BiSSMParams>();

/** Fixed-seeded bidirectional params, memoised per (seed, Din).  Draws Pfwd then Pbwd from ONE
 *  `seededRNG(seed)` stream (reproducible). */
export function initSelectiveSSM(Din: number, opts?: { seed?: number }): BiSSMParams {
    const seed = opts?.seed ?? SSM_SEED;
    const key = `${seed}:${Din}`;
    const cached = biCache.get(key);
    if (cached) return cached;
    const rng = seededRNG(seed);
    const fwd = initSSMParams(rng, Din);
    const bwd = initSSMParams(rng, Din);
    const p: BiSSMParams = { fwd, bwd, Din, De: SSM_DE };
    biCache.set(key, p);
    return p;
}

/** One directional selective-SSM pass over `s` (forward: t=0..L-1; backward: t=L-1..0).  Returns the
 *  per-channel output SUM over positions, the pass-ENDPOINT output, and L.  Reads only `s` + `P`.  Folds
 *  `sym % Din` (observedSym) so ambiguity indices never read out of bounds; throws on a negative/non-integer
 *  index (a data bug, per the project's "a throw is a bug signal" rule). */
export function ssmPass(s: SymIndex[], P: SSMParams, forward: boolean): { ySum: Float64Array; yLast: Float64Array; L: number } {
    const { Dm, N, Din } = P;
    const h = new Float64Array(Dm * N);
    const ySum = new Float64Array(Dm);
    const yLast = new Float64Array(Dm);
    const L = s.length;
    for (let step = 0; step < L; step++) {
        const t = forward ? step : (L - 1 - step);
        const raw = s[t];
        if (!Number.isInteger(raw) || raw < 0) throw new Error(`ssmPass: invalid SymIndex ${raw} at position ${t} (non-negative integer expected)`);
        const sym = raw % Din;                                   // observedSym fold (wildcard raw>=Din maps in)
        for (let c = 0; c < Dm; c++) {
            const uc = P.Win[c * Din + sym];
            let delta = softplus(P.WDelta[c * Din + sym] + P.bDelta[c]);
            if (delta < 0) delta = 0;                            // defensive floor (softplus ≥ 0)
            let yc = P.D[c] * uc;                                // skip term
            const cN = c * N;
            for (let n = 0; n < N; n++) {
                const A = -Util.exp(P.logA[cN + n]);             // < 0
                const Abar = Math.min(Util.exp(delta * A), 1);   // ∈ (0,1] (clamp rounding)
                const Bbar = delta * P.WB[n * Din + sym];
                let hnew = Abar * h[cN + n] + Bbar * uc;
                // Backstop: map any non-finite (incl. NaN — Math.sign(NaN) would leak NaN) to a finite bound.
                // Never fires under the A<0 contraction + one-hot input; a diagnostic, not silent corruption.
                if (!Number.isFinite(hnew)) hnew = (hnew < 0 ? -1 : 1) * H_MAX;
                h[cN + n] = hnew;
                yc += P.WC[n * Din + sym] * hnew;
            }
            ySum[c] += yc; yLast[c] = yc;
        }
    }
    return { ySum, yLast, L };
}

/** Per-leaf embedding `[yMeanF | yEndF | yMeanB | yEndB]` (length {@link SSM_DE}).  Deterministic function of
 *  the residue array + frozen params ONLY.  L=0 ⇒ ZERO_EMB (finite canonical default; leaves have L≥1). */
export function encodeRowSSM(s: SymIndex[], params: BiSSMParams): number[] {
    const Dm = params.fwd.Dm, De = params.De;
    const out = new Array<number>(De).fill(0);
    if (s.length === 0) return out;
    const f = ssmPass(s, params.fwd, true);
    const b = ssmPass(s, params.bwd, false);
    const L = f.L;
    for (let c = 0; c < Dm; c++) {
        out[c] = f.ySum[c] / L;
        out[Dm + c] = f.yLast[c];
        out[2 * Dm + c] = b.ySum[c] / L;
        out[3 * Dm + c] = b.yLast[c];
    }
    for (let k = 0; k < De; k++) if (!Number.isFinite(out[k])) out[k] = 0;   // boundary sanitiser (finite by construction)
    return out;
}

/** Lexicographic order over residue arrays — the relabel-invariant sort key for the bit-stable subtree mean. */
function seqCompare(a: SymIndex[], b: SymIndex[]): number {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] - b[i];
    return a.length - b.length;
}

/** Order-free, bit-stable subtree embedding: the MEAN of the leaf embeddings over `leafSet`, accumulated in
 *  RESIDUE-STRING-sorted order (a relabel-invariant key) so the Float64 sum is bit-identical under child-order
 *  permutation and leaf relabel — the canonical-invariance gate.  Empty leaf set ⇒ ZERO_EMB (cannot happen for
 *  a valid prune; guarded).  Reads ONLY `history.seqs` (ungapped) — never the gap-annotated MSA rows.
 *
 *  Cost note: the per-region residue-string sort is bounded/polynomial; a named optimisation (sort by a
 *  per-move precomputed ordinal, or memoise per-region embeddings) removes the O(L) comparison factor. */
export function encodeSubtreeSSM(
    history: History, leafSet: Set<Node>, params: BiSSMParams,
    /** Per-MOVE memo `Node → embedding` (a leaf's residue string is move-invariant, so it is encoded ONCE
     *  across the query subtree AND every candidate key subtree).  Fresh per move; the cached embedding is
     *  identical to the uncached one, so it never affects the canonical result. */
    rowCache?: Map<Node, number[]>,
): number[] {
    const De = params.De;
    const rows = [...leafSet].map(v => {
        const seq = history.seqs.get(v) ?? [];
        let emb = rowCache?.get(v);
        if (emb === undefined) { emb = encodeRowSSM(seq, params); rowCache?.set(v, emb); }
        return { seq, emb };
    });
    rows.sort((a, b) => seqCompare(a.seq, b.seq));
    const acc = new Float64Array(De);
    for (const r of rows) for (let k = 0; k < De; k++) acc[k] += r.emb[k];
    const n = rows.length || 1;
    const out = new Array<number>(De);
    for (let k = 0; k < De; k++) { const x = acc[k] / n; out[k] = Number.isFinite(x) ? x : 0; }
    return out;
}
