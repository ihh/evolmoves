import { Real, Integer , Util } from './mathutil';
import * as math from 'mathjs';
import { reversibleExpWasm } from './wasm/submat-wasm';
import { piIllConditioned, desymEigenbasis } from './desym';
import { Alphabet, SymIndex, AlphabetMapping, validatePrefixCode } from './sequence';

/**
 * Resolve the alphabet from a model-JSON's `alphabet` field, supporting BOTH
 * the legacy single-character STRING form and the multi-character-token ARRAY
 * form (F2.3 codon models etc.).
 *
 * - A **string** (e.g. `"arndcqeghilkmfpstwyv"`) is split into single-character
 *   tokens — the historical behaviour, kept BYTE-IDENTICAL so every existing
 *   single-char model (lg.json, GTR DNA, LG+CK mixtures) loads and scores
 *   exactly as before.
 * - An **array** (e.g. `["TTT","TTC",…]`) is taken verbatim as a list of
 *   (possibly multi-character) tokens.  The array form is validated as a PREFIX
 *   CODE ({@link validatePrefixCode}) so the character→token parse is
 *   unambiguous; it throws on a non-prefix-code alphabet.
 *
 * The returned tokens are used both as the {@link Alphabet} and as the KEYS into
 * `rootprob` / `subrate`, so multi-char keys resolve identically to single-char
 * keys — the rest of the loader is agnostic to token width.
 */
export function alphabetFromModelJSON(alphabetField: unknown): Alphabet {
  if (typeof alphabetField === 'string') {
    return alphabetField.split('');   // legacy single-char path — byte-identical
  }
  if (Array.isArray(alphabetField)) {
    const alphabet: Alphabet = alphabetField.map((t) => {
      if (typeof t !== 'string') {
        throw new Error(
          `alphabetFromModelJSON: array-form 'alphabet' must contain only ` +
          `strings; got ${typeof t} (${JSON.stringify(t)}).`);
      }
      return t;
    });
    validatePrefixCode(alphabet);      // multi-char tokens must be a prefix code
    return alphabet;
  }
  throw new Error(
    `alphabetFromModelJSON: 'alphabet' must be a string (single-char tokens) ` +
    `or an array of token strings; got ${typeof alphabetField}.`);
}

/**
 * Interface for rate matrices used in evolutionary models.
 *
 * A rate matrix Q describes the instantaneous rates of change between
 * different states (e.g., DNA bases, amino acids) in continuous-time
 * Markov chains. The matrix exponentiation P(t) = exp(Qt) gives the
 * transition probabilities over time t.
 *
 * **Immutability contract (relied upon by caches).**  A `RateMatrix` MUST be
 * treated as immutable once it has been used for `exp()` or to score a
 * likelihood.  The construction-time setters (`DenseRateMatrix.setRate`,
 * `setEqmProb`, …) are for building the matrix *before* first use only.
 * Several caches key derived quantities on the matrix's content or identity and
 * assume it never changes afterward:
 *   - `TabulatedRateMatrix` precomputes `exp(Q·ℓ_k)` at all grid points in its
 *     constructor;
 *   - `makeTKFLogLikelihood`'s branch-exponential cache keys `exp(Q·ℓ)` by
 *     length ℓ alone, with the *closure's* fixed `params.sub` (i.e. this Q,
 *     including its π) as the implicit other half of the key — and the
 *     forthcoming persistent caches key explicitly on `paramsHash(Q)`.
 * Mutating a RateMatrix's rates or equilibrium frequencies after first use is
 * undefined behaviour: it silently desynchronises those caches.  To change the
 * model, construct a new `RateMatrix` (which is what `tkf92ParamsFromState`
 * does for sampled substitution parameters).
 */
export interface RateMatrix {
  getSize(): SymIndex;
  getConnectedComponents(): SymIndex[][];
  getAlphabetMapping(): AlphabetMapping;
  getMatrix(): math.Matrix;
  exp(time: Real): math.Matrix;
  /**
   * Per-block matrix exponentials: one dense `blockSize × blockSize` matrix per
   * connected component (substitution block), in component order.  A
   * single-class (irreducible) matrix returns `[exp(Q·t)]` (one block = the
   * whole matrix); a `BlockyRateMatrix` site-class mixture returns its `C`
   * per-block exponentials WITHOUT ever assembling the `(C·A)×(C·A)` augmented
   * matrix.  This is the sparse-preserving exponential the Felsenstein pruning
   * path consumes; `exp()` (the full augmented matrix) must never be used on the
   * hot per-branch/per-column loop for a mixture — see the block-diagonal note
   * on {@link BlockyRateMatrix}.
   */
  expBlocks(time: Real): math.Matrix[];
  /**
   * OPTIONAL fast path: per-block `ln(max(exp(Q·t)_ij, 0))` — the LOG-transition
   * matrices the Felsenstein pruning consumes directly, in the SAME block layout
   * as {@link expBlocks}.  Equivalent to `expBlocks(time).map(b => map(b, v =>
   * log(max(v, 0))))` but, where a reversible-`Q` WASM kernel is available,
   * computes the element-wise log inside Rust in ONE boundary crossing instead
   * of `blockSize²` scalar `det_ln` calls plus a mathjs `map` allocation.  The
   * result is bit-identical to the mathjs path (same `exp` bytes, same wasm
   * `libm` `ln`, same `max(·, 0)` clamp).  A `RateMatrix` that does not implement
   * it falls back to the mathjs elementwise-log; callers MUST handle `undefined`.
   */
  logExpBlocks?(time: Real): math.Matrix[];
  getEqmProbs(): Real[];
  /**
   * A single representative dense rate matrix over the OBSERVED alphabet
   * (size `A = getSize() / numComponents`), for consumers that need ONE `A×A`
   * generator instead of the full block structure — e.g. the warm-start aligner,
   * which scores pairwise alignments under a single `Q`.
   *
   * Single-block (irreducible) ⇒ the matrix itself.  A site-class mixture
   * ({@link BlockyRateMatrix}) ⇒ the class-weighted average `Σ_c w_c Q_c` with
   * class-marginal equilibrium `Σ_c w_c π_c`, where the class weight `w_c` is the
   * block's equilibrium mass.  This is a heuristic stand-in for algorithms that
   * take a single `Q`; it is NOT used in the likelihood, which retains the full
   * mixture.  Alphabet-agnostic — derived purely from the caller-supplied blocks
   * and weights, so it carries no protein/DNA-specific knowledge.
   */
  getRepresentativeDense(): DenseRateMatrix;

  /**
   * Number of site-class mixture components.  EVERY rate matrix is a mixture of
   * `getNumClasses() ≥ 1` classes: a non-mixture (irreducible) generator is the
   * degenerate `C=1` case — one class, weight 1, the matrix itself — exactly as
   * {@link expBlocks} already treats it as a single block.  A
   * {@link BlockyRateMatrix} returns its `C` diagonal blocks.  Consumers that
   * marginalise over site classes (e.g. the TKF-DP cap-2 paired Felsenstein) can
   * therefore accept ANY `RateMatrix` and need not special-case dense vs mixture.
   */
  getNumClasses(): number;
  /** Mixing weight `w_c` of class `c` (∈ (0,1], summing to 1 over classes); `1`
   *  for the single-class case. */
  getClassWeight(c: number): Real;
  /** The per-class generator `Q_c` as a {@link DenseRateMatrix}; the matrix itself
   *  for the single-class case. */
  getClassDense(c: number): DenseRateMatrix;
}

/**
 * Dense implementation of a rate matrix.
 * 
 * This class provides a straightforward implementation of a rate matrix
 * using a dense 2D array. It supports common operations like matrix
 * exponentiation for computing transition probabilities.
 */
export class DenseRateMatrix implements RateMatrix {
  private matrix: Real[][];
  private alphabetMapping: AlphabetMapping;
  private eqmProbs: Real[];

  /**
   * Creates a new dense rate matrix.
   *
   * @param alphabetMapping Mapping between observed and augmented alphabets
   * @param eqmProbs Optional equilibrium probabilities.  Omitting them yields a
   *   UNIFORM (maximum-entropy) default — a neutral, alphabet-agnostic placeholder
   *   for the incremental-construction idiom (`new DenseRateMatrix(map)` then
   *   `setRate`/`setProbs`) and for genuinely uniform models (e.g. JC69).  It is
   *   NOT a model-specific frequency: callers loading a real model MUST pass π
   *   (the model-loading boundary {@link denseRateMatrixFromJSON} requires it),
   *   so no protein/DNA-specific "knowledge" is ever injected here.
   */
  constructor(alphabetMapping: AlphabetMapping, eqmProbs?: Real[]) {
    this.alphabetMapping = alphabetMapping;
    const size = alphabetMapping.observedAlph.length;
    this.matrix = Array.from({ length: size }, () => Array(size).fill(0));
    this.eqmProbs = eqmProbs ? [...eqmProbs] : Array(size).fill(1 / size);
  }

  /**
   * Sets the rate from state i to state j.
   * 
   * @param i Source state index
   * @param j Target state index
   * @param value Rate value
   */
  setRate(i: SymIndex, j: SymIndex, value: Real): void {
    this.matrix[i][j] = value;
    this.invalidateExpCaches();  // matrix content changed → drop memoized exp(Q·t) + eig
  }

  /**
   * Sets the equilibrium probability for a specific state.
   * 
   * @param i State index
   * @param value Equilibrium probability
   */
  setProb(i: SymIndex, value: Real): void {
    this.eqmProbs[i] = value;
    this.invalidateExpCaches();  // π changed → eig (S = D^½ Q D^{-½}) is stale
  }

  /**
   * Sets all equilibrium probabilities at once.
   * 
   * @param probs Array of equilibrium probabilities
   * @throws Error if array length doesn't match matrix size
   */
  setProbs(probs: Real[]): void {
    if (probs.length !== this.eqmProbs.length) {
      throw new Error('setProbs: length mismatch');
    }
    for (let i = 0; i < probs.length; i++) {
      this.eqmProbs[i] = probs[i];
    }
    this.invalidateExpCaches();  // π changed → eig (S = D^½ Q D^{-½}) is stale
  }

  /**
   * Returns a copy of the equilibrium probabilities.
   * 
   * @returns Array of equilibrium probabilities
   */
  getEqmProbs(): Real[] {
    return [...this.eqmProbs];
  }

  /** {@inheritDoc RateMatrix.getRepresentativeDense} — an irreducible matrix is
   *  already its own `A×A` representative over the observed alphabet. */
  getRepresentativeDense(): DenseRateMatrix {
    return this;
  }

  /** {@inheritDoc RateMatrix.getNumClasses} — a dense generator is the `C=1` case. */
  getNumClasses(): number { return 1; }
  /** {@inheritDoc RateMatrix.getClassWeight} — the sole class carries all the mass. */
  getClassWeight(_c: number): Real { return 1; }
  /** {@inheritDoc RateMatrix.getClassDense} — the matrix is its own only class. */
  getClassDense(_c: number): DenseRateMatrix { return this; }

  /**
   * Adjusts diagonal elements so that each row sums to zero.
   * 
   * This is required for a valid rate matrix where the diagonal elements
   * represent the negative sum of all off-diagonal elements in each row.
   */
  setNegativeDiagonal(): void {
    for (let i = 0; i < this.matrix.length; i++) {
      const rowSum = this.matrix[i].reduce((sum, val) => sum + val, 0);
      this.matrix[i][i] = -rowSum;
    }
    this.invalidateExpCaches();  // matrix content changed → drop memoized exp(Q·t) + eig
  }

  /**
   * Computes the matrix exponential exp(Qt) for transition probabilities.
   * 
   * @param time The time parameter t
   * @returns The matrix exponential exp(Qt)
   */
  /** Per-instance memoization of exp(Q·t), keyed by t (FIFO-bounded).  Valid
   *  because the rate matrix is immutable after construction (the immutability
   *  contract above); the mutators clear it via `invalidateExpCaches`.  Alignment
   *  moves hold branch lengths fixed, so the SAME t recurs every move — this turns
   *  the dominant proposal-path cost (tkf.ts rebuilds the TKF92 emission matrix
   *  every move via `exp(Q·t)`, uncached, ~½ of MCMC wall time) into a Map lookup.
   *  All consumers — `joint`/`toArray`/blocky recombine — read the result, never
   *  mutate it. */
  private readonly expCache = new Map<Real, math.Matrix>();
  private static readonly EXP_CACHE_CAP = 8192;

  /** Per-instance memoization of the LOG-transition matrix `ln(max(exp(Q·t), 0))`,
   *  keyed by `t` (FIFO-bounded, same discipline + cap as {@link expCache}).  The
   *  Felsenstein path reads log-transitions, not raw exponentials, so caching the
   *  logged matrix directly avoids re-running the per-cell log (and, on the WASM
   *  fast path, the whole exp+log) when the same branch length recurs. */
  private readonly logExpCache = new Map<Real, math.Matrix>();

  /** Symmetric-eigendecomposition of a REVERSIBLE rate matrix, making the
   *  exp-cache MISSES cheap: `exp(Q·t) = V·diag(e^{λt})·Vinv` (n scalar exps +
   *  one raw n³ recombination) instead of a fresh `math.expm` (scaling-squaring +
   *  Padé + a matrix inverse) every time t changes.  For reversible Q (detailed
   *  balance π_i Q_ij = π_j Q_ji), `S = D^½ Q D^{-½}` (D = diag π) is symmetric →
   *  real eigendecomposition `S = U Λ Uᵀ`; then `V = D^{-½}U`, `Vinv = Uᵀ D^½`
   *  (= V⁻¹, since U is orthogonal).  Built lazily on the first `exp()` (Q and π
   *  are fixed by then per the immutability contract).  `eigReversible=false`
   *  records a non-reversible / ill-conditioned matrix that must fall back to
   *  `math.expm`.  Validated against `math.expm` to ~1e-14 on LG08; see
   *  `doc/archive/expm-diagonalization.md`.  NOT bit-identical to `math.expm` (a
   *  ULP-level shift); the eigendecomposition is the more accurate of the two. */
  private eig: { V: Real[][]; lam: Real[]; Vinv: Real[][] } | null = null;
  private eigReversible = false;
  private eigBuilt = false;
  /** Deterministic Rust/WASM `exp(Q·t)` for the reversible case (WASM-everywhere M1): replaces the
   *  cross-engine-NONDETERMINISTIC `math.eigs` (iterative QR).  `undefined` = not yet resolved;
   *  a `{expAt}` = the built Rust object (eig done once, cheap per-`t`); `null` = permanently ineligible
   *  (non-reversible Q or non-positive π ⇒ the `math.expm` fallback owns it).  A reversible-but-WASM-
   *  unavailable state is left `undefined` so it retries once the browser kernel finishes init. */
  private wasmExp: { expAt(t: number): number[][]; logExpAt(t: number): number[][] } | null | undefined = undefined;

  /** ⛔ STRUCTURALLY-ZERO GENERATOR SHORT-CIRCUIT — `exp(0·t) = I` EXACTLY, for every `t`.
   *
   *  `Q ≡ 0` is a *reachable production generator*: it is the +I (invariable-sites) class that
   *  {@link tkf92ParamsFromState}'s `buildZeroRateMatrix` folds into `params.sub` whenever
   *  `rates.pInv` is present (`\secref{subparam}`).  Routing it through the generic reversible
   *  eigensolve is both unnecessary and LOSSY: with `Q = 0` the symmetrised `S = 0`, so its
   *  eigen-reconstruction `P_sym` is exactly `I`, and the de-symmetrisation's final step
   *  `P_ii = (1/√π_i)·P_sym_ii·√π_i` becomes a `√π` multiply-divide ROUND-TRIP — which rounds to
   *  `1 − 2⁻⁵³` for every state whose `π_i` makes `(1/√π_i)·√π_i ≠ 1` in IEEE (3 of 20 for LG08:
   *  states 9, 10, 16).  The resulting `log`-diagonal `−1.11e-16` (instead of exactly `0`) is
   *  t-INDEPENDENT — it is a property of `π`, not of the branch length — and it enters the
   *  invariable class's CLV at every node of every column, so the `p_inv`-weighted `logSumExp`
   *  carries ~1e-16..1e-15 of pure noise that occasionally crosses a representable boundary.
   *  That was the whole of the native-vs-TS `+I` divergence (1 ULP at |logL| ≈ 70, healing on the
   *  next accepted topology move); the Rust engine never had it, because
   *  `PeelSpec::block_rev(PeelBlock::Invariant)` returns `None` and both the target peel
   *  (`build_felsenstein_params_spec`) and the carried-CLV scorer (`mixture_logexp_blockdiag`)
   *  write the EXACT identity instead.  See `doc/findings/invariant-class-zero-generator-expm-2026-10-31.md`.
   *
   *  Keyed on the matrix's STRUCTURE (every entry exactly 0 — `-0 === 0`, so the `-0` diagonal
   *  `setNegativeDiagonal` writes is covered), NOT on `pInv > 0`: TS inserts the zero block
   *  whenever the `rates.pInv` SLOT is present while Rust's `MixtureCfg::blocks()` inserts it only
   *  when the VALUE is positive, so a value-keyed guard would miss the pre-`sampleInitial` window.
   *  Never an approximation — `exp(0·t) = I` is exact mathematics with no modelling content, so
   *  this is the exact value for ANY all-zero generator, not just the +I class. */
  private zeroGen: boolean | undefined = undefined;
  /** Memoized exact `exp(0·t) = I` / `ln I` (t-INDEPENDENT ⇒ one object serves every `t`). */
  private zeroExpMemo: math.Matrix | undefined = undefined;
  private zeroLogExpMemo: math.Matrix | undefined = undefined;

  /** True iff every entry of `Q` is exactly zero (see {@link zeroGen}). */
  private isZeroGenerator(): boolean {
    if (this.zeroGen !== undefined) return this.zeroGen;
    let z = true;
    outer: for (const row of this.matrix) {
      for (const v of row) if (v !== 0) { z = false; break outer; }
    }
    this.zeroGen = z;
    return z;
  }

  /** Drop every exp-derived cache.  Called by all content mutators (`setRate`,
   *  `setProb`, `setProbs`, `setNegativeDiagonal`).  Both caches depend on the
   *  matrix content; the eigendecomposition additionally depends on π (via D),
   *  so equilibrium-probability changes must invalidate it too. */
  private invalidateExpCaches(): void {
    this.expCache.clear();
    this.logExpCache.clear();
    this.eig = null;
    this.eigReversible = false;
    this.eigBuilt = false;
    this.wasmExp = undefined;
    this.zeroGen = undefined;        // structure changed → re-test for the all-zero generator
    this.zeroExpMemo = undefined;
    this.zeroLogExpMemo = undefined;
  }

  /** Lazily build the deterministic Rust/WASM reversible `exp(Q·t)` object, or return null so `exp()`
   *  falls back to the mathjs path.  Ineligible (⇒ cached null) when π has
   *  a non-positive/non-finite entry, or Q is not reversible w.r.t. π (`S=D^½QD^{-½}` asymmetric > 1e-9 —
   *  the same gate as {@link ensureEig}).  Reversible-but-WASM-unavailable is NOT cached, so it retries
   *  after the browser kernel finishes initialising. */
  private ensureWasmExp(): { expAt(t: number): number[][]; logExpAt(t: number): number[][] } | null {
    if (this.wasmExp !== undefined) return this.wasmExp;
    const n = this.matrix.length;
    const pi = this.eqmProbs;
    for (let i = 0; i < n; i++) if (!(pi[i] > 0) || !Number.isFinite(pi[i])) { this.wasmExp = null; return null; }
    const sq = pi.map(p => Math.sqrt(p));
    let asym = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      asym = Math.max(asym, Math.abs(this.matrix[i][j] * sq[i] / sq[j] - this.matrix[j][i] * sq[j] / sq[i]));
    }
    if (!(asym < 1e-9)) { this.wasmExp = null; return null; }   // non-reversible ⇒ math.expm owns it
    // NB no `piIllConditioned` gate here, deliberately: the Rust `ReversibleExp` this builds owns
    // that guard itself (`numerics/desym.rs PI_COND_FLOOR`) and switches to Padé-on-Q internally,
    // so an ill-conditioned π still gets a correct `exp(Q·t)` over wasm.  The sibling gate in
    // `ensureEig` exists because the mathjs FALLBACK has no such internal guard.
    const we = reversibleExpWasm(this.matrix, this.eqmProbs);
    if (we) { this.wasmExp = we; return we; }
    return null;   // WASM unavailable — leave undefined to retry post-init
  }

  /** Lazily build the symmetric eigendecomposition if Q is reversible.  Idempotent
   *  (guarded by `eigBuilt`).  On any failure — non-positive π,
   *  asymmetry above 1e-9, `math.eigs` throwing, or an unexpected decomposition
   *  shape — leaves `eigReversible=false` so `exp()` uses the `math.expm`
   *  fallback. */
  private ensureEig(): void {
    if (this.eigBuilt) return;
    this.eigBuilt = true;
    const n = this.matrix.length;
    const pi = this.eqmProbs;
    for (let i = 0; i < n; i++) {
      if (!(pi[i] > 0) || !Number.isFinite(pi[i])) return;  // D^{±½} undefined → fall back
    }
    // ILL-CONDITIONED π (task #189, guarded via the shared `ts/desym.ts` predicate): the
    // de-symmetrisation `V = D^{-½}U` below amplifies the eigensolve's fixed ABSOLUTE round-off by
    // `1/√π_min`, which at the measured π_min = 3.3e-61 returns `exp(Q·t)` entries of 8.4e13 — not
    // probabilities — and a POSITIVE log-likelihood.  Declining to build the eigendecomposition
    // leaves `eigReversible = false`, so `expMathjs` falls through to `math.expm` — a Padé on Q
    // directly, which is MEASURED ~1e-15 relatively accurate at every π_min (the same route the
    // Rust `ReversibleExp` takes on this branch).  `π_i > 0` is NOT this test: 3.3e-61 is > 0.
    if (piIllConditioned(pi)) return;
    const sq = pi.map(p => Math.sqrt(p));
    // S = D^½ Q D^{-½}; symmetric iff Q is reversible w.r.t. π.
    const S: Real[][] = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => this.matrix[i][j] * sq[i] / sq[j]));
    let asym = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) asym = Math.max(asym, Math.abs(S[i][j] - S[j][i]));
    }
    if (!(asym < 1e-9)) return;  // not reversible → fall back to math.expm
    // Force exact symmetry so math.eigs takes its real-symmetric path.
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const m = 0.5 * (S[i][j] + S[j][i]);
        S[i][j] = m; S[j][i] = m;
      }
    }
    let decomp: any;
    try {
      decomp = math.eigs(S);
    } catch {
      return;  // numerical failure → fall back
    }
    const evs: any = decomp?.eigenvectors;
    if (!Array.isArray(evs) || evs.length !== n) return;  // unexpected shape → fall back
    const lam: Real[] = new Array(n);
    const U: Real[][] = Array.from({ length: n }, () => Array(n).fill(0));
    for (let k = 0; k < n; k++) {
      const val = evs[k].value;
      lam[k] = typeof val === 'number' ? val : val.re;          // symmetric → real
      const vec = evs[k].vector;
      const arr = Array.isArray(vec) ? vec : (vec as any).toArray();
      for (let i = 0; i < n; i++) U[i][k] = typeof arr[i] === 'number' ? arr[i] : arr[i].re;
    }
    // V = D^{-½}U, Vinv = Uᵀ D^½ (= V⁻¹ because U is orthogonal) — the `√π` arithmetic lives in
    // `ts/desym.ts` (task #190 stage 2), the one place it is written in this tier.
    const { V, Vinv } = desymEigenbasis(U, sq, n);
    this.eig = { V, lam, Vinv };
    this.eigReversible = true;
  }

  exp(time: Real): math.Matrix {
    // `Q ≡ 0` ⇒ exp(0·t) = I EXACTLY, for every t (see `zeroGen`).  Must be covered here as well as
    // in `logExpBlocks`: the carried-CLV attachment scorer reads `expBlocks()` + `Util.log`
    // (ts/carried-clv.ts `logExpMatrixBlocks`), NOT the reversible-WASM `logExpBlocks`.
    if (this.isZeroGenerator()) {
      if (this.zeroExpMemo === undefined) {
        const n = this.matrix.length;
        this.zeroExpMemo = math.matrix(
          Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))));
      }
      return this.zeroExpMemo;
    }
    const hit = this.expCache.get(time);
    if (hit !== undefined) return hit;
    // Deterministic Rust/WASM reversible exp(Q·t) when eligible (WASM-everywhere M1); else the mathjs
    // path (nondeterministic math.eigs / math.expm), kept as the fallback + readable oracle.
    const we = this.ensureWasmExp();
    const result = we ? math.matrix(we.expAt(time)) : this.expMathjs(time);
    if (this.expCache.size >= DenseRateMatrix.EXP_CACHE_CAP) {
      this.expCache.delete(this.expCache.keys().next().value as Real);  // FIFO evict oldest
    }
    this.expCache.set(time, result);
    return result;
  }

  /** The TypeScript `exp(Q·t)`: symmetric-eig recombination for reversible Q, else `math.expm`.  The
   *  fallback when the Rust/WASM reversible exp is unavailable; NOT cross-engine deterministic. */
  private expMathjs(time: Real): math.Matrix {
    this.ensureEig();
    if (this.eigReversible && this.eig) {
      // exp(Q·t) = V·diag(e^{λt})·Vinv, accumulated in i,k,j order so the inner
      // loop streams a row of Vinv and writes a row of R contiguously.
      const { V, lam, Vinv } = this.eig;
      const n = lam.length;
      const d: Real[] = new Array(n);
      for (let k = 0; k < n; k++) d[k] = Util.exp(lam[k] * time);
      const R: Real[][] = Array.from({ length: n }, () => new Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        const Vi = V[i];
        const Ri = R[i];
        for (let k = 0; k < n; k++) {
          const vik = Vi[k] * d[k];
          if (vik === 0) continue;
          const Vk = Vinv[k];
          for (let j = 0; j < n; j++) Ri[j] += vik * Vk[j];
        }
      }
      return math.matrix(R);
    }
    const mathMatrix = math.matrix(this.matrix);
    const scaledMatrix = math.multiply(mathMatrix, time) as math.Matrix;
    return math.expm(scaledMatrix);
  }

  /** Single-class: the one block IS the whole matrix. */
  expBlocks(time: Real): math.Matrix[] {
    return [this.exp(time)];
  }

  /** Single-class LOG-transition block `ln(max(exp(Q·t), 0))`.  On the reversible
   *  WASM fast path the element-wise log is computed inside Rust (one boundary
   *  crossing); otherwise it falls back to the mathjs elementwise-log of
   *  `exp(time)` — the SAME expression the Felsenstein path used inline, so the
   *  result is bit-identical either way (the WASM path logs the same `exp` bytes
   *  with the same wasm `libm` `ln`, clamped by `max(·, 0)`). */
  logExpBlocks(time: Real): math.Matrix[] {
    // `Q ≡ 0` ⇒ ln exp(0·t) = {0 on the diagonal, −∞ off}, EXACTLY, for every t (see `zeroGen`).
    if (this.isZeroGenerator()) {
      if (this.zeroLogExpMemo === undefined) {
        const n = this.matrix.length;
        this.zeroLogExpMemo = math.matrix(
          Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 0 : -Infinity))));
      }
      return [this.zeroLogExpMemo];
    }
    const hit = this.logExpCache.get(time);
    if (hit !== undefined) return [hit];
    const we = this.ensureWasmExp();
    const result = we
      ? math.matrix(we.logExpAt(time))
      : (math.map(this.exp(time), (v) => Util.log(Math.max(v, 0))) as math.Matrix);
    if (this.logExpCache.size >= DenseRateMatrix.EXP_CACHE_CAP) {
      this.logExpCache.delete(this.logExpCache.keys().next().value as Real);  // FIFO evict oldest
    }
    this.logExpCache.set(time, result);
    return [result];
  }

  /** Test/diagnostic accessor: does `exp(t)` use the symmetric-eigendecomposition
   *  fast path (reversible Q), or fall back to `math.expm`?  Triggers the lazy
   *  `ensureEig()` build.  Does not affect the numerical result; exposed for the
   *  parity/precision tests and tier telemetry. */
  usesEigendecomp(): boolean {
    this.ensureEig();
    return this.eigReversible;
  }

  /**
   * Computes the joint distribution matrix P(i,j|t) = π[i] * exp(Qt)[i,j].
   * 
   * This gives the probability of observing state j at time t given that
   * the process started in state i, weighted by the equilibrium probability π[i].
   * 
   * @param t The time parameter
   * @returns The joint distribution matrix
   */
  joint(t: Real): math.Matrix {
    const eqmProbs = this.getEqmProbs();
    const expMatrix = this.exp(t);
    const jointMatrix = math.zeros(this.matrix.length, this.matrix.length) as math.Matrix;

    for (let i = 0; i < this.matrix.length; i++) {
      for (let j = 0; j < this.matrix.length; j++) {
        jointMatrix.set([i, j], eqmProbs[i] * expMatrix.get([i, j]));
      }
    }
    return jointMatrix;
  }

  /**
   * Returns the rate matrix as a math.Matrix object.
   * 
   * @returns The rate matrix
   */
  getMatrix(): math.Matrix {
    return math.matrix(this.matrix);
  }

  /**
   * Returns the size (number of states) of the rate matrix.
   * 
   * @returns The matrix size
   */
  getSize(): SymIndex {
    return this.matrix.length;
  }

  /**
   * Returns the connected components of the rate matrix.
   * 
   * For a dense rate matrix, this typically returns a single component
   * containing all states, assuming the matrix is irreducible.
   * 
   * @returns Array of connected components, each containing state indices
   */
  getConnectedComponents(): SymIndex[][] {
    return [Array.from({ length: this.matrix.length }, (_, i) => i)];
  }

  /**
   * Returns the alphabet mapping associated with this rate matrix.
   * 
   * @returns The alphabet mapping
   */
  getAlphabetMapping(): AlphabetMapping {
    return this.alphabetMapping;
  }
}

export class BlockyRateMatrix implements RateMatrix {
  private denseMatrices: DenseRateMatrix[];
  private alphabetMapping: AlphabetMapping;
  private eqmProbs: Real[];

  constructor(denseMatrices: DenseRateMatrix[], weights: Real[]) {
    if (denseMatrices.length === 0) {
      throw new Error('BlockyRateMatrix requires at least one DenseRateMatrix.');
    }
    if (denseMatrices.length !== weights.length) {
      throw new Error('BlockyRateMatrix: weights must match number of blocks.');
    }
    const observedAlphabet = denseMatrices[0].getAlphabetMapping().observedAlph;
    const blockSize = denseMatrices[0].getSize();
    const areAlphabetsEqual = (a1: Alphabet, a2: Alphabet) =>
      a1.length === a2.length && a1.every((sym, index) => sym === a2[index]);
    for (const matrix of denseMatrices) {
      if (!areAlphabetsEqual(matrix.getAlphabetMapping().observedAlph, observedAlphabet)) {
        throw new Error('All DenseRateMatrix instances must have the same observed alphabet.');
      }
      if (matrix.getSize() !== blockSize) {
        throw new Error('All DenseRateMatrix instances must have the same size.');
      }
    }
    this.denseMatrices = denseMatrices;
    // Create augmented alphabet
    const augmentedAlph = denseMatrices.flatMap((matrix, index) =>
      matrix.getAlphabetMapping().augmentedAlph.map(symbol => `${symbol}${index + 1}`)
    );
    this.alphabetMapping = {
      observedAlph: observedAlphabet,
      augmentedAlph: augmentedAlph,
      observedSym: (sym: SymIndex) => {
        const blockIndex = Math.floor(sym / blockSize);
        const localIndex = sym % blockSize;
        return denseMatrices[blockIndex].getAlphabetMapping().observedSym(localIndex);
      }
    };
    // Compute weighted eqmProbs
    this.eqmProbs = [];
    for (let b = 0; b < denseMatrices.length; b++) {
      const blockEqm = denseMatrices[b].getEqmProbs();
      for (let i = 0; i < blockEqm.length; i++) {
        this.eqmProbs.push(weights[b] * blockEqm[i]);
      }
    }
  }

  getEqmProbs(): Real[] {
    return [...this.eqmProbs];
  }

  /** Number of mixture classes (diagonal blocks). */
  getNumClasses(): number { return this.denseMatrices.length; }

  /** Mixing weight `w_c` of class `c` — the block's equilibrium mass
   *  (`Σ_i eqmProbs[c·A+i]`, since `eqmProbs[c·A+i] = w_c·π_c(i)` and `Σ_i π_c(i)=1`). */
  getClassWeight(c: number): Real {
    const A = this.denseMatrices[0].getSize();
    let w = 0; for (let i = 0; i < A; i++) w += this.eqmProbs[c * A + i];
    return w;
  }

  /** The per-class generator as a {@link DenseRateMatrix}: its `getMatrix()` is the
   *  within-class `Q_c`, its `getEqmProbs()` the within-class equilibrium `π_c`.
   *  The seam the mixture Holmes–Rubin E-step (\secref{subparamgibbsmix}) iterates. */
  getClassDense(c: number): DenseRateMatrix { return this.denseMatrices[c]; }

  /** {@inheritDoc RateMatrix.getRepresentativeDense} — the class-weighted
   *  average generator `Σ_c w_c Q_c` with class-marginal equilibrium
   *  `Σ_c w_c π_c`.  Class weights are recovered from the stored joint
   *  equilibrium (`eqmProbs[c·A + i] = w_c · π_c(i)`, so `w_c = Σ_i eqmProbs[c·A+i]`
   *  and `π_avg(a) = Σ_c eqmProbs[c·A+a]`), making the result a pure function of
   *  the caller-supplied blocks + weights — no alphabet-specific knowledge. */
  getRepresentativeDense(): DenseRateMatrix {
    const A = this.denseMatrices[0].getSize();
    const C = this.denseMatrices.length;
    // Class weight w_c = the block's equilibrium mass (Σ_i w_c·π_c(i) = w_c).
    const w: Real[] = new Array(C).fill(0);
    for (let c = 0; c < C; c++)
      for (let i = 0; i < A; i++) w[c] += this.eqmProbs[c * A + i];
    // Class-marginal equilibrium π_avg(a) = Σ_c w_c·π_c(a) = Σ_c eqmProbs[c·A+a].
    const piAvg: Real[] = new Array(A).fill(0);
    for (let a = 0; a < A; a++)
      for (let c = 0; c < C; c++) piAvg[a] += this.eqmProbs[c * A + a];
    const repr = new DenseRateMatrix(this.denseMatrices[0].getAlphabetMapping(), piAvg);
    const blocks = this.denseMatrices.map(m => m.getMatrix());
    for (let i = 0; i < A; i++) {
      for (let j = 0; j < A; j++) {
        if (i === j) continue;   // diagonal set by setNegativeDiagonal below
        let qij = 0;
        for (let c = 0; c < C; c++) qij += w[c] * (blocks[c].get([i, j]) as number);
        repr.setRate(i, j, qij);
      }
    }
    // Σ_c w_c Q_c has zero row sums (each Q_c does), so the averaged diagonal
    // equals −Σ_{j≠i} Q_avg[i][j]: recompute it from the averaged off-diagonals.
    repr.setNegativeDiagonal();
    return repr;
  }

  /**
   * Assemble C per-block dense matrices into the block-diagonal augmented
   * matrix as a TRUE sparse matrix.  Builds on `math.zeros(N, N, 'sparse')` (a
   * sparse zero matrix — NO dense (C·A)² transient, unlike the old
   * `math.sparse(math.zeros(N, N))` which allocated a dense N² first) and sets
   * only the C·A² within-block entries, so peak storage is O(C·A²).  This is
   * the legacy full-matrix view; hot paths use {@link expBlocks}/{@link
   * getBlocks} and never assemble the augmented matrix.
   */
  private assembleSparse(blocks: math.Matrix[]): math.Matrix {
    const blockSize = this.denseMatrices[0].getSize();
    const numBlocks = this.denseMatrices.length;
    const sparseMatrix = math.zeros(numBlocks * blockSize, numBlocks * blockSize, 'sparse') as math.Matrix;
    for (let b = 0; b < numBlocks; b++) {
      const off = b * blockSize;
      for (let i = 0; i < blockSize; i++) {
        for (let j = 0; j < blockSize; j++) {
          sparseMatrix.set([off + i, off + j], blocks[b].get([i, j]));
        }
      }
    }
    return sparseMatrix;
  }

  // Return the blocky matrix as a (genuinely sparse) block-diagonal matrix.
  getMatrix(): math.Matrix {
    return this.assembleSparse(this.denseMatrices.map((matrix) => matrix.getMatrix()));
  }

  /** Per-block rate matrices (the C diagonal A×A blocks), in block order — the
   *  sparse-preserving view of the generator.  Consumers that work class by
   *  class (the params codec, per-block hashing) take this instead of
   *  {@link getMatrix}, never materialising the augmented (C·A)² matrix. */
  getBlocks(): math.Matrix[] {
    return this.denseMatrices.map((matrix) => matrix.getMatrix());
  }

  // Exponentiate the blocky matrix for a given time parameter.  Returns the
  // block-diagonal augmented exp(Q·t) as a sparse matrix (legacy full-matrix
  // callers); the hot path uses expBlocks() to get the per-block exps directly.
  exp(time: Real): math.Matrix {
    return this.assembleSparse(this.denseMatrices.map((matrix) => matrix.exp(time)));
  }

  /**
   * Per-block matrix exponentials — the sparse-preserving exponential.  Returns
   * one `blockSize × blockSize` `exp(Q_c·t)` per class, in block order, WITHOUT
   * ever materialising the `(C·A)×(C·A)` augmented matrix (that is the whole
   * point of `BlockyRateMatrix`; the augmented matrix is block-diagonal, so only
   * the `C` diagonal blocks carry information).  The Felsenstein pruning path
   * consumes this; `exp()` above (which DOES assemble, for the legacy
   * full-matrix callers) must not be used on the hot per-branch/per-column loop.
   */
  expBlocks(time: Real): math.Matrix[] {
    return this.denseMatrices.map((matrix) => matrix.exp(time));
  }

  /** Per-block LOG-transition matrices `ln(max(exp(Q_c·t), 0))` — delegates to
   *  each class's {@link DenseRateMatrix.logExpBlocks} (its reversible-WASM fast
   *  path or the mathjs fallback), one block per class in block order. */
  logExpBlocks(time: Real): math.Matrix[] {
    return this.denseMatrices.map((matrix) => matrix.logExpBlocks(time)[0]);
  }

  // Return the size of the matrix
  getSize(): SymIndex {
    return this.denseMatrices.length * this.denseMatrices[0].getSize();
  }

  // Return a partition of the state space into blocks
  getConnectedComponents(): SymIndex[][] {
    const blockSize = this.denseMatrices[0].getSize();
    const numBlocks = this.denseMatrices.length;
    return Array.from({ length: numBlocks }, (_, b) =>
      Array.from({ length: blockSize }, (_, i) => b * blockSize + i)
    );
  }

  // Return the AlphabetMapping
  getAlphabetMapping(): AlphabetMapping {
    return this.alphabetMapping;
  }
}

/**
 * Grid specification for `TabulatedRateMatrix`.  `points` is the
 * sorted strictly-increasing list of branch lengths at which
 * `exp(Q·ℓ_k)` is precomputed.  The lookup mode is
 * `'piecewise-constant'` (nearest-neighbor) or `'piecewise-linear'`
 * (linear interpolation between adjacent grid points).
 */
export interface GridSpec {
  /** Sorted, strictly increasing branch-length grid points (ℓ_k > 0
   *  for all k).  Reasonable default: a geometric series from a small
   *  cMin (e.g. 1e-4) by a constant ratio (e.g. √2) for K points. */
  points: Real[];
  /** Interpolation mode for `exp(t)` at non-grid `t`.  Piecewise-
   *  constant gives O(K) precompute + O(log K) lookup with derivative
   *  identically 0 within cells; piecewise-linear gives the same
   *  precompute cost + lookup but a non-trivial derivative
   *  (piecewise-constant on cells), useful for gradient-aware MCMC. */
  mode: 'piecewise-constant' | 'piecewise-linear';
}

/** Construct a geometric grid `[cMin, cMin·ratio, cMin·ratio², …]`
 *  with `K` points; convenience over hand-specifying `points`. */
export function makeGeometricGrid(cMin: Real, ratio: Real, K: Integer): Real[] {
  if (!(cMin > 0)) throw new Error(`makeGeometricGrid: cMin must be > 0, got ${cMin}`);
  if (!(ratio > 1)) throw new Error(`makeGeometricGrid: ratio must be > 1, got ${ratio}`);
  if (!(K >= 2) || !Number.isInteger(K)) {
    throw new Error(`makeGeometricGrid: K must be an integer ≥ 2, got ${K}`);
  }
  const out: Real[] = new Array(K);
  for (let k = 0; k < K; k++) out[k] = cMin * Util.pow(ratio, k);
  return out;
}

/**
 * `RateMatrix` wrapper that caches matrix exponentials at a fixed
 * branch-length grid and approximates `exp(Q·ℓ)` at non-grid `ℓ` via
 * nearest-neighbour or linear interpolation.  See the design
 * discussion in `doc/plans/roadmap.md` §F5.10
 * Tabulated Likelihood — the chain state stays continuous, only the
 * likelihood evaluator is replaced with a tabulated approximation.
 *
 * `getMatrix`, `getEqmProbs`, `getConnectedComponents`, and
 * `getAlphabetMapping` pass through to the wrapped Q — `TabulatedRateMatrix`
 * is a behaviour-modifier on `exp(t)` only.  Composable with
 * `BlockyRateMatrix` (wrap the mixture; the block-diagonal structure
 * is preserved in the tabulated `exp` because each `exp(Q·ℓ_k)` is
 * also block-diagonal).
 */
export class TabulatedRateMatrix implements RateMatrix {
  private readonly base: RateMatrix;
  private readonly gridPoints: Real[];
  private readonly gridExps: math.Matrix[];
  private readonly mode: GridSpec['mode'];

  constructor(base: RateMatrix, spec: GridSpec) {
    if (spec.points.length < 2) {
      throw new Error(`TabulatedRateMatrix: grid must have ≥ 2 points`);
    }
    for (let k = 1; k < spec.points.length; k++) {
      if (!(spec.points[k] > spec.points[k - 1])) {
        throw new Error(`TabulatedRateMatrix: grid points must be strictly increasing`);
      }
    }
    if (!(spec.points[0] > 0)) {
      throw new Error(`TabulatedRateMatrix: grid points must be > 0`);
    }
    this.base = base;
    this.gridPoints = [...spec.points];
    this.mode = spec.mode;
    // Precompute exp(Q·ℓ_k) at every grid point.  This is the bulk of
    // the cost; subsequent exp(t) calls are O(log K) + O(A²) for the
    // matrix copy/interpolation.
    this.gridExps = this.gridPoints.map(t => base.exp(t));
  }

  getSize(): SymIndex { return this.base.getSize(); }
  getConnectedComponents(): SymIndex[][] { return this.base.getConnectedComponents(); }
  getAlphabetMapping(): AlphabetMapping { return this.base.getAlphabetMapping(); }
  getMatrix(): math.Matrix { return this.base.getMatrix(); }
  getEqmProbs(): Real[] { return this.base.getEqmProbs(); }
  /** Pass-through: the tabulation only modifies `exp(t)`, not the representative
   *  generator the warm-start aligner reads. */
  getRepresentativeDense(): DenseRateMatrix { return this.base.getRepresentativeDense(); }

  /** Pass-through to the wrapped base: the tabulation does not change the class structure. */
  getNumClasses(): number { return this.base.getNumClasses(); }
  getClassWeight(c: number): Real { return this.base.getClassWeight(c); }
  getClassDense(c: number): DenseRateMatrix { return this.base.getClassDense(c); }

  /** Per-block tabulated exponentials.  Single-class (the common case) returns
   *  the interpolated full matrix as one block.  Tabulated-wrapping-a-mixture is
   *  a non-default combination; slice the interpolated matrix into its diagonal
   *  blocks so the Felsenstein path still sees per-block data. */
  expBlocks(time: Real): math.Matrix[] {
    const comps = this.base.getConnectedComponents();
    if (comps.length <= 1) return [this.exp(time)];
    const full = this.exp(time);
    const bs = this.base.getSize() / comps.length;
    return Array.from({ length: comps.length }, (_, b) => {
      const blk = math.zeros(bs, bs) as math.Matrix;
      for (let i = 0; i < bs; i++) for (let j = 0; j < bs; j++) blk.set([i, j], full.get([b * bs + i, b * bs + j]));
      return blk;
    });
  }

  /** Per-block LOG-transition matrices.  The tabulated `exp(Q·t)` is an
   *  interpolant (not an exact reversible exponential), so this takes the mathjs
   *  elementwise `log(max(·, 0))` of {@link expBlocks} — bit-identical to the
   *  Felsenstein path's inline log; no WASM fast path applies to the interpolant. */
  logExpBlocks(time: Real): math.Matrix[] {
    return this.expBlocks(time).map(
      (b) => math.map(b, (v) => Util.log(Math.max(v, 0))) as math.Matrix,
    );
  }

  /** Tabulated `exp(Q·t)` — nearest-neighbour or linear interpolation
   *  per `spec.mode`.  Out-of-range `t` clamps to the nearest grid
   *  endpoint (caller should make sure the grid covers the chain's
   *  expected branch-length range).
   *
   *  Returns a FRESH `math.Matrix` per call so callers can safely
   *  mutate; the precomputed table is never handed out by reference. */
  exp(time: Real): math.Matrix {
    if (!(time >= 0) || !Number.isFinite(time)) {
      throw new Error(`TabulatedRateMatrix.exp: time must be non-negative finite, got ${time}`);
    }
    const idx = this.lowerBoundIndex(time);
    if (this.mode === 'piecewise-constant') {
      // Nearest neighbour: choose the closer of grid[idx] and grid[idx+1].
      const nearestIdx = this.nearestIndex(time, idx);
      return math.clone(this.gridExps[nearestIdx]) as math.Matrix;
    }
    // Piecewise linear: interpolate between idx and idx+1.
    if (idx < 0) return math.clone(this.gridExps[0]) as math.Matrix;
    if (idx >= this.gridPoints.length - 1) {
      return math.clone(this.gridExps[this.gridPoints.length - 1]) as math.Matrix;
    }
    const t0 = this.gridPoints[idx];
    const t1 = this.gridPoints[idx + 1];
    const w = (time - t0) / (t1 - t0);  // weight for the right point
    return math.add(
      math.multiply(this.gridExps[idx], 1 - w),
      math.multiply(this.gridExps[idx + 1], w),
    ) as math.Matrix;
  }

  /** Return the grid index `i` such that `gridPoints[i] ≤ time` and
   *  `gridPoints[i+1] > time` (or `-1` if `time` is below the grid,
   *  `gridPoints.length - 1` if at/above the top).  Bisection. */
  private lowerBoundIndex(time: Real): Integer {
    if (time < this.gridPoints[0]) return -1;
    if (time >= this.gridPoints[this.gridPoints.length - 1]) return this.gridPoints.length - 1;
    let lo = 0;
    let hi = this.gridPoints.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (this.gridPoints[mid] <= time) lo = mid;
      else hi = mid;
    }
    return lo;
  }

  /** Round to the closer of `gridPoints[idx]` and `gridPoints[idx+1]`
   *  by absolute distance.  Used by piecewise-constant lookup. */
  private nearestIndex(time: Real, lo: Integer): Integer {
    if (lo < 0) return 0;
    if (lo >= this.gridPoints.length - 1) return this.gridPoints.length - 1;
    const dLo = time - this.gridPoints[lo];
    const dHi = this.gridPoints[lo + 1] - time;
    return dLo <= dHi ? lo : lo + 1;
  }

  /** Map a continuous `time` to its tabulation cell index in
   *  `[0, gridPoints.length - 1]`.  Two times in the same cell
   *  produce the same lookup under piecewise-constant mode (and the
   *  same `(t0, t1)` interpolation endpoints under piecewise-linear).
   *  Exposed for cache-key construction (`gridTreeHash`). */
  gridIndexFor(time: Real): Integer {
    if (this.mode === 'piecewise-constant') {
      return this.nearestIndex(time, this.lowerBoundIndex(time));
    }
    // Piecewise-linear: the cell is between idx and idx+1.  Two times
    // in the SAME cell have the same interpolation endpoints, but
    // DIFFERENT interpolation weights — so they produce DIFFERENT
    // exp(t).  For caching, the cell index is sufficient only under
    // piecewise-constant; piecewise-linear's per-call exp(t) varies
    // within a cell and cannot be cached at coarser-than-time
    // granularity.  Callers should use piecewise-constant mode when
    // cross-iteration cache hits are the primary goal.
    return Math.max(0, this.lowerBoundIndex(time));
  }

  /** Grid spec accessor for `gridTreeHash` / cache integration. */
  getGridPoints(): Real[] { return [...this.gridPoints]; }
  getMode(): GridSpec['mode'] { return this.mode; }
}

// Construct a DenseRateMatrix from a JSON object as in lg.json or prot1-4.json
export function denseRateMatrixFromJSON(json: any): DenseRateMatrix {
  // Alphabet is from the top-level 'alphabet' field: a STRING of single
  // characters (legacy — split into 1-char tokens, byte-identical) or an ARRAY
  // of (possibly multi-char) token strings (F2.3 codons — prefix-code checked).
  const alphabet: Alphabet = alphabetFromModelJSON(json.alphabet);
  const alphabetLabel = Array.isArray(json.alphabet)
    ? `[${alphabet.length} tokens]` : json.alphabet;
  // Substitution rates are in the 'submat' field
  const submat = json.subrate || json.submat;
  const rootprob = json.rootprob;
  const size = alphabet.length;
  // Equilibrium frequencies are MODEL PARAMETERS, not an algorithm choice, so the
  // loader must not fabricate them: a model JSON without `rootprob` (or whose
  // `rootprob` omits an alphabet symbol) is incomplete and throws, rather than
  // silently substituting uniform / zero (the old `?? 0` sent log π = −∞ into the
  // likelihood for a missing symbol).  This keeps the decision with the caller
  // and the kernel free of injected "knowledge" — it works for any caller-supplied
  // alphabet (DNA, protein, a FoldSeek-style 20-char structural alphabet, …) as
  // long as that caller supplies appropriate frequencies.  A caller who genuinely
  // wants a uniform model passes an explicit uniform `rootprob`.
  if (rootprob === undefined || rootprob === null) {
    throw new Error(
      `denseRateMatrixFromJSON: model JSON is missing 'rootprob' (equilibrium `
      + `frequencies). Supply rootprob for every alphabet symbol — the loader does `
      + `not assume uniform. (For a uniform model, pass an explicit uniform rootprob.)`);
  }
  const eqmProbs: Real[] = alphabet.map(sym => {
    const p = rootprob[sym];
    if (typeof p !== 'number' || !Number.isFinite(p)) {
      throw new Error(
        `denseRateMatrixFromJSON: rootprob is missing or non-numeric for symbol '${sym}' `
        + `(alphabet '${alphabetLabel}'). Every alphabet symbol needs an equilibrium frequency.`);
    }
    return p;
  });
  // Map symbol to index
  const symToIdx = new Map<string, SymIndex>();
  alphabet.forEach((sym, i) => symToIdx.set(sym, i));
  // Build matrix
  const matrix = Array.from({ length: size }, () => Array(size).fill(0));
  for (let i = 0; i < size; i++) {
    const rowSym = alphabet[i];
    const rowObj = submat[rowSym];
    for (let j = 0; j < size; j++) {
      const colSym = alphabet[j];
      matrix[i][j] = rowObj[colSym] ?? 0;
    }
  }
  // Build AlphabetMapping
  const alphabetMapping: AlphabetMapping = {
    observedAlph: alphabet,
    augmentedAlph: alphabet,
    observedSym: (i: SymIndex) => i,
  };
  const dense = new DenseRateMatrix(alphabetMapping, eqmProbs);
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      dense.setRate(i, j, matrix[i][j]);
    }
  }
  dense.setNegativeDiagonal();
  return dense;
}

// Construct a BlockyRateMatrix from a JSON object as in prot1-4.json
export function blockyRateMatrixFromJSON(json: any): BlockyRateMatrix {
  // Alphabet is from the top-level 'alphabet' field (string or token-array).
  // Call for its validation side effect (throws on a malformed field); the
  // parsed value is unused here since each block re-resolves json.alphabet.
  alphabetFromModelJSON(json.alphabet);
  // Each mixture component is a block, using its 'subrate' field.  Pass the
  // ORIGINAL alphabet field (string OR array) straight through so each block's
  // loader resolves keys identically to the top level.
  const blocks = json.mixture.map((mix: any) => {
    // Each block is a JSON object with 'subrate' as the substitution matrix, and top-level alphabet
    return denseRateMatrixFromJSON({ alphabet: json.alphabet, subrate: mix.subrate, rootprob: mix.rootprob });
  });
  const weights: Real[] = json.mixture.map((mix: any) => mix.weight);
  // The BlockyRateMatrix constructor will check alphabet consistency
  return new BlockyRateMatrix(blocks, weights);
}