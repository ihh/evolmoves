# Plan: diagonalize `exp(Q·t)` (perf follow-up to the exp cache)

Status: **#1 (exp-result cache) shipped (`71384cb`, ~2.5× MCMC). #2 (diagonalization)
de-risked and ready — implement next.**

## Why (the profiling finding)

CPU-profiling a representative MCMC run (WASM-on, n=20 family, 30 s) showed ~50% of
wall time in **mathjs dense-matrix algebra** — `_multiplyDenseMatrixDenseMatrix`,
`_inv`, and the `typed-function`/`DenseMatrix` dispatch tax — **not** traceback
(0.1%) or history surgery (3.7%).  Attribution: 94.8% of it is
`DenseRateMatrix.exp(t)` (`submat.ts`) reached from the **proposal path**
(`tkf.ts:583`, `params.sub.exp(t)` builds the TKF92 emission matrix every alignment
move).  It uses `math.expm` (scaling-squaring + Padé + a matrix inverse).  The
Felsenstein path already caches branch exponentials (`branchExpCache`, only 4.3% of
the mathjs time — doing its job); the proposal path did not.

### #1 — exp-result cache (DONE, `71384cb`)
`DenseRateMatrix` now memoizes `exp(Q·t)` by `t` (FIFO cap 8192).  Bit-identical
(cached the same mathjs result).  Alignment moves hold branch lengths fixed, so the
same t recurs → ~100% hits → mathjs bucket fell 64.5%→19.8%, DP self-time
7.08→18.26 s in the same 30 s wall = **~2.5× more iters/s**.  Profiler re-run
confirmed.  Residual mathjs = 4.33 s, split ~48% Felsenstein cache-miss (warm-up,
vanishes) + ~48% proposal cache-miss (branch-length moves with new t).

### #2 — diagonalization (THIS DOC, ready)
Makes the cache-MISSES cheap and drops mathjs entirely.  **Expected ~7–10%** on top
of #1 (steady-state residual; the Felsenstein-miss half is warm-up).

## The validated approach (symmetric eigendecomp, reversible models)

For reversible Q (LG08/WAG/GTR — detailed balance π_i Q_ij = π_j Q_ji), with
`D = diag(π)`, `S = D^½·Q·D^{-½}` is **symmetric** → real eigenvalues, orthogonal U.
Then cache `{V = D^{-½}U, λ, Vinv = Uᵀ·D^{½}}` (= V⁻¹) ONCE per matrix; each
`exp(Q·t) = V·diag(e^{λ t})·Vinv` is n scalar exps + two raw-loop multiplies.

**Validated** (`/tmp/eig_validate.ts`, re-create from the snippet below): LG08
max|S−Sᵀ| = 1.1e-16 (cleanly reversible); eigendecomp expm vs `math.expm` agrees to
**~1e-14** for t ∈ {0.02,0.1,0.5,1,2,5}; row-sums = 1.0.  So it's correct and the
only change is the expected ULP-level shift (eigendecomp is the *more* accurate).

Validated TS snippet (the math to lift into `submat.ts`):
```ts
// Q: number[][], pi: number[], n = Q.length
const sq = pi.map(p => Math.sqrt(p));
const S = Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=> Q[i][j]*sq[i]/sq[j]));
// reversibility: max|S-S^T| < ~1e-9 else fall back to math.expm
const e = math.eigs(S);                       // symmetric → real
const lam: number[] = (Array.isArray(e.values)?e.values:(e.values as any).toArray())
                        .map((x:any)=> typeof x==='number'?x:x.re);
const evs:any = (e as any).eigenvectors;       // newer mathjs: [{value, vector}]
const U = Array.from({length:n},()=>Array(n).fill(0));
for (let k=0;k<n;k++){ const v=evs[k].vector; const a=Array.isArray(v)?v:(v as any).toArray();
  for(let i=0;i<n;i++) U[i][k]= typeof a[i]==='number'?a[i]:a[i].re; }
const V    = Array.from({length:n},(_,i)=>Array.from({length:n},(_,k)=> U[i][k]/sq[i]));
const Vinv = Array.from({length:n},(_,k)=>Array.from({length:n},(_,j)=> U[j][k]*sq[j]));
// per t:
function expEig(t:number){ const d=lam.map(l=>Math.exp(l*t));
  const R=Array.from({length:n},()=>Array(n).fill(0));
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){let s=0;for(let k=0;k<n;k++)s+=V[i][k]*d[k]*Vinv[k][j];R[i][j]=s;}
  return R; }   // wrap as math.matrix(R) to keep the exp() return type
```

## Implementation steps (in `ts/submat.ts`)

1. Add lazy fields to `DenseRateMatrix`: `eig: {V,lam,Vinv}|null = null`, `eigReversible: boolean`.
2. `ensureEig()`: build S, check symmetry (max|S−Sᵀ| < 1e-9); if symmetric compute &
   cache the decomposition (set `eigReversible=true`); else `eigReversible=false`.
3. `exp(t)`: keep the #1 result-cache lookup first.  On miss: if `eigReversible`,
   recombine via `eig` (raw loops) → `math.matrix(R)`; else `math.expm` (current).
   Store in the #1 cache.  (Keeps both caches composed.)
4. Clear BOTH `expCache` and `eig` in every mutator: `setRate`, `setEqmProb`,
   `setEqmProbs`, `setNegativeDiagonal` (eig depends on π too).
5. `BlockyRateMatrix` already delegates to per-block `exp` → inherits it.  Leave
   `TabulatedRateMatrix` (grid path) alone.

## Validation + landing (the wrinkle — NOT bit-identical)

- New test: eigendecomp `exp(Q·t)` ≈ `math.expm` to ≤1e-12 (extend `submat.test.ts`);
  also assert reversibility detection + the non-reversible fallback path.
- The ~1e-14 change **shifts the `branch-length-migration` bit-identical golden**
  (and any exact-value assertions).  Re-baseline that golden (regenerate the hex-f64
  trace) and confirm **correctness via the tolerance-based stat/DB tests** (the fast
  suite's DB/consistency checks; `_stat_*` if time) — they don't care about 1e-14.
  Follow `doc/migration-playbook.md`.
- `npm run build:wasm` NOT needed (TS-only; Rust expm is `expm_q_tau`, already fast —
  optionally mirror the diagonalization there later, lower priority).
- Restart the campaign once more for consistency (cheap at low family count): kill via
  `pkill -9 -f '[e]volmoves.ts'` + `pkill -9 -f 'balicamp/[r]un.sh'` (bracket trick;
  do the kill in a SEPARATE bash call from any `run.sh` relaunch or it self-matches),
  `rm -f /tmp/balicamp/results.tsv`, then `nohup bash /tmp/balicamp/run.sh > …`.
