/**
 * Task #190 stage 2 — the `√π` de-symmetrisation is SINGLE-SOURCED and the `π`-conditioning guard
 * is TOTAL.
 *
 * The defect this file gates: `P_ij = √(π_j/π_i)·P_sym_ij` was written out BY HAND at seven
 * independent production sites across the two tiers, and `PI_COND_FLOOR` — the guard against task
 * #189's `8.4e13` "transition probabilities" and the resulting POSITIVE log-likelihood (`+4817`,
 * exit 0, empty stderr) — existed at exactly ONE of them.  None of the six unguarded sites contains
 * the word `CLV`, `peel` or `felsenstein`; they were found by grepping the ARITHMETIC.  This is the
 * hand-maintained-list drift class applied to a numerical safety guard, so the gate is a
 * SOURCE-TEXT scan — the only form that catches a NEW site written the old way, which is how six of
 * the seven drifted in.
 *
 * ⛔ The Rust half of the same guard is `rust/src/numerics/desym.rs mod desym_source_guards`.  Both
 * are needed: the tiers have independent implementations, and TS reaches the Rust one over wasm.
 */
import * as fs from 'fs';
import * as path from 'path';
import { PI_COND_FLOOR, piIllConditioned, desymExpRatio, expQtPade } from '../desym';

const REPO = path.resolve(__dirname, '..', '..');

/** `cat.profiles[1]` from the task-#189 repro checkpoint (seed 1, globins, LG) at iteration 1275 —
 *  an ordinary point of the 20-simplex except that one component is `3.3e-61`. */
const MEASURED_PROFILE: number[] = [
  0.04699426260246383, 0.04139244485995699, 0.009706283815939683, 0.1631367052508438,
  0.03928654439413995, 0.03718599102510777, 0.1457070020274632, 0.016913185034111242,
  0.08400314204694323, 0.03859675993148612, 0.032746289725074686, 0.02826641402001931,
  0.1499445452396306, 0.02924027400245492, 3.304483039134377e-61, 0.018236538416700376,
  0.08376888999841851, 0.010327368901667723, 0.02337101520602363, 0.0011763435015543465,
];

/** The CAT-Poisson class generator on `pi`: uniform exchangeabilities, unit-rate normalised — the
 *  shape `--sample-cat` builds, and the one whose symmetrised `S` has only 2 distinct eigenvalues
 *  of 20 (a 19-fold degenerate eigenspace). */
function catPoissonQ(pi: number[]): number[][] {
  const n = pi.length;
  const Q = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  let rate = 0;
  for (let i = 0; i < n; i++) {
    let off = 0;
    for (let j = 0; j < n; j++) if (i !== j) { Q[i][j] = pi[j]; off += pi[j]; }
    Q[i][i] = -off;
    rate += pi[i] * off;
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) Q[i][j] /= rate;
  return Q;
}

/** `S = D^½ Q D^{−½}` eigendecomposed by Jacobi (independent of mathjs/nalgebra, so this test does
 *  not depend on which eigensolver the production path happens to reach). */
function symEig(Q: number[][], pi: number[]): { lam: number[]; U: number[][] } {
  const n = pi.length;
  const sq = pi.map(Math.sqrt);
  const A = Array.from({ length: n }, (_u, i) =>
    Array.from({ length: n }, (_v, j) => sq[i] * Q[i][j] / Math.max(sq[j], 1e-150)));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const m = 0.5 * (A[i][j] + A[j][i]); A[i][j] = m; A[j][i] = m;
  }
  const V: number[][] = Array.from({ length: n }, (_u, i) => Array.from({ length: n }, (_v, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const theta = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
      const c = Math.cos(theta), s = Math.sin(theta);
      for (let k = 0; k < n; k++) {
        const akp = A[k][p], akq = A[k][q];
        A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = A[p][k], aqk = A[q][k];
        A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { lam: Array.from({ length: n }, (_u, k) => A[k][k]), U: V };
}

describe('the π-conditioning guard (task #189) is reached from ONE place (task #190 stage 2)', () => {
  it('the floor predicate catches small-but-positive π, which `π > 0` does not', () => {
    // The pre-existing guards' exact blind spot: positive, finite, catastrophic.
    expect(piIllConditioned([0.5, 0.5 - 3.3e-61, 3.3e-61])).toBe(true);
    expect(MEASURED_PROFILE.every((p) => p > 0)).toBe(true);
    expect(piIllConditioned(MEASURED_PROFILE)).toBe(true);
    // LG08's smallest π is ~0.01 — orders of magnitude above the floor.
    expect(piIllConditioned([0.01, 0.49, 0.5])).toBe(false);
    // Exactly AT the floor is usable; just below is not.
    expect(piIllConditioned([PI_COND_FLOOR, 1 - PI_COND_FLOOR])).toBe(false);
    expect(piIllConditioned([PI_COND_FLOOR * 0.5, 1])).toBe(true);
    // Non-finite is a DIFFERENT defect, deliberately not rerouted here.
    expect(piIllConditioned([NaN, 0.5])).toBe(false);
  });

  it('MUST agree with the Rust floor — a tier disagreement silently diverges across wasm', () => {
    const src = fs.readFileSync(path.join(REPO, 'rust', 'src', 'numerics', 'desym.rs'), 'utf-8');
    const m = src.match(/pub const PI_COND_FLOOR: Real = ([0-9eE.+-]+);/);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBe(PI_COND_FLOOR);
  });

  it('`desymExpRatio` is GUARDED on the measured degenerate profile — and the raw form is not', () => {
    const pi = MEASURED_PROFILE;
    const n = pi.length;
    const Q = catPoissonQ(pi);
    const { lam, U } = symEig(Q, pi);
    const t = 0.1;

    // GUARDED (what production now computes): a stochastic matrix.
    const P = desymExpRatio(Q, pi, U, lam, n, t);
    let worst = 0;
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) worst = Math.max(worst, P[a][b]);
    expect(worst).toBeLessThanOrEqual(1 + 1e-12);
    for (let a = 0; a < n; a++) {
      for (let b = 0; b < n; b++) expect(P[a][b]).toBeGreaterThanOrEqual(-1e-12);
      expect(P[a].reduce((s, v) => s + v, 0)).toBeCloseTo(1, 10);
    }

    // ⛔ NON-VACUITY: the UNGUARDED expression — the one that used to be inline at both
    // `holmes-rubin.ts` sites — is catastrophically wrong on these exact inputs.  Without this the
    // assertions above could pass on an eigensolve that was already fine.
    let rawWorst = 0;
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t);
      rawWorst = Math.max(rawWorst, Math.abs(Math.sqrt(pi[b] / pi[a]) * s));
    }
    expect(rawWorst).toBeGreaterThan(1e3);
  });

  it('a well-conditioned π takes the eigensolve arm BIT-FOR-BIT (byte-neutrality by construction)', () => {
    const pi = MEASURED_PROFILE.slice();
    pi[14] = pi[3] - 0.01;
    pi[3] = 0.01;
    expect(piIllConditioned(pi)).toBe(false);
    const n = pi.length;
    const Q = catPoissonQ(pi);
    const { lam, U } = symEig(Q, pi);
    const t = 0.1;
    const P = desymExpRatio(Q, pi, U, lam, n, t);
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += U[a][k] * U[b][k] * Math.exp(lam[k] * t);
      expect(Object.is(P[a][b], Math.sqrt(pi[b] / pi[a]) * s)).toBe(true);
    }
  });

  it('`expQtPade` — the guarded arm — is stochastic where the eigensolve is not', () => {
    const pi = MEASURED_PROFILE;
    const P = expQtPade(catPoissonQ(pi), 0.1);
    for (const row of P) {
      expect(row.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
      for (const v of row) { expect(v).toBeGreaterThanOrEqual(-1e-12); expect(v).toBeLessThanOrEqual(1 + 1e-12); }
    }
  });
});

// ── DRIFT GUARD ───────────────────────────────────────────────────────────────────────────────────

/**
 * ★ THE CLASS THIS GUARD COVERS, stated so the scope is auditable rather than implied: **any
 * DIVISION BY a `√π`-indexed quantity.**  That is the #189 mechanism exactly — `P_sym` is accurate
 * to fixed ABSOLUTE `ε`, and dividing by a vanishing `√π_i` amplifies `ε` by `1/√π_min`.
 *
 * ⛔ An earlier version of this scanner tried to exempt the SAFE forward direction
 * (`S = D^½ Q D^{−½}`) structurally, by requiring the two `√π` lookups to be ADJACENT across the
 * `/`.  That does not work: `sq[i] * Q[i][j] / sq[j]` and `Q[i][j] * sq[i] / sq[j]` are the same
 * operation, and only the second is adjacent.  The forward/reverse distinction is SEMANTIC, not
 * textual — so the scanner flags every division and the judgement lives in {@link ALLOWED}, where
 * it is written down and reviewable.  That is the point: the invariant is "every `√π` division in
 * production TS is either in `ts/desym.ts` or DECLARED", which a grep cannot drift away from.
 */
interface Allowance {
  /** Repo-relative path. */
  file: string;
  /** Why this site is not routed through `ts/desym.ts`.  MUST be written out, not "see above". */
  reason: string;
  /** When present, only lines matching this are excused — so the file stays protected against a
   *  NEW transition-matrix copy.  Absent ⇒ the whole file is excused. */
  only?: RegExp;
}

/** ⛔ Adding an entry here is a DECISION, not a formality: it means that site is NOT covered by
 *  {@link piIllConditioned} and can still divide by a vanishing `π`. */
const ALLOWED: Allowance[] = [
  {
    file: 'ts/desym.ts',
    reason: 'this module IS the single source: every spelling and the guard live here',
  },
  {
    file: 'ts/submat.ts',
    only: /asym = Math\.max/,
    reason:
      'NOT a de-symmetrisation: this is the reversibility DIAGNOSTIC in `ensureWasmExp`, measuring ' +
      '|S_ij − S_ji| to decide whether Q is reversible at all. It produces a scalar gate, never a ' +
      'matrix entry, so it cannot manufacture an out-of-range probability; and the branch it gates ' +
      'falls through to math.expm, which has no √π step.',
  },
  {
    file: 'ts/submat.ts',
    only: /this\.matrix\[i\]\[j\] \* sq\[i\] \/ sq\[j\]/,
    reason:
      'the SAFE FORWARD direction `S = D^½ Q D^{−½}` in `ensureEig`. For a reversible Q the π_j in ' +
      'Q_ij cancels the 1/√π_j here, so S stays O(1) and no amplification occurs — it multiplies ' +
      'the small quantity IN. `ensureEig` now returns early on `piIllConditioned` BEFORE reaching ' +
      'this line, so the ill-conditioned case never evaluates it.',
  },
  {
    file: 'ts/substmodels/holmes-rubin.ts',
    only: /const S = Array\.from/,
    reason:
      'the SAFE FORWARD direction `S = D^½ Q D^{−½}` in `symEig` — same argument as the ' +
      '`ts/submat.ts ensureEig` sibling. It already floors √π_j at 1e-150 against a hot-rung ' +
      '0/0 = NaN, which is a different (and complementary) concern from conditioning.',
  },
  {
    file: 'ts/substmodels/holmes-rubin.ts',
    // `Ot[k] = Σ_a o[a]·U[a][k]/√π_a` and `N_ij = Q_ij·(√π_i/√π_j)·(UGUᵀ)_ij`.
    only: /so \+= o\[a\] \* U\[a\]\[k\]|Nij\s*=/,
    reason:
      'DEFERRED-BY-NAME, not an oversight: these are the EIGENBASIS-DERIVED sufficient statistics ' +
      'of the Holmes-Rubin E-step (the outside-message transform `Ot[k] = Σ_a o[a]·U[a][k]/√π_a` ' +
      'and the expected counts `N_ij = Q_ij·(√π_i/√π_j)·(UGUᵀ)_ij`), not transition matrices. ' +
      'Repairing them is NOT a guard question: at tiny π the EIGENVECTORS themselves are ' +
      'untrustworthy — the F81/Poisson symmetrised S has only 2 distinct eigenvalues of 20, so the ' +
      'solver returns an arbitrary basis of the 19-fold degenerate eigenspace — and U reaches ' +
      'these stats directly, so substituting a Pade route for one factor would leave the others ' +
      'degenerate. They feed a block-Gibbs PROPOSAL whose reverse-E-step MH firewall makes ANY ' +
      'deterministic occupancy statistic DB-correct (quality affects mixing only, never the ' +
      'stationary law), so this is a MIXING hazard, not the #189 wrong-answer hazard. See ' +
      'doc/findings/symmetrised-peel-refuted-pade-is-the-answer-2026-11-19.md.',
  },
  {
    file: 'ts/cluster/dynfield-hr.ts',
    reason:
      'LEFT ALONE DELIBERATELY (task #190 stage 2): the cap>2 TKF-DP dynamic latent field is ' +
      'OMITTED from the Rust port BY DIRECTIVE and `--sample-dynfield` is refused by the native ' +
      'CLI, so this is a TS-only subsystem outside the ported surface — and it was MISSED by the ' +
      'enumeration this task was handed (which listed `felsenstein_paired` as an independent ' +
      'de-symmetrisation; it is not, it calls ReversibleExp). Its spelling differs ' +
      '(`Dhalf[j]/Dhalf[i]`), it already floors π at 1e-300 (a NaN guard, NOT a conditioning ' +
      'guard — it does nothing about the 1/√π amplification), and most of its hits are OCCUPANCY ' +
      'statistics (gtrBridgeHr, gtrFreeEndHrAvgCase1, gtrTransitionAvgCase1) rather than a ' +
      'transition matrix. Only `gtrTransitionProb` (line ~98) is the #189 shape. Converting it ' +
      'needs its own byte-neutrality sweep over `--sample-dynfield`. REPORTED, NOT FIXED — this ' +
      'entry is the report.',
  },
];

/** `line_no: text` for every line that DIVIDES by a `√π`-indexed quantity (see {@link Allowance}). */
function scan(src: string): string[] {
  const hits: string[] = [];
  // `Math.sqrt(pi[b] / pi[a])` — the division happens inside the square root.
  const rooted = /sqrt\s*\(\s*[A-Za-z_$][\w$]*\s*\[[^\]]+\]\s*\/\s*[A-Za-z_$][\w$]*\s*\[[^\]]+\]\s*\)/;
  // `… / sq[i]`, `… / Math.max(sq[i], …)`, `… / Dhalf[X]` — division by a pre-rooted equilibrium.
  const divBySqrtPi = /\/\s*(?:Math\.max\(\s*)?(?:Dhalf|dHalf|sq|d_half|d_inv_half)\s*\[/;
  src.split('\n').forEach((line, i) => {
    const t = line.trim();
    if (t.startsWith('//') || t.startsWith('*') || t.startsWith('/*')) return;
    if (rooted.test(line) || divBySqrtPi.test(line)) hits.push(`${i + 1}: ${t}`);
  });
  return hits;
}

describe('no hand-written de-symmetrisation outside ts/desym.ts', () => {
  /** Walks production TS (excludes `__tests__/`, `experiments/`, `webgpu/scripts/` — diagnostics
   *  and harnesses are allowed their own throwaway copies; `webgpu/` is a separate statistical
   *  trust class with no bit-identity claim). */
  function productionFiles(): string[] {
    const out: string[] = [];
    const walk = (dir: string) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) {
          if (['__tests__', 'experiments', 'node_modules', '__data__', 'webgpu'].includes(e.name)) continue;
          walk(p);
        } else if (e.name.endsWith('.ts')) out.push(p);
      }
    };
    walk(path.join(REPO, 'ts'));
    return out;
  }

  it('scans the production tree and finds no unguarded copy', () => {
    const files = productionFiles();
    expect(files.length).toBeGreaterThan(100);   // the walker is actually finding the tree
    const offenders: string[] = [];
    for (const f of files) {
      const rel = path.relative(REPO, f).split(path.sep).join('/');
      const excuses = ALLOWED.filter((a) => a.file === rel);
      for (const h of scan(fs.readFileSync(f, 'utf-8'))) {
        if (excuses.some((a) => !a.only || a.only.test(h))) continue;
        offenders.push(`${rel}:${h}`);
      }
    }
    expect(offenders).toEqual([]);
  });

  it('TRIPWIRE: the scanner recognises every shape it claims to', () => {
    // Without this, a typo in `scan` would make the guard above pass vacuously forever.
    expect(scan('return Math.sqrt(pi[b] / pi[a]) * s;')).toHaveLength(1);
    expect(scan('P[i][j] = (Dhalf[j] / Dhalf[i]) * s;')).toHaveLength(1);
    expect(scan('x = (sq[i] / Math.max(sq[j], 1e-150)) * vgv;')).toHaveLength(1);
    expect(scan('Array.from({ length: n }, (_, k) => U[i][k] / sq[i]));')).toHaveLength(1);
    expect(scan('const factor = 1 / Dhalf[X];')).toHaveLength(1);
    // The SAFE forward direction is flagged too, on purpose — the exemption is a written
    // judgement in ALLOWED, not a regex (see the ALLOWED header).
    expect(scan('const S = sq[i] * Q[i][j] / Math.max(sq[j], 1e-150);')).toHaveLength(1);
    // ...and it does not fire on innocent neighbours.
    expect(scan('const sq = pi.map(Math.sqrt);')).toHaveLength(0);
    expect(scan('const Dhalf = piK.map((p) => Math.sqrt(Math.max(p, 1e-300)));')).toHaveLength(0);
    expect(scan('return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);')).toHaveLength(0);
    expect(scan('    // return Math.sqrt(pi[b] / pi[a]) * s;')).toHaveLength(0);
  });

  it('every ALLOWED entry names a real file, a written reason, and is NOT dead', () => {
    for (const a of ALLOWED) {
      expect(fs.existsSync(path.join(REPO, a.file))).toBe(true);
      expect(a.reason.length).toBeGreaterThan(60);
      // A stale allowance is as bad as a missing one: it hides that the site has been converted
      // (or deleted) and would excuse a NEW copy added to that file later.
      if (a.file === 'ts/desym.ts') continue;
      const hits = scan(fs.readFileSync(path.join(REPO, a.file), 'utf-8'));
      const matched = hits.filter((h) => !a.only || a.only.test(h));
      expect(matched.length).toBeGreaterThan(0);
    }
  });

  it('CENSUS: the whole √π-division population is pinned, so a new site must be argued for', () => {
    // Not "we grepped once": any new or removed site changes a number here.
    const count = (rel: string) =>
      scan(fs.readFileSync(path.join(REPO, ...rel.split('/')), 'utf-8'));

    // THE SOURCE: both spellings that survive conversion live here, and nowhere else.
    expect(count('ts/desym.ts')).toHaveLength(2);         // ratio form + eigenbasis form

    // CONVERTED: the transition-matrix de-symmetrisations are GONE from both files.  What is left
    // is only the forward/safe direction (+ the reversibility diagnostic in submat).
    const sm = count('ts/submat.ts');
    expect(sm).toHaveLength(2);
    expect(sm.filter((h) => /asym = Math\.max/.test(h))).toHaveLength(1);       // the diagnostic
    expect(sm.filter((h) => /\(_, j\) => this\.matrix/.test(h))).toHaveLength(1); // the symmetrisation

    const hr = count('ts/substmodels/holmes-rubin.ts');
    expect(hr).toHaveLength(6);
    expect(hr.filter((h) => /const S = Array\.from/.test(h))).toHaveLength(1);        // symmetrise
    expect(hr.filter((h) => /so \+= o\[a\] \* U\[a\]\[k\]/.test(h))).toHaveLength(2); // Ot transform
    expect(hr.filter((h) => /Nij\s*=/.test(h))).toHaveLength(3);  // E-step, mixture, mixdom
    // ⛔ The `Pb.set(...)` inline `Math.sqrt(pi[b] / pi[a]) * s` that used to be here TWICE is
    // gone — that is the fix.  Anything matching it again is a regression, not a new feature.
    expect(hr.filter((h) => /Pb\.set/.test(h))).toEqual([]);

    // DECLARED, NOT FIXED: the TS-only dynfield family (see its ALLOWED entry).
    expect(count('ts/cluster/dynfield-hr.ts')).toHaveLength(5);
  });
});
