/**
 * ⛔⛔ THE CROSS-TIER CELL `marginal-likelihood` NEVER HAD — and its absence is why a ~47-nat
 * divergence in this subcommand's ONLY OUTPUT survived two rounds of repair.
 *
 * ✔ MEASURED 2026-12-16 (port-debt I-1, now CLOSED).  `commands/marginal_likelihood.rs` called
 * `suppress_degree2_nodes` on the parsed history; the reference's arm (`ts/cli/evolmoves.ts`,
 * `parseStockholmLenient`) suppresses NOTHING.  Suppressing a degree-2 root DELETES an internal node
 * and a branch, so the native was reporting the evidence for a DIFFERENT MODEL than the user gave:
 *     native -39.67      reference -90.49        (protein-clean4.stk, seed 42, K=4)
 * ✔ The diagnosis was settled by making the REFERENCE reproduce BOTH numbers — the same TypeScript
 * `runMCMC`, same seed, same β=1, gives mean untempered logL −87.47 on the tree AS PARSED and −39.99
 * with the root suppressed — not by reading either tier's code.
 *
 * ⚠⚠ THE TRAP THIS CELL ENCODES, because it cost the previous two attempts: the defect is INVISIBLE
 * at the initial state (both trees score −169.7357 there, to 1e-6 — TKF92 is not Chapman-Kolmogorov,
 * so merging a degree-2 node is near- but not exactly neutral) and INVISIBLE with the alignment and
 * topology movers off (✔ measured 0.23 nats apart, pure chain noise).  It lives in the chain's
 * EQUILIBRIUM and only with the movers running.  So an initial-state probe REFUTES the hypothesis,
 * and a movers-off comparison PASSES — which is exactly why this cell asserts BOTH that the two
 * tiers agree AND that the configuration it agrees under is one where the movers dominate.
 *
 * ★ After the fix the agreement is not "within Monte-Carlo error" but EXACT: the per-rung chains are
 * bit-identical, so `logMarginalLikelihood` and every `logIncrement` match to the BIT at three seeds.
 * That is the assertion — a tolerance here would be a number nobody measured.
 *
 * ⚠ ONE residual, declared rather than hidden: the bootstrap `logSE` differs in its last ~2 digits
 * (seed 42: native 0.14027957017768794 vs reference 0.14027957017768697, ~7e-16 relative).  The
 * ESTIMATE is bit-identical; the residual is a float-order difference inside the bootstrap's
 * resample reduction, a diagnostic, and it is NOT asserted here.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const D = __dirname + '/__data__';
/** ⛔ LOAD-BEARING FIXTURE: its `#=GF NH ((A,B),(C,D));` has a DEGREE-2 ROOT.  On a tree with no
 *  degree-2 node `suppress_degree2_nodes` is the identity and this whole cell goes vacuous. */
const FIX = path.join(D, 'protein-clean4.stk');
const LG = path.join(D, 'lg.json');
const ready = fs.existsSync(NATIVE) && fs.existsSync(FIX) && fs.existsSync(LG);

/** Everything but the bootstrap count, so a cell can override it without a duplicate-arg exit 2. */
const COMMON_BASE = ['-i', FIX, '-m', LG, '--rungs', '4', '--num-iter-per-rung', '150',
                     '--burn-in-per-rung', '50'];
const COMMON = [...COMMON_BASE, '--bootstrap-replicates', '20'];

interface Accept { accepted: number; proposed: number }
interface Est {
  logMarginalLikelihood: number; logIncrements: number[]; betas: number[];
  K?: number; alpha?: number; numIterationsPerRung?: number; burnInPerRung?: number;
  seed?: number; priorRate?: number; bootstrapReplicates?: number; elapsedSec?: number;
  perRungAcceptanceTotals?: Accept[];
}

// ⚠ The two tiers' `--json` SHAPES differ: the native prints ONE line, the reference
// pretty-prints (`JSON.stringify(..., null, 2)`).  Slice from the first `{` to the last `}`
// so neither spelling is privileged — a line-oriented reader passes on the native and
// throws on the reference, which is how the first version of this cell failed.
const parse = (out: string, who: string): Est => {
  const a = out.indexOf('{'), b = out.lastIndexOf('}');
  if (a < 0 || b < a) throw new Error(`${who}: no JSON on stdout: ${out.slice(0, 400)}`);
  return JSON.parse(out.slice(a, b + 1)) as Est;
};

const nativeRaw = (extra: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'marginal-likelihood', ...COMMON, ...extra, '-q'],
            { encoding: 'utf-8', timeout: 600000, cwd: REPO });

const native = (extra: string[]): Est => {
  const r = nativeRaw([...extra, '--json']);
  if (r.status !== 0) throw new Error(`native exit ${r.status}: ${r.stderr}`);
  return parse(r.stdout, 'native');
};

const referenceRaw = (extra: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'marginal-likelihood', ...COMMON, ...extra, '-q'],
            { encoding: 'utf-8', timeout: 600000, cwd: REPO });

const reference = (extra: string[]): Est => {
  const r = referenceRaw([...extra, '--json']);
  if (r.status !== 0) throw new Error(`reference exit ${r.status}: ${r.stderr}`);
  return parse(r.stdout, 'reference');
};

describe('marginal-likelihood agrees with the reference on log p(D)', () => {
  // The same seeds the divergence was measured at, plus one more: a single seed cannot
  // distinguish "the tiers agree" from "two different integrals happened to meet here".
  for (const seed of ['42', '7', '11']) {
    (ready ? it : it.skip)(`seed ${seed}: the estimate and every rung increment are BIT-identical`, () => {
      const n = native(['-s', seed]);
      const t = reference(['-s', seed]);
      expect(n.betas).toEqual(t.betas);
      expect(n.logIncrements.length).toBe(t.logIncrements.length);
      for (let k = 0; k < t.logIncrements.length; k++) {
        expect(`inc[${k}]=${n.logIncrements[k]}`).toBe(`inc[${k}]=${t.logIncrements[k]}`);
      }
      expect(`logML=${n.logMarginalLikelihood}`).toBe(`logML=${t.logMarginalLikelihood}`);
      // ⛔ NON-VACUITY (a): the estimate must be a real number, not an all-rungs-frozen −inf/NaN.
      expect(Number.isFinite(n.logMarginalLikelihood)).toBe(true);
    }, 900000);
  }

  // ⛔ THE `--json` ENVELOPE, not just the number.  The native emitted FOUR of the reference's
  // THIRTEEN keys, so a script reading `K`, `seed`, `priorRate` or `perRungAcceptanceTotals` off
  // this object got `undefined` with no error anywhere — the silent-drop class in the one output
  // that is actually parsed.  ★ The acceptance totals are the sharp part: the two tiers' per-rung
  // chains are bit-identical, so their accepted/proposed counts must match EXACTLY, which is a
  // cross-tier assertion about the CHAIN that no other cell here makes.
  (ready ? it : it.skip)('the --json object carries the reference\'s keys, and the per-rung acceptance agrees', () => {
    const n = native(['-s', '42']);
    const t = reference(['-s', '42']);
    expect(Object.keys(n).sort()).toEqual(Object.keys(t).sort());
    for (const k of ['K', 'alpha', 'numIterationsPerRung', 'burnInPerRung', 'seed',
                     'priorRate', 'bootstrapReplicates'] as const) {
      expect(`${k}=${n[k]}`).toBe(`${k}=${t[k]}`);
    }
    // ⚠ `elapsedSec` is a WALL CLOCK on both tiers, so it is checked for PRESENCE and finiteness and
    //   never for equality — comparing it would be a test of how busy the machine is.
    expect(Number.isFinite(n.elapsedSec)).toBe(true);
    expect(Number.isFinite(t.elapsedSec)).toBe(true);
    // ...and the counts, element by element.
    expect(n.perRungAcceptanceTotals?.length).toBe(t.perRungAcceptanceTotals?.length);
    expect(JSON.stringify(n.perRungAcceptanceTotals)).toBe(JSON.stringify(t.perRungAcceptanceTotals));
    // ⛔ NON-VACUITY: an all-zero table would compare equal and mean nothing.
    const proposed = (n.perRungAcceptanceTotals ?? []).reduce((a, r) => a + r.proposed, 0);
    expect(proposed).toBeGreaterThan(100);
  }, 900000);

  // ⛔ NON-VACUITY (c) — THE FIXTURE PROPERTY THE WHOLE CELL RESTS ON, CHECKED rather than claimed.
  // `suppress_degree2_nodes` is the IDENTITY on a tree with no degree-2 node, so on such a fixture
  // every assertion above would pass with the defect present.  The root of `((A,B),(C,D));` has two
  // children and no parent ⇒ degree 2; count the top-level commas to say so.
  (ready ? it : it.skip)('the fixture has a DEGREE-2 ROOT, so suppressing one is not a no-op here', () => {
    const nh = fs.readFileSync(FIX, 'utf-8').split('\n').find(l => l.startsWith('#=GF NH '));
    expect(nh).toBeDefined();
    const body = nh!.slice('#=GF NH '.length).trim().replace(/;\s*$/, '');
    expect(body.startsWith('(') && body.endsWith(')')).toBe(true);
    let depth = 0, topLevelCommas = 0;
    for (const ch of body.slice(1, -1)) {
      if (ch === '(') depth++;
      else if (ch === ')') depth--;
      else if (ch === ',' && depth === 0) topLevelCommas++;
    }
    expect(`root children = ${topLevelCommas + 1}`).toBe('root children = 2');
  });

  // ⛔ NON-VACUITY (b) — THE CONDITION UNDER WHICH THE DEFECT IS VISIBLE AT ALL.
  // With the alignment/topology movers OFF the two tiers were 0.23 nats apart BEFORE the fix, i.e.
  // a movers-off cell would have been GREEN against the defect.  This pins that the configuration
  // the cells above use is one where those movers dominate the answer, so their agreement is
  // evidence rather than a coincidence of a frozen alignment.
  (ready ? it : it.skip)('the movers DOMINATE this cell: turning them off moves log p(D) by tens of nats', () => {
    const on = reference(['-s', '42']);
    const off = reference(['-s', '42', '--weight-align', '0', '--weight-spr', '0', '--weight-spra', '0']);
    // ✔ measured: -90.49 (movers on) vs -169.34 (off) = 78.9 nats.
    expect(on.logMarginalLikelihood - off.logMarginalLikelihood).toBeGreaterThan(40);
  }, 900000);
  // ⛔ `--json` WAS PARSED AND IGNORED natively: JSON came out either way, so a command line copied
  // from the reference WITHOUT the flag got the wrong FORMAT for this subcommand's primary output,
  // at exit 0.  ✔ Both halves are pinned — the flag must CHANGE the output (else the cell passes on
  // a binary that still ignores it) and the plain form must be the reference's own line.
  (ready ? it : it.skip)('--json is EFFECTIVE, and without it stdout is the reference\'s own line', () => {
    const plain = nativeRaw(['-s', '42']);
    const json = nativeRaw(['-s', '42', '--json']);
    expect(plain.status).toBe(0);
    expect(json.status).toBe(0);
    expect(json.stdout.trim().startsWith('{')).toBe(true);
    // NON-VACUITY: the flag must do something.
    expect(plain.stdout.trim()).not.toBe(json.stdout.trim());
    const ref = referenceRaw(['-s', '42']);
    expect(ref.status).toBe(0);
    // ⚠ A BYTE comparison of a RENDERED float, and the OWNER DECISION (2026-12-16) is that the
    //   RUST rendering is CANONICAL: `{:.4}` rounds half-to-EVEN, JS `toFixed` half-AWAY, so on an
    //   exact `.00005` tie the two disagree by one digit.  ⛔ If this ever fails on a tie, the
    //   REFERENCE is the tier that differs and the fix is to RE-BASELINE this cell — never to bend
    //   the native's formatting to JS's convention.  The agreement asserted here is a property of
    //   this fixture, not a contract that the two renderings coincide everywhere.
    expect(plain.stdout.trim()).toBe(ref.stdout.trim());
    // ...and that shared line is the documented shape, not two tiers agreeing on something empty.
    expect(plain.stdout.trim()).toMatch(/^log p\(D\) = -?\d+\.\d{4} ± \d+\.\d{4} \(bootstrap SE, 20 replicates\)$/);

    // ⛔ The OTHER branch: with the bootstrap off the SE is NaN and the reference drops the whole
    // `± … (bootstrap SE, N replicates)` clause rather than printing `NaN`.  Untested, that branch
    // is where a port prints `± NaN` forever.
    // ⚠ built from COMMON_BASE: repeating `--bootstrap-replicates` is a clap duplicate-arg exit 2,
    //   which the first version of this cell hit and which looks nothing like the thing under test.
    const noBoot = ['-s', '42', '--bootstrap-replicates', '0'];
    const plainNoBoot = spawnSync(NATIVE, ['--reproducible', 'marginal-likelihood', ...COMMON_BASE, ...noBoot, '-q'],
                                  { encoding: 'utf-8', timeout: 600000, cwd: REPO });
    const refNoBoot = spawnSync('npx', ['tsx', CLI, 'marginal-likelihood', ...COMMON_BASE, ...noBoot, '-q'],
                                { encoding: 'utf-8', timeout: 600000, cwd: REPO });
    expect(plainNoBoot.status).toBe(0);
    expect(refNoBoot.status).toBe(0);
    // ⚠ Same canonicalisation caveat as above: Rust's rendering is canonical on a tie.
    expect(plainNoBoot.stdout.trim()).toBe(refNoBoot.stdout.trim());
    expect(plainNoBoot.stdout.trim()).toMatch(/^log p\(D\) = -?\d+\.\d{4}$/);
  }, 900000);
});
