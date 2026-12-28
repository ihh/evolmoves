#!/usr/bin/env node
/**
 * ★★ **The multi-family fixture generator — the FIRST member of the port's fixture corpus.**
 *
 * ## ⛔ Why a generator and not just the files
 * `doc/findings/port-debt-register.md` already records the cost of a frozen fixture whose generator is
 * unrecoverable: *"after retirement the fixture set can be neither regenerated nor EXTENDED"*.  A fixture
 * corpus built by hand in a scratch directory is that problem on purpose.  This script is the corpus's
 * reproduction path, and it lives in the repo so it survives the TypeScript retirement — it imports
 * NOTHING from `ts/`.
 *
 * ## ⛔ Why its own PRNG and not `Math.random` / Python's `random`
 * The fixture must be byte-reproducible on any machine and any runtime version, years from now.  A
 * seeded library PRNG is only reproducible against the library's own version; an explicit 32-bit LCG
 * written out here is reproducible against this file.  ⚠ It is NOT used for any statistical purpose —
 * it only decides which residues differ — so its quality is irrelevant and its reproducibility is not.
 *
 * ## ★ What this one is FOR, measured
 * `--shared-topology-beta` draws the shared interchange ∝ exp(Σ_f β·carried-logSub_f).  A gate on it
 * needs a fixture where two β values actually SEPARATE — and the existing 4-taxon fixtures do NOT:
 * measured, β = 0.2 and β = 0.3 give BYTE-IDENTICAL output there, because the candidate edge set is too
 * small for the selection to land differently.  ⇒ a port that got the β SCALING wrong by a constant
 * factor would pass a 4-taxon gate.
 *
 * ✔ MEASURED on THIS SCRIPT'S OWN OUTPUT (2 families, 8 taxa, 30 columns,
 * `--shared-topology-moves 3 --iterations 30 --seed 42`), against the TypeScript reference:
 * ```text
 *   beta 0    30/40 accepted (75.0 %)     0   vs 0.1   DIFFERS
 *   beta 0.1  19/40 accepted (47.5 %)     0.1 vs 0.2   DIFFERS
 *   beta 0.2  19/40 accepted (47.5 %)     0.2 vs 0.3   DIFFERS
 *   beta 0.3  20/40 accepted (50.0 %)
 * ```
 * **Every adjacent pair separates on the family OUTPUTS** — which is the property a byte gate needs — at
 * ~4 s per reference run.
 *
 * ⚠ **The ACCEPTANCE RATES are NOT monotonic in β, and that is fine: do not read them as the criterion.**
 * A rate is a coarse scalar over 40 proposals; two different β values can accept the same COUNT while
 * reaching different states. The gate compares BYTES, so output separation is the property, and the rate
 * column is here only as evidence the move fired at all.
 * ⛔ An earlier draft of this comment quoted a monotonic 57.5 / 52.5 / 50.0 / 47.5 — those were measured on
 * a DIFFERENT fixture (a scratch Python generator with a different PRNG) and were carried over when this
 * script was written. They were corrected by re-running against this script's actual output. *A
 * measurement inherited across a change of generator is not a measurement.*
 *
 * ⛔ **THE ACCEPTANCE CRITERION FOR ANY CORPUS MEMBER IS A SEPARATION MEASUREMENT, NOT A SIZE.**  A
 * fixture that cannot express the mechanism certifies nothing about it, however many cuts it runs.  Do
 * not add a member here without the numbers showing it separates the thing its row is about.
 *
 * Usage:  node scripts/fixtures/gen-multifamily.mjs <outdir>
 */
import * as fs from 'node:fs';
import * as path from 'node:path';

/** Explicit 32-bit LCG (Numerical Recipes constants) — reproducible against THIS FILE, not a library. */
function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

const TAXA = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];
/** 8 taxa ⇒ ~2n−6 = 10 candidate target edges per prune, where 4 taxa give a handful. */
const NEWICK =
  '(((A:0.30,B:0.35)P:0.20,(C:0.40,D:0.25)Q:0.18)U:0.22,((E:0.28,F:0.33)R:0.21,(G:0.37,H:0.26)S:0.19)V:0.24)Root;';
const COLUMNS = 30;
/** Per-site divergence probability: high enough that the carried-logSub scores genuinely differ by edge. */
const P_DIVERGE = 0.18;

function family(seed) {
  const rnd = lcg(seed);
  const base = Array.from({ length: COLUMNS }, () => 'ACGT'[Math.floor(rnd() * 4)]);
  const rows = {};
  for (const t of TAXA) {
    const s = base.slice();
    for (let i = 0; i < COLUMNS; i++) if (rnd() < P_DIVERGE) s[i] = 'ACGT'[Math.floor(rnd() * 4)];
    rows[t] = s.join('');
  }
  return rows;
}

function stockholm(rows) {
  // ⛔ The `#=GF NH` line is REQUIRED on every `--families` member: without it the reference dies at
  //    parseStockholm ("No #=GF NH line found") AFTER printing its initial log-likelihood, which reads
  //    like a kernel failure and is not.  Three invalid probes were spent discovering that.
  return ['# STOCKHOLM 1.0', `#=GF NH ${NEWICK}`, ...TAXA.map((t) => `${t} ${rows[t]}`), '//', ''].join('\n');
}

const outDir = process.argv[2];
if (!outDir) {
  console.error('usage: node scripts/fixtures/gen-multifamily.mjs <outdir>');
  process.exit(2);
}
fs.mkdirSync(outDir, { recursive: true });
// ⚠ The two seeds are part of the fixture's identity: change them and the content address changes.
for (const [i, seed] of [11, 29].entries()) {
  const p = path.join(outDir, `mf8-fam${i}.sto`);
  fs.writeFileSync(p, stockholm(family(seed)));
  console.log(`wrote ${p}`);
}
