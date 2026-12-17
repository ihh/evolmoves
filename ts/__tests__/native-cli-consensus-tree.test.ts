/**
 * §I7 consensus-tree — the native `evolmoves consensus-tree` subcommand reproduces the TS CLI
 * BYTE-FOR-BYTE.  The maximum-clade-credibility (MCC) tree is a pure content-derived readout of a
 * posterior trace (clade support = fraction of sampled trees containing each clade; the MCC tree is the
 * SAMPLED topology maximising Σ log P(clade)) — no RNG — so this is the DIRECT native-vs-TS-CLI gate:
 * spawn BOTH the native binary and the TS CLI (npx tsx) on the SAME posterior trace + model and diff the
 * MCC Newick (stdout) + the `-o` prefix `.nex` + `.nwk` + `.clades.tsv`.  The per-sample branch-visit
 * order (which fixes the emitted child order + the Σ-log-support sum order) comes from each record's
 * `#=GF NH` Newick-parse order — the #12-class reproducibility seam.  Covers the stdout + `-o` forms + the
 * missing-input / missing-model / empty-trace error contract.  Skips if the native binary isn't built.
 */
import { spawnSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const BIN = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const TS_CLI = resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const ready = existsSync(BIN);

function runNative(args: string[]): { stdout: string; stderr: string; status: number } {
  const r = spawnSync(BIN, ['--reproducible', ...args], { encoding: 'utf8' });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status ?? -1 };
}
function runTS(args: string[]): { stdout: string; stderr: string; status: number } {
  const r = spawnSync('npx', ['tsx', TS_CLI, ...args], { encoding: 'utf8' });
  return { stdout: r.stdout ?? '', stderr: r.stderr ?? '', status: r.status ?? -1 };
}

(ready ? describe : describe.skip)(`§I7 native consensus-tree == TS CLI (${ready ? 'bin ok' : 'NO BIN'})`, () => {
  const dir = mkdtempSync(join(tmpdir(), 'evm-cons-'));

  // Model (only the alphabet is consulted) — a JC69-like DNA dense JSON.
  const model = join(dir, 'model.json');
  writeFileSync(model, JSON.stringify({
    alphabet: 'ACGT',
    subrate: {
      A: { C: 1 / 3, G: 1 / 3, T: 1 / 3 }, C: { A: 1 / 3, G: 1 / 3, T: 1 / 3 },
      G: { A: 1 / 3, C: 1 / 3, T: 1 / 3 }, T: { A: 1 / 3, C: 1 / 3, G: 1 / 3 },
    },
    rootprob: { A: 0.25, C: 0.25, G: 0.25, T: 0.25 },
    insrate: 0.05, delrate: 0.06, insextprob: 0.4,
  }));

  // Posterior trace: 5 records — 3 with ((A,B),(C,D)) (varied branch lengths), 2 with ((A,C),(B,D)).
  // ⇒ clades {A,B}+{C,D} support 3/5, {A,C}+{B,D} 2/5; the MCC winner is one of the (A,B)(C,D) trees.
  const trace = join(dir, 'trace.sto');
  const rec = (nh: string) =>
    `# STOCKHOLM 1.0\n#=GF NH ${nh}\nA ACGTACGT\nB ACG-ACGT\nC AC-TACGT\nD ACGTAC-T\n//\n`;
  writeFileSync(trace,
    rec('((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.25)R;') +
    rec('((A:0.32,B:0.38)P:0.18,(C:0.52,D:0.58)Q:0.22)R;') +
    rec('((A:0.28,B:0.44)P:0.24,(C:0.48,D:0.62)Q:0.26)R;') +
    rec('((A:0.35,C:0.45)P:0.22,(B:0.5,D:0.55)Q:0.2)R;') +
    rec('((A:0.3,C:0.4)P:0.25,(B:0.5,D:0.6)Q:0.2)R;'));

  test('MCC Newick to stdout: native == TS byte-for-byte', () => {
    const args = ['consensus-tree', '-i', trace, '-m', model, '-q'];
    const n = runNative(args);
    const t = runTS(args);
    expect(t.status).toBe(0);
    expect(n.status).toBe(0);
    expect(n.stdout).toBe(t.stdout);
  }, 60000);

  test('--output: native .nex + .nwk + .clades.tsv == TS byte-for-byte', () => {
    const natOut = join(dir, 'nat');
    const tsOut = join(dir, 'ts');
    const n = runNative(['consensus-tree', '-i', trace, '-m', model, '-o', natOut, '-q']);
    const t = runTS(['consensus-tree', '-i', trace, '-m', model, '-o', tsOut, '-q']);
    expect(t.status).toBe(0);
    expect(n.status).toBe(0);
    for (const ext of ['nex', 'nwk', 'clades.tsv']) {
      expect(readFileSync(`${natOut}.${ext}`, 'utf8')).toBe(readFileSync(`${tsOut}.${ext}`, 'utf8'));
    }
  }, 60000);

  // Error contract: same stderr + nonzero exit.
  const missing = join(dir, 'nope.sto');
  const emptyTrace = join(dir, 'empty.sto');
  writeFileSync(emptyTrace, '//\n//\n');
  const ERR: { name: string; args: string[] }[] = [
    { name: 'missing input trace', args: ['consensus-tree', '-i', missing, '-m', model] },
    { name: 'missing model file', args: ['consensus-tree', '-i', trace, '-m', missing] },
    { name: 'empty posterior trace', args: ['consensus-tree', '-i', emptyTrace, '-m', model, '-q'] },
  ];
  for (const c of ERR) {
    test(`error: ${c.name} — same stderr + nonzero exit`, () => {
      const n = runNative(c.args);
      const t = runTS(c.args);
      expect(t.status).not.toBe(0);
      expect(n.status).not.toBe(0);
      expect(n.stderr).toBe(t.stderr);
    }, 60000);
  }

  // ========================================================================
  // B-4 — THE `{:.N}` TIE CONVENTION, PINNED RATHER THAN AVOIDED.
  //
  // ⛔ Rust `{:.4}` rounds half-to-EVEN; JS `toFixed(4)` rounds half-AWAY-from-zero.  The owner
  //    DECIDED (2026-12-16) that **Rust is canonical**, so this is a DECLARED one-sided divergence:
  //    a cross-tier byte comparison of a rendered float that fails on a tie is RE-BASELINED, never
  //    "fixed" by re-implementing JS rounding in the port.
  // ⛔⛔ THIS CANNOT LIVE IN THE GOLDEN TIER, and the reason is structural rather than a choice:
  //    a golden cell's whole premise is byte-equality against the reference at mint, and
  //    `minted.declared_narrowing` — the one escape — is EXIT-CODE ONLY (`cli/golden.rs` refuses it
  //    on a non-refusal cell, and the `native-self` stamp is gated `layer == "exit-code"`).  So a
  //    by-design cross-tier difference on an ARTIFACT layer belongs in a jest cell that pins BOTH
  //    tiers' values — the shape this estate already uses for a declared divergence.
  //
  // ★ WHY THIS IS REACHABLE AND NOT LATENT.  `support = count / n_samples` (consensus.rs), so with
  //   a power-of-two sample count the support is a DYADIC rational `k/2^m` — which is exactly where
  //   an exact decimal tie lives.  A 32-record trace is an ordinary thing to produce.
  // ⚠ And only HALF of ties diverge: half-to-even and half-away agree whenever the digit BEFORE the
  //   cut is ODD.  Both halves are pinned below, so this cell cannot pass by comparing two values
  //   that were never going to differ.
  //
  // ⚠ The 5-record fixture above is the reason every OTHER cell here is green: `k/5` is never
  //   dyadic, so it can never tie.  Those cells are safe because of the fixture, not because the
  //   class is closed — which is what this block exists to say out loud.
  // ========================================================================
  describe('B-4 the {:.4} tie convention is PINNED (Rust half-to-even is canonical)', () => {
    // 32 records: `n` carry ((A,B),(C,D)), the rest ((A,C),(B,D)) ⇒ support = n/32, dyadic.
    const dyadicTrace = (name: string, nAB: number): string => {
      const f = join(dir, name);
      let out = '';
      for (let i = 0; i < 32; i++) {
        out += rec(i < nAB
          ? '((A:0.3,B:0.4)P:0.2,(C:0.5,D:0.6)Q:0.25)R;'
          : '((A:0.3,C:0.4)P:0.2,(B:0.5,D:0.6)Q:0.25)R;');
      }
      writeFileSync(f, out);
      return f;
    };

    test('DIVERGES at a tie whose predecessor is EVEN: 29/32 = 0.90625 ⇒ native 0.9062, TS 0.9063', () => {
      // 29/32 = 0.90625 exactly (dyadic).  4-dp cut is 0.9062|5; the digit before the cut is 2 (EVEN),
      // so half-to-even keeps it at 0.9062 while half-away-from-zero carries to 0.9063.
      expect(29 / 32).toBe(0.90625);                       // the tie is EXACT, not approximate
      const trace32 = dyadicTrace('tie29.sto', 29);
      const natOut = join(dir, 'tie29-nat');
      const tsOut = join(dir, 'tie29-ts');
      const n = runNative(['consensus-tree', '-i', trace32, '-m', model, '-o', natOut, '-q']);
      const t = runTS(['consensus-tree', '-i', trace32, '-m', model, '-o', tsOut, '-q']);
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nat = readFileSync(`${natOut}.clades.tsv`, 'utf8');
      const ts = readFileSync(`${tsOut}.clades.tsv`, 'utf8');
      // ⛔ Pin BOTH renderings by value.  If either tier's convention changes, this fails and the
      //    reader re-baselines deliberately instead of reaching for a rounding shim.
      expect(nat).toContain('0.9062');
      expect(ts).toContain('0.9063');
      expect(nat).not.toContain('0.9063');
      expect(ts).not.toContain('0.9062');
      expect(nat).not.toBe(ts);                            // non-vacuity: they really do differ
      // ...and ONLY on the rendered support column — the chain/readout itself agrees.
      expect(nat.replace(/0\.9062/g, 'X')).toBe(ts.replace(/0\.9063/g, 'X'));
    }, 120000);

    test('AGREES at a tie whose predecessor is ODD: 31/32 = 0.96875 ⇒ both 0.9688', () => {
      // The control that stops this block passing for the wrong reason: the SAME dyadic construction,
      // the SAME exact tie, and the two conventions coincide because the predecessor digit is 7 (ODD).
      expect(31 / 32).toBe(0.96875);
      const trace32 = dyadicTrace('tie31.sto', 31);
      const natOut = join(dir, 'tie31-nat');
      const tsOut = join(dir, 'tie31-ts');
      const n = runNative(['consensus-tree', '-i', trace32, '-m', model, '-o', natOut, '-q']);
      const t = runTS(['consensus-tree', '-i', trace32, '-m', model, '-o', tsOut, '-q']);
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      const nat = readFileSync(`${natOut}.clades.tsv`, 'utf8');
      expect(nat).toContain('0.9688');
      expect(nat).toBe(readFileSync(`${tsOut}.clades.tsv`, 'utf8'));
    }, 120000);
  });
});
