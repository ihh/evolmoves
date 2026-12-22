/**
 * `init` warm-start pipeline — native binary == TS CLI byte-for-byte.
 *
 * Spawns BOTH the native `evolmoves init` and `npx tsx ts/cli/evolmoves.ts init` on the SAME
 * input FASTA + dense DNA model (fixed --seed) and asserts the output Stockholm (`-o` file) is
 * byte-for-byte equal, for:
 *   - the `fsa` aligner (pair_posteriors → sequence_annealing),
 *   - the `viterbi-sl` aligner (Viterbi @ t_ML + single-linkage; the DEFAULT),
 *   - a PRE-ALIGNED input (skip-annealing path),
 *   - a `--newick`-supplied tree (skip BioNJ),
 *   - the missing-file error contract.
 *
 * The pipeline's only RNG is `select_pairs`; with ≤16 seqs + `auto` strategy it takes
 * `select_pairs_full` (no RNG), so the result is deterministic.  Sequences are WELL-CONDITIONED
 * (moderate divergence) so the pre-existing ≤1-ULP joint-distance residual (see
 * fsa-distance-expm-shared-pade) can't flip a BioNJ near-tie — robust whether the TS CLI runs the
 * wasm FSA backend (= the same Rust kernels the native binary calls) or the pure-TS reference.
 *
 * DEFERRED-BY-NAME (native init): codon/multi-char-alphabet init; the mixture
 * `getRepresentativeDense` model path.
 *
 * ⚠ TWO entries LEFT this list: the `profile-nj` aligner is exercised above (it was described as
 * deferred in three places while being fully implemented and exiting 0), and the IUPAC-collapse
 * TOLERANT DECODE shipped as W6.A-5 — see the second describe below.
 */
import { describe, test, expect } from '@jest/globals';
import { spawnSync } from 'child_process';
import * as crypto from 'crypto';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');

function runNative(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync(NATIVE, ['--reproducible', 'init', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}
function runTS(args: string[]): ReturnType<typeof spawnSync> {
  return spawnSync('npx', ['tsx', CLI, 'init', ...args], { encoding: 'utf-8', timeout: 120000, cwd: REPO });
}

// Dense DNA model (ts/submat loadModel format): full off-diagonal subrate + rootprob + indel.
// A ts/tv-biased GTR-ish Q so the warm-start distances are non-trivial.
const A = ['A', 'C', 'G', 'T'];
function dnaSubrate(): Record<string, Record<string, number>> {
  const off: Record<string, number> = { AC: 0.6, AG: 1.8, AT: 0.5, CA: 0.6, CG: 0.7, CT: 1.9, GA: 1.8, GC: 0.7, GT: 0.6, TA: 0.5, TC: 1.9, TG: 0.6 };
  const m: Record<string, Record<string, number>> = {};
  for (const i of A) { m[i] = {}; for (const j of A) if (i !== j) m[i][j] = off[`${i}${j}`]; }
  return m;
}
const MODEL = {
  alphabet: 'ACGT',
  subrate: dnaSubrate(),
  rootprob: { A: 0.3, C: 0.2, G: 0.25, T: 0.25 },
  insrate: 0.03, delrate: 0.035, insextprob: 0.5,
};

// Well-conditioned UNALIGNED DNA (moderate divergence, two clear groups).
const FASTA_UNALIGNED = [
  '>A', 'ACGTACAGTTGCACGTACGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>B', 'ACGTACAGTTGCACGTTCGATCGATCGCATGCATGCAACGTAGCATCGA',
  '>C', 'ACGTACAGTTGCACGTACGATCGATCCATGCATTCAACGTTAGCATGGA',
  '>D', 'ACGTACAGTAGCACGTACGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '',
].join('\n');

// Pre-aligned (equal length + gaps).
const FASTA_ALIGNED = [
  '>A', 'ACGTACAGTTGCACGT-CGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '>B', 'ACGTACAGTTGCACGTTCGATCGATCGCATGCATGCAACGT-AGCATCGA',
  '>C', 'ACGTACAGTTGCACGT-CGATCGATCCATGCATTCAACGTTAGCATGGA-',
  '>D', 'ACGTACAGTAGCACGT-CGATCGATCGCATGCATGCAACGTTAGCATCGA',
  '',
].join('\n');

// A 4-leaf Newick (names match the FASTA) for the --newick path.
const NEWICK = '((A:0.1,B:0.12)P:0.05,(C:0.15,D:0.11)Q:0.06)R;\n';

function tmp(name: string, body: string): string {
  const p = path.join(os.tmpdir(), `init-native-${name}-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  fs.writeFileSync(p, body);
  return p;
}

const maybe = fs.existsSync(NATIVE) ? describe : describe.skip;

maybe('port-debt B-2: the aligners are DISCRIMINATED, and all three agree cross-tier', () => {
  /**
   * ⛔⛔ THE LOOP BELOW WAS VACUOUS FOR THE ALIGNER IT NAMES.  ✔ MEASURED 2026-12-21: on
   * `FASTA_UNALIGNED` — and on two other fixtures tried — `viterbi-sl`, `fsa` and `profile-nj`
   * produce the **IDENTICAL sha256**, so a cell that merely runs `--aligner fsa` cross-tier would
   * pass with the FSA aligner entirely broken.  CLAUDE.md already records the same convergence for
   * the golden cell (*"three cells would buy nothing"*); what it did not record is that the
   * CROSS-TIER cell inherits the blindness.
   *
   * ★ This fixture SEPARATES them — three aligners, three different answers — so the cross-tier
   * claim is about work the FSA path actually did.  It is a `simulate --seed 3` draw along
   * `((A:0.5,B:0.5):0.4,(C:0.5,D:0.5):0.4)` with the gaps stripped: divergent enough that the
   * alignment is genuinely ambiguous, which is what makes the decoders disagree.
   *
   * ⚠ WHY THIS CELL EXISTS AT ALL — it is the enforcement half of port-debt **B-2**, and it
   * CORRECTS that row.  B-2 reads: *"`fsa/amap.rs` is the crate's last uncanonicalised
   * float-over-hash-map sum … UNBLOCKED BY: nothing; it is a small, self-contained
   * canonicalisation."*  ✔ MEASURED, that disposition is wrong in its consequence: the maps are
   * `FxHashMap` (a DETERMINISTIC hasher, not randomly seeded), so the order is arbitrary but
   * STABLE — and the native and the reference agree BYTE-FOR-BYTE on this fixture today.  Sorting
   * the sum would change its float association and could therefore BREAK a measured cross-tier
   * identity rather than fix anything.  ⇒ canonicalising `amap.rs` is a RE-BASELINE decision, not a
   * tidy-up, and this cell is what would go red if someone took it for one.
   */
  const FIX = path.join(__dirname, '__data__', 'init-aligner-discriminating.fa');
  const ALIGNERS = ['viterbi-sl', 'fsa', 'profile-nj'];

  test('the three aligners produce DIFFERENT output (or every cell below is vacuous)', () => {
    const model = path.join(__dirname, '__data__', 'lg.json');
    const shas = ALIGNERS.map((a) => {
      const o = tmp(`disc-${a}`, '');
      const r = runNative(['-i', FIX, '-m', model, '--aligner', a, '-s', '42', '-o', o, '-q']);
      expect(r.status).toBe(0);
      return crypto.createHash('sha256').update(fs.readFileSync(o)).digest('hex');
    });
    expect(new Set(shas).size).toBe(ALIGNERS.length);
  }, 300_000);

  for (const aligner of ALIGNERS) {
    test(`--aligner ${aligner}: native == TS byte-for-byte on the discriminating fixture`, () => {
      const model = path.join(__dirname, '__data__', 'lg.json');
      const on = tmp('disc-on', '');
      const ot = tmp('disc-ot', '');
      const args = (o: string) => ['-i', FIX, '-m', model, '--aligner', aligner, '-s', '42', '-o', o, '-q'];
      const n = runNative(args(on));
      const t = runTS(args(ot));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(on)).toEqual(fs.readFileSync(ot));
    }, 300_000);
  }
});

maybe('native init == TS CLI (byte-for-byte)', () => {
  for (const aligner of ['viterbi-sl', 'fsa', 'profile-nj']) {
    test(`unaligned DNA, --aligner ${aligner}, byte-identical Stockholm`, () => {
      const model = tmp('model', JSON.stringify(MODEL));
      const fasta = tmp('unaligned', FASTA_UNALIGNED);
      const on = tmp('on', '');
      const ot = tmp('ot', '');
      try {
        const args = (o: string) => ['-i', fasta, '-m', model, '--aligner', aligner, '-s', '42', '-o', o, '-q'];
        const n = runNative(args(on));
        const t = runTS(args(ot));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
      } finally {
        [model, fasta, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
      }
    }, 120000);
  }

  test('pre-aligned input (skip annealing) byte-identical', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    const fasta = tmp('aligned', FASTA_ALIGNED);
    const on = tmp('on', '');
    const ot = tmp('ot', '');
    try {
      const args = (o: string) => ['-i', fasta, '-m', model, '-s', '42', '-o', o, '-q'];
      const n = runNative(args(on));
      const t = runTS(args(ot));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
    } finally {
      [model, fasta, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
    }
  }, 120000);

  test('--newick supplied tree (skip BioNJ) byte-identical', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    const fasta = tmp('unaligned', FASTA_UNALIGNED);
    const nwk = tmp('nwk', NEWICK);
    const on = tmp('on', '');
    const ot = tmp('ot', '');
    try {
      const args = (o: string) => ['-i', fasta, '-m', model, '--newick', nwk, '--aligner', 'viterbi-sl', '-s', '42', '-o', o, '-q'];
      const n = runNative(args(on));
      const t = runTS(args(ot));
      expect(n.status).toBe(0);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
    } finally {
      [model, fasta, nwk, on, ot].forEach(p => { try { fs.unlinkSync(p); } catch { /* */ } });
    }
  }, 120000);

  test('error contract: missing input FASTA (exit 1)', () => {
    const model = tmp('model', JSON.stringify(MODEL));
    try {
      const n = runNative(['-i', '/no/such/input.fasta', '-m', model]);
      expect(n.status).toBe(1);
      expect(String(n.stderr).toLowerCase()).toContain('not found');
    } finally {
      try { fs.unlinkSync(model); } catch { /* */ }
    }
  }, 60000);
});

// ═══════════════════════════════════════════════════════════════════════════════════════════════════
// W6.A-5 — the TOLERANT two-part decode.
// ═══════════════════════════════════════════════════════════════════════════════════════════════════

/** `ts/__tests__/__data__/lg.json` — a real LOWERCASE protein model, so the case rule is exercised. */
const LG = path.resolve(__dirname, '__data__', 'lg.json');

/** The same model with every symbol uppercased, to exercise the OTHER branch of the case rule. */
function lgUppercased(): string {
  const d = JSON.parse(fs.readFileSync(LG, 'utf-8'));
  const up = {
    ...d,
    alphabet: (d.alphabet as string).toUpperCase(),
    rootprob: Object.fromEntries(Object.entries(d.rootprob).map(([k, v]) => [k.toUpperCase(), v])),
    subrate: Object.fromEntries(Object.entries(d.subrate as Record<string, Record<string, number>>)
      .map(([k, row]) => [k.toUpperCase(), Object.fromEntries(Object.entries(row).map(([k2, v2]) => [k2.toUpperCase(), v2]))])),
  };
  return tmp('lgUP', JSON.stringify(up));
}

const prot = (b: string) => [`>a`, 'ARND', `>b`, `ARN${b}`, `>c`, 'ARNC', `>d`, 'ARNE', ''].join('\n');

maybe('native init tolerant decode == TS CLI (W6.A-5)', () => {
  /**
   * ⛔ **THE DEFECT.** The native `init` indexed the BASE alphabet directly and died
   * `Error: Symbol 'X' not in alphabet arndcqeghilkmfpstwyv` on any degenerate or unknown residue,
   * while the reference RUNS the same input and writes the code through. So the native `init` was
   * STRICTER than the reference's DEFAULT — a capability narrowing — and adding `--strict-input`
   * alone would have made the flag a no-op (the shape W6.A-3 had just repaired).
   *
   * ★ **PROTEIN, deliberately.** A measured DNA/binary/RNA `init` carries a PRE-EXISTING native-vs-TS
   * tree divergence on an ill-conditioned fixture — the ≤1-ULP joint-distance residual this file's own
   * header already documents, which can flip a BioNJ near-tie. Protein is byte-identical even on the
   * maximally-tied fixture below, so a protein case tests the DECODE rather than the distance kernel.
   * (The DNA cases above use a well-conditioned fixture for the same reason.)
   */
  test('every extended protein code is PRESERVED, byte-identically to the reference', () => {
    // All five IUPAC protein codes plus the wildcard. The brief said "preserves X"; the reference
    // preserves all SIX, which is what this asserts.
    for (const code of ['X', 'B', 'Z', 'J', 'U', 'O']) {
      const fasta = tmp(`deg${code}`, prot(code));
      const on = tmp('on', ''); const ot = tmp('ot', '');
      try {
        const args = (o: string) => ['-i', fasta, '-m', LG, '-s', '42', '-o', o, '-q'];
        const n = runNative(args(on));
        const t = runTS(args(ot));
        expect(n.status).toBe(0);
        expect(t.status).toBe(0);
        const nb = fs.readFileSync(on, 'utf-8');
        expect(nb).toBe(fs.readFileSync(ot, 'utf-8'));
        // ...and the code really is in the output, LOWERCASED to the model alphabet's case — so the
        // byte equality above is not two tiers agreeing on having dropped it.
        expect(nb).toContain(`b arn${code.toLowerCase()}`);
      } finally {
        for (const f of [fasta, on, ot]) { try { fs.unlinkSync(f); } catch { /* */ } }
      }
    }
  }, 300000);

  test('an unknown character becomes the WILDCARD; the three gap chars and `*` are skipped', () => {
    const cases: Array<[string, string, string]> = [
      // label, input row for `b`, the expected `b` output row
      ['unknown ?', 'ARN?', 'b arnx'],
      ['unknown @', 'ARN@', 'b arnx'],
      ['unknown 1', 'ARN1', 'b arnx'],
      // ★ `*` is this project's OWN internal-node placeholder, so before W6.A-5 the native `init`
      //   could not re-read its own writer's output. It is skipped BEFORE the tolerance check.
      ['placeholder *', 'ARN*', 'b arn-'],
    ];
    for (const [label, row, expected] of cases) {
      const fasta = tmp('unk', ['>a', 'ARND', '>b', row, '>c', 'ARNC', '>d', 'ARNE', ''].join('\n'));
      const on = tmp('on', ''); const ot = tmp('ot', '');
      try {
        const args = (o: string) => ['-i', fasta, '-m', LG, '-s', '42', '-o', o, '-q'];
        expect(runNative(args(on)).status).toBe(0);
        expect(runTS(args(ot)).status).toBe(0);
        const nb = fs.readFileSync(on, 'utf-8');
        if (nb !== fs.readFileSync(ot, 'utf-8')) throw new Error(`${label}: tiers differ\n${nb}`);
        if (!nb.includes(expected)) throw new Error(`${label}: expected row ${expected}, got:\n${nb}`);
      } finally {
        for (const f of [fasta, on, ot]) { try { fs.unlinkSync(f); } catch { /* */ } }
      }
    }
    // The three CENTRAL gap chars all normalise to `-`. ⚠ `~` is the one the untolerant encoder did
    // not know about (it hardcodes `-`/`.`), so this is a third member of the same narrowing.
    const gaps = tmp('gaps', ['>a', 'ARND', '>b', 'AR-D', '>c', 'AR.D', '>d', 'AR~D', ''].join('\n'));
    const on = tmp('on', ''); const ot = tmp('ot', '');
    try {
      const args = (o: string) => ['-i', gaps, '-m', LG, '-s', '42', '-o', o, '-q'];
      expect(runNative(args(on)).status).toBe(0);
      expect(runTS(args(ot)).status).toBe(0);
      expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
    } finally {
      for (const f of [gaps, on, ot]) { try { fs.unlinkSync(f); } catch { /* */ } }
    }
  }, 300000);

  /**
   * ★★ **THE LOAD-BEARING ONE: the COLLAPSE MAP is part of the answer, not a cosmetic stand-in.**
   *
   * The pipeline cannot see a residue index ≥ A, so a degenerate code collapses to the FIRST base of
   * its IUPAC expansion — `B: ['D','N']` → `d`, which is base index 3, NOT the lowest constituent
   * index (`n` = 2). That choice decides the guide distances and therefore the TREE. A gate checking
   * only the residue letters would pass a wrong collapse map, so this one asserts the `#=GF NH` line
   * of a `B` input equals that of a `D` input and DIFFERS from an `N` input.
   */
  test('the collapse representative is the FIRST expansion base, and it decides the tree', () => {
    const nh = (row: string): string => {
      const fasta = tmp('coll', prot(row));
      const o = tmp('o', '');
      try {
        expect(runNative(['-i', fasta, '-m', LG, '-s', '42', '-o', o, '-q']).status).toBe(0);
        const line = fs.readFileSync(o, 'utf-8').split('\n').find(l => l.startsWith('#=GF NH'));
        if (!line) throw new Error('no #=GF NH line');
        return line;
      } finally {
        for (const f of [fasta, o]) { try { fs.unlinkSync(f); } catch { /* */ } }
      }
    };
    // `B` expands to ['D','N'] in IUPAC-table order ⇒ collapses to D.
    expect(nh('B')).toBe(nh('D'));
    expect(nh('B')).not.toBe(nh('N'));
    // The CONTROL that keeps the inequality meaningful: two genuinely different bases differ.
    expect(nh('D')).not.toBe(nh('N'));
    // `X` is the full wildcard, whose expansion is every base in order ⇒ collapses to base 0 (`a`).
    expect(nh('X')).toBe(nh('A'));
  }, 300000);

  test('--strict-input accepts KNOWN codes and gaps, and refuses only an unknown character', () => {
    // ⚠ "Strict" means "must be a known code", NOT "must be canonical": `X`/`B` ARE in the extended
    //   alphabet, so `decode_residue` returns before consulting the mode. A `--strict-input` that
    //   rejected `X` would be a different flag wearing the same name.
    for (const [row, shouldRefuse] of [['ARNX', false], ['ARNB', false], ['AR-D', false], ['ARN?', true], ['ARN@', true]] as Array<[string, boolean]>) {
      const fasta = tmp('strict', ['>a', 'ARND', '>b', row, '>c', 'ARNC', '>d', 'ARNE', ''].join('\n'));
      const o = tmp('o', '');
      try {
        const n = runNative(['-i', fasta, '-m', LG, '--strict-input', '-s', '42', '-o', o, '-q']);
        const t = runTS(['-i', fasta, '-m', LG, '--strict-input', '-s', '42', '-o', tmp('ot', ''), '-q']);
        if (shouldRefuse) {
          expect(n.status).toBe(1);
          // The reference's message, verbatim — including the EXTENDED alphabet it names.
          expect(n.stderr ?? '').toContain("not in alphabet 'arndcqeghilkmfpstwyvBZJUOX'");
          expect(n.stderr ?? '').toContain('run without --strict-input');
          expect(t.status).not.toBe(0);
          // ⚠ The MESSAGE matches; the stderr STREAM does not and must not be asserted equal. The
          //   reference's refusal is an UNCAUGHT NODE THROW (stack trace + `Node.js vNN` footer); the
          //   native prints one clean `Error:` line. The native is the better tier here, so this is a
          //   DECLARED difference rather than something to match.
          expect(t.stderr ?? '').toContain('not in alphabet');
        } else {
          expect(n.status).toBe(0);
          expect(t.status).toBe(0);
        }
      } finally {
        try { fs.unlinkSync(fasta); } catch { /* */ }
        try { fs.unlinkSync(o); } catch { /* */ }
      }
    }
  }, 300000);

  test('the output case follows the MODEL alphabet, both directions', () => {
    // A LOWERCASE model writes `arnb`; an UPPERCASE model writes `ARNB`. The reference stores the
    // IUPAC codes uppercase and lowercases them at render time only when the base is all-lowercase —
    // measured, since its own --strict-input message names the alphabet as `…wyvBZJUOX`.
    const fasta = tmp('case', prot('B'));
    const up = lgUppercased();
    const onL = tmp('onL', ''); const otL = tmp('otL', '');
    const onU = tmp('onU', ''); const otU = tmp('otU', '');
    try {
      expect(runNative(['-i', fasta, '-m', LG, '-s', '42', '-o', onL, '-q']).status).toBe(0);
      expect(runTS(['-i', fasta, '-m', LG, '-s', '42', '-o', otL, '-q']).status).toBe(0);
      expect(fs.readFileSync(onL, 'utf-8')).toBe(fs.readFileSync(otL, 'utf-8'));
      expect(fs.readFileSync(onL, 'utf-8')).toContain('b arnb');

      expect(runNative(['-i', fasta, '-m', up, '-s', '42', '-o', onU, '-q']).status).toBe(0);
      expect(runTS(['-i', fasta, '-m', up, '-s', '42', '-o', otU, '-q']).status).toBe(0);
      expect(fs.readFileSync(onU, 'utf-8')).toBe(fs.readFileSync(otU, 'utf-8'));
      expect(fs.readFileSync(onU, 'utf-8')).toContain('b ARNB');
    } finally {
      for (const f of [fasta, up, onL, otL, onU, otU]) { try { fs.unlinkSync(f); } catch { /* */ } }
    }
  }, 300000);

  test('NO REGRESSION: canonical-only input is unchanged, and a PRE-ALIGNED degenerate input works', () => {
    // ⛔ The restore is GATED on an observed code actually being present (the reference's own
    //    condition), so with clean input the alphabet argument and the history are untouched. That
    //    gate IS the byte-neutrality guarantee for every pre-existing `init` output.
    const clean = tmp('clean', ['>a', 'ARND', '>b', 'ARNC', '>c', 'ARNE', '>d', 'ARNG', ''].join('\n'));
    // A PRE-ALIGNED input takes the other branch of the encode (it also builds a column map).
    const prealigned = tmp('prealigned', ['>a', 'ARND-C', '>b', 'ARNB-C', '>c', 'ARN-CC', '>d', 'ARNE-C', ''].join('\n'));
    for (const fasta of [clean, prealigned]) {
      const on = tmp('on', ''); const ot = tmp('ot', '');
      try {
        const args = (o: string) => ['-i', fasta, '-m', LG, '-s', '42', '-o', o, '-q'];
        expect(runNative(args(on)).status).toBe(0);
        expect(runTS(args(ot)).status).toBe(0);
        expect(fs.readFileSync(on, 'utf-8')).toBe(fs.readFileSync(ot, 'utf-8'));
      } finally {
        for (const f of [on, ot]) { try { fs.unlinkSync(f); } catch { /* */ } }
      }
    }
    for (const f of [clean, prealigned]) { try { fs.unlinkSync(f); } catch { /* */ } }
  }, 300000);
});
