/**
 * BATCH G — THE CROSS-TIER RESUME GATE: the fix for the resume family's ZERO-HOP blindness.
 *
 * THE BLINDNESS THIS CLOSES.  The 2026-10-27 gate-blindness audit
 * (`doc/findings/gate-blindness-audit-2026-10-27.md`) found that the ENTIRE native resume family —
 * `native-cli-resume{,-cat,-gtr,-gy94,-indel,-mixdom,-mixture,-mode2,-percolumn,-scalar}.test.ts`,
 * 10 files / 33 tests — compares a NATIVE straight run to a NATIVE resumed run.  Both sides are the
 * same binary, so a systematic native-vs-TS divergence in the snapshot/restore path is reproduced
 * identically on both sides of the comparison and PASSES.  `native-cli-resume.test.ts`'s own header
 * says the TS tier's resume identity is gated separately (`cli-checkpoint-resume.test.ts`), so no file
 * anywhere compared a RESUMED native chain against a RESUMED TS chain.
 *
 * ★ PLAN CORRECTION / why this gate turned out to be constructible.  The obvious objection is that a
 * cross-tier resume gate needs CHECKPOINT INTEROP, which is deferred-by-name (the native writes a
 * self-consistent Rust-internal `manifestDigest`, not the TS-exact sha256).  It does not: each tier
 * resumes ITS OWN checkpoint, and the four-way comparison still pins the thing that matters.
 *
 *     native-straight == TS-straight     (already gated elsewhere — the baseline)
 *     native-straight == native-resume   (what the existing zero-hop gates prove)
 *     TS-straight     == TS-resume       (what cli-checkpoint-resume proves)
 *     ★ native-resume == TS-resume       (gated by NOTHING before this file)
 *
 * The fourth row is implied by the first three ONLY IF all three hold; asserting it directly is what
 * makes a divergence that appears on BOTH sides of a same-tier comparison visible.  All four are
 * asserted per family below, so the gate also reports WHICH leg broke.
 *
 * ★ THREE TS DEFECTS THIS GATE FOUND, pinned in the second describe.  Running the sweep surfaced
 * compositions where the NATIVE resumes correctly and the TS reference does not:
 *   - `--sample-gy-omega` / `--sample-site-omega` (any codon owner): TS writes a checkpoint (exit 0)
 *     and then DIES on resume with `Error: Symbol 'T' not in alphabet` — the snapshot stores codon
 *     sequences and the resume decodes them against the nucleotide alphabet.
 *   - `--summed-out-msa`: TS writes a checkpoint (exit 0) and then dies with
 *     `Error: unknown StateSlot kind: 'AncestralSeqs'` — an unregistered slot codec.  The native
 *     REFUSES the checkpoint-writing run upfront instead, by name, which is the better behaviour
 *     (a checkpoint that cannot be resumed should not be written) but IS a divergence.
 * These are TS-side defects, not port gaps; they are pinned so the gate fails when TS is fixed and the
 * families can move up into the parity sweep.
 *
 * Native is spawned with `--reproducible` (the Audit/ledger tier).
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const DATA = path.join(__dirname, '__data__');
const LG = path.join(DATA, 'lg.json');
const ECM = path.join(DATA, 'ecm-rest.json');

const runNative = (a: string[]) =>
  spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const runTS = (a: string[]) =>
  spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 420000, cwd: REPO });

const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const DNA_NWK = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const DNA_ROWS = ['A ACGTACGTAC', 'B ACGTACGTTC', 'C AGGTACGTAC', 'D ACGTACCTAC'].join('\n');

const N = 100;
const SPLIT = 40;

interface Family {
  name: string;
  flags: string[];
  model?: string;
  input: 'prot' | 'codon' | 'dna';
}

/** The families whose resume is byte-identical ACROSS TIERS — measured by Batch G. */
const FAMILIES: Family[] = [
  { name: 'base TKF92', flags: [], input: 'dna' },
  { name: '--sample-indel', flags: ['--sample-indel'], input: 'dna' },
  { name: '--gtr (+exch)', flags: ['--gtr', '--weight-gtr-exch', '1'], input: 'dna' },
  { name: '--gamma 4', flags: ['--gamma', '4'], input: 'dna' },
  { name: '--sample-cat', flags: ['--sample-cat'], model: LG, input: 'prot' },
  { name: '--mixdom', flags: ['--mixdom'], model: LG, input: 'prot' },
  { name: '--sample-raser', flags: ['--sample-raser'], model: LG, input: 'prot' },
];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(
  `Batch G cross-tier resume: native-RESUME == TS-RESUME [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir: string;
    const inputs: Record<string, string> = {};
    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-xresume-'));
      inputs.prot = path.join(dir, 'prot.sto');
      inputs.codon = path.join(dir, 'codon.sto');
      inputs.dna = path.join(dir, 'dna.sto');
      fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
      fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
      fs.writeFileSync(inputs.dna, `# STOCKHOLM 1.0\n#=GF NH ${DNA_NWK}\n${DNA_ROWS}\n//\n`);
    });

    for (const f of FAMILIES) {
      test(`${f.name}: all four legs byte-identical (incl. native-resume == TS-resume)`, () => {
        const tag = f.name.replace(/\W+/g, '_');
        const p = (s: string) => path.join(dir, `${tag}-${s}`);
        const common = (iters: number, o: string, extra: string[]) => [
          '--input', inputs[f.input],
          ...(f.model ? ['-m', f.model] : ['--alphabet', f.input === 'dna' ? 'dna' : 'protein']),
          '--seed', '42', '--iterations', String(iters), ...f.flags, '-o', o, ...extra,
        ];

        // Leg 1 + 2: the two straight runs.
        const nStr = runNative(common(N, p('n-str.sto'), []));
        const tStr = runTS(common(N, p('t-str.sto'), []));
        expect(nStr.status).toBe(0);
        expect(tStr.status).toBe(0);

        // Leg 3: native split + resume (its OWN checkpoint — no interop needed).
        const nP1 = runNative(common(SPLIT, p('n-p1.sto'), ['--checkpoint', p('n.ckpt')]));
        expect(nP1.status).toBe(0);
        const nRes = runNative(common(N - SPLIT, p('n-res.sto'), ['--resume', p('n.ckpt')]));
        expect(nRes.status).toBe(0);

        // Leg 4: TS split + resume (its OWN checkpoint).
        const tP1 = runTS(common(SPLIT, p('t-p1.sto'), ['--checkpoint', p('t.ckpt')]));
        expect(tP1.status).toBe(0);
        const tRes = runTS(common(N - SPLIT, p('t-res.sto'), ['--resume', p('t.ckpt')]));
        expect(tRes.status).toBe(0);

        const R = (s: string) => fs.readFileSync(p(s), 'utf-8');
        // Reported separately so a failure names WHICH leg broke.
        expect(R('n-str.sto')).toBe(R('t-str.sto'));   // baseline: straight parity
        expect(R('n-res.sto')).toBe(R('n-str.sto'));    // what the zero-hop gates prove
        expect(R('t-res.sto')).toBe(R('t-str.sto'));    // what cli-checkpoint-resume proves
        expect(R('n-res.sto')).toBe(R('t-res.sto'));    // ★ gated by NOTHING before this file
      });
    }
  },
);

/**
 * The TS resume defects the sweep found.  Each is pinned so the gate FAILS when TS is fixed, which is the
 * signal to promote the family into `FAMILIES` above.
 *
 * ★ 2026-10-29 — THAT SIGNAL FIRED, AND THE CODON FAMILY IS PROMOTED.  The two codon cells below asserted
 * `tRes.status).not.toBe(0)` plus `stderr` containing "not in alphabet", pinning a REAL TS defect:
 * `cigarTreeToHistory` read the stored sequence one CHARACTER at a time, so TS `--resume` on a codon
 * fixture died while the native resumed fine (the native was the SUPERSET).  That is now FIXED — the
 * reader routes through the shared `alphabetTokenWidth` + `tokenizeFixedWidth` — so these two cells are
 * upgraded from "TS fails" to the strictly stronger FOUR-LEG cross-tier assertion the `FAMILIES` block
 * uses: native-straight == TS-straight, native-resume == native-straight, TS-resume == TS-straight, and
 * native-resume == TS-resume.  The defect was OWNER-INDEPENDENT (it reproduced with no plugin flag), so
 * `cli-checkpoint-resume.test.ts` carries the owner-free codon continuity cell as well.
 */
(ready ? describe : describe.skip)('Batch G: TS-side resume defects found by the cross-tier sweep', () => {
  let dir: string;
  const inputs: Record<string, string> = {};
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-xresume-bug-'));
    inputs.prot = path.join(dir, 'prot.sto');
    inputs.codon = path.join(dir, 'codon.sto');
    fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
    fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
  });

  for (const [label, flags] of [
    ['--sample-gy-omega', ['--sample-gy-omega']],
    ['--sample-site-omega', ['--sample-site-omega']],
  ] as Array<[string, string[]]>) {
    test(`${label} on a CODON alphabet: native-straight == TS-straight == native-resume == TS-resume`, () => {
      const p = (s: string) => path.join(dir, `${label.replace(/\W+/g, '_')}-${s}`);
      const common = (iters: number, o: string, extra: string[]) => [
        '--input', inputs.codon, '-m', ECM, '--seed', '42', '--iterations', String(iters),
        ...flags, '-o', o, ...extra,
      ];
      // The native half WORKS: straight == resume, both exit 0.
      const nStr = runNative(common(N, p('n-str.sto'), []));
      const nP1 = runNative(common(SPLIT, p('n-p1.sto'), ['--checkpoint', p('n.ckpt')]));
      const nRes = runNative(common(N - SPLIT, p('n-res.sto'), ['--resume', p('n.ckpt')]));
      expect(nStr.status).toBe(0);
      expect(nP1.status).toBe(0);
      expect(nRes.status).toBe(0);
      expect(fs.readFileSync(p('n-res.sto'), 'utf-8')).toBe(fs.readFileSync(p('n-str.sto'), 'utf-8'));

      // The TS half now resumes too (it used to crash decoding the first codon).
      const tStr = runTS(common(N, p('t-str.sto'), []));
      const tP1 = runTS(common(SPLIT, p('t-p1.sto'), ['--checkpoint', p('t.ckpt')]));
      const tRes = runTS(common(N - SPLIT, p('t-res.sto'), ['--resume', p('t.ckpt')]));
      expect(tStr.status).toBe(0);
      expect(tP1.status).toBe(0);
      // The DECISIVE assertion: this is the exact failure the cell used to pin.
      expect(tRes.stderr ?? '').not.toContain('not in alphabet');
      expect(tRes.status).toBe(0);
      const R = (f: string) => fs.readFileSync(p(f), 'utf-8');
      // Reported as four separate legs so a failure names WHICH one broke.
      expect(R('n-str.sto')).toBe(R('t-str.sto'));   // straight parity
      expect(R('n-res.sto')).toBe(R('n-str.sto'));   // native straight == native resume
      expect(R('t-res.sto')).toBe(R('t-str.sto'));   // TS straight == TS resume (newly possible)
      expect(R('n-res.sto')).toBe(R('t-res.sto'));   // ★ the cross-tier leg
    });
  }

  test("TS resume under --summed-out-msa dies on an unregistered slot codec ('AncestralSeqs'); the native REFUSES the write upfront", () => {
    const p = (s: string) => path.join(dir, `so-${s}`);
    const common = (iters: number, o: string, extra: string[]) => [
      '--input', inputs.prot, '-m', LG, '--seed', '42', '--iterations', String(iters),
      '--summed-out-msa', '-o', o, ...extra,
    ];
    // Native: refuses the CHECKPOINT-WRITING run by name — a checkpoint it cannot resume is not written.
    const nP1 = runNative(common(SPLIT, p('n-p1.sto'), ['--checkpoint', p('n.ckpt')]));
    expect(nP1.status).toBe(1);
    expect(nP1.stderr ?? '').not.toContain('panicked at');
    expect(nP1.stderr).toContain('--summed-out-msa');

    // TS: writes it (exit 0), then dies on resume with an internal codec error.
    const tP1 = runTS(common(SPLIT, p('t-p1.sto'), ['--checkpoint', p('t.ckpt')]));
    expect(tP1.status).toBe(0);
    const tRes = runTS(common(N - SPLIT, p('t-res.sto'), ['--resume', p('t.ckpt')]));
    expect(tRes.status).not.toBe(0);
    expect(tRes.stderr ?? '').toContain('AncestralSeqs');
  });
});
