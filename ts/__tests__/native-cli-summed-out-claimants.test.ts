/**
 * ★★ **W6.B `--summed-out-msa × OWNER` — the row re-measured on BOTH tiers, and it INVERTS.**
 *
 * It was ONE templated `C::Port` row over sixteen entries, i.e. sixteen capability gaps.  ✔ Measured
 * 2026-12-26, with a CONTROL run first for every member: **FOUR are gaps and twelve entries
 * (thirteen flags) are MIRRORS** — the reference refuses them too, from
 * `validateLikelihoodOverrideOwnership`, because both terms register an override on the
 * `substitution-felsenstein` factor.
 *
 * ⛔⛔ **AND THE MIRROR IS LOAD-BEARING, NOT REDUNDANT — which is the half a reader would get wrong
 * from the class alone.**  ✔ Measured with the guard lifted in a probe binary: **NINE of the mirrored
 * members RUN AT EXIT 0 natively** (`--sample-cat`, `--sample-site-omega`, `--sample-mutsel`,
 * `--sample-mutsel-sites`, `--sample-gy-omega`, `--branch-omega`, `--branch-site-omega`,
 * `--partition`, `--sample-tkfdp`).  So "the reference refuses anyway, drop the guard" would be the
 * defect rather than the cleanup: without it this binary emits a trajectory the reference cannot
 * produce.  Two more (`--sample-raser`, `--sample-raser-persite`) PANIC on an obs-table coherence
 * assert, so the guard is also their only clean exit.
 *
 * ⛔ **EVERY MIRRORED CELL THEREFORE ASSERTS THE REFERENCE'S OWN SENTENCE.**  A cell that only checked
 * "both tiers exit non-zero" is satisfied by two unrelated failures — and on this fixture family that
 * is a live hazard, since a codon owner can fail for its own precondition.  The reference needle is
 * `overrides registered by multiple terms`, its own words.
 *
 * ★ The reference's refusal is an UNCAUGHT Node exception (the `throw` source line, five stack frames,
 * a `Node.js v20` footer); this binary prints one named sentence.  That is the
 * `--weight-timevalid-slide` shape — both tiers refuse and the native is the better one — so the
 * mirrored cells additionally pin that asymmetry, and it cannot be "tidied" into a mirrored throw.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.join(REPO, 'ts', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const C10 = path.join(__dirname, '__data__', 'lg-c10.json');
const ECM = path.join(__dirname, '__data__', 'ecm-rest.json');
const ready = [NATIVE, LG, C10, ECM].every(f => fs.existsSync(f));

const PROT_NWK = '((A:0.8,B:1.0)P:0.7,(C:0.6,D:0.9)Q:0.5)R;';
const PROT_ROWS = ['A ACDEFG-HIKL', 'B AD-EFGAIKL-', 'C ACDEWGHI-KM', 'D ACNEFG-HIKL'].join('\n');
const CODON_NWK = '((A:0.35,B:0.4)P:0.25,(C:0.5,D:0.6)Q:0.2)R;';
const CODON_ROWS = ['A TTTGGGAAACCCGAT', 'B TTCGGAAAGCCCGAC', 'C TTAGGGAATCCGGAT', 'D CTTGGGAAACCAGAA'].join('\n');
const MIX_ROWS = ['A arndcqeghi', 'B ar-dcqeghi', 'C arnd-qeghi', 'D arndcqe-hi'].join('\n');

/** The reference's OWN words for the override-ownership collision — the load-bearing needle. */
const TS_COLLISION = 'overrides registered by multiple terms';

(ready ? describe : describe.skip)(
  `native --summed-out-msa claimant coverage [bin ${ready ? 'ok' : 'MISSING'}]`,
  () => {
    let dir!: string;
    const inputs: Record<string, string> = {};
    const p = (n: string) => path.join(dir, n);

    beforeAll(() => {
      dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-so-claim-'));
      inputs.prot = p('prot.sto');
      fs.writeFileSync(inputs.prot, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${PROT_ROWS}\n//\n`);
      inputs.codon = p('codon.sto');
      fs.writeFileSync(inputs.codon, `# STOCKHOLM 1.0\n#=GF NH ${CODON_NWK}\n${CODON_ROWS}\n//\n`);
      inputs.mix = p('mix.sto');
      fs.writeFileSync(inputs.mix, `# STOCKHOLM 1.0\n#=GF NH ${PROT_NWK}\n${MIX_ROWS}\n//\n`);
    });
    afterAll(() => { try { fs.rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });

    type Cell = { tag: string; input: 'prot' | 'codon' | 'mix'; model: string; flags: string[] };

    const argvFor = (c: Cell, out: string, composed: boolean) => [
      '--input', inputs[c.input], '-m', c.model, '--seed', '1', '--iterations', '6',
      ...(composed ? ['--summed-out-msa'] : []), ...c.flags, '-o', out,
    ];
    const native = (c: Cell, out: string, composed: boolean) =>
      spawnSync(NATIVE, ['mcmc', '--reproducible', ...argvFor(c, out, composed)],
        { encoding: 'utf-8', timeout: 300_000, cwd: REPO });
    const ref = (c: Cell, out: string, composed: boolean) =>
      spawnSync('npx', ['tsx', CLI, 'mcmc', ...argvFor(c, out, composed)],
        { encoding: 'utf-8', timeout: 300_000, cwd: REPO });

    // ── the MIRRORED members: the reference refuses them too ──────────────────────────────────────
    // ⚠ `runsLifted` records what this binary does with the guard REMOVED (measured 2026-12-26 in a
    //    probe build).  It is not asserted here — it cannot be, with the guard in place — but it is
    //    why each of these refusals is load-bearing rather than decorative, so it is written down
    //    next to the member it describes rather than in a commit message nobody will re-read.
    const MIRRORED: Array<Cell & { runsLifted: 'exit-0' | 'panics' }> = [
      { tag: '--sample-cat', input: 'prot', model: LG, flags: ['--sample-cat'], runsLifted: 'exit-0' },
      { tag: '--sample-raser', input: 'prot', model: LG, flags: ['--sample-raser'], runsLifted: 'panics' },
      { tag: '--sample-raser-persite', input: 'prot', model: LG, flags: ['--sample-raser-persite'], runsLifted: 'panics' },
      { tag: '--sample-site-omega', input: 'codon', model: ECM, flags: ['--sample-site-omega'], runsLifted: 'exit-0' },
      { tag: '--sample-mutsel', input: 'codon', model: ECM, flags: ['--sample-mutsel'], runsLifted: 'exit-0' },
      { tag: '--sample-mutsel-sites', input: 'codon', model: ECM, flags: ['--sample-mutsel-sites', '2'], runsLifted: 'exit-0' },
      { tag: '--sample-gy-omega', input: 'codon', model: ECM, flags: ['--sample-gy-omega'], runsLifted: 'exit-0' },
      { tag: '--branch-omega', input: 'codon', model: ECM, flags: ['--branch-omega', 'A,B'], runsLifted: 'exit-0' },
      { tag: '--branch-site-omega', input: 'codon', model: ECM, flags: ['--branch-site-omega', 'A,B'], runsLifted: 'exit-0' },
      { tag: '--partition', input: 'prot', model: LG, flags: ['--partition', '1-5:A,6-11:B'], runsLifted: 'exit-0' },
      { tag: '--sample-tkfdp', input: 'mix', model: C10, flags: ['--sample-tkfdp'], runsLifted: 'exit-0' },
    ];

    for (const c of MIRRORED) {
      test(`--summed-out-msa × ${c.tag}: BOTH tiers refuse, and the native is the better-worded one`, () => {
        // (1) the CONTROL: the member flag ALONE must work on the reference, or the composed failure
        //     is attributable to the fixture rather than to the composition.
        const ctl = ref(c, p('ctl.sto'), false);
        expect(ctl.status).toBe(0);

        // (2) the reference REFUSES the composition, in its OWN words.  This leg is what stops the
        //     cell being satisfied by two unrelated non-zero exits.
        const t = ref(c, p('t.sto'), true);
        expect(t.status).not.toBe(0);
        expect(t.stderr).toContain(TS_COLLISION);

        // (3) the native refuses BY NAME, pinned on the message rather than on the exit code.
        const n = native(c, p('n.sto'), true);
        expect(n.status).toBe(1);
        expect(n.stderr).not.toContain('panicked at');
        expect(n.stderr).toContain(`--summed-out-msa × ${c.tag} is refused by name`);
        expect(n.stderr).toContain('so this is a MIRROR, not a capability this binary lacks');

        // (4) the ASYMMETRY, pinned so it cannot be "tidied" into a mirrored throw: the reference's
        //     refusal is an uncaught Node exception, the native's is one line.
        expect(t.stderr).toContain('Node.js v');
        expect(n.stderr).not.toContain('Node.js v');
      }, 600_000);
    }

    // ── the FOUR that survive: the reference RUNS them, so they are funded work under D-C ─────────
    const PORT: Array<Cell & { needle: string; also?: string }> = [
      // ★★ RE-BASELINED 2026-12-27, and its breaking was the DESIGNED SIGNAL: the needle pinned a
      //    SYMPTOM ("the native PANICS at engine/align/moves.rs:744") that re-measurement showed is
      //    GONE — the native now RUNS this composition (exit 0, 19 distinct logL at n=60).  What
      //    survives is an 85.10-nat TARGET divergence at TRACE ROW 1 with every structural column
      //    identical.  ⛔ STRICTLY STRONGER than the string it replaces: `also` additionally requires
      //    the message to state the POSITIVE superseding fact (the native RUNS), which the retired
      //    wording could not satisfy.  ⚠ A NEGATIVE needle is unusable here and that is deliberate:
      //    this estate's refusals QUOTE what they retire ("this said '… PANICS at …'"), so any
      //    not-to-contain guard on the old claim fires on the correction itself.  Port-debt I-23.
      { tag: '--sample-cmixture', input: 'mix', model: C10, flags: ['--sample-cmixture'],
        needle: 'the two tiers differ at TRACE ROW 1',
        also: 'the native now RUNS' },
      { tag: '--gamma', input: 'prot', model: LG, flags: ['--gamma', '4'],
        needle: 'a mixture ancestral density is deferred-by-name' },
      { tag: '--invariable', input: 'prot', model: LG, flags: ['--invariable'],
        needle: 'a mixture ancestral density is deferred-by-name' },
    ];

    // ★★★ `--sample-indel` LEFT THE `PORT` LIST ON 2026-12-28 — it is a REFERENCE DEFECT (GitHub #78),
    //    and the port task it used to be was DONE first.  Its old needle
    //    (*"a summed-out-aware indel-slide arm is deferred-by-name"*) is RETIRED: the arm now routes
    //    through `chain_target`, which hands λ/μ/r to `summed_out_target`.
    //    ⛔ It gets its OWN cell rather than a `PORT` entry because the shared template appends
    //    *"IS funded work under D-C"*, which is false for a defect — a refusal contradicting itself in
    //    its own last clause.
    //    ⚠ A not-to-contain guard on the retired wording is UNUSABLE here, for the reason the block
    //    above already records: this estate's refusals QUOTE what they retire, so such a guard fires on
    //    the correction itself.  The needles below are POSITIVE and name the measured mechanism.
    test('--summed-out-msa × --sample-indel: a REFERENCE DEFECT (#78), with the port half already done', () => {
      const c: Cell = { tag: '--sample-indel', input: 'prot', model: LG, flags: ['--sample-indel'] };

      // (1) ⛔ THE CELL THAT GOES RED THE DAY #78 IS FIXED.  The reference must still RUN the
      //     composition; when its cache stops being stale this stays green, so the leg that actually
      //     dates the narrowing is (3) — kept together so the pair is read as one.
      const t = ref(c, p('soi-t.sto'), true);
      expect(t.status).toBe(0);
      expect(fs.readFileSync(p('soi-t.sto'), 'utf-8').length).toBeGreaterThan(0);

      // (2) the native refuses BY NAME, on the MEASURED mechanism, and NOT as funded work.
      const n = native(c, p('soi-n.sto'), true);
      expect(n.status).toBe(1);
      expect(n.stderr).not.toContain('panicked at');
      expect(n.stderr).toContain('--summed-out-msa × --sample-indel is refused by name');
      expect(n.stderr).toContain('scores P(align|seqs) at');
      expect(n.stderr).toContain('GitHub #78');
      // ⛔ the template's funded-work sentence must NOT reach this message.
      expect(n.stderr).not.toContain('IS funded work under D-C');
      expect(n.stderr).not.toContain('so this is a MIRROR');

      // (3) ★ THE NON-VACUITY CONTROL, and the leg that makes the refusal's claim checkable: each half
      //     ALONE must run natively.  Without it a future tightening that broke `--sample-indel`
      //     outright would still satisfy (2).
      const alone: Cell = { tag: 'indel-alone', input: 'prot', model: LG, flags: ['--sample-indel'] };
      const bare: Cell = { tag: 'bare', input: 'prot', model: LG, flags: [] };
      expect(native(bare, p('soi-bare.sto'), true).status).toBe(0);
      expect(native(alone, p('soi-alone.sto'), false).status).toBe(0);
    }, 600_000);


    for (const c of PORT) {
      test(`--summed-out-msa × ${c.tag}: the REFERENCE runs it — a declared capability gap`, () => {
        // (1) the reference RUNS the composition and writes output.  ⛔ This is the whole reason the
        //     member is still classed Port: if this ever goes red the member has become a MIRROR and
        //     must move to the other arm rather than have the assertion loosened.
        const t = ref(c, p('t.sto'), true);
        expect(t.status).toBe(0);
        expect(fs.existsSync(p('t.sto'))).toBe(true);
        expect(fs.readFileSync(p('t.sto'), 'utf-8').length).toBeGreaterThan(0);

        // (2) the native refuses BY NAME, on its OWN blocker rather than the generic sentence.
        const n = native(c, p('n.sto'), true);
        expect(n.status).toBe(1);
        expect(n.stderr).not.toContain('panicked at');
        expect(n.stderr).toContain(`--summed-out-msa × ${c.tag} is refused by name`);
        expect(n.stderr).toContain(c.needle);
        if (c.also) expect(n.stderr).toContain(c.also);
        expect(n.stderr).toContain('IS funded work under D-C');
        // ⛔ and it must NOT claim the reference refuses too — that is the other arm's sentence, and
        //    a reader sent to a mirror would not do the port.
        expect(n.stderr).not.toContain('so this is a MIRROR');
      }, 600_000);
    }

    // ── the NON-VACUITY control ───────────────────────────────────────────────────────────────────
    test('--summed-out-msa ALONE runs on both tiers (so every cell above fails for the composition)', () => {
      const bare: Cell = { tag: 'bare', input: 'prot', model: LG, flags: [] };
      const n = native(bare, p('bare-n.sto'), true);
      expect(n.status).toBe(0);
      const t = ref(bare, p('bare-t.sto'), true);
      expect(t.status).toBe(0);
      // ⚠ Not a byte comparison: that is `native-cli-summed-out.test.ts`'s question.  What this cell
      //    owes the ones above is only that the owner itself is not the thing failing.
      expect(fs.readFileSync(p('bare-n.sto'), 'utf-8').length).toBeGreaterThan(0);
    }, 600_000);
  },
);
