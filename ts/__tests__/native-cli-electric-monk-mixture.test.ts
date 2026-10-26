/**
 * T2.7 — `--electric-monk` (fixed-alignment, gaps-as-missing, indel-off, pure Felsenstein) COMPOSED with a
 * folded rate MIXTURE (`--gamma` / `--invariable`).  The engine's gaps-as-missing obs-table is now
 * C·A-expanded (run.rs `obs_expansion_table_csr_mixture`, C = the mixture block_count), so a missing-data
 * leaf lights every base state in every rate class.  native `--electric-monk --gamma|--invariable` ==
 * `npx tsx mcmc …`, BYTE-IDENTICAL modulo the pre-existing electric-monk OUTPUT gap-char (`*` missing vs TS
 * restoring the input `-`, a separate #40 output-faithfulness gap) — so we normalize `*`→`-` before diffing;
 * the chain (tree + branch lengths + alignment structure) is identical.
 *
 * DEFERRED-BY-NAME: `--gamma` AND `--invariable` TOGETHER (+I+Γ) — +Γ and +I each compose byte-identically,
 * but the combined (K+1)-block (invariant + K gamma) missing-leaf peel has a residual native-vs-TS
 * knife-edge accept-flip (iters 1-3 byte-identical, a ULP flips an accept ~iter 4); refused, a canary to chase.
 * Skips if the native binary isn't built.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const runNative = (a: string[]) => spawnSync(NATIVE, ['--reproducible', 'mcmc', ...a], { encoding: 'utf-8', timeout: 240000, cwd: REPO });
const runTS = (a: string[]) => spawnSync('npx', ['tsx', CLI, 'mcmc', ...a], { encoding: 'utf-8', timeout: 300000, cwd: REPO });
const gapNorm = (s: string) => s.replace(/\*/g, '-'); // the pre-existing EM output `*`(missing) vs `-` diff (#40)

const NEWICK = '((A:0.1,B:0.2):0.1,(C:0.3,D:0.4):0.2);';
const DNA = ['A ACGT-CGTAC', 'B ACGTACG-AC', 'C A-GTACGTAC', 'D ACGTAC-TAC']; // gapped rectangular DNA
const PROT = ['A ACDEFG-IKL', 'B ACDE-GHIKL', 'C A-DEFGHIKL', 'D ACDEFGHI-L']; // gapped rectangular protein
const W = ['--weight-scale', '1', '--weight-slide', '1', '--weight-spr', '1', '--class-weight-topology', '1'];

const ready = fs.existsSync(NATIVE);
(ready ? describe : describe.skip)(`T2.7 --electric-monk × rate mixture: native == TS (gap-normalized) [bin ${ready ? 'ok' : 'MISSING'}]`, () => {
  let dir: string; let dnaIn: string; let protIn: string;
  beforeAll(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-emmix-'));
    dnaIn = path.join(dir, 'dna.sto');
    protIn = path.join(dir, 'prot.sto');
    fs.writeFileSync(dnaIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${DNA.join('\n')}\n//\n`);
    fs.writeFileSync(protIn, `# STOCKHOLM 1.0\n#=GF NH ${NEWICK}\n${PROT.join('\n')}\n//\n`);
  });

  const run = (sto: string, alph: string, extra: string[], tag: string) => {
    const n = runNative(['--input', sto, '--alphabet', alph, '--seed', '42', '--iterations', '60',
      '--electric-monk', ...W, ...extra, '-o', path.join(dir, `n-${tag}.sto`)]);
    const t = runTS(['--input', sto, '--alphabet', alph, '--seed', '42', '--iterations', '60',
      '--electric-monk', ...W, ...extra, '-o', path.join(dir, `t-${tag}.sto`)]);
    expect(n.status).toBe(0);
    expect(t.status).toBe(0);
    return {
      native: gapNorm(fs.readFileSync(path.join(dir, `n-${tag}.sto`), 'utf-8')),
      ts: gapNorm(fs.readFileSync(path.join(dir, `t-${tag}.sto`), 'utf-8')),
    };
  };

  for (const [alph, sto, tag] of [['dna', () => dnaIn, 'dna'], ['protein', () => protIn, 'prot']] as const) {
    test(`${alph}: electric-monk + --gamma 4 == TS; non-vacuous vs plain`, () => {
      const gamma = run(sto(), alph, ['--gamma', '4'], `${tag}-g`);
      const plain = run(sto(), alph, [], `${tag}-p`);
      expect(gamma.native).toBe(gamma.ts);         // +Γ composes byte-identically (gap-normalized)
      expect(gamma.native).not.toBe(plain.native);  // non-vacuous: the mixture changes the chain
    });
    test(`${alph}: electric-monk + --invariable == TS`, () => {
      const inv = run(sto(), alph, ['--invariable'], `${tag}-i`);
      expect(inv.native).toBe(inv.ts);
    });
  }

  test('--electric-monk + --gamma + --invariable (+I+Γ) is refused (deferred-by-name)', () => {
    const n = runNative(['--input', dnaIn, '--alphabet', 'dna', '--electric-monk', ...W,
      '--gamma', '4', '--invariable', '-o', path.join(dir, 'ref-ig.sto')]);
    expect(n.status).toBe(1);
    expect((n.stderr ?? '').toLowerCase()).toContain('+i+γ');
  });

  test('--electric-monk + a per-column owner (--sample-cat) is still refused', () => {
    const n = runNative(['--input', dnaIn, '--alphabet', 'dna', '--electric-monk', ...W,
      '--sample-cat', '-o', path.join(dir, 'ref-cat.sto')]);
    expect(n.status).toBe(1);
    expect((n.stderr ?? '').toLowerCase()).toContain('electric-monk');
  });
});
