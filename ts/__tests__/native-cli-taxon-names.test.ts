/**
 * ★★ **THE NATIVE BINARY WROTE A FILE ITS OWN PARSER COULD NOT READ, AT EXIT 0.**
 *
 * Taxon identifiers are written VERBATIM into every Newick a run emits (`#=GF NH` in the output
 * history and in each sample), and neither tier's Newick reader supports quoted labels. The
 * reference REFUSES a name carrying Newick syntax at ingest, by name, with a remedy
 * (`ts/io/taxon-names.ts assertNewickSafeTaxonNames`, called unconditionally on every
 * stockholm/fasta ingest). The native port had no such check.
 *
 * ✔ MEASURED 2026-12-18 on a tree-less Stockholm whose first row is named `a:one`: the native
 * exited **0** and wrote
 * `#=GF NH (c:0.134…,e:0.134…,(a:one:0.0011…,d:0.304…)anc_4:0.020…)anc_5;` — and **re-reading that
 * file failed** with `parse_tree_and_msa: no branch length for edge (2,5)`, a message about an edge,
 * from a file the tool itself produced. The same round-trip fails for `:` `,` `(` `)` `;`.
 *
 * ⚠ **`]` IS THE INSTRUCTIVE NON-CASE, and it is why the first probe read as benign.** The native's
 * Newick reader happens to TOLERATE `[`/`]`, so `a]b` round-tripped successfully — a measurement
 * that looks like "no defect" until the other five characters are tried. It is refused anyway,
 * because the reference refuses it and because the tolerance is a property of one parser rather than
 * of the format.
 *
 * ⚠ **AND THE OBVIOUS FASTA PROBE IS INVALID HERE.** The native cannot read a bare FASTA at all
 * (`tree-less input: no sequence rows found` — the W6.A-20 gap), so a FASTA fixture makes BOTH the
 * unsafe case and the SAFE CONTROL exit 1, and the divergence reads as agreement. The control below
 * is what catches that; the fixtures are tree-less Stockholm for this reason.
 */
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, existsSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const NATIVE = join(__dirname, '..', '..', 'rust', 'target', 'release', 'evolmoves');
const TS_CLI = join(__dirname, '..', 'cli', 'evolmoves.ts');
const ROOT = join(__dirname, '..', '..');
const dir = mkdtempSync(join(tmpdir(), 'taxonname-'));
const haveNative = existsSync(NATIVE);

/** A TREE-LESS Stockholm: the names go into the BioNJ Newick the run then writes out. */
function fixture(firstName: string): string {
  const f = join(dir, `${Buffer.from(firstName).toString('hex')}.sto`);
  writeFileSync(f, `# STOCKHOLM 1.0\n${firstName} ACGTACGTAC\nc ACGTTCGTAC\nd ACGAACGTAG\ne ACGTACGAAC\n//\n`);
  return f;
}
function run(cmd: string, args: string[]): { code: number; text: string } {
  try {
    const out = execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'], timeout: 900_000, cwd: ROOT });
    return { code: 0, text: out };
  } catch (e) {
    const err = e as { status?: number; stdout?: string; stderr?: string };
    return { code: err.status ?? 1, text: `${err.stdout ?? ''}${err.stderr ?? ''}` };
  }
}
const argvFor = (input: string, out: string) =>
  ['mcmc', '-i', input, '--alphabet', 'dna', '-n', '3', '-s', '1', '-o', out];
const runNative = (input: string, out: string) => run(NATIVE, ['--reproducible', ...argvFor(input, out)]);
const runTs = (input: string, out: string) => run('npx', ['tsx', TS_CLI, ...argvFor(input, out)]);

/**
 * Every character the reference calls Newick syntax.
 *
 * ⚠ **WHITESPACE IS DELIBERATELY ABSENT, and that is a measurement not an omission.** ✔ A Stockholm
 * row `a b ACGTACGTAC` is split on whitespace by BOTH tiers' readers, so it is read as the taxon `a`
 * with the sequence `b ACGTACGTAC` — the name never contains a space. ✔ MEASURED: the reference
 * refuses that input as *"the input sequences are not aligned (unequal lengths)"*, NOT as a taxon
 * name. A row here would therefore pass or fail for an unrelated reason while appearing to test the
 * guard. The whitespace branch of the predicate is covered by the cargo-side unit tests, which call
 * it directly and so can supply a name a file format cannot.
 */
const UNSAFE: Array<[string, string]> = [
  [':', 'a:one'], [',', 'a,b'], ['(', 'a(b'], [')', 'a)b'], [';', 'a;b'],
  ['[', 'a[b'], [']', 'a]b'], ["'", "a'b"],
];

(haveNative ? describe : describe.skip)('Newick-unsafe taxon identifiers are refused on BOTH tiers', () => {
  for (const [ch, name] of UNSAFE) {
    it(`a name containing ${JSON.stringify(ch)} is refused by both tiers, on a shared needle`, () => {
      const input = fixture(name);
      const n = runNative(input, join(dir, 'n.sto'));
      const t = runTs(input, join(dir, 't.sto'));
      expect(n.code).not.toBe(0);
      expect(t.code).not.toBe(0);
      // ⛔ Pinned on the MESSAGE, not the exit code: an exit code cannot say WHICH guard fired, and
      //    this input is refusable for unrelated reasons (an unreadable file, a bad alphabet).
      //    The needle is the reference's own wording, which the port reproduces verbatim.
      const needle = `Taxon identifier '${name}' contains`;
      expect(n.text).toContain(needle);
      expect(t.text).toContain(needle);
      expect(n.text).toContain('Rename the sequence');
    });
  }

  it('⛔ CONTROL: a safe name still runs on BOTH tiers, and they agree byte-for-byte', () => {
    // Without this the suite passes against a binary that refuses every input.
    const input = fixture('a_b');
    const nOut = join(dir, 'ctl-n.sto'), tOut = join(dir, 'ctl-t.sto');
    expect(runNative(input, nOut).code).toBe(0);
    expect(runTs(input, tOut).code).toBe(0);
    expect(readFileSync(nOut, 'utf8')).toBe(readFileSync(tOut, 'utf8'));
  });

  it('⛔ the refusal replaces an output the native could not read back', () => {
    // The defect was not merely a missing check: the file the native used to write is one its own
    // parser rejects.  This pins that the run now stops at ingest, so no such file is produced.
    const input = fixture('a:one');
    const out = join(dir, 'rt.sto');
    expect(runNative(input, out).code).not.toBe(0);
    expect(existsSync(out)).toBe(false);
  });
});
