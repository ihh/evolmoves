/**
 * Tree-less input under `--electric-monk` — ported 2026-12-25.
 *
 * ⛔⛔ THE REGISTER ROW SAID THIS WAS THE SAME WORK AS W6.A-20 ("native `mcmc` cannot read an aligned
 * FASTA at all — the same tree-less ingest path — so sequence them together or the port is done
 * twice").  ✔ MEASURED FALSE, by the control grid this suite encodes: a tree-less STOCKHOLM already
 * ran byte-identically BEFORE this port, and the aligned-FASTA failure is a different message from a
 * different function (`build_treeless_bionj_parsed`'s *"no sequence rows found"* — the FASTA READER,
 * not the tree-less path).  Bundling them would have been one port doing two unrelated jobs.
 *
 * ★★ THE COMPOSITION IS THE REFERENCE'S, AND THE OBVIOUS PORT IS WRONG TWICE OVER.
 * `ts/evolbrew/build-run.ts`'s tree-less branch runs `historyFromTreelessInput` — the ordinary
 * gaps-as-ABSENT parse, so BioNJ sees BIOLOGICAL sequences — and only THEN replaces `seqs` with a
 * `parseMSA` of the ORIGINAL rows under the missing-data decoder, finishing with
 * `fixedAlignmentHistory`.  Its own comment states the reason: *"BioNJ estimates the guide tree using
 * biological (ungapped) sequences … gap coordinates cannot be recovered from seqs"* — under
 * gaps-as-missing every gap has already become a wildcard RESIDUE, so there are no gaps left for a
 * distance to see.  ⇒ handing the gaps-as-missing decode to BioNJ builds the tree from the wrong
 * sequences, runs clean, and gives a different tree.
 *
 * ⛔⛔ AND THE NODE IDS MUST BE BioNJ's.  `fixedAlignmentHistory` spreads `{...h, pairwise, seqLen}`,
 * so the reference keeps `h.tree` AND `h.nodeName` and discards only the BioNJ pairwise alignment —
 * which makes "render BioNJ's tree to Newick and call the existing parser" look exactly right.  It is
 * not: `parse_newick` assigns ids in TOKEN order, so the round trip RENUMBERS the nodes, and node ids
 * drive every canonical enumeration an rng-indexed move reads ⇒ the same seed walks a DIFFERENT
 * chain.  The port therefore calls a TREE-taking core (`fixed_gaps_as_missing_from_tree`), and the
 * perturbation is recorded in this suite's header rather than left for someone to rediscover.
 */
import { spawnSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';

const REPO = path.resolve(__dirname, '..', '..');
const NATIVE = path.join(REPO, 'rust', 'target', 'release', 'evolmoves');
const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const LG = path.join(__dirname, '__data__', 'lg.json');
const HAVE = fs.existsSync(NATIVE);
const d = HAVE ? describe : describe.skip;

/** ⚠ GAPPED on purpose: under `--electric-monk` a gap is the whole subject (it becomes a wildcard
 *  observation), and it is also what BioNJ must still be able to see when it runs FIRST. */
const ROWS4 = ['A ACDEFGHIKLMNPQ', 'B ACDE--HIKLMNPQ', 'C ACDEFGHI--MNPQ', 'D AC--FGHIKLMN--'];
const ROWS6 = [
  'A ACDEFGHIKLMNPQRS', 'B ACDE--HIKLMNPQRS', 'C ACDEFGHI--MNPQRS',
  'D AC--FGHIKLMN--RS', 'E ACDEFG--KLMNPQRS', 'F ACDEFGHIKL--PQRS',
];
const TREE4 = '((A:0.11,B:0.22):0.15,(C:0.33,D:0.44):0.25);';
const sto = (rows: string[], newick?: string) =>
  `# STOCKHOLM 1.0\n${newick ? `#=GF NH ${newick}\n` : ''}${rows.join('\n')}\n//\n`;

d('mcmc tree-less × --electric-monk', () => {
  let root = '';
  beforeAll(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'evm-tlem-'));
    fs.writeFileSync(path.join(root, 'g4.sto'), sto(ROWS4, TREE4));
    fs.writeFileSync(path.join(root, 'g4nt.sto'), sto(ROWS4));
    fs.writeFileSync(path.join(root, 'g6nt.sto'), sto(ROWS6));
    // ⚠ An ALIGNED FASTA — the W6.A-20 subject, kept here so the two rows stay separable.
    fs.writeFileSync(
      path.join(root, 'aligned.fa'),
      ROWS4.map((r) => { const [n, s] = r.split(' '); return `>${n}\n${s}\n`; }).join(''),
    );
  });
  afterAll(() => { if (root) fs.rmSync(root, { recursive: true, force: true }); });

  const run = (native: boolean, tag: string, input: string, n: number, seed: number, extra: string[]) => {
    const dir = path.join(root, `${native ? 'rs' : 'ts'}_${tag}`);
    fs.mkdirSync(dir, { recursive: true });
    const argv = ['mcmc', '-i', path.join(root, input), '-m', LG, '-o', 'out.sto',
                  '--trace', 'trace.tsv', '--thinning', '1',
                  '-n', String(n), '-s', String(seed), '-q', ...extra];
    const r = native
      ? spawnSync(NATIVE, ['--reproducible', ...argv], { encoding: 'utf-8', timeout: 300000, cwd: dir })
      : spawnSync('npx', ['tsx', CLI, ...argv], { encoding: 'utf-8', timeout: 420000, cwd: dir });
    const rd = (f: string) => (fs.existsSync(path.join(dir, f)) ? fs.readFileSync(path.join(dir, f)) : null);
    return { r, out: rd('out.sto'), trace: rd('trace.tsv') };
  };

  // ⛔ THE CHAIN, not just the output file: a node-id renumbering shows up in the TRACE from the first
  //    iteration while `out.sto` can still agree, which is the layer this estate has measured blind
  //    twice.  Both are asserted.
  const CUTS: Array<[string, string, number, number, string[]]> = [
    ['notree-monk-s7', 'g4nt.sto', 40, 7, ['--electric-monk']],
    ['notree-monk-s11', 'g4nt.sto', 40, 11, ['--electric-monk']],
    ['notree-monk-s42', 'g4nt.sto', 120, 42, ['--electric-monk']],
    ['notree-monk-6tax', 'g6nt.sto', 60, 3, ['--electric-monk']],
    // ⚠ CONTROLS — these three passed BEFORE the port and must still pass.  The tree-less/no-monk row
    //    is the one that refutes the register's "same path as W6.A-20" claim.
    ['tree-monk', 'g4.sto', 40, 7, ['--electric-monk']],
    ['notree-nomonk', 'g4nt.sto', 40, 7, []],
    ['tree-nomonk', 'g4.sto', 40, 7, []],
  ];

  it.each(CUTS)('native == TS on the trace AND -o: %s', (tag, input, n, seed, extra) => {
    const ts = run(false, tag, input, n, seed, extra);
    const rs = run(true, tag, input, n, seed, extra);
    expect(`ts exit=${ts.r.status} ${ts.r.stderr ?? ''}`).toMatch(/^ts exit=0/);
    expect(`rs exit=${rs.r.status} ${rs.r.stderr ?? ''}`).toMatch(/^rs exit=0/);
    expect(rs.out).not.toBeNull();
    expect(rs.out!.equals(ts.out!)).toBe(true);
    expect(rs.trace!.equals(ts.trace!)).toBe(true);
    // non-vacuity: a frozen chain compares equal to a frozen chain.
    const distinct = new Set(
      ts.trace!.toString().trim().split('\n').slice(1).map((l) => l.split('\t')[1]),
    );
    expect(distinct.size).toBeGreaterThan(5);
  }, 900000);

  // ★ THE PRECONDITION THAT MAKES THE WHOLE SUITE MEAN SOMETHING: the fixture must actually exercise
  //   gaps-as-missing.  A gapless fixture would make `--electric-monk` nearly inert and every cell
  //   above would pass against a port that ignored the flag.
  it('the fixture is GAPPED, so the gaps-as-missing decode is exercised', () => {
    const rows = fs.readFileSync(path.join(root, 'g4nt.sto'), 'utf-8');
    expect(rows).toMatch(/-/);
    expect(ROWS4.filter((r) => r.includes('-')).length).toBeGreaterThanOrEqual(3);
  });

  // ⛔ W6.A-20 IS A DIFFERENT ROW, and this cell is what keeps them separable.  An aligned FASTA still
  //   fails, and it fails in the FASTA READER with its own message — not in the tree-less path, which
  //   the `notree-nomonk` control shows has worked all along.  If this ever starts passing, W6.A-20
  //   has been ported and this cell should become a parity cell, not be deleted.
  it('an aligned FASTA still fails, and in the FASTA reader — NOT the tree-less path', () => {
    const rs = run(true, 'fasta', 'aligned.fa', 20, 7, []);
    expect(rs.r.status).not.toBe(0);
    expect(rs.r.stderr).toMatch(/no sequence rows found/);
    // …and the message must NOT be the retired tree-less refusal, which would mean the two paths
    // had been conflated after all.
    expect(rs.r.stderr).not.toMatch(/DEFERRED-BY-NAME/);
  }, 900000);
});
