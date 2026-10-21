/**
 * cli-beast-import.test.ts — end-to-end test of the `evolmoves import <xml>` subcommand.
 *
 * Spawns the CLI (like `cli.test.ts`) against the BEAST example library, asserting the subcommand:
 *   - writes a RunManifest + the input.sto / dates.tsv / trait.tsv sidecars,
 *   - the manifest is a valid `mcmc` manifest carrying the imported flags,
 *   - the converter's warnings + unsupported constructs are surfaced on stderr,
 *   - refuses cleanly (exit 1) on a missing / malformed XML,
 *   - and (the payoff) the emitted manifest is directly RUNNABLE — `evolmoves launch`
 *     consumes it and completes a (tiny) chain.
 */
import { spawnSync, SpawnSyncOptions } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';

const CLI = path.resolve(__dirname, '..', 'cli', 'evolmoves.ts');
const EXAMPLE_DIR = path.resolve(__dirname, '..', '..', 'doc', 'examples', 'beast');

function runCLI(args: string[], opts: SpawnSyncOptions = {}): { stdout: string; stderr: string; status: number | null } {
    // Capture via temp FILES not pipes (commander --help / process.exit truncates un-flushed pipe tails).
    const outFile = path.join(os.tmpdir(), `evolmoves-import-${Date.now()}-${Math.random().toString(36).slice(2)}.out`);
    const errFile = `${outFile}.err`;
    const outFd = fs.openSync(outFile, 'w');
    const errFd = fs.openSync(errFile, 'w');
    try {
        const result = spawnSync('npx', ['tsx', CLI, ...args], {
            timeout: 120000,
            cwd: path.resolve(__dirname, '..', '..'),
            ...opts,
            stdio: ['ignore', outFd, errFd],
        });
        return {
            stdout: fs.readFileSync(outFile, 'utf-8'),
            stderr: fs.readFileSync(errFile, 'utf-8'),
            status: result.status,
        };
    } finally {
        fs.closeSync(outFd); fs.closeSync(errFd);
        try { fs.unlinkSync(outFile); } catch { /* ignore */ }
        try { fs.unlinkSync(errFile); } catch { /* ignore */ }
    }
}

function tmpDir(): string {
    const d = path.join(os.tmpdir(), `evolmoves-import-out-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    fs.mkdirSync(d, { recursive: true });
    return d;
}

describe('evolmoves import — end to end', () => {
    it('lists the import subcommand in top-level --help', () => {
        const { stdout } = runCLI(['--help']);
        expect(stdout).toContain('import');
    });

    it('imports a constant-coalescent + strict-clock + GTR analysis → manifest + input.sto', () => {
        const out = tmpDir();
        const { stdout, stderr, status } = runCLI(['import', path.join(EXAMPLE_DIR, 'a-constant-coalescent-hky.xml'), '-o', out]);
        expect(status).toBe(0);

        const manifestPath = path.join(out, 'manifest.json');
        const inputPath = path.join(out, 'input.sto');
        expect(fs.existsSync(manifestPath)).toBe(true);
        expect(fs.existsSync(inputPath)).toBe(true);

        // The alignment sidecar is Stockholm carrying the BEAST rows.
        const sto = fs.readFileSync(inputPath, 'utf8');
        expect(sto).toContain('# STOCKHOLM 1.0');
        expect(sto).toContain('Human');

        // The manifest is a valid mcmc manifest carrying the imported flags.
        const m = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
        expect(m.manifestVersion).toBe(1);
        expect(m.command).toBe('mcmc');
        expect(m.options.gtr).toBe(true);
        expect(m.options.timeTree).toBe(true);
        expect(m.options.strictClock).toBe(true);
        // It references the sidecar we wrote (self-describing deliverable).
        expect(m.inputs.inputAbsPath).toBe(inputPath);

        // Warnings (the fixed-alignment co-sampling note) are surfaced, and the write is reported.
        expect(stderr).toMatch(/WARN:.*co-samples/i);
        expect(stderr).toContain('Wrote');
        expect(stderr).toContain('evolmoves launch');
        // stdout carries the manifest path (machine-consumable).
        expect(stdout.trim()).toBe(manifestPath);
    });

    it('the printed fixed-alignment recipe disables the indel target and realigning moves', () => {
        const out = tmpDir();
        try {
            const imported = runCLI(['import', path.join(EXAMPLE_DIR, 'a-constant-coalescent-hky.xml'), '-o', out]);
            expect(imported.status).toBe(0);
            const recipe = imported.stderr.match(/FIXED-alignment semantics add: ([^.]+)\./)?.[1];
            expect(recipe).toBe('--electric-monk');
            const manifest = JSON.parse(fs.readFileSync(path.join(out, 'manifest.json'), 'utf8'));
            // Import still offers a joint run; changing its target remains the user's choice.
            expect(manifest.options.electricMonk).toBe(false);
            const run = runCLI(['mcmc', '-i', path.join(out, 'input.sto'), '--alphabet', 'dna',
                '-n', '20', '-t', '1', '-b', '0', '-s', '42', '-v',
                ...recipe!.split(/\s+/), '-o', path.join(out, 'fixed.sto')]);
            expect(run.status).toBe(0);
            expect(run.stderr).toContain('Registered Electric Monk fixed-alignment profile');
            expect(run.stderr).toContain('indel model off');
            expect(run.stderr).toMatch(/DISABLED re-aligning move\(s\).*reattachMtm/);
            expect(run.stderr).not.toContain('SPRA+pendant resample (MTM)');
        } finally {
            fs.rmSync(out, { recursive: true, force: true });
        }
    });

    it('the printed recipe scores imported leaf-only columns as a fixed JC69 alignment', () => {
        const out = tmpDir();
        try {
            const xmlPath = path.join(out, 'fixed.xml');
            fs.writeFileSync(xmlPath, `<beast><data dataType="nucleotide">
  <sequence taxon="cedar" value="ACGTACGTACGT"/><sequence taxon="elm" value="ACGT-CGTACGA"/>
  <sequence taxon="fir" value="ACGTTCGTACGA"/><sequence taxon="oak" value="ACGTTCGCACGA"/>
</data><newick>((cedar:0.11,elm:0.12):0.16,(fir:0.13,oak:0.14):0.17);</newick></beast>`);
            const imported = runCLI(['import', xmlPath, '-o', out]);
            expect(imported.status).toBe(0);
            const recipe = imported.stderr.match(/FIXED-alignment semantics add: ([^.]+)\./)?.[1];
            expect(recipe).toBe('--electric-monk');
            const run = runCLI(['mcmc', '-i', path.join(out, 'input.sto'), '--alphabet', 'dna',
                '--subst-model', 'jc69', '-n', '1', '-t', '1', '-b', '0', '-s', '71', '-v',
                ...recipe!.split(/\s+/), '-o', path.join(out, 'fixed.sto')]);
            expect(run.status).toBe(0);
            // Independent closed-form enumeration over the original leaf columns;
            // see electric-monk-input.test.ts. The old singleton score was -65.1558.
            const initial = Number(run.stderr.match(/Initial log-likelihood: (-?[\d.]+)/)?.[1]);
            expect(initial).toBeCloseTo(-33.900079164040505, 3);
            const leafRows = fs.readFileSync(path.join(out, 'fixed.sto'), 'utf8')
                .split('\n').filter(line => /^(cedar|elm|fir|oak)\s/.test(line));
            expect(leafRows.length).toBeGreaterThanOrEqual(4);
            for (const row of leafRows) expect(row.trim().split(/\s+/)[1]).toHaveLength(12);
        } finally {
            fs.rmSync(out, { recursive: true, force: true });
        }
    });

    it('writes a dates.tsv sidecar for a dated analysis and repoints the manifest at it', () => {
        const out = tmpDir();
        const { status } = runCLI(['import', path.join(EXAMPLE_DIR, 'b-exponential-growth-coalescent.xml'), '-o', out, '-q']);
        expect(status).toBe(0);
        const datesPath = path.join(out, 'dates.tsv');
        expect(fs.existsSync(datesPath)).toBe(true);
        expect(fs.readFileSync(datesPath, 'utf8')).toContain('seqA');
        const m = JSON.parse(fs.readFileSync(path.join(out, 'manifest.json'), 'utf8'));
        // The manifest option points at the written absolute path (runnable from any cwd).
        expect(m.options.dates).toBe(datesPath);
    });

    it('writes a trait.tsv sidecar for a structured (MASCO) analysis and repoints the manifest at it', () => {
        const out = tmpDir();
        const { status } = runCLI(['import', path.join(EXAMPLE_DIR, 'h-mascot-structured-coalescent.xml'), '-o', out, '-q']);
        expect(status).toBe(0);
        const traitPath = path.join(out, 'trait.tsv');
        expect(fs.existsSync(traitPath)).toBe(true);
        const m = JSON.parse(fs.readFileSync(path.join(out, 'manifest.json'), 'utf8'));
        expect(m.options.masco).toBe(true);
        expect(m.options.mascoDemeData).toBe(traitPath);
    });

    it.each(['StructuredCoalescent', 'example.StructuredCoalescent', 'MascotStructuredCoalescent'])(
        'maps %s to MASCO and wires the extracted deme sidecar', (spec) => {
            const out = tmpDir();
            try {
                const xmlPath = path.join(out, 'structured.xml');
                fs.writeFileSync(xmlPath, `<beast version="2.6">
  <data id="alignment" dataType="nucleotide">
    <sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/>
    <sequence taxon="C" value="ACGG"/><sequence taxon="D" value="ACGC"/>
  </data>
  <tree id="Tree" spec="Tree">
    <trait spec="TraitSet" traitname="location" value="A=X,B=X,C=Y,D=Y"/>
  </tree>
  <run spec="MCMC"><distribution spec="${spec}" tree="@Tree"/></run>
</beast>`);
                const imported = runCLI(['import', xmlPath, '-o', out]);
                expect(imported.status).toBe(0);
                const manifestPath = path.join(out, 'manifest.json');
                const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
                expect(manifest.options.masco).toBe(true);
                expect(manifest.options.mascoDemeData).toBe(path.join(out, 'trait.tsv'));
                expect(fs.readFileSync(manifest.options.mascoDemeData, 'utf8')).toContain('C\tY');
                expect(imported.stderr).not.toMatch(/Constant-coalescent|UNSUPPORTED/i);
                manifest.options.iterations = 2;
                manifest.options.thinning = 1;
                manifest.options.burnIn = 0;
                manifest.options.seed = 42;
                fs.writeFileSync(manifestPath, JSON.stringify(manifest));
                const replay = runCLI(['launch', manifestPath]);
                expect(replay.status).toBe(0);
                expect(replay.stderr).toContain('MASCO structured coalescent');
            } finally {
                fs.rmSync(out, { recursive: true, force: true });
            }
        });

    it('reports a generic structured coalescent without demes as unsupported', () => {
        const out = tmpDir();
        try {
            const xmlPath = path.join(out, 'missing-demes.xml');
            fs.writeFileSync(xmlPath, `<beast><data dataType="nucleotide">
  <sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/>
</data><distribution spec="StructuredCoalescent"/></beast>`);
            const imported = runCLI(['import', xmlPath, '-o', out]);
            expect(imported.status).toBe(0);
            expect(imported.stderr).toMatch(/UNSUPPORTED.*Structured coalescent.*without a deme trait/i);
            expect(imported.stderr).not.toMatch(/Constant-coalescent/i);
        } finally {
            fs.rmSync(out, { recursive: true, force: true });
        }
    });

    it('refuses cleanly (exit 1) on a missing XML file', () => {
        const { stderr, status } = runCLI(['import', path.join(EXAMPLE_DIR, 'does-not-exist.xml')]);
        expect(status).toBe(1);
        expect(stderr).toMatch(/not found/i);
    });

    it('refuses cleanly (exit 1) on a malformed XML file', () => {
        const bad = path.join(os.tmpdir(), `evolmoves-bad-${Date.now()}.xml`);
        fs.writeFileSync(bad, 'this is not <xml at all');
        try {
            const { status } = runCLI(['import', bad, '-o', tmpDir()]);
            expect(status).toBe(1);
        } finally {
            try { fs.unlinkSync(bad); } catch { /* ignore */ }
        }
    });

    // Issue #54 item 3: a BEAST alignment whose dataType has no EvolMoves alphabet mapping (e.g. the
    // user-defined `standard` morphological/discrete states, `binary`) used to exit 0 and write a
    // manifest that could not launch.  It must refuse (exit 1, clear message, no files written).
    it.each(['standard', 'binary'])('refuses (exit 1, nothing written) an alignment with dataType="%s"', (dt) => {
        const out = tmpDir();
        try {
            const xmlPath = path.join(out, 'in.xml');
            fs.writeFileSync(xmlPath, `<beast><data dataType="${dt}">
  <sequence taxon="A" value="0101"/><sequence taxon="B" value="0111"/>
  <sequence taxon="C" value="1101"/><sequence taxon="D" value="0100"/>
</data></beast>`);
            const dest = path.join(out, 'imported');
            const { stdout, stderr, status } = runCLI(['import', xmlPath, '-o', dest]);
            expect(status).toBe(1);
            expect(stderr).toMatch(new RegExp(`Error: .*dataType="${dt}".*(not supported|cannot)`, 'i'));
            expect(stdout).toBe('');
            expect(fs.existsSync(path.join(dest, 'manifest.json'))).toBe(false);
        } finally {
            fs.rmSync(out, { recursive: true, force: true });
        }
    });

    it('a <data> block with no dataType (BEAST default: nucleotide) still imports', () => {
        const out = tmpDir();
        try {
            const xmlPath = path.join(out, 'in.xml');
            fs.writeFileSync(xmlPath, `<beast><data>
  <sequence taxon="A" value="ACGT"/><sequence taxon="B" value="ACGA"/>
  <sequence taxon="C" value="ACGG"/><sequence taxon="D" value="ACGC"/>
</data></beast>`);
            const { status } = runCLI(['import', xmlPath, '-o', path.join(out, 'imported')]);
            expect(status).toBe(0);
            expect(fs.existsSync(path.join(out, 'imported', 'manifest.json'))).toBe(true);
        } finally {
            fs.rmSync(out, { recursive: true, force: true });
        }
    });

    it('the imported manifest is directly runnable — `evolmoves launch` consumes it', () => {
        const out = tmpDir();
        // Mode-1 GTR+Γ+I fixture (no clock / time-tree) — the simplest to replay quickly.
        const imp = runCLI(['import', path.join(EXAMPLE_DIR, 'e-gtr-gamma-invariant.xml'), '-o', out, '-q']);
        expect(imp.status).toBe(0);
        const manifestPath = path.join(out, 'manifest.json');

        // Shrink the chain to a couple of iterations so the replay is fast (the manifest defaults to 1000).
        const m = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
        m.options.iterations = 2;
        fs.writeFileSync(manifestPath, JSON.stringify(m, null, 2) + '\n');

        const launched = runCLI(['launch', manifestPath]);
        expect(launched.status).toBe(0);
    }, 120000);
});
